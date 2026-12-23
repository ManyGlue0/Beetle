//! An HTTP server with the OpenAI API: `/v1/chat/completions`, `/v1/completions`, `/v1/audio/speech`, `/v1/models`
//! and `/health`, and for models that answer questions instead of writing the System One API: `/v1/systemone`.
//!
//! It answers this machine without a key and other machines only with one, unless told otherwise.

mod answer;
mod constraint;
mod request;
mod reply;
mod speech;
mod worker;

use std::net::{IpAddr, TcpListener};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, ensure};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use monopoly_core::{Sampling, Tokenizer};
use monopoly_runtime::{ChatFormat, Model};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use constraint::Grammars;
use reply::Reply;
use worker::{Job, Question, Worker};

#[derive(Clone, Debug)]
pub struct Options {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    /// Answer other machines without a key.
    pub open: bool,
    /// Let web pages of other origins use the server.
    pub cors: bool,
    /// The model's name in the API.
    pub name: String,
    /// What a request does not say.
    pub sampling: Sampling,
    /// The seed of requests without one; random if there is none.
    pub seed: Option<u64>,
    /// Tokens of reasoning before the model has to answer.
    pub reasoning_budget: Option<usize>,
    /// Close reasoning that goes in circles.
    pub loop_guard: bool,
    /// Tell on the console what every request took.
    pub log: bool,
}

/// Requests taken at once, with those that wait.
const REQUESTS: usize = 16;
/// Bodies read at once.
const BODIES: usize = 2 * REQUESTS;
/// Largest body, or more if the context has room for more text.
const BODY_BYTES: usize = 64 << 20;
/// The same for models that take videos.
const BODY_BYTES_FILMS: usize = 256 << 20;
/// How long a body may take.
const BODY_TIME: Duration = Duration::from_secs(60);

/// What the handlers share.
struct Service {
    options: Options,
    format: Arc<dyn ChatFormat>,
    tokenizer: Arc<Tokenizer>,
    /// Tokens of context per request.
    context: usize,
    grammars: OnceLock<Result<Grammars>>,
    memory: Arc<speech::Memory>,
    jobs: Sender<Job>,
    places: Arc<Semaphore>,
    bodies: Semaphore,
}

impl Service {
    fn new(
        options: Options,
        context: usize,
        format: Arc<dyn ChatFormat>,
        tokenizer: Arc<Tokenizer>,
    ) -> (Arc<Self>, Receiver<Job>) {
        let (jobs, queue) = channel();
        let service = Self {
            options,
            format,
            tokenizer,
            context,
            grammars: OnceLock::new(),
            memory: Arc::default(),
            jobs,
            places: Arc::new(Semaphore::new(REQUESTS)),
            bodies: Semaphore::new(BODIES),
        };
        (Arc::new(service), queue)
    }
}

/// A server that has its address but no model yet.
pub struct Server {
    options: Options,
    listener: TcpListener,
}

impl Server {
    /// Take the address. This comes before loading a model, so that nobody waits for that in vain.
    pub fn bind(options: Options) -> Result<Self> {
        ensure!(options.api_key.as_deref() != Some(""), "an empty API key");
        ensure!(
            options.api_key.is_some() || options.open || is_loopback(&options.host),
            "other machines can reach {}, so the server needs an API key",
            options.host
        );
        let listener = TcpListener::bind((options.host.as_str(), options.port))
            .with_context(|| format!("cannot listen on {}, port {}", options.host, options.port))?;
        listener.set_nonblocking(true)?;
        Ok(Self { options, listener })
    }

    pub fn address(&self) -> Result<std::net::SocketAddr> {
        Ok(self.listener.local_addr()?)
    }

    /// Serve until Ctrl+C. The model runs on this thread.
    pub fn run(self, model: &mut dyn Model, format: Arc<dyn ChatFormat>, tokenizer: Arc<Tokenizer>) -> Result<()> {
        let log = self.options.log;
        let (service, queue) = Service::new(self.options, model.context(), format.clone(), tokenizer.clone());
        let ending = Arc::new(AtomicBool::new(false));
        let end = ending.clone();
        let stop = async move {
            let _ = tokio::signal::ctrl_c().await;
            end.store(true, Ordering::Relaxed);
            // the second time there is no waiting for clients
            tokio::spawn(async {
                let _ = tokio::signal::ctrl_c().await;
                std::process::exit(130);
            });
        };
        let listener = self.listener;
        let http = std::thread::spawn(move || {
            tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?.block_on(async {
                let listener = tokio::net::TcpListener::from_std(listener)?;
                axum::serve(listener, router(service)).with_graceful_shutdown(stop).await
            })
        });
        // it ends when the handlers have, which hold the other side of the queue
        Worker { model, tokenizer: &tokenizer, markers: format.markers(), log, ending: &ending }.run(&queue);
        http.join().expect("the HTTP thread does not panic").context("the server stopped")
    }
}

fn router(service: Arc<Service>) -> Router {
    let cors = service.options.cors;
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(|state, headers, body| answer(state, headers, body, true)))
        .route("/v1/completions", post(|state, headers, body| answer(state, headers, body, false)))
        .route("/v1/audio/speech", post(say))
        .route("/v1/systemone", post(decide))
        .layer(from_fn_with_state(service.clone(), admit))
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .with_state(service);
    // outside of the check, since a browser asks for permission without the key
    if cors { app.layer(tower_http::cors::CorsLayer::permissive()) } else { app }
}

/// A number that does not come twice.
fn unique() -> u64 {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let time = SystemTime::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos() as u64);
    time ^ COUNT.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn error_json(status: StatusCode, why: &str) -> Value {
    let kind = if status.is_client_error() { "invalid_request_error" } else { "server_error" };
    json!({"error": {"message": why, "type": kind, "code": status.as_u16()}})
}

fn error(status: StatusCode, why: impl AsRef<str>) -> Response {
    (status, Json(error_json(status, why.as_ref()))).into_response()
}

fn is_loopback(host: &str) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost") || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Whether a request was addressed to this machine by a name of its own. A web page can point a name of its own at
/// 127.0.0.1 and would otherwise be let in without a key.
fn names_loopback(headers: &HeaderMap) -> bool {
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or_default();
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or_default(),
        None => host.rsplit_once(':').map_or(host, |(name, _)| name),
    };
    is_loopback(name)
}

/// Compares in a time that does not tell where the difference is.
fn has_key(headers: &HeaderMap, key: &str) -> bool {
    let given = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok());
    let Some(given) = given.and_then(|v| v.trim().strip_prefix("Bearer ")) else { return false };
    let given = given.as_bytes();
    let differences = key.bytes().enumerate().map(|(i, b)| b ^ given.get(i).copied().unwrap_or(0));
    std::hint::black_box(differences.fold(0, |all, d| all | d)) == 0 && key.len() == given.len()
}

async fn admit(State(service): State<Arc<Service>>, request: Request, next: Next) -> Response {
    let options = &service.options;
    match &options.api_key {
        Some(key) if !has_key(request.headers(), key) => return error(StatusCode::UNAUTHORIZED, "a wrong API key"),
        None if !options.open && !names_loopback(request.headers()) => {
            return error(StatusCode::FORBIDDEN, "without an API key only localhost, 127.0.0.1 and [::1] are answered");
        }
        _ => next.run(request).await,
    }
}

async fn models(State(service): State<Arc<Service>>) -> Json<Value> {
    let readers = service.format.readers();
    let films = readers.images.is_some_and(|reader| reader.films());
    let more = [("image", readers.images.is_some()), ("audio", readers.sounds.is_some()), ("video", films)];
    let kinds: Vec<&str> = ["text"].into_iter().chain(more.iter().filter(|m| m.1).map(|m| m.0)).collect();
    let gives = match () {
        () if service.format.decisions().is_some() => vec!["decisions"],
        () if service.format.speaker().is_some() => vec!["text", "audio"],
        () => vec!["text"],
    };
    let model = json!({
        "id": service.options.name,
        "object": "model",
        "created": 0,
        "owned_by": "monopoly",
        "context_length": service.context,
        "architecture": {"input_modalities": kinds, "output_modalities": gives},
    });
    Json(json!({"object": "list", "data": [model]}))
}

/// Whether the body is declared as JSON. A web page cannot do that without asking the server for permission first.
fn is_json(headers: &HeaderMap) -> bool {
    let kind = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or_default();
    let kind = kind.split(';').next().unwrap_or_default().trim().to_ascii_lowercase();
    kind == "application/json" || (kind.starts_with("application/") && kind.ends_with("+json"))
}

async fn read_body(body: Body, most: usize) -> Result<Vec<u8>, Response> {
    let mut pieces = body.into_data_stream();
    let mut bytes = Vec::new();
    while let Some(piece) = pieces.next().await {
        let piece = piece.map_err(|_| error(StatusCode::BAD_REQUEST, "the request did not arrive whole"))?;
        if bytes.len() + piece.len() > most {
            return Err(error(StatusCode::PAYLOAD_TOO_LARGE, format!("a request of more than {most} bytes")));
        }
        bytes.extend_from_slice(&piece);
    }
    Ok(bytes)
}

async fn answer(State(service): State<Arc<Service>>, headers: HeaderMap, body: Body, chat: bool) -> Response {
    try_answer(service, headers, body, chat).await.unwrap_or_else(|error| error)
}

/// The body of a request, and its place among those that are taken at once.
async fn take(
    service: &Service,
    headers: &HeaderMap,
    body: Body,
) -> Result<(Vec<u8>, OwnedSemaphorePermit), Response> {
    if !is_json(headers) {
        return Err(error(StatusCode::UNSUPPORTED_MEDIA_TYPE, "the Content-Type is not application/json"));
    }
    let busy = || error(StatusCode::SERVICE_UNAVAILABLE, "too many requests are waiting already");
    let body = {
        let _reading = service.bodies.try_acquire().map_err(|_| busy())?;
        let films = service.format.images().is_some_and(|reader| reader.films());
        let most = (if films { BODY_BYTES_FILMS } else { BODY_BYTES }).max(16 * service.context);
        let late = |_| error(StatusCode::REQUEST_TIMEOUT, "the request took too long to arrive");
        tokio::time::timeout(BODY_TIME, read_body(body, most)).await.map_err(late)??
    };
    // only now, so that slow senders do not take the places of others
    let place = service.places.clone().try_acquire_owned().map_err(|_| busy())?;
    Ok((body, place))
}

/// Do what a request needs before the GPU, on a thread that may take its time.
async fn prepare<T: Send + 'static>(
    body: Vec<u8>,
    read: impl FnOnce(&Value) -> Result<T> + Send + 'static,
) -> Result<T, Response> {
    let read = move || read(&serde_json::from_slice(&body).context("the request is not JSON")?);
    let failed = |_| error(StatusCode::INTERNAL_SERVER_ERROR, "the request could not be prepared");
    let read = tokio::task::spawn_blocking(read).await.map_err(failed)?;
    read.map_err(|e| error(StatusCode::BAD_REQUEST, format!("{e:#}")))
}

fn send(service: &Service, job: Job) -> Result<(), Response> {
    service.jobs.send(job).map_err(|_| error(StatusCode::SERVICE_UNAVAILABLE, "the server is ending"))
}

async fn decide(State(service): State<Arc<Service>>, headers: HeaderMap, body: Body) -> Response {
    try_decide(service, headers, body).await.unwrap_or_else(|error| error)
}

async fn try_decide(service: Arc<Service>, headers: HeaderMap, body: Body) -> Result<Response, Response> {
    if service.format.decisions().is_none() {
        return Err(error(StatusCode::NOT_IMPLEMENTED, "this model writes, it does not answer questions by itself"));
    }
    let (body, place) = take(&service, &headers, body).await?;
    let shared = service.clone();
    let ask = move |body: &Value| shared.format.decisions().expect("checked above").ask(body, shared.context);
    let asked = prepare(body, ask).await?;
    let (tokens, (out, answers)) = (asked.tokens(), oneshot::channel());
    send(&service, Job::Decide(Question { asked, out, _place: place }))?;
    let failed = |why: &str| error(StatusCode::INTERNAL_SERVER_ERROR, why);
    let answers = answers.await.map_err(|_| failed("the server is ending"))?;
    let answers = answers.map_err(|e| failed(&format!("{e:#}")))?;
    let usage = json!({"input_tokens": tokens, "output_tokens": 0});
    Ok(Json(json!({"model": service.options.name, "answers": answers, "usage": usage})).into_response())
}

async fn say(State(service): State<Arc<Service>>, headers: HeaderMap, body: Body) -> Response {
    try_say(service, headers, body).await.unwrap_or_else(|error| error)
}

async fn try_say(service: Arc<Service>, headers: HeaderMap, body: Body) -> Result<Response, Response> {
    if service.format.speaker().is_none() {
        let why = "this model cannot speak, or it was loaded without its voice (--images)";
        return Err(error(StatusCode::NOT_IMPLEMENTED, why));
    }
    let (body, place) = take(&service, &headers, body).await?;
    let (out, from) = mpsc::unbounded_channel();
    let shared = service.clone();
    let (job, form) = prepare(body, move |body| speech::read(&shared, body, out, place)).await?;
    send(&service, Job::Write(Box::new(job)))?;
    Ok(speech::send(form, from).await)
}

async fn try_answer(service: Arc<Service>, headers: HeaderMap, body: Body, chat: bool) -> Result<Response, Response> {
    if service.format.decisions().is_some() {
        return Err(error(StatusCode::NOT_IMPLEMENTED, "this model answers questions, at /v1/systemone"));
    }
    let (body, place) = take(&service, &headers, body).await?;
    let (out, from) = mpsc::unbounded_channel();
    let shared = service.clone();
    let (job, form) = prepare(body, move |body| request::read(&shared, body, chat, out, place)).await?;
    send(&service, Job::Write(Box::new(job)))?;
    let reply = Reply {
        form,
        id: format!("{}-{:016x}", if chat { "chatcmpl" } else { "cmpl" }, unique()),
        created: SystemTime::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_secs()),
        model: service.options.name.clone(),
        memory: service.memory.clone(),
    };
    Ok(reply.send(from).await)
}

#[cfg(test)]
mod tests;
