//! Requests as the OpenAI API writes them.

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::Sampling;
use monopoly_core::chat::{Effort, Message, Role, Utf8Stream, python_json};
use monopoly_core::sampling::MAX_WINDOW;
use monopoly_runtime::{Input, Markers};
use serde_json::{Value, json};
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::mpsc::UnboundedSender;

use crate::Service;
use crate::answer::{Answer, LoopGuard, Out, Reader};
use crate::constraint::{Constraint, Grammars};
use crate::speech::{self, Format};
use crate::worker::Writing;

/// How the client wants its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Form {
    pub chat: bool,
    pub stream: bool,
    /// Tell what it took at the end of a stream too.
    pub usage: bool,
    /// The answer is spoken too, in this format.
    pub speech: Option<Format>,
}

/// Tokens of a completion if the request does not say, as in the OpenAI API.
const COMPLETION: usize = 16;

/// A field that is there and not null.
pub fn field<'a>(body: &'a Value, key: &str) -> Option<&'a Value> {
    body.get(key).filter(|v| !v.is_null())
}

pub fn number(body: &Value, key: &str) -> Result<Option<f32>> {
    let value = |v: &Value| v.as_f64().map(|v| v as f32).filter(|v| v.is_finite());
    field(body, key).map(|v| value(v).with_context(|| format!("{key} is not a number"))).transpose()
}

pub fn count(body: &Value, key: &str) -> Result<Option<usize>> {
    let value = |v: &Value| v.as_u64().map(|v| v as usize);
    field(body, key).map(|v| value(v).with_context(|| format!("{key} is not a whole number"))).transpose()
}

pub fn flag(body: &Value, key: &str) -> Result<Option<bool>> {
    field(body, key).map(|v| v.as_bool().with_context(|| format!("{key} is neither true nor false"))).transpose()
}

fn list<'a>(body: &'a Value, key: &str) -> Result<&'a [Value]> {
    let value = |v: &'a Value| v.as_array().map(Vec::as_slice).with_context(|| format!("{key} is not a list"));
    field(body, key).map_or(Ok(&[]), value)
}

fn sampling(body: &Value, defaults: &Sampling, seed: Option<u64>) -> Result<Sampling> {
    let mut s = *defaults;
    let set = |to: &mut f32, key: &str| -> Result<()> {
        *to = number(body, key)?.unwrap_or(*to);
        Ok(())
    };
    set(&mut s.temperature, "temperature")?;
    set(&mut s.top_p, "top_p")?;
    set(&mut s.min_p, "min_p")?;
    set(&mut s.presence_penalty, "presence_penalty")?;
    set(&mut s.frequency_penalty, "frequency_penalty")?;
    set(&mut s.repeat_penalty, "repetition_penalty")?;
    set(&mut s.repeat_penalty, "repeat_penalty")?;
    ensure!(s.repeat_penalty > 0.0, "repeat_penalty must be more than 0");
    // some clients write -1 for all of them
    let all = |key: &str| field(body, key).is_some_and(|v| v.as_i64() == Some(-1));
    s.top_k = if all("top_k") { 0 } else { count(body, "top_k")?.map_or(s.top_k, |k| k.min(1 << 30) as u32) };
    s.window = if all("repeat_last_n") { MAX_WINDOW } else { count(body, "repeat_last_n")?.unwrap_or(s.window) };
    s.seed = field(body, "seed").and_then(Value::as_i64).map(|v| v as u64).or(seed).unwrap_or_else(crate::unique);
    Ok(s)
}

fn stop(body: &Value) -> Result<Vec<String>> {
    let strings = match field(body, "stop") {
        None => return Ok(Vec::new()),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(all)) => {
            let text = |v: &Value| v.as_str().map(str::to_owned);
            all.iter().map(text).collect::<Option<_>>().context("stop has other than text")?
        }
        _ => bail!("stop is neither text nor a list of texts"),
    };
    ensure!(strings.len() <= 16 && strings.iter().all(|s| s.len() <= 256), "stop: at most 16 texts of 256 bytes");
    Ok(strings.into_iter().filter(|s| !s.is_empty()).collect())
}

/// The effort a request asks for in one of the ways clients have, if it does.
fn effort(body: &Value) -> Result<Option<Effort>> {
    let template = &body["chat_template_kwargs"];
    let named = field(body, "reasoning_effort").or(field(&body["reasoning"], "effort"));
    if let Some(name) = named.or(field(template, "reasoning_effort")) {
        // some clients of Inkling write its efforts as the numbers they stand for
        return Ok(Some(match name.as_f64() {
            Some(n) if n == 0.0 => Effort::Off,
            Some(n) if n > 0.0 && n <= 0.2 => Effort::Low,
            Some(n) if n > 0.2 && n <= 0.7 => Effort::Medium,
            Some(n) if n > 0.7 && n <= 0.9 => Effort::High,
            Some(n) if n > 0.9 && n <= 1.0 => Effort::Xhigh,
            Some(n) => bail!("reasoning_effort {n} is not between 0 and 1"),
            None => name.as_str().context("reasoning_effort is not text")?.parse().context("reasoning_effort")?,
        }));
    }
    Ok(if flag(template, "enable_thinking")? == Some(false) { Some(Effort::Off) } else { None })
}

/// The schema the answer has to follow, if any.
fn schema(body: &Value) -> Result<Option<Value>> {
    let Some(format) = field(body, "response_format") else { return Ok(None) };
    match format["type"].as_str() {
        None | Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") => {
            Ok(Some(field(&format["json_schema"], "schema").context("response_format without a schema")?.clone()))
        }
        Some(other) => bail!("response_format of type `{other}`; there are text, json_object and json_schema"),
    }
}

fn tool_name(tool: &Value) -> Option<&str> {
    tool.get("function").unwrap_or(tool)["name"].as_str()
}

/// The tools the model is offered, and whether it has to call one.
fn tools(body: &Value) -> Result<(Vec<Value>, bool)> {
    let all = list(body, "tools")?;
    ensure!(all.iter().all(|tool| tool_name(tool).is_some()), "a tool without a name");
    let must = |tools: Vec<Value>| {
        ensure!(!tools.is_empty(), "tool_choice asks for a tool that is not there");
        Ok((tools, true))
    };
    match field(body, "tool_choice") {
        None => Ok((all.to_vec(), false)),
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" => Ok((all.to_vec(), false)),
            "none" => Ok((Vec::new(), false)),
            "required" => must(all.to_vec()),
            other => bail!("tool_choice `{other}`; there are auto, none, required and a function"),
        },
        Some(choice) => {
            let name = tool_name(choice).context("tool_choice without a function")?;
            must(all.iter().filter(|tool| tool_name(tool) == Some(name)).cloned().collect())
        }
    }
}

fn completion_prompt(service: &Service, body: &Value) -> Result<Input> {
    let prompt = match field(body, "prompt").context("no prompt")? {
        Value::Array(all) if all.len() == 1 && !all[0].is_number() => &all[0],
        prompt => prompt,
    };
    let token = |v: &Value| v.as_u64().filter(|&t| t < service.tokenizer.n_vocab() as u64).map(|t| t as u32);
    let tokens = match prompt {
        Value::String(text) => service.tokenizer.encode_start(text)?,
        Value::Array(all) => {
            all.iter().map(token).collect::<Option<Vec<_>>>().context("a prompt with an unknown token")?
        }
        _ => bail!("the prompt is neither text nor a list of tokens; there can be only one"),
    };
    Ok(tokens.into())
}

/// Everything about a request that needs no GPU.
pub fn read(
    service: &Service,
    body: &Value,
    chat: bool,
    out: UnboundedSender<Out>,
    place: OwnedSemaphorePermit,
) -> Result<(Writing, Form)> {
    ensure!(body.is_object(), "the request is not a JSON object");
    ensure!(count(body, "n")?.unwrap_or(1) == 1, "there can be only one answer (n = 1)");
    let logprobs = field(body, "logprobs").is_some_and(|v| *v != Value::Bool(false));
    ensure!(!logprobs, "logprobs are not supported");
    let bias = field(body, "logit_bias").is_some_and(|v| v.as_object().is_none_or(|m| !m.is_empty()));
    ensure!(!bias, "logit_bias is not supported");

    let (options, format) = (&service.options, &service.format);
    let (markers, n_vocab) = (format.markers(), service.tokenizer.n_vocab());
    let (mut constraint, mut budget, mut guard, mut free) = (None, None, None, false);
    let (mut aloud, mut record) = (None, None);
    let wish = if chat { speech::wish(body)? } else { None };
    let sampling = sampling(body, &options.sampling, options.seed)?;
    let (prompt, reader) = if chat {
        let can_speak = format.speaker().is_some();
        let read = |json: &Value| {
            let mut message = Message::from_json(json)?;
            service.memory.recall(json, &mut message, can_speak)?;
            Ok(message)
        };
        let mut messages = list(body, "messages")?.iter().map(read).collect::<Result<Vec<_>>>()?;
        ensure!(!messages.is_empty(), "no messages");
        let (tools, must_call) = tools(body)?;
        if let Some(wish) = &wish {
            wish.tell(service, &mut messages)?;
        }
        // a voice does not keep anybody waiting
        let usual = if wish.is_some() { format.closest_effort(Effort::Off) } else { format.default_effort() };
        let effort = effort(body)?.map_or(usual, |e| format.closest_effort(e));
        let thinking = effort != Effort::Off;
        let schema = schema(body)?;
        let mut text = format.prompt(&messages, &tools, effort)?;
        if let Some(wish) = &wish {
            ensure!(schema.is_none() && !must_call, "an answer in a certain form cannot be spoken");
            let (how, opening) = wish.open(service, &mut text, sampling.seed)?;
            (aloud, record) = (Some(how), Some(opening));
        }
        let opened = format.opened(&text);
        let markers = &Markers { may_think: markers.may_think && !opened, ..markers.clone() };
        free = schema.is_some() || !tools.is_empty();
        ensure!(schema.is_none() || !must_call, "response_format and tool_choice exclude each other here");
        if let Some(schema) = schema {
            let grammars = service.grammars.get_or_init(|| Grammars::new(&service.tokenizer, markers));
            let grammars = grammars.as_ref().map_err(|e| anyhow::anyhow!("structured output: {e:#}"))?;
            constraint = Some(Constraint::json(grammars, &schema, thinking, markers, n_vocab)?);
        } else if must_call {
            constraint = Some(Constraint::call(format.calls(&tools), thinking, markers, n_vocab));
        }
        let limit = count(body, "thinking_token_budget")?.or(count(body, "reasoning_budget")?);
        // told not to reason, a model that opens its reasoning itself may still do so
        budget = limit.or(if thinking { options.reasoning_budget } else { Some(0) });
        if options.loop_guard && thinking {
            let given = messages.iter().filter(|m| m.role != Role::Assistant).map(|m| m.text.clone());
            guard = Some(LoopGuard::new(given.chain(tools.iter().map(python_json)).collect::<Vec<_>>().join("\n")));
        }
        let prompt = Input::read(&text, &service.tokenizer, format.readers())?;
        (prompt, Reader::Chat(format.parser(&tools, effort, opened)))
    } else {
        let text = Utf8Stream::default();
        (completion_prompt(service, body)?, Reader::Text { ends: markers.ends.clone(), text })
    };

    ensure!(!prompt.is_empty(), "an empty prompt");
    let context = service.context;
    ensure!(prompt.len() <= context, "the prompt has {} tokens and the context {context}", prompt.len());
    // the last token does not have to be read
    let room = context + 1 - prompt.len();
    let most = count(body, "max_completion_tokens")?.or(count(body, "max_tokens")?);
    ensure!(most != Some(0), "max_tokens must be at least 1");
    let most = most.unwrap_or(if chat { room } else { COMPLETION }).min(room);

    let stop = stop(body)?;
    let answer = Answer { constraint, budget, guard, stop, free, record, ..Answer::new(out, reader, most) };
    let form = Form {
        chat,
        stream: flag(body, "stream")?.unwrap_or(false),
        usage: flag(&body["stream_options"], "include_usage")?.unwrap_or(false),
        speech: wish.map(|wish| wish.format),
    };
    let flows = form.speech.is_none_or(|format| !form.stream || format.flows());
    ensure!(flows, "in a stream speech can only be pcm16 or wav");
    Ok((Writing { prompt, sampling, aloud, answer, _place: place }, form))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn efforts() {
        let get = |body: Value| effort(&body).unwrap();
        assert_eq!(get(json!({})), None);
        assert_eq!(get(json!({"reasoning_effort": "none"})), Some(Effort::Off));
        assert_eq!(get(json!({"reasoning": {"effort": "medium"}})), Some(Effort::Medium));
        assert_eq!(get(json!({"reasoning_effort": 0})), Some(Effort::Off));
        assert_eq!(get(json!({"reasoning_effort": 0.5})), Some(Effort::Medium));
        assert_eq!(get(json!({"chat_template_kwargs": {"enable_thinking": false}})), Some(Effort::Off));
        assert_eq!(get(json!({"chat_template_kwargs": {"enable_thinking": true}})), None);
        assert!(effort(&json!({"reasoning_effort": "a lot"})).is_err());
        assert!(effort(&json!({"reasoning_effort": -1})).is_err());
    }

    #[test]
    fn schemas() {
        let get = |format: Value| schema(&json!({"response_format": format}));
        assert_eq!(get(Value::Null).unwrap(), None);
        assert_eq!(get(json!({"type": "text"})).unwrap(), None);
        assert_eq!(get(json!({"type": "json_object"})).unwrap(), Some(json!({"type": "object"})));
        let given = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "array"}}});
        assert_eq!(get(given).unwrap(), Some(json!({"type": "array"})));
        assert!(get(json!({"type": "json_schema"})).is_err());
        assert!(get(json!({"type": "grammar"})).is_err());
    }

    #[test]
    fn tool_choices() {
        let get = |choice: Value| {
            let all = json!([{"type": "function", "function": {"name": "a"}}, {"name": "b"}]);
            tools(&json!({"tools": all, "tool_choice": choice})).map(|(tools, must)| (tools.len(), must)).ok()
        };
        assert_eq!(get(Value::Null), Some((2, false)));
        assert_eq!(get(json!("auto")), Some((2, false)));
        assert_eq!(get(json!("none")), Some((0, false)));
        assert_eq!(get(json!("required")), Some((2, true)));
        assert_eq!(get(json!({"type": "function", "function": {"name": "b"}})), Some((1, true)));
        assert_eq!(get(json!({"type": "function", "function": {"name": "c"}})), None);
        assert_eq!(get(json!("any")), None);
        assert!(tools(&json!({"tool_choice": "required"})).is_err());
    }

    #[test]
    fn sampling_parameters() {
        let defaults = Sampling { temperature: 1.0, top_k: 20, window: 64, ..Sampling::GREEDY };
        let get = |body: Value| sampling(&body, &defaults, Some(3));
        assert_eq!(get(json!({"top_p": null})).unwrap(), Sampling { seed: 3, ..defaults });
        let s = get(json!({"temperature": 0, "top_k": -1, "repeat_last_n": -1, "seed": 9})).unwrap();
        assert_eq!((s.temperature, s.top_k, s.window, s.seed), (0.0, 0, MAX_WINDOW, 9));
        for bad in [json!({"temperature": "hot"}), json!({"repeat_penalty": 0}), json!({"top_k": -2})] {
            assert!(get(bad).is_err());
        }
    }

    #[test]
    fn stop_strings() {
        assert_eq!(stop(&json!({"stop": "x"})).unwrap(), ["x"]);
        assert_eq!(stop(&json!({"stop": ["x", "", "y"]})).unwrap(), ["x", "y"]);
        assert!(stop(&json!({"stop": 5})).is_err() && stop(&json!({"stop": [5]})).is_err());
        assert!(stop(&json!({"stop": "x".repeat(257)})).is_err());
    }
}
