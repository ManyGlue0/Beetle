//! The loop that runs the model. Requests take free streams between two passes, and all streams write together.

use std::cmp::Reverse;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

use anyhow::{Result, anyhow};
use monopoly_core::{Sampling, Tokenizer};
use monopoly_runtime::{Aloud, Asked, Drafted, Input, Markers, Model, Row};
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, oneshot};

use crate::answer::{Answer, Done, Next, Out};

/// A request, ready for the model.
pub enum Job {
    Write(Box<Writing>),
    Decide(Question),
}

/// Questions to a model that answers those.
pub struct Question {
    pub asked: Asked,
    pub out: oneshot::Sender<Result<Value>>,
    /// Its place among the requests the server takes at once.
    pub _place: OwnedSemaphorePermit,
}

/// A request for something to write.
pub struct Writing {
    pub prompt: Input,
    pub sampling: Sampling,
    pub aloud: Option<Aloud>,
    pub answer: Answer,
    /// Its place among the requests the server takes at once.
    pub _place: OwnedSemaphorePermit,
}

/// A request on a stream.
struct Active {
    job: Box<Writing>,
    prompt: usize,
    log: Log,
}

pub struct Worker<'a> {
    pub model: &'a mut dyn Model,
    pub tokenizer: &'a Tokenizer,
    pub markers: &'a Markers,
    /// Tell on the console what every request took.
    pub log: bool,
    /// Set when the server is to end.
    pub ending: &'a AtomicBool,
}

impl Worker<'_> {
    /// Work until nobody can send a job any more.
    pub fn run(&mut self, jobs: &Receiver<Job>) {
        let n = self.model.streams();
        let mut streams: Vec<Option<Active>> = (0..n).map(|_| None).collect();
        let mut used = vec![0; n];
        let mut clock = 0u64;
        loop {
            while streams.iter().any(Option::is_none) {
                let job = if streams.iter().all(Option::is_none) {
                    let Some(job) = self.wait(jobs) else { return };
                    job
                } else {
                    match jobs.try_recv() {
                        Ok(job) => job,
                        Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                    }
                };
                let job = match job {
                    Job::Write(job) => job,
                    Job::Decide(question) => {
                        self.decide(question);
                        continue;
                    }
                };
                // where the least has to be read, or else on the stream left alone for the longest time
                let free = (0..n).filter(|&s| streams[s].is_none());
                let known = |s: usize| self.model.reusable(s, &job.prompt);
                let s = free.max_by_key(|&s| (known(s), Reverse(used[s]))).expect("one is free");
                clock += 1;
                used[s] = clock;
                streams[s] = self.begin(s, job);
            }
            self.pass(&mut streams);
        }
    }

    fn decide(&mut self, question: Question) {
        let Question { asked, out, .. } = question;
        if out.is_closed() {
            return;
        }
        let (start, tokens) = (Instant::now(), asked.tokens());
        let answers = match self.ending.load(Ordering::Relaxed) {
            true => Err(anyhow!("the server is ending")),
            false => self.model.decide(&asked.readings).map(asked.answers),
        };
        if self.log {
            match &answers {
                Ok(_) => println!("{} questions: {tokens} tokens, {:.1} ms", now(), start.elapsed().as_secs_f64() * 1e3),
                Err(e) => println!("{} failed: {e:#}", now()),
            }
        }
        let _ = out.send(answers);
    }

    /// The next job. The model goes on loading until there is one.
    fn wait(&mut self, jobs: &Receiver<Job>) -> Option<Job> {
        loop {
            match jobs.try_recv() {
                Ok(job) => return Some(job),
                Err(TryRecvError::Disconnected) => return None,
                // if that fails, so will the next request, which can say so
                Err(TryRecvError::Empty) if self.model.warm().unwrap_or(false) => {}
                Err(TryRecvError::Empty) => return jobs.recv().ok(),
            }
        }
    }

    fn begin(&mut self, stream: usize, job: Box<Writing>) -> Option<Active> {
        // what drafting did before belongs to others
        self.model.drafted(stream);
        let n = job.prompt.len();
        self.read(stream, Active { job, prompt: n, log: Log::new() }, true)
    }

    /// Read the request's prompt and take the token after it. Returns the request if it goes on. `first`: nothing of
    /// the answer is in the prompt yet.
    fn read(&mut self, stream: usize, mut active: Active, first: bool) -> Option<Active> {
        if self.ending.load(Ordering::Relaxed) {
            return self.fail(active, "the server is ending");
        }
        let answer = &mut active.job.answer;
        let mask = match answer.constraint.as_mut().map_or(Ok(None), |c| c.mask()) {
            Ok(mask) => mask,
            Err(e) => return self.fail(active, &format!("{e:#}")),
        };
        let most = answer.most - answer.tokens;
        let aloud = active.job.aloud;
        let row = Row { stream, sampling: &active.job.sampling, allowed: mask.as_deref(), aloud, most };
        let wanted = || !answer.out.is_closed() && !self.ending.load(Ordering::Relaxed);
        if !wanted() {
            return None;
        }
        // the next prompt of a conversation goes on from this one, not from one with a piece of the answer
        let begun = match self.model.begin(row, &active.job.prompt, first, &mut |_| wanted()) {
            Ok(Some(begun)) => begun,
            Ok(None) => return self.fail(active, "nobody waits for the answer"),
            Err(e) => return self.fail(active, &format!("{e:#}")),
        };
        if first {
            active.log.begun = Some((Instant::now(), begun.reused));
            let _ = active.job.answer.out.send(Out::Begun { prompt: active.prompt, cached: begun.reused });
        }
        let next = self.take(stream, &mut active, begun.token);
        self.go_on(stream, active, begun.token, next)
    }

    /// Take the last token of a stream, or what it has said.
    fn take(&mut self, stream: usize, active: &mut Active, token: u32) -> Result<Next> {
        let answer = &mut active.job.answer;
        let Some(aloud) = active.job.aloud else { return answer.push(self.tokenizer, token) };
        let spoken = self.model.spoken(stream);
        if spoken.codes.is_empty() {
            return answer.push(self.tokenizer, token);
        }
        Ok(answer.hear(token, spoken, matches!(aloud, Aloud::Only(_))))
    }

    /// One pass over all streams that write.
    fn pass(&mut self, streams: &mut [Option<Active>]) {
        let mut rows = Vec::new();
        for (s, place) in streams.iter_mut().enumerate() {
            let Some(active) = place else { continue };
            match active.job.answer.constraint.as_mut().map_or(Ok(None), |c| c.mask()) {
                Ok(mask) => rows.push((s, active.job.sampling, mask)),
                Err(e) => {
                    let active = place.take().expect("it was there");
                    self.fail(active, &format!("{e:#}"));
                }
            }
        }
        if rows.is_empty() {
            return;
        }
        let row = |(s, sampling, mask): &'_ (usize, Sampling, Option<Vec<u32>>)| {
            let job = &streams[*s].as_ref().expect("it writes").job;
            (*s, *sampling, mask.clone(), job.aloud, job.answer.most - job.answer.tokens)
        };
        let rows: Vec<_> = rows.iter().map(row).collect();
        let given: Vec<Row> = rows
            .iter()
            .map(|(stream, sampling, mask, aloud, most)| Row {
                stream: *stream,
                sampling,
                allowed: mask.as_deref(),
                aloud: *aloud,
                most: *most,
            })
            .collect();
        let mut last: Vec<Option<(u32, Result<Next>)>> = rows.iter().map(|_| None).collect();
        let tokenizer = self.tokenizer;
        let result = self.model.decode(&given, &mut |i, token| {
            if given[i].aloud.is_some() {
                // what it said can only be asked for after the pass, which gives it one token
                last[i] = Some((token, Ok(Next::More)));
                return false;
            }
            let answer = &mut streams[given[i].stream].as_mut().expect("it writes").job.answer;
            let next = answer.push(tokenizer, token);
            let more = matches!(next, Ok(Next::More));
            last[i] = Some((token, next));
            more
        });
        if let Err(e) = result {
            for row in &given {
                let active = streams[row.stream].take().expect("it writes");
                self.fail(active, &format!("{e:#}"));
            }
            return;
        }
        for (row, last) in given.iter().zip(&mut last).filter(|(row, _)| row.aloud.is_some()) {
            if let Some((token, next)) = last {
                *next = self.take(row.stream, streams[row.stream].as_mut().expect("it writes"), *token);
            }
        }
        let ending = self.ending.load(Ordering::Relaxed);
        for (row, last) in given.iter().zip(last) {
            let place = &mut streams[row.stream];
            if ending {
                self.fail(place.take().expect("it writes"), "the server is ending");
            } else if let Some((token, next)) = last
                && !matches!(next, Ok(Next::More))
            {
                *place = self.go_on(row.stream, place.take().expect("it writes"), token, next);
            }
        }
    }

    /// Do what the last token of a request asks for. Returns the request if it goes on.
    fn go_on(&mut self, stream: usize, mut active: Active, token: u32, next: Result<Next>) -> Option<Active> {
        match next {
            Err(e) => self.fail(active, &format!("{e:#}")),
            Ok(Next::More) => Some(active),
            Ok(Next::Done) => self.done(stream, active),
            Ok(Next::Close) => {
                let close = self.markers.closing(active.job.answer.free);
                active.job.prompt.tokens = [self.model.tokens(stream), &[token], &close].concat();
                active.job.answer.closed = true;
                // it would open it again right away
                active.job.sampling.ban = self.markers.think;
                for token in close {
                    match active.job.answer.push(self.tokenizer, token) {
                        Ok(Next::Done) => return self.done(stream, active),
                        Err(e) => return self.fail(active, &format!("{e:#}")),
                        Ok(_) => {}
                    }
                }
                self.read(stream, active, false)
            }
        }
    }

    fn done(&mut self, stream: usize, mut active: Active) -> Option<Active> {
        // afterwards a client that has its answer is gone too
        let gone = active.job.answer.out.is_closed();
        let done = active.job.answer.done();
        if self.log {
            println!("{}", Line { active: &active, done, gone, drafted: self.model.drafted(stream) });
        }
        None
    }

    fn fail(&self, active: Active, why: &str) -> Option<Active> {
        let out = &active.job.answer.out;
        if self.log {
            println!("{} failed: {why}", now());
        }
        let _ = out.send(Out::Failed(why.to_owned()));
        None
    }
}

/// When things happened to a request.
struct Log {
    start: Instant,
    /// When its prompt had been read, and how much of it did not have to be.
    begun: Option<(Instant, usize)>,
}

impl Log {
    fn new() -> Self {
        Self { start: Instant::now(), begun: None }
    }
}

fn now() -> impl fmt::Display {
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S")
}

/// What the console tells about a request.
struct Line<'a> {
    active: &'a Active,
    done: Done,
    /// The client did not wait for the end.
    gone: bool,
    drafted: Drafted,
}

impl fmt::Display for Line<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let Active { job, prompt, log } = self.active;
        let (begun, cached) = log.begun.unwrap_or((Instant::now(), 0));
        let (reading, writing) = ((begun - log.start).as_secs_f64(), begun.elapsed().as_secs_f64());
        write!(f, "{} prompt: {prompt} tokens", now())?;
        if cached > 0 {
            write!(f, ", {cached} known")?;
        }
        if cached < *prompt {
            write!(f, ", {:.0} tok/s", (prompt - cached) as f64 / reading.max(1e-9))?;
        }
        write!(f, "; output: {} tokens", self.done.tokens)?;
        // the first one comes with the prompt
        if self.done.tokens > 1 {
            write!(f, ", {:.1} tok/s", (self.done.tokens - 1) as f64 / writing.max(1e-9))?;
        }
        if self.drafted.drafts > 0 {
            let share = self.drafted.accepted as f64 / self.drafted.drafts as f64;
            write!(f, ", {:.0}% of the drafts right", 100.0 * share)?;
        }
        let end = match () {
            () if self.gone => "the client went away",
            () if job.answer.looped => "its reasoning was closed, it went in circles",
            () if job.answer.closed => "its reasoning was closed, it reached its limit",
            () => return write!(f, "; {}", self.done.finish),
        };
        write!(f, "; {}; {end}", self.done.finish)
    }
}
