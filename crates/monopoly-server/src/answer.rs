//! One answer being written: from its tokens to what the client gets.

use std::collections::HashMap;

use anyhow::Result;
use monopoly_core::Tokenizer;
use monopoly_core::chat::{Event, Utf8Stream};
use monopoly_runtime::{Answer as Record, AnswerParser, Spoken};
use tokio::sync::mpsc::UnboundedSender;

use crate::constraint::Constraint;

/// What the client gets, in this order.
#[derive(Debug, PartialEq)]
pub enum Out {
    Begun { prompt: usize, cached: usize },
    Event(Event),
    /// A piece of speech.
    Said(Vec<f32>),
    /// The whole answer, if it was spoken, to go on from later.
    Record(Vec<u8>),
    Done(Done),
    Failed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Done {
    /// Why it ended, in the API's words.
    pub finish: &'static str,
    pub tokens: usize,
    /// How many of them were reasoning.
    pub thought: usize,
    /// How many were moments of speech.
    pub said: usize,
}

/// What a token means for the ones after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    More,
    /// The reasoning has to be closed now.
    Close,
    Done,
}

pub enum Reader {
    Chat(Box<dyn AnswerParser>),
    /// Only text, up to one of these tokens.
    Text { ends: Vec<u32>, text: Utf8Stream },
}

pub struct Answer {
    pub out: UnboundedSender<Out>,
    pub reader: Reader,
    pub constraint: Option<Constraint>,
    /// Tokens it may have.
    pub most: usize,
    pub tokens: usize,
    /// Tokens of reasoning it may have, and has.
    pub budget: Option<usize>,
    pub thought: usize,
    pub guard: Option<LoopGuard>,
    pub looped: bool,
    /// The reasoning was closed for the model.
    pub closed: bool,
    pub stop: Vec<String>,
    /// Text that may be the start of a stop string.
    pub held: String,
    pub called: bool,
    /// It may consist of something else than text: a tool call, or what a constraint asks for.
    pub free: bool,
    pub finish: Option<&'static str>,
    /// The answer so far, if it is spoken.
    pub record: Option<Record>,
    pub said: usize,
}

impl Answer {
    /// One of nothing but tokens, up to so many.
    pub fn new(out: UnboundedSender<Out>, reader: Reader, most: usize) -> Self {
        Self {
            out,
            reader,
            constraint: None,
            most,
            tokens: 0,
            budget: None,
            thought: 0,
            guard: None,
            looped: false,
            closed: false,
            stop: Vec::new(),
            held: String::new(),
            called: false,
            free: false,
            finish: None,
            record: None,
            said: 0,
        }
    }

    /// Take a moment of speech, which has come in place of `token`. `only`: there is nothing else in the answer.
    pub fn hear(&mut self, token: u32, spoken: Spoken, only: bool) -> Next {
        self.tokens += 1;
        self.said += 1;
        if let Some(record) = &mut self.record {
            record.speak(token, &spoken.codes);
        }
        if !spoken.samples.is_empty() {
            let _ = self.out.send(Out::Said(spoken.samples));
        }
        if only && spoken.ended {
            self.finish = Some("stop");
        }
        let done = self.finish.is_some() || self.tokens >= self.most || self.out.is_closed();
        if done { Next::Done } else { Next::More }
    }

    pub fn thinking(&self) -> bool {
        matches!(&self.reader, Reader::Chat(parser) if parser.thinking())
    }

    /// Take a token, chosen by the model or for it.
    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> Result<Next> {
        self.tokens += 1;
        let was_thinking = self.thinking();
        let events = match &mut self.reader {
            Reader::Chat(parser) => parser.push(token),
            Reader::Text { ends, .. } if ends.contains(&token) => vec![Event::End],
            Reader::Text { text, .. } => vec![Event::Text(text.push(&tokenizer.token_bytes(token)))],
        };
        let thinking = self.thinking();
        if was_thinking && thinking {
            self.thought += 1;
            if let Some(guard) = &mut self.guard {
                self.looped |= guard.push(tokenizer, token);
            }
        }
        if let Some(constraint) = &mut self.constraint {
            constraint.push(token)?;
        }
        if let Some(record) = self.record.as_mut().filter(|_| !events.contains(&Event::End)) {
            record.write(token);
        }
        for event in events {
            self.give(event);
            if self.finish.is_some() {
                return Ok(Next::Done);
            }
        }
        if self.tokens >= self.most || self.out.is_closed() {
            return Ok(Next::Done);
        }
        let spent = self.looped || self.budget.is_some_and(|most| self.thought >= most);
        Ok(if thinking && spent && !self.closed { Next::Close } else { Next::More })
    }

    fn give(&mut self, event: Event) {
        match event {
            Event::Text(text) => {
                self.held += &text;
                if let Some(at) = self.stop.iter().filter_map(|s| self.held.find(s.as_str())).min() {
                    self.held.truncate(at);
                    self.finish = Some("stop");
                }
                let sure = if self.finish.is_some() { self.held.len() } else { self.sure() };
                let rest = self.held.split_off(sure);
                self.send_text(rest);
            }
            Event::End => {
                self.send_text(String::new());
                self.finish = Some(if self.called { "tool_calls" } else { "stop" });
            }
            Event::Reasoning(_) => self.send(event),
            Event::Call(_) | Event::BadCall(_) => {
                self.send_text(String::new());
                match event {
                    // better seen than lost
                    Event::BadCall(text) => self.send(Event::Text(text)),
                    call => {
                        self.called = true;
                        self.send(call);
                    }
                }
            }
        }
    }

    /// How much of the text held cannot belong to a stop string any more.
    fn sure(&self) -> usize {
        let held = self.held.as_str();
        let starts = held.char_indices().map(|(at, _)| at);
        let open = |&at: &usize| self.stop.iter().any(|s| s.starts_with(&held[at..]));
        starts.into_iter().find(open).unwrap_or(held.len())
    }

    /// Send the text held and hold `rest` instead.
    fn send_text(&mut self, rest: String) {
        let text = std::mem::replace(&mut self.held, rest);
        if !text.is_empty() {
            self.send(Event::Text(text));
        }
    }

    fn send(&self, event: Event) {
        // a client that has gone is noticed in `push`
        let _ = self.out.send(Out::Event(event));
    }

    /// Give what is left, and the end.
    pub fn done(&mut self) -> Done {
        if self.finish.is_none() {
            let left = match &mut self.reader {
                Reader::Chat(parser) => parser.finish(),
                Reader::Text { text, .. } => vec![Event::Text(text.finish())],
            };
            left.into_iter().for_each(|event| self.give(event));
            self.send_text(String::new());
        }
        let finish = self.finish.unwrap_or("length");
        if let Some(record) = self.record.take().filter(Record::is_spoken) {
            let _ = self.out.send(Out::Record(record.to_bytes()));
        }
        let done = Done { finish, tokens: self.tokens, thought: self.thought, said: self.said };
        let _ = self.out.send(Out::Done(done));
        done
    }
}

/// Notices reasoning that repeats itself word for word, as models do at low temperatures: its last `WINDOW` bytes were
/// there `REPEATS` times. The window is measured in text, because a short pattern quoted three times can be dozens of
/// tokens and is no loop. Neither is what the model was given and quotes again and again, such as code under review.
pub struct LoopGuard {
    /// What the model was given to read.
    given: String,
    /// The tokens of the reasoning and their lengths in bytes.
    tokens: Vec<u32>,
    lengths: Vec<usize>,
    seen: HashMap<u64, u32>,
}

impl LoopGuard {
    const WINDOW: usize = 200;
    const REPEATS: u32 = 3;

    pub fn new(given: String) -> Self {
        Self { given, tokens: Vec::new(), lengths: Vec::new(), seen: HashMap::new() }
    }

    /// Take a token of the reasoning. Returns whether it loops.
    fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> bool {
        let Some(start) = self.repeated(token, tokenizer.token_bytes(token).len()) else { return false };
        !self.given.contains(&tokenizer.decode(&self.tokens[start..]))
    }

    /// Where the window starts, once it has been there often enough.
    fn repeated(&mut self, token: u32, bytes: usize) -> Option<usize> {
        self.tokens.push(token);
        self.lengths.push(bytes);
        let mut covered = 0;
        let start = self.lengths.iter().rposition(|n| {
            covered += n;
            covered >= Self::WINDOW
        })?;
        // FNV-1a
        let mix = |h: u64, &t: &u32| (h ^ u64::from(t)).wrapping_mul(0x100_0000_01b3);
        let hash = self.tokens[start..].iter().fold(0xcbf2_9ce4_8422_2325, mix);
        let count = self.seen.entry(hash).or_default();
        *count += 1;
        (*count >= Self::REPEATS).then_some(start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loops_are_noticed() {
        let mut guard = LoopGuard::new(String::new());
        // tokens of 10 bytes, so 20 to a window, in a circle of 7
        let noticed = (0..200).position(|i| guard.repeated(i % 7, 10).is_some());
        assert_eq!(noticed, Some(19 + 2 * 7));
        let mut guard = LoopGuard::new(String::new());
        assert!((0..500).all(|i| guard.repeated(i, 10).is_none()));
    }

    fn answer(stop: &[&str]) -> (Answer, tokio::sync::mpsc::UnboundedReceiver<Out>) {
        let (out, client) = tokio::sync::mpsc::unbounded_channel();
        let reader = Reader::Text { ends: vec![], text: Utf8Stream::default() };
        let stop = stop.iter().map(|s| s.to_string()).collect();
        let answer = Answer { stop, ..Answer::new(out, reader, 100) };
        (answer, client)
    }

    /// The pieces of text a client gets, and the reason for the end.
    fn given(stop: &[&str], pieces: &[&str], end: bool) -> (Vec<String>, &'static str) {
        let (mut a, mut client) = answer(stop);
        for piece in pieces {
            if a.finish.is_none() {
                a.give(Event::Text(piece.to_string()));
            }
        }
        if end && a.finish.is_none() {
            a.give(Event::End);
        }
        let finish = a.done().finish;
        let mut texts = Vec::new();
        while let Ok(out) = client.try_recv() {
            if let Out::Event(Event::Text(text)) = out {
                texts.push(text);
            }
        }
        (texts, finish)
    }

    #[test]
    fn stop_strings() {
        let texts = |t: &[&str]| t.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(given(&[], &["a", "é"], true), (texts(&["a", "é"]), "stop"));
        assert_eq!(given(&["END"], &["a E", "N", "D b"], true), (texts(&["a "]), "stop"));
        // what could have been one is given as soon as it is not
        assert_eq!(given(&["END"], &["a E", "N", "é"], true), (texts(&["a ", "ENé"]), "stop"));
        assert_eq!(given(&["END"], &["a EN"], true), (texts(&["a ", "EN"]), "stop"));
        assert_eq!(given(&["END"], &["a EN"], false), (texts(&["a ", "EN"]), "length"));
        assert_eq!(given(&["bc", "b"], &["a", "bc"], true), (texts(&["a"]), "stop"));
    }
}
