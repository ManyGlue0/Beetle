//! `chat`: a conversation in the terminal.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use monopoly_core::chat::{Event, Message, Role};
use monopoly_core::{Sampling, Tokenizer};
use monopoly_qwen4::Engine;
use monopoly_qwen4::chat::{AnswerParser, Effort, next_turn, prompt};

use crate::generate::generate;

const HELP: &str = "/new starts another conversation, /exit leaves, Ctrl+C stops an answer. End a line with \\ to go \
                    on in the next one.";

static ANSWERING: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);

pub struct Chat {
    engine: Engine,
    tokenizer: Tokenizer,
    system: Option<Message>,
    effort: Effort,
    sampling: Sampling,
    draw: u64,
    /// The last answer was stopped while the model was thinking.
    thinking: bool,
}

impl Chat {
    pub fn new(
        engine: Engine,
        tokenizer: Tokenizer,
        system: Option<String>,
        effort: Effort,
        sampling: Sampling,
    ) -> Result<Self> {
        let system = system.map(|text| Message::new(Role::System, text));
        Ok(Self { engine, tokenizer, system, effort, sampling, draw: 0, thinking: false })
    }

    pub fn run(mut self) -> Result<()> {
        ctrlc::set_handler(|| {
            if ANSWERING.load(Ordering::SeqCst) {
                STOP.store(true, Ordering::SeqCst);
            } else {
                println!();
                std::process::exit(0);
            }
        })?;
        eprintln!("{HELP}");
        while let Some(text) = read_message()? {
            match text.trim() {
                "" => {}
                "/exit" | "/quit" => break,
                "/new" => self.engine.reset()?,
                command if command.starts_with('/') && !command.contains(char::is_whitespace) => eprintln!("{HELP}"),
                text => self.answer(text)?,
            }
        }
        Ok(())
    }

    fn answer(&mut self, text: &str) -> Result<()> {
        // the engine keeps the answers as the model wrote them, so only what is new has to be read
        let user = Message::new(Role::User, text);
        let next = if self.engine.tokens().is_empty() {
            let messages: Vec<Message> = self.system.iter().cloned().chain([user]).collect();
            prompt(&messages, &[], self.effort)?
        } else {
            next_turn(&[user], self.effort, self.thinking)
        };
        let tokens = next.tokens(&self.tokenizer)?;
        let left = self.engine.context() - self.engine.tokens().len();
        if tokens.len() >= left {
            let needed = tokens.len();
            eprintln!("This needs {needed} tokens and the context has {left} left. /new starts another conversation.");
            return Ok(());
        }

        STOP.store(false, Ordering::SeqCst);
        ANSWERING.store(true, Ordering::SeqCst);
        let result = self.write_answer(&tokens);
        ANSWERING.store(false, Ordering::SeqCst);
        result
    }

    fn write_answer(&mut self, tokens: &[u32]) -> Result<()> {
        let tokenizer = &self.tokenizer;
        let mut parser = AnswerParser::new(tokenizer, &[], self.effort)?;
        let mut printer = Printer::new();
        self.engine.prefill(tokens)?;
        let mut ended = false;
        let done = generate(&mut self.engine, &self.sampling, &mut self.draw, usize::MAX, &mut |token| {
            if STOP.load(Ordering::SeqCst) {
                return Ok(false);
            }
            for event in parser.push(tokenizer, token) {
                ended |= event == Event::End;
                printer.print(event)?;
            }
            Ok(!ended)
        })?;
        printer.end()?;
        self.thinking = parser.thinking();
        let (used, context) = (self.engine.tokens().len(), self.engine.context());
        let speed = done.tokens as f64 / done.seconds;
        let why = match () {
            () if ended => "",
            () if used == context => "; the context is full, /new starts another conversation",
            () => "; stopped",
        };
        eprintln!("[{} tokens, {speed:.0} tok/s, {used} of {context} used{why}]\n", done.tokens);
        Ok(())
    }
}

/// The next message, or nothing at the end of the input.
fn read_message() -> Result<Option<String>> {
    let mut text = String::new();
    loop {
        eprint!("{}", if text.is_empty() { "> " } else { "  " });
        std::io::stderr().flush()?;
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line)? == 0 {
            return Ok(None);
        }
        let line = line.trim_end_matches(['\r', '\n']);
        match line.strip_suffix('\\') {
            Some(line) => text += &format!("{line}\n"),
            None => return Ok(Some(text + line)),
        }
    }
}

/// Writes answers, with the reasoning dimmed where the terminal can.
struct Printer {
    color: bool,
    reasoning: bool,
}

impl Printer {
    fn new() -> Self {
        Self { color: std::io::stdout().is_terminal(), reasoning: false }
    }

    fn print(&mut self, event: Event) -> Result<()> {
        match event {
            Event::Reasoning(text) => {
                if self.color && !self.reasoning {
                    print!("\x1b[2m");
                }
                self.reasoning = true;
                print!("{text}");
            }
            Event::Text(text) => {
                self.leave_reasoning();
                print!("{text}");
            }
            // it was offered no tools
            Event::Call(call) => print!("[calls {}]", call.name),
            Event::BadCall(text) => print!("[calls {text}]"),
            Event::End => {}
        }
        Ok(std::io::stdout().flush()?)
    }

    fn leave_reasoning(&mut self) {
        if std::mem::take(&mut self.reasoning) {
            print!("{}\n\n", if self.color { "\x1b[0m" } else { "" });
        }
    }

    fn end(&mut self) -> Result<()> {
        if std::mem::take(&mut self.reasoning) && self.color {
            print!("\x1b[0m");
        }
        println!();
        Ok(std::io::stdout().flush()?)
    }
}
