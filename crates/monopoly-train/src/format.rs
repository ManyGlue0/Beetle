//! What the rows of a dataset look like.

use std::fmt;

use serde_json::Value;

/// The chat formats of other models that a text may be written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Template {
    ChatMl,
    Llama3,
    Gemma,
    Llama2,
    Zephyr,
    Alpaca,
    HumanAssistant,
}

impl Template {
    const ALL: [Self; 7] = [
        Template::ChatMl,
        Template::Llama3,
        Template::Gemma,
        Template::Llama2,
        Template::Zephyr,
        Template::Alpaca,
        Template::HumanAssistant,
    ];

    fn name(self) -> &'static str {
        match self {
            Template::ChatMl => "ChatML (<|im_start|>)",
            Template::Llama3 => "Llama 3 (<|start_header_id|>)",
            Template::Gemma => "Gemma (<start_of_turn>)",
            Template::Llama2 => "Llama 2 ([INST])",
            Template::Zephyr => "Zephyr (<|user|>, <|assistant|>)",
            Template::Alpaca => "Alpaca (### Instruction / ### Response)",
            Template::HumanAssistant => "Human: / Assistant:",
        }
    }

    fn wrote(self, text: &str) -> bool {
        let both = |a, b| text.contains(a) && text.contains(b);
        match self {
            Template::ChatMl => text.contains("<|im_start|>"),
            Template::Llama3 => text.contains("<|start_header_id|>"),
            Template::Gemma => text.contains("<start_of_turn>"),
            Template::Llama2 => both("[INST]", "[/INST]"),
            Template::Zephyr => both("<|user|>", "<|assistant|>"),
            Template::Alpaca => both("### Instruction:", "### Response:"),
            Template::HumanAssistant => both("Human:", "Assistant:") || both("USER:", "ASSISTANT:"),
        }
    }
}

/// The names of the keys that turns have.
#[derive(Clone, Debug, PartialEq)]
pub struct Keys {
    pub role: String,
    pub content: String,
}

/// How the rows hold their conversations. Every `String` is the name of a column.
#[derive(Clone, Debug, PartialEq)]
pub enum Format {
    Turns { column: String, keys: Keys, tools: Option<String> },
    /// As TRL has them: the turns up to the answer, and the answer as one or more turns.
    Split { prompt: String, answer: String, keys: Keys, tools: Option<String> },
    /// One request and one answer. `input` is what an instruction is about.
    Pair { system: Option<String>, prompt: String, input: Option<String>, answer: String },
    /// Text in another model's chat format.
    Templated { column: String, template: Template },
    /// Text without conversations, all of it to be learned.
    Text { column: String },
}

const CHOSEN: &str = "chosen";
const PREFERENCE: &str = " (preference data: the chosen answers)";

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let (tools, answer) = match self {
            Format::Turns { column, keys: Keys { role, content }, tools } => {
                write!(f, "conversations in `{column}` ({role}/{content})")?;
                (tools, "")
            }
            Format::Split { prompt, answer, tools, .. } => {
                write!(f, "conversations split into `{prompt}` and `{answer}`")?;
                (tools, answer.as_str())
            }
            Format::Pair { system, prompt, input, answer } => {
                write!(f, "requests in `{prompt}`")?;
                input.iter().try_for_each(|input| write!(f, " and `{input}`"))?;
                write!(f, ", answers in `{answer}`")?;
                system.iter().try_for_each(|system| write!(f, ", system prompts in `{system}`"))?;
                (&None, answer.as_str())
            }
            Format::Templated { column, template } => {
                return write!(f, "conversations in `{column}`, in another model's chat format: {}", template.name());
            }
            Format::Text { column } => return write!(f, "plain text in `{column}`, all of it learned"),
        };
        tools.iter().try_for_each(|tools| write!(f, ", tools in `{tools}`"))?;
        f.write_str(if answer == CHOSEN { PREFERENCE } else { "" })
    }
}

// what datasets call these, the most telling names first
const TURNS: [&str; 9] =
    ["messages", "conversations", "conversation", "chat", "dialog", "dialogue", "turns", CHOSEN, "data"];
const ROLES: [&str; 4] = ["role", "from", "speaker", "author"];
const CONTENTS: [&str; 4] = ["content", "value", "text", "message"];
const TOOLS: [&str; 3] = ["tools", "functions", "tool_definitions"];
const PROMPTS: [&str; 9] =
    ["instruction", "prompt", "question", "query", "input", "user", "human", "problem", "request"];
const ANSWERS: [&str; 11] = [
    "output",
    "response",
    "completion",
    "answer",
    CHOSEN,
    "assistant",
    "gpt",
    "reply",
    "target",
    "solution",
    "answers",
];
const SYSTEMS: [&str; 3] = ["system", "system_prompt", "system_message"];
const TEXTS: [&str; 6] = ["text", "content", "document", "body", "raw", "markdown"];

/// The keys of the turns, if `list` is a list of them.
fn keys(list: &Value) -> Option<Keys> {
    let turn = list.as_array()?.iter().find(|turn| turn.is_object())?;
    let role = ROLES.iter().find(|key| turn[**key].is_string())?;
    let content = CONTENTS.iter().find(|key| turn.get(**key).is_some())?;
    Some(Keys { role: role.to_string(), content: content.to_string() })
}

/// The columns of some rows, each with the first value that is not null.
struct Columns<'a>(Vec<(&'a str, &'a Value)>);

impl<'a> Columns<'a> {
    fn get(&self, name: &str) -> Option<(String, &'a Value)> {
        self.0.iter().find(|(column, _)| column.eq_ignore_ascii_case(name)).map(|(column, v)| (column.to_string(), *v))
    }

    fn strings(&self) -> impl Iterator<Item = &'a str> {
        self.0.iter().filter(|(_, v)| v.is_string()).map(|(column, _)| *column)
    }

    /// The first of these names that is a column of strings.
    fn string(&self, names: &[&str]) -> Option<String> {
        names.iter().find_map(|name| self.strings().find(|c| c.eq_ignore_ascii_case(name))).map(Into::into)
    }

    /// The same, or else one of the names as a word in a column's name, like `target_tweet`.
    fn word(&self, names: &[&str]) -> Option<String> {
        let has = |column: &str, name| column.split(['_', '-', ' ']).any(|word| word.eq_ignore_ascii_case(name));
        self.string(names)
            .or_else(|| names.iter().find_map(|name| self.strings().find(|c| has(c, name))).map(Into::into))
    }
}

impl Format {
    /// The format of the first rows.
    pub fn of(rows: &[Value]) -> Result<Self, String> {
        let sample: Vec<_> = rows.iter().take(200).filter_map(Value::as_object).collect();
        if sample.is_empty() {
            return Err("the rows are not JSON objects".into());
        }
        let mut columns = Columns(Vec::new());
        for (name, value) in sample.iter().flat_map(|row| row.iter()).filter(|(_, v)| !v.is_null()) {
            if !columns.0.iter().any(|(column, _)| column == name) {
                columns.0.push((name, value));
            }
        }

        let tools = TOOLS.iter().find_map(|name| columns.get(name));
        let tools = tools.filter(|(_, v)| v.is_array() || v.is_string()).map(|(column, _)| column);
        if let Some((prompt, first)) = columns.get("prompt")
            && let Some(keys) = keys(first)
        {
            for name in ["completion", CHOSEN] {
                if let Some((answer, _)) = columns.get(name).filter(|(_, v)| self::keys(v).is_some()) {
                    return Ok(Format::Split { prompt, answer, keys, tools });
                }
            }
        }
        let place = |column: &str| TURNS.iter().position(|name| column.eq_ignore_ascii_case(name));
        let turns = columns.0.iter().filter_map(|(column, v)| Some((*column, keys(v)?)));
        if let Some((column, keys)) = turns.min_by_key(|(column, _)| place(column).unwrap_or(TURNS.len())) {
            return Ok(Format::Turns { column: column.into(), keys, tools });
        }

        let answer = columns.word(&ANSWERS);
        let prompt = columns.word(&PROMPTS).filter(|prompt| answer.as_ref() != Some(prompt));
        if let (Some(prompt), Some(answer)) = (prompt, answer) {
            let input = if prompt.eq_ignore_ascii_case("instruction") { columns.string(&["input"]) } else { None };
            return Ok(Format::Pair { system: columns.string(&SYSTEMS), prompt, input, answer });
        }

        let texts = |column: &str| sample.iter().filter_map(|row| row.get(column)?.as_str()).collect::<Vec<_>>();
        let longest = || columns.strings().max_by_key(|c| texts(c).iter().map(|s| s.len()).sum::<usize>());
        let Some(column) = columns.string(&TEXTS).or_else(|| longest().map(Into::into)) else {
            let names: Vec<_> = columns.0.iter().map(|(column, _)| *column).collect();
            return Err(format!("no conversations, requests with answers or text in the columns {}", names.join(", ")));
        };
        let texts = texts(&column);
        let wrote = |t: &Template| texts.iter().filter(|text| t.wrote(text)).count();
        // of several the first
        let best = Template::ALL.into_iter().rev().max_by_key(wrote).filter(|t| wrote(t) * 2 > texts.len());
        Ok(match best {
            Some(template) => Format::Templated { column, template },
            None => Format::Text { column },
        })
    }
}
