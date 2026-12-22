//! Reads conversations written in other models' chat formats.

use crate::convert::clean;
use crate::format::Template;

/// The turns of a text: who speaks, and what.
pub fn turns(template: Template, text: &str) -> Result<Vec<(String, String)>, String> {
    let turns = match template {
        Template::ChatMl => headed(text, "<|im_start|>", "\n"),
        Template::Gemma => headed(text, "<start_of_turn>", "\n"),
        Template::Llama3 => headed(text, "<|start_header_id|>", "<|end_header_id|>"),
        Template::Llama2 => llama2(text),
        Template::Zephyr => {
            let markers = [("<|system|>", "system"), ("<|user|>", "user"), ("<|assistant|>", "assistant")];
            marked(text, &markers, false)
        }
        Template::Alpaca => alpaca(text),
        Template::HumanAssistant => {
            let markers = [
                ("### Human:", "user"),
                ("### Assistant:", "assistant"),
                ("Human:", "user"),
                ("Assistant:", "assistant"),
                ("USER:", "user"),
                ("ASSISTANT:", "assistant"),
                ("SYSTEM:", "system"),
            ];
            marked(text, &markers, true)
        }
    };
    let turns = turns.into_iter().map(|(role, text)| (role.to_owned(), clean(&text)));
    let turns: Vec<_> = turns.filter(|(_, text)| !text.is_empty()).collect();
    if turns.is_empty() { Err("no turns in the text".into()) } else { Ok(turns) }
}

/// Turns that begin with `open`, the role and `close`.
fn headed<'a>(text: &'a str, open: &str, close: &str) -> Vec<(&'a str, String)> {
    let turns = text.split(open).skip(1).filter_map(|turn| turn.split_once(close));
    turns.map(|(role, text)| (role.trim(), text.to_owned())).collect()
}

fn llama2(text: &str) -> Vec<(&str, String)> {
    let mut turns = Vec::new();
    for turn in text.split("[INST]").skip(1) {
        let (mut user, answer) = turn.split_once("[/INST]").unwrap_or((turn, ""));
        if let Some((_, rest)) = user.split_once("<<SYS>>")
            && let Some((system, rest)) = rest.split_once("<</SYS>>")
        {
            turns.push(("system", system.to_owned()));
            user = rest;
        }
        turns.push(("user", user.to_owned()));
        turns.push(("assistant", answer.replace("<s>", "")));
    }
    turns
}

fn alpaca(text: &str) -> Vec<(&str, String)> {
    let markers = [("### Instruction:", "user"), ("### Input:", "input"), ("### Response:", "assistant")];
    let mut turns: Vec<(&str, String)> = Vec::new();
    for (role, text) in marked(text, &markers, true) {
        match (role, turns.last_mut()) {
            // what the instruction is about
            ("input", Some(("user", request))) => *request = format!("{}\n\n{}", request.trim(), text.trim()),
            ("input", _) => turns.push(("user", text)),
            _ => turns.push((role, text)),
        }
    }
    turns
}

/// Turns that begin with one of the markers, each with its role; at the start of a line only, if `lines`. What comes
/// before the first is left out.
fn marked<'a>(text: &str, markers: &[(&str, &'a str)], lines: bool) -> Vec<(&'a str, String)> {
    let mut found: Vec<(usize, usize, &str)> = Vec::new();
    for (marker, role) in markers {
        let places = text.match_indices(marker).map(|(at, _)| at);
        let places = places.filter(|&at| !lines || at == 0 || text[..at].ends_with('\n'));
        found.extend(places.map(|at| (at, at + marker.len(), *role)));
    }
    found.sort();
    let ends = found.iter().skip(1).map(|next| next.0).chain([text.len()]);
    found.iter().zip(ends).map(|(&(_, start, role), end)| (role, text[start..end].to_owned())).collect()
}
