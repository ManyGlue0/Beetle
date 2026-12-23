//! What the chat format of Muse Glimmer 1.0 has different: the system message, and no channel for text before a call.

use anyhow::{Context, Result};
use monopoly_core::chat::{Effort, Message, Prompt, Role, python_json};
use serde_json::Value;

use crate::chat::{CALLS, CALLS_REST, END_TURN, MARKS, Version, function, write_messages};

const EXAMPLE: &str = r#"

Here's an example of how to call a function in the tool set:
(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than "#;
const EXAMPLE_REST: &str = r#"`example_tool_name.example_function_name`)

to=example_tool_name.example_function_name

<atem:function_calls>
<atem:invoke name="example_tool_name.example_function_name">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
</atem:invoke>
</atem:function_calls>"#;

/// The prompt for the next answer in a conversation. `tools` are function schemas as the OpenAI API writes them.
pub fn prompt(messages: &[Message], tools: &[Value], effort: Effort, date: &str) -> Result<Prompt> {
    let mut p = Prompt::default();
    p.format("<|begin_of_text|>");
    let strength = match effort {
        Effort::Off | Effort::Low => "low",
        Effort::Medium => "medium",
        Effort::High => "high",
        Effort::Xhigh => "xhigh",
    };
    // what follows the text of every system message
    let mut rest = Prompt::default();
    rest.format(&format!("Reasoning strength: {strength}."));
    write_tools(&mut rest, tools)?;
    let system = |p: &mut Prompt, m: Option<&Message>| {
        p.format("<|start|>system<|message|>");
        match m {
            Some(m) => p.content_with(m, MARKS),
            None => {
                p.format("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n");
                p.format(&format!("Current date: {date}."));
            }
        }
        p.format("\n\n");
        let at = p.text.len();
        p.format(&rest.text);
        p.literal.extend(rest.literal.iter().map(|r| at + r.start..at + r.end));
        p.format(END_TURN);
    };
    if messages.iter().all(|m| m.role != Role::System) {
        system(&mut p, None);
    }
    write_messages(&mut p, Version::First, messages, &|p, m| system(p, Some(m)));
    p.format("<|start|>assistant");
    Ok(p)
}

/// The tools, if there are any, and to whom the model can write.
fn write_tools(p: &mut Prompt, tools: &[Value]) -> Result<()> {
    // what is before the first point of a name
    let mut spaces = Vec::new();
    for tool in tools {
        let name = function(tool)["name"].as_str().context("a tool has no name")?;
        let space = name.split('.').next().unwrap_or(name);
        if !spaces.contains(&space) {
            spaces.push(space);
        }
    }
    if !tools.is_empty() {
        p.format("\n\n");
        p.format(CALLS);
        p.format(CALLS_REST);
        p.format("// Tool metadata\n");
        for &space in &spaces {
            p.format("{\"name\": ");
            p.words(&python_json(&space.into()));
            p.format(", \"description\": \"\"}\n");
        }
        p.format("// Function schemas");
        for tool in tools {
            let f = function(tool);
            let write = |p: &mut Prompt, key: &str, none: &Value| p.words(&python_json(f.get(key).unwrap_or(none)));
            p.format("\n{\"name\": ");
            write(p, "name", &Value::Null);
            p.format(", \"description\": ");
            write(p, "description", &"".into());
            p.format(", \"parameters\": ");
            write(p, "parameters", &serde_json::json!({}));
            p.format("}");
        }
        p.format(EXAMPLE);
        p.format(EXAMPLE_REST);
    }
    p.format("\n\n# Valid recipients: \"self\", ");
    for space in spaces {
        p.format("\"");
        p.words(space);
        p.format(".*\", ");
    }
    p.format("\"user\".");
    Ok(())
}

#[cfg(test)]
mod tests {
    use monopoly_core::chat::ToolCall;
    use serde_json::json;

    use super::*;

    #[test]
    fn a_conversation_with_a_tool() {
        let tool = json!({"type": "function", "function": {"name": "web.find", "description": "Look",
            "parameters": {"type": "object"}}});
        let mut answer = Message::new(Role::Assistant, "");
        answer.reasoning = "Hm.".into();
        let arguments = json!({"q": "a & b", "n": [1, null]}).as_object().unwrap().clone();
        answer.calls = vec![ToolCall { id: Some("1".into()), name: "web.find".into(), arguments }];
        let mut result = Message::new(Role::Tool, "42");
        result.call_id = Some("1".into());
        let messages = [Message::new(Role::User, "Find it"), answer, result];
        let p = prompt(&messages, &[tool], Effort::Medium, "2026-12-22").unwrap();
        let (system, rest) = p.text.split_once(END_TURN).unwrap();
        assert!(system.contains(".\nCurrent date: 2026-12-22.\n\nReasoning strength: medium.\n\nIn this environment"));
        assert!(system.contains("// Tool metadata\n{\"name\": \"web\", \"description\": \"\"}\n// Function schemas\n{"));
        assert!(system.contains("{\"name\": \"web.find\", \"description\": \"Look\", \"parameters\": {\"type\": \"object\"}}"));
        assert!(system.ends_with("</atem:function_calls>\n\n# Valid recipients: \"self\", \"web.*\", \"user\"."));
        assert_eq!(
            rest,
            "<|start|>user<|message|>Find it<|eot|><|start|>assistant to=self<|message|>Hm.<|eom|>\
             <|start|>assistant to=web.find<|message|><atem:function_calls>\n<atem:invoke name=\"web.find\">\n\
             <atem:parameter name=\"q\">a & b</atem:parameter>\n<atem:parameter name=\"n\">[1, null]</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls><|eot|><|start|>tool web.find<|message|>\
             <tool_output name=\"web.find\">\n42\n</tool_output><|eot|><|start|>assistant"
        );
        // a system message takes the place of the usual one
        let p = prompt(&[Message::new(Role::System, "S"), messages[0].clone()], &[], Effort::High, "").unwrap();
        let start = "<|begin_of_text|><|start|>system<|message|>S\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", ";
        assert!(p.text.starts_with(start), "{}", p.text);
    }
}
