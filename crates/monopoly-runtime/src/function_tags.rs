//! Tool calls as the Qwen models write them:
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```

use monopoly_core::chat::{Prompt, ToolCall};
use serde_json::{Map, Value};

use crate::{ParameterTypes, parse_value};

/// `argument` gives the text of a value.
pub fn write(p: &mut Prompt, call: &ToolCall, argument: impl Fn(&Value) -> String) {
    p.format("<tool_call>\n<function=");
    p.words(&call.name);
    p.format(">\n");
    for (key, value) in &call.arguments {
        p.format("<parameter=");
        p.words(key);
        p.format(">\n");
        p.words(&argument(value));
        p.format("\n</parameter>\n");
    }
    p.format("</function>\n</tool_call>");
}

/// Read what is between `<tool_call>` and `</tool_call>`. Nothing if it is not a call.
pub fn parse(body: &str, types: &ParameterTypes) -> Vec<ToolCall> {
    read(body, types).into_iter().collect()
}

fn read(body: &str, types: &ParameterTypes) -> Option<ToolCall> {
    let (name, mut rest) = body.strip_prefix("<function=")?.split_once('>')?;
    let name = name.trim().to_owned();
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() || rest.starts_with("</function>") {
            return Some(ToolCall { id: None, name, arguments });
        }
        let (key, after) = rest.strip_prefix("<parameter=")?.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let key = key.trim();
        let kind = types.get(&name).and_then(|t| t.get(key)).map(String::as_str);
        arguments.insert(key.to_owned(), parse_value(value, kind));
        rest = after;
    }
}

#[cfg(test)]
mod tests {
    use monopoly_core::chat::python_json;
    use serde_json::json;

    use super::*;
    use crate::parameter_types;

    #[test]
    fn calls() {
        let types = parameter_types(&[json!({"type": "function", "function": {"name": "f", "parameters": {
            "properties": {"s": {"type": ["null", "string"]}, "n": {"type": "integer"}, "o": {"type": "object"}},
        }}})]);
        let call = ToolCall {
            id: None,
            name: "f".into(),
            arguments: json!({"s": "4\n2", "n": 42, "o": {"a": [1]}}).as_object().unwrap().clone(),
        };
        let mut p = Prompt::default();
        write(&mut p, &call, |v| v.as_str().map_or_else(|| python_json(v), str::to_owned));
        let body = p.text.strip_prefix("<tool_call>\n").unwrap().strip_suffix("\n</tool_call>").unwrap();
        assert_eq!(parse(body, &types), [call]);
        // of an unknown tool: what looks like JSON is JSON
        let body = "<function=g>\n<parameter=x>\nhello world\n</parameter>\n<parameter=y>\ntrue\n</parameter>\n\
                    </function>";
        assert_eq!(Value::from(read(body, &types).unwrap().arguments), json!({"x": "hello world", "y": true}));
        for bad in ["", "f(1)", "<function=f>\n<parameter=s>\n1", "<function=f>\nx</function>"] {
            assert_eq!(parse(bad, &types), []);
        }
    }
}
