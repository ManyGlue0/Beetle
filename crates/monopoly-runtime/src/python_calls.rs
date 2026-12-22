//! Tool calls as the LFM2 models write them, as a list of Python calls: `[f(a='x', b=2), g()]`.

use monopoly_core::chat::{Prompt, ToolCall, python_json};
use serde_json::{Map, Value};

use crate::ParameterTypes;

/// How deep lists and objects can be inside each other.
const DEEPEST: usize = 64;

/// `escaped`: with the escapes of Python in strings.
pub fn write(p: &mut Prompt, calls: &[ToolCall], escaped: bool) {
    let mut separator = "[";
    for call in calls {
        p.format(separator);
        p.words(&call.name);
        let argument = |(key, value): (&String, &Value)| format!("{key}={}", literal(value, escaped));
        let arguments: Vec<String> = call.arguments.iter().map(argument).collect();
        p.words(&format!("({})", arguments.join(", ")));
        separator = ", ";
    }
    p.format("]");
}

fn literal(value: &Value, escaped: bool) -> String {
    match value {
        Value::String(s) if escaped => {
            let s = s.replace('\\', "\\\\").replace('\'', "\\'").replace('\n', "\\n").replace('\r', "\\r");
            format!("'{s}'")
        }
        Value::String(s) => format!("'{s}'"),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_owned(),
        Value::Null => "None".to_owned(),
        _ => python_json(value),
    }
}

/// Read a list of calls, or a single one without the brackets. Nothing if it is not one.
pub fn parse(body: &str, types: &ParameterTypes) -> Vec<ToolCall> {
    let mut reader = Reader(body);
    let calls = reader.calls().filter(|_| reader.rest().is_empty()).unwrap_or_default();
    let typed = |mut call: ToolCall| {
        let types = types.get(&call.name);
        for (key, value) in &mut call.arguments {
            let text = types.and_then(|t| t.get(key)).is_some_and(|kind| kind == "string");
            if text && !value.is_string() && !value.is_null() {
                *value = Value::from(python_json(value));
            }
        }
        call
    };
    calls.into_iter().map(typed).collect()
}

/// What is left to read.
struct Reader<'a>(&'a str);

impl<'a> Reader<'a> {
    fn rest(&mut self) -> &'a str {
        self.0 = self.0.trim_start();
        self.0
    }

    fn take(&mut self, what: &str) -> bool {
        let rest = self.rest().strip_prefix(what);
        self.0 = rest.unwrap_or(self.0);
        rest.is_some()
    }

    fn name(&mut self) -> Option<&'a str> {
        let rest = self.rest();
        let end = rest.find(|c: char| !(c.is_alphanumeric() || "_-.".contains(c))).unwrap_or(rest.len());
        self.0 = &rest[end..];
        (end > 0).then(|| &rest[..end])
    }

    /// Items up to `close`, with commas between them.
    fn items<T>(&mut self, close: &str, mut item: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let mut items = Vec::new();
        while !self.take(close) {
            if !items.is_empty() && !self.take(",") {
                return None;
            }
            if self.take(close) {
                break;
            }
            items.push(item(self)?);
        }
        Some(items)
    }

    fn calls(&mut self) -> Option<Vec<ToolCall>> {
        if self.take("[") { self.items("]", Self::call) } else { Some(vec![self.call()?]) }
    }

    fn call(&mut self) -> Option<ToolCall> {
        let name = self.name()?.to_owned();
        if !self.take("(") {
            return None;
        }
        let argument = |r: &mut Self| {
            let key = r.name()?.to_owned();
            r.take("=").then(|| r.value(0))?.map(|value| (key, value))
        };
        let arguments = self.items(")", argument)?.into_iter().collect::<Map<_, _>>();
        Some(ToolCall { id: None, name, arguments })
    }

    fn value(&mut self, depth: usize) -> Option<Value> {
        if depth > DEEPEST {
            return None;
        }
        for (open, close) in [("[", "]"), ("(", ")")] {
            if self.take(open) {
                return self.items(close, |r| r.value(depth + 1)).map(Value::Array);
            }
        }
        if self.take("{") {
            let pair = |r: &mut Self| {
                let key = r.value(depth + 1)?.as_str()?.to_owned();
                r.take(":").then(|| r.value(depth + 1))?.map(|value| (key, value))
            };
            return self.items("}", pair).map(|pairs| Value::Object(pairs.into_iter().collect()));
        }
        if let Some(quote) = self.rest().chars().next().filter(|c| "'\"".contains(*c)) {
            return self.string(quote).map(Value::String);
        }
        let rest = self.rest();
        let end = rest.find(|c: char| ",)]}:".contains(c) || c.is_whitespace()).unwrap_or(rest.len());
        self.0 = &rest[end..];
        match &rest[..end] {
            "True" => Some(Value::Bool(true)),
            "False" => Some(Value::Bool(false)),
            "None" => Some(Value::Null),
            word => serde_json::from_str(word).ok(),
        }
    }

    fn string(&mut self, quote: char) -> Option<String> {
        let mut out = String::new();
        let mut chars = self.0[1..].char_indices();
        while let Some((at, c)) = chars.next() {
            if c == quote {
                self.0 = &self.0[1 + at + 1..];
                return Some(out);
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            match chars.next()?.1 {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let digits: String = chars.by_ref().take(4).map(|(_, c)| c).collect();
                    out.push(char::from_u32(u32::from_str_radix(&digits, 16).ok()?).unwrap_or('\u{fffd}'));
                }
                c if "\\'\"/".contains(c) => out.push(c),
                // no escape
                c => out.extend(['\\', c]),
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::parameter_types;

    fn call(name: &str, arguments: Value) -> ToolCall {
        ToolCall { id: None, name: name.into(), arguments: arguments.as_object().unwrap().clone() }
    }

    #[test]
    fn what_is_written_can_be_read() {
        let arguments = json!({
            "s": "it's\n\"C:\\new\"", "t": true, "n": null, "x": -1.5, "o": {"a": [1, "b'", {}]}, "l": [],
        });
        let calls = [call("f", arguments), call("a.b-c", json!({}))];
        let mut p = Prompt::default();
        write(&mut p, &calls, true);
        assert_eq!(parse(&p.text, &ParameterTypes::new()), calls);
        let mut p = Prompt::default();
        write(&mut p, &[call("f", json!({"a": "x", "b": false}))], false);
        assert_eq!(p.text, "[f(a='x', b=False)]");
    }

    #[test]
    fn as_models_write_it() {
        let types = parameter_types(&[json!({"name": "f", "parameters": {"properties": {"id": {"type": "string"}}}})]);
        let read = |s: &str| parse(s, &types);
        assert_eq!(read(" f( id = \"7\" , ) "), [call("f", json!({"id": "7"}))]);
        assert_eq!(read("[f(id=7), g(id=7,)]"), [call("f", json!({"id": "7"})), call("g", json!({"id": 7}))]);
        assert_eq!(read("[f(x={'a': True, 'b': (1, 2)}, y='\\u00e9')]"), [call(
            "f",
            json!({"x": {"a": true, "b": [1, 2]}, "y": "é"})
        )]);
        let deep = format!("f(a={}", "[".repeat(100_000));
        for bad in ["", "[]", "f", "f(", "f(1)", "f(a=b)", "[f(a='x]", "f() g()", "[f() g()]", "f(a=1 b=2)", &deep] {
            assert_eq!(read(bad), [], "{}", &bad[..bad.len().min(20)]);
        }
    }
}
