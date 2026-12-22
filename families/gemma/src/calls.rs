//! Tools and calls as Gemma 4 writes them: like JSON, but with a token around strings, `<|"|>`, and bare names.
//! `declaration:f{description:<|"|>...<|"|>,parameters:{...}}` tells of a tool, and `call:f{a:<|"|>x<|"|>,b:2}` calls
//! it.

use monopoly_core::chat::{Prompt, ToolCall, python_json};
use monopoly_runtime::ParameterTypes;
use serde_json::{Map, Value};

/// The token around strings.
const QUOTE: &str = "<|\"|>";
/// How deep lists and objects can be inside each other.
const DEEPEST: usize = 64;
/// The keys of a schema that are not names of parameters.
const KEYWORDS: [&str; 5] = ["description", "type", "properties", "required", "nullable"];

fn quoted(p: &mut Prompt, s: &str) {
    p.format(QUOTE);
    p.words(s);
    p.format(QUOTE);
}

/// The entries in the order of their keys, whatever the case of the letters.
fn sorted(map: &Map<String, Value>) -> Vec<(&String, &Value)> {
    let mut entries: Vec<_> = map.iter().collect();
    entries.sort_by_key(|(key, _)| key.to_lowercase());
    entries
}

/// Pieces between brackets, with commas between them.
fn list<T>(
    p: &mut Prompt,
    brackets: [&str; 2],
    items: impl IntoIterator<Item = T>,
    mut write: impl FnMut(&mut Prompt, T),
) {
    p.format(brackets[0]);
    for (i, item) in items.into_iter().enumerate() {
        p.format(if i > 0 { "," } else { "" });
        write(p, item);
    }
    p.format(brackets[1]);
}

/// `quote_keys`: names in objects are strings too, as in schemas.
fn value(p: &mut Prompt, v: &Value, quote_keys: bool) {
    match v {
        Value::String(s) => quoted(p, s),
        Value::Array(all) => list(p, ["[", "]"], all, |p, v| value(p, v, quote_keys)),
        Value::Object(map) => list(p, ["{", "}"], sorted(map), |p, (key, v)| {
            if quote_keys { quoted(p, key) } else { p.words(key) }
            p.format(":");
            value(p, v, quote_keys);
        }),
        _ => p.words(&python_json(v)),
    }
}

/// What `v | upper` gives in the template. Of a list of types it is what Python writes for one.
fn upper(v: &Value) -> String {
    let kind = match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        _ => python_json(v).replace('"', "'"),
    };
    kind.to_uppercase()
}

fn is_set(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(all) => !all.is_empty(),
        Value::Object(map) => !map.is_empty(),
        Value::Number(n) => n.as_f64() != Some(0.0),
    }
}

fn names(p: &mut Prompt, v: &Value) {
    list(p, ["[", "]"], v.as_array().into_iter().flatten(), |p, name| quoted(p, name.as_str().unwrap_or_default()));
}

/// The parameters in a schema. `only_names`: leave out what is a keyword of schemas.
fn parameters(p: &mut Prompt, of: &Map<String, Value>, only_names: bool) {
    let known = |key: &str| only_names && KEYWORDS.contains(&key);
    let entries = sorted(of).into_iter().filter(|(key, _)| !known(key));
    list(p, ["{", "}"], entries, |p, (key, schema)| {
        p.words(key);
        p.format(":{");
        let kind = upper(&schema["type"]);
        if is_set(&schema["description"]) {
            p.format("description:");
            quoted(p, schema["description"].as_str().unwrap_or_default());
            p.format(",");
        }
        if kind == "STRING" && is_set(&schema["enum"]) {
            p.format("enum:");
            value(p, &schema["enum"], true);
            p.format(",");
        }
        if let (true, Some(items)) = (kind == "ARRAY" && is_set(&schema["items"]), schema["items"].as_object()) {
            p.format("items:");
            list(p, ["{", "}"], sorted(items).into_iter().filter(|(_, v)| !v.is_null()), |p, (key, v)| {
                p.words(key);
                p.format(":");
                match (key.as_str(), v) {
                    ("properties", Value::Object(map)) => parameters(p, map, false),
                    ("properties", _) => p.format("{}"),
                    ("required", _) => names(p, v),
                    ("type", Value::Array(all)) => list(p, ["[", "]"], all, |p, v| quoted(p, &upper(v))),
                    ("type", Value::String(_)) => quoted(p, &upper(v)),
                    _ => value(p, v, true),
                }
            });
            p.format(",");
        }
        if is_set(&schema["nullable"]) {
            p.format("nullable:true,");
        }
        if kind == "OBJECT" {
            if let Some(own) = schema.as_object() {
                p.format("properties:");
                match &schema["properties"] {
                    Value::Object(map) => parameters(p, map, false),
                    _ => parameters(p, own, true),
                }
                p.format(",");
            }
            if is_set(&schema["required"]) {
                p.format("required:");
                names(p, &schema["required"]);
                p.format(",");
            }
        }
        p.format("type:");
        quoted(p, &kind);
        p.format("}");
    });
}

/// A tool, from its schema as the OpenAI API writes it.
pub fn declare(p: &mut Prompt, tool: &Value) {
    let f = tool.get("function").unwrap_or(tool);
    p.format("<|tool>declaration:");
    p.words(f["name"].as_str().unwrap_or_default());
    p.format("{description:");
    quoted(p, f["description"].as_str().unwrap_or_default());
    let schema = &f["parameters"];
    if is_set(schema) {
        p.format(",parameters:{");
        if let (true, Some(map)) = (is_set(&schema["properties"]), schema["properties"].as_object()) {
            p.format("properties:");
            parameters(p, map, false);
            p.format(",");
        }
        if is_set(&schema["required"]) {
            p.format("required:");
            names(p, &schema["required"]);
            p.format(",");
        }
        // as in the template, which closes the object only here
        if is_set(&schema["type"]) {
            p.format("type:");
            quoted(p, &upper(&schema["type"]));
            p.format("}");
        }
    }
    if let Some(response) = f.get("response") {
        p.format(",response:{");
        if is_set(&response["description"]) {
            p.format("description:");
            quoted(p, response["description"].as_str().unwrap_or_default());
            p.format(",");
        }
        if upper(&response["type"]) == "OBJECT" {
            p.format("type:");
            quoted(p, "OBJECT");
            p.format("}");
        }
    }
    p.format("}<tool|>");
}

pub fn write(p: &mut Prompt, call: &ToolCall) {
    p.format("<|tool_call>call:");
    p.words(&call.name);
    list(p, ["{", "}"], sorted(&call.arguments), |p, (key, v)| {
        p.words(key);
        p.format(":");
        value(p, v, false);
    });
    p.format("<tool_call|>");
}

pub fn write_result(p: &mut Prompt, name: &str, result: &str) {
    p.format("<|tool_response>response:");
    p.words(name);
    p.format("{value:");
    quoted(p, result);
    p.format("}<tool_response|>");
}

/// Read a call, without the tokens around it. Nothing if it is not one.
pub fn parse(body: &str, types: &ParameterTypes) -> Vec<ToolCall> {
    let call = || {
        let (name, rest) = body.trim().strip_prefix("call:")?.split_once('{')?;
        let mut reader = Reader(rest);
        let mut arguments = reader.object(0)?;
        if !reader.0.trim().is_empty() {
            return None;
        }
        let name = name.trim();
        for (key, value) in &mut arguments {
            let text = types.get(name).and_then(|t| t.get(key)).is_some_and(|kind| kind == "string");
            if text && !value.is_string() && !value.is_null() {
                *value = Value::from(python_json(value));
            }
        }
        Some(ToolCall { id: None, name: name.to_owned(), arguments })
    };
    call().filter(|call| !call.name.is_empty()).into_iter().collect()
}

/// What is left to read.
struct Reader<'a>(&'a str);

impl<'a> Reader<'a> {
    fn eat(&mut self, s: &str) -> bool {
        self.0 = self.0.trim_start();
        let rest = self.0.strip_prefix(s);
        self.0 = rest.unwrap_or(self.0);
        rest.is_some()
    }

    fn string(&mut self) -> Option<&'a str> {
        let (s, rest) = self.0.split_once(QUOTE)?;
        self.0 = rest;
        Some(s)
    }

    /// Up to one of these characters.
    fn bare(&mut self, ends: &[char]) -> Option<&'a str> {
        let (s, rest) = self.0.split_at(self.0.find(ends)?);
        self.0 = rest;
        Some(s.trim())
    }

    /// What follows the bracket that opens it.
    fn object(&mut self, depth: usize) -> Option<Map<String, Value>> {
        let mut map = Map::new();
        while !self.eat("}") {
            if !map.is_empty() && !self.eat(",") {
                return None;
            }
            let key = if self.eat(QUOTE) { self.string()? } else { self.bare(&[':', ',', '}'])? };
            if !self.eat(":") {
                return None;
            }
            let value = self.value(depth)?;
            map.insert(key.to_owned(), value);
        }
        Some(map)
    }

    fn value(&mut self, depth: usize) -> Option<Value> {
        if depth > DEEPEST {
            return None;
        }
        if self.eat(QUOTE) {
            return self.string().map(Value::from);
        }
        if self.eat("{") {
            return self.object(depth + 1).map(Value::from);
        }
        if self.eat("[") {
            let mut all = Vec::new();
            while !self.eat("]") {
                if !all.is_empty() && !self.eat(",") {
                    return None;
                }
                all.push(self.value(depth + 1)?);
            }
            return Some(all.into());
        }
        let bare = self.bare(&[',', '}', ']'])?;
        // a string without its token
        Some(serde_json::from_str(bare).unwrap_or_else(|_| bare.into()))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn calls_are_read_as_they_are_written() {
        let arguments = json!({"b": true, "a": "it's, {so}", "c": {"x": [1, -2.5, null], "y": {}}, "d": []});
        let call = ToolCall { id: None, name: "f.g".into(), arguments: arguments.as_object().unwrap().clone() };
        let mut p = Prompt::default();
        write(&mut p, &call);
        let text = "<|tool_call>call:f.g{a:<|\"|>it's, {so}<|\"|>,b:true,c:{x:[1,-2.5,null],y:{}},d:[]}<tool_call|>";
        assert_eq!(p.text, text);
        let body = text.trim_start_matches("<|tool_call>").trim_end_matches("<tool_call|>");
        let read = parse(body, &ParameterTypes::new());
        assert_eq!((read.len(), &read[0].name, &read[0].arguments), (1, &call.name, &call.arguments));
        assert_eq!(parse("call:f{}", &ParameterTypes::new())[0].arguments.len(), 0);
        // a string is one also without its tokens
        let types = [("f".to_owned(), [("s".to_owned(), "string".to_owned())].into())].into();
        let bare = parse("call:f{s:12, t: Rome }", &types);
        assert_eq!(Value::from(bare[0].arguments.clone()), json!({"s": "12", "t": "Rome"}));
        for broken in ["", "f{}", "call:f{a:1", "call:f{a}", "call:f{a:1}}", "call:{}", "call:f{a:<|\"|>x}"] {
            assert!(parse(broken, &ParameterTypes::new()).is_empty(), "{broken}");
        }
        assert!(parse(&format!("call:f{{a:{}", "[".repeat(100_000)), &ParameterTypes::new()).is_empty());
    }
}
