//! Values as Python writes them, which is what the models were trained on.

use serde_json::Value;

/// JSON as Python's `json.dumps(v, ensure_ascii=False)` writes it, which is what chat templates give the models.
pub fn python_json(v: &Value) -> String {
    let mut out = String::new();
    write_json(&mut out, v, None);
    out
}

/// The same with `indent`: each value on a line of its own, `indent` spaces further in than what it is part of.
pub fn python_json_lines(v: &Value, indent: usize) -> String {
    let mut out = String::new();
    write_json(&mut out, v, Some((indent, 0)));
    out
}

/// `lines`: the spaces of a level, and the level.
fn write_json(out: &mut String, v: &Value, lines: Option<(usize, usize)>) {
    let deeper = lines.map(|(indent, level)| (indent, level + 1));
    let new_line = |out: &mut String, lines: Option<(usize, usize)>| {
        if let Some((indent, level)) = lines {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', indent * level));
        }
    };
    let next = |out: &mut String, i: usize| {
        if i > 0 {
            out.push_str(if lines.is_some() { "," } else { ", " });
        }
        new_line(out, deeper);
    };
    match v {
        Value::Object(m) if !m.is_empty() => {
            out.push('{');
            for (i, (k, v)) in m.iter().enumerate() {
                next(out, i);
                out.push_str(&Value::from(k.as_str()).to_string());
                out.push_str(": ");
                write_json(out, v, deeper);
            }
            new_line(out, lines);
            out.push('}');
        }
        Value::Array(a) if !a.is_empty() => {
            out.push('[');
            for (i, v) in a.iter().enumerate() {
                next(out, i);
                write_json(out, v, deeper);
            }
            new_line(out, lines);
            out.push(']');
        }
        Value::Number(n) if n.is_f64() => out.push_str(&python_float(n.as_f64().expect("it is one"))),
        _ => out.push_str(&v.to_string()),
    }
}

/// `repr` of a float: the fewest digits that read back the same, with an exponent below 1e-4 and from 1e16 on.
pub fn python_float(v: f64) -> String {
    let short = format!("{v:e}");
    let (digits, exponent) = short.split_once('e').expect("an exponent was asked for");
    match exponent.parse::<i32>() {
        Ok(e) if !(-4..16).contains(&e) => format!("{digits}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs()),
        _ => format!("{v:?}"),
    }
}

/// A value as `str` writes it: a string as it is, and in anything else as `repr` does.
pub fn python_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => repr(v),
    }
}

fn repr(v: &Value) -> String {
    let list = |items: Vec<String>| items.join(", ");
    match v {
        Value::Null => "None".to_owned(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_owned(),
        Value::Number(n) if n.is_f64() => python_float(n.as_f64().expect("it is one")),
        Value::Number(n) => n.to_string(),
        Value::String(s) => quoted(s),
        Value::Array(a) => format!("[{}]", list(a.iter().map(repr).collect())),
        Value::Object(m) => {
            format!("{{{}}}", list(m.iter().map(|(k, v)| format!("{}: {}", quoted(k), repr(v))).collect()))
        }
    }
}

fn quoted(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(quote);
    for c in s.chars() {
        match (c, u32::from(c)) {
            ('\\', _) => out.push_str("\\\\"),
            ('\t', _) => out.push_str("\\t"),
            ('\n', _) => out.push_str("\\n"),
            ('\r', _) => out.push_str("\\r"),
            _ if c == quote => out.extend(['\\', c]),
            _ if is_printable(c) => out.push(c),
            (_, code @ 0..=0xff) => out.push_str(&format!("\\x{code:02x}")),
            (_, code @ 0..=0xffff) => out.push_str(&format!("\\u{code:04x}")),
            (_, code) => out.push_str(&format!("\\U{code:08x}")),
        }
    }
    out.push(quote);
    out
}

/// `str.isprintable` for the characters that occur in text.
fn is_printable(c: char) -> bool {
    !matches!(u32::from(c),
        0..=0x1f | 0x7f..=0xa0 | 0xad | 0x1680 | 0x2000..=0x200f | 0x2028..=0x202f | 0x205f..=0x206f | 0x3000
        | 0xe000..=0xf8ff | 0xfeff | 0xfff9..=0xfffb | 0xf0000..)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn values() {
        let v = json!({"a": [1, 2.0, true, null], "b": {}, "ü": "it's \"x\"\n", "c": []});
        assert_eq!(python_json(&v), r#"{"a": [1, 2.0, true, null], "b": {}, "ü": "it's \"x\"\n", "c": []}"#);
        let lines = "{\n  \"a\": [\n    1,\n    2.0,\n    true,\n    null\n  ],\n  \"b\": {},\n  \
                     \"ü\": \"it's \\\"x\\\"\\n\",\n  \"c\": []\n}";
        assert_eq!(python_json_lines(&v, 2), lines);
        assert_eq!(python_str(&v), r#"{'a': [1, 2.0, True, None], 'b': {}, 'ü': 'it\'s "x"\n', 'c': []}"#);
        assert_eq!(python_str(&json!(["it's", "\u{200b}\u{7}\\"])), r#"["it's", '\u200b\x07\\']"#);
        assert_eq!(python_str(&json!("it's\n")), "it's\n");
    }

    #[test]
    fn floats() {
        for (v, want) in [
            (0.1, "0.1"),
            (-1250.0, "-1250.0"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1.5e-5, "1.5e-05"),
            (0.0001, "0.0001"),
            (0.0, "0.0"),
            (1.25e300, "1.25e+300"),
        ] {
            assert_eq!(python_float(v), want);
        }
    }
}
