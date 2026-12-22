use std::sync::{Arc, Mutex};

use anyhow::Result;
use monopoly_core::chat::{Effort, Message, Prompt, Role};
use monopoly_core::{Header, Tokenizer, Value as Meta};
use monopoly_runtime::{Adapter, AnswerParser, ChatFormat, ImageReader, Markers, Pair, Sequence, Trainer};
use serde_json::{Value, json};

use crate::*;

fn read(row: &Value) -> (Format, Result<Item, Skip>) {
    let format = Format::of(std::slice::from_ref(row)).unwrap();
    let item = convert(&format, row);
    (format, item)
}

fn chat(row: Value) -> (String, Vec<Message>, Vec<Value>) {
    match read(&row) {
        (format, Ok(Item::Chat { messages, tools })) => (format.to_string(), messages, tools),
        other => panic!("{other:?}"),
    }
}

fn said(messages: &[Message]) -> Vec<(Role, &str)> {
    messages.iter().map(|m| (m.role, m.text.as_str())).collect()
}

const TEXT: &str = "conversations in `text`, in another model's chat format: ";

#[test]
fn sharegpt_with_tools() {
    let (format, messages, tools) = chat(json!({
        "conversations": [
            {"from": "human", "value": "Invoice for John"},
            {"from": "function_call", "value": r#"{"name": "invoice", "arguments": {"customer": "John"}}"#},
            {"from": "observation", "value": r#"{"id": "INV1"}"#},
            {"from": "gpt", "value": "Done: INV1."},
        ],
        "tools": r#"[{"name": "invoice", "description": "d", "parameters": {"type": "object"}}]"#,
    }));
    assert_eq!(format, "conversations in `conversations` (from/value), tools in `tools`");
    assert_eq!(tools.len(), 1);
    assert_eq!(messages.len(), 4);
    let call = &messages[1].calls[0];
    assert_eq!((call.name.as_str(), &call.arguments["customer"]), ("invoice", &json!("John")));
    assert_eq!((messages[2].role, &messages[2].call_id), (Role::Tool, &call.id));
    assert_eq!(messages[3].text, "Done: INV1.");
}

#[test]
fn hermes() {
    let (_, messages, tools) = chat(json!({"conversations": [
        {"from": "system", "value": "You are a function calling AI model. You are provided with function signatures \
            within <tools> </tools> XML tags.\n<tools>\n[{\"type\": \"function\", \"function\": {\"name\": \"cam\", \
            \"parameters\": {}}}]\n</tools>\nFor each call return <tool_call></tool_call>"},
        {"from": "human", "value": "Show both"},
        {"from": "gpt", "value": "<tool_call>\n{\"name\": \"cam\", \"arguments\": {\"id\": \"a\"}}\n</tool_call>\n\
            <tool_call>\n{\"name\": \"cam\", \"arguments\": {\"id\": \"b\"}}\n</tool_call>"},
        {"from": "tool", "value": "<tool_response>\n{\"name\": \"cam\", \"content\": 1}\n</tool_response>\n\
            <tool_response>\n{\"name\": \"cam\", \"content\": 2}\n</tool_response>"},
        {"from": "gpt", "value": "There they are."},
    ]}));
    assert_eq!(tools.len(), 1);
    let roles: Vec<_> = messages.iter().map(|m| m.role).collect();
    // the prompt that explains the XML is gone
    assert_eq!(roles, [Role::User, Role::Assistant, Role::Tool, Role::Tool, Role::Assistant]);
    assert_eq!((messages[1].calls.len(), messages[1].text.as_str()), (2, ""));
    for i in 0..2 {
        assert_eq!(messages[2 + i].call_id, messages[1].calls[i].id);
    }
}

#[test]
fn other_templates() {
    let cases = [
        (
            "<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>r</think>A<|im_end|>\n",
            "ChatML (<|im_start|>)",
        ),
        (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\nA<|eot_id|>",
            "Llama 3 (<|start_header_id|>)",
        ),
        (
            "<bos><start_of_turn>user\nU<end_of_turn>\n<start_of_turn>model\nA<end_of_turn>\n",
            "Gemma (<start_of_turn>)",
        ),
        ("<s>[INST] U [/INST] A </s>", "Llama 2 ([INST])"),
        (
            "Below is an instruction.\n\n### Instruction:\nU\n\n### Response:\nA",
            "Alpaca (### Instruction / ### Response)",
        ),
        ("\n\nHuman: U\n\nAssistant: A", "Human: / Assistant:"),
        // what follows the last answer is left out
        ("<|user|>\nU</s>\n<|assistant|>\nA</s>\n<|user|>Bye</s>", "Zephyr (<|user|>, <|assistant|>)"),
    ];
    for (text, template) in cases {
        let (format, messages, _) = chat(json!({"name": "x", "text": text}));
        assert_eq!(format, format!("{TEXT}{template}"));
        assert_eq!(said(&messages), [(Role::User, "U"), (Role::Assistant, "A")], "{template}");
        assert_eq!(messages[1].reasoning, if text.contains("<think>") { "r" } else { "" });
    }
    let text = "<s>[INST] <<SYS>>\nS\n<</SYS>>\n\nU [/INST] A </s><s>[INST] V [/INST] B";
    let (_, messages, _) = chat(json!({ "text": text }));
    let expected =
        [(Role::System, "S"), (Role::User, "U"), (Role::Assistant, "A"), (Role::User, "V"), (Role::Assistant, "B")];
    assert_eq!(said(&messages), expected);
    let (_, messages, _) = chat(json!({"text": "### Instruction:\nU\n\n### Input:\nI\n\n### Response:\nA"}));
    assert_eq!(messages[0].text, "U\n\nI");
}

#[test]
fn pairs_and_text() {
    let (format, messages, _) = chat(json!({"instruction": "Add", "input": "1+1", "output": "2"}));
    assert_eq!(format, "requests in `instruction` and `input`, answers in `output`");
    assert_eq!(said(&messages), [(Role::User, "Add\n\n1+1"), (Role::Assistant, "2")]);
    let (format, ..) = chat(json!({"id": "x", "spark": "s", "prompt": "Spark: s", "target_tweet": "T", "voice": 1.0}));
    assert_eq!(format, "requests in `prompt`, answers in `target_tweet`");
    let (_, messages, _) = chat(json!({"question": "Q", "answer": "A", "system": "S"}));
    assert_eq!(said(&messages), [(Role::System, "S"), (Role::User, "Q"), (Role::Assistant, "A")]);
    let turn = |role, text| json!([{"role": role, "content": text}]);
    let (format, messages, _) =
        chat(json!({
            "prompt": turn("user", "U"), "chosen": turn("assistant", "A"), "rejected": turn("assistant", "B"),
        }));
    assert!(format.ends_with("`chosen` (preference data: the chosen answers)"), "{format}");
    assert_eq!(said(&messages), [(Role::User, "U"), (Role::Assistant, "A")]);
    let (format, item) = read(&json!({"text": "Once upon a time."}));
    assert_eq!((format, item), (Format::Text { column: "text".into() }, Ok(Item::Text("Once upon a time.".into()))));
}

#[test]
fn unusable_rows() {
    let keys = Keys { role: "role".into(), content: "content".into() };
    let format = Format::Turns { column: "messages".into(), keys, tools: None };
    let skip = |turns: Value| convert(&format, &json!({"messages": turns})).unwrap_err();
    let user = json!({"role": "user", "content": "hi"});
    assert_eq!(skip(json!([user])), "no answer");
    assert_eq!(skip(json!([user, {"role": "assistant", "content": " "}])), "an empty answer");
    assert_eq!(skip(json!([{"role": "narrator", "content": "hi"}])), "unknown role `narrator`");
    let foreign = json!({"role": "assistant", "content": "<start_function_call>call:x{}<end_function_call>"});
    assert!(skip(json!([user, foreign])).contains("another model"));
    let call = json!([{"type": "function", "function": {"name": "f", "arguments": "{bad"}}]);
    let call = json!({"role": "assistant", "content": "", "tool_calls": call});
    assert_eq!(skip(json!([user, call])), "a tool call is not valid JSON");
    assert!(skip(json!([{"role": "user", "content": [{"type": "image_url"}]}])).contains("images"));
}

const TURNS: [&str; 3] = ["<user>", "<model>", "<end>"];

/// The bytes and the turns' tokens.
fn tokenizer() -> Tokenizer {
    let mut next = 255;
    let byte = |b: u8| match b {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => char::from(b),
        _ => {
            next += 1;
            char::from_u32(next).unwrap()
        }
    };
    let tokens: Vec<_> = (0..=255).map(byte).map(String::from).chain(TURNS.map(Into::into)).collect();
    let types = (0..tokens.len()).map(|i| Meta::I32(if i < 256 { 1 } else { 3 })).collect();
    let end = Meta::U32(tokens.len() as u32 - 1);
    let kv = [
        ("model", Meta::Str("gpt2".into())),
        ("pre", Meta::Str("qwen4".into())),
        ("tokens", Meta::Arr(tokens.into_iter().map(Meta::Str).collect())),
        ("merges", Meta::Arr(Vec::new())),
        ("token_type", Meta::Arr(types)),
        ("eos_token_id", end),
    ];
    let kv = kv.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)).collect();
    Tokenizer::from_gguf(&Header::from_metadata(kv)).unwrap()
}

struct Plain;

impl ChatFormat for Plain {
    fn efforts(&self) -> &[Effort] {
        &[Effort::High]
    }

    fn default_effort(&self) -> Effort {
        Effort::High
    }

    fn prompt(&self, messages: &[Message], _: &[Value], _: Effort) -> Result<Prompt> {
        let mut p = Prompt::default();
        for m in messages {
            let start = p.text.len();
            p.format(if m.role == Role::User { TURNS[0] } else { TURNS[1] });
            p.words(&m.text);
            if m.role == Role::Assistant {
                p.format(TURNS[2]);
                p.answers.push(start..p.text.len());
            }
        }
        Ok(p)
    }

    fn next_turn(&self, _: &[Message], _: Effort, _: bool) -> Prompt {
        unreachable!()
    }

    fn parser(&self, _: &[Value], _: Effort, _: bool) -> Box<dyn AnswerParser> {
        unreachable!()
    }

    fn markers(&self) -> &Markers {
        unreachable!()
    }

    fn images(&self) -> Option<&dyn ImageReader> {
        None
    }
}

#[test]
fn conversations_as_tokens() {
    let tokenizer = tokenizer();
    let examples = |longest| Examples { tokenizer: &tokenizer, chat: &Plain, effort: Effort::High, longest };
    let user = |text: &str| Message::new(Role::User, text);
    let answer = |text: &str| Message::new(Role::Assistant, text);
    let messages = vec![user("a<end>"), answer("bcd"), user("e"), answer("f"), user("not_learned")];
    let item = Item::Chat { messages: messages.clone(), tools: Vec::new() };

    let made = examples(100).of(7, &item).unwrap().remove(0);
    let whole = Plain.prompt(&messages[..4], &[], Effort::High).unwrap();
    assert_eq!(made.tokens, whole.tokens(&tokenizer).unwrap());
    // the user's "<end>" is text: 1 + 6, then 1 + 3 + 1
    assert_eq!((&made.learned[..], made.part, made.row), (&[7..12, 14..17][..], false, 7));
    assert_eq!((&made.prompt.text, made.targets()), (&whole.text, 8));
    let shown = "row 7, 17 tokens, 8 learned\n<user>a<end>\n⟦<model>bcd\n<end>⟧<user>e\n⟦<model>f\n<end>⟧";
    assert_eq!(made.show(false), shown);

    let cut = examples(16).of(7, &item).unwrap().remove(0);
    assert_eq!((&cut.tokens[..], &cut.learned[..], cut.part), (&made.tokens[..12], &made.learned[..1], true));
    assert_eq!(cut.prompt.text, "<user>a<end><model>bcd<end>");
    assert_eq!(examples(11).of(7, &item).unwrap_err(), "its first answer ends after 11 tokens");
}

#[test]
fn texts_as_tokens() {
    let tokenizer = tokenizer();
    let examples = Examples { tokenizer: &tokenizer, chat: &Plain, effort: Effort::High, longest: 100 };
    let lengths = |n| -> Vec<_> {
        let made = examples.of(0, &Item::Text("x".repeat(n))).unwrap();
        made.iter().for_each(|e| assert_eq!((e.targets(), e.part), (e.tokens.len() - 1, n >= 100)));
        made.iter().map(|e| e.tokens.len()).collect()
    };
    assert_eq!((lengths(3), lengths(99), lengths(162), lengths(163)), (vec![4], vec![100], vec![100], vec![100, 64]));
}

/// Learns to have the value 1 everywhere, one matrix after the other.
struct Toy {
    pairs: Vec<Pair>,
    values: Vec<f32>,
    learned: usize,
    seen: Arc<Mutex<Vec<usize>>>,
}

impl Trainer for Toy {
    fn pairs(&self) -> &[Pair] {
        &self.pairs
    }

    fn set(&mut self, values: &[f32]) -> Result<()> {
        // of the pairs 2 → 3 and 3 → 2 with rank 4: A is random, B zero
        for (range, zero) in [(0..8, false), (8..20, true), (20..32, false), (32..40, true)] {
            assert!(values[range].iter().all(|&x| (x == 0.0) == zero && x.abs() < 0.71));
        }
        self.values = values.to_vec();
        Ok(())
    }

    fn values(&self) -> Result<Vec<f32>> {
        Ok(self.values.clone())
    }

    fn learn(&mut self, sequence: &Sequence) -> Result<f32> {
        self.learned += 1;
        assert_eq!(sequence.total, 4 * 3);
        self.seen.lock().unwrap().push(sequence.tokens[0] as usize);
        self.loss(sequence)
    }

    fn loss(&mut self, _: &Sequence) -> Result<f32> {
        Ok(self.values.iter().map(|x| (x - 1.0).powi(2)).sum())
    }

    fn update(&mut self, _: usize, rate: f32) -> Result<f32> {
        assert_eq!(std::mem::take(&mut self.learned), 4);
        self.values.iter_mut().for_each(|x| *x += rate * (1.0 - *x));
        Ok(1.0)
    }

    fn memory(&self) -> Result<(usize, usize)> {
        Ok((0, 0))
    }
}

#[test]
fn a_whole_training() {
    let example = |row| Example {
        row,
        tokens: vec![row as u32, 1, 2, 3, 4],
        learned: vec![0..1, 3..5, 1..2],
        part: false,
        prompt: Prompt::default(),
    };
    let out = std::env::temp_dir().join(format!("monopoly-toy-{}.gguf", std::process::id()));
    let training = Training {
        adapter: Adapter { rank: 4, scale: 2.0 },
        epochs: 2.0,
        steps: None,
        batch: 4,
        rate: 0.5,
        seed: 0,
        out: out.clone(),
        save_every: 10,
        name: "toy".into(),
        architecture: "toy".into(),
    };
    let seen = Arc::new(Mutex::new(Vec::new()));
    let pair = |name: &str, inputs, outputs| Pair { name: name.into(), inputs, outputs };
    let toy = Toy {
        pairs: vec![pair("blk.0.a.weight", 2, 3), pair("blk.0.b.weight", 3, 2)],
        values: Vec::new(),
        learned: 0,
        seen: seen.clone(),
    };
    train((0..210).map(example).collect(), &training, |longest| {
        assert_eq!(longest, 5);
        Ok(Box::new(toy))
    })
    .unwrap();
    // 10 are held out; of the others every one is seen once in every epoch
    let mut seen = std::mem::take(&mut *seen.lock().unwrap());
    assert_eq!(seen.len(), 400);
    assert_ne!(seen[..200], seen[200..]);
    seen[..200].sort();
    seen[200..].sort();
    assert_eq!(seen[..200], seen[200..]);

    let file = monopoly_core::Gguf::open(&out).unwrap();
    assert_eq!(file.f64("adapter.lora.alpha").unwrap(), 8.0);
    let shapes = [("a", "lora_a", [2, 4]), ("a", "lora_b", [4, 3]), ("b", "lora_a", [3, 4]), ("b", "lora_b", [4, 2])];
    for (matrix, part, dims) in shapes {
        let tensor = file.require(&format!("blk.0.{matrix}.weight.{part}")).unwrap();
        assert_eq!(tensor.dims, dims);
        let values = file.data(tensor);
        assert!(values.chunks_exact(4).all(|x| (f32::from_le_bytes(x.try_into().unwrap()) - 1.0).abs() < 0.01));
    }
    drop(file);
    std::fs::remove_file(&out).unwrap();
}
