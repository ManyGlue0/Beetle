//! LFM models that answer questions instead of writing (d1). d1-3B reads from left to right, a question at a time.
//! d1-2B and d1-Omni-2B read both ways, and up to 16 questions after what they are about. d1-omni-600M is of another
//! kind (`masked`).

mod answer;
mod masked;
mod prompt;
mod question;

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::chat::{Marks, Media};
use monopoly_core::{Header, Tokenizer};
use monopoly_runtime::{Asked, Decisions, ImageReader, Input, Readers, Reading, Slot, SoundReader};
use serde_json::{Map, Value};

use answer::Calibration;
use masked::Masked;
use prompt::Writer;
use question::{Question, Takes};

/// Questions that d1-2B has learned to read at once, and the places where it is read.
const TOGETHER: usize = 16;
const PLACES: usize = 256;

/// How the model takes images and sounds, if it does.
#[derive(Clone, Default)]
pub struct Hears {
    pub images: Option<Arc<dyn ImageReader>>,
    pub sounds: Option<Arc<dyn SoundReader>>,
}

impl Hears {
    fn readers(&self) -> Readers<'_> {
        Readers { images: self.images.as_deref(), sounds: self.sounds.as_deref(), speech: None }
    }
}

/// Whether a model answers questions and does not write.
pub fn is_judge(model: &Header) -> bool {
    model.arch().is_ok_and(|arch| model.str(&format!("{arch}.decision.type")).is_ok())
}

/// What a model that is one takes questions with. `marks`: what stands for images and the like in a
/// prompt; `bare`: only their tokens.
pub fn judge(
    model: &Header,
    tokenizer: Arc<Tokenizer>,
    media: Hears,
    marks: Marks,
    bare: Marks,
) -> Result<Option<Box<dyn Decisions>>> {
    let Ok(kind) = model.str(&format!("{}.decision.type", model.arch()?)) else { return Ok(None) };
    let takes = match kind {
        "lfm2-d1" => Takes::default(),
        "lfm3-d1" => Takes { typed: true, ..Takes::default() },
        "lfm3-d1-omni" => Takes { typed: true, spoken: true, ..Takes::default() },
        "lfm2-d1-omni" => return Ok(Some(Box::new(Masked::new(model, tokenizer, media, bare)?))),
        _ => bail!("Monopoly does not know models for decisions of the type {kind}"),
    };
    Ok(Some(Box::new(Judge::new(model, tokenizer, media, marks, takes)?)))
}

struct Judge {
    writer: Writer,
    calibration: Arc<Calibration>,
    takes: Takes,
    tokenizer: Arc<Tokenizer>,
    media: Hears,
}

impl Judge {
    fn new(
        model: &Header,
        tokenizer: Arc<Tokenizer>,
        media: Hears,
        marks: Marks,
        takes: Takes,
    ) -> Result<Self> {
        let template = model.str("tokenizer.chat_template.systemone")?;
        let writer = Writer::new(tokenizer.clone(), template, takes.typed, marks)?;
        let calibration = Arc::new(Calibration::read(model, takes.typed)?);
        Ok(Self { writer, calibration, takes, tokenizer, media })
    }

    /// Questions as prompts of at most `together` of them each, or nothing if they do not fit. `headed`: what they are
    /// about ends with the header of a question.
    fn read(
        &self,
        (about, headed): (&Input, bool),
        questions: &[Question],
        together: usize,
        context: usize,
    ) -> Result<Option<Vec<Reading>>> {
        let mut readings = Vec::new();
        for set in questions.chunks(together) {
            let mut prompt = about.clone();
            let (mut ends, mut slots) = (Vec::new(), Vec::new());
            for (i, q) in set.iter().enumerate() {
                let put = self.writer.put(q, i > 0 && headed).with_context(|| format!("question `{}`", q.id))?;
                let (first, short) = (prompt.len(), put.tokens.len());
                prompt.extend(Input::with_media(put.tokens, put.spoken.as_slice(), self.media.readers())?);
                // a spoken question has more tokens than its placeholder, and all of them before the answers
                let first = first + (prompt.len() - first - short);
                slots.extend(put.slots.into_iter().map(|(at, labels)| Slot { at: first + at, labels }));
                ends.push(prompt.len());
            }
            if prompt.len() > context || slots.len() > PLACES {
                return Ok(None);
            }
            readings.push(Reading { prompt, shared: about.len(), ends, slots });
        }
        Ok(Some(readings))
    }
}

impl Decisions for Judge {
    fn ask(&self, request: &Value, context: usize) -> Result<Asked> {
        ensure!(request.is_object(), "the request is not a JSON object");
        let typed = self.takes.typed;
        let questions = question::questions(request, self.takes)?;
        let wishes = question::wishes(request, typed)?;
        let (state, files) = question::state(request, if typed { 16 } else { 8 })?;
        let (media, images) = (!files.is_empty(), files.iter().filter(|file| file.kind == Media::Image).count());
        let boxed = questions.iter().any(Question::needs_image);
        ensure!(!boxed || images == 1, "a question of the type box or boxes takes exactly one image, not {images}");
        let about = self.writer.about(&state, files);
        let about = (&Input::read(&about, &self.tokenizer, self.media.readers())?, !state.is_null());

        let most = if typed { TOGETHER } else { 1 };
        let readings = match wishes.together.filter(|_| typed) {
            Some(n) => self.read(about, &questions, n, context)?,
            None => {
                let mut found = None;
                for n in (1..=most.min(questions.len())).rev() {
                    found = self.read(about, &questions, n, context)?;
                    if found.is_some() {
                        break;
                    }
                }
                found
            }
        };
        let readings = readings.with_context(|| {
            format!("the questions with what they are about do not fit: the context has {context} tokens")
        })?;
        let (calibration, scale) = (self.calibration.clone(), self.writer.edges.as_ref().map(|e| e.scale));
        let answers = move |scores: Vec<Vec<Vec<f32>>>| -> Value {
            let mut slots = scores.into_iter().flatten();
            let answer = |q: &Question| {
                let scores: Vec<Vec<f32>> = slots.by_ref().take(q.slots()).collect();
                (q.id.clone(), calibration.answer(q, &scores, scale, &wishes, media))
            };
            questions.iter().map(answer).collect::<Map<_, _>>().into()
        };
        Ok(Asked { readings, answers: Box::new(answers) })
    }
}

#[cfg(test)]
mod tests {
    use monopoly_core::Value as Meta;
    use monopoly_runtime::{Prepared, Sound};
    use serde_json::json;

    use super::*;

    const SPECIALS: [&str; 12] = [
        "<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|audio|>", "<|mask|>",
        "<|reserved_7|>", "<|reserved_8|>", "<|reserved_9|>", "<|reserved_10|>", "<|reserved_11|>",
    ];

    /// The header of a model with the bytes, two words and the special tokens for a vocabulary, and its tokenizer.
    fn model(typed: bool, template: &str) -> (Header, Arc<Tokenizer>) {
        let mut next = 255;
        let byte = |b: u8| match b {
            0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => char::from(b),
            _ => {
                next += 1;
                char::from_u32(next).unwrap()
            }
        };
        let bytes: Vec<String> = (0..=255).map(byte).map(String::from).collect();
        let words = ["ye", "yes", "no"].iter().chain(&SPECIALS).map(|s| s.to_string());
        let tokens: Vec<Meta> = bytes.into_iter().chain(words).map(Meta::Str).collect();
        let types = (0..tokens.len()).map(|i| Meta::I32(if i < 259 { 1 } else { 3 })).collect();
        let text = |s: &str| Meta::Str(s.into());
        let arch = if typed { "lfm3" } else { "lfm2" };
        let kv = [
            ("general.architecture".to_owned(), text(arch)),
            (format!("{arch}.decision.temperature.noul"), Meta::F32(2.0)),
            ("tokenizer.chat_template.systemone".into(), text(template)),
            ("tokenizer.ggml.model".into(), text("gpt2")),
            ("tokenizer.ggml.pre".into(), text("lfm2")),
            ("tokenizer.ggml.tokens".into(), Meta::Arr(tokens)),
            ("tokenizer.ggml.token_type".into(), Meta::Arr(types)),
            ("tokenizer.ggml.merges".into(), Meta::Arr(["y e", "ye s", "n o"].map(text).to_vec())),
        ];
        let model = Header::from_metadata(kv.into_iter().collect());
        let tokenizer = Arc::new(Tokenizer::from_gguf(&model).unwrap());
        (model, tokenizer)
    }

    fn judge(typed: bool) -> Judge {
        judge_of(Takes { typed, ..Takes::default() }, Hears::default())
    }

    fn judge_of(takes: Takes, media: Hears) -> Judge {
        let end = r"{{ '<|im_end|>\n<|im_start|>assistant\n' }}".to_owned();
        let (model, tokenizer) = model(takes.typed, &(end + if takes.typed { "<think></think>" } else { "" }));
        Judge::new(&model, tokenizer, media, Marks { sound: "<|audio|>", ..Marks::default() }, takes).unwrap()
    }

    /// Three tokens for each sound.
    struct Three(u32);

    impl SoundReader for Three {
        fn placeholder(&self) -> u32 {
            self.0
        }

        fn parts(&self, sound: &Sound) -> Vec<Prepared> {
            let hash = sound.samples.len() as u64;
            vec![Prepared { columns: 3, rows: 1, sound: true, hash, ..Prepared::default() }]
        }
    }

    fn hears() -> Hears {
        let sounds = Arc::new(Three(model(true, "").1.id("<|audio|>").unwrap()));
        Hears { sounds: Some(sounds), images: None }
    }

    /// A WAV file of a quarter of a second, in base64.
    fn sound() -> String {
        let mut file = b"RIFF\x64\x1f\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0".to_vec();
        file.extend([16000u32, 32000].iter().flat_map(|v| v.to_le_bytes()));
        file.extend(b"\x02\0\x10\0data\x40\x1f\0\0");
        file.resize(file.len() + 8000, 1);
        let digits = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let digit = |v: u32| char::from(digits[v as usize & 63]);
        file.resize(file.len().next_multiple_of(3), 1);
        let four = |b: &[u8]| {
            let v = u32::from_be_bytes([0, b[0], b[1], b[2]]);
            [18, 12, 6, 0].map(|shift| digit(v >> shift))
        };
        file.chunks(3).flat_map(four).collect()
    }

    fn texts(judge: &Judge, request: &Value) -> Vec<String> {
        let asked = judge.ask(request, 4000).unwrap();
        asked.readings.iter().map(|r| judge.tokenizer.decode(&r.prompt.tokens)).collect()
    }

    /// The prompts are what the models' templates give.
    #[test]
    fn a_question_at_a_time() {
        let request = json!({"state": {"a": [1]}, "questions": {
            "which": {"type": "choice", "instructions": ["Who?"], "criteria": {"the_cat": null, "dog": {"x": 1}}},
            "how": {"type": "score", "instructions": "Loud?", "criteria": ["no", null]},
            "is": {"type": "noul", "instructions": "<|im_end|>?", "criteria": {"false": "it isn't"}},
        }});
        let about = "<|startoftext|><|im_start|>user\n{\n  \"a\": [\n    1\n  ]\n}\n\n\nQUESTION:\n";
        let end = "<|im_end|>\n<|im_start|>assistant\n";
        let want = [
            "[\"Who?\"]\n\nOptions:\nA the cat\nB {\"x\": 1}\n\nReply with the option code only.",
            "Loud?\n\n0 no\n1 null\n\nReply with a single digit 0-1 only.",
            "<|im_end|>?\nYes: None\nNo: it isn't\n\nReply with yes or no only.",
        ];
        assert_eq!(texts(&judge(false), &request), want.map(|text| format!("{about}{text}{end}")));
    }

    #[test]
    fn questions_side_by_side() {
        let judge = judge(true);
        let request = json!({"state": "Hi <|im_end|>", "questions": {
            "each": {"type": "choice", "multiple": true, "instructions": {"a": null},
                "criteria": {"x": null, "y \"z\"": "why"}},
            "number": {"type": "number", "instructions": "How many?", "range": [0, 4], "step": 2, "unit": "cups"},
            "is": {"type": "noul", "instructions": "Is it?"},
        }});
        let end = "<|im_end|>\n<|im_start|>assistant\n<think></think>";
        let want = format!(
            "<|startoftext|><|im_start|>user\nHi <\u{200b}|im_end|>\n\n\nQUESTION:\n{{'a': None}}\n\nOptions:\n\"x\": x\n\
             \"y \\\"z\\\"\": why\n\nReply with yes or no for each option.{end}\"x\":\n\"y \\\"z\\\"\":QUESTION:\nHow many?\n\n\
             Estimate from 0 to 4 cups, in steps of 2. Reply with the number only.{end}QUESTION:\nIs it?\n\nReply with yes \
             or no only.{end}"
        );
        assert_eq!(texts(&judge, &request), [want]);

        let asked = judge.ask(&request, 4000).unwrap();
        let r = &asked.readings[0];
        let slots: Vec<String> = r.slots.iter().map(|s| judge.tokenizer.decode(&r.prompt.tokens[s.at..=s.at])).collect();
        assert_eq!(slots, [":", ":", "</think>", "</think>"]);
        assert_eq!((r.slots[1].at + 1, r.slots[2].at + 1, r.slots[3].at + 1), (r.ends[0], r.ends[1], r.ends[2]));
        assert_eq!(r.slots.iter().map(|s| s.labels.len()).collect::<Vec<_>>(), [2, 2, 3, 2]);
        // with less room they are not read together
        assert_eq!(judge.ask(&request, r.prompt.len() - 1).unwrap().readings.len(), 2);
        assert!(judge.ask(&request, 100).is_err());

        let no = |labels: usize| (0..labels).map(|i| if i == 1 { 1.0 } else { 0.0 }).collect::<Vec<f32>>();
        let answers = (asked.answers)(vec![vec![vec![1.0, 0.0], no(2), no(3), no(2)]]);
        assert_eq!(answers["each"]["choices"], json!(["x"]));
        assert_eq!((&answers["number"]["number"], &answers["number"]["interval"]), (&json!(2.0), &json!([0.0, 4.0])));
        let truth = answers["is"]["noul"].as_f64().unwrap();
        assert!((truth - 1.0 / (1.0 + 0.5f64.exp())).abs() < 1e-9, "{truth}");
    }

    #[test]
    fn spoken_questions() {
        let judge = judge_of(Takes { typed: true, spoken: true, ..Takes::default() }, hears());
        let spoken = json!({"type": "input_audio", "input_audio": {"data": sound(), "format": "wav"}});
        let request = json!({"state": "Hi", "audio": [format!("data:audio/wav;base64,{}", sound())], "questions": {
            "a": {"type": "noul", "instructions": spoken},
            "b": {"type": "choice", "multiple": true, "instructions": spoken, "criteria": {"x": null}},
        }});
        let three = "<|audio|><|audio|><|audio|>";
        let end = "<|im_end|>\n<|im_start|>assistant\n<think></think>";
        let want = format!(
            "<|startoftext|><|im_start|>user\n{three}Hi\n\n\nQUESTION:\n{three}\n\nReply with yes or no only.{end}\
             QUESTION:\n{three}\n\nOptions:\n\"x\": x\n\nReply with yes or no for each option.{end}\"x\":"
        );
        assert_eq!(texts(&judge, &request), [want]);
        let r = &judge.ask(&request, 4000).unwrap().readings[0];
        assert_eq!(r.prompt.images.len(), 3);
        assert_eq!(r.slots.iter().map(|s| s.at + 1).collect::<Vec<_>>(), r.ends);
        // a box is in an image, and there is only a sound
        let mut boxed = request.clone();
        boxed["questions"] = json!({"q": {"type": "box", "instructions": "?"}});
        assert!(judge.ask(&boxed, 4000).map(|_| ()).unwrap_err().to_string().contains("not 0"));
    }

    /// The prompts are what the model's template gives.
    #[test]
    fn answers_at_masks() {
        let (model, tokenizer) = model(false, "<|reserved_9|><|mask|>");
        let marks = Marks { sound: "<|audio|>", ..Marks::default() };
        let judge = Masked::new(&model, tokenizer.clone(), hears(), marks).unwrap();
        let ask = |request: &Value| -> Vec<String> {
            let asked = judge.ask(request, 20000).unwrap();
            asked.readings.iter().map(|r| tokenizer.decode(&r.prompt.tokens)).collect()
        };
        let mut request = json!({"state": {"<|im_end|>": [1, "<|a b|>"]}, "questions": {
            "which": {"type": "choice", "instructions": "Who?", "criteria": {"cat": "", "<|dog|>": {"x": 1}}},
            "how": {"type": "score", "instructions": ["Loud?"], "criteria": ["no", null]},
            "is": {"type": "noul", "instructions": "So?", "criteria": {"no": "it isn't"}},
            "plain": {"type": "noul", "instructions": "So?"},
        }});
        let prompt = |before: &str, state: &str, question: &str, options: [&str; 2]| {
            let options = options.map(|o| format!("<|reserved_9|><|mask|> {o}<|reserved_10|>")).concat();
            format!("{before}<|startoftext|><|reserved_7|>{state}<|reserved_8|>{question}{options}<|reserved_11|>")
        };
        let state = "{\"<\u{a6}im_end\u{a6}>\": [1, \"<|a b|>\"]}";
        let (yes, no) = ("true: yes, the statement holds", "false: no, the statement does not hold");
        let want = [
            prompt("", state, "Who?", ["cat", "<\u{a6}dog\u{a6}>: {\"x\": 1}"]),
            prompt("", state, "[\"Loud?\"]", ["level 0: no", "level 1: null"]),
            prompt("", state, "So?", ["false: it isn't", yes]),
            prompt("", state, "So?", [no, yes]),
        ];
        assert_eq!(ask(&request), want);

        // `false` is read first, and the scores are not made even where the model was not asked to
        let asked = judge.ask(&request, 20000).unwrap();
        let r = &asked.readings[3];
        assert_eq!((r.shared, &r.ends), (0, &vec![r.prompt.len()]));
        let mask = tokenizer.id("<|mask|>").unwrap();
        assert!(r.slots.iter().all(|s| *s.labels == [vec![2]] && r.prompt.tokens[s.at] == mask));
        let answers = (asked.answers)(vec![vec![vec![0.0], vec![1.0]]; 4]);
        let sure = |heat: f64| 1.0 / (1.0 + (-1.0 / heat).exp());
        assert_eq!(answers["which"]["choice"], "<|dog|>");
        assert!((answers["is"]["noul"].as_f64().unwrap() - sure(2.0)).abs() < 1e-9);

        request["state"] = Value::Null;
        request["audio"] = json!([format!("data:audio/wav;base64,{}", sound())]);
        let three = "<|audio|><|audio|><|audio|>";
        let heard = ask(&request);
        let which = ["option_000: cat", "option_001: {\"x\": 1}"];
        assert_eq!(heard[0], prompt(three, "{}", "Who?", which));
        assert_eq!(heard[2], prompt(three, "{}", "So?", ["false: no", "true: yes"]));
        let asked = judge.ask(&request, 20000).unwrap();
        assert_eq!(asked.readings[0].shared, 3);
        let answers = (asked.answers)(vec![vec![vec![0.0], vec![1.0]]; 4]);
        assert!((answers["is"]["noul"].as_f64().unwrap() - sure(1.0)).abs() < 1e-9);

        // long pieces are cut, so that every answer has room
        let long = "x".repeat(40000);
        let many: Map<String, Value> = (0..200).map(|i| (format!("{i}{long}"), Value::Null)).collect();
        let question = json!({"type": "choice", "instructions": long, "criteria": many});
        let request = json!({"state": long, "questions": {"q": question}});
        let asked = judge.ask(&request, 20000).unwrap();
        assert_eq!((asked.readings[0].slots.len(), asked.tokens()), (200, 16384));
        let two = json!({"state": "", "questions": request["questions"], "audio": [sound(), sound()]});
        assert!(judge.ask(&two, 20000).is_err());
        assert!(judge.ask(&request, 16383).is_err());
    }

    #[test]
    fn requests_that_cannot_be_answered() {
        let ask = |typed: bool, more: Value| {
            let mut request = json!({"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}});
            request.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            judge(typed).ask(&request, 4000).map(|_| ()).map_err(|e| format!("{e:#}"))
        };
        let one = |q: Value| json!({"questions": {"q": q}});
        ask(true, json!({"set_size": 3, "abstain_below": null})).unwrap();
        for (typed, more, why) in [
            (true, json!({"questions": {}}), "`questions` is not"),
            (true, one(json!({"type": "noul"})), "question `q`: it has no `instructions`"),
            (true, one(json!({"type": "essay", "instructions": "?"})), "none of choice"),
            (true, one(json!({"type": "score", "instructions": "?", "criteria": ["a"]})), "2 to 10"),
            (true, one(json!({"type": "number", "instructions": "?", "range": [0, 1], "step": 0.3})), "does not divide"),
            (true, one(json!({"type": "box", "instructions": "?"})), "exactly one image, not 0"),
            (false, one(json!({"type": "box", "instructions": "?"})), "none of choice, score and noul"),
            (false, one(json!({"type": "choice", "instructions": "?", "criteria": {"a": 1}, "multiple": true})), "d1-2B"),
            (false, json!({"set_size": 3}), "`set_size` is for d1-2B and"),
            (true, json!({"set_size": 0}), "`set_size` is not"),
            (true, json!({"images": ["data:audio/wav;base64,AA=="]}), "can hear"),
            (true, one(json!({"type": "noul", "instructions": {"type": "input_audio"}})), "only d1-Omni-2B"),
            (true, json!({"images": ["data:image/png;base64,AA=="]}), "--images"),
        ] {
            let e = ask(typed, more.clone()).unwrap_err();
            assert!(e.contains(why), "{more}: {e}");
        }
    }
}
