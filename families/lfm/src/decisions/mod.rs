//! LFM models that answer questions instead of writing (d1). d1-3B reads from left to right, a question at a time.
//! d1-2B reads both ways, and up to 16 questions after what they are about.

mod answer;
mod prompt;
mod question;

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::{Header, Tokenizer};
use monopoly_runtime::{Asked, Decisions, ImageReader, Input, Readers, Reading, Slot};
use serde_json::{Map, Value};

use answer::Calibration;
use prompt::Writer;
use question::Question;

/// What each kind of model is called in its file.
const LEFT_TO_RIGHT: &str = "lfm2-d1";
const BOTH_WAYS: &str = "lfm3-d1";
/// Questions that d1-2B has learned to read at once, and the places where it is read.
const TOGETHER: usize = 16;
const PLACES: usize = 256;

pub struct Judge {
    writer: Writer,
    calibration: Arc<Calibration>,
    typed: bool,
    tokenizer: Arc<Tokenizer>,
    images: Option<Arc<dyn ImageReader>>,
    /// What stands for an image.
    image: &'static str,
}

impl Judge {
    /// Of a model that is one.
    pub fn new(
        model: &Header,
        tokenizer: Arc<Tokenizer>,
        images: Option<Arc<dyn ImageReader>>,
        image: &'static str,
    ) -> Result<Option<Self>> {
        let Ok(kind) = model.str(&format!("{}.decision.type", model.arch()?)) else { return Ok(None) };
        let typed = match kind {
            LEFT_TO_RIGHT => false,
            BOTH_WAYS => true,
            _ => bail!("Monopoly does not know models for decisions of the type {kind}"),
        };
        let template = model.str("tokenizer.chat_template.systemone")?;
        let writer = Writer::new(tokenizer.clone(), template, typed)?;
        let calibration = Arc::new(Calibration::read(model, typed)?);
        Ok(Some(Self { writer, calibration, typed, tokenizer, images, image }))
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
                let first = prompt.len();
                slots.extend(put.slots.into_iter().map(|(at, labels)| Slot { at: first + at, labels }));
                prompt.tokens.extend(put.tokens);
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
        let questions = question::questions(request, self.typed)?;
        let wishes = question::wishes(request, self.typed)?;
        let (state, files) = question::state(request, if self.typed { 16 } else { 8 })?;
        let images = files.len();
        let boxed = questions.iter().any(Question::needs_image);
        ensure!(!boxed || images == 1, "a question of the type box or boxes takes exactly one image, not {images}");
        let about = self.writer.about(&state, files, self.image);
        let readers = Readers { images: self.images.as_deref(), sounds: None };
        let about = (&Input::read(&about, &self.tokenizer, readers)?, !state.is_null());

        let most = if self.typed { TOGETHER } else { 1 };
        let readings = match wishes.together.filter(|_| self.typed) {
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
                (q.id.clone(), calibration.answer(q, &scores, scale, &wishes, images > 0))
            };
            questions.iter().map(answer).collect::<Map<_, _>>().into()
        };
        Ok(Asked { readings, answers: Box::new(answers) })
    }
}

#[cfg(test)]
mod tests {
    use monopoly_core::Value as Meta;
    use serde_json::json;

    use super::*;

    const SPECIALS: [&str; 5] = ["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"];

    /// With the bytes, two words and the special tokens for a vocabulary.
    fn judge(typed: bool) -> Judge {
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
        let end = r"{{ '<|im_end|>\n<|im_start|>assistant\n' }}";
        let kv = [
            ("general.architecture".to_owned(), text(arch)),
            (format!("{arch}.decision.type"), text(if typed { BOTH_WAYS } else { LEFT_TO_RIGHT })),
            (format!("{arch}.decision.temperature.noul"), Meta::F32(2.0)),
            ("tokenizer.chat_template.systemone".into(), text(&(end.to_owned() + if typed { "<think></think>" } else { "" }))),
            ("tokenizer.ggml.model".into(), text("gpt2")),
            ("tokenizer.ggml.pre".into(), text("lfm2")),
            ("tokenizer.ggml.tokens".into(), Meta::Arr(tokens)),
            ("tokenizer.ggml.token_type".into(), Meta::Arr(types)),
            ("tokenizer.ggml.merges".into(), Meta::Arr(["y e", "ye s", "n o"].map(text).to_vec())),
        ];
        let model = Header::from_metadata(kv.into_iter().collect());
        let tokenizer = Arc::new(Tokenizer::from_gguf(&model).unwrap());
        Judge::new(&model, tokenizer, None, "").unwrap().unwrap()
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
            (false, json!({"set_size": 3}), "`set_size` is for d1-2B"),
            (true, json!({"set_size": 0}), "`set_size` is not"),
            (true, json!({"images": ["data:audio/wav;base64,AA=="]}), "not take yet"),
            (true, json!({"images": ["data:image/png;base64,AA=="]}), "--images"),
        ] {
            let e = ask(typed, more.clone()).unwrap_err();
            assert!(e.contains(why), "{more}: {e}");
        }
    }
}
