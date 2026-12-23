//! How the models that speak are asked to. LFM3 opens an answer with a token that says what follows, text and speech in
//! turns or only speech. LFM2.5 does what its system message says.

use anyhow::{Context, Result, ensure};
use monopoly_core::chat::{Effort, Message, Prompt, Role};
use monopoly_engine::SpeechTokens;
use monopoly_runtime::{Speaker, Tone};

use crate::chat::{Style, prompt, starts_with_mark};

/// What stands for a moment of speech is LFM3's own token for it, and one in LFM2.5 that nothing uses.
pub const SPEECH: SpeechTokens = SpeechTokens {
    moment: &["<|audio_out|>", "<|reserved_123|>"],
    start: "<|audio_start|>",
    mixed: "<|mixed_start|>",
    text_end: "<|text_end|>",
    turns: [6, 12],
};

/// LFM3's languages by their codes, as its template for reading aloud has them.
const LANGUAGES: [(&str, &str); 20] = [
    ("en", "American English"),
    ("en-us", "American English"),
    ("en-gb", "British English"),
    ("ar", "Arabic"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("es", "Spanish"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("he", "Hebrew"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("sv", "Swedish"),
    ("tr", "Turkish"),
    ("zh", "Chinese"),
];
const CODES: [&str; 20] = {
    let mut codes = [""; 20];
    let mut i = 0;
    while i < 20 {
        codes[i] = LANGUAGES[i].0;
        i += 1;
    }
    codes
};

/// A voice, as LFM2.5 is told to have it, by what the API calls it.
const LFM2_VOICES: [(&str, &str); 4] =
    [("us-female", "US female"), ("us-male", "US male"), ("uk-female", "UK female"), ("uk-male", "UK male")];

pub struct Voice {
    pub style: Style,
    /// How the files say that the model is to sound. Only LFM3's do.
    pub tone: Option<Tone>,
}

impl Voice {
    fn language(&self, code: &str) -> Result<&'static str> {
        let same = |s: &str| s.eq_ignore_ascii_case(code);
        let found = LANGUAGES.iter().find(|(own, name)| same(own) || same(name));
        ensure!(self.tone.is_some(), "this model has no choice of languages, it speaks English");
        Ok(found.with_context(|| format!("no language `{code}`; there are: {}", self.languages().join(", ")))?.1)
    }

    fn voice(&self, name: Option<&str>) -> Result<Option<&'static str>> {
        let Some(name) = name else { return Ok(None) };
        let own = |own: &&str| own.eq_ignore_ascii_case(name);
        let lfm2 = LFM2_VOICES.iter().find(|(key, _)| own(key)).map(|(_, told)| *told);
        let found = if self.tone.is_some() { ["female", "male"].into_iter().find(own) } else { lfm2 };
        found.map(Some).with_context(|| format!("no voice `{name}`; there are: {}", self.voices().join(", ")))
    }
}

impl Speaker for Voice {
    fn voices(&self) -> &[&str] {
        match self.tone {
            Some(_) => &["female", "male"],
            None => &["us-female", "us-male", "uk-female", "uk-male"],
        }
    }

    fn languages(&self) -> &[&str] {
        if self.tone.is_some() { &CODES } else { &[] }
    }

    fn say(&self, text: &str, voice: Option<&str>, language: Option<&str>) -> Result<Prompt> {
        let voice = self.voice(voice)?;
        let language = language.map(|code| self.language(code)).transpose()?;
        let system = match self.tone {
            Some(_) => {
                let (language, voice) = (language.unwrap_or("American English"), voice.unwrap_or("female"));
                format!("Perform TTS in {language} using a {voice} voice.")
            }
            None => format!("Perform TTS. Use the {} voice.", voice.unwrap_or("US female")),
        };
        let messages = [Message::new(Role::System, system), Message::new(Role::User, text)];
        let mut p = prompt(self.style, &messages, &[], Effort::Off);
        p.format(SPEECH.start);
        Ok(p)
    }

    fn system(&self, voice: Option<&str>, language: Option<&str>, text: &str) -> Result<String> {
        let own = match self.tone {
            Some(_) => {
                let language = language.map(|code| self.language(code)).transpose()?;
                let language = language.map_or(String::new(), |name| format!(" in {name}"));
                let voice = self.voice(voice)?.map_or(String::new(), |voice| format!(" using a {voice} voice"));
                if language.len() + voice.len() == 0 {
                    return Ok(text.to_owned());
                }
                format!("Speak{language}{voice}.")
            }
            // it has one voice for conversations
            None => "Respond with interleaved text and audio.".to_owned(),
        };
        Ok(if text.is_empty() { own } else { format!("{own}\n{text}") })
    }

    fn open(&self, prompt: &mut Prompt) {
        if starts_with_mark(self.style) {
            prompt.format(SPEECH.mixed);
        }
    }

    fn tones(&self) -> [Tone; 2] {
        // what its makers use for LFM2.5
        let tone = |temperature, top_k| Tone { temperature, top_k, penalty: 1.0, window: 0, seed: 0 };
        self.tone.map_or([tone(0.8, 64), tone(1.0, 4)], |tone| [tone, tone])
    }
}
