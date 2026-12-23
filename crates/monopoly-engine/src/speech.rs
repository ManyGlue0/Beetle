//! Answers that are spoken: where the model writes text, a moment of speech can come instead of a token. It is made
//! from the same output as the logits, and read back as the sum of its codes' embeddings.

use anyhow::{Context, Result, bail, ensure};
use monopoly_runtime::{Aloud, Row, Span, Spoken, Tone, speech_hash};

use crate::engine::{Engine, Work};
use crate::network::Network;
use crate::stream::Stream;

/// The tokens that say how an answer goes on.
#[derive(Clone, Copy, Debug)]
pub struct SpeechTokens {
    /// What stands for a moment of speech: the first of these the model has.
    pub moment: &'static [&'static str],
    /// Speech follows, or text and speech in turns.
    pub start: &'static str,
    pub mixed: &'static str,
    /// The text is complete. What is left of its speech follows.
    pub text_end: &'static str,
    /// Tokens and moments of a turn.
    pub turns: [usize; 2],
}

/// The same as tokens of the model.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Marks {
    pub moment: u32,
    pub start: u32,
    pub mixed: u32,
    pub text_end: u32,
    pub turns: [usize; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    Text,
    Speech,
    /// `left`: of this turn; without a number the speech goes on to its end.
    Turns { speaks: bool, left: Option<usize> },
}

/// What an answer goes on with.
#[derive(Clone, Copy, Debug)]
struct Course {
    marks: Marks,
    part: Part,
}

impl Course {
    fn new(marks: Marks, aloud: &Aloud) -> Self {
        let part = match aloud {
            Aloud::Only(_) => Part::Speech,
            Aloud::WithText(_) => Part::Turns { speaks: false, left: Some(marks.turns[0]) },
        };
        Self { marks, part }
    }

    fn speaks(&self) -> bool {
        matches!(self.part, Part::Speech | Part::Turns { speaks: true, .. })
    }

    /// After a token of text.
    fn wrote(&mut self, token: u32) {
        self.part = match self.part {
            Part::Turns { .. } if token == self.marks.text_end => Part::Turns { speaks: true, left: None },
            Part::Text if token == self.marks.start => Part::Speech,
            Part::Text if token == self.marks.mixed => {
                Part::Turns { speaks: false, left: Some(self.marks.turns[0]) }
            }
            part => self.counted(part),
        };
    }

    /// After a moment of speech; `end`: it was the end.
    fn said(&mut self, end: bool) {
        self.part = if end { Part::Text } else { self.counted(self.part) };
    }

    fn counted(&self, part: Part) -> Part {
        match part {
            Part::Turns { speaks, left: Some(1) } => {
                Part::Turns { speaks: !speaks, left: Some(self.marks.turns[usize::from(!speaks)]) }
            }
            Part::Turns { speaks, left } => Part::Turns { speaks, left: left.map(|n| n - 1) },
            part => part,
        }
    }
}

/// An answer that is being spoken.
pub(crate) struct Talk {
    tone: Tone,
    course: Course,
    /// The codes of the moment that was given last, if it was one, and not read yet.
    next: Option<Vec<u16>>,
    said: Spoken,
}

impl<N: Network> Engine<N> {
    /// Get a stream ready for an answer.
    pub(crate) fn begin_speech(&mut self, row: &Row) -> Result<()> {
        let stream = &mut self.streams[row.stream];
        stream.talk = None;
        let Some(aloud) = row.aloud else { return Ok(()) };
        let speaking = self.senses.as_ref().and_then(|s| s.speaking.as_ref());
        let (Some(speaking), Some(marks)) = (speaking, self.marks) else {
            bail!("this model cannot speak, or it was loaded without its voice (--images)");
        };
        ensure!(row.allowed.is_none(), "an answer in a certain form cannot be spoken");
        // it stays with the stream, since recorded passes use it
        let mouth = match &mut stream.mouth {
            Some(mouth) => mouth,
            none => none.insert(speaking.mouth(&self.gpu)?),
        };
        speaking.begin(&self.gpu, mouth)?;
        let course = Course::new(marks, &aloud);
        stream.talk = Some(Talk { tone: *aloud.tone(), course, next: None, said: Spoken::default() });
        Ok(())
    }

    /// What comes after the last token of a stream: another one, or a moment of speech.
    pub(crate) fn next_of(&mut self, row: &Row) -> Result<u32> {
        let s = row.stream;
        if self.streams[s].talk.as_ref().is_some_and(|talk| talk.course.speaks()) {
            return self.speak(s);
        }
        let token = self.choose(s, row.sampling, row.allowed)?;
        if let Some(talk) = &mut self.streams[s].talk {
            talk.course.wrote(token);
        }
        Ok(token)
    }

    fn speak(&mut self, s: usize) -> Result<u32> {
        let speaking = self.senses.as_ref().and_then(|s| s.speaking.as_ref()).context("there is no voice")?;
        let hidden = self.hidden.as_ref().context("there is no output to speak from")?;
        const SILENT: &str = "the stream does not speak";
        let Stream { mouth: Some(mouth), talk: Some(talk), .. } = &self.streams[s] else { bail!(SILENT) };
        speaking.ask(&self.gpu, mouth, &talk.tone)?;
        self.run(Work::Speak(s), || speaking.frame(&self.gpu, hidden.ptr, mouth))?;
        let Stream { mouth: Some(mouth), talk: Some(talk), .. } = &mut self.streams[s] else { bail!(SILENT) };
        let frame = speaking.take(&self.gpu, mouth)?;
        talk.course.said(frame.end);
        talk.said.samples.extend(frame.samples);
        talk.said.codes.extend(&frame.codes);
        talk.said.ended |= frame.end;
        talk.next = Some(frame.codes);
        Ok(self.marks.context("there is no token for speech")?.moment)
    }

    /// Read the token given last, or the moment of speech that it stands for.
    pub(crate) fn read_next(&mut self, s: usize) -> Result<()> {
        let token = self.streams[s].next.take().context("no token to read")?;
        let Some(codes) = self.streams[s].talk.as_mut().and_then(|talk| talk.next.take()) else {
            return self.step(s, token);
        };
        self.streams[s].hear(&codes);
        self.step_speech(s, token)
    }

    pub(crate) fn take_spoken(&mut self, s: usize) -> Spoken {
        self.streams[s].talk.as_mut().map_or_else(Spoken::default, |talk| std::mem::take(&mut talk.said))
    }

    /// Where the row is that a stream reads for the moment of speech that it gave last.
    pub(crate) fn said_row(&self, s: usize) -> Result<u64> {
        Ok(self.streams[s].mouth.as_ref().context("the stream does not speak")?.next.ptr)
    }
}

/// Add a moment of speech at position `at` to the images and sounds of a stream.
pub(crate) fn add_moment(images: &mut Vec<Span>, at: usize, codes: &[u16]) {
    match images.last_mut() {
        Some(last) if last.spoken && last.end() == at => {
            last.columns += 1;
            last.hash = speech_hash(last.hash, codes);
        }
        _ => {
            let hash = speech_hash(0, codes);
            images.push(Span { first: at, columns: 1, rows: 1, breaks: false, sound: true, spoken: true, hash });
        }
    }
}

#[cfg(test)]
mod tests {
    use monopoly_runtime::Answer;

    use super::*;

    const MARKS: Marks = Marks { moment: 1, start: 2, mixed: 3, text_end: 4, turns: [2, 3] };
    const TONE: Tone = Tone { temperature: 0.0, top_k: 0, penalty: 1.0, window: 0, seed: 0 };

    /// The kinds of what follows, `t` and `s`, when the text ends with token `end` and the speech with moment `last`.
    fn course(aloud: Aloud, end: usize, last: usize, n: usize) -> String {
        let mut course = Course::new(MARKS, &aloud);
        let (mut tokens, mut moments) = (0, 0);
        let mut next = || {
            if course.speaks() {
                moments += 1;
                course.said(moments == last);
                return 's';
            }
            tokens += 1;
            course.wrote(if tokens == end { MARKS.text_end } else { 9 });
            't'
        };
        (0..n).map(|_| next()).collect()
    }

    #[test]
    fn courses() {
        assert_eq!(course(Aloud::WithText(TONE), 5, 11, 20), "ttsssttssstssssstttt");
        assert_eq!(course(Aloud::WithText(TONE), 2, 4, 8), "ttsssstt");
        assert_eq!(course(Aloud::Only(TONE), 0, 3, 5), "ssstt");
    }

    #[test]
    fn a_stream_knows_its_answer() {
        let (mut spans, mut answer) = (Vec::new(), Answer::default());
        for (i, spoken) in [false, true, true, false, true].into_iter().enumerate() {
            if spoken {
                let codes = [i as u16, 5];
                add_moment(&mut spans, i, &codes);
                answer.speak(MARKS.moment, &codes);
            } else {
                answer.write(9);
            }
        }
        assert!(answer.input().spans().eq(spans));
    }
}
