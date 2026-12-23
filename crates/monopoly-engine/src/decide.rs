//! Models that answer questions instead of writing. Some read a prompt from left to right like the others, and what all
//! questions are about only once. Those that read it both ways take several questions at once.

use anyhow::{Context, Result, ensure};
use monopoly_core::Sampling;
use monopoly_cuda::attention::Sets;
use monopoly_runtime::{ImageRows, Input, Model, Placed, Reading, Row, Scores};

use crate::engine::Engine;
use crate::network::{Config, Network};
use crate::pass::{Pass, Seen, Tokens};

/// Answers whose logits are computed at once.
const AT_ONCE: usize = 32;

/// The images of a prompt and their embeddings, for the next one if it has the same.
type Encoded = (Vec<Placed>, Vec<ImageRows>);

impl<N: Network> Engine<N> {
    pub(crate) fn decide_all(&mut self, readings: &[Reading]) -> Result<Scores> {
        let whole = self.config().both_ways();
        for r in readings {
            let (n, context) = (r.prompt.len(), self.state.rooms.positions);
            ensure!(n <= context, "a prompt with questions has {n} tokens and the context {context}");
            let grows = [r.shared].iter().chain(&r.ends).is_sorted_by(|a, b| a < b);
            let right = (r.shared > 0 || whole) && grows && r.ends.last() == Some(&n);
            ensure!(right, "questions that do not follow each other");
            let inside = r.slots.iter().all(|s| s.at < n && !s.labels.is_empty());
            let ordered = r.slots.is_sorted_by(|a, b| a.at < b.at);
            ensure!(inside && ordered && !r.slots.is_empty(), "answers outside of the prompt or in another order");
            let labels = r.slots.iter().flat_map(|s| s.labels.iter().flatten());
            let known = labels.chain(&r.prompt.tokens).all(|&t| (t as usize) < self.shape.vocab);
            ensure!(known, "a token is outside the vocabulary of {}", self.shape.vocab);
            r.prompt.check_images(self.readers())?;
        }
        if whole {
            let mut encoded = Encoded::default();
            return readings.iter().map(|r| self.read_whole(r, &mut encoded)).collect();
        }
        readings.iter().map(|r| self.read_in_order(r)).collect()
    }

    /// From left to right, going on from what the last questions were about if this one is about it too.
    fn read_in_order(&mut self, r: &Reading) -> Result<Vec<Vec<f32>>> {
        let one = r.slots.len() == 1 && r.ends.len() == 1 && r.slots[0].at + 1 == r.prompt.len();
        ensure!(one, "this model takes one question at a time and answers at its end");
        let row = Row { stream: 0, sampling: &Sampling::GREEDY, allowed: None, aloud: None, most: 1 };
        let mut begin = |prompt: &Input, keep: bool| -> Result<()> {
            self.begin(row, prompt, keep, &mut |_| true)?.context("the prompt was not read")?;
            Ok(())
        };
        begin(&r.prompt.first(r.shared), true)?;
        begin(&r.prompt, false)?;
        Ok(vec![r.slots[0].scores(&self.logits()?)])
    }

    fn read_whole(&mut self, r: &Reading, encoded: &mut Encoded) -> Result<Vec<Vec<f32>>> {
        self.settle(0)?;
        self.reset(0)?;
        if encoded.0 != r.prompt.images {
            *encoded = (r.prompt.images.clone(), self.encode_images(&r.prompt.images, 0)?);
        }
        let n = r.prompt.len();
        self.ensure_batch(n)?;
        let table = Sets::table(r.shared, &r.ends, self.config().shared_apart());
        let b = self.batch.as_ref().expect("there is room for a chunk");
        let pass = self.pass(b, n, Tokens::Next { stream: 0, first: Some(0), slots: None });
        let sets = if pass.prefix().is_some() {
            Seen::Sets { own: self.gpu.upload(table.as_flattened())?, shared: r.shared }
        } else {
            let (list, count) = Sets::cells(r.shared, &table);
            Seen::Listed { list: self.gpu.upload(&list)?, count: self.gpu.upload(&count)?, shared: r.shared }
        };
        let pass = Pass { images: &encoded.1, sets: Some(&sets), ..pass };
        self.settle_weights(n)?;
        self.gpu.write(b.tokens.ptr, &r.prompt.tokens)?;
        self.gpu.write(b.position.ptr, &[0i32])?;
        pass.layers()?;
        pass.finish()?;
        if let Some(scores) = self.net.scores(&pass, r)? {
            return Ok(scores);
        }
        pass.gather(&r.slots.iter().map(|s| s.at).collect::<Vec<_>>())?;
        let vocab = self.shape.vocab;
        let rows = self.gpu.alloc(r.slots.len().min(AT_ONCE) * vocab * size_of::<f32>())?;
        let mut scores = Vec::with_capacity(r.slots.len());
        for slots in r.slots.chunks(AT_ONCE) {
            pass.gathered(scores.len(), slots.len(), rows.ptr)?;
            let logits: Vec<f32> = self.gpu.read(rows.ptr, slots.len() * vocab)?;
            scores.extend(slots.iter().zip(logits.chunks_exact(vocab)).map(|(slot, logits)| slot.scores(logits)));
        }
        self.check_cpu()?;
        Ok(scores)
    }
}
