//! BPE tokenizer, loaded from GGUF metadata.
//!
//! Most families merge bytes, each written as a character (GPT-2's mapping). They differ in two things, both chosen by
//! `tokenizer.ggml.pre`: how text is split before merging, and whether a piece that is itself a token is taken whole
//! (llama.cpp's `ignore_merges`). Gemma 4 merges the characters of whole lines, with `▁` for a space, and has tokens
//! like `<0xE2>` for the bytes of characters it does not know.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use fancy_regex::Regex;

use crate::gguf::{Header, Value};

struct PreTokenizer {
    /// Values of `tokenizer.ggml.pre`.
    names: &'static [&'static str],
    /// Applied one after the other: each splits the pieces the ones before it left.
    splits: &'static [&'static str],
    whole_tokens: bool,
}

/// The split patterns as llama.cpp spells them (`(?i:'s|...)` written out as character classes).
const PRE_TOKENIZERS: &[PreTokenizer] = &[
    PreTokenizer {
        names: &["qwen4", "qwen35"],
        splits: &[concat!(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
            r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )],
        whole_tokens: true,
    },
    // o200k
    PreTokenizer {
        names: &["inkling2", "llama4"],
        splits: &[concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )],
        whole_tokens: false,
    },
    PreTokenizer {
        // as Llama 3 does it
        names: &["glm4", "glm5", "lfm2"],
        splits: &[concat!(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )],
        whole_tokens: true,
    },
    // DeepSeek V3 and later
    PreTokenizer {
        names: &["joyai-llm"],
        splits: &[
            r"\p{N}{1,3}",
            "[一-龥\u{3040}-ゟ゠-ヿ]+",
            concat!(
                r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"##,
                r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ),
        ],
        whole_tokens: false,
    },
    PreTokenizer {
        // digits in groups of three, counted from the last one
        names: &[TEKKEN],
        splits: &[concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
            r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )],
        whole_tokens: true,
    },
    PreTokenizer { names: &[GEMMA], splits: &[r"\n+"], whole_tokens: false },
];

/// The value of `tokenizer.ggml.model` for a vocabulary of characters, which has no `tokenizer.ggml.pre`.
const GEMMA: &str = "gemma4";
/// What such a vocabulary has for a space.
const SPACE: &str = "\u{2581}";

/// Mistral 5's.
const TEKKEN: &str = "tekken-num3";

/// Pre-tokenizers of models that expect every text to start with their first token.
const STARTED: [&str; 3] = ["lfm2", GEMMA, TEKKEN];

const TYPE_CONTROL: u64 = 3;
const TYPE_USER_DEFINED: u64 = 4;

pub struct Tokenizer {
    tokens: Vec<String>,
    special: Vec<bool>,
    /// Those of them that are not ones the vocabulary was given for words of its own.
    controls: Vec<u32>,
    ids: HashMap<String, u32>,
    /// (left, right) symbols to (rank, merged symbol). A symbol is a token id, or from `tokens.len()` on an
    /// intermediate that the vocabulary lacks.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// The byte tokens each intermediate symbol falls back to when it is left unmerged.
    fallback: Vec<Vec<u32>>,
    /// Whether characters are merged, and not bytes. Then the symbols that single characters start as.
    characters: Option<HashMap<char, u32>>,
    byte_token: [u32; 256],
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
    /// Special tokens by first character, longest first.
    specials: HashMap<char, Vec<(String, u32)>>,
    splits: Vec<Regex>,
    whole_tokens: bool,
    pub bos: Option<u32>,
    /// Whether a text that is not a chat starts with `bos`.
    starts: bool,
    pub eos: Option<u32>,
}

/// GPT-2's `bytes_to_unicode`: printable bytes map to themselves, the rest to U+0100 on, in order.
fn byte_chars() -> [char; 256] {
    let mut next = 256u32;
    std::array::from_fn(|b| {
        let b = b as u32;
        if matches!(b, 33..=126 | 161..=172 | 174..=255) {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        }
    })
}

impl Tokenizer {
    pub fn from_gguf(g: &Header) -> Result<Self> {
        let model = g.str("tokenizer.ggml.model")?;
        ensure!(["gpt2", GEMMA].contains(&model), "unsupported tokenizer model `{model}`");
        let name = if model == GEMMA { GEMMA } else { g.str("tokenizer.ggml.pre")? };
        let Some(pre) = PRE_TOKENIZERS.iter().find(|p| p.names.contains(&name)) else {
            bail!("unsupported pre-tokenizer `{name}`");
        };

        let tokens: Vec<String> =
            g.arr("tokenizer.ggml.tokens")?.iter().map(|v| v.as_str().unwrap_or_default().to_owned()).collect();
        let mut special = vec![false; tokens.len()];
        let mut controls = Vec::new();
        if let Some(types) = g.get("tokenizer.ggml.token_type").and_then(Value::as_arr) {
            for (i, (s, t)) in special.iter_mut().zip(types).enumerate() {
                // Gemma 4's files call this one a normal token
                let control = t.as_u64() == Some(TYPE_CONTROL) || tokens[i] == "<eos>";
                *s = control || t.as_u64() == Some(TYPE_USER_DEFINED);
                controls.extend(control.then_some(i as u32));
            }
        }
        let mut ids = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(t.clone()).or_insert(i as u32);
        }

        let byte_char = byte_chars();
        let char_byte: HashMap<char, u8> = byte_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let mut byte_token = [0u32; 256];
        for (b, id) in byte_token.iter_mut().enumerate() {
            let token = if model == GEMMA { format!("<0x{b:02X}>") } else { byte_char[b].to_string() };
            *id = *ids.get(&token).with_context(|| format!("the vocabulary has no token for byte {b:#04x}"))?;
        }

        let mut fallback = Vec::new();
        let mut intermediates: HashMap<String, u32> = HashMap::new();
        let mut symbol = |s: &str| {
            if let Some(&id) = ids.get(s).or_else(|| intermediates.get(s)) {
                return id;
            }
            let id = (tokens.len() + fallback.len()) as u32;
            fallback.push(match model {
                GEMMA => s.bytes().map(|b| byte_token[b as usize]).collect(),
                _ => s.chars().filter_map(|c| char_byte.get(&c)).map(|&b| byte_token[b as usize]).collect(),
            });
            intermediates.insert(s.to_owned(), id);
            id
        };
        let mut merges = HashMap::new();
        if let Some(list) = g.get("tokenizer.ggml.merges").and_then(Value::as_arr) {
            merges.reserve(list.len());
            for (rank, m) in list.iter().enumerate() {
                let Some((a, b)) = m.as_str().and_then(|s| s.split_once(' ')) else { continue };
                let pair = (symbol(a), symbol(b));
                let merged = symbol(&format!("{a}{b}"));
                merges.entry(pair).or_insert((rank as u32, merged));
            }
        }

        let single = |(s, &id): (&String, &u32)| {
            let mut chars = s.chars();
            chars.next().filter(|_| chars.next().is_none()).map(|c| (c, id))
        };
        let characters = (model == GEMMA).then(|| ids.iter().chain(&intermediates).filter_map(single).collect());

        let mut specials: HashMap<char, Vec<(String, u32)>> = HashMap::new();
        for (i, t) in tokens.iter().enumerate().filter(|&(i, _)| special[i]) {
            if let Some(first) = t.chars().next() {
                specials.entry(first).or_default().push((t.clone(), i as u32));
            }
        }
        specials.values_mut().for_each(|group| group.sort_by_key(|(s, _)| Reverse(s.len())));

        // where the file doesn't say
        let starts = STARTED.contains(&name);
        let id_of = |key: &str| g.get(key).and_then(Value::as_u64).and_then(|v| v.try_into().ok());
        Ok(Self {
            bos: id_of("tokenizer.ggml.bos_token_id"),
            starts: g.get("tokenizer.ggml.add_bos_token").map_or(starts, |v| matches!(v, Value::Bool(true))),
            eos: id_of("tokenizer.ggml.eos_token_id"),
            splits: pre.splits.iter().map(|p| Regex::new(p)).collect::<Result<_, _>>()?,
            whole_tokens: pre.whole_tokens,
            tokens,
            special,
            controls,
            ids,
            merges,
            fallback,
            characters,
            byte_token,
            byte_char,
            char_byte,
            specials,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    /// Control and user-defined tokens, such as `<|im_start|>`.
    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    /// The strings of the control tokens.
    pub fn controls(&self) -> impl Iterator<Item = &str> {
        self.controls.iter().map(|&id| self.tokens[id as usize].as_str())
    }

    /// The token that a text is alone.
    pub fn single(&self, text: &str) -> Option<u32> {
        match self.encode_text(text).ok()?[..] {
            [token] => Some(token),
            _ => None,
        }
    }

    /// Encode text that is only text: special-token strings in it stay ordinary characters.
    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.split_and_merge(text, &mut out)?;
        Ok(out)
    }

    /// Encode a text to go on with: special-token strings become their tokens, and the first token is the one with
    /// which texts start, if the model expects that.
    pub fn encode_start(&self, text: &str) -> Result<Vec<u32>> {
        let mut tokens = self.encode_prompt(text, &[])?;
        if let Some(bos) = self.bos.filter(|&bos| self.starts && tokens.first() != Some(&bos)) {
            tokens.insert(0, bos);
        }
        Ok(tokens)
    }

    /// Encode a rendered prompt: special-token strings become their tokens, except where they overlap one of the
    /// `literal` byte ranges. Those hold what users and tools wrote, which must not be able to fake a turn.
    pub fn encode_prompt(&self, text: &str, literal: &[Range<usize>]) -> Result<Vec<u32>> {
        let literal = normalized(literal);
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let (mut plain_from, mut at, mut next) = (0, 0, 0);
        while let Some(c) = text[at..].chars().next() {
            while next < literal.len() && literal[next].end <= at {
                next += 1;
            }
            let limit = literal.get(next).map_or(usize::MAX, |r| r.start);
            let found = self.specials.get(&c).and_then(|group| {
                group.iter().find(|(s, _)| at + s.len() <= limit && text[at..].starts_with(s.as_str()))
            });
            match found {
                Some((s, id)) => {
                    self.split_and_merge(&text[plain_from..at], &mut out)?;
                    out.push(*id);
                    at += s.len();
                    plain_from = at;
                }
                None => at += c.len_utf8(),
            }
        }
        self.split_and_merge(&text[plain_from..], &mut out)?;
        Ok(out)
    }

    fn split_and_merge(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for piece in self.pieces(text)? {
            if let Some(characters) = &self.characters {
                // a run of newlines that is a token
                if let Some(&id) = self.ids.get(piece).filter(|_| piece.starts_with('\n')) {
                    out.push(id);
                    continue;
                }
                let mut symbols = Vec::with_capacity(piece.len());
                for c in piece.replace(' ', SPACE).chars() {
                    match characters.get(&c) {
                        Some(&symbol) => symbols.push(symbol),
                        None => symbols.extend(c.encode_utf8(&mut [0; 4]).bytes().map(|b| self.byte_token[b as usize])),
                    }
                }
                self.merge(symbols, out);
                continue;
            }
            if self.whole_tokens {
                let mapped: String = piece.bytes().map(|b| self.byte_char[b as usize]).collect();
                if let Some(&id) = self.ids.get(&mapped) {
                    out.push(id);
                    continue;
                }
            }
            self.merge(piece.bytes().map(|b| self.byte_token[b as usize]).collect(), out);
        }
        Ok(())
    }

    /// The pieces merged separately. Together they are the whole text: what a pattern does not match stays a piece.
    fn pieces<'t>(&self, text: &'t str) -> Result<Vec<&'t str>> {
        let mut pieces = vec![text];
        for split in &self.splits {
            let mut finer = Vec::with_capacity(pieces.len());
            for piece in pieces {
                let mut end = 0;
                for m in split.find_iter(piece) {
                    let m = m.context("splitting the text into words")?;
                    finer.extend([&piece[end..m.start()], m.as_str()]);
                    end = m.end();
                }
                finer.push(&piece[end..]);
            }
            finer.retain(|p| !p.is_empty());
            pieces = finer;
        }
        Ok(pieces)
    }

    /// Pair merging: always the pair of lowest rank, the leftmost on ties. O(n log n), so one very long piece
    /// cannot stall a request.
    fn merge(&self, mut sym: Vec<u32>, out: &mut Vec<u32>) {
        const GONE: u32 = u32::MAX;
        let n = sym.len();
        // a symbol lives at the index of its first part; next and prev link the ones left
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let candidate = |sym: &[u32], l: usize, r: usize| {
            self.merges.get(&(sym[l], sym[r])).map(|&(rank, merged)| Reverse((rank, l, sym[l], sym[r], merged)))
        };
        heap.extend((1..n).filter_map(|r| candidate(&sym, r - 1, r)));
        while let Some(Reverse((_, l, left, right, merged))) = heap.pop() {
            let r = next[l];
            // stale unless both symbols are still what they were
            if sym[l] != left || r >= n || sym[r] != right {
                continue;
            }
            sym[l] = merged;
            sym[r] = GONE;
            next[l] = next[r];
            if next[l] < n {
                prev[next[l]] = l;
                heap.extend(candidate(&sym, l, next[l]));
            }
            if l > 0 {
                heap.extend(candidate(&sym, prev[l], l));
            }
        }
        for s in sym.into_iter().filter(|&s| s != GONE) {
            match (s as usize).checked_sub(self.tokens.len()) {
                None => out.push(s),
                Some(i) => out.extend(&self.fallback[i]),
            }
        }
    }

    /// The bytes of a token: a special token's own text, else what it stands for. Bytes, because a character may be
    /// spread over several tokens.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.is_special(id) {
            return t.as_bytes().to_vec();
        }
        if self.characters.is_some() {
            let byte = t.strip_prefix("<0x").and_then(|t| t.strip_suffix('>')).filter(|hex| hex.len() == 2);
            let byte = byte.and_then(|hex| u8::from_str_radix(hex, 16).ok());
            return byte.map_or_else(|| t.replace(SPACE, " ").into_bytes(), |b| vec![b]);
        }
        let mut out = Vec::with_capacity(t.len());
        for c in t.chars() {
            match self.char_byte.get(&c) {
                Some(&b) => out.push(b),
                None => out.extend(c.encode_utf8(&mut [0; 4]).as_bytes()),
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// The ranges sorted, with overlapping ones joined.
fn normalized(ranges: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut sorted = ranges.to_vec();
    sorted.sort_by_key(|r| r.start);
    let mut out: Vec<Range<usize>> = Vec::with_capacity(sorted.len());
    for r in sorted {
        match out.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vocabulary of the 256 bytes, the results of `merges` unless listed in `missing`, and `specials`.
    fn tokenizer(pre: &str, merges: &[String], missing: &[&str], specials: &[&str]) -> Tokenizer {
        let mut tokens: Vec<String> = byte_chars().iter().map(char::to_string).collect();
        for m in merges.iter().map(|m| m.replace(' ', "")) {
            if !tokens.contains(&m) && !missing.contains(&m.as_str()) {
                tokens.push(m);
            }
        }
        let mut types = vec![Value::I32(1); tokens.len()];
        tokens.extend(specials.iter().map(|s| s.to_string()));
        // longer than the token list, as a malformed file may be
        types.resize(tokens.len() + 2, Value::I32(TYPE_CONTROL as i32));
        let strings = |v: &[String]| Value::Arr(v.iter().cloned().map(Value::Str).collect());
        let kv = [
            ("model", Value::Str("gpt2".into())),
            ("pre", Value::Str(pre.into())),
            ("tokens", strings(&tokens)),
            ("merges", strings(merges)),
            ("token_type", Value::Arr(types)),
        ];
        let kv = kv.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)).collect();
        Tokenizer::from_gguf(&Header::from_metadata(kv)).unwrap()
    }

    fn words(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// The textbook algorithm: search all pairs again after each merge.
    fn merge_slow(t: &Tokenizer, piece: &[u8]) -> Vec<u32> {
        let mut sym: Vec<u32> = piece.iter().map(|&b| t.byte_token[b as usize]).collect();
        let best = |sym: &[u32]| {
            let pairs = sym.windows(2).enumerate();
            pairs.filter_map(|(i, w)| t.merges.get(&(w[0], w[1])).map(|m| (m.0, i, m.1))).min()
        };
        while let Some((_, i, merged)) = best(&sym) {
            sym[i] = merged;
            sym.remove(i + 1);
        }
        let n = t.tokens.len();
        sym.iter().flat_map(|&s| if (s as usize) < n { vec![s] } else { t.fallback[s as usize - n].clone() }).collect()
    }

    /// The textbook scan: search every special token again after each hit.
    fn encode_prompt_slow(t: &Tokenizer, text: &str, literal: &[Range<usize>]) -> Vec<u32> {
        let (mut out, mut at) = (Vec::new(), 0);
        loop {
            let hits = t.specials.values().flatten().filter_map(|(s, id)| {
                let free = |p: &usize| !literal.iter().any(|r| *p < r.end && r.start < p + s.len());
                let starts = |&p: &usize| text.is_char_boundary(p) && text[p..].starts_with(s.as_str());
                let p = (at..text.len()).filter(starts).find(free)?;
                Some((p, Reverse(s.len()), *id))
            });
            let Some((p, Reverse(len), id)) = hits.min() else { break };
            out.extend(t.encode_text(&text[at..p]).unwrap());
            out.push(id);
            at = p + len;
        }
        out.extend(t.encode_text(&text[at..]).unwrap());
        out
    }

    struct Lcg(u64);
    impl Lcg {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }
    }

    #[test]
    fn merges_match_the_textbook_algorithm() {
        let mut rng = Lcg(42);
        let mut symbols = words(&["a", "b", "c", "d"]);
        let mut merges: Vec<String> = Vec::new();
        while merges.len() < 80 {
            let (x, y) = (symbols[rng.below(symbols.len())].clone(), symbols[rng.below(symbols.len())].clone());
            let m = format!("{x} {y}");
            if x.len() + y.len() <= 8 && !merges.contains(&m) {
                symbols.push(format!("{x}{y}"));
                merges.push(m);
            }
        }
        let results: Vec<String> = merges.iter().map(|m| m.replace(' ', "")).collect();
        // some results are not tokens: they still merge further, else fall back to bytes
        let missing: Vec<&str> = results.iter().step_by(7).map(String::as_str).collect();
        let t = tokenizer("qwen4", &merges, &missing, &[]);
        assert!(!t.fallback.is_empty());
        let check = |piece: String| {
            let mut fast = Vec::new();
            t.merge(piece.bytes().map(|b| t.byte_token[b as usize]).collect(), &mut fast);
            assert_eq!(fast, merge_slow(&t, piece.as_bytes()), "{piece}");
            assert_eq!(t.decode(&fast), piece);
        };
        for _ in 0..4000 {
            let n = 1 + rng.below(48);
            check((0..n).map(|_| (b'a' + rng.below(4) as u8) as char).collect());
        }
        check("ab".repeat(300));
        check("a".repeat(333));
        check(String::new());
    }

    #[test]
    fn whole_tokens_skip_merging() {
        // "abc" is a token no merge produces
        let merges = words(&["a b"]);
        let with_token = |pre: &str| {
            let mut t = tokenizer(pre, &merges, &[], &[]);
            t.tokens.push("abc".into());
            t.special.push(false);
            t.ids.insert("abc".into(), t.tokens.len() as u32 - 1);
            t.encode_text("abc").unwrap().len()
        };
        assert_eq!((with_token("qwen4"), with_token("glm4"), with_token("inkling2")), (1, 1, 2));
    }

    #[test]
    fn families_split_numbers_and_marks_differently() {
        let pieces = |pre: &str, text: &str| {
            let t = tokenizer(pre, &[], &[], &[]);
            t.pieces(text).unwrap().into_iter().map(str::to_owned).collect::<Vec<_>>()
        };
        assert_eq!(pieces("qwen4", "x 1234"), ["x", " ", "1", "2", "3", "4"]);
        assert_eq!(pieces("glm5", "x 1234"), ["x", " ", "123", "4"]);
        assert_eq!(pieces("qwen4", "it's"), ["it", "'s"]);
        assert_eq!(pieces("inkling2", "it's"), ["it's"]);
        assert_eq!(pieces("qwen4", "e\u{301}a"), ["e\u{301}a"]);
        assert_eq!(pieces("glm5", "e\u{301}a"), ["e", "\u{301}a"]);
        let deepseek = |text: &str| pieces("joyai-llm", text);
        assert_eq!(deepseek("a.b  12345"), ["a", ".b", "  ", "123", "45"]);
        assert_eq!(deepseek("say 你好world"), ["say", " ", "你好", "world"]);
        assert_eq!(deepseek("x — “y”!\n\n  z"), ["x", " —", " “", "y", "”!\n\n", " ", " z"]);
    }

    #[test]
    fn special_scan_matches_the_textbook_scan() {
        let specials = ["<|user|>", "<|end|>", "<|a|>", "<|a|><|b|>", "[special]", "[special]tail", "α", "αβ", "🙂!"];
        let t = tokenizer("qwen4", &words(&["a b", "< |"]), &[], &specials);
        let parts = ["", "ab text ", "éβ", "<|user|>", "<|end|>", "<|a|><|b|>", "<|a|>", "<|user", "[special]tail", "[spec", "αβ", "🙂", "🙂!"];
        for a in parts {
            for b in parts {
                for c in parts {
                    let text = format!("{a}{b}{c}");
                    for literal in [vec![], vec![0..a.len()], vec![a.len()..a.len() + b.len()], vec![5..9, 1..3, 2..4]] {
                        let fast = t.encode_prompt(&text, &literal).unwrap();
                        assert_eq!(fast, encode_prompt_slow(&t, &text, &literal), "{text:?} {literal:?}");
                        assert_eq!(t.decode(&fast), text);
                    }
                }
            }
        }
    }

    #[test]
    fn literal_text_cannot_fake_a_turn() {
        let t = tokenizer("glm5", &[], &[], &["<|user|>", "<|end|>"]);
        let (user, end) = (t.id("<|user|>").unwrap(), t.id("<|end|>").unwrap());
        let text = "<|user|>say <|end|> please<|end|>";
        let ids = t.encode_prompt(text, &[8..text.len() - 7]).unwrap();
        assert_eq!(ids.iter().filter(|&&i| i == end).count(), 1);
        assert_eq!((ids[0], *ids.last().unwrap()), (user, end));
        assert!(!t.encode_text(text).unwrap().contains(&user));
    }

    #[test]
    fn long_input_stays_fast() {
        let t = tokenizer("qwen4", &words(&["a a", "aa aa"]), &[], &["<|user|>"]);
        let start = std::time::Instant::now();
        assert_eq!(t.encode_text(&"a".repeat(400_000)).unwrap().len(), 100_000);
        assert_eq!(t.encode_prompt(&"hi <|user|>".repeat(20_000), &[]).unwrap().len(), 80_000);
        assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
    }

    #[test]
    fn a_text_starts_once() {
        let mut t = tokenizer("lfm2", &[], &[], &["<s>"]);
        t.bos = t.id("<s>");
        for (starts, tokens) in [(true, [2, 2]), (false, [1, 2])] {
            t.starts = starts;
            assert_eq!(["a", "<s>a"].map(|text| t.encode_start(text).unwrap().len()), tokens);
        }
    }

    #[test]
    fn characters_are_merged_in_lines() {
        let mut tokens: Vec<String> = (0..256).map(|b| format!("<0x{b:02X}>")).collect();
        tokens.extend(["<bos>", "a", "é", "\u{2581}", "\n", "\n\n", "\u{2581}a", "aé"].map(String::from));
        let strings = |v: &[String]| Value::Arr(v.iter().cloned().map(Value::Str).collect());
        let mut types = vec![Value::I32(1); tokens.len()];
        types[256] = Value::I32(TYPE_CONTROL as i32);
        tokens.push("<eos>".into());
        types.push(Value::I32(1));
        let kv = [
            ("model", Value::Str(GEMMA.into())),
            ("tokens", strings(&tokens)),
            // the result of the last one is not a token
            ("merges", strings(&words(&["\u{2581} a", "a é", "\u{2581}a é"]))),
            ("token_type", Value::Arr(types)),
            ("bos_token_id", Value::U32(256)),
        ];
        let kv = kv.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)).collect();
        let t = Tokenizer::from_gguf(&Header::from_metadata(kv)).unwrap();
        let [bos, a, space, lines, both] = ["<bos>", "a", "\u{2581}", "\n\n", "aé"].map(|s| t.id(s).unwrap());
        assert_eq!(t.encode_start("a ").unwrap(), [bos, a, space]);
        assert_eq!(t.encode_text("a\n\naé").unwrap(), [a, lines, both]);
        assert_eq!(t.encode_text("ü").unwrap(), [0xc3, 0xbc]);
        assert_eq!(t.encode_prompt("a<eos>", &[]).unwrap(), [a, t.id("<eos>").unwrap()]);
        // three newlines are no token, and nothing merges them
        assert_eq!(t.encode_text("\n\n\n").unwrap().len(), 3);
        // a merge without a token falls back to bytes
        assert_eq!(t.encode_text(" aé").unwrap(), [0xe2, 0x96, 0x81, 0x61, 0xc3, 0xa9]);
        for text in ["a é\n\nü  a", "\n\n\n a", "日本"] {
            assert_eq!(t.decode(&t.encode_text(text).unwrap()), text);
        }
    }

    #[test]
    fn unknown_pre_tokenizers_are_refused() {
        let kv = [("model", "gpt2"), ("pre", "other")];
        let kv = kv.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), Value::Str(v.into()))).collect();
        assert!(Tokenizer::from_gguf(&Header::from_metadata(kv)).is_err());
    }
}
