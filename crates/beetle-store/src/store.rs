//! The store: slots in VRAM, slots in pinned RAM, and reads from the SSD into the latter.
//!
//! An expert is read into a RAM slot, copied into a VRAM slot beside the launches, and used there. Both tiers make room
//! by dropping what was used least of late. RAM first drops what is in VRAM too, so the tiers mostly hold different
//! experts without anything being copied back.
//!
//! Three things may still be going on with a slot when it is given to another expert. A read: such a slot is never
//! taken. A copy out of a RAM slot: every slot remembers its last one. Launches that use a VRAM slot: it remembers
//! those as well, and the next copy into it waits for them.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use beetle_core::gib;
use beetle_core::gguf::{Header, TensorInfo};
use beetle_cuda::{CopyQueue, DevBuf, Event, Gpu, HostBuf};

use crate::Key;
use crate::disk::{PAGE, Read, Readers};
use crate::layout::Layer;
use crate::pack::Packed;
use crate::profile::Profile;

/// What a pick counts for after `n` more tokens: this to the power of `n`. Half after 17. A text keeps going to the
/// same experts for a while: with GLM-5.3-Flash and room for 32% of them, 21% of those that a token picks are missing
/// with 0.93 to 0.96, and 30% with 0.998.
const DECAY: f64 = 0.96;
/// What an expert is worth that got all picks of its layer in earlier runs. That only decides between experts that
/// were not picked lately.
const PRIOR: f32 = 10.0;
/// Slots every size of expert gets in each tier, enough to keep a layer's reads and copies going.
const MIN_SLOTS: usize = 24;
/// RAM slots allocated at a time.
const CHUNK: usize = 32;
/// Pinned memory left for others where the system limits it.
const CUSHION: usize = 1 << 30;
/// Reads under way at a time: those a layer waits for, and those ahead of need. More does not make an SSD faster.
const URGENT: usize = 12;
const EARLY: usize = 12;
/// VRAM slots emptied ahead of need.
const EMPTY: usize = 8;

pub struct Config {
    /// Bytes for each tier.
    pub vram: usize,
    pub ram: usize,
    /// Threads that read.
    pub readers: usize,
    /// What earlier runs used.
    pub profile: Profile,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    /// Experts asked for, and where they were.
    pub uses: u64,
    pub in_vram: u64,
    pub in_ram: u64,
    pub bytes_read: u64,
    /// How long the CPU waited for reads.
    pub waited: Duration,
    /// Experts read ahead of need, and how many of those were then asked for.
    pub early: u64,
    pub early_used: u64,
    /// Experts copied back to RAM when they left the VRAM.
    pub kept: u64,
}

/// What a layer still has to get into VRAM.
pub struct Fetch {
    /// Its place in the list of layers.
    at: usize,
    vram: VecDeque<u16>,
    ram: VecDeque<u16>,
    /// Being read, with the id of the read.
    reading: Vec<(u16, u64)>,
    disk: VecDeque<u16>,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Free,
    Reading,
    Ready,
}

struct RamSlot {
    key: Key,
    state: State,
    /// Read ahead of need and not asked for yet.
    early: bool,
    /// Its last copy to VRAM or from there.
    copied: Event,
}

struct VramSlot {
    key: Option<Key>,
    filled: Event,
    used: Event,
    /// Its last copy back to RAM.
    left: Event,
}

/// The slots for experts of one size.
struct Class {
    bytes: usize,
    ram: Vec<RamSlot>,
    vram: Vec<VramSlot>,
    /// The slots in VRAM without an expert, the one that was emptied first at the front.
    empty: VecDeque<usize>,
    chunks: Vec<HostBuf>,
    device: DevBuf,
}

/// What is known of an expert.
#[derive(Clone, Copy, Default)]
struct Expert {
    ram: Option<u32>,
    vram: Option<u32>,
    /// The layer being fetched needs it.
    held: bool,
    /// Picks by tokens, faded to when it was last picked, and when that was, on the clock of its layer.
    recent: f32,
    last: u64,
    /// The token that it was read ahead of need for, on the same clock.
    wanted: u64,
    /// What earlier runs say.
    prior: f32,
    uses: u64,
}

struct Reading {
    class: usize,
    slot: usize,
    early: bool,
    /// Its reads that have not finished, and what went wrong with others.
    left: usize,
    error: Option<String>,
}

#[derive(Clone, Copy)]
struct Expected {
    at: usize,
    expert: u16,
    /// It is to go on to VRAM.
    vram: bool,
}

pub struct Store {
    // The readers write into the slots and the copies read them, so these two go first.
    readers: Readers,
    copies: CopyQueue,
    /// Copies from VRAM to RAM, which PCIe does at the same time as the others.
    back: CopyQueue,
    classes: Vec<Class>,
    layers: Vec<Layer>,
    /// The class of each layer.
    class: Vec<usize>,
    /// The place of a layer in `layers`, by its index in the model.
    places: Vec<Option<usize>>,
    /// Where each layer's experts start in a packed file; without one they are read from the model.
    packed: Option<Vec<u64>>,
    experts: Vec<Expert>,
    per_layer: usize,
    held: Vec<Key>,
    reading: HashMap<u64, Reading>,
    /// What earlier runs used most: still to be read, and on its way.
    expected: VecDeque<Expected>,
    arriving: VecDeque<Expected>,
    /// `DECAY` to the power of the index.
    fade: Vec<f32>,
    /// The tokens that each layer has chosen experts for.
    clocks: Vec<u64>,
    /// Tokens so far, those of the profile included.
    now: u64,
    pub stats: Stats,
}

/// Whether RAM gives up the first of two experts, each with whether it is in VRAM too and what it is worth. One that is
/// goes first, and of two such the one worth more, which will stay in VRAM longer.
fn goes_first((twice, worth): (bool, f32), (other_twice, other_worth): (bool, f32)) -> bool {
    match (twice, other_twice) {
        (true, true) => worth > other_worth,
        (false, false) => worth < other_worth,
        _ => twice,
    }
}

/// How many slots of each size fit: the least that work, and an equal share of the rest of what each could use.
fn share(bytes: &[usize], experts: &[usize], budget: usize, tier: &str) -> Result<Vec<usize>> {
    let sum = |n: &dyn Fn(usize) -> usize| bytes.iter().zip(experts).map(|(b, &e)| b * n(e)).sum::<usize>();
    let least = sum(&|e| MIN_SLOTS.min(e));
    let rest = sum(&|e| e.saturating_sub(MIN_SLOTS));
    let mib = |n: usize| n.div_ceil(1 << 20);
    ensure!(least <= budget, "the experts need at least {} MiB of {tier}, not {}", mib(least), mib(budget));
    let spare = (budget - least).min(rest) as f64 / rest.max(1) as f64;
    Ok(experts.iter().map(|&e| MIN_SLOTS.min(e) + (e.saturating_sub(MIN_SLOTS) as f64 * spare) as usize).collect())
}

/// Have so many slots in RAM for each size, or as many as there is memory for that the system lets a program pin.
fn grow_all(gpu: &Gpu, classes: &mut [Class], slots: &[usize]) -> Result<()> {
    // for what needs some later
    let cushion = gpu.alloc_pinned(CUSHION);
    let mut first = true;
    while classes.iter().zip(slots).any(|(class, &most)| class.ram.len() < most) {
        for (class, &most) in classes.iter_mut().zip(slots).filter(|(class, most)| class.ram.len() < **most) {
            match class.grow(gpu, most) {
                Err(e) if first => return Err(e),
                Err(_) => return Ok(()),
                Ok(()) => {}
            }
        }
        first = false;
    }
    drop(cushion);
    Ok(())
}

impl Class {
    /// Without slots in RAM.
    fn new(gpu: &Gpu, bytes: usize, in_vram: usize) -> Result<Self> {
        // kernels may read a little past the end of a matrix
        let device = gpu.alloc(in_vram * bytes + PAGE).context("allocating VRAM for experts")?;
        let slot = |_| Ok(VramSlot { key: None, filled: gpu.event()?, used: gpu.event()?, left: gpu.event()? });
        let vram = (0..in_vram).map(slot).collect::<Result<_>>()?;
        let empty = (0..in_vram).collect();
        Ok(Self { bytes, ram: Vec::new(), vram, empty, chunks: Vec::new(), device })
    }

    /// One more chunk of slots in RAM, of which there will be no more than `most`.
    fn grow(&mut self, gpu: &Gpu, most: usize) -> Result<()> {
        let n = CHUNK.min(most - self.ram.len());
        let chunk = gpu.alloc_pinned(n * self.bytes).context("allocating RAM for experts")?;
        ensure!((chunk.ptr as usize).is_multiple_of(PAGE), "pinned memory does not start at a page");
        self.chunks.push(chunk);
        for _ in 0..n {
            self.ram.push(RamSlot { key: (0, 0), state: State::Free, early: false, copied: gpu.event()? });
        }
        Ok(())
    }

    fn ram_at(&self, slot: usize) -> *mut u8 {
        // SAFETY: a chunk has that many slots
        unsafe { self.chunks[slot / CHUNK].ptr.add(slot % CHUNK * self.bytes) }
    }

    fn vram_at(&self, slot: usize) -> u64 {
        self.device.at(slot * self.bytes)
    }
}

impl Store {
    pub fn new(gpu: &Gpu, model: &Header, layers: Vec<Layer>, packed: Option<Packed>, config: Config) -> Result<Self> {
        let per_layer = layers.first().context("no layers with experts")?.experts;
        let mut sizes: Vec<usize> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        let mut class = Vec::new();
        for l in &layers {
            let c = sizes.iter().position(|&n| n == l.shape.slot()).unwrap_or_else(|| {
                sizes.push(l.shape.slot());
                counts.push(0);
                sizes.len() - 1
            });
            counts[c] += l.experts;
            class.push(c);
        }
        // each buffer is rounded up, and has a page at its end
        let rounding = sizes.len() * (gpu.vram().charge(1)? + PAGE);
        let vram = share(&sizes, &counts, config.vram.saturating_sub(rounding), "VRAM")?;
        let ram = share(&sizes, &counts, config.ram, "RAM")?;
        let classes = sizes.iter().zip(&vram).map(|(&bytes, &slots)| Class::new(gpu, bytes, slots));
        let mut classes = classes.collect::<Result<Vec<_>>>()?;
        grow_all(gpu, &mut classes, &ram)?;

        let last = layers.iter().map(|l| l.index).max().unwrap_or(0);
        let mut places = vec![None; last + 1];
        layers.iter().enumerate().for_each(|(at, l)| places[l.index] = Some(at));
        let (paths, packed) = match packed {
            Some(p) => (vec![p.path], Some(p.offsets)),
            None => (model.paths.clone(), None),
        };
        let mut store = Self {
            readers: Readers::new(&paths, config.readers)?,
            copies: gpu.copy_queue()?,
            back: gpu.copy_queue()?,
            classes,
            class,
            places,
            packed,
            experts: vec![Expert::default(); (last + 1) * per_layer],
            per_layer,
            clocks: vec![0; layers.len()],
            layers,
            held: Vec::new(),
            reading: HashMap::new(),
            expected: VecDeque::new(),
            arriving: VecDeque::new(),
            fade: (0..256).map(|n| DECAY.powi(n) as f32).collect(),
            now: config.profile.tokens,
            stats: Stats::default(),
        };
        store.apply(&config.profile);
        // new buffers are cleared among the launches, which the copies would not wait for
        gpu.sync()?;
        Ok(store)
    }

    fn apply(&mut self, profile: &Profile) {
        let known = |&(&(layer, expert), _): &(&Key, &u64)| {
            usize::from(expert) < self.per_layer && self.places.get(usize::from(layer)).is_some_and(|p| p.is_some())
        };
        let uses: Vec<(Key, u64)> = profile.uses.iter().filter(known).map(|(&k, &n)| (k, n)).collect();
        let mut totals = vec![0; self.places.len()];
        uses.iter().for_each(|(k, n)| totals[usize::from(k.0)] += n);
        for (key, n) in uses {
            let e = self.expert_mut(key);
            e.uses = n;
            e.prior = PRIOR * n as f32 / totals[usize::from(key.0)].max(1) as f32;
        }
    }

    /// The uses so far, those of earlier runs included.
    pub fn profile(&self) -> Profile {
        let key = |i: usize| ((i / self.per_layer) as u16, (i % self.per_layer) as u16);
        let uses = self.experts.iter().enumerate().filter(|(_, e)| e.uses > 0).map(|(i, e)| (key(i), e.uses));
        Profile { tokens: self.now, uses: uses.collect() }
    }

    /// Slots and bytes in VRAM, then in RAM.
    pub fn capacity(&self) -> [(usize, usize); 2] {
        let sum = |n: &dyn Fn(&Class) -> usize| {
            (self.classes.iter().map(n).sum(), self.classes.iter().map(|c| n(c) * c.bytes).sum())
        };
        [sum(&|c| c.vram.len()), sum(&|c| c.ram.len())]
    }

    /// Where the experts used since this was last asked came from.
    pub fn report(&mut self) -> Option<String> {
        let s = std::mem::take(&mut self.stats);
        let share = |n: u64| 100.0 * n as f64 / s.uses.max(1) as f64;
        (s.uses > 0).then(|| {
            format!(
                "experts: {:.0}% in VRAM, {:.0}% in RAM, {:.1} GiB from the disk, {:.1} s waiting for it",
                share(s.in_vram),
                share(s.in_ram),
                gib(s.bytes_read as usize),
                s.waited.as_secs_f64()
            )
        })
    }

    /// How long the disk was busy with our reads.
    pub fn disk_busy(&self) -> Duration {
        self.readers.busy()
    }

    /// `tokens` more tokens were processed.
    pub fn advance(&mut self, tokens: usize) {
        self.now += tokens as u64;
    }

    fn expert(&self, (layer, expert): Key) -> &Expert {
        &self.experts[usize::from(layer) * self.per_layer + usize::from(expert)]
    }

    fn expert_mut(&mut self, (layer, expert): Key) -> &mut Expert {
        &mut self.experts[usize::from(layer) * self.per_layer + usize::from(expert)]
    }

    fn place(&self, layer: usize) -> Result<usize> {
        self.places.get(layer).copied().flatten().with_context(|| format!("layer {layer} has no experts"))
    }

    fn key(&self, at: usize, expert: u16) -> Key {
        (self.layers[at].index as u16, expert)
    }

    /// What a pick counts for after so many tokens.
    fn faded(&self, tokens: u64) -> f32 {
        self.fade.get(tokens as usize).copied().unwrap_or(0.0)
    }

    /// How much an expert is worth keeping: how much it was picked of late.
    fn worth(&self, key: Key) -> f32 {
        let (e, clock) = (self.expert(key), self.places[usize::from(key.0)].map_or(0, |at| self.clocks[at]));
        // one read for the layer's next token counts as picked until the layer has chosen
        e.recent * self.faded(clock - e.last) + e.prior + f32::from(e.wanted > clock)
    }

    /// The experts that a layer picks for each of some tokens, one after the other. Those picked lately stay longest.
    /// To be called before they are fetched.
    pub fn picked<T: IntoIterator<Item = u16>>(
        &mut self,
        layer: usize,
        tokens: impl IntoIterator<Item = T>,
    ) -> Result<()> {
        let at = self.place(layer)?;
        for experts in tokens {
            self.clocks[at] += 1;
            let clock = self.clocks[at];
            for expert in experts {
                ensure!(usize::from(expert) < self.per_layer, "layer {layer} has no expert {expert}");
                let key = self.key(at, expert);
                let faded = self.faded(clock - self.expert(key).last);
                let e = self.expert_mut(key);
                (e.recent, e.last) = (e.recent * faded + 1.0, clock);
            }
        }
        Ok(())
    }

    fn hold(&mut self, key: Key) {
        self.expert_mut(key).held = true;
        self.held.push(key);
    }

    fn let_go(&mut self) {
        for key in std::mem::take(&mut self.held) {
            self.expert_mut(key).held = false;
        }
    }

    /// The RAM slot to give up: of the experts that are in VRAM too the one worth most, as it will stay there longest;
    /// if there are none, the one worth least. `settled` leaves out those still being copied to VRAM.
    fn worst_in_ram(&self, class: usize, settled: bool) -> Result<Option<usize>> {
        let mut worst: Option<(usize, bool, f32)> = None;
        for (i, slot) in self.classes[class].ram.iter().enumerate() {
            match slot.state {
                State::Free => return Ok(Some(i)),
                State::Reading => continue,
                State::Ready => {}
            }
            let e = self.expert(slot.key);
            let twice = e.vram.is_some();
            if e.held && !twice {
                continue;
            }
            let worth = self.worth(slot.key);
            // the driver is asked last, as that takes longest
            let better = worst.is_none_or(|(_, t, w)| goes_first((twice, worth), (t, w)));
            if better && (!settled || slot.copied.reached()?) {
                worst = Some((i, twice, worth));
            }
        }
        Ok(worst.map(|(i, ..)| i))
    }

    /// An empty RAM slot; None if every one is in use.
    fn make_room_in_ram(&mut self, class: usize) -> Result<Option<usize>> {
        let Some(mut slot) = self.worst_in_ram(class, false)? else { return Ok(None) };
        if !self.classes[class].ram[slot].copied.reached()? {
            match self.worst_in_ram(class, true)? {
                Some(other) => slot = other,
                None => self.classes[class].ram[slot].copied.sync()?,
            }
        }
        let s = &mut self.classes[class].ram[slot];
        if s.state != State::Free {
            s.state = State::Free;
            let key = s.key;
            self.expert_mut(key).ram = None;
        }
        Ok(Some(slot))
    }

    /// An empty VRAM slot, for copies that wait for its last events.
    fn make_room_in_vram(&mut self, class: usize) -> Result<usize> {
        if self.classes[class].empty.is_empty() {
            let vacated = self.vacate(class)?;
            ensure!(vacated, "a layer needs more experts at a time than there are slots in VRAM");
        }
        Ok(self.classes[class].empty.pop_front().expect("there is one"))
    }

    /// Empty the VRAM slots that the next experts will need, so that these do not wait for the copies back to RAM.
    fn vacate_some(&mut self, class: usize) -> Result<()> {
        while self.classes[class].empty.len() < EMPTY && self.vacate(class)? {}
        Ok(())
    }

    /// Empty the VRAM slot of the expert worth least. False if the layer being fetched needs them all.
    fn vacate(&mut self, class: usize) -> Result<bool> {
        let mut worst: Option<(usize, Key, f32)> = None;
        for (i, slot) in self.classes[class].vram.iter().enumerate() {
            let Some(key) = slot.key.filter(|&key| !self.expert(key).held) else { continue };
            let worth = self.worth(key);
            if worst.is_none_or(|(.., w)| worth < w) {
                worst = Some((i, key, worth));
            }
        }
        let Some((slot, key, _)) = worst else { return Ok(false) };
        self.keep_in_ram(class, slot, key)?;
        self.expert_mut(key).vram = None;
        let c = &mut self.classes[class];
        c.vram[slot].key = None;
        c.empty.push_back(slot);
        Ok(true)
    }

    /// Copy an expert that is about to leave its VRAM slot back to RAM, unless it is there or all others in RAM are
    /// worth more. That takes a fifth of the time that reading it again would.
    fn keep_in_ram(&mut self, class: usize, slot: usize, key: Key) -> Result<()> {
        if self.expert(key).ram.is_some() {
            return Ok(());
        }
        let Some(to) = self.worst_in_ram(class, true)? else { return Ok(()) };
        let other = &self.classes[class].ram[to];
        if other.state == State::Ready {
            let other = other.key;
            if self.expert(other).vram.is_none() && self.worth(other) >= self.worth(key) {
                return Ok(());
            }
            self.expert_mut(other).ram = None;
        }
        let c = &mut self.classes[class];
        self.back.wait_for(&c.vram[slot].filled)?;
        self.back.wait_for(&c.vram[slot].used)?;
        // SAFETY: the slot is settled, and whoever uses it from now on waits for `copied`
        unsafe { self.back.copy_back(&c.chunks[to / CHUNK], to % CHUNK * c.bytes, c.vram_at(slot), c.bytes)? };
        self.back.mark(&c.ram[to].copied)?;
        self.back.mark(&c.vram[slot].left)?;
        (c.ram[to].key, c.ram[to].state, c.ram[to].early) = (key, State::Ready, false);
        self.expert_mut(key).ram = Some(to as u32);
        self.stats.kept += 1;
        Ok(())
    }

    /// Start to read an expert into RAM; None if there is no room.
    fn read(&mut self, at: usize, expert: u16, early: bool) -> Result<Option<u64>> {
        let class = self.class[at];
        let Some(slot) = self.make_room_in_ram(class)? else { return Ok(None) };
        let dst = self.classes[class].ram_at(slot);
        let l = &self.layers[at];
        let n = usize::from(expert);
        let reads = match &self.packed {
            Some(offsets) => {
                let (offset, need) = (offsets[at] + (n * l.shape.slot()) as u64, l.shape.used());
                vec![Read { file: 0, offset, len: need.next_multiple_of(PAGE), need, dst }]
            }
            None => {
                let part = |((t, start), bytes): ((&TensorInfo, usize), usize)| {
                    let offset = t.offset + (n * bytes) as u64;
                    let skip = offset as usize % PAGE;
                    let need = skip + bytes;
                    // SAFETY: that is where the matrix goes in the slot
                    let dst = unsafe { dst.add(start) };
                    Read { file: t.shard, offset: offset - skip as u64, len: need.next_multiple_of(PAGE), need, dst }
                };
                l.tensors.iter().zip(l.shape.starts()).zip(l.shape.parts).map(part).collect()
            }
        };
        let left = reads.len();
        let key = self.key(at, expert);
        // SAFETY: the slot is not used while its state is `Reading`, and the readers go before the slots
        let id = unsafe { self.readers.submit(reads, !early) };
        let s = &mut self.classes[class].ram[slot];
        (s.key, s.state, s.early) = (key, State::Reading, early);
        self.expert_mut(key).ram = Some(slot as u32);
        self.reading.insert(id, Reading { class, slot, early, left, error: None });
        self.stats.early += u64::from(early);
        Ok(Some(id))
    }

    /// Note finished reads until an expert is complete, and return the id of its reads. Without `wait`, None if
    /// there is none yet.
    fn finish_read(&mut self, wait: bool) -> Result<Option<u64>> {
        loop {
            let start = wait.then(Instant::now);
            let next = self.readers.next(wait)?;
            self.stats.waited += start.map_or(Duration::ZERO, |t| t.elapsed());
            let Some((id, got)) = next else { return Ok(None) };
            let r = self.reading.get_mut(&id).ok_or_else(|| anyhow!("a read nobody asked for has finished"))?;
            r.left -= 1;
            match got {
                Ok(bytes) => self.stats.bytes_read += bytes as u64,
                Err(e) => r.error = Some(e),
            }
            if r.left > 0 {
                continue;
            }
            let r = self.reading.remove(&id).expect("it was just there");
            let slot = &mut self.classes[r.class].ram[r.slot];
            if let Some(e) = r.error {
                slot.state = State::Free;
                let key = slot.key;
                self.expert_mut(key).ram = None;
                bail!("expert {} of layer {}: {e}", key.1, key.0);
            }
            slot.state = State::Ready;
            return Ok(Some(id));
        }
    }

    /// Copy an expert from RAM to VRAM. The launches from now on wait for that.
    fn copy(&mut self, gpu: &Gpu, at: usize, expert: u16) -> Result<[u64; 3]> {
        let slot = self.upload(at, expert)?;
        gpu.wait_for(&self.classes[self.class[at]].vram[slot].filled)?;
        Ok(self.matrices(at, expert, slot))
    }

    /// Start to copy an expert from RAM to VRAM, and return its slot there.
    fn upload(&mut self, at: usize, expert: u16) -> Result<usize> {
        let (class, key) = (self.class[at], self.key(at, expert));
        let from = self.expert(key).ram.context("an expert left the RAM too early")? as usize;
        let to = self.make_room_in_vram(class)?;
        let c = &mut self.classes[class];
        self.copies.wait_for(&c.vram[to].used)?;
        self.copies.wait_for(&c.vram[to].left)?;
        self.copies.wait_for(&c.ram[from].copied)?;
        self.copies.copy(c.vram_at(to), &c.chunks[from / CHUNK], from % CHUNK * c.bytes, c.bytes)?;
        self.copies.mark(&c.vram[to].filled)?;
        self.copies.mark(&c.ram[from].copied)?;
        c.vram[to].key = Some(key);
        self.expert_mut(key).vram = Some(to as u32);
        Ok(to)
    }

    /// Where the matrices of an expert in a VRAM slot are; the last is of no use if there are two.
    fn matrices(&self, at: usize, expert: u16, slot: usize) -> [u64; 3] {
        let l = &self.layers[at];
        let base = self.classes[self.class[at]].vram_at(slot);
        [0, 1, 2].map(|i| {
            let first = l.tensors.get(i).map_or(0, |t| t.offset);
            let offset = first + (usize::from(expert) * l.shape.parts[i]) as u64;
            let skip = if self.packed.is_some() { 0 } else { offset % PAGE as u64 };
            base + l.shape.starts()[i] as u64 + skip
        })
    }

    /// Start to get a layer's experts into VRAM. That ends what is left of the fetch before.
    pub fn fetch(&mut self, layer: usize, experts: &[u16]) -> Result<Fetch> {
        let at = self.place(layer)?;
        while self.finish_read(false)?.is_some() {}
        self.let_go();
        self.fill(false)?;
        let [vram, ram, disk] = [(); 3].map(|()| VecDeque::new());
        let mut f = Fetch { at, vram, ram, reading: Vec::new(), disk };
        for &expert in experts {
            ensure!(usize::from(expert) < self.per_layer, "layer {layer} has no expert {expert}");
            let key = self.key(at, expert);
            if self.expert(key).held {
                continue; // it is in the list twice
            }
            self.expert_mut(key).uses += 1;
            self.hold(key);
            self.stats.uses += 1;
            let e = *self.expert(key);
            if let Some(slot) = e.ram {
                let slot = &mut self.classes[self.class[at]].ram[slot as usize];
                self.stats.early_used += u64::from(std::mem::take(&mut slot.early));
            }
            if e.vram.is_some() {
                self.stats.in_vram += 1;
                f.vram.push_back(expert);
            } else if let Some(slot) = e.ram {
                self.stats.in_ram += 1;
                let (class, slot) = (self.class[at], slot as usize);
                let same = |r: &Reading| (r.class, r.slot) == (class, slot);
                match self.reading.iter_mut().find(|(_, r)| same(r)) {
                    Some((&id, r)) => {
                        r.early = false;
                        self.readers.promote(id);
                        f.reading.push((expert, id));
                    }
                    None => f.ram.push_back(expert),
                }
            } else {
                f.disk.push_back(expert);
            }
        }
        self.read_more(&mut f)?;
        Ok(f)
    }

    fn read_more(&mut self, f: &mut Fetch) -> Result<()> {
        while f.reading.len() < URGENT
            && let Some(&expert) = f.disk.front()
            && let Some(id) = self.read(f.at, expert, false)?
        {
            f.disk.pop_front();
            f.reading.push((expert, id));
        }
        Ok(())
    }

    /// Up to `most` experts of a fetch, with their matrices, for launches from now on. It waits only
    /// if there is none yet; none at all means that the fetch is done. Call `done` when their launches are queued.
    pub fn next(&mut self, gpu: &Gpu, f: &mut Fetch, most: usize) -> Result<Vec<(u16, [u64; 3])>> {
        let mut out = Vec::new();
        while out.len() < most
            && let Some(expert) = f.vram.pop_front()
        {
            let slot = self.expert(self.key(f.at, expert)).vram.context("an expert left the VRAM too early")? as usize;
            gpu.wait_for(&self.classes[self.class[f.at]].vram[slot].filled)?;
            out.push((expert, self.matrices(f.at, expert, slot)));
        }
        loop {
            while let Some(id) = self.finish_read(false)? {
                f.arrived(id);
            }
            while out.len() < most
                && let Some(expert) = f.ram.pop_front()
            {
                out.push((expert, self.copy(gpu, f.at, expert)?));
                self.read_more(f)?;
                self.vacate_some(self.class[f.at])?;
            }
            if !out.is_empty() || (f.reading.is_empty() && f.disk.is_empty()) {
                return Ok(out);
            }
            self.read_more(f)?;
            ensure!(!self.reading.is_empty(), "no RAM slot can be freed for a layer's experts");
            if let Some(id) = self.finish_read(true)? {
                f.arrived(id);
            }
        }
    }

    /// The launches that use these experts are queued: once they have run, others may take their place.
    pub fn done(&mut self, gpu: &Gpu, layer: usize, experts: impl IntoIterator<Item = u16>) -> Result<()> {
        let at = self.place(layer)?;
        for expert in experts {
            let key = self.key(at, expert);
            let e = self.expert_mut(key);
            e.held = false;
            if let Some(slot) = e.vram {
                gpu.mark(&self.classes[self.class[at]].vram[slot as usize].used)?;
            }
        }
        Ok(())
    }

    /// Whether an expert is in VRAM or RAM, or on its way there.
    pub fn has(&self, layer: usize, expert: u16) -> bool {
        self.place(layer).is_ok() && {
            let e = self.expert((layer as u16, expert));
            e.vram.is_some() || e.ram.is_some()
        }
    }

    /// Start to read experts that a layer will probably need, after all urgent reads.
    pub fn read_early(&mut self, layer: usize, experts: &[u16]) -> Result<()> {
        let at = self.place(layer)?;
        let mut early = self.reading.values().filter(|r| r.early).count();
        for &expert in experts {
            if early == EARLY {
                break;
            }
            if self.has(layer, expert) {
                continue;
            }
            if self.read(at, expert, true)?.is_none() {
                break;
            }
            self.expert_mut(self.key(at, expert)).wanted = self.clocks[at] + 1;
            early += 1;
        }
        Ok(())
    }

    /// Have `fill`, and every fetch, fill the slots with the experts that earlier runs used most.
    pub fn expect(&mut self) -> Result<()> {
        let mut best: Vec<(u64, Key)> = self.profile().uses.into_iter().map(|(k, n)| (n, k)).collect();
        best.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        // some slots stay free for the first tokens
        let room = |n: usize| n - MIN_SLOTS.min(n) / 2;
        let mut free: Vec<_> = self.classes.iter().map(|c| [room(c.vram.len()), room(c.ram.len())]).collect();
        let mut wanted: [Vec<Expected>; 2] = Default::default();
        for (_, (layer, expert)) in best {
            let at = self.place(usize::from(layer))?;
            let free = &mut free[self.class[at]];
            if let Some(tier) = free.iter().position(|&n| n > 0) {
                free[tier] -= 1;
                wanted[tier].push(Expected { at, expert, vram: tier == 0 });
            }
        }
        self.expected = wanted.into_iter().flatten().collect();
        Ok(())
    }

    /// How many of the expected experts are still to come.
    pub fn missing(&self) -> usize {
        self.expected.len() + self.arriving.len()
    }

    /// Go on with the expected experts, in slots that nothing else needs. With `wait`, it waits for the disk if there
    /// is nothing else to do. Not to be called during a fetch.
    pub fn fill(&mut self, wait: bool) -> Result<()> {
        if self.missing() == 0 {
            return Ok(());
        }
        while self.finish_read(false)?.is_some() {}
        self.settle()?;
        while self.arriving.len() < 2 * EARLY
            && let Some(&next) = self.expected.front()
        {
            let class = self.class[next.at];
            if !self.has(self.layers[next.at].index, next.expert) {
                let Some(slot) = self.worst_in_ram(class, false)? else { break };
                let slot = &self.classes[class].ram[slot];
                if slot.state == State::Ready && self.expert(slot.key).vram.is_none() {
                    // that one is of use: this size is full
                    let class_of = &self.class;
                    self.expected.retain(|e| class_of[e.at] != class);
                    continue;
                }
                // one that is still on its way to VRAM is soon free: do not take one that is of use instead
                if slot.state == State::Ready && !slot.copied.reached()? {
                    if !wait {
                        break;
                    }
                    slot.copied.sync()?;
                }
                let Some(id) = self.read(next.at, next.expert, true)? else { break };
                // it does not count as a guess
                self.stats.early -= 1;
                let slot = self.reading[&id].slot;
                self.classes[class].ram[slot].early = false;
            }
            self.expected.pop_front();
            self.arriving.push_back(next);
        }
        if wait && !self.reading.is_empty() {
            self.finish_read(true)?;
            self.settle()?;
        }
        Ok(())
    }

    /// Copy the expected experts that have arrived to VRAM, as long as there are empty slots.
    fn settle(&mut self) -> Result<()> {
        for e in std::mem::take(&mut self.arriving) {
            let (class, key) = (self.class[e.at], self.key(e.at, e.expert));
            let known = *self.expert(key);
            let Some(slot) = known.ram.filter(|_| known.vram.is_none()) else { continue };
            if self.classes[class].ram[slot as usize].state == State::Reading {
                self.arriving.push_back(e);
            } else if e.vram && !self.classes[class].empty.is_empty() {
                self.upload(e.at, e.expert)?;
            }
        }
        Ok(())
    }

    /// Fill the slots with the experts that earlier runs used most, calling `progress` with how many are in and how
    /// many there will be.
    pub fn preload(&mut self, mut progress: impl FnMut(usize, usize)) -> Result<()> {
        self.expect()?;
        let total = self.missing();
        while self.missing() > 0 {
            self.fill(true)?;
            progress(total - self.missing(), total);
        }
        self.copies.sync()?;
        self.stats = Stats::default();
        Ok(())
    }
}

impl Fetch {
    fn arrived(&mut self, id: u64) {
        if let Some(i) = self.reading.iter().position(|r| r.1 == id) {
            self.ram.push_back(self.reading.swap_remove(i).0);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use super::*;

    #[test]
    fn what_ram_gives_up() {
        let mut experts = [(false, 3.0), (true, 1.0), (false, 0.5), (true, 2.0)];
        experts.sort_by(|a, b| if goes_first(*a, *b) { Ordering::Less } else { Ordering::Greater });
        assert_eq!(experts, [(true, 2.0), (true, 1.0), (false, 0.5), (false, 3.0)]);
    }

    #[test]
    fn slots_are_shared_out() {
        // 100 experts of 10 bytes and 10 of 20: 240 + 200 bytes at least
        assert_eq!(share(&[10, 20], &[100, 10], 440, "VRAM").unwrap(), [24, 10]);
        assert_eq!(share(&[10, 20], &[100, 10], 440 + 380, "VRAM").unwrap(), [24 + 38, 10]);
        assert_eq!(share(&[10, 20], &[100, 10], 1 << 30, "VRAM").unwrap(), [100, 10]);
        assert!(share(&[10, 20], &[100, 10], 439, "VRAM").is_err());
    }
}
