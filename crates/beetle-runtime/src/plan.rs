//! What goes where when a model is loaded.

use anyhow::{Context, Result, bail, ensure};
use beetle_core::gib;

/// Context to make room for if the model cannot have all it wants.
const CONTEXT: usize = 32768;
/// Context that is enough if with it the whole model fits in VRAM, or the head that drafts does.
const SHORT_CONTEXT: usize = 16384;
/// Contexts are whole multiples of this when they are as long as fits.
const CONTEXT_STEP: usize = 4096;
/// RAM to leave to the system and to other programs.
pub const SPARE_RAM: usize = 2 << 30;
/// The same when experts from the disk may take all the rest.
const SPARE_BESIDE_DISK: usize = 4 << 30;

/// The same when more layers than need to are in RAM.
const SPARE_FOR_RECENT: usize = 4 << 30;
/// For each layer that has to be in RAM so many are, if half of their experts and more can then be in VRAM.
const RECENT: usize = 2;
/// The head that drafts stays if there is VRAM for one in so many of the experts in RAM. With less, the CPU has more to
/// do for every draft (Mistral 5 Nano: 150 against 130 tokens per second with 43%, 67 against 97 with 6%).
const RECENT_WITH_HEAD: usize = 4;

/// Where the routed experts of a layer are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    /// All in VRAM.
    Gpu,
    /// All in RAM, where the CPU computes them.
    Cpu,
    /// On the disk. The ones used most are in VRAM and RAM too, and the GPU computes them.
    Disk,
}

/// Memory that is free, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct Free {
    pub vram: usize,
    /// None if the system does not tell.
    pub ram: Option<usize>,
}

/// What a model takes.
pub struct Footprint<'a> {
    /// Bytes of the routed experts of each layer that has some, or of the feed-forward block for dense models.
    pub experts: Vec<usize>,
    /// VRAM for everything else, with a context, a chunk, and with or without the head that drafts.
    pub rest: Box<dyn Fn(usize, usize, bool) -> usize + 'a>,
    /// RAM for something else than experts.
    pub ram: usize,
    /// Tokens of a prompt to process at once: the best number, and smaller ones for when room is short.
    pub chunks: Vec<usize>,
    /// Larger ones that pay when experts are read from the disk, which takes as long for many tokens as for some. They
    /// are taken if they leave most of the room to the experts, the best first.
    pub long_chunks: &'static [usize],
    /// The longest context the model knows.
    pub longest: usize,
    /// Whether its experts can be in RAM for the CPU, and on the disk.
    pub places: &'static [Place],
    /// The layers in the order in which their experts go to the CPU. Evenly over the depth if not given: the GPU then
    /// has work between them during which the experts of the next one can be copied.
    pub order: Option<Vec<usize>>,
    /// Whether to keep the head that drafts when layers go to the CPU: if a few tokens take it little longer than one.
    pub keep_head: bool,
    /// Whether experts of layers in RAM that were used lately can be in VRAM too. Then more layers than need to are in
    /// RAM, for their room.
    pub recent: bool,
    /// VRAM through which experts in RAM or on the disk get to the GPU, with the bytes of the largest such layer.
    pub buffer: Box<dyn Fn(Place, usize) -> usize + 'a>,
}

/// What the user asks for; the rest is chosen.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wishes {
    pub context: Option<usize>,
    pub chunk: Option<usize>,
    /// Whether to draft.
    pub head: Option<bool>,
    pub cpu_layers: Option<usize>,
    /// The most RAM for experts.
    pub ram: Option<usize>,
    /// VRAM for experts of layers in RAM that were used lately. If not given: with this many `cpu_layers` none, and
    /// otherwise what the layers take that did not need to be there.
    pub recent: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// As long as fits if nothing else was asked for.
    pub context: usize,
    pub chunk: usize,
    /// The head that drafts is loaded.
    pub head: bool,
    /// By layer with experts.
    pub places: Vec<Place>,
    /// Bytes of VRAM for everything but the experts, and for those that stay there.
    pub rest: usize,
    pub in_vram: usize,
    /// Bytes of the experts that the CPU computes.
    pub in_ram: usize,
    /// Bytes of VRAM for the experts of layers in RAM that were used lately.
    pub recent: usize,
    /// Bytes of VRAM and of RAM for the experts that are on the disk.
    pub cache: [usize; 2],
    /// Bytes of the image encoder's weights, if they stay in RAM.
    pub encoder_in_ram: usize,
}

/// The context, the chunk, whether to draft, and where the experts of each layer go.
type Choice = (usize, usize, bool, Vec<Place>);

impl Footprint<'_> {
    /// The layers that have something to move, in the order in which they go to the CPU if there is one.
    fn movable(&self) -> Vec<usize> {
        let layers = self.order.clone().unwrap_or_else(|| (0..self.experts.len()).collect());
        layers.into_iter().filter(|&l| self.experts[l] > 0).collect()
    }

    /// `n` layers for the CPU.
    fn on_cpu(&self, n: usize) -> Vec<Place> {
        let (mut places, movable) = (vec![Place::Gpu; self.experts.len()], self.movable());
        match self.order {
            Some(_) => movable[..n].iter().for_each(|&l| places[l] = Place::Cpu),
            None => (0..n).for_each(|i| places[movable[(2 * i + 1) * movable.len() / (2 * n)]] = Place::Cpu),
        }
        places
    }

    /// VRAM for the experts and for the buffer that those in RAM share.
    fn in_vram(&self, places: &[Place]) -> usize {
        let of = |place| self.experts.iter().zip(places).filter(move |(_, p)| **p == place).map(|(bytes, _)| *bytes);
        let buffer = |place| of(place).max().map_or(0, |most| (self.buffer)(place, most));
        of(Place::Gpu).sum::<usize>() + buffer(Place::Cpu) + buffer(Place::Disk)
    }

    fn in_ram(&self, places: &[Place]) -> usize {
        self.experts.iter().zip(places).filter(|(_, p)| **p == Place::Cpu).map(|(bytes, _)| bytes).sum()
    }

    /// The longest context with which the rest takes no more than `room` bytes.
    pub fn longest_within(&self, room: usize, chunk: usize, head: bool) -> usize {
        let fits = |steps: usize| (self.rest)(steps * CONTEXT_STEP, chunk, head) <= room;
        let (mut most, mut too_many) = (1, self.longest / CONTEXT_STEP + 1);
        while most + 1 < too_many {
            let middle = (most + too_many) / 2;
            if fits(middle) { most = middle } else { too_many = middle }
        }
        (most * CONTEXT_STEP).min(self.longest)
    }

    /// Decide what gives way for a model that does not fit. The CPU costs the most speed after the disk, so before it
    /// come smaller chunks of the prompt, half the context and the head that drafts.
    pub fn plan(&self, wishes: &Wishes, free: Free) -> Result<Plan> {
        let layers = self.experts.len();
        let known = |place| self.places.contains(&place);
        let context = wishes.context.unwrap_or(CONTEXT.min(self.longest));
        let chunks = wishes.chunk.map_or(self.chunks.clone(), |chunk| vec![chunk]);
        let (head, last_head) = (wishes.head.unwrap_or(true), wishes.head.unwrap_or(false));
        let movable = self.movable().len();
        if let Some(n) = wishes.cpu_layers {
            ensure!(n <= movable, "{n} layers on the CPU: the model has {movable}");
        }
        let on_cpu = |n: &usize| wishes.cpu_layers.is_none_or(|wanted| *n == wanted);

        let mut plans: Vec<Choice> = Vec::new();
        if known(Place::Gpu) && on_cpu(&0) {
            let shorter = wishes.context.unwrap_or(SHORT_CONTEXT.min(self.longest));
            for (head, context) in [(head, context), (head, shorter), (last_head, context), (last_head, shorter)] {
                plans.extend(chunks.iter().map(|&chunk| (context, chunk, head, vec![Place::Gpu; layers])));
            }
        }
        if known(Place::Cpu) {
            let chunk = chunks[0];
            let with = |head| (1..=movable).filter(on_cpu).map(move |n| (context, chunk, head, self.on_cpu(n)));
            plans.extend(with(head).filter(|_| self.keep_head));
            plans.extend(with(last_head));
        }
        let vram = |(context, chunk, head, places): &Choice| {
            (self.rest)(*context, *chunk, *head) + self.in_vram(places)
        };
        let enough = |ram: usize| {
            let allowed = wishes.ram.filter(|_| known(Place::Disk)).is_none_or(|most| ram <= most);
            ram == 0 || allowed && free.ram.is_none_or(|free| self.ram + ram + SPARE_RAM <= free)
        };
        let in_ram = |(.., places): &Choice| self.in_ram(places);
        // without the head less has to stay in RAM
        let mut in_vram = plans.iter().filter(|plan| vram(plan) <= free.vram);
        let fits = in_vram.clone().find(|plan| enough(in_ram(plan))).or_else(|| in_vram.next());
        let ram = fits.map_or(0, in_ram);
        let enough_ram = enough(ram);

        let (context, chunk, head, places) = match fits {
            Some(plan) if enough_ram => plan.clone(),
            _ if known(Place::Disk) && wishes.cpu_layers.is_none() => {
                let on_disk = |&chunk: &usize| (context, chunk, last_head, vec![Place::Disk; layers]);
                let options: Vec<Choice> = chunks.iter().map(on_disk).collect();
                let left = |plan: &Choice| free.vram.saturating_sub(vram(plan));
                let long = if wishes.chunk.is_some() { &[] } else { self.long_chunks };
                let long: Vec<Choice> = long.iter().map(on_disk).collect();
                let long = long.iter().find(|plan| 6 * left(plan) > 5 * left(&options[0]));
                let Some(plan) = long.or_else(|| options.iter().find(|plan| left(plan) > 0)) else {
                    bail!(
                        "all but the experts takes {:.1} GiB of VRAM, and {:.1} GiB are free (a shorter context takes \
                         less)",
                        gib(options.last().map_or(0, vram)),
                        gib(free.vram)
                    );
                };
                plan.clone()
            }
            Some((.., places)) => bail!(
                "{} layers have to stay in RAM and take {:.1} GiB, and only {:.1} GiB are free, some of which the \
                 system needs. A shorter context or smaller KV formats leave more of the model in VRAM.",
                places.iter().filter(|place| **place == Place::Cpu).count(),
                gib(ram),
                gib(free.ram.unwrap_or(0))
            ),
            None => bail!(
                "the model does not fit in VRAM: it takes {:.1} GiB or more, and {:.1} GiB are free (a shorter context \
                 takes less)",
                gib(plans.iter().map(vram).min().unwrap_or(0)),
                gib(free.vram)
            ),
        };
        let (mut head, (mut places, mut recent)) = (head, self.with_recent(places, wishes, free.ram));
        if self.recent && !head && wishes.head.is_none() && places.contains(&Place::Cpu) {
            // the head pays too as long as the CPU has little to do
            let with_head = |n| (context, chunk, true, self.on_cpu(n));
            let fits = (1..=movable).map(with_head).find(|plan| vram(plan) <= free.vram && enough(in_ram(plan)));
            let (more, room) = fits.map_or((Vec::new(), 0), |(.., places)| self.with_recent(places, wishes, free.ram));
            if room > 0 && room * RECENT_WITH_HEAD >= self.in_ram(&more) {
                (head, places, recent) = (true, more, room);
            }
        }
        let (in_vram, in_ram) = (self.in_vram(&places), self.in_ram(&places));
        // experts on the disk have more use for the room than a context that is longer than needed
        let context = if wishes.context.is_none() && !places.contains(&Place::Disk) {
            self.longest_within(free.vram.saturating_sub(in_vram + recent), chunk, head)
        } else {
            context
        };
        let rest = (self.rest)(context, chunk, head);
        let cache = if places.contains(&Place::Disk) {
            let left = |free: usize| free.saturating_sub(self.ram + SPARE_BESIDE_DISK);
            let ram = wishes.ram.or(free.ram.map(left));
            [free.vram - rest - in_vram, ram.context("the free RAM is not known, so say how much to use with --ram")?]
        } else {
            [0; 2]
        };
        Ok(Plan { context, chunk, head, rest, in_vram, in_ram, recent, cache, places, encoder_in_ram: 0 })
    }

    /// With more layers in RAM than have to be, and the bytes of VRAM that this leaves for experts used lately.
    fn with_recent(&self, places: Vec<Place>, wishes: &Wishes, free_ram: Option<usize>) -> (Vec<Place>, usize) {
        let needed = places.iter().filter(|&&place| place == Place::Cpu).count();
        if !self.recent || needed == 0 {
            return (places, 0);
        }
        if wishes.recent.is_some() || wishes.cpu_layers.is_some() {
            return (places, wishes.recent.unwrap_or(0));
        }
        let fits = |places: &[Place]| {
            let ram = self.in_ram(places);
            wishes.ram.is_none_or(|most| ram <= most)
                && free_ram.is_none_or(|free| self.ram + ram + SPARE_FOR_RECENT <= free)
        };
        let most = (RECENT * needed).min(self.movable().len());
        let more = (needed + 1..=most).rev().map(|n| self.on_cpu(n)).find(|places| fits(places));
        let Some(more) = more else { return (places, 0) };
        let left = self.in_vram(&places).saturating_sub(self.in_vram(&more));
        (more, left)
    }
}

impl Plan {
    /// Layers whose experts are at `place`.
    pub fn count(&self, place: Place) -> usize {
        self.places.iter().filter(|&&p| p == place).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERYWHERE: &[Place] = &[Place::Gpu, Place::Cpu, Place::Disk];

    /// 10 for the weights that stay, 5 for the head, 1 for 256 tokens of a chunk or 1024 of context.
    fn footprint(places: &'static [Place]) -> Footprint<'static> {
        let rest = |context, chunk, head| 10 + context / 1024 + chunk / 256 + if head { 5 } else { 0 };
        Footprint {
            experts: vec![20; 4],
            rest: Box::new(rest),
            chunks: vec![1024, 512],
            long_chunks: &[],
            longest: 1 << 18,
            places,
            ram: 0,
            order: None,
            keep_head: false,
            recent: false,
            buffer: Box::new(|_, bytes| bytes),
        }
    }

    #[test]
    fn which_layers_go_to_the_cpu() {
        let mut model = footprint(EVERYWHERE);
        model.experts = vec![20; 40];
        let chosen = |model: &Footprint, n| -> Vec<usize> {
            let places = model.on_cpu(n);
            (0..40).filter(|&l| places[l] == Place::Cpu).collect()
        };
        assert!((0..=40).all(|n| chosen(&model, n).len() == n));
        assert_eq!(chosen(&model, 4), [5, 15, 25, 35]);
        model.order = Some((0..40).rev().collect());
        assert_eq!(chosen(&model, 3), [37, 38, 39]);
        // layers without a feed-forward block have nothing to move
        model.experts[38] = 0;
        assert_eq!(chosen(&model, 3), [36, 37, 39]);
        model.order = None;
        assert!((0..=39).all(|n| chosen(&model, n).len() == n && !chosen(&model, n).contains(&38)));
        model.experts[38] = 20;
        model.order = Some((0..40).rev().collect());
        // a buffer for a part of a layer
        model.buffer = Box::new(|_, bytes| bytes / 4);
        assert_eq!(model.in_vram(&model.on_cpu(3)), 37 * 20 + 5);
    }

    #[test]
    fn what_gives_way_first() {
        let model = footprint(&EVERYWHERE[..2]);
        let get = |wishes: Wishes, vram| {
            model.plan(&wishes, Free { vram, ram: None }).map(|p| (p.chunk, p.head, p.count(Place::Cpu))).ok()
        };
        let any = Wishes::default();
        let all = 10 + 32 + 4 + 5 + 80;
        assert_eq!(get(any, all), Some((1024, true, 0)));
        assert_eq!(get(any, all - 1), Some((512, true, 0)));
        // half the context takes 16 less
        let context = |vram| model.plan(&any, Free { vram, ram: None }).map(|p| p.context).ok();
        assert_eq!((get(any, all - 3), context(all - 3)), (Some((1024, true, 0)), Some(28672)));
        assert_eq!((get(any, all - 18), context(all - 18)), (Some((512, true, 0)), Some(16384)));
        assert_eq!(get(any, all - 19), Some((1024, false, 0)));
        assert_eq!(get(any, all - 23), Some((512, false, 0)));
        // the first layer in RAM only fills the buffer for it
        assert_eq!((get(any, all - 24), context(all - 24)), (Some((1024, false, 2)), Some(32768)));
        assert_eq!(get(any, all - 5 - 60), Some((1024, false, 4)));
        assert_eq!(get(any, all - 5 - 61), None);
        // a head that pays with layers in RAM stays with them
        let mut dense = footprint(&EVERYWHERE[..2]);
        dense.keep_head = true;
        let kept = |vram, ram| {
            dense.plan(&any, Free { vram, ram }).map(|p| (p.chunk, p.head, p.count(Place::Cpu))).ok()
        };
        assert_eq!(kept(all - 23, None), Some((512, false, 0)));
        assert_eq!(kept(all - 24, None), Some((1024, true, 3)));
        assert_eq!(kept(all - 25, Some((2 << 30) + 40)), Some((1024, false, 2)));
        // what was asked for stays
        assert_eq!(get(Wishes { head: Some(true), ..any }, all - 19), Some((1024, true, 2)));
        assert_eq!(get(Wishes { chunk: Some(1024), ..any }, all - 17), Some((1024, false, 0)));
        assert_eq!(get(Wishes { context: Some(32768), ..any }, all - 3), Some((1024, false, 0)));
        assert_eq!(get(Wishes { context: Some(1024), ..any }, all - 31), Some((1024, true, 0)));
        assert_eq!(get(Wishes { cpu_layers: Some(3), ..any }, all), Some((1024, false, 3)));
        assert_eq!(get(Wishes { cpu_layers: Some(0), ..any }, all - 24), None);
        assert_eq!(get(Wishes { cpu_layers: Some(5), ..any }, all), None);
    }

    #[test]
    fn experts_used_lately_stay_in_vram() {
        let model = Footprint { recent: true, experts: vec![20; 8], ..footprint(EVERYWHERE) };
        let gib = 1 << 30;
        let get = |wishes, vram, ram| {
            let plan = model.plan(&wishes, Free { vram, ram }).unwrap();
            assert!(plan.rest + plan.in_vram + plan.recent <= vram);
            (plan.count(Place::Cpu), plan.recent)
        };
        let any = Wishes { head: Some(false), ..Wishes::default() };
        let all = 10 + 32 + 4 + 160;
        assert_eq!(get(any, all, None), (0, 0));
        // 2 have to go, and 2 more make room for as much of all 4
        assert_eq!(get(any, all - 20, None), (4, 40));
        assert_eq!(get(any, all - 80, None), (8, 60));
        // less RAM
        assert_eq!(get(any, all - 20, Some(4 * gib + 79)), (3, 20));
        assert_eq!(get(any, all - 20, Some(4 * gib + 59)), (2, 0));
        assert_eq!(get(any, all - 20, Some(2 * gib + 40)), (2, 0));
        // the head stays while the CPU has little to do
        let head = |vram, ram| model.plan(&Wishes::default(), Free { vram, ram }).unwrap().head;
        assert_eq!([head(all + 5, None), head(all - 18, None), head(all - 20, None)], [true, false, true]);
        assert!(!head(all - 120, None) && !head(all - 20, Some(4 * gib + 59)));
        // what was asked for
        assert_eq!(get(Wishes { cpu_layers: Some(3), ..any }, all, None), (3, 0));
        assert_eq!(get(Wishes { cpu_layers: Some(3), recent: Some(30), ..any }, all, None), (3, 30));
    }

    #[test]
    fn the_disk_comes_last() {
        let get = |places, vram, ram| footprint(places).plan(&Wishes::default(), Free { vram, ram });
        let gib = 1 << 30;
        // two layers in RAM take 40 bytes
        let (vram, enough) = (10 + 32 + 4 + 60, 2 * gib + 40);
        assert_eq!(get(EVERYWHERE, vram, Some(enough)).unwrap().count(Place::Cpu), 2);
        assert_eq!(get(EVERYWHERE, vram, Some(enough - 1)).unwrap().count(Place::Disk), 4);
        assert!(get(&EVERYWHERE[..2], vram, Some(enough - 1)).unwrap_err().to_string().contains("in RAM"));
        // a model that only reads from the disk does so even if there is room
        let plan = get(&EVERYWHERE[2..], 1000, Some(5 * gib)).unwrap();
        assert_eq!((plan.count(Place::Disk), plan.cache), (4, [1000 - 46 - 20, gib]));
        assert!(get(&EVERYWHERE[2..], 1000, None).is_err());
        // with the smaller chunks, all but the experts takes 44 bytes, and something has to be left for a cache
        assert_eq!(get(&EVERYWHERE[2..], 44 + 20 + 1, Some(5 * gib)).unwrap().cache[0], 1);
        assert!(get(&EVERYWHERE[2..], 44 + 20, Some(5 * gib)).is_err());
        // less RAM than the layers for the CPU take
        let wishes = Wishes { ram: Some(39), ..Wishes::default() };
        let plan = footprint(EVERYWHERE).plan(&wishes, Free { vram, ram: Some(enough) }).unwrap();
        assert_eq!((plan.count(Place::Disk), plan.cache), (4, [40, 39]));
    }

    #[test]
    fn the_disk_likes_long_chunks() {
        let model = Footprint { long_chunks: &[4096, 2048], ..footprint(&EVERYWHERE[2..]) };
        let chunk = |vram| model.plan(&Wishes::default(), Free { vram, ram: Some(5 << 30) }).unwrap().chunk;
        // 66 with chunks of 1024, 4 more for 2048 tokens, 12 more for 4096
        assert_eq!([chunk(66 + 73), chunk(66 + 72), chunk(66 + 25), chunk(66 + 23)], [4096, 2048, 2048, 1024]);
        let wishes = Wishes { chunk: Some(512), ..Wishes::default() };
        assert_eq!(model.plan(&wishes, Free { vram: 1000, ram: Some(5 << 30) }).unwrap().chunk, 512);
    }

    #[test]
    fn the_context_takes_what_is_left() {
        let model = footprint(EVERYWHERE);
        let get = |wishes, vram| model.plan(&wishes, Free { vram, ram: None }).unwrap();
        let all = 10 + 32 + 4 + 5 + 80;
        let any = Wishes::default();
        assert_eq!(get(any, all).context, 32768);
        assert_eq!(get(any, all + 9).context, 32768 + 2 * 4096);
        assert_eq!(get(any, all + 9).rest, all - 80 + 8);
        assert_eq!(get(any, 10000).context, 1 << 18);
        assert_eq!(get(Wishes { context: Some(100), ..any }, 10000).context, 100);
    }
}
