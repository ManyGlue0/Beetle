//! The weights of an encoder, in VRAM, or in RAM from where they take turns on the GPU.

use anyhow::{Result, ensure};
use half::f16;
use half::slice::HalfFloatSliceExt as _;
use monopoly_core::{Gguf, codecs};
use monopoly_cuda::{DevBuf, Gpu, HostBuf, as_bytes};

/// Where the tensors of a part start.
const ALIGN: usize = 256;

/// Where the weights stay between images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    Vram,
    Ram,
}

/// Tensors that are used together, with `T` telling where in the memory they are.
pub(crate) struct Part<T> {
    pub tensors: T,
    memory: Memory,
}

enum Memory {
    Vram(DevBuf),
    Ram(HostBuf),
}

impl<T> Part<T> {
    pub fn new(gpu: &Gpu, home: Home, Packed { tensors, bytes }: Packed<T>) -> Result<Self> {
        let memory = match home {
            Home::Vram => Memory::Vram(gpu.upload(&bytes)?),
            Home::Ram => {
                let buf = gpu.alloc_host(bytes.len())?;
                // SAFETY: the new buffer is as large, and nothing else uses it
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.ptr, buf.bytes) };
                Memory::Ram(buf)
            }
        };
        Ok(Self { tensors, memory })
    }

    /// Bytes of VRAM it needs when it is used.
    pub fn visiting(&self) -> usize {
        match &self.memory {
            Memory::Vram(_) => 0,
            Memory::Ram(buf) => buf.bytes,
        }
    }

    /// The same address for a part that is in VRAM.
    pub fn at(&self) -> u64 {
        match &self.memory {
            Memory::Vram(buf) => buf.ptr,
            Memory::Ram(_) => unreachable!("the part takes turns with others"),
        }
    }

    /// The address on the GPU that the places of its tensors count from, after a copy to `room` if it is in RAM.
    pub fn bring(&self, gpu: &Gpu, room: &DevBuf) -> Result<u64> {
        match &self.memory {
            Memory::Vram(buf) => Ok(buf.ptr),
            Memory::Ram(buf) => {
                ensure!(buf.bytes <= room.bytes, "no room for {} bytes of weights", buf.bytes);
                // SAFETY: the memory was filled when the buffer was made, and never changes: the copy may be read late
                gpu.write(room.ptr, unsafe { std::slice::from_raw_parts(buf.ptr, buf.bytes) })?;
                Ok(room.ptr)
            }
        }
    }
}

/// A matrix of `n` rows of `k` halves and what is added to its products, if anything is. Its addresses count from the
/// start of the part.
#[derive(Clone, Copy)]
pub(crate) struct Linear {
    pub w: u64,
    pub bias: Option<u64>,
    pub k: usize,
    pub n: usize,
    pub limits: Option<Limits>,
}

/// What the values that go into a matrix, and its products, are limited to: pairs of the least and the most, first for
/// what goes in and then for every `per` of the products.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub at: u64,
    pub per: usize,
}

/// The factors of a norm and what it adds, from the start of the part.
pub(crate) struct Norm {
    pub w: u64,
    pub bias: Option<u64>,
}

/// The tensors of a part, ready to go to their memory.
pub(crate) struct Packed<T> {
    tensors: T,
    bytes: Vec<u8>,
}

impl<T> Packed<T> {
    pub fn new(model: &Gguf, tensors: impl FnOnce(&mut Packer) -> Result<T>) -> Result<Self> {
        let mut packer = Packer { model, bytes: Vec::new() };
        Ok(Self { tensors: tensors(&mut packer)?, bytes: packer.bytes })
    }
}

/// All values of a tensor.
pub(crate) fn floats(model: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = model.require(name)?;
    ensure!(codecs::supported(t.ty.id()), "{name}: no decoder for {}", t.ty);
    let row = t.row_len();
    let rows = model.data(t).chunks_exact(codecs::row_bytes(t.ty.id(), row));
    Ok(rows.flat_map(|data| codecs::dequant_row(t.ty.id(), data, row)).collect())
}

pub(crate) struct Packer<'a> {
    model: &'a Gguf,
    bytes: Vec<u8>,
}

impl Packer<'_> {
    fn add(&mut self, bytes: &[u8]) -> u64 {
        let at = self.bytes.len();
        self.bytes.extend(bytes);
        self.bytes.resize(self.bytes.len().next_multiple_of(ALIGN), 0);
        at as u64
    }

    fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let values = floats(self.model, name)?;
        ensure!(values.len() == n, "{name}: {} values where {n} are expected", values.len());
        Ok(values)
    }

    /// All values of a tensor.
    pub fn all(&self, name: &str) -> Result<Vec<f32>> {
        floats(self.model, name)
    }

    pub fn values(&mut self, values: &[f32]) -> u64 {
        self.add(as_bytes(values))
    }

    pub fn halves(&mut self, values: &[f32]) -> u64 {
        let mut halves = vec![f16::ZERO; values.len()];
        halves.convert_from_f32_slice(values);
        self.add(as_bytes(halves.reinterpret_cast()))
    }

    pub fn has(&self, name: &str) -> bool {
        self.model.tensor(name).is_some()
    }

    pub fn vector(&mut self, name: &str, n: usize) -> Result<u64> {
        self.times(name, n, 1.0)
    }

    /// `vector`, times a number.
    pub fn times(&mut self, name: &str, n: usize, factor: f32) -> Result<u64> {
        let mut values = self.floats(name, n)?;
        values.iter_mut().for_each(|v| *v *= factor);
        Ok(self.add(as_bytes(&values)))
    }

    /// `n` times the same value, as the factors of a norm.
    pub fn even(&mut self, n: usize, value: f32) -> Norm {
        Norm { w: self.add(as_bytes(&vec![value; n])), bias: None }
    }

    /// `vector`, of squares of 3 x 3 values that change places with those across from them.
    pub fn turned(&mut self, name: &str, n: usize) -> Result<u64> {
        let values = self.floats(name, n)?;
        let turned: Vec<f32> = (0..n).map(|i| values[i / 9 * 9 + i % 3 * 3 + i % 9 / 3]).collect();
        Ok(self.add(as_bytes(&turned)))
    }

    /// How many values a tensor has.
    pub fn len(&self, name: &str) -> Result<usize> {
        Ok(self.model.require(name)?.n_elements() as usize)
    }

    /// `vector`, if it is there.
    pub fn optional(&mut self, name: &str, n: usize) -> Result<Option<u64>> {
        self.has(name).then(|| self.vector(name, n)).transpose()
    }

    /// The sum of several vectors.
    pub fn sum(&mut self, names: &[&str], n: usize) -> Result<u64> {
        let mut sum = vec![0f32; n];
        for name in names {
            sum.iter_mut().zip(self.floats(name, n)?).for_each(|(sum, v)| *sum += v);
        }
        Ok(self.add(as_bytes(&sum)))
    }

    pub fn norm(&mut self, name: &str, n: usize) -> Result<Norm> {
        Ok(Norm { w: self.vector(&format!("{name}.weight"), n)?, bias: self.bias(name, n)? })
    }

    /// The rows of some tensors, `k` values each, one tensor after the other. `change` can alter a row, given its
    /// number. They are filled up with zeros to steps of 32, and so are the tensors with rows of zeros if they are more
    /// than one.
    fn rows(&mut self, names: &[String], k: usize, n: usize, mut change: impl FnMut(usize, &mut Vec<f32>)) -> Result<u64> {
        let (row, at) = (k.next_multiple_of(32), self.bytes.len());
        let step = row * size_of::<f16>() * if names.len() > 1 { 32 } else { 1 };
        self.bytes.reserve(names.len() * (n * row * size_of::<f16>()).next_multiple_of(step) + ALIGN);
        let (mut values, mut halves) = (Vec::with_capacity(row), vec![f16::ZERO; row]);
        for name in names {
            let t = self.model.require(&format!("{name}.weight"))?;
            let fmt = t.ty.id();
            // the kernels of a convolution have more dimensions than one for a row
            let whole = t.row_len() == k || codecs::is_float(fmt);
            ensure!(codecs::supported(fmt) && whole, "{}: no decoder for {}", t.name, t.ty);
            ensure!(t.n_elements() as usize == k * n, "{}: {:?} where {n} rows of {k} are expected", t.name, t.dims);
            for (i, data) in self.model.data(t).chunks_exact(codecs::row_bytes(fmt, k)).enumerate() {
                values.clear();
                codecs::dequant_row_into(fmt, data, k, &mut values);
                change(i, &mut values);
                halves[..k].convert_from_f32_slice(&values);
                self.bytes.extend(as_bytes(halves.reinterpret_cast()));
            }
            self.bytes.resize(at + (self.bytes.len() - at).next_multiple_of(step), 0);
        }
        self.add(&[]);
        Ok(at as u64)
    }

    fn bias(&mut self, name: &str, n: usize) -> Result<Option<u64>> {
        let name = format!("{name}.bias");
        self.has(&name).then(|| self.vector(&name, n)).transpose()
    }

    /// The limits of matrices that take the same values and have `n` rows each.
    fn limits(&mut self, names: &[String], n: usize) -> Result<Option<Limits>> {
        if !names.iter().any(|name| self.has(&format!("{name}.input_max"))) {
            return Ok(None);
        }
        let pair = |name: &str, of: &str| -> Result<[f32; 2]> {
            let one = |end: &str| Ok::<_, anyhow::Error>(self.floats(&format!("{name}.{of}_{end}"), 1)?[0]);
            Ok([one("min")?, one("max")?])
        };
        let mut all = vec![pair(&names[0], "input")?];
        for name in names {
            ensure!(pair(name, "input")? == all[0], "{names:?} limit the same values in different ways");
            all.push(pair(name, "output")?);
        }
        Ok(Some(Limits { at: self.add(as_bytes(all.as_flattened())), per: n }))
    }

    /// `n` rows of `k` values.
    pub fn linear(&mut self, name: &str, k: usize, n: usize) -> Result<Linear> {
        self.stack(&[name.to_owned()], k, n)
    }

    /// The rows of several matrices, one after the other, and their biases, if they have some. Each matrix has zeros up
    /// to a number of rows that is a multiple of 32.
    pub fn stack(&mut self, names: &[String], k: usize, n: usize) -> Result<Linear> {
        let full = if names.len() > 1 { n.next_multiple_of(32) } else { n };
        let mut biases = Vec::new();
        for name in names.iter().map(|name| format!("{name}.bias")) {
            if self.has(&name) {
                biases.extend(self.floats(&name, n)?);
                biases.resize(biases.len() + full - n, 0.0);
            }
        }
        ensure!(biases.is_empty() || biases.len() == names.len() * full, "only some of {names:?} have biases");
        let bias = (!biases.is_empty()).then(|| self.add(as_bytes(&biases)));
        let limits = self.limits(names, full)?;
        let w = self.rows(names, k, n, |_, _| ())?;
        Ok(Linear { w, bias, k: k.next_multiple_of(32), n: names.len() * full, limits })
    }

    /// The rows of matrices that take the same `k` values, right after each other; each has a number of rows.
    pub fn joined(&mut self, matrices: &[(String, usize)], k: usize) -> Result<Linear> {
        let (row, at) = (k.next_multiple_of(32) * size_of::<f16>(), self.bytes.len());
        let mut n = 0;
        for (name, rows) in matrices {
            ensure!(self.bytes.len() == at + n * row, "{name} does not follow the matrix before it");
            ensure!(!self.has(&format!("{name}.bias")), "{name} has a bias");
            self.rows(std::slice::from_ref(name), k, *rows, |_, _| ())?;
            n += rows;
        }
        Ok(Linear { w: at as u64, bias: None, k: k.next_multiple_of(32), n, limits: None })
    }

    /// The queries, keys and values of `heads` heads that share the `kv` of keys and values, which are repeated for
    /// all.
    pub fn shared_heads(&mut self, names: &[String; 3], k: usize, heads: usize, kv: usize) -> Result<Linear> {
        ensure!(kv > 0 && heads % kv == 0 && k % heads == 0, "{heads} heads with {kv} of keys and values");
        ensure!(!names.iter().any(|name| self.has(&format!("{name}.bias"))), "{names:?} have biases");
        let (row, at) = (k.next_multiple_of(32), self.bytes.len());
        self.rows(&names[..1], k, k, |_, _| ())?;
        for name in &names[1..] {
            let from = self.bytes.len();
            self.rows(std::slice::from_ref(name), k, kv * (k / heads), |_, _| ())?;
            let head = k / heads * row * size_of::<f16>();
            let own = self.bytes.split_off(from);
            own.chunks_exact(head).take(kv).for_each(|head| {
                (0..heads / kv).for_each(|_| self.bytes.extend(head));
            });
        }
        self.add(&[]);
        Ok(Linear { w: at as u64, bias: None, k: row, n: 3 * k, limits: None })
    }

    /// A matrix for `parts` rows of `k` values joined to one, in a file where the parts take turns value by value.
    pub fn sorted(&mut self, name: &str, k: usize, parts: usize, n: usize) -> Result<Linear> {
        let bias = self.bias(name, n)?;
        let sort = |_, row: &mut Vec<f32>| {
            *row = (0..parts).flat_map(|p| row.iter().skip(p).step_by(parts)).copied().collect();
        };
        let k = parts * k;
        let w = self.rows(&[name.to_owned()], k, n, sort)?;
        Ok(Linear { w, bias, k: k.next_multiple_of(32), n, limits: None })
    }

    /// What makes `n` values from the `k` of a patch, and with `second` from how those of the second frame differ from
    /// the first. The encoders that are for videos too have a matrix for each of two frames, and an image is the same
    /// frame twice. In files that only have their sum each gets half of it.
    pub fn patch(&mut self, name: &str, k: usize, n: usize, second: bool) -> Result<Linear> {
        let more = format!("{name}.weight.1");
        let more = if self.has(&more) { Some(self.floats(&more, k * n)?) } else { None };
        let of_second = |i: usize, row: &mut Vec<f32>| match &more {
            Some(more) => row.copy_from_slice(&more[i * k..][..k]),
            None => row.iter_mut().for_each(|v| *v *= 0.5),
        };
        let of_both = |i: usize, row: &mut Vec<f32>| {
            let more = more.iter().flat_map(|more| &more[i * k..]);
            row.iter_mut().zip(more).for_each(|(v, more)| *v += more);
        };
        let bias = if second { None } else { self.bias(name, n)? };
        let names = [name.to_owned()];
        let w = if second { self.rows(&names, k, n, of_second)? } else { self.rows(&names, k, n, of_both)? };
        Ok(Linear { w, bias, k: k.next_multiple_of(32), n, limits: None })
    }
}
