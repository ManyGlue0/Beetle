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
        let t = self.model.require(name)?;
        ensure!(codecs::supported(t.ty.id()), "{name}: no decoder for {}", t.ty);
        ensure!(t.n_elements() as usize == n, "{name}: {} values where {n} are expected", t.n_elements());
        let row = t.row_len();
        let rows = self.model.data(t).chunks_exact(codecs::row_bytes(t.ty.id(), row));
        Ok(rows.flat_map(|data| codecs::dequant_row(t.ty.id(), data, row)).collect())
    }

    pub fn has(&self, name: &str) -> bool {
        self.model.tensor(name).is_some()
    }

    pub fn vector(&mut self, name: &str, n: usize) -> Result<u64> {
        let values = self.floats(name, n)?;
        Ok(self.add(as_bytes(&values)))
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
    /// number. They are filled up with zeros to steps of 32.
    fn rows(&mut self, names: &[String], k: usize, n: usize, mut change: impl FnMut(usize, &mut Vec<f32>)) -> Result<u64> {
        let (row, at) = (k.next_multiple_of(32), self.bytes.len());
        self.bytes.reserve(names.len() * n * row * size_of::<f16>() + ALIGN);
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
        }
        self.add(&[]);
        Ok(at as u64)
    }

    fn bias(&mut self, name: &str, n: usize) -> Result<Option<u64>> {
        let name = format!("{name}.bias");
        self.has(&name).then(|| self.vector(&name, n)).transpose()
    }

    /// `n` rows of `k` values.
    pub fn linear(&mut self, name: &str, k: usize, n: usize) -> Result<Linear> {
        let bias = self.bias(name, n)?;
        Ok(Linear { w: self.rows(&[name.to_owned()], k, n, |_, _| ())?, bias, k: k.next_multiple_of(32), n })
    }

    /// The rows of several matrices, one after the other, and their biases, if they have some.
    pub fn stack(&mut self, names: &[String], k: usize, n: usize) -> Result<Linear> {
        let mut biases = Vec::new();
        for name in names.iter().map(|name| format!("{name}.bias")) {
            if self.has(&name) {
                biases.extend(self.floats(&name, n)?);
            }
        }
        ensure!(biases.is_empty() || biases.len() == names.len() * n, "only some of {names:?} have biases");
        let bias = (!biases.is_empty()).then(|| self.add(as_bytes(&biases)));
        Ok(Linear { w: self.rows(names, k, n, |_, _| ())?, bias, k: k.next_multiple_of(32), n: names.len() * n })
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
        Ok(Linear { w: at as u64, bias: None, k: row, n: 3 * k })
    }

    /// A matrix for `parts` rows of `k` values joined to one, in a file where the parts take turns value by value.
    pub fn sorted(&mut self, name: &str, k: usize, parts: usize, n: usize) -> Result<Linear> {
        let bias = self.bias(name, n)?;
        let sort = |_, row: &mut Vec<f32>| {
            *row = (0..parts).flat_map(|p| row.iter().skip(p).step_by(parts)).copied().collect();
        };
        let k = parts * k;
        Ok(Linear { w: self.rows(&[name.to_owned()], k, n, sort)?, bias, k: k.next_multiple_of(32), n })
    }

    /// What makes `n` values from the `k` of a patch. The encoders that are for videos too have a matrix for each of
    /// two frames, and an image is the same frame twice.
    pub fn patch(&mut self, name: &str, k: usize, n: usize) -> Result<Linear> {
        let bias = self.bias(name, n)?;
        let second = format!("{name}.weight.1");
        let second = if self.has(&second) { self.floats(&second, k * n)? } else { vec![0.0; k * n] };
        let add = |i: usize, row: &mut Vec<f32>| {
            row.iter_mut().zip(&second[i * k..]).for_each(|(v, more)| *v += more);
        };
        Ok(Linear { w: self.rows(&[name.to_owned()], k, n, add)?, bias, k: k.next_multiple_of(32), n })
    }
}
