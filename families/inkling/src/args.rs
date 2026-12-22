//! Kernel arguments that are structs: the kernels take the addresses of several inputs of one kind together.

use monopoly_cuda::Param;
use monopoly_cuda::ops::Q8;

macro_rules! kernel_args {
    ($($(#[$doc:meta])* struct $name:ident { $($(#[$fdoc:meta])* $field:ident: $t:ty,)* })*) => { $(
        $(#[$doc])*
        #[repr(C)]
        #[derive(Clone, Copy, Default, Debug)]
        pub struct $name { $($(#[$fdoc])* pub $field: $t,)* }
        // SAFETY: laid out as the kernels' struct of the same fields
        unsafe impl Param for $name {}
    )* };
}

kernel_args! {
    /// Rows of attention over earlier blocks.
    struct Mix {
        states: [u64; 8],
        query: u64,
        out: u64,
        /// If not 0, the rows of `out` normalized with `norms`, and quantized if `values` is not 0.
        normed: u64,
        norms: [u64; 4],
        n_states: i32,
        rows: i32,
        width: i32,
        eps: f32,
        values: u64,
        scales: u64,
    }
    /// Up to 4 vectors to normalize and quantize.
    struct Normalize {
        x: [u64; 4],
        weights: [u64; 4],
        out: [u64; 4],
        values: [u64; 4],
        scales: [u64; 4],
    }
    /// A product with a Q8_0 matrix.
    struct ProductQ8 {
        weights: u64,
        weight_scales: u64,
        values: u64,
        scales: u64,
        out: u64,
        rows: i32,
    }
    struct ProductsQ8 {
        products: [ProductQ8; 4],
        n: i32,
        width: i32,
    }
    /// A product with a matrix of any format.
    struct Product {
        weights: u64,
        weight_scales: u64,
        values: u64,
        scales: u64,
        out: u64,
        rows: i32,
        format: i32,
    }
    struct Products {
        products: [Product; 8],
        n: i32,
        width: i32,
    }
    /// A Q8_0 matrix times several rows of vectors. The rows of the output are `stride` values apart.
    struct ProductQ8Rows {
        weights: u64,
        weight_scales: u64,
        values: u64,
        scales: u64,
        out: u64,
        rows: i32,
        stride: i32,
    }
    /// For a few vectors.
    struct ProductsQ8Few {
        products: [ProductQ8Rows; 4],
        n: i32,
        width: i32,
        vectors: i32,
    }
    struct ProductsQ8Rows {
        products: [ProductQ8Rows; 4],
        n: i32,
        vectors: i32,
        width: i32,
    }
    /// A matrix of any format times several rows of vectors.
    struct ProductRows {
        weights: u64,
        weight_scales: u64,
        values: u64,
        scales: u64,
        out: u64,
        rows: i32,
        stride: i32,
        format: i32,
        unused: i32,
    }
    struct ProductsRows {
        products: [ProductRows; 8],
        n: i32,
        vectors: i32,
        width: i32,
    }
    /// A product with a small matrix, BF16 or F32.
    struct ProductFloat {
        weights: u64,
        x: u64,
        out: u64,
        rows: i32,
        f32_weights: i32,
    }
    struct ProductsFloat {
        products: [ProductFloat; 4],
        n: i32,
        width: i32,
    }
    /// The gates that let what earlier passes found into a looped layer.
    struct Controls {
        x: [u64; 4],
        message: [u64; 4],
        down: [u64; 4],
        gain: [u64; 4],
        forget: [u64; 4],
        scratch: [u64; 4],
        out: [u64; 4],
        n: i32,
    }
    /// What a LoRA adapter adds to a product.
    struct LoraProduct {
        a: u64,
        b: u64,
        values: u64,
        scales: u64,
        out: u64,
        rows: i32,
        stride: i32,
    }
    struct Lora {
        products: [LoraProduct; 4],
        room: u64,
        n: i32,
        width: i32,
        rank: i32,
        scale: f32,
    }
    /// One matrix of all experts of a layer.
    struct ExpertWeights {
        values: u64,
        scales: u64,
        factors: u64,
        format: i32,
        /// Only the experts first | end << 16, or 0 for all.
        range: i32,
    }
}

impl Mix {
    pub fn quantized(&mut self, q: Q8) {
        (self.values, self.scales) = (q.values, q.scales);
    }
}

/// Addresses of the rows that training mixes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct States([u64; 8]);

// SAFETY: laid out as the kernels' `TrPtrs8`
unsafe impl Param for States {}

impl States {
    pub fn new(rows: &[u64]) -> anyhow::Result<Self> {
        let mut all = [0; 8];
        anyhow::ensure!(rows.len() <= all.len(), "attention over {} blocks, of at most {}", rows.len(), all.len());
        all[..rows.len()].copy_from_slice(rows);
        Ok(Self(all))
    }
}
