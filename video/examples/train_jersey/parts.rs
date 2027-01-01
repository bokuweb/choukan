//! 学習に使う3つの計算。汎用の命令では1回ごとの並べ替えが遅いので、MacのGPUでは専用の命令で行う。
//!
//! 画像は (枚数 x 縦 x 横, 色) の、行が画素の表として扱う。
use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, CustomOp3, Layout, Result, Shape, Tensor, bail};
use rayon::prelude::*;

/// 3x3の窓を、縦横 size の画像の上で stride ずつ動かす
#[derive(Clone, Copy)]
pub struct Window {
    pub size: usize,
    pub stride: usize,
    pub colors: usize,
}

struct Unfold(Window);
struct Fold(Window);
struct Mix;

/// 画素ごとに、周りの9画素を横に並べる。外は0
pub fn unfold(x: &Tensor, w: Window) -> Result<Tensor> {
    x.apply_op1_no_bwd(&Unfold(w))
}

/// unfold の逆。9画素に配ったものを、元の画素へ集めて足す
pub fn fold(x: &Tensor, w: Window) -> Result<Tensor> {
    x.apply_op1_no_bwd(&Fold(w))
}

/// x * a + z * b + c。a, b, c は列ごとの値で、by は3行の表
pub fn mix(x: &Tensor, z: &Tensor, by: [&Tensor; 3]) -> Result<Tensor> {
    x.apply_op3_no_bwd(z, &Tensor::stack(&by, 0)?, &Mix)
}

impl Window {
    fn sizes(&self, l: &Layout, folded: bool) -> Result<(usize, usize)> {
        let (rows, columns) = l.shape().dims2()?;
        let (large, small) = (self.size * self.size, (self.size / self.stride).pow(2));
        if !l.is_contiguous() || !self.size.is_multiple_of(self.stride) || columns != if folded { self.colors } else { 9 * self.colors } {
            bail!("大きさが合いません: {:?}", l.shape());
        }
        Ok(if folded { (rows / large * small, 9 * self.colors) } else { (rows / small * large, self.colors) })
    }
}

fn slice<'a>(s: &'a CpuStorage, l: &Layout) -> Result<&'a [f32]> {
    Ok(&s.as_slice::<f32>()?[l.start_offset()..l.start_offset() + l.shape().elem_count()])
}

impl CustomOp1 for Unfold {
    fn name(&self) -> &'static str {
        "unfold"
    }

    fn cpu_fwd(&self, x: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let Window { size, stride, colors } = self.0;
        let (shape, x, small) = (self.0.sizes(l, true)?, slice(x, l)?, size / stride);
        let mut out = vec![0f32; shape.0 * shape.1];
        out.par_chunks_exact_mut(shape.1).enumerate().for_each(|(row, out)| {
            let (image, v, u) = (row / (small * small), row / small % small, row % small);
            for (k, out) in out.chunks_exact_mut(colors).enumerate() {
                let (y, x0) = ((v * stride + k / 3).wrapping_sub(1), (u * stride + k % 3).wrapping_sub(1));
                if y < size && x0 < size {
                    let at = ((image * size + y) * size + x0) * colors;
                    out.copy_from_slice(&x[at..at + colors]);
                }
            }
        });
        Ok((CpuStorage::F32(out), shape.into()))
    }

    #[cfg(target_os = "macos")]
    fn metal_fwd(&self, x: &candle_core::MetalStorage, l: &Layout) -> Result<(candle_core::MetalStorage, Shape)> {
        gpu::run("unfold", &[(x, l)], self.0, self.0.sizes(l, true)?)
    }
}

impl CustomOp1 for Fold {
    fn name(&self) -> &'static str {
        "fold"
    }

    fn cpu_fwd(&self, x: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let Window { size, stride, colors } = self.0;
        let (shape, x, small) = (self.0.sizes(l, false)?, slice(x, l)?, size / stride);
        let mut out = vec![0f32; shape.0 * shape.1];
        out.par_chunks_exact_mut(colors).enumerate().for_each(|(row, out)| {
            let (image, y, x0) = (row / (size * size), row / size % size, row % size);
            for k in 0..9 {
                let (v, u) = ((y + 1).wrapping_sub(k / 3), (x0 + 1).wrapping_sub(k % 3));
                if v < size && u < size && v.is_multiple_of(stride) && u.is_multiple_of(stride) {
                    let at = (((image * small + v / stride) * small + u / stride) * 9 + k) * colors;
                    out.iter_mut().zip(&x[at..]).for_each(|(o, v)| *o += v);
                }
            }
        });
        Ok((CpuStorage::F32(out), shape.into()))
    }

    #[cfg(target_os = "macos")]
    fn metal_fwd(&self, x: &candle_core::MetalStorage, l: &Layout) -> Result<(candle_core::MetalStorage, Shape)> {
        gpu::run("fold", &[(x, l)], self.0, self.0.sizes(l, false)?)
    }
}

impl CustomOp3 for Mix {
    fn name(&self) -> &'static str {
        "mix"
    }

    fn cpu_fwd(&self, x: &CpuStorage, l: &Layout, z: &CpuStorage, m: &Layout, by: &CpuStorage, n: &Layout) -> Result<(CpuStorage, Shape)> {
        let (x, z, by, c) = (slice(x, l)?, slice(z, m)?, slice(by, n)?, l.shape().dims2()?.1);
        let out: Vec<f32> = (0..x.len()).into_par_iter().map(|i| x[i] * by[i % c] + z[i] * by[c + i % c] + by[2 * c + i % c]).collect();
        Ok((CpuStorage::F32(out), l.shape().clone()))
    }

    #[cfg(target_os = "macos")]
    fn metal_fwd(&self, x: &candle_core::MetalStorage, l: &Layout, z: &candle_core::MetalStorage, m: &Layout, by: &candle_core::MetalStorage, n: &Layout) -> Result<(candle_core::MetalStorage, Shape)> {
        let shape = l.shape().dims2()?;
        gpu::run("mix", &[(x, l), (z, m), (by, n)], Window { size: 0, stride: 1, colors: shape.1 }, shape)
    }
}

#[cfg(target_os = "macos")]
mod gpu {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use candle_core::{DType, Error, MetalStorage};
    use candle_metal_kernels::metal::ComputePipeline;
    use objc2_metal::MTLSize;

    use super::*;

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// p = (画像の一辺, 歩幅, 色の数)
kernel void unfold(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant uint3 &p [[buffer(2)]],
                   uint2 at [[thread_position_in_grid]], uint2 all [[threads_per_grid]]) {
    uint size = p.x, small = p.x / p.y, row = at.y, k = at.x / p.z;
    uint y = row / small % small * p.y + k / 3 - 1, u = row % small * p.y + k % 3 - 1;
    out[row * all.x + at.x] = y < size && u < size ? x[((row / (small * small) * size + y) * size + u) * p.z + at.x % p.z] : 0;
}

kernel void fold(device const float *x [[buffer(0)]], device float *out [[buffer(1)]], constant uint3 &p [[buffer(2)]],
                 uint2 at [[thread_position_in_grid]]) {
    uint size = p.x, small = p.x / p.y, row = at.y, image = row / (size * size);
    float sum = 0;
    for (uint k = 0; k < 9; k++) {
        uint y = row / size % size + 1 - k / 3, u = row % size + 1 - k % 3;
        if (y < size && u < size && y % p.y == 0 && u % p.y == 0)
            sum += x[(((image * small + y / p.y) * small + u / p.y) * 9 + k) * p.z + at.x];
    }
    out[row * p.z + at.x] = sum;
}

kernel void mix(device const float *x [[buffer(0)]], device const float *z [[buffer(1)]], device const float *by [[buffer(2)]],
                device float *out [[buffer(3)]], constant uint3 &p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    uint n = at.y * p.z + at.x;
    out[n] = x[n] * by[at.x] + z[n] * by[p.z + at.x] + by[2 * p.z + at.x];
}
"#;

    static READY: Mutex<Option<HashMap<&str, ComputePipeline>>> = Mutex::new(None);

    pub fn run(name: &'static str, inputs: &[(&MetalStorage, &Layout)], w: Window, (rows, columns): (usize, usize)) -> Result<(MetalStorage, Shape)> {
        let device = inputs[0].0.device().clone();
        let pipeline = {
            let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
            if ready.is_none() {
                let library = device.device().new_library_with_source(SOURCE, None).map_err(Error::wrap)?;
                let make = |n| {
                    let f = library.get_function(n, None).map_err(Error::wrap)?;
                    Ok((n, device.device().new_compute_pipeline_state_with_function(&f).map_err(Error::wrap)?))
                };
                *ready = Some(["unfold", "fold", "mix"].into_iter().map(make).collect::<Result<_>>()?);
            }
            ready.as_ref().unwrap()[name].clone()
        };
        let out = device.new_buffer_builder().with_size_for(rows * columns, DType::F32).with_label(name).build()?;
        {
            let encoder = device.command_encoder()?;
            encoder.set_compute_pipeline_state(&pipeline);
            let e = encoder.as_ref();
            for (n, (s, l)) in inputs.iter().enumerate() {
                if !l.is_contiguous() || s.dtype() != DType::F32 {
                    bail!("{name}: 続けて並んだ32ビットの表だけを扱えます");
                }
                e.set_input_buffer(n, Some(s.buffer()), l.start_offset() * 4);
            }
            e.set_output_buffer(inputs.len(), Some(&out), 0);
            e.set_bytes(inputs.len() + 1, &[w.size as u32, w.stride as u32, w.colors as u32, 0]);
            let size = |width, height| MTLSize { width, height, depth: 1 };
            let wide = columns.min(64);
            e.dispatch_threads(size(columns, rows), size(wide, pipeline.max_total_threads_per_threadgroup().min(512) / wide));
        }
        Ok((MetalStorage::new(out, device, rows * columns, DType::F32), (rows, columns).into()))
    }
}
