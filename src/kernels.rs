//! 検出モデルで時間のかかる並べ替えと正規化を、MacのGPUでまとめて行う。汎用の命令より何倍も速い。
//!
//! 受け取るのは半精度で、値が続けて並んだ表だけ。1行の長さは4の倍数。
use std::collections::HashMap;
use std::sync::Mutex;

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Tensor, bail};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::MTLSize;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// 番号の順に行を集める。表にない番号の行は0にする
kernel void rows(device const half4 *x [[buffer(0)]], device const uint *index [[buffer(1)]], device half4 *out [[buffer(2)]],
                 constant uint &count [[buffer(3)]], constant uint &width [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    uint row = index[at.y];
    out[at.y * width + at.x] = row < count ? x[row * width + at.x] : half4(0);
}

// (頭, 行, 幅) を (行, 頭×幅) に並べ替える
kernel void heads(device const half4 *x [[buffer(0)]], device half4 *out [[buffer(1)]],
                  constant uint &count [[buffer(2)]], constant uint &width [[buffer(3)]],
                  uint3 at [[thread_position_in_grid]], uint3 size [[threads_per_grid]]) {
    out[(at.y * size.z + at.z) * width + at.x] = x[(at.z * count + at.y) * width + at.x];
}

// 行ごとに平均0、ばらつき1にそろえてから、倍率を掛けて偏りを足す
kernel void norm(device const half4 *x [[buffer(0)]], device const half4 *scale [[buffer(1)]], device const half4 *shift [[buffer(2)]],
                 device half4 *out [[buffer(3)]], constant uint &width [[buffer(4)]], constant float &eps [[buffer(5)]],
                 uint row [[thread_position_in_grid]]) {
    device const half4 *from = x + row * width;
    device half4 *to = out + row * width;
    float4 sum = 0;
    for (uint i = 0; i < width; i++) sum += float4(from[i]);
    float all = width * 4, mean = (sum.x + sum.y + sum.z + sum.w) / all;
    float spread = 0;
    for (uint i = 0; i < width; i++) { float4 d = float4(from[i]) - mean; spread += dot(d, d); }
    float k = 1 / sqrt(spread / all + eps);
    for (uint i = 0; i < width; i++) to[i] = half4((float4(from[i]) - mean) * k * float4(scale[i]) + float4(shift[i]));
}
"#;

static READY: Mutex<Option<HashMap<&str, ComputePipeline>>> = Mutex::new(None);

enum Value {
    Count(u32),
    Share(f32),
}

/// inputs, 出力, values の順に渡して、grid の数だけ動かす
fn run(name: &'static str, inputs: &[(&MetalStorage, &Layout)], values: &[Value], grid: [usize; 3], shape: Shape) -> Result<(MetalStorage, Shape)> {
    let device = inputs[0].0.device().clone();
    let pipeline = {
        let mut ready = READY.lock().unwrap_or_else(|e| e.into_inner());
        if ready.is_none() {
            let library = device.device().new_library_with_source(SOURCE, None).map_err(candle_core::Error::wrap)?;
            let mut all = HashMap::new();
            for n in ["rows", "heads", "norm"] {
                let f = library.get_function(n, None).map_err(candle_core::Error::wrap)?;
                all.insert(n, device.device().new_compute_pipeline_state_with_function(&f).map_err(candle_core::Error::wrap)?);
            }
            *ready = Some(all);
        }
        ready.as_ref().unwrap()[name].clone()
    };
    let out = device.new_buffer_builder().with_size_for(shape.elem_count(), DType::F16).with_label(name).build()?;
    {
        let encoder = device.command_encoder()?;
        encoder.set_compute_pipeline_state(&pipeline);
        let e = encoder.as_ref();
        for (n, (s, l)) in inputs.iter().enumerate() {
            if !l.is_contiguous() {
                bail!("{name}: 続けて並んでいない表は扱えません");
            }
            e.set_input_buffer(n, Some(s.buffer()), l.start_offset() * s.dtype().size_in_bytes());
        }
        e.set_output_buffer(inputs.len(), Some(&out), 0);
        for (n, v) in values.iter().enumerate() {
            match v {
                Value::Count(v) => e.set_bytes(inputs.len() + 1 + n, v),
                Value::Share(v) => e.set_bytes(inputs.len() + 1 + n, v),
            }
        }
        let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
        let near = pipeline.max_total_threads_per_threadgroup().min(256);
        let wide = grid[0].min(near);
        e.dispatch_threads(size(grid), size([wide, grid[1].min(near / wide), 1]));
    }
    let count = shape.elem_count();
    Ok((MetalStorage::new(out, device, count, DType::F16), shape))
}

fn check(x: &Tensor) -> Result<usize> {
    let width = x.dim(candle_core::D::Minus1)?;
    if x.dtype() != DType::F16 || !width.is_multiple_of(4) {
        bail!("半精度で、1行が4の倍数の表だけを扱えます: {:?} {:?}", x.dtype(), x.shape());
    }
    Ok(width / 4)
}

macro_rules! gpu_only {
    ($name:literal, $($s:ident $l:ident),+) => {
        fn name(&self) -> &'static str {
            $name
        }
        fn cpu_fwd(&self, $($s: &CpuStorage, $l: &Layout),+) -> Result<(CpuStorage, Shape)> {
            bail!("{} はGPU専用です", $name)
        }
    };
}

struct Rows(usize);
struct Heads(usize);
struct Norm(usize, f32);

impl CustomOp2 for Rows {
    gpu_only!("rows", _a _b, _c _d);
    fn metal_fwd(&self, x: &MetalStorage, l: &Layout, n: &MetalStorage, m: &Layout) -> Result<(MetalStorage, Shape)> {
        let (from, to) = (l.shape().dims2()?, m.shape().dims1()?);
        run("rows", &[(x, l), (n, m)], &[Value::Count(from.0 as u32), Value::Count(self.0 as u32)], [self.0, to, 1], (to, from.1).into())
    }
}

impl CustomOp1 for Heads {
    gpu_only!("heads", _a _b);
    fn metal_fwd(&self, x: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        let (h, n, d) = l.shape().dims3()?;
        run("heads", &[(x, l)], &[Value::Count(n as u32), Value::Count(self.0 as u32)], [self.0, n, h], (n, h * d).into())
    }
}

impl CustomOp3 for Norm {
    gpu_only!("norm", _a _b, _c _d, _e _f);
    fn metal_fwd(&self, x: &MetalStorage, l: &Layout, k: &MetalStorage, m: &Layout, b: &MetalStorage, o: &Layout) -> Result<(MetalStorage, Shape)> {
        let rows = l.shape().elem_count() / self.0 / 4;
        run("norm", &[(x, l), (k, m), (b, o)], &[Value::Count(self.0 as u32), Value::Share(self.1)], [rows, 1, 1], l.shape().clone())
    }
}

/// x: (元の行, 幅)、index: 集める行の番号。表にない番号は0の行になる
pub fn rows(x: &Tensor, index: &Tensor) -> Result<Tensor> {
    x.apply_op2_no_bwd(index, &Rows(check(x)?))
}

/// (頭, 行, 幅) → (行, 頭×幅)
pub fn heads(x: &Tensor) -> Result<Tensor> {
    x.apply_op1_no_bwd(&Heads(check(x)?))
}

pub fn norm(x: &Tensor, scale: &Tensor, shift: &Tensor, eps: f64) -> Result<Tensor> {
    x.apply_op3_no_bwd(scale, shift, &Norm(check(x)?, eps as f32))
}
