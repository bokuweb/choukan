//! 人とボールを見つけるRF-DETR(nano)の推論。公開されている重みをそのまま読む。
//!
//! 画像を16px四方に切って特徴を求め(DINOv2)、300個の候補の箱を2回直して、種類ごとの確からしさを出す。
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{D, DType, Device, IndexOp, Module, Tensor, pickle::PthTensors};
use rayon::prelude::*;
use candle_nn::{Linear, ops::{silu, softmax_last_dim}};

use crate::analyze::Detect;
use crate::ball::Found;
use crate::geometry::Box4;
use crate::image::Image;
#[cfg(target_os = "macos")]
use crate::kernels;

const SIDE: usize = 768; // 既定の384では奥の選手が小さすぎるため上げる
const PATCH: usize = 16;
const GRID: usize = SIDE / PATCH;
const WINDOWS: usize = 2; // 縦横それぞれの分割数。多くの層は、分けた中だけで見比べる
const QUERIES: usize = 300;
const TOKENS: usize = GRID * GRID + WINDOWS * WINDOWS; // 画面を切った数と、分けた組ごとに1つずつ付くまとめ役

struct Weights {
    file: PthTensors,
    device: Device,
    dtype: DType,
}

impl Weights {
    fn raw(&self, name: &str) -> Result<Tensor> {
        self.file.get(name)?.with_context(|| format!("重みに {name} がありません"))
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        Ok(self.raw(name)?.to_device(&self.device)?.to_dtype(self.dtype)?)
    }

    fn linear(&self, name: &str) -> Result<Linear> {
        Ok(Linear::new(self.get(&format!("{name}.weight"))?, Some(self.get(&format!("{name}.bias"))?)))
    }

    fn norm(&self, name: &str, eps: f64) -> Result<LayerNorm> {
        Ok(LayerNorm { scale: self.get(&format!("{name}.weight"))?, shift: self.get(&format!("{name}.bias"))?, eps })
    }

    fn mlp(&self, name: &str, layers: usize) -> Result<Vec<Linear>> {
        (0..layers).map(|n| self.linear(&format!("{name}.layers.{n}"))).collect()
    }
}

/// 行ごとの正規化
struct LayerNorm {
    scale: Tensor,
    shift: Tensor,
    eps: f64,
}

impl LayerNorm {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        #[cfg(target_os = "macos")]
        if x.device().is_metal() {
            return kernels::norm(x, &self.scale, &self.shift, self.eps);
        }
        candle_nn::LayerNorm::new(self.scale.clone(), self.shift.clone(), self.eps).forward(x)
    }
}

/// 番号の順に行を集める。表の行数と同じ番号は、0の行を指す
fn rows(x: &Tensor, index: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(target_os = "macos")]
    if x.device().is_metal() {
        return kernels::rows(x, index);
    }
    Tensor::cat(&[x, &Tensor::zeros((1, x.dim(1)?), x.dtype(), x.device())?], 0)?.index_select(index, 0)
}

/// (頭, 行, 幅) → (行, 頭×幅)
fn joined(x: &Tensor) -> candle_core::Result<Tensor> {
    #[cfg(target_os = "macos")]
    if x.device().is_metal() {
        return kernels::heads(x);
    }
    x.transpose(0, 1)?.flatten_from(1)
}

fn mlp(layers: &[Linear], x: &Tensor) -> candle_core::Result<Tensor> {
    let (last, rest) = layers.split_last().unwrap();
    last.forward(&rest.iter().try_fold(x.clone(), |x, l| l.forward(&x)?.relu())?)
}

/// 全員が互いを見比べる注意機構。q, k, v: (組, 長さ, 次元)
///
/// 頭(ヘッド)ごとにまとまった並びで計算し、最後に横へつなぐ。
fn attend(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> candle_core::Result<Tensor> {
    let (b, n, c) = q.dims3()?;
    let d = c / heads;
    let split = |x: &Tensor| x.reshape((b, (), heads, d))?.permute((2, 0, 1, 3));
    let (q, k, v) = (split(q)?, split(k)?, split(v)?);
    let scale = (d as f64).powf(-0.5);
    let out = if q.device().is_metal() {
        candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.0)?
    } else {
        let w = (q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        softmax_last_dim(&w)?.matmul(&v.contiguous()?)?
    };
    joined(&out.reshape((heads, b * n, d))?)?.reshape((b, n, c))
}

/// 決まった行数を受け取る全結合。偏りを先に全行へ広げておくと、GPUで足すのが何倍も速い
struct Dense {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Dense {
    /// weight: (出, 入)、bias: (出)
    fn new(weight: &Tensor, bias: Option<&Tensor>, rows: usize) -> Result<Self> {
        let bias = bias.map(|b| b.unsqueeze(0)?.repeat((rows, 1))).transpose()?;
        Ok(Dense { weight: weight.t()?.contiguous()?, bias })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = x.matmul(&self.weight)?;
        match &self.bias {
            Some(b) => y + b,
            None => Ok(y),
        }
    }
}

/// 特徴を求める1層。(TOKENS, 384) を受け取って同じ形を返す
struct Block {
    norm1: LayerNorm,
    query: Dense,
    key: Dense,
    value: Dense,
    out: Dense,
    norm2: LayerNorm,
    fc1: Dense,
    fc2: Dense,
}

impl Block {
    fn load(w: &Weights, n: usize) -> Result<Self> {
        let at = |s: &str| format!("backbone.0.encoder.encoder.encoder.layer.{n}.{s}");
        // 誤差を増やさないよう、まとめる計算は通常の精度で済ませてから変換する
        let get = |s: &str| -> Result<Tensor> { Ok(w.raw(&at(s))?.to_dtype(DType::F32)?) };
        let on = |t: Tensor| -> Result<Tensor> { Ok(t.to_device(&w.device)?.to_dtype(w.dtype)?) };
        let plain = |s: &str| Dense::new(&w.get(&at(&format!("{s}.weight")))?, Some(&w.get(&at(&format!("{s}.bias")))?), TOKENS);
        // 出力に掛ける倍率は、先に重みへ掛けておく
        let scaled = |s: &str, scale: &str, more: Option<Tensor>| -> Result<Dense> {
            let (weight, mut bias, k) = (get(&format!("{s}.weight"))?, get(&format!("{s}.bias"))?, get(scale)?);
            if let Some(m) = more {
                bias = (bias + weight.matmul(&m.unsqueeze(1)?)?.squeeze(1)?)?;
            }
            Dense::new(&on(weight.broadcast_mul(&k.unsqueeze(1)?)?)?, Some(&on((bias * k)?)?), TOKENS)
        };
        // 見比べた重みは合計1なので、keyの偏りは結果に効かず、valueの偏りは out の偏りにまとめられる
        let (key, value) = (w.get(&at("attention.attention.key.weight"))?, w.get(&at("attention.attention.value.weight"))?);
        Ok(Block {
            norm1: w.norm(&at("norm1"), 1e-6)?, norm2: w.norm(&at("norm2"), 1e-6)?,
            query: plain("attention.attention.query")?, key: Dense::new(&key, None, TOKENS)?, value: Dense::new(&value, None, TOKENS)?,
            out: scaled("attention.output.dense", "layer_scale1.lambda1", Some(get("attention.attention.value.bias")?))?,
            fc1: plain("mlp.fc1")?, fc2: scaled("mlp.fc2", "layer_scale2.lambda1", None)?,
        })
    }

    fn forward(&self, x: &Tensor, whole: bool) -> candle_core::Result<Tensor> {
        let (n, c) = x.dims2()?;
        let parts = if whole { 1 } else { WINDOWS * WINDOWS };
        let y = self.norm1.forward(x)?;
        let split = |d: &Dense| d.forward(&y)?.reshape((parts, n / parts, c));
        let y = attend(&split(&self.query)?, &split(&self.key)?, &split(&self.value)?, 6)?.reshape((n, c))?;
        let x = (x + self.out.forward(&y)?)?;
        let y = self.fc2.forward(&self.fc1.forward(&self.norm2.forward(&x)?)?.gelu_erf()?)?;
        x + y
    }
}

/// 畳み込みと正規化。(場所, 次元) の表のまま、まわりの画素を横に並べて掛け算1回で済ませる
struct Conv {
    weight: Dense,
    norm: LayerNorm,
    around: Option<Tensor>, // 3×3のときの、それぞれの場所のまわり9か所の番号
}

impl Conv {
    fn load(w: &Weights, name: &str) -> Result<Self> {
        let weight = w.get(&format!("{name}.conv.weight"))?;
        let (to, from, side, _) = weight.dims4()?;
        let weight = weight.permute((0, 2, 3, 1))?.reshape((to, side * side * from))?;
        let around = (side == 3).then(|| {
            let g = GRID as i32;
            // 画面の外は、表にない番号にして0とみなす
            let all: Vec<u32> = (0..g * g).flat_map(|n| (-1..2).flat_map(move |dy| (-1..2).map(move |dx| {
                let (y, x) = (n / g + dy, n % g + dx);
                if (0..g).contains(&y) && (0..g).contains(&x) { (y * g + x) as u32 } else { (g * g) as u32 }
            }))).collect();
            Tensor::from_vec(all, GRID * GRID * 9, &w.device)
        }).transpose()?;
        Ok(Conv { weight: Dense::new(&weight, None, 0)?, norm: w.norm(&format!("{name}.bn"), 1e-6)?, around })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = match &self.around {
            Some(n) => {
                let c = x.dim(1)?;
                self.weight.forward(&rows(x, n)?.reshape((GRID * GRID, 9 * c))?)?
            }
            None => self.weight.forward(x)?,
        };
        silu(&self.norm.forward(&y)?)
    }
}

struct Decoder {
    weights: [Linear; 3],
    out: Linear,
    norms: [LayerNorm; 3],
    offsets: Linear,
    shares: Linear,
    value: Linear,
    cross: Linear,
    linear1: Linear,
    linear2: Linear,
}

impl Decoder {
    const HEADS: usize = 16;
    const POINTS: usize = 2;

    fn load(w: &Weights, n: usize) -> Result<Self> {
        let at = |s: &str| format!("transformer.decoder.layers.{n}.{s}");
        let (all, bias) = (w.get(&at("self_attn.in_proj_weight"))?, w.get(&at("self_attn.in_proj_bias"))?);
        let part = |n: usize| -> Result<Linear> { Ok(Linear::new(all.narrow(0, n * 256, 256)?, Some(bias.narrow(0, n * 256, 256)?))) };
        let norm = |n: usize| w.norm(&at(&format!("norm{n}")), 1e-5);
        Ok(Decoder {
            weights: [part(0)?, part(1)?, part(2)?], out: w.linear(&at("self_attn.out_proj"))?, norms: [norm(1)?, norm(2)?, norm(3)?],
            offsets: w.linear(&at("cross_attn.sampling_offsets"))?, shares: w.linear(&at("cross_attn.attention_weights"))?,
            value: w.linear(&at("cross_attn.value_proj"))?, cross: w.linear(&at("cross_attn.output_proj"))?,
            linear1: w.linear(&at("linear1"))?, linear2: w.linear(&at("linear2"))?,
        })
    }

    /// x: 候補 (1, 300, 256)、place: 候補の箱 (300, 4)
    fn forward(&self, x: &Tensor, pos: &Tensor, place: &Tensor, memory: &Tensor) -> candle_core::Result<Tensor> {
        let q = (x + pos)?;
        let [a, b, c] = &self.weights;
        let y = attend(&a.forward(&q)?, &b.forward(&q)?, &c.forward(x)?, 8)?;
        let x = self.norms[0].forward(&(x + self.out.forward(&y)?)?)?;
        let x = self.norms[1].forward(&(&x + self.sample(&(&x + pos)?, place, memory)?)?)?;
        let y = self.linear2.forward(&self.linear1.forward(&x)?.relu()?)?;
        self.norms[2].forward(&(x + y)?)
    }

    /// 候補の箱のまわりの数点だけから、特徴を拾う
    fn sample(&self, q: &Tensor, place: &Tensor, memory: &Tensor) -> candle_core::Result<Tensor> {
        let (h, p, dtype) = (Self::HEADS, Self::POINTS, q.dtype());
        let value = self.value.forward(memory)?.reshape((GRID * GRID, h, ()))?.transpose(0, 1)?.contiguous()?;
        let dim = value.dim(2)?;
        let value = value.reshape((h * GRID * GRID, dim))?;
        let share = softmax_last_dim(&self.shares.forward(q)?.reshape((QUERIES, h, p))?)?;
        let offsets = self.offsets.forward(q)?.to_dtype(DType::F32)?.reshape((QUERIES, h * p, 2))?;
        let place = place.unsqueeze(1)?;
        let at = place.narrow(2, 0, 2)?.broadcast_add(&(offsets.broadcast_mul(&place.narrow(2, 2, 2)?)? * (0.5 / p as f64))?)?;
        let at = ((at * GRID as f64)? - 0.5)?;
        let low = at.floor()?;
        let rest = (&at - &low)?;
        // それぞれの頭が、自分の分の特徴を見る
        let base = Tensor::arange(0u32, h as u32, q.device())?.to_dtype(DType::F32)?.reshape((1, h, 1))?.broadcast_as((QUERIES, h, p))?.reshape((QUERIES, h * p))?;
        let mut out: Option<Tensor> = None;
        for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let part = |n: usize, d: f64| -> candle_core::Result<(Tensor, Tensor)> {
                let (at, r) = ((low.i((.., .., n))? + d)?, rest.i((.., .., n))?);
                let w = if d == 0.0 { (1.0 - r)? } else { r };
                let inside = (at.ge(0.0)?.to_dtype(DType::F32)? * at.lt(GRID as f64)?.to_dtype(DType::F32)?)?;
                Ok((at.clamp(0.0, (GRID - 1) as f64)?, (w * inside)?))
            };
            let ((x, wx), (y, wy)) = (part(0, dx)?, part(1, dy)?);
            let index = (((&base * GRID as f64)? + y)? * GRID as f64)?.add(&x)?.to_dtype(DType::U32)?.flatten_all()?;
            let w = (wx * wy)?.reshape((QUERIES, h, p, 1))?.to_dtype(dtype)?;
            let v = rows(&value, &index)?.reshape((QUERIES, h, p, dim))?.broadcast_mul(&w)?;
            out = Some(match out { Some(o) => (o + v)?, None => v });
        }
        let mixed = out.unwrap().broadcast_mul(&share.unsqueeze(3)?)?.sum(2)?;
        self.cross.forward(&mixed.reshape((1, QUERIES, h * dim))?)
    }
}

pub struct Detr {
    patch: Dense,
    class: Tensor, // 位置の印を足したまとめ役 (1, 384)
    place_of: Tensor, // 切った場所ごとの位置の印。組ごとの順
    order: Tensor, // 組ごとの順から、画面の順に戻す番号
    blocks: Vec<Block>,
    norm: LayerNorm,
    mix: Vec<Conv>,
    mixed: LayerNorm,
    encode: (Linear, LayerNorm, Linear, Vec<Linear>),
    query: (Tensor, Tensor),
    place: Vec<Linear>,
    decoders: Vec<Decoder>,
    last: LayerNorm,
    classes: Linear,
    boxes: Vec<Linear>,
    device: Device,
    dtype: DType,
}

impl Detect for Detr {
    fn find(&mut self, image: &Image) -> Result<(Vec<Box4>, Vec<Found>)> {
        let (w, h) = (image.width as f32, image.height as f32);
        let (mut people, mut balls) = (vec![], vec![]);
        // ボールは弱い候補も残し、時間のつながりで選ぶ (ball.rs)
        for ([x1, y1, x2, y2], score, kind) in self.run(Detr::input(&image.data, image.width, image.height), 0.05)? {
            let b = [x1 * w, y1 * h, x2 * w, y2 * h].map(f64::from);
            match kind {
                1 if score >= 0.3 => people.push(b),
                37 => balls.push([b[0], b[1], b[2], b[3], score as f64]),
                _ => {}
            }
        }
        Ok((people, balls))
    }

    fn close(&self) -> bool {
        true
    }
}

/// 見つけたもの: 箱(0〜1)、確からしさ、COCOの種類の番号
pub type Hit = ([f32; 4], f32, usize);

/// 箱を、基になる箱からのずれで直す
fn refine(delta: &Tensor, base: &Tensor) -> candle_core::Result<Tensor> {
    let size = base.narrow(1, 2, 2)?;
    let center = ((delta.narrow(1, 0, 2)? * &size)? + base.narrow(1, 0, 2)?)?;
    Tensor::cat(&[center, (delta.narrow(1, 2, 2)?.exp()? * size)?], 1)
}

/// 切った画像を、分けた組ごとにまとめた順
fn windows() -> Vec<usize> {
    let half = GRID / WINDOWS;
    (0..GRID * GRID).map(|n| {
        let (part, n) = (n / (half * half), n % (half * half));
        (part / WINDOWS * half + n / half) * GRID + part % WINDOWS * half + n % half
    }).collect()
}

/// 学習時の24×24の位置の印を、48×48に滑らかに広げる
fn widen(t: &Tensor) -> Result<Tensor> {
    let from = ((t.dim(1)? - 1) as f64).sqrt() as usize;
    let old = t.i((0, 1..))?.to_dtype(DType::F32)?;
    // 3次の補間。a = -0.5
    let cubic = |x: f64| {
        let x = x.abs();
        if x < 1.0 { (1.5 * x - 2.5) * x * x + 1.0 } else if x < 2.0 { ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 } else { 0.0 }
    };
    let mut one = vec![0f32; GRID * from];
    for i in 0..GRID {
        let c = (i as f64 + 0.5) * from as f64 / GRID as f64 - 0.5;
        let w: Vec<f64> = (0..from).map(|j| cubic(j as f64 - c)).collect();
        let sum: f64 = w.iter().sum();
        (0..from).for_each(|j| one[i * from + j] = (w[j] / sum) as f32);
    }
    let one = Tensor::from_vec(one, (GRID, from), t.device())?;
    let dim = old.dim(1)?;
    let rows = one.matmul(&old.reshape((from, from * dim))?)?.reshape((GRID, from, dim))?;
    let all = one.broadcast_left(GRID)?.matmul(&rows)?.reshape((1, GRID * GRID, dim))?;
    Ok(Tensor::cat(&[t.i((.., ..1))?.to_dtype(DType::F32)?, all], 1)?)
}

impl Detr {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        // GPUでは半精度にする。見つかるものはほぼ変わらず速い
        let dtype = if device.is_metal() || device.is_cuda() { DType::F16 } else { DType::F32 };
        let file = PthTensors::new(path, Some("model")).with_context(|| format!("検出モデルの重みを読めません: {}", path.display()))?;
        let w = Weights { file, device: device.clone(), dtype };
        let on = |t: Tensor| -> Result<Tensor> { Ok(t.to_device(device)?.to_dtype(dtype)?) };
        let (e, p) = ("backbone.0.encoder.encoder", "backbone.0.projector.stages.0");
        let patch = w.get(&format!("{e}.embeddings.patch_embeddings.projection.weight"))?.flatten_from(1)?;
        let position = widen(&w.raw(&format!("{e}.embeddings.position_embeddings"))?)?.i(0)?;
        let windows = windows();
        let index = Tensor::new(windows.iter().map(|&n| n as u32 + 1).collect::<Vec<_>>(), &Device::Cpu)?;
        let mut order = vec![0u32; GRID * GRID];
        for (n, &at) in windows.iter().enumerate() {
            order[at] = (n + n / (GRID * GRID / WINDOWS / WINDOWS) + 1) as u32; // 組の先頭のまとめ役を飛ばす
        }
        let mut mix = vec![Conv::load(&w, &format!("{p}.0.cv1"))?, Conv::load(&w, &format!("{p}.0.cv2"))?];
        for n in 0..3 {
            mix.push(Conv::load(&w, &format!("{p}.0.m.{n}.cv1"))?);
            mix.push(Conv::load(&w, &format!("{p}.0.m.{n}.cv2"))?);
        }
        Ok(Detr {
            patch: Dense::new(&patch, Some(&w.get(&format!("{e}.embeddings.patch_embeddings.projection.bias"))?), GRID * GRID)?,
            class: on((w.raw(&format!("{e}.embeddings.cls_token"))?.to_dtype(DType::F32)?.i(0)? + position.i(..1)?)?)?,
            place_of: on(position.index_select(&index, 0)?)?, order: Tensor::new(order, device)?,
            blocks: (0..12).map(|n| Block::load(&w, n)).collect::<Result<_>>()?, norm: w.norm(&format!("{e}.layernorm"), 1e-6)?,
            mix, mixed: w.norm(&format!("{p}.1"), 1e-6)?,
            encode: (w.linear("transformer.enc_output.0")?, w.norm("transformer.enc_output_norm.0", 1e-5)?, w.linear("transformer.enc_out_class_embed.0")?, w.mlp("transformer.enc_out_bbox_embed.0", 3)?),
            // 学習では13組を使うが、推論では最初の1組だけ
            query: (w.raw("refpoint_embed.weight")?.i(..QUERIES)?.to_device(device)?.to_dtype(DType::F32)?, w.raw("query_feat.weight")?.i(..QUERIES)?.to_device(device)?.to_dtype(dtype)?.unsqueeze(0)?),
            place: w.mlp("transformer.decoder.ref_point_head", 2)?, decoders: vec![Decoder::load(&w, 0)?, Decoder::load(&w, 1)?],
            last: w.norm("transformer.decoder.norm", 1e-5)?, classes: w.linear("class_embed")?, boxes: w.mlp("bbox_embed", 3)?,
            device: device.clone(), dtype,
        })
    }

    /// 画像全体の特徴 (48×48, 256)。image: windows() の順に並べた、切った画像ごとの画素 (48×48, 3×16×16)
    fn features(&self, image: &Tensor) -> candle_core::Result<Tensor> {
        let (parts, size) = (WINDOWS * WINDOWS, GRID * GRID / WINDOWS / WINDOWS);
        let x = (self.patch.forward(image)? + &self.place_of)?;
        let rows = (0..parts).flat_map(|n| [Ok(self.class.clone()), x.narrow(0, n * size, size)]).collect::<candle_core::Result<Vec<_>>>()?;
        let mut x = Tensor::cat(&rows, 0)?;
        let mut maps = vec![];
        for (n, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, n > 0 && n % 3 == 0)?;
            if n % 3 == 2 {
                maps.push(self.norm.forward(&x)?);
            }
        }
        let y = self.mix[0].forward(&self::rows(&Tensor::cat(&maps, 1)?, &self.order)?)?;
        let mut parts = vec![y.narrow(1, 0, 128)?, y.narrow(1, 128, 128)?.contiguous()?];
        for pair in self.mix[2..].chunks(2) {
            parts.push(pair[1].forward(&pair[0].forward(&parts[parts.len() - 1])?)?);
        }
        self.mixed.forward(&self.mix[1].forward(&Tensor::cat(&parts, 1)?)?)
    }

    /// (種類ごとの値 (300, 91), 箱 (300, 4))
    fn decode(&self, features: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let memory = features.unsqueeze(0)?;
        let (line, norm, classes, boxes) = &self.encode;
        let found = norm.forward(&line.forward(&memory)?)?;
        let best = classes.forward(&found)?.max(D::Minus1)?.to_dtype(DType::F32)?.i(0)?.to_vec1::<f32>()?;
        let mut order: Vec<u32> = (0..best.len() as u32).collect();
        order.sort_by(|a, b| best[*b as usize].total_cmp(&best[*a as usize]));
        order.truncate(QUERIES);
        // 有望な場所から、0.05四方の箱を出発点にする
        let start: Vec<f32> = order.iter().flat_map(|&n| {
            let at = |v: usize| (v as f32 + 0.5) / GRID as f32;
            [at(n as usize % GRID), at(n as usize / GRID), 0.05, 0.05]
        }).collect();
        let start = Tensor::from_vec(start, (QUERIES, 4), &self.device)?;
        let index = Tensor::from_vec(order, QUERIES, &self.device)?;
        let delta = mlp(boxes, &found.index_select(&index, 1)?)?.i(0)?.to_dtype(DType::F32)?;
        let place = refine(&self.query.0, &refine(&delta, &start)?)?;
        let pos = mlp(&self.place, &self.waves(&place)?)?;
        let x = self.decoders.iter().try_fold(self.query.1.clone(), |x, d| d.forward(&x, &pos, &place, &memory))?;
        let x = self.last.forward(&x)?;
        let boxes = refine(&mlp(&self.boxes, &x)?.i(0)?.to_dtype(DType::F32)?, &place)?;
        Ok((self.classes.forward(&x)?.i(0)?.to_dtype(DType::F32)?, boxes))
    }

    /// 箱の位置を、周期の違う波で表す (1, 300, 512)
    fn waves(&self, place: &Tensor) -> candle_core::Result<Tensor> {
        let cycle: Vec<f32> = (0..64).map(|n| (2.0 * std::f64::consts::PI / 10000f64.powf(2.0 * n as f64 / 128.0)) as f32).collect();
        let cycle = Tensor::from_vec(cycle, (1, 64), &self.device)?;
        let parts = [1, 0, 2, 3].iter().map(|&n| {
            let v = place.narrow(1, n, 1)?.broadcast_mul(&cycle)?;
            Tensor::stack(&[v.sin()?, v.cos()?], 2)?.flatten_from(1)
        }).collect::<candle_core::Result<Vec<_>>>()?;
        Tensor::cat(&parts, 1)?.unsqueeze(0)?.to_dtype(self.dtype)
    }

    /// 画像を16px四方に切って、組ごとの順に並べる
    fn cut(&self, image: &[f32]) -> Result<Tensor> {
        let mut out = vec![0f32; image.len()];
        out.par_chunks_mut(3 * PATCH * PATCH).zip(windows()).for_each(|(out, n)| {
            for (row, out) in out.chunks_mut(PATCH).enumerate() {
                let (c, y, x) = (row / PATCH, n / GRID * PATCH + row % PATCH, n % GRID * PATCH);
                let at = (c * SIDE + y) * SIDE + x;
                out.copy_from_slice(&image[at..at + PATCH]);
            }
        });
        Ok(Tensor::from_vec(out, (GRID * GRID, 3 * PATCH * PATCH), &self.device)?.to_dtype(self.dtype)?)
    }

    /// 縮めた画像 (3×768×768, RGB, 正規化済み) から、least より確からしいものを返す
    pub fn run(&self, image: Vec<f32>, least: f32) -> Result<Vec<Hit>> {
        let (logits, boxes) = self.decode(&self.features(&self.cut(&image)?)?)?;
        let (logits, boxes) = (logits.to_vec2::<f32>()?, boxes.to_vec2::<f32>()?);
        let mut out = vec![];
        for (row, b) in logits.iter().zip(&boxes) {
            for (kind, v) in row.iter().enumerate() {
                let score = 1.0 / (1.0 + (-v).exp());
                if score > least {
                    out.push(([b[0] - b[2] / 2.0, b[1] - b[3] / 2.0, b[0] + b[2] / 2.0, b[1] + b[3] / 2.0].map(|v| v.clamp(0.0, 1.0)), score, kind));
                }
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.truncate(QUERIES);
        Ok(out)
    }

    /// BGRの画像を、モデルの入力の形にする。間の画素をならさず、近くの4画素だけから求める(学習時と同じ)
    pub fn input(bgr: &[u8], width: usize, height: usize) -> Vec<f32> {
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];
        let axis = |from: usize| -> Vec<(usize, usize, f32)> {
            (0..SIDE).map(|i| {
                let c = ((i as f32 + 0.5) * (from as f32 / SIDE as f32) - 0.5).max(0.0);
                let a = (c as usize).min(from - 1);
                (a, (a + 1).min(from - 1), c - a as f32)
            }).collect()
        };
        let (xs, ys) = (axis(width), axis(height));
        let mut out = vec![0f32; 3 * SIDE * SIDE];
        for (c, plane) in out.chunks_mut(SIDE * SIDE).enumerate() {
            plane.par_chunks_mut(SIDE).zip(&ys).for_each(|(row, &(y0, y1, wy))| {
                let at = |y: usize, x: usize| bgr[(y * width + x) * 3 + 2 - c] as f32;
                for (v, &(x0, x1, wx)) in row.iter_mut().zip(&xs) {
                    let top = at(y0, x0) * (1.0 - wx) + at(y0, x1) * wx;
                    let low = at(y1, x0) * (1.0 - wx) + at(y1, x1) * wx;
                    *v = ((top * (1.0 - wy) + low * wy) / 255.0 - MEAN[c]) / SPREAD[c];
                }
            });
        }
        out
    }

    /// 途中の値を照合用に返す: 特徴 (1, 256, 48, 48)、種類ごとの値、箱
    #[doc(hidden)]
    pub fn inspect(&self, image: &[f32]) -> Result<(Tensor, Tensor, Tensor)> {
        let f = self.features(&self.cut(image)?)?;
        let (l, b) = self.decode(&f)?;
        Ok((f.t()?.reshape((1, 256, GRID, GRID))?, l, b))
    }
}
