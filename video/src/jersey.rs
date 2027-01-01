//! 背番号の読み取り。合成画像だけで学習した小さなモデルを使う。
use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::ops::softmax_last_dim;

use crate::picture::Picture;

pub const SIZE: usize = 80; // 入力画像の一辺(px)
pub const NONE: usize = 100; // 読めない。0〜99は番号そのもの
pub const SURE: f32 = 0.7; // 番号を読めたとみなす確率
const WORN: f64 = 0.15; // 読めた画像がこの割合より少なければ、番号のない映像とみなす
const SINGLE: f32 = 3.0; // 学習には2桁の番号が約3倍多いので、その分だけ1桁を重くする
pub const STRIDES: [usize; 8] = [1, 2, 1, 2, 1, 2, 1, 2]; // 畳み込みの歩幅
const BATCH: usize = 256;
const MOST: usize = 2048; // 正規化を合わせるのに使う枚数の上限

/// 人の箱から番号のある胴体を切り出す。腕を広げた人は中央だけを使う。
fn torso(image: &[u8], width: usize, height: usize, [x1, y1, x2, y2]: [f64; 4]) -> Picture {
    let (h, cx) = (y2 - y1, (x1 + x2) / 2.0);
    let half = ((x2 - x1) / 2.0).min(0.22 * h);
    let edge = |v: f64, most: usize| (v.max(0.0) as usize).min(most);
    let (left, right) = (edge(cx - half, width), edge(cx + half, width));
    let (top, bottom) = (edge(y1 + 0.13 * h, height), edge(y1 + 0.5 * h, height));
    if right < left + 12 || bottom < top + 12 {
        return Picture::black(SIZE, SIZE);
    }
    fit(&Picture::crop(image, width, left, top, right - left, bottom - top))
}

/// 縦横比を保って正方形に収める。
pub fn fit(crop: &Picture) -> Picture {
    let k = SIZE as f64 / crop.w.max(crop.h) as f64;
    let side = |n: usize| ((n as f64 * k).round_ties_even() as usize).max(1);
    let (w, h) = (side(crop.w), side(crop.h));
    let small = if k < 1.0 { crop.shrink(w, h) } else { crop.grow(w, h) };
    let mut out = Picture::black(SIZE, SIZE);
    let (x, y) = ((SIZE - w) / 2, (SIZE - h) / 2);
    for (n, line) in small.data.chunks_exact(w * 3).enumerate() {
        let at = ((y + n) * SIZE + x) * 3;
        out.data[at..at + w * 3].copy_from_slice(line);
    }
    out
}

/// 畳み込みと正規化。正規化の平均と分散は、読む映像に合わせて置き換える。
struct Layer {
    kernel: Tensor,
    stride: usize,
    gain: Tensor,
    shift: Tensor,
    mean: Tensor,
    var: Tensor,
}

impl Layer {
    /// 正規化を畳み込みに含める。画像ごとに正規化を計算するより、ずっと速い。
    fn joined(&self, mean: &Tensor, var: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let scale = (&self.gain / (var + 1e-5)?.sqrt()?)?;
        let kernel = self.kernel.broadcast_mul(&scale.reshape(((), 1, 1, 1))?)?;
        Ok((kernel, (&self.shift - (mean * scale)?)?))
    }

    fn forward(&self, x: &Tensor, (kernel, shift): &(Tensor, Tensor)) -> candle_core::Result<Tensor> {
        let x = x.conv2d(kernel, 1, self.stride, 1, 1)?;
        // GPUでは、足す値を先に全画素へ広げておく方が速い
        (&x + shift.reshape((1, (), 1, 1))?.broadcast_as(x.shape())?.contiguous()?)?.relu()
    }
}

/// モデルの出力(桁数(なし・1・2)、十の位、一の位)を、画像ごとの [0〜99の確率, 読めない確率] にする。
pub fn chances(out: &Tensor) -> Result<Vec<Vec<f32>>> {
    let part = |from, len| -> Result<Vec<Vec<f32>>> { Ok(softmax_last_dim(&out.narrow(1, from, len)?.contiguous()?)?.to_vec2()?) };
    let (count, tens, units) = (part(0, 3)?, part(3, 10)?, part(13, 10)?);
    Ok(count.iter().zip(&tens).zip(&units).map(|((count, tens), units)| {
        // 1桁は、十の位が0の所に入れる。00〜09は使わない
        let two = (0..NONE).map(|n| if n < 10 { count[1] * units[n] } else { count[2] * tens[n / 10] * units[n % 10] });
        two.chain([count[0]]).collect()
    }).collect())
}

struct Network {
    layers: Vec<Layer>,
    dense: [(Tensor, Tensor); 2],
    device: Device,
}

impl Network {
    fn load(weights: &[u8], device: &Device) -> Result<Self> {
        let file = candle_core::safetensors::load_buffer(weights, device).context("背番号の重みを読めません")?;
        let get = |name: String| -> Result<Tensor> {
            let found = file.get(&name).with_context(|| format!("重みに {name} がありません"))?;
            Ok(found.to_dtype(DType::F32)?)
        };
        let layers = STRIDES.into_iter().enumerate().map(|(n, stride)| {
            let (conv, norm) = (3 * n, 3 * n + 1);
            Ok(Layer {
                kernel: get(format!("{conv}.weight"))?,
                stride,
                gain: get(format!("{norm}.weight"))?,
                shift: get(format!("{norm}.bias"))?,
                mean: get(format!("{norm}.running_mean"))?,
                var: get(format!("{norm}.running_var"))?,
            })
        });
        let dense = |n: usize| -> Result<(Tensor, Tensor)> { Ok((get(format!("{n}.weight"))?.t()?, get(format!("{n}.bias"))?)) };
        Ok(Self { layers: layers.collect::<Result<_>>()?, dense: [dense(26)?, dense(28)?], device: device.clone() })
    }

    fn images(&self, files: &[&Vec<u8>]) -> Result<Tensor> {
        let mut data = Vec::with_capacity(files.len() * SIZE * SIZE * 3);
        for file in files {
            data.extend(Picture::from_jpeg(file)?.data.iter().map(|&v| v as f32 / 255.0 - 0.5));
        }
        Ok(Tensor::from_vec(data, (files.len(), SIZE, SIZE, 3), &self.device)?.permute((0, 3, 1, 2))?.contiguous()?)
    }

    /// [0〜99の確率, 読めない確率] を画像ごとに
    fn read(&self, files: &[&Vec<u8>]) -> Result<Vec<Vec<f32>>> {
        let mut x = self.images(files)?;
        for l in &self.layers {
            x = l.forward(&x, &l.joined(&l.mean, &l.var)?)?;
        }
        let [(a, b), (c, d)] = &self.dense;
        let x = x.flatten_from(1)?.matmul(a)?.broadcast_add(b)?.relu()?.matmul(c)?.broadcast_add(d)?;
        let mut out = chances(&x)?;
        for row in &mut out {
            row[..10].iter_mut().for_each(|v| *v *= SINGLE);
            let sum: f32 = row.iter().sum();
            row.iter_mut().for_each(|v| *v /= sum);
        }
        Ok(out)
    }

    /// 正規化に使う平均と分散を、この映像のものに置き換える。
    ///
    /// 合成画像と実際の映像では画質が違い、そのままではほとんど読めない。正解は要らない。
    fn adapt(&mut self, batches: &[Vec<&Vec<u8>>]) -> Result<()> {
        let mut sums: Vec<Option<(Tensor, Tensor)>> = vec![None; self.layers.len()];
        for files in batches {
            let mut x = self.images(files)?;
            for (l, sum) in self.layers.iter().zip(&mut sums) {
                let raw = x.conv2d(&l.kernel, 1, l.stride, 1, 1)?;
                let flat = raw.transpose(0, 1)?.flatten_from(1)?;
                let n = flat.dim(1)? as f64;
                let mean = flat.mean_keepdim(D::Minus1)?;
                let var = flat.broadcast_sub(&mean)?.sqr()?.mean(D::Minus1)?;
                let mean = mean.squeeze(1)?;
                x = l.forward(&x, &l.joined(&mean, &var)?)?;
                let var = (var * (n / (n - 1.0)))?;
                *sum = Some(match sum.take() {
                    Some((m, v)) => ((m + mean)?, (v + var)?),
                    None => (mean, var),
                });
            }
        }
        for (l, sum) in self.layers.iter_mut().zip(sums) {
            if let Some((mean, var)) = sum {
                (l.mean, l.var) = ((mean / batches.len() as f64)?, (var / batches.len() as f64)?);
            }
        }
        Ok(())
    }
}

/// 0..n を混ぜた並び。NumPyの default_rng(0).permutation(n) と同じ
fn shuffled(n: usize) -> Vec<usize> {
    let mut state: u128 = 35399562948360463058890781895381311971;
    let mut spare = None;
    let mut next = || -> u32 {
        if let Some(high) = spare.take() {
            return high;
        }
        state = state.wrapping_mul(0x2360ED051FC65DA44385DF649FCCF645).wrapping_add(87136372517582989555478159403783844777);
        let v = ((state >> 64) as u64 ^ state as u64).rotate_right((state >> 122) as u32);
        spare = Some((v >> 32) as u32);
        v as u32
    };
    let mut out: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let mask = (i + 1).next_power_of_two() - 1;
        let j = loop {
            let j = next() as usize & mask;
            if j <= i {
                break j;
            }
        };
        out.swap(i, j);
    }
    out
}

/// 番号のない服でも、しわを数字と読むことが1割弱ある。番号のある映像では3割ほど読めるので、少なすぎれば使わない。
fn plausible(mut read: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    let sure = read.iter().filter(|r| r[..NONE].iter().any(|&v| v >= SURE)).count();
    if (sure as f64) < WORN * read.len() as f64 {
        for r in &mut read {
            r.fill(0.0);
            r[NONE] = 1.0;
        }
    }
    read
}

/// 映像1本分の胴体画像を溜め、まとめて読む。
pub struct Reader {
    net: Network,
    kept: Vec<Vec<u8>>,
    done: Vec<Vec<f32>>,
    next: usize, // 次に正規化をやり直す枚数
}

impl Reader {
    /// weights は jersey.safetensors の中身
    pub fn new(weights: &[u8], device: &Device) -> Result<Self> {
        Ok(Self { net: Network::load(weights, device)?, kept: vec![], done: vec![], next: BATCH })
    }

    /// あとで読む人の箱を預け、その番号を返す。長い映像でもメモリーを使いすぎないよう圧縮しておく。
    pub fn add(&mut self, image: &[u8], width: usize, height: usize, person: [f64; 4]) -> Result<usize> {
        ensure!(image.len() == width * height * 3, "画像の大きさが合いません");
        self.kept.push(torso(image, width, height, person).jpeg(95)?);
        Ok(self.kept.len() - 1)
    }

    /// 預けた順の [番号の確率 x 100, 読めない確率]。撮影中に何度呼んでも、読むのは増えた分だけ。
    pub fn read(&mut self) -> Result<Vec<Vec<f32>>> {
        let n = self.kept.len();
        if n >= self.next {
            let chosen = shuffled(n);
            let batches: Vec<Vec<&Vec<u8>>> = chosen[..n.min(MOST)].as_chunks::<BATCH>().0.iter().map(|c| c.iter().map(|&i| &self.kept[i]).collect()).collect();
            self.net.adapt(&batches)?;
            self.done.clear();
            self.next = if n < MOST { (4 * self.next).max(2 * n) } else { usize::MAX }; // 2048枚で合わせたら、もう変えない
        }
        while self.done.len() < n {
            let files: Vec<&Vec<u8>> = self.kept[self.done.len()..].iter().take(BATCH).collect();
            let more = self.net.read(&files)?;
            self.done.extend(more);
        }
        Ok(plausible(self.done.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEIGHTS: &[u8] = include_bytes!("../../jersey.safetensors");

    #[test]
    fn order_is_the_same_as_numpy() {
        assert_eq!(shuffled(300)[..10], [36, 291, 128, 116, 266, 0, 107, 272, 210, 5]);
        assert_eq!(shuffled(5000)[..5], [2221, 1222, 227, 4662, 3029]);
    }

    #[test]
    fn torso_keeps_its_shape_and_survives_the_edges() {
        let image = vec![200u8; 100 * 100 * 3];
        let out = torso(&image, 100, 100, [20.0, 0.0, 60.0, 100.0]);
        assert_eq!((out.w, out.h), (SIZE, SIZE));
        assert_eq!(out.data[(40 * SIZE + 40) * 3], 200);
        assert_eq!(out.data[(2 * SIZE + 40) * 3], 0); // 横長なので上は余白
        let far = torso(&image, 100, 100, [95.0, 90.0, 140.0, 190.0]);
        assert!(far.data.iter().all(|&v| v == 0));
    }

    #[test]
    fn plain_shirts_are_not_read_as_numbers() {
        let mut reader = Reader::new(WEIGHTS, &Device::Cpu).unwrap();
        assert!(reader.read().unwrap().is_empty());
        let image = vec![90u8; 60 * 160 * 3];
        assert_eq!(reader.add(&image, 60, 160, [0.0, 0.0, 60.0, 160.0]).unwrap(), 0);
        let read = reader.read().unwrap();
        assert_eq!((read.len(), read[0].len()), (1, 101));
        assert_eq!(read[0][NONE], 1.0);
    }

    /// Python版で作った答え(samples/ref)と比べる。手元の映像が要るので、ふだんは動かさない。
    #[test]
    #[ignore]
    fn agrees_with_python() {
        compare(&Device::Cpu);
    }

    #[test]
    #[ignore]
    #[cfg(target_os = "macos")]
    fn agrees_with_python_on_the_gpu() {
        compare(&Device::new_metal(0).unwrap());
    }

    fn compare(device: &Device) {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../samples/ref");
        let file = std::fs::read(format!("{folder}/people.bin")).unwrap();
        let (wanted, answers) = (std::fs::read(format!("{folder}/torso.bin")).unwrap(), std::fs::read(format!("{folder}/read.bin")).unwrap());
        let mut reader = Reader::new(WEIGHTS, device).unwrap();
        let (mut at, mut n, mut off, mut most) = (0, 0, 0usize, 0);
        while at < file.len() {
            let int = |i: usize| u32::from_le_bytes(file[at + i * 4..at + i * 4 + 4].try_into().unwrap()) as usize;
            let (w, h) = (int(0), int(1));
            let person = std::array::from_fn(|i| f64::from_le_bytes(file[at + 8 + i * 8..at + 16 + i * 8].try_into().unwrap()));
            let image = &file[at + 40..at + 40 + w * h * 3];
            let got = torso(image, w, h, person);
            for (a, b) in got.data.iter().zip(&wanted[n * SIZE * SIZE * 3..]) {
                off += (a != b) as usize;
                most = most.max(a.abs_diff(*b));
            }
            reader.add(image, w, h, person).unwrap();
            (at, n) = (at + 40 + w * h * 3, n + 1);
        }
        println!("{n}人 胴体の違う画素 {off}/{} 最大の差 {most}", n * SIZE * SIZE * 3);
        let begun = std::time::Instant::now();
        let read = reader.read().unwrap();
        println!("{device:?} 読み取り {:?}", begun.elapsed());
        let best = |r: &[f32]| (0..=NONE).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
        let sure = |r: &[f32]| Some(best(r)).filter(|&b| b < NONE && r[b] >= SURE);
        let (mut differ, mut numbers, mut gap) = (0, 0, 0f32);
        for (r, want) in read.iter().zip(answers.as_chunks::<404>().0) {
            let want: Vec<f32> = want.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
            gap = r.iter().zip(&want).fold(gap, |g, (a, b)| g.max((a - b).abs()));
            numbers += sure(&want).is_some() as usize;
            if sure(r) != sure(&want) {
                differ += 1;
                println!("Python {:?} {:.3} / Rust {:?} {:.3}", sure(&want), want[best(&want)], sure(r), r[best(r)]);
            }
        }
        println!("読めた {numbers}/{n} 読みの違い {differ} 確率の最大の差 {gap:.4}");
        assert!(most <= 2 && off * 200 <= n * SIZE * SIZE * 3 && differ * 50 <= n);
    }
}
