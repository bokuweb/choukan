//! 学習するモデル。層が1列に並ぶだけなので、前向きと逆向きの計算を直接書く。
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::ops;
use choukan_video::jersey::{SIZE, STRIDES};

use crate::parts::{Window, fold, mix, unfold};

const COLORS: [usize; 9] = [3, 24, 32, 48, 64, 64, 96, 96, 128];
const DECAY: f64 = 1e-2; // 重みを0へ引き戻す強さ

pub type Values = BTreeMap<String, Tensor>;

/// 名前は、初めにPyTorchで作った重みと同じ
pub struct Net {
    pub values: Values,
    stats: Values,                            // 正規化の平均と分散
    moments: HashMap<String, (Tensor, Tensor)>, // 傾きと、その2乗の、ならした値
    steps: i32,
}

/// 逆向きの計算に使う、前向きの途中の値
struct Passed {
    input: Tensor,
    centered: Tensor,
    output: Tensor,
    spread: Tensor,
}

fn window(n: usize) -> Window {
    Window { size: SIZE / STRIDES[..n].iter().product::<usize>(), stride: STRIDES[n], colors: COLORS[n] }
}

impl Net {
    pub fn new(device: &Device) -> Result<Self> {
        let (mut values, mut stats) = (Values::new(), Values::new());
        let even = |shape: &[usize], inputs: usize| {
            let most = 1.0 / (inputs as f32).sqrt();
            Tensor::rand(-most, most, shape, device)
        };
        for (n, w) in COLORS.windows(2).enumerate() {
            values.insert(format!("{}.weight", 3 * n), even(&[w[1], w[0], 3, 3], w[0] * 9)?);
            values.insert(format!("{}.weight", 3 * n + 1), Tensor::ones(w[1], DType::F32, device)?);
            values.insert(format!("{}.bias", 3 * n + 1), Tensor::zeros(w[1], DType::F32, device)?);
            stats.insert(format!("{}.running_mean", 3 * n + 1), Tensor::zeros(w[1], DType::F32, device)?);
            stats.insert(format!("{}.running_var", 3 * n + 1), Tensor::ones(w[1], DType::F32, device)?);
        }
        for (n, from, to) in [(26, 128 * (SIZE / 16).pow(2), 160), (28, 160, 23)] {
            values.insert(format!("{n}.weight"), even(&[to, from], from)?);
            values.insert(format!("{n}.bias"), even(&[to], from)?);
        }
        Ok(Self { values, stats, moments: HashMap::new(), steps: 0 })
    }

    pub fn load(&mut self, path: &Path, device: &Device) -> Result<()> {
        let mut file = candle_core::safetensors::load(path, device).with_context(|| format!("{} を読めません", path.display()))?;
        for (name, old) in self.values.iter_mut().chain(&mut self.stats) {
            let new = file.remove(name).with_context(|| format!("重みに {name} がありません"))?;
            ensure!(new.shape() == old.shape(), "{name} の大きさが違います");
            *old = new.to_dtype(DType::F32)?;
        }
        Ok(())
    }

    /// 途中で止めても壊れたものが残らないよう、書き終えてから名前を付ける
    pub fn save(&self, path: &Path) -> Result<()> {
        let all = self.values.iter().chain(&self.stats).map(|(n, t)| Ok((n.clone(), t.to_dtype(DType::F16)?.to_device(&Device::Cpu)?)));
        let part = path.with_extension("part");
        candle_core::safetensors::save(&all.collect::<Result<HashMap<_, _>>>()?, &part)?;
        Ok(std::fs::rename(part, path)?)
    }

    fn kernel(&self, n: usize) -> Result<Tensor> {
        let k = &self.values[&format!("{}.weight", 3 * n)];
        Ok(k.flatten_from(2)?.permute((2, 1, 0))?.contiguous()?.flatten_to(1)?)
    }

    /// 1層分。learning なら、正規化にはこの組の平均と分散を使う
    fn layer(&mut self, n: usize, x: &Tensor, learning: bool) -> Result<Passed> {
        let y = unfold(x, window(n))?.matmul(&self.kernel(n)?)?;
        let [mean_name, var_name] = ["running_mean", "running_var"].map(|p| format!("{}.{p}", 3 * n + 1));
        let mean = if learning { y.mean(0)? } else { self.stats[&mean_name].clone() };
        let (one, none) = (mean.ones_like()?, mean.zeros_like()?);
        let centered = mix(&y, &y, [&one, &none, &mean.neg()?])?;
        let var = if learning { centered.sqr()?.mean(0)? } else { self.stats[&var_name].clone() };
        if learning {
            let count = y.dim(0)? as f64;
            for (name, now) in [(mean_name, mean), (var_name, (&var * (count / (count - 1.0)))?)] {
                let old = &self.stats[&name];
                let new = ((old * 0.9)? + (now * 0.1)?)?;
                self.stats.insert(name, new);
            }
        }
        let spread = (var + 1e-5)?.sqrt()?;
        let [gain, shift] = ["weight", "bias"].map(|p| &self.values[&format!("{}.{p}", 3 * n + 1)]);
        let output = mix(&centered, &centered, [&(gain / &spread)?, &none, shift])?.relu()?;
        Ok(Passed { input: x.clone(), centered, output, spread })
    }

    /// 出力の傾きから、入力の傾きを求める。重みの傾きは grads に入れる
    fn back(&self, n: usize, p: &Passed, g: &Tensor, grads: &mut Values) -> Result<Option<Tensor>> {
        let count = g.dim(0)? as f64;
        let g = (g * p.output.gt(0f32)?.to_dtype(DType::F32)?)?;
        let (sum, turn) = (g.sum(0)?, (&g * &p.centered)?.sum(0)?);
        let scale = (&self.values[&format!("{}.weight", 3 * n + 1)] / &p.spread)?;
        let pull = ((&turn * &scale)? / p.spread.sqr()?)?;
        let g = mix(&g, &p.centered, [&scale, &(pull / -count)?, &((&sum * &scale)? / -count)?])?;
        grads.insert(format!("{}.bias", 3 * n + 1), sum);
        grads.insert(format!("{}.weight", 3 * n + 1), (turn / &p.spread)?);
        let of_kernel = unfold(&p.input, window(n))?.t()?.matmul(&g)?;
        let [to, from, ..] = [COLORS[n + 1], COLORS[n]];
        grads.insert(format!("{}.weight", 3 * n), of_kernel.reshape((9, from, to))?.permute((2, 1, 0))?.contiguous()?.reshape((to, from, 3, 3))?);
        // 画像そのものの傾きは要らない
        Ok(if n == 0 { None } else { Some(fold(&g.matmul(&self.kernel(n)?.t()?)?, window(n))?) })
    }

    /// 終わりの2層。get で重みを渡す
    fn finish(x: &Tensor, get: impl Fn(&str) -> Tensor, learning: bool) -> Result<Tensor> {
        let side = SIZE / 16;
        let x = x.reshape(((), side, side, COLORS[8]))?.permute((0, 3, 1, 2))?.contiguous()?.flatten_from(1)?;
        let x = if learning { ops::dropout(&x, 0.3)? } else { x };
        let x = x.matmul(&get("26.weight").t()?)?.broadcast_add(&get("26.bias"))?.relu()?;
        Ok(x.matmul(&get("28.weight").t()?)?.broadcast_add(&get("28.bias"))?)
    }

    /// x: (枚数 x 縦 x 横, 3)
    pub fn read(&mut self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for n in 0..8 {
            x = self.layer(n, &x, false)?.output;
        }
        Self::finish(&x, |n| self.values[n].clone(), false)
    }

    /// (出力, 外れ具合, すべての重みの傾き)
    pub fn slopes(&mut self, x: &Tensor, loss: impl Fn(&Tensor) -> Result<Tensor>) -> Result<(Tensor, Tensor, Values)> {
        let mut passed: Vec<Passed> = vec![];
        for n in 0..8 {
            let x = passed.last().map_or(x, |p| &p.output).clone();
            passed.push(self.layer(n, &x, true)?);
        }
        let last = Var::from_tensor(&passed[7].output)?;
        let ends: HashMap<&str, Var> = ["26.weight", "26.bias", "28.weight", "28.bias"].into_iter().map(|n| Ok((n, Var::from_tensor(&self.values[n])?))).collect::<Result<_>>()?;
        let out = Self::finish(last.as_tensor(), |n| ends[n].as_tensor().clone(), true)?;
        let miss = loss(&out)?;
        let found = miss.backward()?;
        let of = |v: &Var| found.get(v.as_tensor()).cloned().context("傾きがありません");
        let mut grads: Values = ends.iter().map(|(n, v)| Ok((n.to_string(), of(v)?))).collect::<Result<_>>()?;
        let mut g = of(&last)?.contiguous()?;
        for n in (0..8).rev() {
            if let Some(next) = self.back(n, &passed[n], &g, &mut grads)? {
                g = next;
            }
            passed.truncate(n);
        }
        Ok((out.detach(), miss.detach(), grads))
    }

    /// 傾きに沿って重みを動かす(AdamW)。beta は傾きをならす強さ
    pub fn step(&mut self, grads: &Values, lr: f64, beta: f64) -> Result<()> {
        self.steps += 1;
        let (k, l) = (1.0 - beta.powi(self.steps), 1.0 - 0.999f64.powi(self.steps));
        for (name, value) in &mut self.values {
            let g = &grads[name];
            let (m, v) = match self.moments.get(name) {
                Some((m, v)) => (((m * beta)? + (g * (1.0 - beta))?)?, ((v * 0.999)? + (g.sqr()? * 0.001)?)?),
                None => ((g * (1.0 - beta))?, (g.sqr()? * 0.001)?),
            };
            let by = ((&m * (lr / k))? / ((&v / l)?.sqrt()? + 1e-8)?)?;
            *value = ((&*value * (1.0 - lr * DECAY))? - by)?;
            self.moments.insert(name.clone(), (m, v));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn close(a: &Tensor, b: &Tensor, name: &str) {
        let (a, b) = (numbers(a), numbers(b));
        let most = b.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        let gap = a.iter().zip(&b).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(a.len() == b.len() && gap < 2e-2 * most, "{name}: 差 {gap} 最大値 {most}");
    }

    /// 手で書いた逆向きの計算を、candleの自動の計算と比べる
    fn check(device: &Device) {
        for n in [0, 1, 2] {
            let mut net = Net::new(device).unwrap();
            let w = window(n);
            let (small, to) = (w.size / w.stride, COLORS[n + 1]);
            let x = Tensor::randn(0f32, 1.0, (2 * w.size * w.size, w.colors), &Device::Cpu).unwrap();
            let g = Tensor::randn(0f32, 1.0, (2 * small * small, to), &Device::Cpu).unwrap();
            let p = net.layer(n, &x.to_device(device).unwrap(), true).unwrap();
            let mut grads = Values::new();
            let back = net.back(n, &p, &g.to_device(device).unwrap(), &mut grads).unwrap();

            let names = [format!("{}.weight", 3 * n), format!("{}.weight", 3 * n + 1), format!("{}.bias", 3 * n + 1)];
            let [k, gain, shift] = names.each_ref().map(|n| Var::from_tensor(&net.values[n].to_device(&Device::Cpu).unwrap()).unwrap());
            let x = Var::from_tensor(&x).unwrap();
            let image = x.reshape((2, w.size, w.size, w.colors)).unwrap().permute((0, 3, 1, 2)).unwrap();
            let y = image.conv2d(&k, 1, w.stride, 1, 1).unwrap().permute((0, 2, 3, 1)).unwrap().reshape(((), to)).unwrap();
            let y = y.broadcast_sub(&y.mean_keepdim(0).unwrap()).unwrap();
            let y = y.broadcast_div(&(y.sqr().unwrap().mean_keepdim(0).unwrap() + 1e-5).unwrap().sqrt().unwrap()).unwrap();
            let y = y.broadcast_mul(&gain).unwrap().broadcast_add(&shift).unwrap().relu().unwrap();
            close(&p.output, &y, "出力");
            let want = (y * g).unwrap().sum_all().unwrap().backward().unwrap();
            for (name, v) in names.iter().zip([&k, &gain, &shift]) {
                close(&grads[name], want.get(v.as_tensor()).unwrap(), name);
            }
            if let Some(back) = back {
                close(&back, want.get(x.as_tensor()).unwrap(), "入力");
            }
        }
    }

    #[test]
    fn slopes_agree_with_candle() {
        check(&Device::Cpu);
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn slopes_agree_on_the_gpu() {
        check(&Device::new_metal(0).unwrap());
    }
}
