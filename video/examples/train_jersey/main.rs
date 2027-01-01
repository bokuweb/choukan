//! 背番号を読むモデルを、合成したビブスの画像だけで学習する。
//!
//!     cargo run --release -p choukan-video --example train_jersey -- フォントのあるフォルダ... [--steps 14000]
//!
//! 数字の形の種類が要るので、手元のフォント(ttf / otf)のフォルダを渡す。実際の映像も外部のデータも使わない。
mod net;
mod parts;
mod synth;

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;

use anyhow::{Context, Result, bail};
use candle_core::{D, Device, Tensor};
use candle_nn::ops;
use choukan_video::jersey::{NONE, SIZE, chances};
use clap::Parser;
use net::Net;
use rayon::prelude::*;
use synth::{Dice, Digits, sample};

const BATCH: usize = 192;
const REUSE: usize = 8; // 合成した1組を平均で何回使うか
const TOP: f64 = 3e-3; // 学習率の最大

#[derive(Parser)]
struct Args {
    #[arg(required = true)]
    fonts: Vec<PathBuf>,
    #[arg(long, default_value_t = 14000)]
    steps: usize,
    /// 画像の合成に使うスレッドの数
    #[arg(long, default_value_t = 5)]
    workers: usize,
    /// この重みから続ける
    #[arg(long)]
    resume: Option<PathBuf>,
    #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/../jersey.safetensors"))]
    out: PathBuf,
}

fn find(folder: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(folder).with_context(|| format!("{} を開けません", folder.display()))? {
        let path = entry?.path();
        if path.is_dir() {
            find(&path, out)?;
        } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ttf") || e.eq_ignore_ascii_case("otf")) {
            out.push(path);
        }
    }
    Ok(())
}

fn fonts(folders: &[PathBuf]) -> Result<Vec<Digits>> {
    let mut files = vec![];
    folders.iter().try_for_each(|f| find(f, &mut files))?;
    files.sort();
    Ok(files.par_iter().filter_map(|f| Digits::load(f)).collect())
}

/// 桁数・十の位・一の位の、それぞれの答え。問わないものは None
fn answers(label: usize) -> [Option<usize>; 3] {
    match label {
        NONE => [Some(0), None, None],
        0..10 => [Some(1), None, Some(label)],
        _ => [Some(2), Some(label / 10), Some(label % 10)],
    }
}

const PARTS: [(usize, usize); 3] = [(0, 3), (3, 10), (13, 10)];

fn loss(out: &Tensor, labels: &[usize]) -> Result<Tensor> {
    const SOFT: f32 = 0.02; // 答えを少しだけぼかす
    let mut want = vec![0f32; labels.len() * 23];
    for (part, (from, len)) in PARTS.into_iter().enumerate() {
        let asked = labels.iter().filter(|l| answers(**l)[part].is_some()).count().max(1) as f32;
        for (row, label) in want.chunks_exact_mut(23).zip(labels) {
            if let Some(right) = answers(*label)[part] {
                row[from..from + len].fill(-SOFT / len as f32 / asked);
                row[from + right] -= (1.0 - SOFT) / asked;
            }
        }
    }
    let want = Tensor::from_vec(want, (labels.len(), 23), out.device())?;
    let parts = PARTS.iter().map(|&(from, len)| ops::log_softmax(&out.narrow(1, from, len)?, D::Minus1)).collect::<candle_core::Result<Vec<_>>>()?;
    Ok((Tensor::cat(&parts, 1)? * want)?.sum_all()?)
}

/// 正しく読めた数
fn hits(out: &Tensor, labels: &[usize]) -> Result<usize> {
    let best = |r: &[f32]| (0..=NONE).max_by(|&a, &b| r[a].total_cmp(&r[b]));
    Ok(chances(&out.detach())?.iter().zip(labels).filter(|(r, l)| best(r) == Some(**l)).count())
}

struct Batch {
    images: Vec<u8>,
    labels: Vec<usize>,
}

fn batch(seed: u64, fonts: &[Digits]) -> Batch {
    let all: Vec<_> = (0..BATCH as u64).into_par_iter().map(|n| sample(&mut Dice::new(seed.wrapping_mul(BATCH as u64).wrapping_add(n)), fonts)).collect();
    Batch { images: all.iter().flat_map(|(p, _)| &p.data).copied().collect(), labels: all.iter().map(|a| a.1).collect() }
}

/// 合成は重いので、1組を何度も、色・位置・明るさを変えて使う。
fn tensor(b: &Batch, d: Option<&mut Dice>, device: &Device) -> Result<Tensor> {
    let (mut order, mut dx, mut dy, mut k, mut add) = ([0, 1, 2], 0, 0, 1.0, 0.0);
    if let Some(d) = d {
        for i in [2, 1] {
            order.swap(i, d.int(0, i as i32) as usize);
        }
        (dy, dx, k, add) = (d.int(-5, 5), d.int(-5, 5), d.real(0.8, 1.2), d.real(-0.1, 0.1));
    }
    let mut out = vec![0f32; b.images.len()];
    out.par_chunks_exact_mut(3 * SIZE * SIZE).zip(b.images.par_chunks_exact(3 * SIZE * SIZE)).for_each(|(out, from)| {
        for (n, o) in out.iter_mut().enumerate() {
            let (c, y, x) = (n % 3, n / 3 / SIZE, n / 3 % SIZE);
            let back = |v: usize, by: i32| (v as i32 - by).rem_euclid(SIZE as i32) as usize;
            *o = (from[(back(y, dy) * SIZE + back(x, dx)) * 3 + order[c]] as f32 / 255.0 - 0.5) * k + add;
        }
    });
    Ok(Tensor::from_vec(out, (b.labels.len() * SIZE * SIZE, 3), device)?)
}

/// (学習率, 勢い)。初めの3割で上げ、あとは0近くまで下げる
fn pace(step: usize, steps: usize) -> (f64, f64) {
    let (at, turn) = (step as f64, 0.3 * steps as f64 - 1.0);
    let mix = |a: f64, b: f64, t: f64| b + (a - b) / 2.0 * (1.0 + (PI * t.clamp(0.0, 1.0)).cos());
    if at <= turn {
        (mix(TOP / 25.0, TOP, at / turn), mix(0.95, 0.85, at / turn))
    } else {
        let t = (at - turn) / (steps as f64 - 1.0 - turn).max(1.0);
        (mix(TOP, TOP / 25e4, t), mix(0.85, 0.95, t))
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    let fonts = fonts(&a.fonts)?;
    println!("フォント {} 種類", fonts.len());
    if fonts.len() < 10 {
        bail!("使えるフォントが10種類以上必要です");
    }
    let device = if cfg!(target_os = "macos") { Device::new_metal(0)? } else { Device::Cpu };
    let mut net = Net::new(&device)?;
    if let Some(path) = &a.resume {
        net.load(path, &device)?;
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(a.workers).build()?;
    let seed = Dice::new(rand::random()).int(0, i32::MAX) as u64;
    let (send, batches) = sync_channel(4);
    std::thread::spawn(move || {
        let mut n = seed << 24;
        while send.send(pool.install(|| batch(n, &fonts))).is_ok() {
            n += 1;
        }
    });
    let (mut d, mut kept) = (Dice::new(seed), VecDeque::new());
    let (mut hit, mut total, begun) = (0, 0, std::time::Instant::now());
    for step in 1..=a.steps {
        if step <= 40 || step % REUSE == 0 {
            if kept.len() == 200 {
                kept.pop_front();
            }
            kept.push_back(batches.recv()?);
        }
        let b = &kept[d.int(0, kept.len() as i32 - 1) as usize];
        let (out, miss, grads) = net.slopes(&tensor(b, Some(&mut d), &device)?, |out| loss(out, &b.labels))?;
        let (lr, beta) = pace(step - 1, a.steps);
        net.step(&grads, lr, beta)?;
        (hit, total) = (hit + hits(&out, &b.labels)?, total + b.labels.len());
        if step % 250 == 0 || step == a.steps {
            println!("{step} 損失 {:.3} 正解率 {:.3} {:.0}秒", miss.to_scalar::<f32>()?, hit as f64 / total as f64, begun.elapsed().as_secs_f64());
            (hit, total) = (0, 0);
            net.save(&a.out)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_goes_up_and_then_down() {
        assert!((pace(0, 1000).0 - TOP / 25.0).abs() < 1e-9);
        assert!((pace(299, 1000).0 - TOP).abs() < 1e-9);
        assert!(pace(999, 1000).0 < 1e-7);
    }

    #[test]
    fn loss_is_small_only_for_the_right_answer() {
        let of = |picks: [usize; 3], label| {
            let mut v = vec![-8f32; 23];
            PARTS.iter().zip(picks).for_each(|((from, _), p)| v[from + p] = 8.0);
            loss(&Tensor::from_vec(v, (1, 23), &Device::Cpu).unwrap(), &[label]).unwrap().to_scalar::<f32>().unwrap()
        };
        assert!(of([2, 2, 3], 23) < 1.0);
        assert!(of([2, 3, 2], 23) > 10.0);
        assert!(of([1, 9, 7], 7) < 1.0); // 1桁では十の位を問わない
        assert!(of([0, 9, 9], NONE) < 1.0);
    }

    /// 今のモデルで、合成した画像を読んでみる。FONTS にフォントのあるフォルダ、OUT に見本の保存先を渡す。
    #[test]
    #[ignore]
    fn current_model_reads_the_samples() {
        let fonts = fonts(&[std::env::var("FONTS").unwrap().into()]).unwrap();
        let begun = std::time::Instant::now();
        let all: Vec<Batch> = (0..8).map(|n| batch(n, &fonts)).collect();
        println!("フォント {} 種類、1組 {:?}", fonts.len(), begun.elapsed() / 8);
        let mut net = Net::new(&Device::Cpu).unwrap();
        net.load(concat!(env!("CARGO_MANIFEST_DIR"), "/../jersey.safetensors").as_ref(), &Device::Cpu).unwrap();
        let hit: usize = all.iter().map(|b| hits(&net.read(&tensor(b, None, &Device::Cpu).unwrap()).unwrap(), &b.labels).unwrap()).sum();
        let none = all.iter().flat_map(|b| &b.labels).filter(|l| **l == NONE).count();
        println!("正解率 {:.3} 読めないもの {:.3}", hit as f64 / (8 * BATCH) as f64, none as f64 / (8 * BATCH) as f64);
        if let Ok(out) = std::env::var("OUT") {
            std::fs::write(out, &all[0].images).unwrap();
        }
    }
}
