//! 検出モデルを、Python版が書き出した1コマ(samples/outdoor/labels/detr_ref.py)と照合する。使い方: detr 重み 照合先 [cpu]
use std::{collections::HashMap, path::Path, time::Instant};

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use choukan::detr::Detr;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let device = if a.len() > 3 { Device::Cpu } else { Device::new_metal(0)? };
    let t = Instant::now();
    let net = Detr::load(Path::new(&a[1]), &device)?;
    println!("読み込み {:?} {device:?}", t.elapsed());
    let want: HashMap<String, Tensor> = candle_core::pickle::read_all(format!("{}.pth", a[2]))?.into_iter().collect();
    let gap = |name: &str, got: &Tensor| -> Result<()> {
        let (w, g) = (want[name].flatten_all()?.to_vec1::<f32>()?, got.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?);
        let worst = w.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        println!("{name}: 長さ {} {} 最大の差 {worst:.5} 最大値 {:.3}", w.len(), g.len(), w.iter().fold(0f32, |a, b| a.max(b.abs())));
        Ok(())
    };
    let (memory, logits, boxes) = net.inspect(&want["input"].flatten_all()?.to_vec1::<f32>()?)?;
    for (n, t) in [("memory", &memory), ("logits", &logits), ("boxes", &boxes)] {
        gap(n, t)?;
    }
    let image = std::fs::read(format!("{}.bgr", a[2]))?;
    gap("input", &Tensor::new(Detr::input(&image, 1920, 1080), &Device::Cpu)?)?;
    let hits = net.run(Detr::input(&image, 1920, 1080), 0.05)?;
    let want: Vec<Vec<f64>> = serde_json::from_slice(&std::fs::read(format!("{}.det.json", a[2]))?)?;
    println!("検出 {} {}", want.len(), hits.len());
    for (w, h) in want.iter().zip(&hits).take(16) {
        let b = h.0;
        println!("{:?}  {:.1} {:.1} {:.1} {:.1} {:.3} {}", w.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(), b[0] * 1920.0, b[1] * 1080.0, b[2] * 1920.0, b[3] * 1080.0, h.1, h.2);
    }
    for _ in 0..3 {
        let t = Instant::now();
        for _ in 0..5 { net.run(Detr::input(&image, 1920, 1080), 0.05)?; }
        println!("1回 {:?}", t.elapsed() / 5);
    }
    Ok(())
}
