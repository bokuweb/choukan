//! Python版が読んだコマを標準入力から受け取り、溜めた結果を書き出す。照合に使う。
//! 使い方: frames 重み 幅 高さ 毎秒のコマ数 half|full 変換行列(JSON)
use std::io::Read;

use anyhow::Result;
use candle_core::Device;
use choukan::{analyze::Analyzer, detr::Detr, image::Image};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (usize, usize) = (a[2].parse()?, a[3].parse()?);
    let net = Detr::load(std::path::Path::new(&a[1]), &Device::new_metal(0)?)?;
    let mut all = Analyzer::new(Box::new(net), None, serde_json::from_str(&a[6])?, a[5] == "half", (w as f64, h as f64), a[4].parse()?, 10.0, Box::new(|_, _| {}));
    let (mut from, mut t, mut waited) = (std::io::stdin().lock(), [0u8; 8], std::time::Duration::ZERO);
    let start = std::time::Instant::now();
    while from.read_exact(&mut t).is_ok() {
        let now = std::time::Instant::now();
        let mut data = vec![0; w * h * 3];
        from.read_exact(&mut data)?;
        waited += now.elapsed();
        all.add(f64::from_le_bytes(t), || Ok(Some(Image::new(w, h, data))))?;
    }
    all.finish()?;
    eprintln!("{} コマ {:?} (受け取り待ち {waited:?})", all.count(), start.elapsed());
    let s = all.so_far().snapshot()?;
    let frames: Vec<_> = s.frames.iter().map(|f| (f.t, f.people.iter().map(|p| (p.place, p.shirt, &p.look)).collect::<Vec<_>>())).collect();
    println!("{}", serde_json::to_string(&serde_json::json!({ "frames": frames, "balls": s.balls, "blobs": s.blobs, "times": s.nets.times, "views": s.nets.views, "rims": s.rims, "size": s.size }))?);
    Ok(())
}
