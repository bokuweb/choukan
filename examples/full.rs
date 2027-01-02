//! 映像を最初から最後まで解析して、結果をJSONで書き出す。使い方: full 動画 half|full 変換行列(JSON) [終わりの秒] [観測の保存先(拡張子なし)]
//!
//! 保存した観測からは、compile で判定だけをやり直せる。
use anyhow::Result;
use choukan::{analyze::watch, compile::{Snapshot, compile}, media};
use serde_json::json;

fn keep(s: &Snapshot, base: &str) -> Result<()> {
    let mut floats: Vec<u8> = vec![];
    let seen: Vec<_> = s.frames.iter().map(|f| {
        let people: Vec<_> = f.people.iter().map(|p| {
            let mut put = |v: &Option<Vec<f32>>| v.as_ref().map_or(0, |v| {
                floats.extend(v.iter().flat_map(|v| v.to_le_bytes()));
                v.len()
            });
            (p.place, p.shirt, put(&p.look), put(&p.number))
        }).collect();
        (f.t, people)
    }).collect();
    std::fs::write(format!("{base}.f32"), floats)?;
    for (n, view) in s.nets.views.iter().enumerate() {
        std::fs::write(format!("{base}.net{n}"), &view.1)?;
    }
    let sizes: Vec<usize> = s.nets.views.iter().map(|v| v.0).collect();
    let all = json!({"seen": seen, "balls": s.balls, "blobs": s.blobs, "times": s.nets.times, "views": sizes, "h": s.h, "half": s.half, "rims": s.rims, "size": s.size, "width": s.width, "duration": s.duration});
    Ok(std::fs::write(format!("{base}.json"), serde_json::to_string(&all)?)?)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let until = a.get(4).map_or(Ok(f64::INFINITY), |v| v.parse())?;
    let (start, mut shown) = (std::time::Instant::now(), 0.0);
    let s = watch((media::MEDIA.open)(a[1].as_ref())?, media::detect()?, Some(media::numbers()?), serde_json::from_str(&a[3])?, a[2] == "half", until, Box::new(|_, _| {}), |p| {
        if p >= shown + 0.05 {
            shown = p;
            eprintln!("{:.0}% {:.0}秒", p * 100.0, start.elapsed().as_secs_f64());
        }
    })?;
    eprintln!("解析 {:.1}秒 検出したコマ {}", start.elapsed().as_secs_f64(), s.frames.len());
    if let Some(base) = a.get(5) {
        keep(&s, base)?;
    }
    println!("{}", serde_json::to_string(&compile(&s))?);
    Ok(())
}
