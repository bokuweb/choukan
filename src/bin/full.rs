//! 映像を最初から最後まで解析して、結果をJSONで書き出す。使い方: full 動画 half|full 変換行列(JSON) [終わりの秒]
use anyhow::Result;
use choukan::{analyze::watch, compile::compile, media};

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
    println!("{}", serde_json::to_string(&compile(&s))?);
    Ok(())
}
