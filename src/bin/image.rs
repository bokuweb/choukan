//! 画像処理をOpenCVと照合するための書き出し。使い方: image 1920x1080のコマを続けたファイル 出力先
use choukan::image::{Image, lab, look, moving, shirt};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let all = std::fs::read(&a[1])?;
    let frames: Vec<Image> = all.chunks_exact(1920 * 1080 * 3).map(|c| Image::new(1920, 1080, c.to_vec())).collect();
    let f = &frames[0];
    for (n, k) in [0.5, 1280.0 / 1920.0, 0.41].iter().enumerate() {
        std::fs::write(format!("{}.small{n}", a[2]), f.shrink(*k).data)?;
    }
    std::fs::write(format!("{}.lab", a[2]), (0..1 << 24).step_by(7).flat_map(|n: u32| lab(&n.to_le_bytes()[..3])).collect::<Vec<u8>>())?;
    let boxes: Vec<[f64; 4]> = (0..40).map(|n| { let x = n as f64 * 45.3; [x - 5.0, 300.2 + n as f64 * 9.1, x + 61.7, 480.6 + n as f64 * 12.0] }).collect();
    let small: Vec<Image> = frames.iter().map(|f| f.shrink(1280.0 / 1920.0)).collect();
    let t = std::time::Instant::now();
    let blobs: Vec<Vec<_>> = (4..small.len() - 4).map(|i| moving(&small[i], &small[i - 4], &small[i + 4]).iter().map(|l| (l.width, l.height, l.area, l.center.0, l.center.1)).collect()).collect();
    eprintln!("塊 1コマ {:?}", t.elapsed() / blobs.len() as u32);
    let t = std::time::Instant::now();
    for _ in 0..10 { f.shrink(1280.0 / 1920.0); }
    eprintln!("縮小 {:?}", t.elapsed() / 10);
    std::fs::write(format!("{}.json", a[2]), serde_json::to_string(&(boxes.iter().map(|b| shirt(f, b)).collect::<Vec<_>>(), boxes.iter().map(|b| look(f, b)).collect::<Vec<_>>(), blobs))?)?;
    Ok(())
}
