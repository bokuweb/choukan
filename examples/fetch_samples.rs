//! 検証用にTrackID3x3 (CC BY 4.0) の屋内クリップ4本と正解データを取得する(約9MB)。
use std::path::Path;

use anyhow::{Context, Result};
use choukan::weights::save;

const GIT: &str = "https://raw.githubusercontent.com/open-starlab/TrackID3x3/HEAD/ground_truth/Indoor";
const CLIPS: [(&str, &str); 4] = [
    // 調整に使ったもの
    ("S1T1_pre", "1ONVOjVBPmNdpQWQ_9WJCNYte__4NJ5Ol"),
    ("S3T4_pre", "1sRF-LZZG9VbPIh7SOTXearyrrzA9B-eg"),
    // 調整に使っていない確認用
    ("S2T4_pre", "1JdBjM7KkGX2rcMgpN5kOwE-05b_CZNZb"),
    ("S5T4_post", "1AWmAqb1kR-81cgynY-wwCSQMmVU4ory-"),
];

fn main() -> Result<()> {
    let out = Path::new("samples/trackid3x3");
    for (name, drive) in CLIPS {
        let clip = name.split('_').next().unwrap();
        for (url, file) in [
            (format!("https://drive.usercontent.google.com/download?id={drive}&export=download&confirm=t"), format!("{clip}.mp4")),
            (format!("{GIT}/MOT/basket_{name}.txt"), format!("{clip}.mot.txt")),
            (format!("{GIT}/transformed_MOT/basket_{name}_color.txt"), format!("{clip}.court.txt")),
        ] {
            save(&url, &out.join(&file)).with_context(|| format!("{file} を取得できませんでした ({url})"))?;
            println!("{file}");
        }
    }
    Ok(())
}
