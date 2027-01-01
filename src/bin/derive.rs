//! 保存した解析の結果から、スタッツなどを求めて書き出す。Python版との照合に使う。
//!
//! 使い方: derive [half|full] 結果.json... 、結果ごとに1行のJSONを出す
use anyhow::Result;
use choukan::{derive::derive, scout, track::{Analysed, Paths}};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let half = args[0] == "half";
    for file in &args[1..] {
        let r: Analysed = serde_json::from_slice(&std::fs::read(file)?)?;
        let d = derive(&r, half);
        let paths = Paths::new(&r.tracks);
        let alike: Vec<_> = d.attacks.iter().map(|a| scout::alike(a.t, &paths, &d.shots, &d.attacks, half)).collect();
        println!("{}", serde_json::json!({ "derived": d, "alike": alike }));
    }
    Ok(())
}
