//! Python版が保存した検出(samples/outdoor/labels/export.py の出力)から軌跡などを求めて書き出す。照合に使う。
use anyhow::Result;
use choukan::{air::Nets, compile::{Snapshot, compile}, stitch::{Frame, Person}};
use serde_json::{Value, from_value};

fn main() -> Result<()> {
    let base = std::env::args().nth(1).unwrap();
    let mut d: Value = serde_json::from_slice(&std::fs::read(format!("{base}.json"))?)?;
    let floats: Vec<f32> = std::fs::read(format!("{base}.f32"))?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut at = 0;
    let mut take = |n: usize| { at += n; floats[at - n..at].to_vec() };
    type Row = ([f64; 4], Option<[f64; 3]>, usize, usize);
    let seen: Vec<(f64, Vec<Row>)> = from_value(d["seen"].take())?;
    let frames = seen.into_iter().map(|(t, rows)| Frame { t, people: rows.into_iter().map(|(place, shirt, look, number)| Person {
        place, shirt, look: (look > 0).then(|| take(look)), number: (number > 0).then(|| take(number)),
    }).collect() }).collect();
    let sizes: Vec<usize> = from_value(d["views"].take())?;
    let views = sizes.into_iter().enumerate().map(|(n, s)| Ok((s, std::fs::read(format!("{base}.net{n}"))?))).collect::<Result<_>>()?;
    let s = Snapshot {
        frames, balls: from_value(d["balls"].take())?, blobs: from_value(d["blobs"].take())?, nets: Nets { times: from_value(d["times"].take())?, views },
        h: from_value(d["h"].take())?, half: from_value(d["half"].take())?, rims: from_value(d["rims"].take())?,
        size: from_value(d["size"].take())?, width: from_value(d["width"].take())?, duration: from_value(d["duration"].take())?,
    };
    println!("{}", serde_json::to_string(&compile(&s))?);
    Ok(())
}
