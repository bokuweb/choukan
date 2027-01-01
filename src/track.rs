//! 軌跡と、解析の結果として保存する形。
use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::num::{P, dist};

pub const HOOPS: [P; 2] = [(1.575, 7.5), (28.0 - 1.575, 7.5)]; // リング中心の真下(m)
/// 秒。判定の刻み
pub const STEP: f64 = 0.1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Track {
    pub id: i64,
    /// 0, 1 = チーム / -1 = 除外
    pub team: i64,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub distance: f64,
    #[serde(default)]
    pub seconds: f64,
    /// [時刻, x, y]
    pub points: Vec<[f64; 3]>,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// 空中のボール。from/to は放した時と受けた時に手が届く人の足元(m)、hoop はシュートのとき何番のリングか
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Flight {
    pub start: f64,
    pub end: f64,
    pub hoop: Option<usize>,
    pub from: Vec<Vec<f64>>,
    pub to: Vec<Vec<f64>>,
    /// [時刻, x, y] (px)
    pub path: Vec<[f64; 3]>,
    /// 放した人の候補 [時刻, 足元x, 足元y, 跳んでいるか]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<Vec<Vec<Value>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guess: Option<String>,
}

/// ボールの位置 (時刻, x, y, 信頼度, 近くの人の [足元(m), 離れ具合] を近い順に)
pub type Seen = (f64, f64, f64, f64, Vec<Vec<f64>>);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Named {
    pub t: f64,
    #[serde(alias = "type")]
    pub name: String,
}

/// 解析の結果のうち、計算に使うもの
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct Analysed {
    pub tracks: Vec<Track>,
    pub flights: Vec<Flight>,
    pub ball: Vec<Seen>,
    /// 人が付けたシュートの結果 {時刻: made / miss / none}
    pub marks: HashMap<String, String>,
    /// 人が「違う」とした候補の時刻
    pub hidden: HashMap<String, Vec<f64>>,
    pub plays: Vec<Named>,
    pub types: Vec<Named>,
}

/// 軌跡を時刻で引けるようにしたもの。見失っている間は None。
pub struct Path<'a> {
    pub id: i64,
    pub team: usize,
    pub points: &'a [[f64; 3]],
}

const SLACK: f64 = 0.35;

impl<'a> Path<'a> {
    pub fn new(k: &'a Track) -> Self {
        Path { id: k.id, team: k.team as usize, points: &k.points }
    }

    pub fn at(&self, t: f64) -> Option<P> {
        let p = self.points;
        let i = p.partition_point(|q| q[0] < t);
        let (a, b) = (p[i.saturating_sub(1)], p[i.min(p.len() - 1)]);
        if a[0] <= t && t <= b[0] && b[0] - a[0] <= 2.0 * SLACK {
            let w = if b[0] > a[0] { (t - a[0]) / (b[0] - a[0]) } else { 0.0 };
            return Some((a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2])));
        }
        let near = if (b[0] - t).abs() < (a[0] - t).abs() { b } else { a };
        ((near[0] - t).abs() <= SLACK).then_some((near[1], near[2]))
    }

    pub fn speed(&self, t: f64) -> Option<f64> {
        Some(dist(self.at(t - 0.25)?, self.at(t + 0.25)?) / 0.5)
    }
}

/// 番号で引ける、選手の軌跡。並びは元のまま
pub struct Paths<'a> {
    pub all: Vec<Path<'a>>,
    index: HashMap<i64, usize>,
}

impl<'a> Paths<'a> {
    pub fn new(tracks: impl IntoIterator<Item = &'a Track>) -> Self {
        let all: Vec<_> = tracks.into_iter().filter(|k| k.team >= 0 && !k.points.is_empty()).map(Path::new).collect();
        let index = all.iter().enumerate().map(|(n, k)| (k.id, n)).collect();
        Paths { all, index }
    }

    pub fn get(&self, id: i64) -> Option<&Path<'a>> {
        self.index.get(&id).map(|&n| &self.all[n])
    }

    pub fn find(&self, id: Option<i64>) -> Option<&Path<'a>> {
        self.get(id?)
    }

    pub fn team(&self, id: i64) -> Option<usize> {
        self.get(id).map(|k| k.team)
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Path<'a>> {
        self.all.iter()
    }

    /// team の相手
    pub fn rivals(&self, team: usize) -> impl Iterator<Item = &Path<'a>> + Clone {
        self.all.iter().filter(move |k| k.team != team)
    }
}

/// 番号 → チーム。除外した人は入れない
pub fn teams(tracks: &[Track]) -> HashMap<i64, usize> {
    tracks.iter().filter(|k| k.team >= 0).map(|k| (k.id, k.team as usize)).collect()
}
