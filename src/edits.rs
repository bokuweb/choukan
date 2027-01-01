//! 自動追跡の誤りを人が直すための操作。失敗したときは何も変えない。
use anyhow::{Result, bail};

use crate::num::round;
use crate::track::Track;

const MAX_OVERLAP: f64 = 0.5; // 秒。見失う前後の短い重なりだけ許す

/// 移動距離と追跡時間を点列から計算し直す。見失った区間(1秒超)は含めない。
pub fn measure(k: &mut Track) {
    let (mut far, mut long) = (0.0, 0.0);
    for w in k.points.windows(2) {
        let gap = w[1][0] - w[0][0];
        if gap <= 1.0 {
            far += (w[1][1] - w[0][1]).hypot(w[1][2] - w[0][2]);
            long += gap;
        }
    }
    (k.distance, k.seconds) = (round(far, 2), round(long, 2));
}

fn find(tracks: &[Track], id: i64) -> Result<usize> {
    match tracks.iter().position(|k| k.id == id) {
        Some(n) => Ok(n),
        None => bail!("軌跡がありません"),
    }
}

fn cut(points: &[[f64; 3]], t: f64) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    points.iter().partition(|p| p[0] < t)
}

pub fn merge(tracks: &mut Vec<Track>, id: i64, other: i64) -> Result<()> {
    let (a, b) = (find(tracks, id)?, find(tracks, other)?);
    if a == b {
        bail!("別の軌跡を選んでください");
    }
    let (first, second) = if tracks[b].points[0][0] < tracks[a].points[0][0] { (b, a) } else { (a, b) };
    let (one, two) = (&tracks[first].points, &tracks[second].points);
    let end = one[one.len() - 1][0];
    if end.min(two[two.len() - 1][0]) - two[0][0] > MAX_OVERLAP {
        bail!("同じ時間に両方が映っているため、つなげません");
    }
    let points = one.iter().chain(two.iter().filter(|p| p[0] > end)).copied().collect();
    if tracks[a].name.is_empty() {
        tracks[a].name = tracks[b].name.clone();
    }
    tracks[a].points = points;
    measure(&mut tracks[a]);
    tracks.remove(b);
    Ok(())
}

pub fn split(tracks: &mut Vec<Track>, id: i64, t: f64) -> Result<()> {
    let n = find(tracks, id)?;
    let (before, after) = cut(&tracks[n].points, t);
    if before.is_empty() || after.is_empty() {
        bail!("この軌跡の途中の時刻で分けてください");
    }
    let next = tracks.iter().map(|k| k.id).max().unwrap_or(0) + 1;
    let mut new = Track { id: next, name: String::new(), points: after, ..tracks[n].clone() };
    measure(&mut new);
    tracks[n].points = before;
    measure(&mut tracks[n]);
    tracks.push(new);
    Ok(())
}

/// 時刻t以降の動きを2人の間で入れ替える。
pub fn swap(tracks: &mut [Track], id: i64, other: i64, t: f64) -> Result<()> {
    let (a, b) = (find(tracks, id)?, find(tracks, other)?);
    if a == b {
        bail!("別の軌跡を選んでください");
    }
    let ((a1, a2), (b1, b2)) = (cut(&tracks[a].points, t), cut(&tracks[b].points, t));
    if a1.is_empty() || b1.is_empty() || (a2.is_empty() && b2.is_empty()) {
        bail!("2人とも、この時刻より前から映っている必要があります");
    }
    tracks[a].points = [a1, b2].concat();
    tracks[b].points = [b1, a2].concat();
    measure(&mut tracks[a]);
    measure(&mut tracks[b]);
    Ok(())
}

pub fn update(tracks: &mut [Track], id: i64, name: Option<&str>, team: Option<i64>) -> Result<()> {
    let n = find(tracks, id)?;
    if team.is_some_and(|x| !(-1..=1).contains(&x)) {
        bail!("チームの指定が正しくありません");
    }
    if let Some(name) = name {
        tracks[n].name = name.trim().chars().take(20).collect();
    }
    if let Some(team) = team {
        tracks[n].team = team;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn track(id: i64, t0: i64, t1: i64, y: f64, name: &str) -> Track {
        let points = (t0..t1).map(|t| t as f64 / 10.0).map(|t| [t, t, y]).collect();
        Track { id, team: 0, name: name.into(), distance: 0.0, seconds: 0.0, points, rest: Default::default() }
    }

    fn measured(mut k: Track) -> Track {
        measure(&mut k);
        k
    }

    /// 失敗し、何も変わらないこと
    fn rejected(src: &[Track], op: impl Fn(&mut Vec<Track>) -> Result<()>) {
        let mut out = src.to_vec();
        assert!(op(&mut out).is_err());
        assert_eq!(json!(out), json!(src));
    }

    #[test]
    fn merge_skips_gap_distance_and_keeps_name() {
        let mut out = vec![track(1, 0, 11, 0.0, ""), track(2, 30, 41, 0.0, "佐藤")];
        merge(&mut out, 1, 2).unwrap();
        assert_eq!(out.iter().map(|k| k.id).collect::<Vec<_>>(), [1]);
        assert_eq!((out[0].distance, out[0].seconds, &out[0].name[..]), (2.0, 2.0, "佐藤"));
    }

    #[test]
    fn merge_is_order_independent_and_time_sorted() {
        let mut out = vec![track(1, 30, 41, 0.0, ""), track(2, 0, 33, 0.0, "")];
        merge(&mut out, 1, 2).unwrap();
        assert_eq!(out[0].id, 1);
        assert!(out[0].points.windows(2).all(|w| w[0][0] < w[1][0]));
    }

    #[test]
    fn merge_rejects_simultaneous_or_same() {
        for (a, b) in [(10, 50), (10, 20)] {
            rejected(&[track(1, 0, 40, 0.0, ""), track(2, a, b, 0.0, "")], |k| merge(k, 1, 2));
        }
        rejected(&[track(1, 0, 40, 0.0, "")], |k| merge(k, 1, 1));
    }

    #[test]
    fn split_then_merge_restores() {
        let src = [measured(track(1, 0, 41, 0.0, "A")), track(5, 0, 5, 0.0, "")];
        let mut cut = src.to_vec();
        split(&mut cut, 1, 2.0).unwrap();
        let mut ids: Vec<i64> = cut.iter().map(|k| k.id).collect();
        ids.sort();
        assert_eq!(ids, [1, 5, 6]);
        merge(&mut cut, 1, 6).unwrap();
        assert_eq!(json!(cut[0]), json!(src[0]));
        for t in [0.0, 9.0] {
            rejected(&src, |k| split(k, 1, t));
        }
    }

    #[test]
    fn swap_twice_restores() {
        let src = [measured(track(1, 0, 41, 1.0, "")), measured(track(2, 0, 31, 5.0, ""))];
        let mut out = src.to_vec();
        swap(&mut out, 1, 2, 2.0).unwrap();
        assert_eq!(out[0].points.last(), Some(&[3.0, 3.0, 5.0]));
        swap(&mut out, 1, 2, 2.0).unwrap();
        assert_eq!(json!(out), json!(src));
    }

    #[test]
    fn update_name_and_team() {
        let mut out = vec![track(1, 0, 5, 0.0, "")];
        update(&mut out, 1, Some("  田中 "), Some(-1)).unwrap();
        assert_eq!((&out[0].name[..], out[0].team), ("田中", -1));
        rejected(&out, |k| update(k, 1, None, Some(3)));
        rejected(&out, |k| update(k, 99, Some("x"), None));
    }
}
