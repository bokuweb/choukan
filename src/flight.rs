//! シュートの一覧。場所、点、フリースローかどうか。
use std::collections::HashMap;

use serde::Serialize;

use crate::num::{P, dist, median, round};
use crate::tactics::Attack;
use crate::track::{Flight, HOOPS, Named, Track};

const THREE: f64 = 6.75; // 3ポイントラインの半径と、コーナーでの中心線からの距離(FIBA)
const CORNER: f64 = 6.6;
const LINE: f64 = 5.8; // m。エンドラインからフリースローラインまで
pub const FREE_THROW: &str = "フリースロー";

#[derive(Clone, Debug, Serialize)]
pub struct Shot {
    pub t: f64,
    pub end: f64,
    pub id: Option<i64>,
    pub x: f64,
    pub y: f64,
    pub distance: f64,
    pub points: i64,
    pub free: bool,
    pub far: bool,
    /// ラインに近く、内外を確かめてほしい
    pub close: bool,
    /// 人が付けた成否と、推定した成否 (made / miss)
    pub mark: Option<String>,
    pub guess: Option<String>,
    pub zone: String,
    /// 打つ時の、相手までの距離
    pub gap: Option<f64>,
    pub style: Option<&'static str>,
}

impl Shot {
    /// 手で記録した成否を優先し、なければ推定を使う。
    pub fn result(&self) -> Option<&str> {
        self.mark.as_deref().filter(|m| !m.is_empty()).or(self.guess.as_deref())
    }

    pub fn made(&self) -> bool {
        self.result() == Some("made")
    }

    pub fn place(&self) -> P {
        (self.x, self.y)
    }
}

fn middle<'a>(points: impl Iterator<Item = &'a [f64; 3]>) -> Option<P> {
    let (x, y): (Vec<_>, Vec<_>) = points.map(|p| (p[1], p[2])).unzip();
    (!x.is_empty()).then(|| (median(x), median(y)))
}

/// フリースローか。ラインの中央で2秒ほとんど動かず、相手が離れているところから打ったもの。
///
/// 屋外2試合では、フリースロー4本の動いた幅は0.15m以内、同じくらいの距離のほかのシュートは1.7m以上だった。
pub fn free_throw(track: &Track, t: f64, hoop: P, tracks: &[Track]) -> bool {
    let still: Vec<_> = track.points.iter().filter(|p| t - 2.3 <= p[0] && p[0] <= t - 0.3).collect();
    if still.len() < 10 || still[still.len() - 1][0] - still[0][0] < 1.5 {
        return false;
    }
    let spot = middle(still.iter().copied()).unwrap();
    let line = if hoop.0 < 14.0 { LINE } else { 28.0 - LINE };
    let away = |p: &[f64; 3]| dist((p[1], p[2]), spot);
    if (spot.0 - line).abs() > 0.8 || (spot.1 - hoop.1).abs() > 0.8 || still.iter().any(|p| away(p) > 0.5) {
        return false;
    }
    tracks.iter().filter(|k| k.team == 1 - track.team).flat_map(|k| &k.points).filter(|p| t - 0.5 <= p[0] && p[0] <= t - 0.1).all(|p| away(p) > 1.8)
}

/// 時刻を、保存データの鍵と同じ形の文字にする。
pub fn key(t: f64) -> String {
    format!("{t:?}")
}

fn points(far: bool, half: bool) -> i64 {
    2 + far as i64 - half as i64
}

/// シュート一覧。打った人は軌跡から毎回求めるので、番号の手修正に追従する。
///
/// half: 3x3。ラインの内側が1点、外側が2点になる。marks: 人が付けた結果 {時刻: made / miss / none}
pub fn shots(flights: &[Flight], tracks: &[Track], marks: &HashMap<String, String>, shooters: &[(f64, Option<i64>)], half: bool) -> Vec<Shot> {
    let mut out = vec![];
    for f in flights {
        let mark = marks.get(&key(f.start));
        let Some(n) = f.hoop.filter(|_| mark.is_none_or(|m| m != "none")) else { continue };
        let (hoop, id) = (HOOPS[n], shooters.iter().find(|s| s.0 == f.start).and_then(|s| s.1));
        let (mut spot, mut free) = (f.from.first().map_or(hoop, |p| (p[0], p[1])), false);
        if let Some(k) = id.and_then(|id| tracks.iter().find(|k| k.id == id)) {
            free = free_throw(k, f.start, hoop, tracks);
            // 跳ぶと足元の投影が奥へずれるので、踏み切る前の位置を使う
            spot = middle(k.points.iter().filter(|p| f.start - 0.6 <= p[0] && p[0] <= f.start - 0.2)).unwrap_or(spot);
        }
        let d = dist(spot, hoop);
        // ラインまでの距離(m)。正なら外側。ゴール横ではラインがまっすぐになる
        let edge = if (spot.0 - hoop.0).abs() < 1.415 || (spot.0 < hoop.0) == (hoop.0 < 14.0) { (spot.1 - hoop.1).abs() - CORNER } else { d - THREE };
        let far = edge > 0.0 && !free;
        out.push(Shot {
            t: f.start, end: f.end, id, x: round(spot.0, 2), y: round(spot.1, 2), distance: round(d, 1), points: if free { 1 } else { points(far, half) },
            free, far, close: edge.abs() <= 0.5 && !free, mark: mark.cloned(), guess: f.guess.clone(), zone: String::new(), gap: None, style: None,
        });
    }
    out
}

/// 人が攻撃の種類を直したとき、最後のシュートをフリースローにする、またはフリースローでなくす。変えたら true
pub fn retype(shots: &mut [Shot], attacks: &[Attack], types: &[Named], tracks: &[Track], half: bool) -> bool {
    let team: HashMap<i64, i64> = tracks.iter().map(|k| (k.id, k.team)).collect();
    let mut changed = false;
    for a in attacks {
        let Some(said) = a.said(types) else { continue };
        let own = |s: &&mut Shot| a.t - 0.01 <= s.t && s.t <= a.end + 0.01 && s.id.and_then(|id| team.get(&id)).is_none_or(|&x| x == a.team as i64);
        let Some(s) = shots.iter_mut().filter(own).last() else { continue };
        let free = said == FREE_THROW;
        if s.free == free {
            continue;
        }
        changed = true;
        (s.free, s.far, s.close) = (free, s.far && !free, false);
        s.points = if free { 1 } else { points(s.far, half) };
    }
    changed
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tactics::tests::{attack, track};

    /// 2点のシュート
    pub fn shot(t: f64, id: i64, x: f64, y: f64, guess: Option<&str>) -> Shot {
        Shot {
            t, end: t + 0.8, id: Some(id), x, y, distance: 0.0, points: 2, free: false, far: false, close: false,
            mark: None, guess: guess.map(String::from), zone: String::new(), gap: None, style: None,
        }
    }

    fn flight(start: f64, end: f64, hoop: usize, from: P) -> Flight {
        Flight { start, end, hoop: Some(hoop), from: vec![vec![from.0, from.1]], to: vec![], path: vec![], by: None, guess: None }
    }

    #[test]
    fn points_and_marks() {
        let found = |x, y, hoop, marks: &[(&str, &str)], half| {
            let marks = marks.iter().map(|(t, m)| (t.to_string(), m.to_string())).collect();
            shots(&[flight(1.0, 1.5, hoop, (x, y))], &[], &marks, &[], half)
        };
        for (x, y, hoop, points) in [(3.0, 7.0, 0, 2), (8.5, 7.5, 0, 3), (1.0, 0.5, 0, 3), (1.0, 1.2, 0, 2), (27.0, 0.5, 1, 3), (27.0, 1.2, 1, 2), (19.0, 7.5, 1, 3)] {
            assert_eq!(found(x, y, hoop, &[], false)[0].points, points, "{x}, {y}");
        }
        assert_eq!(found(3.0, 7.0, 0, &[("1.0", "made")], false)[0].mark.as_deref(), Some("made"));
        assert!(found(3.0, 7.0, 0, &[("1.0", "none")], false).is_empty());
        assert_eq!(found(8.5, 7.5, 0, &[], true)[0].points, 2);
    }

    #[test]
    fn free_throw_needs_a_still_shooter_on_the_line_with_nobody_near() {
        let stay = |id, team, x: f64, y: f64, speed: f64| track(id, team, 4.0, move |t| (x + speed * t, y));
        let free = |me: Track, other: Track| free_throw(&me, 4.0, HOOPS[0], &[me.clone(), other]);
        let rival = || stay(2, 1, 3.0, 10.0, 0.0);
        assert!(free(stay(1, 0, 5.8, 7.5, 0.0), rival()));
        assert!(!free(stay(1, 0, 8.5, 7.5, 0.0), rival()));
        assert!(!free(stay(1, 0, 4.0, 7.5, 0.6), rival()));
        assert!(!free(stay(1, 0, 5.8, 7.5, 0.0), stay(2, 1, 4.8, 7.5, 0.0)));
    }

    #[test]
    fn fixing_the_type_makes_or_unmakes_a_free_throw() {
        let shot = |free, far| [Shot { free, far, points: 1, ..shot(5.0, 1, 0.0, 0.0, None) }];
        let fix = |shots: &mut [Shot], name: &str, team, half| {
            retype(shots, &[attack(0, 2.0, 6.0, "miss")], &[Named { t: 4.0, name: name.into() }], &[track(1, team, 1.0, |_| (0.0, 0.0))], half)
        };
        for (free, far, name, half, want) in [(false, true, "フリースロー", true, Some((true, false, 1))), (true, false, "1対1", false, Some((false, false, 2))), (false, true, "1対1", true, None)] {
            let mut shots = shot(free, far);
            assert_eq!(fix(&mut shots, name, 0, half), want.is_some());
            assert_eq!((shots[0].free, shots[0].far, shots[0].points), want.unwrap_or((free, far, 1)));
        }
        assert!(!fix(&mut shot(false, false), "フリースロー", 1, true)); // 相手のシュート
    }

    #[test]
    fn shooter_is_steady_holder_when_lost_in_the_air() {
        let part = |id, a: f64, b: f64, x: f64| {
            let mut k = track(id, 0, b, move |_| (x, 7.0));
            k.points.retain(|p| p[0] >= a);
            k
        };
        let tracks = [part(5, 0.0, 2.7, 3.0), part(12, 2.0, 3.9, 0.5)]; // 5 は跳んだ時に見失い、奥に座る 12 だけが残る
        let path: Vec<_> = (0..27).map(|i| (i as f64 / 10.0, 0.0, 0.0, 0.5, vec![vec![3.0, 7.0]])).collect();
        let f = [flight(3.1, 3.6, 0, (0.5, 7.0))];
        let shooters = crate::ball::possession(&path, &tracks, &f).1;
        assert_eq!(shooters, [(3.1, Some(5))]);
        assert_eq!(shots(&f, &tracks, &HashMap::new(), &shooters, false)[0].x, 3.0);
    }
}
