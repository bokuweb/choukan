//! プレーの種類、守備のずれ、攻撃の有効な場所、似た攻撃探し。
//!
//! tactics と同じく保存せず、軌跡・保持者・シュートから毎回求める。どれも位置だけからの推定で、体の向きや声は分からない。
use serde::Serialize;

use crate::ball::{Hold, Move, Possession};
use crate::flight::Shot;
use crate::num::{P, assign, dist, highest, least, lowest, most, round};
use crate::report;
use crate::tactics::{Attack, Screen, split};
use crate::track::{HOOPS, Path, Paths, STEP};

const MOVED: f64 = 1.5; // m。スクリーナーがこれだけゴールに近づけばロール、離れればポップ
const AFTER: f64 = 2.0; // 秒。スクリーンのあと、動きを見る時間
const RETURN: f64 = 4.0; // 秒。ギブ&ゴーで、出してから受け直すまで
const RANGE: f64 = 7.5; // m。ゴールからこの距離までを、打てる場所とみなす
const FREE: f64 = 3.0; // m。相手がこれより遠ければフリー
const HELP: f64 = 0.4; // ボールから1m離れるごとに、これだけ(m)離れて守ってもよい。パスが飛ぶ間に詰められる
const CLEAR: f64 = 6.3; // m。3x3で、奪ったボールを外へ出したとみなすゴールからの距離。ラインは6.75m
const LANE: f64 = 1.0; // m。ゴールまでの道から、守る人がこれより離れていれば空いている
const CLOSE: f64 = 1.5; // m。ボールに寄っているとみなす間隔
const OPEN: f64 = 1.8; // m。打つ時に相手がこれより遠ければ、フリーのシュート
const ALIKE: f64 = 3.0; // m。全員の位置のずれの平均がこれより大きければ、似た攻撃としない
const SPAN: f64 = 8.0; // 秒。似た攻撃を比べる長さと刻み
const TICK: f64 = 0.5;

/// その攻撃が狙うリング。全面では、打った場所か、終わりごろにいた側で決める。
pub fn goal(attack: &Attack, shots: &[Shot], paths: &Paths, half: bool) -> P {
    if half {
        return HOOPS[0];
    }
    let mut xs: Vec<f64> = shots.iter().filter(|s| attack.t <= s.t && s.t <= attack.end + 0.5).map(|s| s.x).collect();
    if xs.is_empty() {
        let start = attack.t.max(attack.end - 3.0);
        for n in 0..((attack.end + 0.01 - start) / 0.5).ceil() as usize {
            xs.extend(paths.iter().filter(|k| k.team == attack.team).filter_map(|k| Some(k.at(start + n as f64 * 0.5)?.0)));
        }
    }
    if xs.is_empty() || xs.iter().sum::<f64>() / (xs.len() as f64) < 14.0 { HOOPS[0] } else { HOOPS[1] }
}

/// スクリーンのあと: スクリーナーの動き(roll / pop)、守る人が入れ替わったか、その先の結果。
pub fn after_screen(s: &mut Screen, paths: &Paths, hoop: P, moves: &[Move], shots: &[Shot]) {
    let (by, user, used) = (paths.get(s.by), paths.get(s.user), s.end);
    (s.kind, s.switch) = (None, false);
    if let Some((by, start)) = by.and_then(|k| Some((k, k.at(used)?))) {
        let far = dist(start, hoop);
        let ends: Vec<f64> = (1..=(AFTER / STEP).round() as i64).filter_map(|n| by.at(used + n as f64 * STEP)).map(|p| dist(p, hoop)).collect();
        if !ends.is_empty() {
            s.kind = if far - lowest(ends.iter().copied()) >= MOVED { Some("roll") } else if highest(ends) - far >= MOVED { Some("pop") } else { None };
        }
    }
    if let Some((user, spot)) = user.and_then(|k| Some((k, k.at(used + 1.0)?))) {
        let near = least(paths.rivals(user.team).filter_map(|k| Some((dist(k.at(used + 1.0)?, spot), k.id))), |x| *x);
        s.switch = near.is_some_and(|(gap, id)| gap <= 2.0 && id != s.on);
    }
    let shot = shots.iter().find(|x| (0.0..=4.0).contains(&(x.t - used)));
    let given = moves.iter().find(|m| m.pass() && m.from == s.user && (-0.3..=3.0).contains(&(m.t - used)));
    s.then = if shot.is_some_and(|x| x.id == Some(s.user)) { Some("self") } else { given.map(|m| if m.to == s.by { "mate" } else { "other" }) };
}

/// 攻撃で使われた動きの種類。
pub fn plays(attack: &Attack, screens: &[Screen], possession: &Possession, shots: &[Shot], paths: &Paths, hoop: P) -> Vec<&'static str> {
    let own = |id: i64| paths.team(id) == Some(attack.team);
    let moves: Vec<&Move> = possession.moves.iter().filter(|m| m.pass() && own(m.from) && attack.near(m.t, 0.3)).collect();
    let mut found = vec![];
    for s in screens.iter().filter(|s| own(s.by) && attack.near(s.t, 0.3)) {
        found.push(match s.kind { Some("roll") => "ピック&ロール", Some("pop") => "ピック&ポップ", _ => "スクリーン" });
    }
    for a in &moves {
        if report::handoff(a, paths) {
            found.push("ハンドオフ");
        }
        let back = moves.iter().find(|b| b.to == a.from && b.from == a.to && 0.0 < b.end - a.t && b.end - a.t <= RETURN);
        let ends = back.and_then(|b| paths.get(a.from)?.at(a.t).zip(paths.get(a.from)?.at(b.end)));
        if ends.is_some_and(|(p, r)| dist(p, hoop) - dist(r, hoop) >= 2.0) {
            found.push("ギブ&ゴー");
        }
    }
    if !report::drives(attack, possession, shots, paths, hoop).is_empty() {
        found.push("ドライブ");
    }
    if moves.is_empty() && found.is_empty() && attack.tries > 0 && attack.end - attack.t >= 3.0 {
        found.push("1対1");
    }
    let mut once = vec![];
    for f in found {
        if !once.contains(&f) {
            once.push(f);
        }
    }
    once
}

/// 点pから、aとbを結ぶ線分までの距離
fn off_line(p: P, a: P, b: P) -> f64 {
    let (ax, ay) = (b.0 - a.0, b.1 - a.1);
    let w = (((p.0 - a.0) * ax + (p.1 - a.1) * ay) / (ax * ax + ay * ay).max(1e-9)).clamp(0.0, 1.0);
    dist(p, (a.0 + w * ax, a.1 + w * ay))
}

#[derive(Clone, Debug, Serialize)]
pub struct Lapse {
    /// open: 打てる場所の人が、パスが届くまでに詰められないほど空いている / lane: ボールを持つ人からゴールまで誰もいない / double: ボールに2人寄り、他が空いている
    pub kind: &'static str,
    pub team: usize,
    pub t: f64,
    pub end: f64,
    pub id: i64,
    pub on: Option<i64>,
    pub gap: f64,
    pub x: f64,
    pub y: f64,
    pub shot: Option<String>,
}

/// 秒。これより短いずれは出さない
fn lasts(kind: &str) -> f64 {
    match kind { "open" => 1.0, "lane" => 0.5, _ => 0.7 }
}

fn shown(s: &Shot) -> String {
    s.result().unwrap_or("unknown").to_string()
}

/// 守備の位置取りがずれた場面。
///
/// 見失った守備の人を「いない」と数えないよう、両チームの人数がそろって映っている時だけを見る。
pub fn lapses(attack: &Attack, possession: &Possession, shots: &[Shot], paths: &Paths, hoop: P, half: bool) -> Vec<Lapse> {
    type Side<'a> = Vec<(i64, P)>;
    let times: Vec<f64> = (0..=((attack.end - attack.t) / STEP) as i64).map(|n| attack.t + n as f64 * STEP).collect();
    let sides: Vec<(Side, Side)> = times.iter().map(|&t| {
        let of = |own: bool| paths.iter().filter(|k| (k.team == attack.team) == own).filter_map(|k| Some((k.id, k.at(t)?))).collect();
        (of(true), of(false))
    }).collect();
    let size = sides.iter().map(|(a, b)| a.len().min(b.len())).max().unwrap_or(0);
    let holds: Vec<&Hold> = possession.holds.iter().filter(|h| h.end >= attack.t && h.start <= attack.end).collect();
    let place = |side: &Side, id: i64| side.iter().find(|x| x.0 == id).map(|x| x.1);
    let mut live = attack.t;
    if half {
        // 3x3では、外へ出すまで攻められない。それまで守備が離れているのは当然
        live = times.iter().zip(&sides).find(|(t, (own, _))| {
            holds.iter().filter(|h| h.start <= **t && **t <= h.end).find_map(|h| place(own, h.id)).is_some_and(|p| dist(p, hoop) >= CLEAR)
        }).map_or(f64::INFINITY, |(t, _)| *t);
    }
    let mut seen: Vec<((&'static str, i64), Vec<f64>)> = vec![];
    let mut note = |key: (&'static str, i64), t: f64| match seen.iter_mut().find(|s| s.0 == key) {
        Some(s) => s.1.push(t),
        None => seen.push((key, vec![t])),
    };
    for (&t, (own, rivals)) in times.iter().zip(&sides) {
        if t < live || own.len() != size || rivals.len() != size || size < 2 {
            continue;
        }
        // リバウンドを争っている間や、シュートが飛んでいる間は位置取りの問題ではない
        if shots.iter().any(|s| s.t - 0.2 <= t && t <= s.end + 2.0) {
            continue;
        }
        let ball = holds.iter().find(|h| h.start <= t && t <= h.end).map(|h| h.id);
        let coming = || possession.moves.iter().find(|m| m.pass() && m.t <= t && t <= m.end).map(|m| m.to);
        // 審判が持っているなど、試合が止まっているかもしれない
        let Some(spot) = ball.or_else(coming).and_then(|id| place(own, id)) else { continue };
        let reach: Vec<(i64, P, f64)> = own.iter().filter(|(_, p)| dist(*p, hoop) <= RANGE).map(|&(id, p)| (id, p, lowest(rivals.iter().map(|r| dist(p, r.1))))).collect();
        for &(id, p, gap) in &reach {
            if gap >= FREE + HELP * dist(p, spot) {
                note(("open", id), t);
            }
        }
        let Some(ball) = ball else { continue };
        if (2.0..=RANGE).contains(&dist(spot, hoop)) && rivals.iter().all(|r| off_line(r.1, spot, hoop) > LANE) {
            note(("lane", ball), t);
        }
        if rivals.iter().filter(|r| dist(r.1, spot) <= CLOSE).count() >= 2 {
            for &(id, _, _) in reach.iter().filter(|r| r.0 != ball && r.2 >= FREE) {
                note(("double", id), t);
            }
        }
    }
    let mut out: Vec<Lapse> = vec![];
    for ((kind, id), ts) in seen {
        let me = paths.get(id).unwrap();
        let near = |t: f64| {
            let p = me.at(t)?;
            least(paths.rivals(attack.team).filter_map(|k| Some((dist(p, k.at(t)?), k.id))), |x| *x)
        };
        for run in split(ts, 0.35) {
            let (start, end) = (run[0], run[run.len() - 1]);
            if end - start < lasts(kind) - 1e-6 {
                continue;
            }
            // 直前の3秒に最も長く近くにいた相手を、付いていた人とみなす
            let mut count: Vec<(i64, usize)> = vec![];
            for (_, k) in (1..31).filter_map(|n| near(start - n as f64 * STEP)).filter(|x| x.0 <= FREE) {
                match count.iter_mut().find(|c| c.0 == k) {
                    Some(c) => c.1 += 1,
                    None => count.push((k, 1)),
                }
            }
            let spot = me.at(end).unwrap();
            out.push(Lapse {
                kind, team: 1 - attack.team, t: round(start, 2), end: round(end, 2), id, on: most(count, |c| c.1).map(|c| c.0),
                gap: round(highest(run.iter().filter_map(|&t| Some(near(t)?.0))), 1), x: round(spot.0, 2), y: round(spot.1, 2),
                shot: shots.iter().find(|s| s.id == Some(id) && start <= s.t && s.t <= end + 2.0).map(shown),
            });
        }
    }
    // 受けてすぐ打つなど、空いていた時間が短くても、フリーで打たれたものは出す
    for s in shots {
        let Some(id) = paths.find(s.id).filter(|k| k.team == attack.team).map(|k| k.id) else { continue };
        let Some(gap) = s.gap.filter(|g| *g >= FREE && attack.t <= s.t && s.t <= attack.end + 0.1) else { continue };
        let whole = [0, 1].map(|team| paths.iter().filter(|k| k.team == team && k.at(s.t - 0.2).is_some()).count());
        if whole == [size, size] && size >= 2 && !out.iter().any(|x| x.id == id && x.shot.is_some() && x.t <= s.t && s.t <= x.end + 2.0) {
            out.push(Lapse { kind: "open", team: 1 - attack.team, t: round(s.t - 0.5, 2), end: s.t, id, on: None, gap, x: s.x, y: s.y, shot: Some(shown(s)) });
        }
    }
    // 2人が寄って空いた場面は、フリーとしても数えない
    let both: Vec<(i64, f64, f64)> = out.iter().filter(|x| x.kind == "double").map(|x| (x.id, x.t, x.end)).collect();
    out.retain(|x| x.kind != "open" || !both.iter().any(|d| d.0 == x.id && d.1 <= x.end && d.2 >= x.t));
    out.sort_by(|a, b| a.t.total_cmp(&b.t));
    out
}

/// 打った場所の名前。左右は、ゴールに向かって見た向き。
pub fn zone(spot: P, hoop: P, far: bool) -> String {
    if dist(spot, hoop) <= 2.5 {
        return "ゴール下".into();
    }
    let side = (spot.1 - hoop.1) * if hoop.0 < 14.0 { 1.0 } else { -1.0 }; // 正なら左
    let angle = (spot.1 - hoop.1).abs().atan2((spot.0 - hoop.0).abs()).to_degrees();
    format!("{}{}", if far { "ラインの外 " } else { "ミドル " }, if angle < 30.0 { "正面" } else if side > 0.0 { "左" } else { "右" })
}

#[derive(Clone, Debug, Serialize)]
pub struct Spot {
    /// place / guard
    pub by: &'static str,
    pub name: String,
    pub tries: i64,
    pub made: i64,
    pub points: i64,
}

/// 場所ごと、フリーかどうかごとの成績。shots には場所の名前と相手までの距離を書き足す。
pub fn spots(shots: &mut [Shot], paths: &Paths, half: bool) -> [Vec<Spot>; 2] {
    for s in shots.iter_mut() {
        let hoop = if half || s.x < 14.0 { HOOPS[0] } else { HOOPS[1] };
        s.zone = if s.free { crate::flight::FREE_THROW.into() } else { zone(s.place(), hoop, s.points == if half { 2 } else { 3 }) };
        let gap = paths.find(s.id).map(|me| lowest(paths.rivals(me.team).filter_map(|k| Some(dist(s.place(), k.at(s.t - 0.2)?)))));
        s.gap = gap.filter(|g| g.is_finite()).map(|g| round(g, 1));
    }
    [0, 1].map(|team| {
        let mut rows: Vec<Spot> = vec![];
        for s in shots.iter().filter(|s| paths.find(s.id).is_some_and(|k| k.team == team) && s.result().is_some() && !s.free) {
            let guard = s.gap.map(|g| ("guard", if g >= OPEN { "フリー" } else { "相手が近い" }.to_string()));
            for (by, name) in [("place", s.zone.clone())].into_iter().chain(guard) {
                let n = rows.iter().position(|r| r.by == by && r.name == name).unwrap_or_else(|| {
                    rows.push(Spot { by, name, tries: 0, made: 0, points: 0 });
                    rows.len() - 1
                });
                rows[n].tries += 1;
                rows[n].made += s.made() as i64;
                rows[n].points += s.points * s.made() as i64;
            }
        }
        rows.sort_by(|a, b| order(a.by != "place", a.points, a.tries).partial_cmp(&order(b.by != "place", b.points, b.tries)).unwrap());
        rows
    })
}

/// 1回あたりの得点が高い順。同じなら回数の多い順
fn order(later: bool, points: i64, count: i64) -> (bool, f64, i64) {
    (later, -(points as f64) / count as f64, -count)
}

#[derive(Clone, Debug, Serialize)]
pub struct Worth {
    /// name / play
    pub by: &'static str,
    pub name: String,
    pub count: i64,
    pub points: i64,
}

/// 動きの種類と、付けた名前ごとの、攻撃1回あたりの得点
pub fn worth(attacks: &[Attack]) -> [Vec<Worth>; 2] {
    [0, 1].map(|team| {
        let mut rows: Vec<Worth> = vec![];
        for a in attacks.iter().filter(|a| a.team == team && a.result != "unknown") {
            let name = (!a.name.is_empty()).then_some(("name", a.name.as_str()));
            let plays = if a.plays.is_empty() { &["その他"][..] } else { &a.plays[..] };
            for (by, name) in name.into_iter().chain(plays.iter().map(|p| ("play", *p))) {
                let n = rows.iter().position(|r| r.by == by && r.name == name).unwrap_or_else(|| {
                    rows.push(Worth { by, name: name.into(), count: 0, points: 0 });
                    rows.len() - 1
                });
                rows[n].count += 1;
                rows[n].points += a.points;
            }
        }
        rows.sort_by(|a, b| order(a.by != "name", a.points, a.count).partial_cmp(&order(b.by != "name", b.points, b.count)).unwrap());
        rows
    })
}

type Shape = Vec<Vec<Option<P>>>;

/// 攻撃の始まりからの、攻める側それぞれの動き (ゴールからの奥行き, 横)。見えない時は None
fn shape(attack: &Attack, paths: &Paths, hoop: P, start: f64) -> Shape {
    let flip = if hoop.0 < 14.0 { 1.0 } else { -1.0 };
    let at = |k: &Path, t: f64| k.at(t).filter(|_| t <= attack.end).map(|p| ((p.0 - hoop.0) * flip, (p.1 - hoop.1) * flip));
    paths.iter().filter(|k| k.team == attack.team)
        .map(|k| (0..(SPAN / TICK) as i64).map(|n| at(k, start + n as f64 * TICK)).collect::<Vec<_>>())
        .filter(|row| row.iter().flatten().count() >= 4).collect()
}

/// 2つの動きの平均のずれ(m)。誰がどの役かは、最も合う組み合わせで決める。mirror なら b の左右を返す
fn differ(a: &Shape, b: &Shape, mirror: bool) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return f64::INFINITY;
    }
    let flip = if mirror { -1.0 } else { 1.0 };
    let gap = |x: &[Option<P>], y: &[Option<P>]| {
        let d: Vec<f64> = x.iter().zip(y).filter_map(|(p, q)| p.zip(*q)).map(|(p, q)| dist(p, (q.0, q.1 * flip))).collect();
        if d.len() < 4 { f64::INFINITY } else { d.iter().sum::<f64>() / d.len() as f64 }
    };
    let cost: Vec<Vec<f64>> = a.iter().map(|x| b.iter().map(|y| gap(x, y)).collect()).collect();
    if cost.iter().flatten().any(|c| c.is_infinite()) {
        return f64::INFINITY;
    }
    assign(&cost).iter().map(|&(i, j)| cost[i][j]).sum::<f64>() / a.len() as f64
}

#[derive(Clone, Debug, Serialize)]
pub struct Alike {
    pub t: f64,
    pub gap: f64,
    pub mirror: bool,
}

/// 時刻tの攻撃に似た、同じチームの攻撃を近い順に。左右が逆のものも探す。始まりの時刻は推定なので、少しずらして比べる。
pub fn alike(t: f64, paths: &Paths, shots: &[Shot], attacks: &[Attack], half: bool) -> Option<Vec<Alike>> {
    let attack = attacks.iter().find(|a| a.near(t, 0.01))?;
    let want = shape(attack, paths, goal(attack, shots, paths, half), attack.t);
    let mut out = vec![];
    for other in attacks.iter().filter(|o| o.t != attack.t && o.team == attack.team) {
        let hoop = goal(other, shots, paths, half);
        let tries = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5].into_iter().flat_map(|shift| {
            let got = shape(other, paths, hoop, other.t + shift);
            [false, true].map(|mirror| (differ(&want, &got, mirror), mirror))
        });
        let (gap, mirror) = least(tries, |x| *x).unwrap();
        if gap <= ALIKE {
            out.push(Alike { t: other.t, gap: round(gap, 2), mirror });
        }
    }
    out.sort_by(|a, b| a.gap.total_cmp(&b.gap));
    out.truncate(6);
    Some(out)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use serde_json::{Value, json};

    use super::*;
    use crate::flight::tests::shot;
    use crate::report::tests::Desk;
    use crate::tactics::tests::{attack, go, holds, pass, screen, still, track};
    use crate::track::Track;

    const HOOP: P = HOOPS[0];

    /// 攻撃は 1, 2、守備は 3, 4。1 がラインの外の正面でボールを持つ
    struct Scene {
        one: P,
        two: P,
        three: P,
        four: Track,
        held: f64,
        shots: Vec<Shot>,
        half: bool,
    }

    fn scene(two: P, four: P) -> Scene {
        Scene { one: (8.6, 7.5), two, three: (7.2, 7.5), four: track(4, 1, 10.0, still(four.0, four.1)), held: 8.0, shots: vec![], half: true }
    }

    impl Scene {
        fn find(self) -> Vec<(&'static str, i64, usize)> {
            let stay = |id, team, p: P| track(id, team, 10.0, still(p.0, p.1));
            let tracks = [stay(1, 0, self.one), stay(2, 0, self.two), stay(3, 1, self.three), self.four];
            let possession = Possession { holds: holds(&[(1, 0.0, self.held)]), moves: vec![] };
            lapses(&attack(0, 0.0, 8.0, "stop"), &possession, &self.shots, &Paths::new(&tracks), HOOP, self.half).iter().map(|x| (x.kind, x.id, x.team)).collect()
        }
    }

    #[test]
    fn guarded_is_fine() {
        assert_eq!(scene((4.0, 2.0), (3.5, 3.0)).find(), []);
    }

    #[test]
    fn open_player_near_the_ball() {
        assert_eq!(scene((6.0, 2.0), (2.0, 9.0)).find(), [("open", 2, 1)]);
    }

    #[test]
    fn help_side_may_stay_away() {
        // どちらも3.6m離れているが、ボールから遠い人へはパスの間に詰められる
        assert_eq!(scene((1.6, 1.0), (1.6, 4.6)).find(), []);
    }

    #[test]
    fn open_lane() {
        assert_eq!(Scene { one: (6.5, 7.5), three: (8.0, 7.5), half: false, ..scene((4.0, 2.0), (3.5, 3.0)) }.find(), [("lane", 1, 1)]);
    }

    #[test]
    fn two_on_the_ball() {
        assert_eq!(scene((6.0, 3.0), (8.0, 8.3)).find(), [("double", 2, 1)]);
    }

    #[test]
    fn not_before_clearing_in_3x3() {
        let place = |half| Scene { one: (5.0, 7.5), three: (6.5, 7.5), half, ..scene((4.0, 2.0), (3.5, 3.0)) }.find();
        assert_eq!(place(true), []);
        assert_eq!(place(false), [("lane", 1, 1)]);
    }

    #[test]
    fn dead_ball_and_lost_defender() {
        assert_eq!(Scene { held: 0.5, ..scene((6.0, 2.0), (2.0, 9.0)) }.find(), []);
        assert_eq!(Scene { four: track(4, 1, 1.0, still(5.0, 2.0)), ..scene((6.0, 2.0), (0.0, 0.0)) }.find(), []);
    }

    #[test]
    fn open_shot_right_after_the_catch() {
        let shots = vec![Shot { gap: Some(3.6), ..shot(5.0, 2, 1.6, 1.0, Some("made")) }];
        assert_eq!(Scene { shots, ..scene((1.6, 1.0), (1.6, 4.6)) }.find(), [("open", 2, 1)]);
    }

    #[test]
    fn roll_pop_and_switch() {
        // 2 が (6, 7) で壁になり、3秒から by へ動く
        let find = |by, four: P, moves: &[Move]| {
            let stay = |id, team, x, y| track(id, team, 10.0, still(x, y));
            let tracks = [stay(1, 0, 6.0, 9.0), track(2, 0, 10.0, go((6.0, 7.0), by, 3.0, 4.5)), stay(3, 1, 6.0, 5.0), stay(4, 1, four.0, four.1)];
            let mut s = screen(2.0, 3.0, 2, 1);
            after_screen(&mut s, &Paths::new(&tracks), HOOP, moves, &[]);
            s
        };
        let far = (9.0, 1.0);
        assert_eq!(find((3.0, 7.5), far, &[]).kind, Some("roll"));
        assert_eq!(find((9.0, 7.0), far, &[]).kind, Some("pop"));
        assert_eq!(find((6.0, 7.0), far, &[]).kind, None);
        assert_eq!([far, (5.5, 9.0)].map(|f| find((3.0, 7.5), f, &[]).switch), [false, true]);
        assert_eq!(find((3.0, 7.5), far, &[pass(1, 2, 3.5, 4.0)]).then, Some("mate"));
    }

    #[test]
    fn zone_sides_follow_the_shooter() {
        // 左右はゴールに向かって見た向き。反対側のゴールでも同じ
        let turns: [fn(f64, f64) -> P; 2] = [|x, y| (x, y), |x, y| (28.0 - x, 15.0 - y)];
        for (hoop, turn) in HOOPS.into_iter().zip(turns) {
            assert_eq!([(2.0, 7.0), (6.0, 7.5), (3.0, 12.0), (3.0, 3.0)].map(|(x, y)| zone(turn(x, y), hoop, false)), ["ゴール下", "ミドル 正面", "ミドル 左", "ミドル 右"]);
        }
        assert_eq!(zone((9.0, 7.5), HOOP, true), "ラインの外 正面");
    }

    #[test]
    fn counts_and_unknown() {
        let tracks = [track(1, 0, 10.0, still(6.0, 7.5)), track(3, 1, 10.0, still(5.0, 7.5))];
        let mut shots = [(1.0, Some("made")), (2.0, Some("miss")), (3.0, None)].map(|(t, guess)| Shot { points: 1, ..shot(t, 1, 6.0, 7.5, guess) });
        let [a, b] = spots(&mut shots, &Paths::new(&tracks), true);
        assert_eq!(a.iter().map(|r| (&r.name[..], r.made, r.tries, r.points)).collect::<Vec<_>>(), [("ミドル 正面", 1, 2, 1), ("相手が近い", 1, 2, 1)]);
        assert!(b.is_empty());
    }

    #[test]
    fn finds_the_same_play_and_its_mirror() {
        let seed = Cell::new(1u64);
        // 一様な乱数を足し合わせた、標準偏差0.2の雑音
        let noise = || (0..12).map(|_| {
            seed.set(seed.get().wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
            (seed.get() >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        }).sum::<f64>() * 0.2;
        type Plan = [fn(f64) -> P; 3];
        let play: Plan = [|t| (9.0 - t, 7.5 - t / 2.0), |t| (2.0 + t, 2.0 + t / 3.0), |t| (3.0 + t / 4.0, 13.0 - t)];
        let other: Plan = [|t| (9.0, 7.5 + t / 2.0), |t| (8.0 - t, 12.0), |t| (8.0 - t / 2.0, 3.0)];
        let runs = [(play, 1.0), (other, 1.0), (play, 1.0), (play, -1.0), (other, -1.0)];
        let mut tracks: Vec<Track> = (0..3).map(|who| track(who as i64, 0, 49.0, |t| {
            let n = ((t / 10.0) as usize).min(4);
            let (x, y) = runs[n].0[(who + n) % 3]((t - 10.0 * n as f64).min(7.0)); // 役は毎回入れ替わる
            (x + noise(), 7.5 + runs[n].1 * (y - 7.5) + noise())
        })).collect();
        tracks.push(track(9, 1, 49.0, still(1.0, 1.0)));
        let attacks: Vec<Attack> = (0..5).map(|n| attack(0, 10.0 * n as f64 + if n == 2 { 0.5 } else { 0.0 }, 10.0 * n as f64 + 8.0, "stop")).collect();
        let paths = Paths::new(&tracks);
        let got = alike(3.0, &paths, &[], &attacks, true).unwrap();
        let mut first: Vec<_> = got[..2].iter().map(|x| (x.t, x.mirror)).collect();
        first.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(first, [(20.5, false), (30.0, true)]);
        assert!(got[1].gap < 0.6);
        assert!(got[2..].iter().all(|x| x.gap > 1.2));
        assert!(alike(99.0, &paths, &[], &attacks, true).is_none());
    }

    /// 名前と「違う」は結果と一緒に保存し、集計のたびに当てはめる
    #[test]
    fn name_hide_and_undo() {
        let desk = Desk::new(&[(1, 0, 8.6, 7.5), (2, 0, 6.0, 2.0), (3, 1, 7.2, 7.5), (4, 1, 2.0, 9.0)].map(|(id, team, x, y)| track(id, team, 10.0, still(x, y))));
        let edit = |e: Value| desk.edit(e).unwrap();
        let play = |name: &str| edit(json!({ "op": "play", "t": 0, "name": name }));
        let names = |r: &Value| r["attacks"].as_array().unwrap().iter().map(|a| a["name"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        let lapses = |r: &Value| r["lapses"].as_array().unwrap().len();
        assert_eq!(names(&play(" 1番 ")), ["1番"]);
        let r = play("2番");
        assert_eq!((names(&r), r["result"]["plays"].as_array().unwrap().len()), (vec!["2番".to_string()], 1));
        assert_eq!(names(&play("")), [""]);
        assert_eq!(names(&edit(json!({ "op": "undo" }))), ["2番"]);
        assert_eq!(lapses(&r), 1);
        assert_eq!(lapses(&edit(json!({ "op": "hide", "kind": "lapse", "t": r["lapses"][0]["t"] }))), 0);
        assert_eq!(lapses(&edit(json!({ "op": "undo" }))), 1);
        assert!(desk.edit(json!({ "op": "play", "t": 99, "name": "1番" })).is_err());
    }
}
