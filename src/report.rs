//! 攻撃を終わり方で1種類に分け、シュートの打ち方とドライブを求める。数字から場面を再生する表のもとになる。
//!
//! scout の plays が「使われた動き」を全部並べるのに対し、ここでは1回の攻撃を必ず1種類に入れるので、合計が攻撃の回数と一致する。
//! どれも位置だけからの推定。体の向き、踏み切る足、レイアップかフローターかは分からないので、そう呼ばない。
use serde::Serialize;

use crate::ball::{Hold, Move, Possession};
use crate::flight::{FREE_THROW, Shot};
use crate::num::{P, dist, least, most, round, whole};
use crate::tactics::{Attack, Screen};
use crate::track::{Named, Path, Paths, STEP};

pub const KINDS: [&str; 12] = ["トランジション", "P&R ハンドラー", "P&R ロールマン", "ハンドオフ", "カット", "ドライブ", "スポットアップ", "インサイド", "1対1", "オフェンスリバウンド", FREE_THROW, "その他"];
const SECOND: f64 = 4.0; // 秒。外れてからこの間に打ち直せば、オフェンスリバウンドからの攻撃
const FAST: f64 = 7.0; // 秒。自陣で始まり、これより早く終わればトランジション
const USED: f64 = 6.0; // 秒。スクリーンを使ってからこの間に終われば、そのスクリーンによる攻撃
const NEAR: f64 = 1.3; // m。受け渡しがこれより近ければハンドオフ
const RIM: f64 = 3.0; // m。ゴールのすぐ近く
const POST: f64 = 4.0; // 秒。ゴールの近くで受けてからこの間に打てばインサイド
const TOUCHED: f64 = 1.0; // 秒。相手がこれより短く触れただけなら、味方から続けて受けたとみなす
const CUT: f64 = 2.5; // m。受ける前の1.5秒で、これだけゴールへ近づいていればカット
const QUICK: f64 = 2.0; // 秒。受けてからこの間に打てばスポットアップ
const STILL: (f64, f64) = (1.8, 4.0); // mと秒。受けた所からこれだけしか動かず、この間に打てば、構えてからでもスポットアップ
const LOOSE: f64 = 2.0; // 秒。味方の保持がこの間をあけて続けば、記録に無くてもパスとみなす
const KEEP: f64 = 1.5; // 秒。これだけ持って自分で打てば1対1
const DRIVEN: f64 = 3.0; // m。2秒のあいだに続けてゴールへこれだけ近づけばドライブ
const DEEP: f64 = 4.0; // m。ドライブは、ゴールからこの距離まで入ったものだけ
const ASIDE: f64 = 0.5; // m。ゴールへの直線からこれだけそれたら、左右どちらかへのドライブ
const WING: f64 = 2.0; // m。コートの縦の中心線からこれより離れて始まれば、ミドルとベースラインを分ける
const PAINT: P = (5.8, 2.45); // m。制限区域の奥行きと、横幅の半分
const HELPED: f64 = 1.5; // m。付いていた人以外の相手がこれより寄れば、ヘルプが来た

#[derive(Clone, Debug, Serialize)]
pub struct Drive {
    pub t: f64,
    pub end: f64,
    pub id: i64,
    pub team: usize,
    pub side: Option<&'static str>,
    pub lane: Option<&'static str>,
    pub paint: bool,
    pub help: bool,
    pub kick: bool,
    pub finish: bool,
}

/// 守る側が触れただけで味方に届いたパスを、1本のパスにつなぐ。自分に戻ったものは、持ち続けたとみなして除く。
fn joined(moves: &[Move], paths: &Paths) -> Vec<Move> {
    let (mut out, mut n) = (vec![], 0);
    while n < moves.len() {
        let m = &moves[n];
        n += 1;
        if !m.pass() && let Some(i) = (n..moves.len()).find(|&i| paths.team(moves[i].to) == paths.team(m.from)) && moves[i].t - m.end <= TOUCHED {
            n = i + 1;
            if moves[i].to != m.from {
                out.push(Move { t: m.t, from: m.from, kind: "pass", ..moves[i].clone() });
            }
            continue;
        }
        out.push(m.clone());
    }
    out
}

/// 味方どうしの保持が続いているのに、間のパスが記録されていない所を補う。
fn filled(moves: &[Move], holds: &[Hold], paths: &Paths) -> Vec<Move> {
    let mut out = moves.to_vec();
    for w in holds.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let mates = a.id != b.id && paths.team(a.id).is_some() && paths.team(a.id) == paths.team(b.id);
        if mates && b.start - a.end <= LOOSE && !moves.iter().any(|m| m.end > a.end - 0.05 && m.t < b.start + 0.05) {
            out.push(Move { t: a.end, end: b.start, from: a.id, to: b.id, kind: "pass" });
        }
    }
    out.sort_by(|a, b| a.t.total_cmp(&b.t));
    out
}

/// 受けてから打つまで、ほとんど動いていないか。跳ぶと位置がずれるので、打つ直前は見ない。
fn still(path: &Path, since: f64, t: f64) -> bool {
    let way: Vec<P> = (0..=whole((t - 0.3 - since) / STEP).max(0)).filter_map(|n| path.at(since + n as f64 * STEP)).collect();
    way.len() > 1 && t - since <= STILL.1 && way.iter().all(|&p| dist(p, way[way.len() - 1]) <= STILL.0)
}

/// tに持っている人が、味方から最後に受けたパス。受けたあとに手放していれば None。
fn caught(id: i64, t: f64, moves: &[Move], since: f64) -> Option<&Move> {
    let got = moves.iter().rfind(|m| m.pass() && m.to == id && since - 0.3 <= m.t && m.end <= t + 0.1)?;
    (!moves.iter().any(|m| m.from == id && got.end <= m.t && m.t < t - 0.1)).then_some(got)
}

pub fn handoff(m: &Move, paths: &Paths) -> bool {
    let at = |id: i64, t: f64| paths.get(id)?.at(t);
    m.end - m.t <= 0.6 && at(m.from, m.t).zip(at(m.to, m.end)).is_some_and(|(p, q)| dist(p, q) <= NEAR)
}

/// ゴールへ切り込んだ場面。1回の保持につき、最初の1回だけ。
pub fn drives(attack: &Attack, possession: &Possession, shots: &[Shot], paths: &Paths, hoop: P) -> Vec<Drive> {
    let mut out = vec![];
    for h in possession.holds.iter().filter(|h| attack.near(h.start, 0.3)) {
        let Some(me) = paths.get(h.id).filter(|k| k.team == attack.team) else { continue };
        let way: Vec<(f64, P)> = (0..=whole((h.end - h.start) / STEP)).map(|n| h.start + n as f64 * STEP).filter_map(|t| Some((t, me.at(t)?))).collect();
        let far: Vec<f64> = way.iter().map(|w| dist(w.1, hoop)).collect();
        let until = |i: usize| (i + 20).min(way.len());
        let Some(first) = (0..way.len()).find(|&i| {
            let low = crate::num::lowest(far[i..until(i)].iter().copied());
            far[i] - low >= DRIVEN && low <= DEEP
        }) else { continue };
        // 動き出しは、ゴールから最も遠かった所
        let last = least(first..until(first), |&i| far[i]).unwrap();
        let first = most(first..=last, |&i| (far[i], i)).unwrap();
        let ((t, a), end) = (way[first], way[last].0);
        let u = ((hoop.0 - a.0) / far[first], (hoop.1 - a.1) / far[first]);
        // ゴールへの直線から、左(正)と右(負)のどちらへ最もふくらんだか
        let bend = most(way[first..=last].iter().map(|(_, p)| (p.0 - a.0) * u.1 - (p.1 - a.1) * u.0), |b| b.abs()).unwrap();
        let side = (bend.abs() >= ASIDE).then_some(if bend > 0.0 { "left" } else { "right" });
        let lane = side.filter(|_| (a.1 - hoop.1).abs() >= WING).map(|side| {
            let own = (a.1 - hoop.1) * if hoop.0 < 14.0 { 1.0 } else { -1.0 } > 0.0; // ゴールに向かって左側から始めた
            if own == (side == "left") { "base" } else { "middle" }
        });
        let on = least(paths.rivals(attack.team).filter_map(|k| Some((dist(k.at(t)?, a), k.id))), |x| *x).map(|x| x.1);
        let base = if hoop.0 < 14.0 { 0.0 } else { 28.0 };
        out.push(Drive {
            t: round(t, 2), end: round(end, 2), id: me.id, team: me.team, side, lane,
            paint: way[first..=last].iter().any(|(_, p)| (p.0 - base).abs() <= PAINT.0 && (p.1 - hoop.1).abs() <= PAINT.1),
            help: way[..=last].iter().skip(first + 3).any(|&(s, p)| paths.rivals(attack.team).any(|k| Some(k.id) != on && k.at(s).is_some_and(|q| dist(p, q) <= HELPED))),
            kick: possession.moves.iter().any(|m| m.pass() && m.from == me.id && t < m.t && m.t <= end + 1.0),
            finish: shots.iter().any(|s| s.id == Some(me.id) && t < s.t && s.t <= end + 1.5),
        });
    }
    out
}

/// 打ち方。rim: ゴール下 / catch: 受けてすぐ / dribble: 自分で運んでから / None: 誰がどう持ったか分からない
fn style(shot: &Shot, possession: &Possession, paths: &Paths, hoop: P) -> Option<&'static str> {
    if dist(shot.place(), hoop) <= 2.5 {
        return Some("rim");
    }
    let me = paths.find(shot.id)?;
    let got = caught(me.id, shot.t, &possession.moves, shot.t - 30.0);
    if let Some(got) = got.filter(|g| shot.t - g.end <= QUICK) {
        return Some(if me.at(got.end).is_some_and(|p| dist(p, shot.place()) <= 1.5) { "catch" } else { "dribble" });
    }
    (got.is_some() || possession.holds.iter().any(|h| h.id == me.id && h.start <= shot.t && shot.t - h.end <= 1.0)).then_some("dribble")
}

/// 攻撃を終わらせた人と、その時刻。打てば打った人、失えば失った人。
fn finisher(attack: &Attack, last: Option<&Shot>, holds: &[Hold], paths: &Paths) -> (Option<i64>, f64) {
    match last {
        Some(s) => (paths.find(s.id).map(|k| k.id), s.t),
        None => (holds.iter().rfind(|h| paths.team(h.id) == Some(attack.team) && attack.near(h.start, 0.3)).map(|h| h.id), attack.end),
    }
}

struct Scene<'a> {
    attack: &'a Attack,
    last: Option<&'a Shot>,
    /// その前のシュート。攻撃が切れていても、同じチームのもの
    before: Option<&'a Shot>,
    who: Option<i64>,
    t: f64,
    screens: &'a [Screen],
    runs: &'a [Drive],
    possession: &'a Possession,
    paths: &'a Paths<'a>,
    hoop: P,
    half: bool,
}

/// 攻撃の種類。終わらせた人が、どうやってその形になったかで決める。
fn kind(s: &Scene) -> &'static str {
    let (a, t, hoop) = (s.attack, s.t, s.hoop);
    if s.last.is_some_and(|x| x.free) {
        return FREE_THROW;
    }
    // 相手がはじいて攻撃が切れていても、同じチームが外した直後に打ち直していれば続きとみなす
    if s.last.zip(s.before).is_some_and(|(x, b)| !b.made() && x.t - b.end <= SECOND) {
        return "オフェンスリバウンド";
    }
    if !s.half && t - a.t <= FAST && (s.last.is_some() || a.result == "lost") {
        let first = s.possession.holds.iter().find(|h| s.paths.team(h.id) == Some(a.team) && h.end >= a.t);
        let p = first.and_then(|h| s.paths.get(h.id)?.at(h.start.max(a.t)));
        if p.is_some_and(|p| (p.0 - hoop.0).abs() > (14.0 - hoop.0).abs()) {
            return "トランジション";
        }
    }
    let Some(me) = s.paths.find(s.who) else { return "その他" };
    let got = caught(me.id, t, &s.possession.moves, a.t);
    let since = got.map_or(a.t, |g| g.end);
    for x in s.screens.iter().rev() {
        if x.t < a.t - 0.3 || x.t > t || t - x.end > USED {
            continue;
        }
        if x.user == me.id && x.end >= since - 0.5 {
            return "P&R ハンドラー";
        }
        if x.by == me.id && got.is_some_and(|g| g.from == x.user && g.t >= x.t) {
            return "P&R ロールマン";
        }
    }
    let drove = |d: &Drive| d.id == me.id && d.t >= since - 0.3;
    let Some(last) = s.last else {
        // 失った攻撃は、スクリーンのほかは決め手がない
        return if s.runs.iter().any(drove) { "ドライブ" } else { "その他" };
    };
    let rim = dist(last.place(), hoop) <= RIM;
    if let Some(got) = got {
        if handoff(got, s.paths) && t - since <= USED {
            return "ハンドオフ";
        }
        let then = me.at(since).map(|p| dist(p, hoop));
        if t - since <= QUICK && rim && me.at(since - 1.5).zip(then).is_some_and(|(p, then)| dist(p, hoop) - then >= CUT) {
            return "カット";
        }
        if t - since <= POST && rim && then.is_some_and(|d| d <= RIM) {
            return "インサイド";
        }
    }
    if s.runs.iter().any(|d| drove(d) && t - d.end <= QUICK) {
        return "ドライブ";
    }
    if got.is_some() && (t - since <= QUICK || still(me, since, t)) {
        return "スポットアップ";
    }
    let held: f64 = s.possession.holds.iter().filter(|h| h.id == me.id && h.end > since && h.start < t).map(|h| h.end.min(t) - h.start.max(since)).sum();
    if held >= KEEP { "1対1" } else { "その他" }
}

/// attacks に種類と終わらせた人などを、shots に打ち方を書き足し、ドライブの一覧を返す。
///
/// fixed: 人が直した種類。t は攻撃の真ん中の時刻
pub fn study(attacks: &mut [Attack], possession: &Possession, shots: &mut [Shot], screens: &[Screen], paths: &Paths, hoops: &[P], fixed: &[Named], half: bool, losses: &[(i64, i64, f64)]) -> Vec<Drive> {
    let possession = Possession { moves: joined(&filled(&possession.moves, &possession.holds, paths), paths), holds: possession.holds.clone() };
    let mut out = vec![];
    let mut last: [Option<usize>; 2] = [None, None]; // チームごとの、直前のシュート
    for (a, &hoop) in attacks.iter_mut().zip(hoops) {
        let own: Vec<usize> = (0..shots.len()).filter(|&n| a.near(shots[n].t, 0.01) && paths.find(shots[n].id).is_none_or(|k| k.team == a.team)).collect();
        let runs = drives(a, &possession, shots, paths, hoop);
        let end = own.last().copied();
        let (who, t) = finisher(a, end.map(|n| &shots[n]), &possession.holds, paths);
        for &n in &own {
            shots[n].style = style(&shots[n], &possession, paths, hoop);
        }
        let before = if own.len() > 1 { Some(own[own.len() - 2]) } else { last[a.team] };
        last[a.team] = end.or(last[a.team]);
        let said = a.said(fixed).filter(|s| !s.is_empty());
        let kind = match said {
            Some(s) => s.to_string(),
            None => kind(&Scene { attack: a, last: end.map(|n| &shots[n]), before: before.map(|n| &shots[n]), who, t, screens, runs: &runs, possession: &possession, paths, hoop, half }).to_string(),
        };
        a.gone = losses.iter().find(|l| l.2 == a.end && paths.team(l.0) == Some(a.team)).map(|l| [l.0, l.1]);
        (a.who, a.kind, a.fixed) = (who, kind, said.is_some());
        a.shots = own.iter().map(|&n| shots[n].t).collect();
        a.unsure = own.iter().any(|&n| shots[n].result().is_none());
        out.extend(runs);
    }
    out
}

/// ピリオドの始まりの一覧に足す。すぐ近くにあれば、それを消す。
pub fn periods(marks: &[f64], t: f64) -> Vec<f64> {
    let mut rest: Vec<f64> = marks.iter().copied().filter(|m| (m - t).abs() > 1.0).collect();
    if rest.len() == marks.len() {
        rest.push(round(t, 2));
        rest.sort_by(f64::total_cmp);
    }
    rest
}

#[cfg(test)]
pub(crate) mod tests {
    use anyhow::bail;
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode};
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;
    use crate::flight::tests::shot;
    use crate::scout::{goal, zone};
    use crate::server::{App, Setup};
    use crate::tactics::tests::{attack, go, holds, pass, screen, still, track};
    use crate::track::{HOOPS, Track};
    use crate::video::Media;

    const HOOP: P = HOOPS[0];

    /// 1 が path のとおりに動きながら、5秒までボールを持つ
    fn find(path: impl Fn(f64) -> P, others: Vec<Track>, hoop: P, moves: Vec<Move>, shots: &[Shot]) -> Vec<Drive> {
        let tracks = [vec![track(1, 0, 12.0, path)], others].concat();
        drives(&attack(0, 0.0, 8.0, "stop"), &Possession { holds: holds(&[(1, 0.0, 5.0)]), moves }, shots, &Paths::new(&tracks), hoop)
    }

    fn one(all: Vec<Drive>) -> Drive {
        assert_eq!(all.len(), 1);
        all.into_iter().next().unwrap()
    }

    #[test]
    fn sides_agree_with_the_shot_places() {
        // 正面から、ゴールに向かって左へふくらんで入る。打った場所の「左」と同じ側になる
        for (hoop, flip) in [(HOOP, 1.0), (HOOPS[1], -1.0)] {
            for (side, s, name) in [("left", 1.0, "左"), ("right", -1.0, "右")] {
                let d = one(find(|t| (hoop.0 + flip * (7.0 - 2.4 * t.min(2.0)), 7.5 + flip * s * 1.5 * t.min(2.0) / 2.0), vec![], hoop, vec![], &[]));
                assert_eq!((d.side, d.lane), (Some(side), None));
                assert!(zone((hoop.0 + flip, 7.5 + flip * s * 5.0), hoop, false).ends_with(name));
            }
        }
    }

    #[test]
    fn middle_and_baseline() {
        for (end, lane) in [((4.0, 7.5), "middle"), ((1.5, 10.0), "base")] { // 左45度から
            assert_eq!(one(find(go((6.5, 12.0), end, 1.0, 2.5), vec![], HOOP, vec![], &[])).lane, Some(lane));
        }
    }

    #[test]
    fn help_kick_and_finish() {
        let way = || go((7.5, 7.5), (3.0, 7.5), 1.0, 2.5);
        let (on, help) = (track(8, 1, 12.0, still(6.0, 7.5)), track(9, 1, 12.0, still(3.5, 8.0)));
        let d = one(find(way(), vec![on.clone(), help], HOOP, vec![pass(1, 2, 2.9, 3.2)], &[]));
        assert_eq!((d.side, d.paint, d.help, d.kick, d.finish), (None, true, true, true, false));
        let d = one(find(way(), vec![on], HOOP, vec![], &[shot(2.8, 1, 3.0, 7.5, Some("made"))]));
        assert_eq!((d.help, d.kick, d.finish), (false, false, true));
    }

    #[test]
    fn walking_or_stopping_outside_is_not_a_drive() {
        assert!(find(go((8.0, 7.5), (4.0, 7.5), 0.0, 5.0), vec![], HOOP, vec![], &[]).is_empty());
        assert!(find(go((13.0, 7.5), (8.0, 7.5), 1.0, 2.5), vec![], HOOP, vec![], &[]).is_empty());
    }

    /// 1 が 2 へ渡し、2 が終わらせる攻撃
    struct Play {
        two: Track,
        shots: Vec<Shot>,
        holds: Vec<Hold>,
        moves: Vec<Move>,
        screens: Vec<Screen>,
        half: bool,
        end: f64,
        result: &'static str,
        fixed: Vec<Named>,
    }

    fn play(two: impl Fn(f64) -> P, shots: Vec<Shot>) -> Play {
        Play {
            two: track(2, 0, 12.0, two), holds: holds(&[(1, 0.0, 3.0), (2, 3.5, shots.last().map_or(6.0, |s| s.t))]), shots,
            moves: vec![pass(1, 2, 3.0, 3.5)], screens: vec![], half: true, end: 8.0, result: "made", fixed: vec![],
        }
    }

    impl Play {
        /// 種類、終わらせた人、打ち方
        fn find(mut self) -> (String, Option<i64>, Vec<Option<&'static str>>) {
            let tracks = [track(1, 0, 12.0, still(8.0, 3.0)), self.two, track(3, 1, 12.0, still(1.0, 1.0))];
            let mut a = [attack(0, 0.0, self.end, self.result)];
            study(&mut a, &Possession { holds: self.holds, moves: self.moves }, &mut self.shots, &self.screens, &Paths::new(&tracks), &[HOOP], &self.fixed, self.half, &[]);
            let [a] = a;
            (a.kind, a.who, self.shots.iter().map(|s| s.style).collect())
        }

        fn kind(self) -> String {
            self.find().0
        }
    }

    /// 2 が決めたシュート
    fn made(t: f64, x: f64, y: f64) -> Vec<Shot> {
        vec![shot(t, 2, x, y, Some("made"))]
    }

    #[test]
    fn spot_up_and_isolation() {
        assert_eq!(play(still(8.0, 11.0), made(4.5, 8.0, 11.0)).find(), ("スポットアップ".into(), Some(2), vec![Some("catch")]));
        assert_eq!(play(go((8.0, 11.0), (6.0, 9.0), 4.0, 7.0), made(7.5, 6.0, 9.0)).find(), ("1対1".into(), Some(2), vec![Some("dribble")]));
    }

    #[test]
    fn cut_drive_and_handoff() {
        assert_eq!(play(go((7.0, 12.0), (2.5, 8.0), 2.0, 3.5), made(4.0, 2.5, 8.0)).find(), ("カット".into(), Some(2), vec![Some("rim")]));
        assert_eq!(play(go((7.0, 11.0), (2.5, 8.0), 5.0, 6.5), made(6.8, 2.5, 8.0)).kind(), "ドライブ");
        assert_eq!(play(still(8.0, 4.0), made(4.5, 8.0, 4.0)).kind(), "ハンドオフ");
    }

    #[test]
    fn pick_and_roll() {
        let used = vec![screen(4.0, 4.5, 1, 2)];
        assert_eq!(Play { screens: used, ..play(go((8.0, 11.0), (6.0, 9.0), 4.0, 6.0), made(6.5, 6.0, 9.0)) }.kind(), "P&R ハンドラー");
        let rolled = |t, end| Play { screens: vec![screen(t, end, 2, 1)], ..play(still(3.0, 8.0), made(4.0, 3.0, 8.0)) }.kind();
        assert_eq!(rolled(2.0, 2.5), "P&R ロールマン");
        assert_eq!(rolled(5.0, 5.5), "インサイド");
    }

    #[test]
    fn standing_still_is_a_spot_up_even_after_a_pause() {
        assert_eq!(play(still(8.0, 11.0), made(6.3, 8.0, 11.0)).kind(), "スポットアップ");
        assert_eq!(play(still(8.0, 11.0), made(7.9, 8.0, 11.0)).kind(), "1対1");
    }

    #[test]
    fn pass_touched_by_a_defender_or_missing_from_the_list() {
        let touched = vec![Move { kind: "turnover", ..pass(1, 3, 3.0, 3.2) }, Move { kind: "turnover", ..pass(3, 2, 3.3, 3.5) }];
        for moves in [touched, vec![]] {
            assert_eq!(Play { moves, ..play(still(8.0, 11.0), made(4.5, 8.0, 11.0)) }.kind(), "スポットアップ");
        }
    }

    #[test]
    fn free_throw() {
        assert_eq!(play(still(5.8, 7.5), vec![Shot { free: true, ..shot(4.5, 2, 5.8, 7.5, Some("made")) }]).kind(), "フリースロー");
    }

    #[test]
    fn second_chance() {
        assert_eq!(play(still(3.0, 8.0), vec![shot(4.0, 2, 3.0, 8.0, Some("miss")), shot(6.0, 2, 3.0, 8.0, Some("made"))]).kind(), "オフェンスリバウンド");
    }

    #[test]
    fn transition_only_on_a_full_court() {
        let run = |half| Play { holds: holds(&[(2, 0.0, 5.0)]), moves: vec![], end: 6.0, half, ..play(go((24.0, 7.5), (3.0, 7.5), 0.0, 5.0), made(5.0, 3.0, 7.5)) }.kind();
        assert_eq!(run(false), "トランジション");
        assert_ne!(run(true), "トランジション");
    }

    #[test]
    fn lost_ball_and_manual_type() {
        let (kind, who, _) = Play { result: "lost", ..play(still(8.0, 11.0), vec![]) }.find();
        assert_eq!((&kind[..], who), ("その他", Some(2)));
        let fixed = vec![Named { t: 4.0, name: "カット".into() }];
        assert_eq!(Play { fixed, ..play(still(8.0, 11.0), made(4.5, 8.0, 11.0)) }.kind(), "カット");
    }

    /// 走って奪われた攻撃は失ったと数え、立ったまま渡したチェックボールは数えない
    #[test]
    fn table_counts_the_same_losses_as_the_player_stats() {
        for (far, gone) in [(6.0, Some([1, 3])), (0.1, None)] {
            let tracks = [track(1, 0, 12.0, still(6.0, 7.5)), track(3, 1, 12.0, go((6.5, 7.5), (6.5 + far, 7.5), 5.0, 7.0))];
            let (possession, paths) = (Possession { holds: holds(&[(1, 0.0, 5.0), (3, 5.2, 11.0)]), moves: vec![] }, Paths::new(&tracks));
            let mut all = crate::tactics::attacks(&tracks, &possession, &[], &[]);
            let hoops: Vec<P> = all.iter().map(|a| goal(a, &[], &paths, true)).collect();
            let losses = crate::tactics::losses(&paths, &possession.holds, &all);
            study(&mut all, &possession, &mut [], &[], &paths, &hoops, &[], true, &losses);
            assert_eq!(all.iter().map(|a| a.gone).collect::<Vec<_>>(), [gone, None]);
        }
    }

    /// 解析の終わった映像を開いたサーバー。1 が8秒までボールを持っている
    pub struct Desk {
        router: axum::Router,
        wait: tokio::runtime::Runtime,
        dir: tempfile::TempDir,
    }

    fn open(root: &std::path::Path) -> axum::Router {
        let media = Media { open: |_| bail!("使わない"), stream: |_| bail!("使わない"), cut: |_, _, _| bail!("使わない") };
        let setup = Setup { root: root.into(), filming: false, password: None, secure: false, media, detect: || bail!("使わない"), numbers: || bail!("使わない") };
        App::new(setup, Some(root.join("in.mp4"))).unwrap().router()
    }

    impl Desk {
        pub fn new(tracks: &[Track]) -> Desk {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("in.mp4"), "x").unwrap();
            let mut desk = Desk { router: open(dir.path()), wait: tokio::runtime::Runtime::new().unwrap(), dir };
            let corners = json!({ "image": [[100, 100], [500, 100], [500, 340], [100, 340]], "court": [[0, 0], [11, 0], [11, 15], [0, 15]], "half": true, "size": [640, 360] });
            desk.post("/api/calibrate", corners).unwrap();
            // 位置合わせで保存されたファイルに、解析の結果を書き足して開き直す
            let store = std::fs::read_dir(desk.dir.path().join("data")).unwrap().next().unwrap().unwrap().path();
            let mut saved: Value = serde_json::from_slice(&std::fs::read(&store).unwrap()).unwrap();
            let [_, x, y] = tracks.iter().find(|k| k.id == 1).unwrap().points[0];
            let ball: Vec<Value> = (0..=80).map(|n| json!([n as f64 / 10.0, 0.0, 0.0, 1.0, [[x, y, 0.0]]])).collect();
            saved["result"] = json!({ "tracks": tracks, "ball": ball, "flights": [] });
            std::fs::write(&store, saved.to_string()).unwrap();
            desk.router = open(desk.dir.path());
            desk
        }

        fn post(&self, to: &str, body: Value) -> Result<Value, StatusCode> {
            let request = Request::post(to).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
            self.wait.block_on(async {
                let reply = self.router.clone().oneshot(request).await.unwrap();
                let status = reply.status();
                let body = to_bytes(reply.into_body(), usize::MAX).await.unwrap();
                if status.is_success() { Ok(serde_json::from_slice(&body).unwrap()) } else { Err(status) }
            })
        }

        pub fn edit(&self, e: Value) -> Result<Value, StatusCode> {
            self.post("/api/edit", e)
        }
    }

    fn desk() -> Desk {
        Desk::new(&[track(1, 0, 12.0, still(8.0, 7.5)), track(3, 1, 12.0, still(7.0, 7.5))])
    }

    #[test]
    fn type_can_be_fixed_and_returned() {
        let desk = desk();
        let fix = |name: &str| desk.edit(json!({ "op": "type", "t": 1, "name": name })).unwrap();
        let kind = |r: &Value| (r["attacks"][0]["type"].as_str().unwrap().to_string(), r["attacks"][0]["fixed"].as_bool().unwrap());
        assert_eq!(kind(&fix("カット")), ("カット".into(), true));
        let r = fix("ドライブ");
        assert_eq!((kind(&r), r["result"]["types"].as_array().unwrap().len()), (("ドライブ".into(), true), 1));
        assert_eq!(kind(&fix("")), ("その他".into(), false));
        assert_eq!(kind(&desk.edit(json!({ "op": "undo" })).unwrap()), ("ドライブ".into(), true));
        for (t, name) in [(1, "ない種類"), (99, "カット")] {
            assert_eq!(desk.edit(json!({ "op": "type", "t": t, "name": name })), Err(StatusCode::BAD_REQUEST));
        }
    }

    #[test]
    fn periods_are_added_and_removed() {
        let desk = desk();
        let mark = |t: f64| desk.edit(json!({ "op": "period", "t": t })).map(|r| r["result"]["periods"].clone());
        mark(600.0).unwrap();
        assert_eq!(mark(300.0).unwrap(), json!([300.0, 600.0]));
        assert_eq!(mark(600.0).unwrap(), json!([300.0]));
        assert_eq!(mark(0.0), Err(StatusCode::BAD_REQUEST));
    }
}
