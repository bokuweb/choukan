//! スクリーン、攻撃ごとのまとめ、選手別・チーム別のスタッツ。
//!
//! どちらも保存せず、軌跡・保持者・シュートから毎回求めるので、番号やチームの手修正に追従する。
use std::collections::HashMap;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::ball::{Hold, Move, Possession};
use crate::flight::Shot;
use crate::num::{dist, least, round};
use crate::track::{Named, Path, Paths, STEP, Track, teams};

const TOUCH: f64 = 1.2; // m。スクリーナーと守る人の間隔
const STILL: f64 = 1.5; // m/秒。壁になる瞬間のスクリーナーの速さ
const HOLD: f64 = 0.3; // 秒。守る人の横にいる時間
const USE: f64 = 2.0; // m。ボールを持つ人がスクリーナーの横を通る間隔
const DRIVE: f64 = 1.5; // m/秒。横を抜けるときの、ボールを持つ人の速さ
const REBOUND: f64 = 3.0; // 秒。シュートのあと、こぼれ球を争っているとみなす時間
const LONG: f64 = 3.0; // 秒。これより短い軌跡は使わない
const SETTLED: f64 = 1.0; // 秒。これだけ持っていれば、リバウンドの競り合いは終わったとみなす
const BESIDE: f64 = 1.5; // m。止まった味方の、すぐ横を抜けたとみなす間隔
const OPENED: f64 = 1.5; // m。壁で遅れた守る人との間隔が、これだけ開く
const BRIEF: f64 = 2.5; // 秒。シュートもパスもなくこれより短い保持は、こぼれ球や、再開前に相手へ渡すチェックボールとみなす
const GRAB: f64 = 0.5; // 秒。相手がリバウンドを取ったとみなす保持
const KEPT: f64 = 0.8; // 秒。奪ったとみなす保持
const PAUSE: f64 = 10.0; // 秒。同じチームが続けて持っても、これだけ空けば別の攻撃とみなす
const LOST: f64 = 3.0; // 秒。この間に相手が持てば、ボールを失ったとみなす
const GRIP: f64 = 0.25; // 秒。リバウンドを取ったとみなす保持。これより短いのは、弾いただけのことが多い
const LOOSE: f64 = 3.0; // 秒。外れてからこの間に持った人を、リバウンドを取った人とみなす
const GOING: f64 = 5.0; // 秒。これより短い攻撃は、再開前の受け渡しと区別できない
const SNATCH: f64 = 1.0; // 秒。失ってから相手が持つまで。これより長ければ、シュートや外に出たボールのことが多い
const RAN: f64 = 3.0; // m。取った人が、2秒でこれだけ動けば、奪って攻めに出たとみなす
const MARK: f64 = 3.0; // m。守る人が、ボールを持つ人についている距離

#[derive(Clone, Debug, Serialize)]
pub struct Screen {
    pub t: f64,
    pub end: f64,
    pub by: i64,
    #[serde(rename = "for")]
    pub user: i64,
    pub on: i64,
    pub x: f64,
    pub y: f64,
    /// roll / pop
    pub kind: Option<&'static str>,
    pub switch: bool,
    /// そのあと打った人、受けた人。self / mate / other
    pub then: Option<&'static str>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Attack {
    pub team: usize,
    pub t: f64,
    pub end: f64,
    /// 決まれば made、最後のシュートを外せば miss、成否が分からなければ unknown、打たずに相手へ渡れば lost、止まれば stop
    pub result: &'static str,
    pub points: i64,
    pub tries: usize,
    /// 手で確かめていない推定を含む
    pub auto: bool,
    pub passes: usize,
    pub screens: usize,
    /// [失った人, 取った人]。チェックボールなど、失ったと言えないものは None
    pub gone: Option<[i64; 2]>,
    pub who: Option<i64>,
    #[serde(rename = "type")]
    pub kind: String,
    /// 種類を人が直した
    pub fixed: bool,
    pub shots: Vec<f64>,
    pub unsure: bool,
    pub plays: Vec<&'static str>,
    pub name: String,
}

impl Attack {
    /// この攻撃に人が付けた名前や種類。最後に付けたものを使う
    pub fn said<'a>(&self, names: &'a [Named]) -> Option<&'a str> {
        names.iter().rev().find(|n| self.t <= n.t && n.t <= self.end).map(|n| n.name.as_str())
    }

    pub fn near(&self, t: f64, slack: f64) -> bool {
        self.t - slack <= t && t <= self.end + slack
    }
}

fn steps(hold: &Hold) -> Vec<f64> {
    ((hold.start / STEP).ceil() as i64..=(hold.end / STEP).floor() as i64).map(|n| n as f64 * STEP).collect()
}

/// ボールを持つ人へのスクリーン(オンボール)。
///
/// 味方が、ボールを持つ人についている相手の横でほぼ止まり、ボールを持つ人がその味方を追い越した場面。
/// 追い越したあと守る人が付いていけたかどうかは問わない。シュートの直後は、リバウンドの競り合いと区別できないので除く。
pub fn screens(tracks: &[Track], holds: &[Hold], shots: &[Shot]) -> Vec<Screen> {
    // 短い軌跡や、人の陰で時々見つかるだけの軌跡は、1人を二重に検出したものが多い
    let long = |k: &Track| k.points[k.points.len() - 1][0] - k.points[0][0];
    let dense = |k: &Track| k.points.len() as f64 / long(k).max(1.0);
    let usual = tracks.iter().filter(|k| !k.points.is_empty()).map(dense).fold(0.0, f64::max);
    let players = Paths::new(tracks.iter().filter(|k| !k.points.is_empty() && long(k) >= LONG && dense(k) >= usual / 2.0));
    // 時刻tに、ボールを持つ人についている相手
    let guard = |ball: &Path, t: f64| {
        let b = ball.at(t)?;
        let (gap, id) = least(players.rivals(ball.team).filter_map(|r| Some((dist(r.at(t)?, b), r.id))), |x| *x)?;
        (gap <= MARK).then_some(id)
    };
    let mut out = vec![];
    for hold in holds {
        let Some(ball) = players.get(hold.id) else { continue };
        let steps = steps(hold);
        for mate in players.iter().filter(|m| m.id != ball.id && m.team == ball.team) {
            let mut add = |t: f64, end: f64, used: f64, on: i64| {
                let (x, y) = mate.at(used).unwrap();
                out.push(Screen { t: round(t, 2), end: round(end, 2), by: mate.id, user: ball.id, on, x: round(x, 2), y: round(y, 2), kind: None, switch: false, then: None });
            };
            if let Some((used, rival)) = opened(ball, mate, &players, hold) {
                // シュートのあとに持ち直して落ち着いていれば、リバウンドの競り合いではない
                if !shots.iter().any(|s| s.t <= used && used <= s.end + REBOUND && hold.start < s.end) {
                    add(used, used, used, rival);
                }
            }
            for rival in players.rivals(ball.team) {
                let beside = |t: &f64| {
                    let (p, q, b) = (mate.at(*t)?, rival.at(*t)?, ball.at(*t)?);
                    Some(dist(p, q) <= TOUCH && dist(p, b) <= 4.0)
                };
                for run in split(steps.iter().copied().filter(|t| beside(t) == Some(true)), 0.25) {
                    let (first, last) = (run[0], run[run.len() - 1]);
                    let slow = run.iter().filter_map(|&t| mate.speed(t)).fold(f64::INFINITY, f64::min);
                    if last - first < HOLD - 1e-6 || slow > STILL {
                        continue;
                    }
                    // 守る人が壁に当たるのは、ボールを持つ人が抜けた少しあとになることもある
                    let Some(used) = overtakes(ball, mate, (first - 1.0).max(hold.start), (last + 0.6).min(hold.end)) else { continue };
                    if guard(ball, used) != Some(rival.id) && guard(ball, used - 0.5) != Some(rival.id) {
                        continue;
                    }
                    if shots.iter().any(|s| s.t <= used && used <= s.end + REBOUND) {
                        continue;
                    }
                    let start = first.min(used);
                    add(start, used.max(start), used, rival.id);
                }
            }
        }
    }
    out.sort_by(|a, b| a.t.total_cmp(&b.t));
    let mut kept: Vec<Screen> = vec![];
    for s in out {
        // 同じ壁を、守る人の入れ替わりなどで二度数えない
        if !kept.iter().any(|k| s.by == k.by && s.t - k.end <= 1.0) {
            kept.push(s);
        }
    }
    kept
}

/// 守る人が壁に触れず回り込んだ場面。止まった味方のすぐ横を抜けた直後に、ついていた相手との間隔が大きく開く。
fn opened(ball: &Path, mate: &Path, players: &Paths, hold: &Hold) -> Option<(f64, i64)> {
    let gap = |k: &Path, t: f64| Some(dist(k.at(t)?, ball.at(t)?));
    let (near, used) = least(steps(hold).into_iter().filter_map(|t| Some((gap(mate, t)?, t))), |x| x.0)?;
    let slow = [-0.4, -0.2, 0.0, 0.2].iter().filter_map(|d| mate.speed(used + d)).fold(f64::INFINITY, f64::min);
    if used - hold.start < SETTLED || near > BESIDE || slow > STILL || ball.speed(used).unwrap_or(0.0) < DRIVE {
        return None;
    }
    players.rivals(ball.team).find(|rival| {
        let gaps = |at: &[f64]| at.iter().filter_map(|d| gap(rival, used + d)).collect::<Vec<_>>();
        let (before, after) = (gaps(&[-1.0, -0.8, -0.6, -0.4]), gaps(&[0.2, 0.4, 0.6, 0.8, 1.0]));
        let low = before.iter().copied().fold(f64::INFINITY, f64::min);
        !after.is_empty() && low <= BESIDE && after.iter().copied().fold(f64::NEG_INFINITY, f64::max) - low >= OPENED
    }).map(|rival| (used, rival.id))
}

/// 続いている時刻ごとに分ける。
pub fn split(times: impl IntoIterator<Item = f64>, gap: f64) -> Vec<Vec<f64>> {
    let mut runs: Vec<Vec<f64>> = vec![];
    for t in times {
        match runs.last_mut() {
            Some(r) if t - r[r.len() - 1] <= gap => r.push(t),
            _ => runs.push(vec![t]),
        }
    }
    runs
}

/// ボールを持つ人が、味方のすぐ横を自分から動いて追い越した時刻。
fn overtakes(ball: &Path, mate: &Path, start: f64, end: f64) -> Option<f64> {
    let mut t = start;
    while t <= end {
        if let (Some(a), Some(b), Some(c), Some(p)) = (ball.at(t - 0.4), ball.at(t), ball.at(t + 0.4), mate.at(t)) {
            let way = (c.0 - a.0, c.1 - a.1);
            let ahead = |q: (f64, f64)| (p.0 - q.0) * way.0 + (p.1 - q.1) * way.1; // 進む向きで、味方がまだ前にいるか
            if dist(b, p) <= USE && dist(a, c) >= DRIVE * 0.8 && ahead(a) > 0.0 && ahead(c) <= 0.0 {
                return Some(t);
            }
        }
        t += STEP;
    }
    None
}

/// start にボールを取った人が、そのあと2秒で RAN 以上動いたか。再開前に立ったまま受け取るチェックボールと分ける。
fn took_off(path: &Path, start: f64) -> bool {
    let way: Vec<_> = (0..9).filter_map(|n| path.at(start + 0.25 * n as f64)).collect();
    way.windows(2).map(|w| dist(w[0], w[1])).sum::<f64>() >= RAN
}

struct Spell {
    team: usize,
    start: f64,
    until: f64,
    held: f64,
    shots: Vec<usize>,
    over: bool,
}

/// 1チームが続けてボールを持った区間。攻撃側のリバウンドのあとは同じ攻撃とし、得点が入れば終わる。
pub fn attacks(tracks: &[Track], possession: &Possession, shots: &[Shot], screens: &[Screen]) -> Vec<Attack> {
    let (team, paths) = (teams(tracks), Paths::new(tracks));
    let of = |id: i64| team.get(&id).copied();
    let mut events: Vec<(f64, f64, Option<i64>, Option<usize>)> = possession.holds.iter().map(|h| (h.start, h.end, Some(h.id), None))
        .chain(shots.iter().enumerate().map(|(n, s)| (s.t, s.end, s.id, Some(n)))).collect();
    events.sort_by(|a, b| (a.0, a.3.is_some()).partial_cmp(&(b.0, b.3.is_some())).unwrap());
    let mut out: Vec<Spell> = vec![];
    for (start, end, id, shot) in events {
        let Some(side) = id.and_then(of).or_else(|| shot.and(out.last()).map(|a| a.team)) else { continue };
        if out.last().is_none_or(|a| a.team != side || a.over) {
            out.push(Spell { team: side, start, until: end, held: 0.0, shots: vec![], over: false });
        }
        let a = out.last_mut().unwrap();
        a.until = a.until.max(end);
        match shot {
            Some(n) => {
                a.shots.push(n);
                a.over = shots[n].made();
            }
            None => a.held += end - start,
        }
    }
    let mut whole: Vec<Spell> = vec![];
    for a in out {
        let passed = possession.moves.iter().any(|m| m.pass() && of(m.from) == Some(a.team) && a.start <= m.t && m.t <= a.until);
        // 打たれる前に奪って走り出していれば、すぐ取り返されても1回の攻撃
        let stolen = whole.last().is_some_and(|last| last.team != a.team && last.shots.is_empty()) && a.held >= KEPT
            && possession.holds.iter().find(|h| paths.team(h.id) == Some(a.team) && h.start >= a.start).is_some_and(|h| took_off(paths.get(h.id).unwrap(), h.start));
        let brief = a.shots.is_empty() && !passed && !stolen && a.held < BRIEF;
        match whole.last_mut() {
            Some(last) if brief => {
                if last.team != a.team && !last.shots.is_empty() && a.held >= GRAB {
                    last.over = true; // 外したあとに相手が取ったので、次に持っても新しい攻撃
                }
            }
            _ if brief => {}
            Some(last) if last.team == a.team && !last.over && a.start - last.until <= PAUSE => {
                last.until = last.until.max(a.until);
                last.held += a.held;
                last.shots.extend(a.shots);
                last.over = a.over;
            }
            _ => whole.push(a),
        }
    }
    whole.iter().enumerate().map(|(n, a)| {
        let inside = |t: f64| a.start <= t && t <= a.until;
        let result = match a.shots.last().map(|&n| shots[n].result()) {
            Some(Some("made")) => "made",
            Some(Some(_)) => "miss",
            Some(None) => "unknown",
            None if whole.get(n + 1).is_some_and(|b| b.team != a.team && b.start - a.until <= LOST) => "lost",
            None => "stop",
        };
        Attack {
            team: a.team, t: round(a.start, 2), end: round(a.until, 2), result,
            points: a.shots.iter().filter(|&&n| shots[n].made()).map(|&n| shots[n].points).sum(), tries: a.shots.len(),
            auto: a.shots.iter().any(|&n| shots[n].mark.is_none()),
            passes: possession.moves.iter().filter(|m| m.pass() && of(m.from) == Some(a.team) && inside(m.t)).count(),
            screens: screens.iter().filter(|s| of(s.by) == Some(a.team) && inside(s.t)).count(),
            gone: None, who: None, kind: String::new(), fixed: false, shots: vec![], unsure: false, plays: vec![], name: String::new(),
        }
    }).collect()
}

/// 味方どうしのパスの本数 [出した人, 受けた人, 本数] を、多い順に
pub fn links(moves: &[Move]) -> Vec<(i64, i64, usize)> {
    let mut count: HashMap<(i64, i64), usize> = HashMap::new();
    for m in moves.iter().filter(|m| m.pass()) {
        *count.entry((m.from, m.to)).or_default() += 1;
    }
    let mut out: Vec<_> = count.into_iter().map(|((a, b), n)| (a, b, n)).collect();
    out.sort_by_key(|&(a, b, n)| (std::cmp::Reverse(n), a, b));
    out
}

/// 打てずに相手へ渡った攻撃 (失った人, 取った人, 時刻)。
///
/// 保持者が相手に移るたびに数えると、守る人がボールに触れただけの所や、再開前に立ったまま渡すチェックボールまで入る。
/// 続いていた攻撃が途切れ、取った人がすぐ動き出した場面だけを数える。
pub fn losses(paths: &Paths, holds: &[Hold], attacks: &[Attack]) -> Vec<(i64, i64, f64)> {
    let held = |x: &Attack| holds.iter().filter(|h| paths.team(h.id) == Some(x.team) && x.t - 0.01 <= h.start && h.start <= x.end).collect::<Vec<_>>();
    attacks.windows(2).filter_map(|w| {
        let (a, b) = (&w[0], &w[1]);
        if a.result != "lost" || b.team == a.team || a.end - a.t < GOING {
            return None;
        }
        let (mine, theirs) = (held(a), held(b));
        let (mine, theirs) = (mine.last()?, theirs.first()?);
        (theirs.start - mine.end <= SNATCH && took_off(paths.get(theirs.id)?, theirs.start)).then_some((mine.id, theirs.id, a.end))
    }).collect()
}

/// 速さの上の方の値(m/秒)。1秒ごとの平均で、上から0.5%の所。番号の入れ替わりで一瞬だけ跳ぶことがあるので、最大値は使わない。
pub fn fastest(points: &[[f64; 3]]) -> f64 {
    let (mut speeds, mut j) = (vec![], 0);
    for (i, p) in points.iter().enumerate() {
        j = j.max(i);
        while j + 1 < points.len() && points[j][0] - p[0] < 1.0 - 0.02 && points[j + 1][0] - points[j][0] <= 0.35 {
            j += 1;
        }
        let long = points[j][0] - p[0];
        if (1.0 - 0.02..=1.0 + 0.35).contains(&long) {
            speeds.push((p[1] - points[j][1]).hypot(p[2] - points[j][2]) / long);
        }
    }
    speeds.sort_by(f64::total_cmp);
    if speeds.len() >= 10 { speeds[(speeds.len() as f64 * (1.0 - 0.005)) as usize] } else { 0.0 }
}

/// 外れたあと、最初に落ち着いて持った人の保持。弾いただけの人は数えない。
fn rebounder<'a>(shot: &Shot, following: Option<&Shot>, holds: &'a [Hold]) -> Option<&'a Hold> {
    let limit = (shot.end + LOOSE).min(following.map_or(f64::INFINITY, |s| s.t));
    holds.iter().find(|h| shot.end - 0.1 <= h.start && h.start <= limit && h.end - h.start >= GRIP - 1e-6)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Row {
    pub points: i64,
    pub made: i64,
    pub tries: i64,
    pub unknown: i64,
    /// 手で確かめていない推定を含む数
    pub auto: i64,
    pub near_made: i64,
    pub near_tries: i64,
    pub far_made: i64,
    pub far_tries: i64,
    /// フリースローはここだけに数え、シュートの本数と成功率には入れない
    pub free_made: i64,
    pub free_tries: i64,
    pub assists: i64,
    pub passes: i64,
    pub turnovers: i64,
    pub steals: i64,
    pub rebounds: i64,
    pub offensive: i64,
    pub defensive: i64,
    pub screens: i64,
    pub held: f64,
    pub distance: f64,
    pub seconds: f64,
    pub top: f64,
    pub rate: Option<f64>,
    pub near_rate: Option<f64>,
    pub far_rate: Option<f64>,
    pub worth: Option<f64>,
    pub pace: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offensive_rate: Option<Option<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defensive_rate: Option<Option<f64>>,
}

fn share(n: i64, of: i64) -> Option<f64> {
    (of != 0).then(|| round(100.0 * n as f64 / of as f64, 1))
}

impl Row {
    fn join(&mut self, o: &Row) {
        macro_rules! sum { ($($f:ident)*) => { $(self.$f += o.$f;)* } }
        sum!(points made tries unknown auto near_made near_tries far_made far_tries free_made free_tries assists passes turnovers steals rebounds offensive defensive screens held distance seconds);
        self.top = self.top.max(o.top);
    }

    /// 割合は、成否の分からないシュートを除いて求める。
    fn finish(&mut self) {
        let known = self.near_tries + self.far_tries;
        self.rate = share(self.made, known);
        self.near_rate = share(self.near_made, self.near_tries);
        self.far_rate = share(self.far_made, self.far_tries);
        self.worth = (known != 0).then(|| round((self.points - self.free_made) as f64 / known as f64, 2));
        self.pace = (self.seconds != 0.0).then(|| round(60.0 * self.distance / self.seconds, 1));
        for v in [&mut self.held, &mut self.distance, &mut self.seconds, &mut self.top] {
            *v = round(*v, 1);
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Stats {
    pub players: Map<String, Value>,
    pub teams: [Row; 2],
}

/// 選手別とチーム別の集計。
pub fn stats(tracks: &[Track], possession: &Possession, shots: &[Shot], screens: &[Screen], losses: &[(i64, i64, f64)]) -> Stats {
    let own: Vec<&Track> = tracks.iter().filter(|k| k.team >= 0).collect();
    let index: HashMap<i64, usize> = own.iter().enumerate().map(|(n, k)| (k.id, n)).collect();
    let mut rows: Vec<Row> = own.iter().map(|k| Row { distance: k.distance, seconds: k.seconds, top: fastest(&k.points), ..Row::default() }).collect();
    let mut add = |id: Option<i64>, f: &dyn Fn(&mut Row)| {
        if let Some(&n) = id.and_then(|id| index.get(&id)) {
            f(&mut rows[n]);
        }
    };
    for h in &possession.holds {
        add(Some(h.id), &|r| r.held += h.end - h.start);
    }
    for m in possession.moves.iter().filter(|m| m.pass()) {
        add(Some(m.from), &|r| r.passes += 1);
    }
    for &(lost, got, _) in losses {
        add(Some(lost), &|r| r.turnovers += 1);
        add(Some(got), &|r| r.steals += 1);
    }
    for s in screens {
        add(Some(s.by), &|r| r.screens += 1);
    }
    for (n, s) in shots.iter().enumerate() {
        let made = s.made() as i64;
        add(s.id, &|r| {
            r.tries += !s.free as i64;
            r.auto += s.mark.is_none() as i64;
            if s.result().is_none() {
                r.unknown += 1;
                return;
            }
            let (m, t) = if s.free { (&mut r.free_made, &mut r.free_tries) } else if s.far { (&mut r.far_made, &mut r.far_tries) } else { (&mut r.near_made, &mut r.near_tries) };
            *m += made;
            *t += 1;
            r.made += made * !s.free as i64;
            r.points += made * s.points;
        });
        if s.made() {
            // 2秒以内に味方から受けて決めたら、その味方のアシスト
            let given = possession.moves.iter().rfind(|m| m.pass() && Some(m.to) == s.id && (0.0..=2.0).contains(&(s.t - m.end)));
            if let Some(m) = given.filter(|_| !s.free) {
                add(Some(m.from), &|r| r.assists += 1);
            }
        } else if let Some(got) = s.result().and_then(|_| rebounder(s, shots.get(n + 1), &possession.holds)) {
            let team = |id: i64| index.get(&id).map(|&n| own[n].team);
            let same = s.id.and_then(team).zip(team(got.id)).map(|(a, b)| a == b);
            add(Some(got.id), &|r| {
                r.rebounds += 1;
                r.offensive += (same == Some(true)) as i64;
                r.defensive += (same == Some(false)) as i64;
            });
        }
    }
    let mut teams = [Row::default(), Row::default()];
    for (k, r) in own.iter().zip(&rows) {
        teams[k.team as usize].join(r);
    }
    rows.iter_mut().chain(&mut teams).for_each(Row::finish);
    for n in 0..2 {
        // 取れるはずだったリバウンドのうち、実際に取った割合
        let (o, d) = (teams[1 - n].offensive, teams[1 - n].defensive);
        let r = &mut teams[n];
        r.offensive_rate = Some(share(r.offensive, r.offensive + d));
        r.defensive_rate = Some(share(r.defensive, r.defensive + o));
    }
    Stats { players: own.iter().zip(rows).map(|(k, r)| (k.id.to_string(), serde_json::to_value(r).unwrap())).collect(), teams }
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::json;

    use super::*;
    use crate::flight::tests::shot;
    use crate::num::P;

    /// path: 時刻 -> (x, y)
    pub fn track(id: i64, team: i64, end: f64, path: impl Fn(f64) -> P) -> Track {
        let points = (0..=(end * 10.0).round() as i64).map(|n| n as f64 / 10.0).map(|t| [t, path(t).0, path(t).1]).collect();
        Track { id, team, name: String::new(), distance: 10.0, seconds: 0.0, points, rest: Default::default() }
    }

    pub fn still(x: f64, y: f64) -> impl Fn(f64) -> P {
        move |_| (x, y)
    }

    /// start から end までの間に、a から b へまっすぐ動く
    pub fn go(a: P, b: P, start: f64, end: f64) -> impl Fn(f64) -> P {
        move |t| {
            let w = ((t - start) / (end - start)).clamp(0.0, 1.0);
            (a.0 + (b.0 - a.0) * w, a.1 + (b.1 - a.1) * w)
        }
    }

    pub fn attack(team: usize, t: f64, end: f64, result: &'static str) -> Attack {
        Attack {
            team, t, end, result, points: 0, tries: 0, auto: false, passes: 0, screens: 0, gone: None, who: None, kind: String::new(),
            fixed: false, shots: vec![], unsure: false, plays: vec![], name: String::new(),
        }
    }

    pub fn holds(all: &[(i64, f64, f64)]) -> Vec<Hold> {
        all.iter().map(|&(id, start, end)| Hold { id, start, end }).collect()
    }

    pub fn pass(from: i64, to: i64, t: f64, end: f64) -> Move {
        Move { t, end, from, to, kind: "pass" }
    }

    pub fn screen(t: f64, end: f64, by: i64, user: i64) -> Screen {
        Screen { t, end, by, user, on: 3, x: 0.0, y: 0.0, kind: None, switch: false, then: None }
    }

    fn dribble(t: f64) -> P {
        (5.0 + 3.0 * (t.min(4.0) - 2.0).max(0.0), 7.0) // 2秒から右へ 3m/秒で抜ける
    }

    /// 守る人は壁に止められて遅れる
    fn chase() -> Track {
        track(3, 1, 6.0, |t| (5.2 + (t.min(4.0) - 2.6).max(0.0), 6.0))
    }

    /// 1 がボールを持って抜けるときのスクリーン (壁になった人, 使った人, 守る人)
    fn find(mate: Track, rival: Track, held: &[(i64, f64, f64)], shots: &[Shot]) -> Vec<(i64, i64, i64)> {
        screens(&[track(1, 0, 6.0, dribble), mate, rival], &holds(held), shots).iter().map(|s| (s.by, s.user, s.on)).collect()
    }

    const HELD: &[(i64, f64, f64)] = &[(1, 0.0, 5.0)];

    fn wall() -> Track {
        track(2, 0, 6.0, still(6.2, 6.1))
    }

    #[test]
    fn on_ball_screen() {
        assert_eq!(find(wall(), chase(), HELD, &[]), [(2, 1, 3)]);
    }

    #[test]
    fn not_a_screen() {
        assert!(find(track(2, 0, 6.0, |t| (6.2 + 2.0 * t, 6.1)), chase(), HELD, &[]).is_empty()); // 止まっていない
        assert!(find(track(2, 0, 6.0, still(3.9, 6.0)), chase(), HELD, &[]).is_empty()); // 抜ける側にいない
        assert!(find(track(2, 1, 6.0, still(6.2, 6.1)), chase(), HELD, &[]).is_empty()); // 相手チーム
        assert!(find(wall(), chase(), &[], &[]).is_empty()); // 誰も持っていない
    }

    #[test]
    fn flickering_duplicate_is_not_a_screener() {
        let mut mate = wall();
        mate.points = mate.points.into_iter().step_by(4).collect();
        assert!(find(mate, chase(), HELD, &[]).is_empty());
    }

    #[test]
    fn rebound_scramble_is_not_a_screen() {
        assert!(find(wall(), chase(), HELD, &[Shot { end: 1.0, ..shot(0.5, 1, 0.0, 0.0, None) }]).is_empty());
    }

    #[test]
    fn defender_goes_around_without_touching() {
        let mate = || track(2, 0, 6.0, still(6.5, 8.0));
        let around = || track(3, 1, 6.0, |t| (5.2 + 0.5 * (t.min(4.0) - 2.2).max(0.0), 5.8));
        assert_eq!(find(mate(), around(), HELD, &[]), [(2, 1, 3)]);
        assert!(find(mate(), track(3, 1, 6.0, |t| (dribble(t).0 - 0.2, 5.8)), HELD, &[]).is_empty()); // 遅れずに付いていった
        assert!(find(mate(), around(), &[(1, 1.8, 5.0)], &[]).is_empty()); // 受けた直後
    }

    #[test]
    fn holder_who_stays_is_not_using_a_screen() {
        assert!(screens(&[track(1, 0, 6.0, still(5.0, 7.0)), wall(), track(3, 1, 6.0, still(5.2, 6.0))], &holds(HELD), &[]).is_empty());
    }

    fn standing(all: &[(i64, i64)]) -> Vec<Track> {
        all.iter().map(|&(id, team)| track(id, team, 6.0, still(1.0, 1.0))).collect()
    }

    type Kept = (usize, f64, &'static str, i64, usize);

    /// 攻撃ごとの (チーム, 始まり, 結果, 得点, パス)。shots: (時刻, 打った人, 成否)、moves: (出した人, 受けた人, 時刻)
    fn split_up(tracks: &[Track], held: &[(i64, f64, f64)], shots: &[(f64, i64, Option<&str>)], moves: &[(i64, i64, f64)]) -> Vec<Kept> {
        let shots: Vec<Shot> = shots.iter().map(|&(t, id, guess)| shot(t, id, 0.0, 0.0, guess)).collect();
        let found = Possession { holds: holds(held), moves: moves.iter().map(|&(a, b, t)| pass(a, b, t, t + 0.5)).collect() };
        attacks(tracks, &found, &shots, &[]).iter().map(|a| (a.team, a.t, a.result, a.points, a.passes)).collect()
    }

    fn five() -> Vec<Track> {
        standing(&[(1, 0), (2, 0), (3, 1), (4, 1), (9, -1)])
    }

    #[test]
    fn made_shot_ends_the_attack() {
        let got = split_up(&five(), &[(1, 0.0, 3.0), (2, 3.5, 5.0), (2, 6.5, 6.8), (3, 8.0, 12.0)], &[(5.0, 2, Some("made"))], &[(1, 2, 3.0)]);
        assert_eq!(got, [(0, 0.0, "made", 2, 1), (1, 8.0, "stop", 0, 0)]);
    }

    #[test]
    fn offensive_rebound_continues() {
        let got = split_up(&five(), &[(1, 0.0, 3.0), (2, 4.5, 6.0), (3, 8.0, 12.0)], &[(3.0, 1, Some("miss")), (6.0, 2, None)], &[]);
        assert_eq!(got, [(0, 0.0, "unknown", 0, 0), (1, 8.0, "stop", 0, 0)]);
    }

    #[test]
    fn brief_defensive_rebound_splits_attacks() {
        let got = |end| split_up(&five(), &[(1, 0.0, 3.0), (3, 4.5, end), (1, 6.5, 10.0)], &[(3.0, 1, Some("miss"))], &[]);
        assert_eq!(got(5.5), [(0, 0.0, "miss", 0, 0), (0, 6.5, "stop", 0, 0)]);
        assert_eq!(got(4.6).len(), 1); // 触れただけ
    }

    #[test]
    fn quick_steal_that_is_lost_again_is_an_attack() {
        let held = [(1, 0.0, 6.0), (3, 6.3, 7.7), (1, 8.5, 12.0)];
        assert_eq!(split_up(&five(), &held, &[], &[]).len(), 1); // 立ったままなら、再開前に渡しただけ
        let runs = [track(1, 0, 12.0, still(1.0, 1.0)), track(3, 1, 12.0, |t| (1.0, 1.0 + 2.0 * (t - 6.0).max(0.0)))];
        let got: Vec<_> = split_up(&runs, &held, &[], &[]).iter().map(|a| (a.0, a.1, a.2)).collect();
        assert_eq!(got, [(0, 0.0, "lost"), (1, 6.3, "lost"), (0, 8.5, "stop")]);
    }

    #[test]
    fn check_ball_is_not_an_attack() {
        // 3は守る側。再開のため1へ渡す
        let got = split_up(&five(), &[(3, 0.0, 1.5), (1, 2.0, 6.0), (3, 7.0, 10.0)], &[], &[]);
        assert_eq!(got, [(0, 2.0, "lost", 0, 0), (1, 7.0, "stop", 0, 0)]);
    }

    #[test]
    fn links_count_passes_by_pair() {
        let moves = [(1, 2, "pass"), (2, 1, "pass"), (1, 2, "pass"), (2, 3, "turnover")].map(|(a, b, kind)| Move { kind, ..pass(a, b, 0.0, 0.0) });
        assert_eq!(links(&moves), [(1, 2, 2), (2, 1, 1)]);
    }

    fn count(shots: &[Shot]) -> Stats {
        let possession = Possession { holds: holds(&[(1, 0.0, 2.0), (2, 2.5, 3.5), (3, 5.0, 6.0)]), moves: vec![pass(1, 2, 2.0, 2.5)] };
        stats(&standing(&[(1, 0), (2, 0), (3, 1), (9, -1)]), &possession, shots, &[], &[])
    }

    fn by_two(mark: Option<&str>, guess: Option<&str>) -> Shot {
        Shot { end: 4.2, mark: mark.map(String::from), ..shot(3.5, 2, 0.0, 0.0, guess) }
    }

    fn row(s: &Stats, id: &str, keys: &[&str]) -> Value {
        keys.iter().map(|k| s.players[id].get(k).unwrap().clone()).collect()
    }

    #[test]
    fn made_gives_points_and_assist() {
        let s = count(&[by_two(None, Some("made"))]);
        assert_eq!(row(&s, "2", &["points", "made", "tries", "auto"]), json!([2, 1, 1, 1]));
        assert_eq!(row(&s, "1", &["assists", "passes"]), json!([1, 1]));
        assert_eq!(row(&s, "3", &["rebounds"]), json!([0]));
        assert_eq!([s.teams[0].points, s.teams[1].points], [2, 0]);
        assert!(!s.players.contains_key("9"));
    }

    #[test]
    fn manual_mark_wins_over_guess() {
        let s = count(&[by_two(Some("miss"), Some("made"))]);
        assert_eq!(row(&s, "2", &["points", "made", "tries", "auto"]), json!([0, 0, 1, 0]));
        assert_eq!((row(&s, "1", &["assists"]), row(&s, "3", &["rebounds"])), (json!([0]), json!([1])));
    }

    #[test]
    fn unknown_result_is_counted_apart() {
        let s = count(&[by_two(None, None)]);
        assert_eq!(row(&s, "2", &["points", "tries", "unknown"]), json!([0, 1, 1]));
        assert_eq!(row(&s, "3", &["rebounds"]), json!([0]));
    }

    #[test]
    fn free_throw_gives_a_point_but_is_not_a_field_goal() {
        let s = count(&[Shot { points: 1, free: true, ..by_two(None, Some("made")) }]);
        assert_eq!(row(&s, "2", &["points", "made", "tries", "free_made", "free_tries", "rate", "worth"]), json!([1, 0, 0, 1, 1, null, null]));
        assert_eq!(row(&s, "1", &["assists"]), json!([0]));
    }

    #[test]
    fn percentages_and_which_side_rebounded() {
        let near = |t, guess| Shot { end: t + 0.6, points: 1, ..shot(t, 2, 0.0, 0.0, guess) };
        let s = count(&[Shot { far: true, ..by_two(None, Some("miss")) }, near(7.0, Some("made")), near(9.0, None)]);
        assert_eq!(row(&s, "2", &["rate", "near_rate", "far_rate", "worth"]), json!([50.0, 100.0, 0.0, 0.5]));
        assert_eq!(row(&s, "3", &["rebounds", "offensive", "defensive", "rate", "worth"]), json!([1, 0, 1, null, null]));
        assert_eq!([s.teams[0].offensive_rate, s.teams[1].offensive_rate], [Some(Some(0.0)), Some(None)]);
        assert_eq!(s.teams[1].defensive_rate, Some(Some(100.0)));
    }

    #[test]
    fn tipped_ball_is_not_a_rebound() {
        let (miss, held) = (by_two(None, Some("miss")), holds(&[(1, 4.4, 4.5), (3, 5.0, 6.0)]));
        assert_eq!(rebounder(&miss, None, &held).unwrap().id, 3);
        assert!(rebounder(&miss, Some(&shot(4.8, 1, 0.0, 0.0, None)), &held).is_none()); // その前に打ち直した
    }

    #[test]
    fn turnover_needs_a_rival_who_runs_off() {
        let lost = |speed: f64, start| {
            let tracks = [track(1, 0, 12.9, still(8.0, 7.0)), track(2, 1, 12.9, |t| (7.0, 7.0 - (t - 7.0).max(0.0) * speed))];
            losses(&Paths::new(&tracks), &holds(&[(1, 0.0, 7.0), (2, 7.3, 12.0)]), &[attack(0, start, 7.0, "lost"), attack(1, 7.3, 12.0, "miss")])
        };
        assert_eq!(lost(2.0, 0.0), [(1, 2, 7.0)]);
        assert!(lost(0.1, 0.0).is_empty()); // 立ったまま渡すチェックボール
        assert!(lost(2.0, 4.0).is_empty());
    }

    #[test]
    fn fast_ignores_a_single_jump() {
        let points: Vec<_> = (0..1000).map(|n| [n as f64 / 10.0, n as f64 * 0.2 + if n == 500 { 3.0 } else { 0.0 }, 0.0]).collect();
        assert!((fastest(&points) - 2.0).abs() <= 0.1);
    }
}
