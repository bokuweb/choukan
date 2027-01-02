//! ボールの軌道と、持ち主とパス。
//!
//! ボールは小さく頻繁に体に隠れるので、弱い候補も含めて受け取り、動かない誤検出を除いてから
//! 時間のつながりが最も良い列を選ぶ。空中のボールは床に投影できないため、位置は画像座標のまま扱う。
use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::geometry::Box4;
use crate::image::Image;
use crate::num::{P, dist, least, median, most, round, whole};
use crate::track::{Flight, Seen, Track};

const NEARBY: f64 = 0.6; // ここまでの人は、持っていた可能性があるとして残す(単位は下と同じ)
const REACH: f64 = 0.25; // 保持とみなす距離(その人の身長に対する比)

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Hold {
    pub id: i64,
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Move {
    pub t: f64,
    pub end: f64,
    pub from: i64,
    pub to: i64,
    /// pass / turnover
    pub kind: &'static str,
}

impl Move {
    pub fn pass(&self) -> bool {
        self.kind == "pass"
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Possession {
    pub holds: Vec<Hold>,
    pub moves: Vec<Move>,
}

/// 候補の箱と信頼度
pub type Found = [f64; 5];

pub fn center(b: &Found) -> P {
    ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
}

/// 候補の中央の色味。明るさを除き、灰色を (0, 0) とする
pub fn tint(frame: &Image, b: &Found) -> P {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    let [x1, y1, x2, y2] = [b[0] + 0.25 * w, b[1] + 0.25 * h, b[2] - 0.25 * w + 1.0, b[3] - 0.25 * h + 1.0].map(|v| v.max(0.0) as usize);
    let part = frame.crop(x1, y1, x2, y2);
    let [b, g, r] = [0, 1, 2].map(|n| part.data.iter().skip(n).step_by(3).map(|&v| v as f64).sum::<f64>());
    let all = b + g + r;
    if all > 0.0 { (r / all - 1.0 / 3.0, g / all - 1.0 / 3.0) } else { (0.0, 0.0) }
}

/// ボールの色から外れた候補(服の白い印、床の影など)の信頼度を下げ、合う候補は上げる。
///
/// ボールの色は、その映像で確かに見えている候補から決める。灰色に近いボールや、まだ確かな候補が少ないときは何もしない。
pub fn weigh_by_tint(frames: &mut [(f64, Vec<Found>)], tints: &[Vec<P>]) {
    const SURE: f64 = 0.5; // ボールの色を決めるのに使う候補の信頼度
    const ENOUGH: usize = 20;
    const PLAIN: f64 = 0.03; // これより灰色に近いボールは、色では見分けられない
    const PALE: f64 = 0.35; // 色味がボールのこの割合に届かなければ、信頼度を下げる。手で隠れると薄まるので、低めにする
    let sure: Vec<P> = frames.iter().zip(tints).flat_map(|((_, balls), t)| balls.iter().zip(t)).filter(|(b, _)| b[4] >= SURE).map(|(_, t)| *t).collect();
    if sure.len() < ENOUGH {
        return;
    }
    let mid = (median(sure.iter().map(|t| t.0).collect()), median(sure.iter().map(|t| t.1).collect()));
    let full = mid.0.hypot(mid.1);
    if full < PLAIN {
        return;
    }
    let spread = median(sure.iter().map(|&t| dist(t, mid)).collect());
    for ((_, balls), tints) in frames.iter_mut().zip(tints) {
        for (b, &t) in balls.iter_mut().zip(tints) {
            if (t.0 * mid.0 + t.1 * mid.1) / (full * full) < PALE {
                b[4] *= 0.3;
            } else if dist(t, mid) < 3.0 * spread {
                b[4] = b[4].max((1.5 * b[4]).min(SURE));
            }
        }
    }
}

/// 同じ場所に出続ける候補(ゴール、床の模様、得点係の服の印など)を除く。
///
/// 広い範囲では多くのコマに出るものだけを、ほぼ同じ点に出るものは少ないコマ数でも除く。
fn drop_static(frames: &[(f64, Vec<Found>)], width: f64) -> Vec<(f64, Vec<Found>)> {
    let cell = width / 128.0;
    let grid = |b: &Found| { let c = center(b); (whole(c.0 / cell), whole(c.1 / cell)) };
    let mut count: HashMap<(i64, i64), usize> = HashMap::new();
    for (_, balls) in frames {
        for g in balls.iter().map(grid).collect::<HashSet<_>>() {
            for n in 0..9 {
                *count.entry((g.0 + n / 3 - 1, g.1 + n % 3 - 1)).or_default() += 1;
            }
        }
    }
    let limit = (0.3 * frames.len() as f64).max(5.0);
    let fine = width / 512.0;
    let spot = |b: &Found| { let c = center(b); (whole(c.0 / fine), whole(c.1 / fine)) };
    let around = |g: (i64, i64)| (0..9).map(move |n| (g.0 + n / 3 - 1, g.1 + n % 3 - 1));
    let mut seen: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (n, (_, balls)) in frames.iter().enumerate() {
        for g in balls.iter().map(spot).collect::<HashSet<_>>() {
            seen.entry(g).or_default().push(n);
        }
    }
    let most = (0.03 * frames.len() as f64).max(50.0);
    let stuck: HashSet<(i64, i64)> = seen.keys().copied().filter(|&g| {
        around(g).filter_map(|g| seen.get(&g)).flatten().collect::<HashSet<_>>().len() as f64 >= most
    }).collect();
    frames.iter().map(|(t, balls)| (*t, balls.iter().filter(|b| (count[&grid(b)] as f64) < limit && !stuck.contains(&spot(b))).copied().collect())).collect()
}

/// 選手の足元にある候補は、靴の誤検出が多いので信頼度を割り引く。
fn discount_shoes(balls: &mut [Found], people: &[Box4]) {
    for b in balls {
        let (x, y) = center(b);
        let shoe = people.iter().any(|&[x1, y1, x2, y2]| {
            let h = y2 - y1;
            (x1 - 0.05 * h..=x2 + 0.05 * h).contains(&x) && (y2 - 0.15 * h..=y2 + 0.06 * h).contains(&y)
        });
        if shoe {
            b[4] *= 0.3;
        }
    }
}

/// 信頼度の合計が最大になる候補の列 (時刻, x, y, 信頼度) を、動的計画法で選ぶ。
///
/// 速さに無理のない候補だけをつなぐ。見失って離れた場所から再開することも、損と引き換えに許す。
fn find_path(frames: &[(f64, Vec<Found>)], width: f64) -> Vec<(f64, f64, f64, f64)> {
    const SPEED: f64 = 0.8; // 1秒に動ける距離(画面幅に対する比)
    const GAP: f64 = 1.0; // 秒。これより長く見えなければ軌道を切る
    const BASE: f64 = 0.04; // この信頼度未満の候補は、つなぐほど損になる
    const NONE: usize = usize::MAX;
    let mut nodes = vec![];
    for (t, balls) in frames {
        let mut balls: Vec<&Found> = balls.iter().collect();
        balls.sort_by(|a, b| b[4].total_cmp(&a[4]));
        nodes.extend(balls.iter().take(8).map(|b| (*t, center(b).0, center(b).1, b[4])));
    }
    let (mut score, mut prev, mut fresh): (Vec<f64>, Vec<usize>, Vec<bool>) = (vec![], vec![], vec![]);
    let (mut first, mut passed, mut leader) = (0, 0, NONE); // leader: 現在より前の時刻で最高点の候補
    for &(t, x, y, conf) in &nodes {
        while nodes[passed].0 < t {
            if leader == NONE || score[passed] > score[leader] {
                leader = passed;
            }
            passed += 1;
        }
        while nodes[first].0 < t - GAP {
            first += 1;
        }
        let (mut best, mut link, mut new) = (0.0, NONE, true);
        if leader != NONE && score[leader] - 0.3 > best {
            (best, link) = (score[leader] - 0.3, leader);
        }
        for j in first..passed {
            let dt = t - nodes[j].0;
            let d = (x - nodes[j].1).hypot(y - nodes[j].2) / width;
            let s = score[j] - 3.0 * d - 0.05 * dt;
            if d <= SPEED * dt + 0.01 && s > best {
                (best, link, new) = (s, j, false);
            }
        }
        score.push(best + conf - BASE);
        prev.push(link);
        fresh.push(new);
    }
    let (mut path, mut part) = (vec![], vec![]);
    let mut k = most(0..nodes.len(), |&k| score[k]).unwrap_or(NONE);
    while k != NONE {
        part.push(nodes[k]);
        if fresh[k] {
            if part.len() >= 3 && part.iter().map(|n| n.3 - BASE).sum::<f64>() >= 0.15 {
                path.append(&mut part);
            }
            part.clear();
        }
        k = prev[k];
    }
    path.reverse();
    path
}

/// ボールに近い人の (離れ具合(その人の身長に対する比), 番号) を近い順に返す。
fn distances(x: f64, y: f64, people: &[Box4], limit: f64) -> Vec<(f64, usize)> {
    let mut found: Vec<(f64, usize)> = people.iter().enumerate().filter_map(|(n, &[x1, y1, x2, y2])| {
        let h = (y2 - y1).max(1.0);
        let d = (x1 - x).max(0.0).max(x - x2).hypot((y1 - y).max(0.0).max(y - y2)) / h;
        // 箱が重なるときは、体の中心に近い人を優先する
        (d <= limit).then(|| (d + 0.1 * (x - (x1 + x2) / 2.0).abs() / h, n))
    }).collect();
    found.sort_by(|a, b| a.partial_cmp(b).unwrap());
    found
}

/// ボールに手が届く人の足元(m)を、近い順に返す。
pub fn within_reach(x: f64, y: f64, people: &[Box4], feet: &[P]) -> Vec<Vec<f64>> {
    distances(x, y, people, 0.5).iter().take(3).map(|&(_, n)| vec![round(feet[n].0, 3), round(feet[n].1, 3)]).collect()
}

/// 結果に保存する、ボールの位置と近くの人
pub fn locate(frames: &[(f64, Vec<Found>)], people: &[Vec<Box4>], feet: &[Vec<P>], width: f64, flights: &[Flight]) -> Vec<Seen> {
    let mut clean = drop_static(frames, width);
    for ((t, balls), boxes) in clean.iter_mut().zip(people) {
        discount_shoes(balls, boxes);
        // 飛んでいると分かっている間は、弱い候補より優先する
        if let Some(f) = flights.iter().rfind(|f| f.start - 0.05 <= *t && *t <= f.end + 0.05) {
            let p = least(&f.path, |p| (p[0] - *t).abs()).unwrap();
            *balls = vec![[p[1], p[2], p[1], p[2], 1.0]];
        }
    }
    let at: HashMap<u64, usize> = frames.iter().enumerate().map(|(n, f)| (f.0.to_bits(), n)).collect();
    find_path(&clean, width).into_iter().map(|(t, x, y, conf)| {
        let n = at[&t.to_bits()];
        let reach = distances(x, y, &people[n], NEARBY).iter().take(4).map(|&(d, k)| vec![round(feet[n][k].0, 3), round(feet[n][k].1, 3), round(d, 3)]).collect();
        (round(t, 3), round(x, 1), round(y, 1), round(conf, 2), reach)
    }).collect()
}

/// 時刻tの軌跡の位置。slack 秒を超えて見失っている間は None。
pub fn position(points: &[[f64; 3]], t: f64, slack: f64) -> Option<P> {
    let (first, last) = (points.first()?, points.last()?);
    if t < first[0] - slack || t > last[0] + slack {
        return None;
    }
    let i = points.partition_point(|q| q[0] < t);
    let q = least(&points[i.saturating_sub(1)..(i + 1).min(points.len())], |q| (q[0] - t).abs())?;
    ((q[0] - t).abs() <= slack).then_some((q[1], q[2]))
}

fn here(k: &Track, t: f64) -> Option<P> {
    position(&k.points, t, 0.35)
}

/// その位置に、時刻tでいる選手。軌跡の番号に依存しないので、手修正に追従する。
fn near_track(spot: P, players: &[&Track], t: f64) -> Option<i64> {
    let (d, id) = least(players.iter().filter_map(|k| Some((dist(here(k, t)?, spot), k.id))), |x| *x)?;
    (d <= 1.0).then_some(id)
}

/// 跳んでいる人の軌跡。足が床を離れると足元は実際より遠くへ投影されるので、軌跡の位置とは1mより離れることがある。
///
/// ずれは映像の奥へ向かうが、カメラの位置は保存していない。同じくらい近い人が他にいるときは決めない。
fn below(spot: P, players: &[&Track], t: f64) -> Option<i64> {
    let mut there: Vec<_> = players.iter().filter_map(|k| Some((dist(here(k, t)?, spot), k.id))).collect();
    there.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let first = there.first()?;
    (first.0 <= 3.0 && there.get(1).is_none_or(|b| b.0 - first.0 >= 0.8)).then_some(first.1)
}

// 秒。打つ前のこの間に長く持っていた側が打ったとし、その側で直前に最も近かった人を選ぶ
const SIDE: f64 = 3.0;
const LAST: f64 = 0.8;
// m。放した所からこれより離れている人は打っていない。跳んで見失った人は、最後に見えた所から広めに取る
const BESIDE: f64 = 1.5;
const GONE_FAR: f64 = 3.0;

/// 近くにいた人と、その離れ具合。選手でない人(審判など)は None にまとめる。
type Near = Vec<(Option<i64>, f64)>;
const SAME: f64 = 1.5; // m。箱の足元と軌跡がこれより離れていたら、別の人とする

fn nearby(reach: &[Vec<f64>], players: &[&Track], t: f64) -> Near {
    let there: Vec<_> = players.iter().filter_map(|k| Some((here(k, t)?, k.id))).collect();
    // 人が重なると足元がずれ、1人に2つの箱が付いたり、誰にも付かない箱が出たりする。
    // 近い組から1対1で決め、余った箱は、まだ箱のない選手に少し遠くまで許して付ける
    let mut pairs: Vec<_> = reach.iter().enumerate().flat_map(|(n, r)| there.iter().map(move |&(p, id)| (dist(p, (r[0], r[1])), n, id))).filter(|x| x.0 <= SAME).collect();
    pairs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut whose: Vec<Option<i64>> = vec![None; reach.len()];
    for (_, n, id) in pairs {
        if whose[n].is_none() && !whose.contains(&Some(id)) {
            whose[n] = Some(id);
        }
    }
    let mut out: Near = vec![];
    for (n, r) in reach.iter().enumerate() {
        let d = r.get(2).copied().unwrap_or(0.05 * n as f64); // 古い保存データには離れ具合がない
        match out.iter_mut().find(|x| x.0 == whose[n]) {
            Some(x) => x.1 = d.min(x.1),
            None => out.push((whose[n], d.min(9.0))),
        }
    }
    out
}

fn amount(near: &Near, id: Option<i64>) -> Option<f64> {
    near.iter().find(|x| x.0 == id).map(|x| x.1)
}

/// 飛んでいる途中を除いた、ボールが見えた時
fn grounded<'a>(ball: &'a [Seen], flights: &'a [Flight]) -> impl Iterator<Item = &'a Seen> {
    ball.iter().filter(|s| !flights.iter().any(|f| f.start < s.0 && s.0 < f.end))
}

fn add(near: &mut Vec<(i64, f64)>, id: i64, v: f64) {
    match near.iter_mut().find(|x| x.0 == id) {
        Some(x) => x.1 += v,
        None => near.push((id, v)),
    }
}

/// シュートを打った人 (放した時刻, 番号)。
///
/// 放した瞬間は、手を伸ばした守る人の方がボールに近く見えることが多い。先に、しばらく持っていた側を決める。
pub fn shooters(ball: &[Seen], tracks: &[Track], flights: &[Flight]) -> Vec<(f64, Option<i64>)> {
    let players: Vec<&Track> = tracks.iter().filter(|k| k.team >= 0).collect();
    let team = crate::track::teams(tracks);
    let points: HashMap<i64, &[[f64; 3]]> = players.iter().map(|k| (k.id, &k.points[..])).collect();
    let seen: Vec<(f64, Near, f64)> = grounded(ball, flights).map(|s| (s.0, nearby(&s.4, &players, s.0), (s.3 / CLEAR).min(1.0).max(WEAK))).collect();
    let shots: Vec<&Flight> = flights.iter().filter(|f| f.hoop.is_some()).collect();
    let mut out = vec![];
    for f in &shots {
        let t0 = f.start;
        let before = shots.iter().map(|g| g.end).filter(|e| *e <= t0).fold(f64::NEG_INFINITY, f64::max);
        let (mut side, mut near) = ([0.0, 0.0], vec![]);
        for (t, people, weight) in &seen {
            if *t < (t0 - SIDE).max(before) || *t > t0 + 0.02 {
                continue;
            }
            let mut closest = [9.0, 9.0];
            for (id, d) in people {
                let Some(id) = id else { continue };
                let s: &mut f64 = &mut closest[team[id]];
                *s = d.min(*s);
                if *t >= t0 - LAST {
                    add(&mut near, *id, weight * (1.0 - d / NEARBY).max(0.0));
                }
            }
            for s in 0..2 {
                side[s] += weight * (1.0 - closest[s] / REACH).max(0.0);
            }
        }
        for (id, d) in nearby(&f.from, &players, t0) {
            if let Some(id) = id {
                add(&mut near, id, 2.0 * (1.0 - d / NEARBY).max(0.0));
                side[team[&id]] += 0.01 * (1.0 - d / NEARBY).max(0.0);
            }
        }
        // ボールの真下にいた人。跳んだ人は足元が実際より遠くへ投影される
        let by: Vec<(f64, P, bool)> = f.by.iter().flatten().filter_map(|b| {
            let v = |n: usize| b.get(n)?.as_f64();
            Some((v(0)?, (v(1)?, v(2)?), b.iter().skip(3).any(|x| x.as_bool().unwrap_or(false))))
        }).collect();
        let under = by.iter().find_map(|b| near_track(b.1, &players, b.0)).or_else(|| by.iter().filter(|b| b.2).find_map(|b| below(b.1, &players, b.0)));
        if let Some(id) = under {
            add(&mut near, id, 1.0);
            side[team[&id]] += 0.02;
        }
        let spots: Vec<P> = f.from.iter().map(|s| (s[0], s[1])).chain(by.iter().map(|b| b.1)).collect();
        let close = |id: &i64| {
            let limit = if position(points[id], t0, 0.35).is_some() { BESIDE } else { GONE_FAR };
            position(points[id], t0, 0.8).is_some_and(|p| spots.iter().any(|s| dist(p, *s) <= limit))
        };
        near.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let narrow = |ids: Vec<i64>, keep: &dyn Fn(&i64) -> bool| {
            let some: Vec<i64> = ids.iter().copied().filter(|id| keep(id)).collect();
            if some.is_empty() { ids } else { some }
        };
        let ids = narrow(near.iter().filter(|x| x.1 > 0.0).map(|x| x.0).collect(), &close);
        let had = (side[1] > side[0]) as usize;
        let ids = narrow(ids, &|id| team[id] == had);
        match out.iter_mut().find(|x: &&mut (f64, Option<i64>)| x.0 == t0) {
            Some(x) => x.1 = ids.first().copied(),
            None => out.push((t0, ids.first().copied())),
        }
    }
    out
}

// 保持者を決めるときの損の重さ。見え方が食い違うほど、また持ち主が変わるほど大きい
// 1秒あたり: 近くにいない人が持つ / 離れ具合に対する比 / 手元にあるのに誰も持っていない
const FAR: f64 = 2.0;
const AWAY: f64 = 4.0;
const FREE: f64 = 0.7;
// 1回ごと: 拾う / 味方へ / 相手へ / 誰も持たない間に相手へ
const TAKE: f64 = 0.15;
const MATE: f64 = 0.3;
const STEAL: f64 = 0.5;
const TURN: f64 = 0.35;
// 飛び始めに近くにいない / 受けた所にいない / 打った人と違う / シュートの直後
const LET_GO: f64 = 0.3;
const CATCH: f64 = 0.4;
const SHOOT: f64 = 1.0;
const FLYING: f64 = 5.0;
const WEAK: f64 = 0.3; // ボールの信頼度が CLEAR より低いコマは、重さを WEAK まで減らす
const CLEAR: f64 = 0.2;
const LOOSE: f64 = 4.0; // 秒。シュートのあと、どちらの側が取っても同じ重さとする長さ

/// 並べ替えの順。同じ時刻なら、着いた → 見えた → 放した → 離れた
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    End = 0,
    Rim = 1,
    Seen = 2,
    Start = 3,
    Gone = 4,
}

struct Event {
    t: f64,
    kind: Kind,
    near: Near,
    conf: f64,
    shot: bool,
}

pub type Run = (i64, f64, f64);

/// 持っていた区間 (番号, 開始, 終了)。
///
/// 1コマごとに近い人を選ぶと、守る人や審判と重なるたびに移ってしまう。「誰かが持つ」「誰も持たない」を
/// 状態として、試合全体で食い違いが最も少ない並びを求める(ビタビ法)。
fn carriers(ball: &[Seen], players: &[&Track], flights: &[Flight], shooters: &[(f64, Option<i64>)]) -> Vec<Run> {
    const BRIDGE: f64 = 1.5;
    const MIN_HOLD: f64 = 0.25; // 0.1秒ごとのコマで4つ分。0.3ちょうどにすると、小数の誤差で落ちることがある
    if players.is_empty() {
        return vec![];
    }
    let mut events: Vec<Event> = grounded(ball, flights).map(|s| Event { t: s.0, kind: Kind::Seen, near: nearby(&s.4, players, s.0), conf: s.3, shot: false }).collect();
    let rims: Vec<f64> = flights.iter().filter(|f| f.hoop.is_some()).map(|f| f.end).collect();
    for f in flights {
        let shot = f.hoop.is_some();
        // リングで跳ねて飛び始めたボールは、近くの人が投げたものではない
        let thrown = shot || !rims.iter().any(|t| (0.0..=0.15).contains(&(f.start - t)));
        let near = if thrown { nearby(&f.from, players, f.start) } else { vec![] };
        events.push(Event { t: f.start, kind: Kind::Start, near, conf: 0.0, shot });
        events.push(Event { t: f.start, kind: Kind::Gone, near: vec![], conf: 0.0, shot });
        let (kind, near) = if shot { (Kind::Rim, vec![]) } else { (Kind::End, nearby(&f.to, players, f.end)) };
        events.push(Event { t: f.end, kind, near, conf: 0.0, shot });
    }
    let order = |k: Kind| if k == Kind::Rim { 0 } else { k as i32 };
    events.sort_by(|a, b| (a.t, order(a.kind)).partial_cmp(&(b.t, order(b.kind))).unwrap());

    // 状態 0, 1 は誰も持っていない(最後に持っていた側を覚えておく)。2 からは選手
    let side: Vec<usize> = [0, 1].into_iter().chain(players.iter().map(|k| k.team as usize)).collect();
    let id = |s: usize| (s >= 2).then(|| players[s - 2].id);
    let count = side.len();
    let (mut cost, mut came, mut last, mut shot_at) = (vec![0.0; count], vec![], None, f64::NEG_INFINITY);
    for e in &events {
        let dt = last.map_or(0.1, |l: f64| (e.t - l).min(0.2));
        last = Some(e.t);
        let loose = e.t - shot_at <= LOOSE;
        let best = [0, 1].map(|x| least((2..count).filter(|&s| side[s] == x), |&s| cost[s]).map_or((f64::INFINITY, usize::MAX), |s| (cost[s], s)));
        let (mut new, mut back) = (vec![0.0; count], vec![0; count]);
        for s in 0..count {
            let (own, other) = (side[s], 1 - side[s]);
            let options: &[(f64, usize)] = if s < 2 {
                &[(cost[s], s), best[s]]
            } else {
                &[(cost[s], s), (cost[own] + TAKE, own), (cost[other] + if loose { TAKE } else { TURN }, other),
                  (best[own].0 + MATE, best[own].1), (best[other].0 + if loose { MATE } else { STEAL }, best[other].1)]
            };
            (new[s], back[s]) = *least(options, |c| c.0).unwrap();
        }
        let mine = |s: usize| id(s).and_then(|id| amount(&e.near, Some(id)));
        let someone = e.near.iter().any(|x| x.0.is_some());
        match e.kind {
            Kind::Seen => {
                let closest = e.near.iter().filter(|x| x.0.is_some()).map(|x| x.1).fold(f64::INFINITY, f64::min).min(9.0);
                let held = closest <= REACH && closest <= amount(&e.near, None).unwrap_or(9.0) + 0.05;
                let weight = dt * (e.conf / CLEAR).min(1.0).max(WEAK);
                for s in 0..count {
                    new[s] += weight * if s < 2 { if held { FREE } else { 0.0 } } else { mine(s).map_or(FAR, |d| (AWAY * d).min(FAR)) };
                }
            }
            Kind::Start if e.shot => {
                shot_at = e.t;
                if let Some(by) = shooters.iter().find(|x| x.0 == e.t).and_then(|x| x.1) {
                    for s in 0..count {
                        new[s] += if id(s) == Some(by) { 0.0 } else { SHOOT };
                    }
                }
            }
            Kind::Start if someone => {
                for s in 0..count {
                    new[s] += if mine(s).is_some() { 0.0 } else if s >= 2 { LET_GO } else { LET_GO / 2.0 };
                }
            }
            Kind::End if someone => {
                let first = least(e.near.iter().filter(|x| x.0.is_some()), |x| x.1).unwrap().0;
                for s in 0..count {
                    new[s] += if id(s) == first { 0.0 } else if mine(s).is_some() { CATCH / 2.0 } else { CATCH };
                }
            }
            Kind::Gone => new[2..].iter_mut().for_each(|c| *c += FLYING),
            _ => {}
        }
        let low = new.iter().copied().fold(f64::INFINITY, f64::min);
        cost = new.into_iter().map(|c| c - low).collect();
        came.push(back);
    }

    let (mut s, mut path) = (least(0..count, |&s| cost[s]).unwrap(), vec![]);
    for back in came.iter().rev() {
        path.push(s);
        s = back[s];
    }
    let (mut runs, mut cut): (Vec<Run>, bool) = (vec![], true);
    for (e, &s) in events.iter().zip(path.iter().rev()) {
        cut |= e.kind == Kind::Gone && e.shot;
        let Some(who) = id(s) else { continue };
        if amount(&e.near, Some(who)).unwrap_or(9.0) > if e.kind == Kind::Seen { REACH } else { NEARBY } {
            continue;
        }
        match runs.last_mut() {
            Some(r) if r.0 == who && e.t - r.2 <= BRIDGE && !cut => r.2 = e.t,
            _ => runs.push((who, e.t, e.t)),
        }
        cut = false;
    }
    // 横を通過しただけの人を除く。短くても、飛び始めや受けた所なら残す
    let edge = |r: &Run| flights.iter().flat_map(|f| [f.start, f.end]).any(|e| r.1 - 0.15 <= e && e <= r.2 + 0.15);
    runs.into_iter().filter(|r| r.2 - r.1 >= MIN_HOLD || edge(r)).collect()
}

// 秒。これより短く持ち、すぐ次の人が持っていたら、ボールが横を通っただけとする
const TOUCH: f64 = 0.1;
const NEXT: f64 = 0.2;
const BESIDE_HOLD: f64 = 0.5; // 秒。敵の受け渡しの間で、これより短い保持は数えない

/// ボールが横を通っただけの人を除く。受けてから渡すには短すぎる保持が当たる。打った人は残す。
pub fn passed_by(runs: &[Run], flights: &[Flight]) -> Vec<Run> {
    let shot = |r: &Run| flights.iter().any(|f| f.hoop.is_some() && r.1 - 0.2 <= f.start && f.start <= r.2 + 0.2);
    runs.iter().enumerate().filter(|(n, r)| match runs.get(n + 1) {
        None => true,
        Some(after) => after.0 == r.0 || r.2 - r.1 > TOUCH || after.1 - r.2 > NEXT || shot(r),
    }).map(|x| *x.1).collect()
}

/// 保持区間とパス。飛んでいる間は誰も保持していないとし、放した人と受けた人を手がかりに加える。
pub fn possession(ball: &[Seen], tracks: &[Track], flights: &[Flight]) -> (Possession, Vec<(f64, Option<i64>)>) {
    let players: Vec<&Track> = tracks.iter().filter(|k| k.team >= 0).collect();
    let team = crate::track::teams(tracks);
    let shooters = shooters(ball, tracks, flights);
    let shot = |a: f64, b: f64| flights.iter().any(|f| f.hoop.is_some() && a <= f.start && f.start <= b);
    let mut holds: Vec<Hold> = vec![];
    let runs = passed_by(&carriers(ball, &players, flights, &shooters), flights);
    // 同じ側の受け渡しの間に、敵が一瞬だけ持つことはまずない。投げたボールのそばにいただけとみなす
    let beside = |n: usize| n > 0 && runs.get(n + 1).is_some_and(|c| {
        let (a, b) = (runs[n - 1], runs[n]);
        b.2 - b.1 <= BESIDE_HOLD && team[&a.0] == team[&c.0] && team[&a.0] != team[&b.0]
            && b.1 - a.2 <= 1.5 && c.1 - b.2 <= 1.5 && !shot(b.1 - 0.2, b.2 + 0.2)
    });
    for (id, start, end) in (0..runs.len()).filter(|&n| !beside(n)).map(|n| runs[n]) {
        match holds.last_mut() {
            Some(h) if h.id == id && start - h.end <= 1.5 && !shot(h.end, start) => h.end = end,
            _ => holds.push(Hold { id, start, end }),
        }
    }
    let moves = holds.windows(2).filter(|w| w[0].id != w[1].id && w[1].start - w[0].end <= 2.5)
        .filter(|w| !shot(w[0].end - 0.2, w[1].start)) // リバウンドはパスではない
        .map(|w| Move { t: w[0].end, end: w[1].start, from: w[0].id, to: w[1].id, kind: if team[&w[0].id] == team[&w[1].id] { "pass" } else { "turnover" } })
        .collect();
    (Possession { holds, moves }, shooters)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn spot(x: f64, y: f64, s: f64) -> Found {
        [x - 8.0, y - 8.0, x + 8.0, y + 8.0, s]
    }

    /// 0.1秒ごとに n 点、同じ所に立つ人
    fn track(id: i64, team: i64, x: f64, n: i64) -> Track {
        let points = (0..n).map(|t| [t as f64 / 10.0, x, 5.0]).collect();
        Track { id, team, name: String::new(), distance: 0.0, seconds: 0.0, points, rest: Default::default() }
    }

    fn flight(start: f64, end: f64, hoop: Option<usize>, from: &[[f64; 2]], to: &[[f64; 2]]) -> Flight {
        let list = |v: &[[f64; 2]]| v.iter().map(|p| p.to_vec()).collect();
        Flight { start, end, hoop, from: list(from), to: list(to), path: vec![], by: None, guess: None }
    }

    /// a から b コマ目まで、near の人の近くに見えたボール
    fn seen(a: i64, b: i64, conf: f64, near: impl Fn(i64) -> Vec<Vec<f64>>) -> Vec<Seen> {
        (a..b).map(|t| (t as f64 / 10.0, 0.0, 0.0, conf, near(t))).collect()
    }

    fn hold(a: i64, b: i64, x: f64) -> Vec<Seen> {
        seen(a, b, 0.5, |_| vec![vec![x, 5.0]])
    }

    fn holders(path: &[Seen], tracks: &[Track], flights: &[Flight]) -> Vec<i64> {
        possession(path, tracks, flights).0.holds.iter().map(|h| h.id).collect()
    }

    fn kinds(path: &[Seen], tracks: &[Track], flights: &[Flight]) -> Vec<&'static str> {
        possession(path, tracks, flights).0.moves.iter().map(|m| m.kind).collect()
    }

    fn shooter(path: &[Seen], tracks: &[Track], f: Flight) -> Option<i64> {
        let t = f.start;
        possession(path, tracks, &[f]).1.iter().find(|s| s.0 == t).unwrap().1
    }

    #[test]
    fn opponent_beside_a_pass_is_not_a_holder() {
        // 1番(7m)から3番(11m)へのパスが、敵の2番(9m)のそばを通る
        let tracks = [track(1, 0, 7.0, 60), track(2, 1, 9.0, 60), track(3, 0, 11.0, 60)];
        let path = |near: i64| (0..60).map(|t| {
            let x = if t < 20 { 7.0 } else if t < 20 + near { 9.0 } else { 11.0 };
            (t as f64 / 10.0, 0.0, 0.0, 0.5, vec![vec![x, 5.0, 0.0]])
        }).collect::<Vec<Seen>>();
        assert_eq!(kinds(&path(4), &tracks, &[]), ["pass"]);
        assert_eq!(kinds(&path(15), &tracks, &[]), ["turnover", "turnover"]); // 長く持てば、奪って奪い返された
    }

    #[test]
    fn crowded_boxes_go_to_different_players() {
        // 重なって足元がずれ、どちらの箱も1番の軌跡に近い。遠い方は、まだ箱のない2番のものとする
        let players = [track(1, 0, 7.0, 10), track(2, 0, 8.5, 10)];
        let all: Vec<&Track> = players.iter().collect();
        let near = nearby(&[vec![7.6, 5.0, 0.0], vec![7.1, 5.0, 0.2]], &all, 0.5);
        assert_eq!(near, [(Some(2), 0.0), (Some(1), 0.2)]);
        assert_eq!(nearby(&[vec![12.0, 5.0, 0.1]], &all, 0.5), [(None, 0.1)]);
    }

    #[test]
    fn ball_colour_is_learned_from_sure_finds() {
        let (ball, logo) = ((0.07, 0.02), (0.005, 0.0));
        let frame = |n: usize| (n as f64, vec![spot(50.0, 50.0, 0.8), spot(90.0, 50.0, 0.2), spot(20.0, 50.0, 0.2)]);
        let run = |count: usize, ball: P| {
            let mut frames: Vec<_> = (0..count).map(frame).collect();
            let tints: Vec<_> = (0..count).map(|n| vec![(ball.0 + 0.001 * (n % 3) as f64, ball.1), logo, ball]).collect();
            weigh_by_tint(&mut frames, &tints);
            frames[1].1.iter().map(|b| round(b[4], 2)).collect::<Vec<_>>()
        };
        assert_eq!(run(30, ball), [0.8, 0.06, 0.3]);
        assert_eq!(run(5, ball), [0.8, 0.2, 0.2]); // 確かな候補が足りない
        assert_eq!(run(30, (0.01, 0.0)), [0.8, 0.2, 0.2]); // 白いボール
    }

    #[test]
    fn tint_ignores_brightness() {
        let image = |k: u8| Image::new(20, 20, [10 * k, 20 * k, 30 * k].repeat(400));
        let (dark, light) = (tint(&image(2), &spot(10.0, 10.0, 0.5)), tint(&image(8), &spot(10.0, 10.0, 0.5)));
        assert!(dist(dark, (1.0 / 6.0, 0.0)) < 1e-9 && dist(dark, light) < 1e-9);
        assert_eq!(tint(&image(2), &spot(99.0, 99.0, 0.5)), (0.0, 0.0));
    }

    #[test]
    fn mark_on_a_standing_person_is_dropped() {
        // 得点係の服の印のように、全体の一部のコマだけで同じ点に出る候補。動くボールは残す
        let frames: Vec<_> = (0..1000).map(|n| {
            let mut balls = vec![spot(200.0 + n as f64, 300.0, 0.3)];
            if n % 5 == 0 {
                balls.push(spot(900.0, 100.0, 0.4));
            }
            (n as f64 / 10.0, balls)
        }).collect();
        let left = drop_static(&frames, 1280.0);
        assert!(left.iter().all(|f| f.1.len() == 1 && f.1[0][1] > 200.0));
    }

    #[test]
    fn static_false_positive_loses_to_weaker_moving_ball() {
        let frames: Vec<_> = (0..40).map(|t| (t as f64 / 10.0, vec![spot(700.0, 200.0, 0.6), spot(100.0 + 12.0 * t as f64, 400.0, 0.2)])).collect();
        let path = find_path(&drop_static(&frames, 1280.0), 1280.0);
        assert_eq!(path.len(), 40);
        assert!(path.iter().all(|p| p.2 == 400.0));
    }

    #[test]
    fn path_ignores_impossible_jump_and_bridges_gap() {
        let mut frames: Vec<_> = (0..30).map(|t| (t as f64 / 10.0, if (10..15).contains(&t) { vec![] } else { vec![spot(100.0 + 12.0 * t as f64, 400.0, 0.3)] })).collect();
        frames[20].1.insert(0, spot(1200.0, 100.0, 0.9));
        let path = find_path(&frames, 1280.0);
        assert!(path.len() >= 24); // 強い誤検出が重なった1コマは落ちてもよい
        assert!(path.iter().all(|p| p.2 == 400.0));
    }

    #[test]
    fn no_candidates() {
        assert_eq!(locate(&[(0.0, vec![])], &[vec![]], &[vec![]], 1280.0, &[]), []);
    }

    #[test]
    fn people_within_reach() {
        let people = [[0.0, 0.0, 40.0, 100.0], [100.0, 0.0, 140.0, 100.0]];
        let near = |x: f64, people: &[Box4]| distances(x, 50.0, people, REACH).iter().map(|d| d.1).collect::<Vec<_>>();
        assert_eq!(near(150.0, &people), [1]);
        assert!(near(70.0, &people[..1]).is_empty());
    }

    #[test]
    fn possession_pass_turnover_and_passer_by() {
        let mut tracks = [track(1, 0, 2.0, 101), track(2, 0, 8.0, 101), track(3, 1, 14.0, 101)];
        let path = [hold(0, 20, 2.0), seen(20, 25, 0.5, |_| vec![]), hold(25, 26, 14.0), hold(27, 50, 8.0), hold(55, 80, 14.0)].concat();
        assert_eq!(holders(&path, &tracks, &[]), [1, 2, 3]);
        assert_eq!(kinds(&path, &tracks, &[]), ["pass", "turnover"]);
        tracks[2].team = -1; // 除外した人は保持者にならない
        assert_eq!(holders(&path, &tracks, &[]), [1, 2]);
    }

    #[test]
    fn ball_flying_past_a_player_is_one_pass() {
        let ids = |runs: [Run; 3], flights: &[Flight]| passed_by(&runs, flights).iter().map(|r| r.0).collect::<Vec<_>>();
        let runs = [(1, 0.0, 2.0), (2, 2.5, 2.5), (3, 2.6, 5.0)];
        assert_eq!(ids(runs, &[]), [1, 3]);
        assert_eq!(ids([(1, 0.0, 2.0), (2, 2.5, 2.9), (3, 3.0, 5.0)], &[]), [1, 2, 3]); // 受けてから渡した
        assert_eq!(ids([(1, 0.0, 2.0), (2, 2.5, 2.5), (3, 3.2, 5.0)], &[]), [1, 2, 3]); // 触れてから次まで間がある
        assert_eq!(ids(runs, &[flight(2.5, 3.0, Some(0), &[], &[])]), [1, 2, 3]); // 受けてすぐ打った
    }

    #[test]
    fn shooter_is_on_the_side_that_had_the_ball() {
        let mut tracks = [track(1, 0, 4.0, 60), track(2, 1, 5.0, 60), track(3, 0, 9.0, 60)];
        let held = seen(0, 20, 1.0, |_| vec![vec![4.0, 5.0]]);
        let shot = |spot: f64| Flight { by: Some(vec![vec![json!(2.2), json!(spot), json!(5.0)]]), ..flight(2.2, 3.0, Some(0), &[[spot, 5.0]], &[]) };
        assert_eq!(shooter(&held, &tracks, shot(5.0)), Some(1)); // 重なって守る人の方が近く見えた
        assert_eq!(shooter(&held, &tracks, shot(20.0)), Some(1)); // 後ろの観客が最も近く見えた
        assert_eq!(shooter(&held, &tracks, shot(9.0)), Some(3)); // 味方が受けてすぐ打った
        tracks[1] = track(2, 1, 7.0, 60);
        assert_eq!(shooter(&held, &tracks, shot(7.0)), Some(2)); // 離れた相手が打ったなら、奪ったとみなす
    }

    #[test]
    fn jumping_shooter_projects_away_from_the_track() {
        let tracks = [track(1, 0, 4.0, 101), track(2, 1, 9.0, 101)];
        let by = |x: f64, air: bool| shooter(&[], &tracks, Flight { by: Some(vec![vec![json!(2.2), json!(x), json!(5.0), json!(air)]]), ..flight(2.2, 3.0, Some(0), &[], &[]) });
        assert_eq!(by(2.0, true), Some(1));
        assert_eq!(by(2.0, false), None); // 立っている観客
        assert_eq!(by(6.4, true), None); // 2人のどちらか決められない
        assert_eq!(by(0.5, true), None); // 遠すぎる
    }

    #[test]
    fn holder_kept_while_still_in_reach() {
        let tracks = [track(1, 0, 2.0, 101), track(3, 1, 3.5, 101)];
        let path = seen(0, 50, 0.5, |t| if (20..30).contains(&t) { vec![vec![3.5, 5.0], vec![2.0, 5.0]] } else { vec![vec![2.0, 5.0]] });
        assert_eq!(holders(&path, &tracks, &[]), [1]);
    }

    #[test]
    fn referee_holding_the_ball_is_not_a_player() {
        let path = seen(0, 40, 0.9, |_| vec![vec![8.0, 8.0, 0.01], vec![5.0, 5.0, 0.2]]);
        assert!(holders(&path, &[track(1, 0, 5.0, 40)], &[]).is_empty());
    }

    #[test]
    fn guard_brushing_the_ball_does_not_take_it() {
        let path = seen(0, 60, 0.9, |t| if (28..=30).contains(&t) { vec![vec![9.0, 5.0, 0.02], vec![7.0, 5.0, 0.1]] } else { vec![vec![7.0, 5.0, 0.03], vec![9.0, 5.0, 0.3]] });
        assert_eq!(holders(&path, &[track(1, 0, 7.0, 60), track(2, 1, 9.0, 60)], &[]), [1]);
    }

    #[test]
    fn nobody_holds_a_shot_or_its_bounce() {
        let near = |t| vec![vec![if t < 20 { 7.0 } else { 9.0 }, 5.0, 0.02]];
        let path = [seen(0, 21, 0.9, near), seen(40, 60, 0.9, near)].concat();
        let flights = [flight(2.0, 3.0, Some(0), &[[7.0, 5.0]], &[]), flight(3.0, 3.9, None, &[[9.0, 5.0]], &[[9.0, 5.0]])];
        let holds = possession(&path, &[track(1, 0, 7.0, 60), track(2, 1, 9.0, 60)], &flights).0.holds;
        assert_eq!(holds.iter().map(|h| h.id).collect::<Vec<_>>(), [1, 2]);
        assert!(holds[1].start >= 3.9);
    }

    #[test]
    fn old_saves_without_distances_still_work() {
        assert_eq!(holders(&seen(0, 40, 0.9, |_| vec![vec![5.0, 5.0]]), &[track(1, 0, 5.0, 40)], &[]), [1]);
    }

    #[test]
    fn shot_is_not_a_pass_to_rebounder() {
        let tracks = [track(1, 0, 2.0, 60), track(3, 0, 6.0, 60)];
        let path = [hold(0, 20, 2.0), hold(31, 50, 6.0)].concat();
        let fly = |hoop| [flight(2.0, 3.0, hoop, &[[2.0, 5.0]], &[[6.0, 5.0]])];
        assert!(kinds(&path, &tracks, &fly(Some(0))).is_empty());
        assert_eq!(kinds(&path, &tracks, &fly(None)), ["pass"]);
    }
}
