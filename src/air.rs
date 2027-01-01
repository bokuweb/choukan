//! 空中のボール(シュートと浮いたパス)。
//!
//! 飛んでいるボールは小さくぶれるため、物体検出ではほとんど見つからない。固定カメラなので、
//! コマ間の差分で動く小さな塊を拾い、重力に合う放物線でつながるものだけをボールとみなす。
use std::collections::HashSet;

use serde_json::{Value, json};

use crate::ball::within_reach;
use crate::geometry::{Box4, Rim};
use crate::num::{P, dist, least, lowest, highest, median, round};
use crate::track::Flight;

pub const BALL: f64 = 0.24; // ボールの直径(m)
const GAP: f64 = 0.25; // 秒。体やゴールに隠れて途切れてもつなぐ時間
const SHAKEN: f64 = 0.2; // 秒。ネットがこれ以上揺れたら成功、STILL 以下なら失敗
const STILL: f64 = 0.15;
const NEAR_RIM: f64 = 1.2; // m。リングからこの距離で飛行が終わればシュートとみなす

/// 動く小さな塊 [時刻, x, y]
pub type Blob = [f64; 3];

/// リングごとに、ネットの部分の小さな画像を残したもの。ボールが通るとネットが揺れるので、ボールを見失っても成否が分かる。
#[derive(Clone, Default)]
pub struct Nets {
    pub times: Vec<f64>,
    /// リングの番号順の、1コマの大きさ(バイト)と、全コマを続けた画像
    pub views: Vec<(usize, Vec<u8>)>,
}

impl Nets {
    /// 打つ前と比べてネットの見え方が変わっていた秒数。映像が途中で終わり、まだ決められなければ None。
    fn shaken(&self, n: usize, start: f64, end: f64, limit: f64) -> Option<f64> {
        let (size, all) = self.views.get(n)?;
        let t = &self.times;
        let span = |a: f64, b: f64| t.partition_point(|x| *x < a)..t.partition_point(|x| *x <= b);
        let (before, after) = (span(start - 1.0, start + 0.2), span(end - 0.3, limit));
        if before.len() < 5 || after.len() < 5 || *size == 0 {
            return None;
        }
        let still: Vec<f64> = (0..*size).map(|x| median(before.clone().map(|i| all[i * size + x] as f64).collect())).collect();
        let changed = after.clone().filter(|i| {
            let view = &all[i * size..(i + 1) * size];
            let moved = view.chunks(3).zip(still.chunks(3)).filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| (*a as f64 - b).abs() > 30.0)).count();
            moved as f64 / (size / 3) as f64 >= 0.1
        }).count();
        let seconds = changed as f64 * (t[after.end - 1] - t[after.start]) / (after.len() - 1) as f64;
        (t[t.len() - 1] >= limit || seconds >= SHAKEN).then_some(seconds)
    }
}

/// 成否の推定。ネットの揺れを最も信用し、どちらとも言えなければ None。
fn outcome(shot: &Flight, later: &[Flight], blobs: &[Blob], rim: Rim, meter: f64, nets: &Nets) -> Option<&'static str> {
    let again = later.iter().find(|f| f.hoop == Some(rim.3)).map_or(f64::INFINITY, |f| f.start);
    let shaken = nets.shaken(rim.3, shot.start, shot.end, (shot.end + 2.0).min(again));
    if shaken.is_some_and(|s| s >= SHAKEN) {
        return Some("made");
    }
    // リングで弾み、上から落ちてきたボールはネットを通っていない
    let key = |t: f64, x: f64| (t.to_bits(), x.to_bits());
    let over: HashSet<(u64, u64)> = later.iter().filter(|g| g.path[0][2] < rim.1 + 0.3 * meter).flat_map(|g| g.path.iter().map(|p| key(p[0], p[1]))).collect();
    let near = &blobs[blobs.partition_point(|b| b[0] < shot.end - 0.3)..blobs.partition_point(|b| b[0] <= shot.end + 1.6)];
    if dropped(near.iter().filter(|b| !over.contains(&key(round(b[0], 3), round(b[1], 1)))), rim, meter) {
        return shaken.is_none_or(|s| s > STILL).then_some("made");
    }
    (bounced(shot, later, rim, meter) || shaken.is_some_and(|s| s <= STILL)).then_some("miss")
}

/// t に最も近い時刻の番号
fn nearest(times: &[f64], t: f64) -> usize {
    let i = times.partition_point(|x| *x < t);
    least(i.saturating_sub(1)..(i + 1).min(times.len()), |&n| (times[n] - t).abs()).unwrap_or(0)
}

/// 手足の動きを除くため、人の箱に入る塊を捨てる。ゴールを人と誤検出した箱(リングを含む箱)は使わない。
fn outside_people(blobs: &[Blob], times: &[f64], people: &[Vec<Box4>], hoops: &[Rim]) -> Vec<Blob> {
    let goal = |b: &Box4| hoops.iter().any(|&(x, y, r, _)| (b[0] - 2.0 * r..=b[2] + 2.0 * r).contains(&x) && (b[1]..=b[3]).contains(&y));
    blobs.iter().filter(|[t, x, y]| {
        !people[nearest(times, *t)].iter().any(|b| (b[0] - 4.0..=b[2] + 4.0).contains(x) && (b[1]..=b[3] + 4.0).contains(y) && !goal(b))
    }).copied().collect()
}

/// 横は直線、縦は放物線。係数は時刻の低い次数から
struct Curve {
    from: f64,
    x: [f64; 2],
    y: [f64; 3],
}

impl Curve {
    fn fit(points: &[Blob], from: f64) -> Curve {
        let n = points.len() as f64;
        // 平均を引いてから解き、あとで元の時刻に戻す
        let m = points.iter().map(|p| p[0]).sum::<f64>() / n;
        let mean = |i: usize| points.iter().map(|p| p[i]).sum::<f64>() / n;
        let (mx, my) = (mean(1), mean(2));
        let (mut s2, mut s3, mut s4, mut sx, mut sy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for p in points {
            let t = p[0] - m;
            s2 += t * t;
            s3 += t * t * t;
            s4 += t * t * t * t;
            sx += t * (p[1] - mx);
            sy += t * (p[2] - my);
            syy += t * t * (p[2] - my);
        }
        let k = if s2 > 0.0 { sx / s2 } else { 0.0 };
        let (mut b, mut a) = (if s2 > 0.0 { sy / s2 } else { 0.0 }, 0.0);
        if points.len() >= 4 {
            let (p, q) = (s4 - s2 * s2 / n, s3);
            let det = p * s2 - q * q;
            if det.abs() > 1e-300 {
                a = (syy * s2 - sy * q) / det;
                b = (sy * p - syy * q) / det;
            }
        }
        let (c, d) = (my - a * s2 / n, from - m);
        Curve { from, x: [mx + k * d, k], y: [c + b * d + a * d * d, b + 2.0 * a * d, a] }
    }

    fn at(&self, t: f64) -> P {
        let t = t - self.from;
        (self.x[0] + self.x[1] * t, self.y[0] + (self.y[1] + self.y[2] * t) * t)
    }
}

fn spot(b: &Blob) -> P {
    (b[1], b[2])
}

/// リング上で跳ねる動きなどが続いていても、1本の放物線で表せる区間ごとに分ける。
fn pieces(chain: &[Blob], size: f64) -> Vec<&[Blob]> {
    let (mut i, mut out) = (0, vec![]);
    while i + 5 <= chain.len() {
        let mut best = None;
        for j in i + 5..=chain.len() {
            let a = &chain[i..j];
            let curve = Curve::fit(a, a[0][0]);
            let miss: Vec<f64> = a.iter().map(|p| dist(curve.at(p[0]), spot(p))).collect();
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            if mean(&miss) > 0.5 * size {
                break;
            }
            // 縦の加速度が、リング付近での重力の何倍か
            let gravity = 2.0 * curve.y[2] / (9.8 * size / BALL);
            if mean(&miss[miss.len() - 3..]) <= 0.6 * size && a[a.len() - 1][0] - a[0][0] >= 0.2 && (0.4..=2.5).contains(&gravity) {
                best = Some(j);
            }
        }
        match best {
            Some(j) => {
                out.push(&chain[i..j]);
                i = j - 1;
            }
            None => i += 1,
        }
    }
    out
}

/// (放物線に乗る塊の列, その先が見えなくなったか)。跳ね返りやリングで向きが変わると、そこで切れる。
fn arcs(blobs: &[Blob], size: f64) -> Vec<(Vec<Blob>, bool)> {
    let meter = size / BALL;
    let (mut active, mut done): (Vec<Vec<Blob>>, Vec<Vec<Blob>>) = (vec![], vec![]);
    for b in blobs {
        let t = b[0];
        done.extend(active.extract_if(.., |a| t - a[a.len() - 1][0] > GAP));
        let mut best: Option<((i64, f64), usize)> = None;
        for (n, a) in active.iter().enumerate() {
            let last = &a[a.len() - 1];
            let dt = t - last[0];
            if dt <= 0.0 {
                continue;
            }
            let (d, limit) = match a.len() {
                1 => (dist(spot(b), spot(last)), 15.0 * meter * dt + size), // 秒速15mまで
                2 => (dist(spot(b), Curve::fit(a, t).at(t)), 1.5 * size),
                _ => (dist(spot(b), Curve::fit(&a[a.len().saturating_sub(10)..], t).at(t)), size * (1.0 + 4.0 * dt)),
            };
            let key = (-(a.len() as i64), d);
            if d <= limit && best.is_none_or(|b| key < b.0) {
                best = Some((key, n));
            }
        }
        match best {
            Some((_, n)) => active[n].push(*b),
            None => active.push(vec![*b]),
        }
    }
    let mut out: Vec<(Vec<Blob>, bool)> = vec![];
    for chain in done.iter().chain(&active) {
        for a in pieces(chain, size) {
            let tall = highest(a.iter().map(|p| p[2])) - lowest(a.iter().map(|p| p[2]));
            let end = a[a.len() - 1];
            if (end[1] - a[0][1]).hypot(tall) >= 0.8 * meter {
                out.push((a.to_vec(), chain[chain.len() - 1][0] - end[0] < 0.1));
            }
        }
    }
    // ボールは1つなので、同じ時間に重なるもの(影や腕の動き)は、長く追えた方だけを残す
    out.sort_by_key(|o| std::cmp::Reverse(o.0.len()));
    let mut kept: Vec<(Vec<Blob>, bool)> = vec![];
    for o in out {
        let (t0, t1) = (o.0[0][0], o.0[o.0.len() - 1][0]);
        if kept.iter().all(|k| t1.min(k.0[k.0.len() - 1][0]) - t0.max(k.0[0][0]) < 0.5 * (t1 - t0)) {
            kept.push(o);
        }
    }
    kept.sort_by(|a, b| a.0[0][0].total_cmp(&b.0[0][0]));
    kept
}

/// 人の検出の結果。時刻、箱、足元(m)が同じ並び
pub struct Crowd<'a> {
    pub times: &'a [f64],
    pub people: &'a [Vec<Box4>],
    pub feet: &'a [Vec<P>],
}

impl Crowd<'_> {
    fn span(&self, a: f64, b: f64) -> std::ops::Range<usize> {
        self.times.partition_point(|t| *t < a)..self.times.partition_point(|t| *t <= b)
    }
}

/// 放した人の候補 [時刻, 足元x, 足元y, 跳んでいるか] を、確からしい順に。
///
/// ボールは打った人の伸ばした腕の先にあるので、箱の上端に最も近い人とする。
/// 守る人は並んで跳んでも少し遠い。片方が隠れるコマがあるため、前後の数コマで比べる。
fn release(start: f64, x: f64, y: f64, crowd: &Crowd, meter: f64) -> Vec<Vec<Value>> {
    let mut found: Vec<(f64, usize, usize)> = crowd.span(start - 0.2, start + 0.1).flat_map(|n| {
        crowd.people[n].iter().enumerate().map(move |(k, b)| ((b[0] - x).max(0.0).max(x - b[2]).hypot(y - b[1]), n, k))
    }).filter(|f| f.0 <= 0.6 * meter).collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found.iter().take(5).map(|&(_, n, k)| {
        let (t, p) = (crowd.times[n], crowd.feet[n][k]);
        vec![json!(round(t, 3)), json!(round(p.0, 3)), json!(round(p.1, 3)), json!(jumped(t, &crowd.people[n][k], crowd))]
    }).collect()
}

/// 0.4〜0.6秒前に、同じ所に人の箱がなければ、動いてきて跳んだ人とみなす。立っている観客や審判と区別する。
fn jumped(t: f64, b: &Box4, crowd: &Crowd) -> bool {
    let before = crowd.span(t - 0.6, t - 0.4);
    !before.is_empty() && before.flat_map(|n| &crowd.people[n]).all(|o| overlap(b, o) < 0.3)
}

fn overlap(a: &Box4, b: &Box4) -> f64 {
    let (w, h) = (a[2].min(b[2]) - a[0].max(b[0]), a[3].min(b[3]) - a[1].max(b[1]));
    if w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let size = |b: &Box4| (b[2] - b[0]) * (b[3] - b[1]);
    w * h / (size(a) + size(b) - w * h)
}

/// リングの真下へ、ネットを抜けて落ちるボールが見えたか。
fn dropped<'a>(blobs: impl Iterator<Item = &'a Blob>, rim: Rim, meter: f64) -> bool {
    let mut line: Vec<&Blob> = vec![];
    for b in blobs {
        if (b[1] - rim.0).abs() > 0.45 * meter || !(0.3 * meter..=2.2 * meter).contains(&(b[2] - rim.1)) {
            continue;
        }
        if let Some(l) = line.last() {
            let fall = b[2] - l[2];
            if b[0] - l[0] > 0.12 || fall <= 0.0 || fall > 0.3 * meter {
                line.clear();
            }
        }
        line.push(b);
        let fall = b[2] - line[0][2];
        if line.len() >= 3 && line[0][2] - rim.1 <= 0.9 * meter && fall >= 0.15 * meter && (b[1] - line[0][1]).abs() <= 0.35 * fall {
            return true;
        }
    }
    false
}

/// リングから外へ弾んだボールが見えたか。落ちるのが見えないだけでは、体に隠れた成功と区別できない。
fn bounced(shot: &Flight, later: &[Flight], rim: Rim, meter: f64) -> bool {
    let c = (rim.0, rim.1);
    later.iter().find(|f| (-0.1..=1.6).contains(&(f.start - shot.end)) && dist(spot(&f.path[0]), c) <= NEAR_RIM * meter).is_some_and(|f| {
        let last = spot(&f.path[f.path.len() - 1]);
        dist(last, c) >= 0.6 * meter && (last.0 - c.0).abs() > 0.35 * meter
    })
}

fn stored(path: &[Blob]) -> Vec<[f64; 3]> {
    path.iter().map(|p| [round(p[0], 3), round(p[1], 1), round(p[2], 1)]).collect()
}

/// ゴール下のシュートは弧が短く、放物線では拾えないことがある。直前のシュートのこぼれ球でないのに、ボールがリングの脇に上がっていればシュートとする。
fn close_shots(out: &mut Vec<Flight>, blobs: &[Blob], rim: Rim, meter: f64, crowd: &Crowd) {
    let mut groups: Vec<Vec<Blob>> = vec![];
    for b in blobs {
        if (b[1] - rim.0).abs() < 0.9 * meter && -1.3 * meter < b[2] - rim.1 && b[2] - rim.1 < 0.3 * meter {
            match groups.last_mut() {
                Some(g) if b[0] - g[g.len() - 1][0] < 0.5 => g.push(*b),
                _ => groups.push(vec![*b]),
            }
        }
    }
    for g in groups {
        let ([t, x, y], last) = (g[0], g[g.len() - 1]);
        let (end, mid) = (last[0].min(t + 0.6), g[g.len() / 2][0]);
        if g.len() < 4 || lowest(g.iter().map(|p| p[2])) > rim.1 + 0.2 * meter || out.iter().any(|f| f.hoop.is_some() && f.start - 0.3 <= mid && mid <= f.end + 2.5) {
            continue;
        }
        if let Some(same) = out.iter_mut().find(|f| f.start - 0.15 <= t && t <= f.end && !f.from.is_empty() && t - f.start <= 0.8) {
            if (same.path[0][1] - rim.0).abs() <= 1.5 * meter {
                same.hoop = Some(rim.3);
            }
            continue;
        }
        if (last[1] - x).abs() > 1.2 * meter {
            continue; // 前を横切るパス
        }
        // 打った人は、直前にボールの下にいた人から選ぶ
        let n = nearest(crowd.times, t - 0.3);
        let mut below: Vec<(f64, usize)> = crowd.people[n].iter().enumerate().map(|(i, b)| (dist((x, y), ((b[0] + b[2]) / 2.0, b[1])), i)).collect();
        below.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let from: Vec<Vec<f64>> = below.iter().take(3).filter(|b| b.0 <= 2.5 * meter).map(|b| { let p = crowd.feet[n][b.1]; vec![round(p.0, 3), round(p.1, 3)] }).collect();
        if !from.is_empty() {
            let path = stored(&g.iter().copied().filter(|p| p[0] <= end).collect::<Vec<_>>());
            out.push(Flight { start: round(t, 3), end: round(end, 3), hoop: Some(rim.3), from, to: vec![], path, by: None, guess: None });
        }
    }
}

/// リングに触れず、すぐ横を上から落ちたか(エアボール)。
fn falls_past(path: &[Blob], rim: Rim, meter: f64) -> bool {
    lowest(path.iter().map(|p| p[2])) <= rim.1 - 0.3 * meter
        && path.windows(2).any(|w| w[0][2] < rim.1 && rim.1 <= w[1][2] && ((w[0][1] + w[1][1]) / 2.0 - rim.0).abs() <= 0.8 * meter)
}

/// 保存する形の飛球。size: リング付近でのボールの直径(px)
pub fn flights(blobs: &[Blob], crowd: &Crowd, hoops: &[Rim], size: f64, nets: &Nets) -> Vec<Flight> {
    let (meter, mut out): (f64, Vec<Flight>) = (size / BALL, vec![]);
    let blobs = outside_people(blobs, crowd.times, crowd.people, hoops);
    for (a, lost) in arcs(&blobs, size) {
        let (first, last) = (a[0], a[a.len() - 1]);
        let curve = Curve::fit(&a, first[0]);
        let (i, j) = (nearest(crowd.times, first[0]), nearest(crowd.times, last[0]));
        let (from, mut hoop) = (within_reach(first[1], first[2], &crowd.people[i], &crowd.feet[i]), None);
        let long = last[0] - first[0];
        for &rim in hoops {
            let c = (rim.0, rim.1);
            // リング付近は見失いやすいので、途切れたときだけ少し先まで延ばす。通り過ぎるパスは終点が遠くなる
            // リングの上で放物線が2つに分かれることもあるので、上から落ちてくる途中なら、見えていても延ばす
            let falling = last[2] < c.1 && curve.y[1] + 2.0 * curve.y[2] * long > 0.0;
            let (start, stop) = (long - 0.1, long + if lost || falling { 0.4 } else { 0.01 });
            let tail = (0..((stop - start) / 0.02).ceil() as usize).map(|n| curve.at(first[0] + start + n as f64 * 0.02));
            // リングより低い所へ来るのは、ゴール下へのパス
            let tail = lowest(tail.filter(|p| p.1 <= c.1 + 0.2 * meter).map(|p| dist(p, c)));
            if !from.is_empty() && (tail <= NEAR_RIM * meter || falls_past(&a, rim, meter)) {
                hoop = Some(rim);
            }
        }
        let before = out.iter().rfind(|f| f.hoop.is_some());
        // リングで跳ねたボールは、新しいシュートではない
        let hoop = hoop.filter(|h| !before.is_some_and(|b| first[0] - b.end <= 1.5 && dist(spot(&first), (h.0, h.1)) <= NEAR_RIM * meter));
        out.push(Flight { start: round(first[0], 3), end: round(last[0], 3), hoop: hoop.map(|h| h.3), from, to: within_reach(last[1], last[2], &crowd.people[j], &crowd.feet[j]), path: stored(&a), by: None, guess: None });
    }
    for &h in hoops {
        close_shots(&mut out, &blobs, h, meter, crowd);
    }
    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    for i in 0..out.len() {
        if let Some(&rim) = hoops.iter().find(|h| Some(h.3) == out[i].hoop) {
            let f = &out[i];
            let by = release(f.start, f.path[0][1], f.path[0][2], crowd, meter);
            let guess = outcome(f, &out[i + 1..], &blobs, rim, meter, nets);
            (out[i].by, out[i].guess) = (Some(by), guess.map(String::from));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::Track;

    const SIZE: f64 = 11.0;
    const METER: f64 = SIZE / BALL;
    const RIM: Rim = (724.0, 232.0, 10.0, 0);
    const C: P = (RIM.0, RIM.1);
    const SHOOTER: Box4 = [480.0, 330.0, 510.0, 420.0];

    /// 0.05秒ごとの放物線。v: m/秒 (縦は上向き)
    fn arc(from: P, v: P, t0: f64, n: usize) -> Vec<Blob> {
        (0..n).map(|i| i as f64 * 0.05).map(|t| [t0 + t, from.0 + v.0 * METER * t, from.1 - (v.1 * t - 4.9 * t * t) * METER]).collect()
    }

    fn toward(from: P, to: P, seconds: f64, n: usize) -> Vec<Blob> {
        arc(from, ((to.0 - from.0) / METER / seconds, (from.1 - to.1) / METER / seconds + 4.9 * seconds), 1.0, n)
    }

    fn shot() -> Vec<Blob> {
        toward((500.0, 320.0), C, 1.0, 20)
    }

    fn watch(blobs: &[Blob], people: &[Box4], nets: &Nets) -> Vec<Flight> {
        let mut blobs = blobs.to_vec();
        blobs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let times: Vec<f64> = (0..60).map(|i| i as f64 / 10.0).collect();
        let feet: Vec<P> = (0..people.len()).map(|i| (4.0, 7.0 + i as f64)).collect();
        flights(&blobs, &Crowd { times: &times, people: &vec![people.to_vec(); 60], feet: &vec![feet; 60] }, &[RIM], SIZE, nets)
    }

    fn run(blobs: &[Blob], people: &[Box4]) -> Vec<Flight> {
        watch(blobs, people, &Nets::default())
    }

    fn hoops(found: &[Flight]) -> Vec<Option<usize>> {
        found.iter().map(|f| f.hoop).collect()
    }

    /// shaking の間だけネットの部分にボールが見える映像から切り出したもの
    fn nets(shaking: P, end: f64) -> Nets {
        let (mut times, mut all) = (vec![], vec![]);
        for t in (0..(end * 30.0).round() as usize).map(|i| i as f64 / 30.0) {
            times.push(t);
            let ball = |x: i32, y: i32| shaking.0 <= t && t <= shaking.1 && (x - 724).pow(2) + (y - 245).pow(2) <= 36;
            all.extend((235..256).flat_map(|y| (711..738).flat_map(move |x| if ball(x, y) { [40, 140, 230] } else { [120; 3] })));
        }
        Nets { times, views: vec![(27 * 21 * 3, all)] }
    }

    #[test]
    fn shot_reaches_rim() {
        assert_eq!(hoops(&run(&toward((500.0, 320.0), C, 1.0, 18), &[SHOOTER])), [Some(0)]);
    }

    #[test]
    fn long_shot_split_in_two_arcs_starts_at_release() {
        // 遠くからのシュートは空気抵抗と遠近で減速して見え、リングの手前で放物線が2つに分かれる(実際の映像の動き)
        let shot: Vec<Blob> = (0..40).map(|i| i as f64 / 30.0).map(|t| {
            [1.0 + t, C.0 + (6.38 - 6.6 * t + t * t) * METER, C.1 - (-0.75 + 8.6 * t - 7.5 * t * t + 1.05 * t.powi(3)) * METER]
        }).collect();
        let [_, x, y] = shot[0];
        let found = run(&shot, &[[x - 15.0, y + 5.0, x + 15.0, y + 95.0]]);
        assert_eq!(found.len(), 2);
        assert_eq!(found.iter().filter(|f| f.hoop.is_some()).map(|f| f.start).collect::<Vec<_>>(), [1.0]);
    }

    #[test]
    fn pass_crossing_in_front_of_rim_is_not_shot() {
        let found = run(&toward((500.0, 320.0), (948.0, 260.0), 1.4, 29), &[SHOOTER, [930.0, 250.0, 970.0, 400.0]]);
        assert!(lowest(found.iter().flat_map(|f| &f.path).map(|p| dist(spot(p), C))) < 1.2 * METER);
        assert_eq!(found.iter().map(|f| (f.hoop, f.to.clone())).collect::<Vec<_>>(), [(None, vec![vec![4.0, 8.0]])]);
    }

    #[test]
    fn rebound_without_shooter_is_not_shot() {
        assert_eq!(hoops(&run(&arc((730.0, 200.0), (0.5, 4.0), 1.0, 16), &[SHOOTER])), [None]);
    }

    #[test]
    fn layup_rolling_on_rim() {
        // 短い放物線のあと、リングの上をゆっくり転がる
        let mut blobs = toward((670.0, 290.0), (712.0, 218.0), 0.5, 10);
        let [t, x, y] = blobs[9];
        blobs.extend((1..14).map(|i| i as f64).map(|i| [t + 0.05 * i, x + i, y + 0.8 * i]));
        let found = run(&blobs, &[[640.0, 300.0, 680.0, 420.0]]);
        assert_eq!(hoops(&found), [Some(0)]);
        assert!(found[0].end < blobs[blobs.len() - 1][0]);
    }

    #[test]
    fn jumper_is_told_from_a_standing_spectator() {
        let (still, before, air) = ([300.0, 300.0, 340.0, 400.0], [420.0, 380.0, 470.0, 500.0], [480.0, 325.0, 510.0, 400.0]);
        let crowd = Crowd { times: &[0.5, 1.0], people: &[vec![still, before], vec![still, air]], feet: &[] };
        assert_eq!((jumped(1.0, &air, &crowd), jumped(1.0, &still, &crowd)), (true, false));
        assert!(!jumped(1.0, &air, &Crowd { times: &[1.0], people: &[vec![air]], feet: &[] })); // 映像の始まりで、前の様子が分からない
    }

    #[test]
    fn shooter_is_under_the_ball_not_the_nearest_body() {
        // 守る人(右)の箱の中にボールが入っていても、上端に近い打った人(左)を選ぶ
        let (shooter, defender) = ([470.0, 325.0, 500.0, 420.0], [495.0, 270.0, 535.0, 425.0]);
        let crowd = Crowd { times: &[1.0], people: &[vec![defender, shooter]], feet: &[vec![(4.0, 7.0), (4.0, 8.0)]] };
        let by = release(1.0, 500.0, 320.0, &crowd, METER);
        assert_eq!(json!(by), json!([[1.0, 4.0, 8.0, false]]));
        let f = Flight { start: 1.0, end: 1.5, hoop: Some(0), from: vec![vec![4.0, 7.0], vec![4.0, 8.0]], to: vec![], path: vec![], by: Some(by), guess: None };
        let tracks = [0, 1].map(|i| Track {
            id: i, team: i, name: String::new(), distance: 0.0, seconds: 0.0, points: (0..60).map(|t| [t as f64 / 10.0, 4.0, 8.0 - i as f64]).collect(), rest: Default::default(),
        });
        assert_eq!(crate::ball::possession(&[], &tracks, &[f]).1, [(1.0, Some(0))]);
    }

    #[test]
    fn outcome_needs_evidence() {
        let t = shot()[19][0];
        let guess = |more: Vec<Blob>| run(&[shot(), more].concat(), &[SHOOTER])[0].guess.clone();
        let net = (0..6).map(|i| i as f64).map(|i| [t + 0.3 + 0.05 * i, 724.0, 252.0 + 9.0 * i]).collect();
        assert_eq!(guess(net).as_deref(), Some("made"));
        assert_eq!(guess(arc((724.0, 222.0), (1.5, 3.0), t + 0.05, 16)).as_deref(), Some("miss"));
        assert_eq!(guess(arc((724.0, 222.0), (0.4, 4.5), t + 0.05, 22)).as_deref(), Some("miss")); // 高く弾んで輪のすぐ外へ落ちる
        assert_eq!(guess(vec![]), None); // 見失ったときは決めつけない
    }

    #[test]
    fn short_shot_under_the_rim() {
        let near = [690.0, 270.0, 720.0, 360.0];
        // 弧とは言えない短い動き
        let tip = |later: f64, down: f64| (0..8).map(|i| i as f64).map(|i| [1.0 + i / 30.0 + later, 712.0 + i, down + if i < 4.0 { 236.0 - 3.0 * i } else { 224.0 + 2.0 * i }]).collect::<Vec<_>>();
        assert_eq!(hoops(&run(&tip(0.0, 0.0), &[near])), [Some(0)]);
        assert!(run(&tip(0.0, 40.0), &[near]).iter().all(|f| f.hoop.is_none())); // リングより低い
        let found = run(&[shot(), tip(2.0, 0.0)].concat(), &[SHOOTER, near]);
        assert_eq!(found.iter().filter(|f| f.hoop.is_some()).count(), 1); // こぼれ球
    }

    #[test]
    fn net_decides_when_the_ball_is_lost() {
        let end = run(&shot(), &[SHOOTER])[0].end;
        let guess = |shaking, until, more: Vec<Blob>| watch(&[shot(), more].concat(), &[SHOOTER], &nets(shaking, until))[0].guess.clone();
        assert_eq!(guess((end + 0.1, end + 0.5), 6.0, vec![]).as_deref(), Some("made"));
        assert_eq!(guess((9.0, 9.0), 6.0, vec![]).as_deref(), Some("miss")); // 揺れなかった
        assert_eq!(guess((end + 0.1, end + 0.27), 6.0, vec![]), None); // 手前を横切っただけかもしれない
        assert_eq!(guess((9.0, 9.0), end + 0.5, vec![]), None); // 見届ける前に映像が終わった
        let away = arc((724.0, 226.0), (2.5, 1.0), 2.1, 14);
        assert_eq!(guess((end + 0.4, end + 0.8), 6.0, away).as_deref(), Some("made")); // 弾んでから入った
    }

    #[test]
    fn player_box_containing_rim_is_ignored() {
        let found = run(&shot(), &[SHOOTER, [690.0, 200.0, 760.0, 300.0]]);
        assert_eq!(found[0].path.last().unwrap()[0], round(shot()[19][0], 3));
    }

    #[test]
    fn straight_and_random_motion_ignored() {
        let line: Vec<Blob> = (0..20).map(|i| i as f64).map(|i| [1.0 + i * 0.05, 500.0 + 10.0 * i, 300.0]).collect();
        assert!(run(&line, &[SHOOTER]).is_empty());
        let mut seed = 1u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 * 700.0
        };
        let noise: Vec<Blob> = (0..100).map(|i| [i as f64 * 0.05, random(), random()]).collect();
        assert!(run(&noise, &[SHOOTER]).is_empty());
    }
}
