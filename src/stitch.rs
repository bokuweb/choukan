//! 1コマごとの検出をつないで、1人1本の軌跡にする。
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};

use crate::edits::measure;
use crate::geometry::{Box4, M3, foot, on_court};
use crate::num::{P, assign, dist, highest, least, lowest, median, most, round};
use crate::track::Track;

pub const NONE: usize = 100; // 背番号が読めない。0〜99は番号そのもの
const SURE: f64 = 0.7; // 番号を読めたとみなす確率
const LIGHTNESS: f64 = 0.3; // 照明や影で大きく揺れる明るさは軽く見る
const GAP: f64 = 1.0; // 秒。これより長く見失ったら、いったん切る

pub type Lab = [f64; 3];

/// 1コマで見つかった人たち
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub t: f64,
    pub people: Vec<Person>,
}

#[derive(Clone, Debug, Default)]
pub struct Person {
    pub place: Box4,
    /// 服の色
    pub shirt: Option<Lab>,
    /// 頭・胴・腰・脚の色の分布
    pub look: Option<Vec<f32>>,
    /// 背番号の確率
    pub number: Option<Vec<f32>>,
}

fn color_distance(a: &Lab, b: &Lab) -> f64 {
    (((a[0] - b[0]) * LIGHTNESS).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn middle(colors: &[Lab]) -> Option<Lab> {
    (!colors.is_empty()).then(|| std::array::from_fn(|n| median(colors.iter().map(|c| c[n]).collect())))
}

/// 追っている途中の軌跡。who はその時刻の人
struct Line<'a> {
    t: Vec<f64>,
    p: Vec<P>,
    who: Vec<&'a Person>,
    v: P,
    /// 読めた背番号
    n: Vec<Option<usize>>,
}

impl Line<'_> {
    fn colors(&self) -> Vec<Lab> {
        self.who.iter().filter_map(|w| w.shirt).collect()
    }
}

/// コート座標(m)上の等速予測と、全体で最も無理のない組み合わせ。
fn follow<'a>(frames: &'a [Frame], h: &M3, half: bool) -> Vec<Line<'a>> {
    const COLOR: (f64, f64) = (40.0, 1.5); // 位置1m分のずれとみなす色の差と、その上限
    const MEMORY: usize = 15;
    const GATE: f64 = 1.5;
    const BLEND: f64 = 0.2;
    const FAR: f64 = 1e6;
    let (mut lines, mut active): (Vec<Line>, Vec<usize>) = (vec![], vec![]);
    for f in frames {
        let found: Vec<(P, &Person)> = f.people.iter().map(|w| (foot(h, &w.place), w)).filter(|x| on_court(x.0, half)).collect();
        active.retain(|&k| f.t - lines[k].t[lines[k].t.len() - 1] <= GAP);
        let mut free = vec![true; found.len()];
        let cost: Vec<Vec<f64>> = active.iter().map(|&k| {
            let k = &lines[k];
            let n = k.t.len();
            let (dt, last) = (f.t - k.t[n - 1], k.p[n - 1]);
            let pred = (last.0 + k.v.0 * dt.min(0.5), last.1 + k.v.1 * dt.min(0.5));
            let recent = middle(&k.who[n.saturating_sub(MEMORY)..].iter().filter_map(|w| w.shirt).collect::<Vec<_>>());
            found.iter().map(|(p, w)| {
                let d = dist(*p, pred);
                let c = recent.zip(w.shirt).map_or(0.0, |(a, b)| (color_distance(&a, &b) / COLOR.0).min(COLOR.1));
                if d < GATE + 4.0 * dt { d + c } else { FAR }
            }).collect()
        }).collect();
        for (i, j) in assign(&cost) {
            if cost[i][j] >= FAR {
                continue;
            }
            let k = &mut lines[active[i]];
            let (dt, last) = (f.t - k.t[k.t.len() - 1], k.p[k.p.len() - 1]);
            let p = found[j].0;
            if dt > 0.0 {
                let v = ((p.0 - last.0) / dt, (p.1 - last.1) / dt);
                let s = (9.0 / v.0.hypot(v.1).max(1e-6)).min(1.0) * BLEND;
                k.v = ((1.0 - BLEND) * k.v.0 + s * v.0, (1.0 - BLEND) * k.v.1 + s * v.1);
            }
            k.t.push(f.t);
            k.p.push(p);
            k.who.push(found[j].1);
            free[j] = false;
        }
        for (_, (p, who)) in found.iter().enumerate().filter(|x| free[x.0]) {
            active.push(lines.len());
            lines.push(Line { t: vec![f.t], p: vec![*p], who: vec![who], v: (0.0, 0.0), n: vec![] });
        }
    }
    lines
}

/// OpenCVと同じ乱数。組分けの結果をそろえるために使う
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = (self.0 as u32 as u64) * 4164903690 + (self.0 >> 32);
        self.0 as u32
    }

    fn unit(&mut self) -> f64 {
        let t = self.next() as u64;
        ((t << 32) | self.next() as u64) as f64 * 5.421_010_862_427_522e-20
    }
}

fn apart(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    (0..3).map(|n| (a[n] - b[n]) * (a[n] - b[n])).sum()
}

/// k平均法で k 組に分ける。始め方を変えて10回試し、最もまとまったものを選ぶ。
fn clusters(data: &[[f32; 3]], k: usize) -> Vec<usize> {
    let (mut rng, n) = (Random(0xffff_ffff), data.len());
    let mut best = (f64::INFINITY, vec![]);
    for _ in 0..10 {
        // 互いに離れた点を、中心の初めの位置に選ぶ
        let mut centers = vec![data[rng.next() as usize % n]];
        let mut far: Vec<f32> = data.iter().map(|d| apart(d, &centers[0])).collect();
        let mut sum: f64 = far.iter().map(|&d| d as f64).sum();
        while centers.len() < k {
            let mut pick: Option<(f64, usize, Vec<f32>)> = None;
            for _ in 0..3 {
                let mut p = rng.unit() * sum;
                let c = far[..n - 1].iter().position(|&d| { p -= d as f64; p <= 0.0 }).unwrap_or(n - 1);
                let next: Vec<f32> = data.iter().zip(&far).map(|(d, f)| apart(d, &data[c]).min(*f)).collect();
                let s = next.iter().map(|&d| d as f64).sum();
                if pick.as_ref().is_none_or(|b| s < b.0) {
                    pick = Some((s, c, next));
                }
            }
            let (s, c, next) = pick.unwrap();
            centers.push(data[c]);
            (sum, far) = (s, next);
        }
        let mut labels = vec![0; n];
        for turn in 1.. {
            let mut shift = f64::INFINITY;
            if turn > 1 {
                let (mut sums, mut count) = (vec![[0f32; 3]; k], vec![0; k]);
                for (d, &l) in data.iter().zip(&labels) {
                    (0..3).for_each(|j| sums[l][j] += d[j]);
                    count[l] += 1;
                }
                for empty in 0..k {
                    if count[empty] > 0 {
                        continue;
                    }
                    // 空の組には、最も大きい組の、中心から最も遠い点を移す
                    let big = most(0..k, |&x| count[x]).unwrap();
                    let c = sums[big].map(|v| v * (1.0 / count[big] as f32));
                    let out = (0..n).filter(|&i| labels[i] == big).max_by(|&a, &b| apart(&data[a], &c).total_cmp(&apart(&data[b], &c))).unwrap();
                    (count[big], count[empty], labels[out]) = (count[big] - 1, 1, empty);
                    (0..3).for_each(|j| { sums[big][j] -= data[out][j]; sums[empty][j] += data[out][j] });
                }
                let new: Vec<[f32; 3]> = sums.iter().zip(&count).map(|(s, &c)| s.map(|v| v * (1.0 / c as f32))).collect();
                shift = new.iter().zip(&centers).map(|(a, b)| (0..3).map(|j| ((a[j] - b[j]) as f64).powi(2)).sum::<f64>()).fold(0.0, f64::max);
                centers = new;
            }
            if turn == 50 || shift <= 0.1 * 0.1 {
                break;
            }
            labels = data.iter().map(|d| least(0..k, |&c| apart(d, &centers[c])).unwrap()).collect();
        }
        let spread: f64 = data.iter().zip(&labels).map(|(d, &l)| apart(d, &centers[l]) as f64).sum();
        if spread < best.0 {
            best = (spread, labels);
        }
    }
    best.1
}

/// 服の色で2チームに分ける。審判や控えなど、どちらでもない人は -1。
///
/// 色の組の決め方は、同じ時刻に映る両チームの人数がそろうものを選ぶ。ずれを重く見ないと、審判を片方のチームに含めてしまう。
fn split_teams(tracks: &[(Vec<f64>, Vec<Lab>)]) -> Vec<i64> {
    const STEP: f64 = 0.5;
    if tracks.len() < 2 {
        return vec![0; tracks.len()];
    }
    let data: Vec<[f32; 3]> = tracks.iter().map(|k| {
        let c = middle(&k.1).unwrap_or([0.0, 128.0, 128.0]);
        [c[0] as f32 * LIGHTNESS as f32, c[1] as f32, c[2] as f32]
    }).collect();
    let (start, end) = (lowest(tracks.iter().map(|k| k.0[0])), highest(tracks.iter().map(|k| k.0[k.0.len() - 1])));
    let times: Vec<f64> = (0..((end + STEP - start) / STEP).ceil() as usize).map(|n| start + n as f64 * STEP).collect();
    // 見失っていた間は数えない。離れた断片をつないだ軌跡を、ずっと映っていた人として数えると、人数の比べ方が狂う
    let seen: Vec<Vec<bool>> = tracks.iter().map(|(t, _)| times.iter().map(|x| {
        let i = t.partition_point(|v| v < x);
        (x - t[i.saturating_sub(1)]).abs().min((x - t[i.min(t.len() - 1)]).abs()) <= STEP
    }).collect()).collect();
    let mut best: Option<(f64, Vec<i64>)> = None;
    for n in 2..=data.len().min(5) {
        let labels = clusters(&data, n);
        let mut count = vec![vec![0i64; times.len()]; n];
        for (row, &l) in seen.iter().zip(&labels) {
            row.iter().zip(&mut count[l]).for_each(|(s, c)| *c += *s as i64);
        }
        for i in 0..n {
            for j in i + 1..n {
                let total: f64 = (0..times.len()).map(|x| {
                    let (a, b) = (count[i][x], count[j][x]);
                    let rest = count.iter().map(|c| c[x]).sum::<i64>() - a - b;
                    (2 * a.min(b) - 2 * (a - b).abs()) as f64 - 0.5 * rest as f64
                }).sum();
                let score = total / times.len() as f64 - 0.1 * n as f64;
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, labels.iter().map(|&l| if l == i { 0 } else if l == j { 1 } else { -1 }).collect()));
                }
            }
        }
    }
    best.unwrap().1
}

/// 同じ番号の相手選手と区別するため、この映像の両チームの服の色のどちらに近いかを見る。
///
/// チーム間の色の差は映像によって違うので、決まった基準では分けられない。
struct Shirts(Vec<Lab>);

impl Shirts {
    fn new(lines: &[Line]) -> Self {
        if lines.len() < 2 {
            return Shirts(vec![]);
        }
        let all: Vec<_> = lines.iter().map(|k| (k.t.clone(), k.colors())).collect();
        let teams = split_teams(&all);
        let colors = [0, 1].map(|n| middle(&all.iter().zip(&teams).filter(|x| *x.1 == n).flat_map(|x| x.0.1.iter().copied()).collect::<Vec<_>>()));
        Shirts(colors.into_iter().collect::<Option<Vec<_>>>().unwrap_or_default())
    }

    fn side(&self, c: &Lab) -> usize {
        least(0..self.0.len(), |&n| color_distance(&self.0[n], c)).unwrap_or(0)
    }

    fn same(&self, a: &Option<Lab>, b: &Option<Lab>) -> bool {
        a.as_ref().map_or(0, |c| self.side(c)) == b.as_ref().map_or(0, |c| self.side(c))
    }
}

/// 読めた番号。twins は、9が99に見えるような読み違いを1桁に直す番号
fn reading(n: &Option<Vec<f32>>, twins: &[usize]) -> Option<usize> {
    let mut n: Vec<f64> = n.as_ref()?[..NONE].iter().map(|&v| v as f64).collect();
    for &d in twins {
        n[d] += n[11 * d];
        n[11 * d] = 0.0;
    }
    most(0..NONE, |&i| n[i]).filter(|&i| n[i] >= SURE)
}

/// 背番号を読む。ゾロ目より1桁の方がずっと多く読めていれば、同じ番号とみなす。
fn read_numbers(lines: &mut [Line]) {
    let mut seen = [0; NONE];
    for n in lines.iter().flat_map(|k| &k.who).filter_map(|w| reading(&w.number, &[])) {
        seen[n] += 1;
    }
    let twins: Vec<usize> = (1..10).filter(|&n| seen[n] > 2 * seen[11 * n]).collect();
    for k in lines {
        k.n = k.who.iter().map(|w| reading(&w.number, &twins)).collect();
    }
}

type Crowd = HashMap<u64, Vec<(usize, P)>>;

/// 追っている相手が途中で入れ替わった所。読めた背番号か服の色が変わったら、その間で他の選手に最も近づいた時点とする。
fn swaps(at: usize, k: &Line, crowd: &Crowd, shirts: &Shirts) -> Vec<usize> {
    struct Run {
        who: (usize, usize),
        count: usize,
        first: usize,
        last: usize,
    }
    let mut runs: Vec<Run> = vec![];
    for i in 0..k.t.len() {
        let (Some(n), Some(c)) = (k.n[i], k.who[i].shirt) else { continue };
        let who = (n, shirts.side(&c));
        match runs.last_mut() {
            Some(r) if r.who == who => {
                r.count += 1;
                r.last = i;
            }
            _ => runs.push(Run { who, count: 1, first: i, last: i }),
        }
    }
    let mut steady: Vec<Run> = vec![];
    for run in runs.into_iter().filter(|r| r.count >= 3) {
        match steady.last_mut() {
            Some(s) if s.who == run.who => s.last = run.last,
            _ => steady.push(run),
        }
    }
    let near = |i: &usize| lowest(crowd[&k.t[*i].to_bits()].iter().filter(|x| x.0 != at).map(|x| dist(k.p[*i], x.1)));
    steady.windows(2).map(|w| least(w[0].last + 1..w[1].first + 1, near).unwrap()).collect()
}

/// 見失った所などで切った断片
#[derive(Clone)]
struct Part {
    t: Vec<f64>,
    p: Vec<P>,
    c: Vec<Lab>,
    shirt: Option<Lab>,
    look: Option<Vec<f64>>,
    votes: Vec<f64>,
    enter: P,
    leave: P,
}

impl Part {
    fn first(&self) -> f64 {
        self.t[0]
    }

    fn last(&self) -> f64 {
        self.t[self.t.len() - 1]
    }

    fn end(&self) -> P {
        self.p[self.p.len() - 1]
    }

    fn overlap(&self, o: &Part) -> f64 {
        self.last().min(o.last()) - self.first().max(o.first())
    }
}

/// 直線の傾きと、t=0 での値
fn line(t: &[f64], v: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = t.len() as f64;
    let (mt, mv) = (t.iter().sum::<f64>() / n, v.clone().sum::<f64>() / n);
    let (mut a, mut b) = (0.0, 0.0);
    for (t, v) in t.iter().zip(v) {
        a += (t - mt) * (v - mv);
        b += (t - mt) * (t - mt);
    }
    let k = if b > 0.0 { a / b } else { 0.0 };
    (k, mv - k * mt)
}

/// 端の0.5秒の平均速度 (m/秒)
fn velocity(t: &[f64], p: &[P]) -> P {
    if t.len() < 3 {
        return (0.0, 0.0);
    }
    let v = (line(t, p.iter().map(|q| q.0)).0, line(t, p.iter().map(|q| q.1)).0);
    let s = (6.0 / v.0.hypot(v.1).max(1e-6)).min(1.0);
    (v.0 * s, v.1 * s)
}

/// 見失った所と、人が入れ替わった所で切り、つなぎ直しに使う特徴を付ける。重なった直後は別人を追っていることがあるため。
fn pieces(at: usize, k: &Line, crowd: &Crowd, shirts: &Shirts) -> Vec<Part> {
    let n = k.t.len();
    if n < 2 {
        return vec![];
    }
    let gaps: Vec<f64> = k.t.windows(2).map(|w| w[1] - w[0]).collect();
    let usual = median(gaps.clone());
    let mut cuts: BTreeSet<usize> = swaps(at, k, crowd, shirts).into_iter().collect();
    cuts.extend([0, n]);
    cuts.extend(gaps.iter().enumerate().filter(|g| *g.1 > 1.5 * usual).map(|g| g.0 + 1));
    let cuts: Vec<usize> = cuts.into_iter().collect();
    cuts.windows(2).filter(|w| w[1] - w[0] >= 2).map(|w| {
        let (i, j) = (w[0], w[1]);
        let (t, p, who) = (&k.t[i..j], &k.p[i..j], &k.who[i..j]);
        let c: Vec<Lab> = who.iter().filter_map(|w| w.shirt).collect();
        let looks: Vec<&Vec<f32>> = who.iter().filter_map(|w| w.look.as_ref()).collect();
        let look = looks.first().map(|f| (0..f.len()).map(|n| looks.iter().map(|l| l[n] as f64).sum::<f64>() / looks.len() as f64).collect());
        let mut votes = vec![0.0; NONE];
        k.n[i..j].iter().flatten().for_each(|&n| votes[n] += 1.0);
        let (a, b) = (t.partition_point(|x| x - t[0] <= 0.5), t.partition_point(|x| t[t.len() - 1] - x > 0.5));
        Part { t: t.to_vec(), p: p.to_vec(), shirt: middle(&c), c, look, votes, enter: velocity(&t[..a], &p[..a]), leave: velocity(&t[b..], &p[b..]) }
    }).collect()
}

/// 票の集まりから決めた背番号。決められなければ None。
fn number(votes: &[f64], enough: f64) -> Option<usize> {
    most(0..votes.len(), |&n| votes[n]).filter(|&n| votes[n] >= enough && votes[n] >= 0.6 * votes.iter().sum::<f64>())
}

/// 同じ人とみなした断片の集まり
#[derive(Clone)]
struct Group {
    parts: Vec<Part>,
    votes: Vec<f64>,
    shirt: (Option<Lab>, f64),
    look: (Option<Vec<f64>>, f64),
}

impl From<Part> for Group {
    fn from(p: Part) -> Self {
        let size = p.t.len() as f64;
        Group { votes: p.votes.clone(), shirt: (p.shirt, size), look: (p.look.clone(), size), parts: vec![p] }
    }
}

impl Group {
    fn number(&self) -> Option<usize> {
        number(&self.votes, 3.0)
    }

    /// 1つにする。色は長さで重み付けした平均。
    fn join(mut self, b: Group) -> Group {
        fn mean(x: &[f64], m: f64, y: &[f64], n: f64) -> Vec<f64> {
            x.iter().zip(y).map(|(x, y)| (x * m + y * n) / (m + n)).collect()
        }
        self.parts.extend(b.parts);
        self.parts.sort_by(|x, y| x.first().total_cmp(&y.first()));
        self.votes.iter_mut().zip(&b.votes).for_each(|(x, y)| *x += y);
        self.shirt = match (self.shirt, b.shirt) {
            ((Some(x), m), (Some(y), n)) => (Some(mean(&x, m, &y, n).try_into().unwrap()), m + n),
            ((None, _), y) => y,
            (x, _) => x,
        };
        self.look = match (self.look, b.look) {
            ((Some(x), m), (Some(y), n)) => (Some(mean(&x, m, &y, n)), m + n),
            ((None, _), y) => y,
            (x, _) => x,
        };
        self
    }
}

const OVERLAP: f64 = 0.3; // 秒。同じ人とみなせる、断片どうしの重なり
const REACH: f64 = 7.0; // m/秒。見失っている間に走れる速さ
const LIMIT: f64 = 6.0; // これより不自然なら、つながない

/// 2つの集まりが同じ人だとしたときの不自然さ。同じ時刻に両方が映っているなら別人。
fn misfit(a: &Group, b: &Group, shirts: &Shirts) -> f64 {
    const LONGEST: f64 = 5.0;
    const NO: f64 = f64::INFINITY;
    let mut order: Vec<(usize, &Part)> = vec![];
    let both = |order: &mut Vec<_>| {
        order.extend(a.parts.iter().map(|k| (0, k)).chain(b.parts.iter().map(|k| (1, k))));
    };
    if let (Some(x), Some(y)) = (a.number(), b.number()) {
        if x != y || !shirts.same(&a.shirt.0, &b.shirt.0) {
            return NO;
        }
        // 同じ番号と色なら、長く見失っていても同じ人。同時に2人映っていないことだけを確かめる
        both(&mut order);
        order.sort_by(|x, y| (x.1.first(), x.1.last(), x.0).partial_cmp(&(y.1.first(), y.1.last(), y.0)).unwrap());
        if order.windows(2).any(|w| w[0].0 != w[1].0 && w[1].1.first() < w[0].1.last() - OVERLAP) {
            return NO;
        }
        return a.shirt.0.zip(b.shirt.0).map_or(0.0, |(x, y)| color_distance(&x, &y)) / 20.0 - 5.0;
    }
    let ends = |g: &Group| (g.parts[0].first(), g.parts[g.parts.len() - 1].last());
    if ends(b).0 - ends(a).1 > LONGEST || ends(a).0 - ends(b).1 > LONGEST {
        return NO;
    }
    both(&mut order);
    order.sort_by(|x, y| (x.1.first(), x.0).partial_cmp(&(y.1.first(), y.0)).unwrap());
    let mut far: f64 = 0.0;
    for w in order.windows(2) {
        let ((x, u), (y, v)) = (w[0], w[1]);
        if x == y {
            continue;
        }
        let gap = v.first() - u.last();
        if !(-OVERLAP..=LONGEST).contains(&gap) {
            return NO;
        }
        let gap = gap.max(0.0);
        let half = gap.min(0.6) / 2.0;
        let (p, q) = (v.p[0], u.end());
        let d = dist((p.0 - v.enter.0 * half, p.1 - v.enter.1 * half), (q.0 + u.leave.0 * half, q.1 + u.leave.1 * half));
        if d > 1.2 + REACH * gap {
            return NO;
        }
        far = far.max((d / (0.8 + 1.5 * gap)).min(3.0) + 0.3 * gap);
    }
    let shirt = a.shirt.0.zip(b.shirt.0).map_or(0.5, |(x, y)| color_distance(&x, &y) / 20.0);
    let look = a.look.0.as_ref().zip(b.look.0.as_ref()).map_or(1.4, |(x, y)| 2.0 * x.iter().zip(y).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt());
    far + shirt + look
}

/// 損の小さい組から取り出すための並び
struct Pair(f64, usize, usize);

impl Ord for Pair {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then((o.1, o.2).cmp(&(self.1, self.2)))
    }
}

impl PartialOrd for Pair {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl PartialEq for Pair {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}

impl Eq for Pair {}

/// 動き・服の色・背番号が合う組から順に、同じ人としてまとめる。
fn join(groups: Vec<Group>, shirts: &Shirts) -> Vec<Group> {
    let mut groups: Vec<Option<Group>> = groups.into_iter().map(Some).collect();
    let mut heap = BinaryHeap::new();
    let compare = |groups: &[Option<Group>], i: usize, j: usize| -> Option<Pair> {
        let cost = misfit(groups[i].as_ref()?, groups[j].as_ref()?, shirts);
        (cost <= LIMIT).then_some(Pair(cost, i, j))
    };
    for i in 0..groups.len() {
        heap.extend((i + 1..groups.len()).filter_map(|j| compare(&groups, i, j)));
    }
    while let Some(Pair(_, i, j)) = heap.pop() {
        if groups[i].is_none() || groups[j].is_none() {
            continue;
        }
        let (a, b) = (groups[i].take().unwrap(), groups[j].take().unwrap());
        groups.push(Some(a.join(b)));
        let new = groups.len() - 1;
        heap.extend((0..new).filter_map(|n| compare(&groups, n, new)));
    }
    groups.into_iter().flatten().collect()
}

/// 同じ番号・同じ服なのに分かれている集まりを1人にする。
///
/// 別人の断片が混ざると、同時に2人映っていることになり join ではまとまらない。
/// 重なる断片は、その番号がよく読めた方を残し、残りは持ち主を探し直すためにばらす。
fn same_player(groups: Vec<Group>, shirts: &Shirts) -> Vec<Group> {
    let (mut out, mut done): (Vec<Group>, HashSet<usize>) = (vec![], HashSet::new());
    for (i, a) in groups.iter().enumerate() {
        if done.contains(&i) {
            continue;
        }
        let same: Vec<usize> = a.number().map_or(vec![], |n| {
            (i + 1..groups.len()).filter(|k| !done.contains(k) && groups[*k].number() == Some(n) && shirts.same(&a.shirt.0, &groups[*k].shirt.0)).collect()
        });
        if same.is_empty() {
            out.push(a.clone());
            continue;
        }
        let n = a.number().unwrap();
        done.extend(&same);
        let mut parts: Vec<&Part> = a.parts.iter().chain(same.iter().flat_map(|&k| &groups[k].parts)).collect();
        parts.sort_by(|x, y| (y.votes[n], y.t.len()).partial_cmp(&(x.votes[n], x.t.len())).unwrap());
        let mut kept: Vec<&Part> = vec![];
        for p in parts {
            if kept.iter().all(|k| p.overlap(k) <= OVERLAP) {
                kept.push(p);
            } else {
                out.push(p.clone().into());
            }
        }
        out.push(kept.into_iter().cloned().map(Group::from).reduce(Group::join).unwrap());
    }
    out
}

/// 映っている時間が重ならず、前後の位置から走って間に合うか
fn fits(g: &Group, part: &Part) -> bool {
    let near = |a: &Part, b: &Part| dist(a.end(), b.p[0]) <= 1.2 + REACH * (b.first() - a.last()).max(0.0);
    let (before, after): (Vec<&Part>, Vec<&Part>) = g.parts.iter().partition(|k| k.first() <= part.first());
    g.parts.iter().all(|k| part.overlap(k) <= OVERLAP)
        && most(before, |k| k.first()).is_none_or(|k| near(k, part)) && least(after, |k| k.first()).is_none_or(|k| near(part, k))
}

/// 番号の分からない断片の持ち主を、同じチームでその間に映っていない人が1人だけなら、その人に決める。
fn fill(groups: Vec<Group>, shirts: &Shirts) -> Vec<Group> {
    if shirts.0.is_empty() || groups.is_empty() {
        return groups;
    }
    let length = highest(groups.iter().map(|g| g.parts[g.parts.len() - 1].last())) - lowest(groups.iter().map(|g| g.parts[0].first()));
    // 審判の服のしわも番号に読めることがあるので、2チームの人だけを名簿に入れる
    let teams = split_teams(&groups.iter().map(|g| (g.parts.iter().flat_map(|k| k.t.clone()).collect(), g.parts.iter().flat_map(|k| k.c.clone()).collect())).collect::<Vec<_>>());
    let (mut roster, mut rest): (Vec<Option<Group>>, Vec<Part>) = (vec![], vec![]);
    for (g, team) in groups.into_iter().zip(teams) {
        let seconds: f64 = g.parts.iter().map(|k| k.last() - k.first()).sum();
        if team >= 0 && g.number().is_some() && seconds >= 0.4 * length {
            roster.push(Some(g));
        } else {
            rest.extend(g.parts);
        }
    }
    rest.sort_by_key(|k| std::cmp::Reverse(k.t.len()));
    let mut left = vec![];
    for part in rest {
        let close = part.shirt.filter(|c| color_distance(c, &shirts.0[shirts.side(c)]) < 20.0);
        let home = close.and_then(|_| {
            let all: Vec<&Group> = roster.iter().flatten().collect();
            let mates: Vec<usize> = (0..all.len()).filter(|&i| shirts.same(&all[i].shirt.0, &part.shirt)).collect();
            let (free, busy): (Vec<usize>, Vec<usize>) = mates.iter().partition(|&&i| fits(all[i], &part));
            // 同じチームの誰の番号でもなければ、読み違いとみなす
            let n = number(&part.votes, 3.0);
            let other = n.is_some() && busy.iter().any(|&i| all[i].number() == n);
            (mates.len() >= 2 && free.len() == 1 && !other).then(|| free[0])
        });
        match home {
            Some(i) => {
                let g = roster[i].take().unwrap();
                roster[i] = Some(g.join(part.into()));
            }
            None => left.push(part),
        }
    }
    roster.into_iter().flatten().chain(join(left.into_iter().map(Group::from).collect(), shirts)).collect()
}

struct Whole {
    t: Vec<f64>,
    p: Vec<P>,
    c: Vec<Lab>,
    number: Option<usize>,
}

/// 軌跡をいったん断片に分け、同じ人の断片をまとめ直す。
fn stitch(mut lines: Vec<Line>) -> Vec<Whole> {
    read_numbers(&mut lines);
    let mut crowd: Crowd = HashMap::new();
    for (n, k) in lines.iter().enumerate() {
        for (t, p) in k.t.iter().zip(&k.p) {
            crowd.entry(t.to_bits()).or_default().push((n, *p));
        }
    }
    let shirts = Shirts::new(&lines);
    let parts = lines.iter().enumerate().flat_map(|(n, k)| pieces(n, k, &crowd, &shirts)).map(Group::from).collect();
    let groups = fill(join(same_player(join(parts, &shirts), &shirts), &shirts), &shirts);
    let mut out: Vec<Whole> = groups.into_iter().map(|g| {
        let mut all: Vec<(f64, P)> = g.parts.iter().flat_map(|k| k.t.iter().copied().zip(k.p.iter().copied())).collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        all.dedup_by(|b, a| a.0 == b.0);
        let (t, p) = all.into_iter().unzip();
        // 名前として見せるのは、十分に読めた番号だけ
        Whole { t, p, c: g.parts.into_iter().flat_map(|k| k.c).collect(), number: number(&g.votes, 10.0) }
    }).collect();
    out.sort_by(|a, b| a.t[0].total_cmp(&b.t[0]));
    out
}

/// 時間窓ごとの直線当てはめ。検出の揺れが走行距離に加算されるのを抑える。
fn smooth(t: &[f64], p: &[P]) -> Vec<P> {
    (0..t.len()).map(|i| {
        let (mut a, mut b) = (i, i + 1);
        while a > 0 && t[i] - t[a - 1] <= 0.25 {
            a -= 1;
        }
        while b < t.len() && t[b] - t[i] <= 0.25 {
            b += 1;
        }
        if b - a < 3 {
            return p[i];
        }
        let near: Vec<f64> = t[a..b].iter().map(|x| x - t[i]).collect();
        (line(&near, p[a..b].iter().map(|q| q.0)).1, line(&near, p[a..b].iter().map(|q| q.1)).1)
    }).collect()
}

/// 名前のない短い断片を、その間だけ見失っていた選手の軌跡に足す。行き先が1人に決まるものだけ。
fn adopt(mut tracks: Vec<Track>) -> Vec<Track> {
    const SHARE: f64 = 0.25; // 両方が映っている割合の上限
    const FAST: f64 = 7.0; // 前後の位置から届く速さ(m/秒)
    const SEEN: f64 = 0.7; // 「1人だけいない」とみなす、ほかの味方が映っている割合と、断片の長さ(秒)
    const LONG: f64 = 3.0;
    let times = |k: &Track| k.points.iter().map(|p| p[0].to_bits()).collect::<HashSet<u64>>();
    let loose: Vec<i64> = tracks.iter().filter(|k| k.team >= 0 && k.name.is_empty()).map(|k| k.id).collect();
    for id in loose {
        let at = tracks.iter().position(|k| k.id == id).unwrap();
        let part = &tracks[at];
        let span = times(part);
        let mates: Vec<usize> = (0..tracks.len()).filter(|&n| tracks[n].team == part.team && !tracks[n].name.is_empty()).collect();
        let share = |n: usize| times(&tracks[n]).intersection(&span).count() as f64 / span.len() as f64;
        let shares: Vec<f64> = mates.iter().map(|&n| share(n)).collect();
        let mut fit = vec![];
        for &n in &mates {
            let k = &tracks[n];
            let there = times(k);
            let new: Vec<[f64; 3]> = part.points.iter().filter(|p| !there.contains(&p[0].to_bits())).copied().collect();
            if new.is_empty() || 1.0 - new.len() as f64 / part.points.len() as f64 > SHARE {
                continue;
            }
            let (first, last) = (new[0], new[new.len() - 1]);
            let (a, b) = (k.points.partition_point(|p| p[0] < first[0]), k.points.partition_point(|p| p[0] < last[0]));
            let near = |p: &[f64; 3], q: &[f64; 3]| dist((p[1], p[2]), (q[1], q[2])) <= 1.5 + FAST * (p[0] - q[0]).abs();
            let reached = (a == 0 || near(&first, &k.points[a - 1])) && (b == k.points.len() || near(&last, &k.points[b]));
            // ほかの味方が見えていて1人だけいないなら、直前に別の人と取り違えて位置が離れていても、その人とみなす
            let others = || mates.iter().zip(&shares).filter(|m| *m.0 != n).map(|m| *m.1);
            let only = others().count() >= 2 && lowest(others()) >= SEEN && part.points[part.points.len() - 1][0] - part.points[0][0] >= LONG;
            if only || reached {
                fit.push((n, new));
            }
        }
        if fit.len() == 1 {
            let (n, new) = fit.pop().unwrap();
            let k = &mut tracks[n];
            k.points.extend(new);
            k.points.sort_by(|a, b| a[0].total_cmp(&b[0]));
            measure(k);
            tracks.remove(at);
        }
    }
    tracks
}

/// 番号のない軌跡のうち、番号つきの選手が途切れている間の分だけを、その選手に戻す。
///
/// 番号のない軌跡には別々の人の断片が集まっていることがあり、丸ごとでは誰にも足せない。行き先が1人に決まるものだけを戻す。
fn bridge(mut tracks: Vec<Track>) -> Vec<Track> {
    const SHORT: f64 = 0.5; // 秒。これより短い途切れは気にせず、これより短い断片は見間違いかもしれないので使わない
    const PACE: f64 = 3.0; // m/秒。ほかに手がかりがないので、全力で走らなくても届く所に限る
    const ALSO: f64 = 0.5; // ほかの味方もこの割合より長く映っていなければ、どちらか決められない
    let fits = |k: &Track, part: &[[f64; 3]], speed: f64| {
        let near = |p: &[f64; 3], q: &[f64; 3]| dist((p[1], p[2]), (q[1], q[2])) <= 1.5 + speed * (p[0] - q[0]).abs();
        let (first, last) = (&part[0], &part[part.len() - 1]);
        let (a, b) = (k.points.partition_point(|p| p[0] < first[0]), k.points.partition_point(|p| p[0] <= last[0]));
        (a == 0 || near(&k.points[a - 1], first)) && k.points.get(b).is_none_or(|p| near(last, p))
    };
    let missing = |k: &Track, part: &[[f64; 3]]| {
        let there: HashSet<u64> = k.points.iter().map(|p| p[0].to_bits()).collect();
        part.iter().filter(|p| !there.contains(&p[0].to_bits())).count() as f64 > ALSO * part.len() as f64
    };
    let named: Vec<usize> = (0..tracks.len()).filter(|&n| tracks[n].team >= 0 && !tracks[n].name.is_empty()).collect();
    let mut changed = BTreeSet::new();
    for &n in &named {
        let team = tracks[n].team;
        let gaps: Vec<(f64, f64)> = tracks[n].points.windows(2).map(|w| (w[0][0], w[1][0])).filter(|g| g.1 - g.0 > SHORT).collect();
        for (from, to) in gaps {
            // 途切れの間に収まる断片 (軌跡, 始まり, 終わり)
            let mut found: Vec<(usize, f64, f64)> = vec![];
            for (u, k) in tracks.iter().enumerate().filter(|(_, k)| k.team == team && k.name.is_empty()) {
                let inside = &k.points[k.points.partition_point(|p| p[0] <= from)..k.points.partition_point(|p| p[0] < to)];
                for part in inside.chunk_by(|p, q| q[0] - p[0] <= SHORT) {
                    let (first, last) = (part[0][0], part[part.len() - 1][0]);
                    let other = || named.iter().any(|&m| m != n && tracks[m].team == team && missing(&tracks[m], part) && fits(&tracks[m], part, REACH));
                    if last - first >= SHORT && fits(&tracks[n], part, PACE) && !other() {
                        found.push((u, first, last));
                    }
                }
            }
            // 同じ時刻の候補が2つあれば、どちらか決められない
            let alone: Vec<_> = found.iter().enumerate().filter(|(i, x)| found.iter().enumerate().all(|(j, y)| *i == j || x.2 < y.1 || y.2 < x.1)).map(|x| *x.1).collect();
            for (u, first, last) in alone {
                let (part, rest) = std::mem::take(&mut tracks[u].points).into_iter().partition(|p| (first..=last).contains(&p[0]));
                tracks[u].points = rest;
                let part: Vec<[f64; 3]> = part;
                let at = tracks[n].points.partition_point(|p| p[0] < first);
                tracks[n].points.splice(at..at, part);
                changed.extend([n, u]);
            }
        }
    }
    for n in changed {
        if tracks[n].points.len() > 1 {
            measure(&mut tracks[n]);
        }
    }
    tracks.retain(|k| k.points.len() > 1);
    tracks
}

/// 同じチームに同じ番号の人が2人できたら、長く映っている方を本人とする。
///
/// 断片が一瞬だけ重なると、残りが集まってもう1人になることがある。本人が映っていない間の分は、走って間に合う位置なら本人に戻す。
fn namesakes(mut tracks: Vec<Track>) -> Vec<Track> {
    const SPLIT: f64 = 1.0; // 秒。これより長く途切れたら、別々に見る
    let mut order: Vec<usize> = (0..tracks.len()).filter(|&n| !tracks[n].name.is_empty()).collect();
    order.sort_by_key(|&n| std::cmp::Reverse(tracks[n].points.len()));
    for (at, &n) in order.iter().enumerate() {
        let Some(&owner) = order[..at].iter().find(|&&m| tracks[m].name == tracks[n].name && tracks[m].team == tracks[n].team) else { continue };
        tracks[n].name.clear();
        let there: HashSet<u64> = tracks[owner].points.iter().map(|p| p[0].to_bits()).collect();
        let (mut rest, free): (Vec<[f64; 3]>, Vec<[f64; 3]>) = std::mem::take(&mut tracks[n].points).into_iter().partition(|p| there.contains(&p[0].to_bits()));
        let known = &tracks[owner].points;
        let near = |p: &[f64; 3], q: &[f64; 3]| dist((p[1], p[2]), (q[1], q[2])) <= 1.5 + REACH * (p[0] - q[0]).abs();
        let place = |t: f64| known.partition_point(|k| k[0] < t);
        let mut back = vec![];
        for run in free.chunk_by(|a, b| b[0] - a[0] <= SPLIT && place(a[0]) == place(b[0])) {
            let (first, last, at) = (&run[0], &run[run.len() - 1], place(run[0][0]));
            let reached = (at == 0 || near(first, &known[at - 1])) && known.get(at).is_none_or(|k| near(last, k));
            if reached { &mut back } else { &mut rest }.extend_from_slice(run);
        }
        for (n, more) in [(owner, back), (n, rest)] {
            tracks[n].points.extend(more);
            tracks[n].points.sort_by(|a, b| a[0].total_cmp(&b[0]));
        }
        measure(&mut tracks[owner]);
        if tracks[n].points.len() > 1 {
            measure(&mut tracks[n]);
        }
    }
    tracks.retain(|k| k.points.len() > 1);
    tracks
}

/// 検出の列から軌跡を作る。検出と切り離してあるので、保存した検出で調整できる。
pub fn build_tracks(frames: &[Frame], h: &M3, half: bool) -> Vec<Track> {
    let tracks: Vec<Whole> = stitch(follow(frames, h, half)).into_iter().filter(|k| k.t[k.t.len() - 1] - k.t[0] >= 1.0).collect();
    if tracks.is_empty() {
        return vec![];
    }
    let length = highest(tracks.iter().map(|k| k.t[k.t.len() - 1])) - lowest(tracks.iter().map(|k| k.t[0]));
    let shortest = (0.4 * length).min(15.0);
    let enough = shortest / median(frames.windows(2).map(|w| w[1].t - w[0].t).collect()).max(1e-3);
    let teams = split_teams(&tracks.iter().map(|k| (k.t.clone(), k.c.clone())).collect::<Vec<_>>());
    bridge(adopt(namesakes(tracks.iter().zip(teams).enumerate().map(|(n, (k, team))| {
        // 短い断片の番号は読み違いが多く、審判などに番号はない
        let named = team >= 0 && k.t[k.t.len() - 1] - k.t[0] >= shortest && k.t.len() as f64 >= enough;
        let points = k.t.iter().zip(smooth(&k.t, &k.p)).map(|(t, p)| [*t, p.0, p.1]).collect();
        let name = k.number.filter(|_| named).map_or(String::new(), |n| format!("#{n}"));
        let mut out = Track { id: n as i64 + 1, team, name, distance: 0.0, seconds: 0.0, points, rest: Default::default() };
        measure(&mut out); // 丸める前の位置で測る
        out.points.iter_mut().flatten().for_each(|v| *v = round(*v, 3));
        out
    }).collect())))
}

/// チームのAとBは解析のたびに決まるので、前の結果と逆なら入れ替える。同じ時刻に同じ場所にいた人どうしを比べる。
pub fn keep_teams(tracks: &mut [Track], before: &[Track]) {
    let mut votes = 0;
    for old in before.iter().filter(|k| k.team >= 0) {
        for q in old.points.iter().step_by(20) {
            let near = least(tracks.iter().filter(|k| k.team >= 0).filter_map(|k| Some((dist(crate::ball::position(&k.points, q[0], 0.35)?, (q[1], q[2])), k.team))), |x| *x);
            if let Some((_, team)) = near.filter(|n| n.0 <= 0.7) {
                votes += if team == old.team { 1 } else { -1 };
            }
        }
    }
    if votes < 0 {
        tracks.iter_mut().filter(|k| k.team >= 0).for_each(|k| k.team = 1 - k.team);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_player_per_number() {
        let track = |id, team, times: &[(f64, f64)], x: f64| {
            let points = times.iter().flat_map(|&(a, b)| (0..).map(move |n| a + n as f64 * 0.5).take_while(move |t| *t < b)).map(|t| [t, x, 5.0]).collect();
            Track { id, team, name: "#9".into(), distance: 0.0, seconds: 0.0, points, rest: Default::default() }
        };
        let owner = track(1, 0, &[(0.0, 20.0), (25.0, 60.0)], 3.0);
        // 途切れた間(20〜25秒)は本人に戻り、同時に映る 30〜32秒は戻らない
        let out = namesakes(vec![track(2, 0, &[(21.0, 24.0), (30.0, 32.0)], 4.0), owner.clone(), track(3, 1, &[(0.0, 9.0)], 8.0)]);
        let of = |id| out.iter().find(|k| k.id == id).unwrap();
        assert_eq!((of(1).name.as_str(), of(2).name.as_str(), of(3).name.as_str()), ("#9", "", "#9"));
        assert_eq!((of(1).points.len(), of(2).points.len()), (owner.points.len() + 6, 4));
        assert!(of(1).points.is_sorted_by(|a, b| a[0] < b[0]));
        // 走って間に合わない遠くの人は本人ではない
        let out = namesakes(vec![owner.clone(), track(2, 0, &[(20.0, 21.0)], 14.0)]);
        assert_eq!(out[0].points.len(), owner.points.len());
        assert_eq!((out[1].name.as_str(), out[1].points.len()), ("", 2));
    }
    #[test]
    fn gaps_take_back_only_their_part() {
        let track = |id, name: &str, times: &[(f64, f64)], x: f64| {
            let points = times.iter().flat_map(|&(a, b)| (0..).map(move |n| a + n as f64 * 0.5).take_while(move |t| *t < b)).map(|t| [t, x, 5.0]).collect();
            Track { id, team: 0, name: name.into(), distance: 0.0, seconds: 0.0, points, rest: Default::default() }
        };
        let size = |out: &[Track], id| out.iter().find(|k| k.id == id).map_or(0, |k| k.points.len());
        // 途切れた 20〜25秒の分だけが本人に戻り、本人が映っている間の分は残る
        let (gone, seen, loose) = (track(1, "#9", &[(0.0, 20.0), (25.0, 60.0)], 3.0), track(2, "#6", &[(0.0, 60.0)], 9.0), track(3, "", &[(20.0, 35.0)], 4.0));
        let out = bridge(vec![gone.clone(), seen, loose.clone()]);
        assert_eq!((size(&out, 1), size(&out, 2), size(&out, 3)), (120, 120, 20));
        assert!(out[0].points.is_sorted_by(|a, b| a[0] < b[0]));
        // ほかの味方も途切れていて届くなら、どちらか決められない
        let also = track(2, "#6", &[(0.0, 20.0), (25.0, 60.0)], 5.0);
        assert_eq!(size(&bridge(vec![gone.clone(), also, loose.clone()]), 1), gone.points.len());
        // 走って間に合わない人は本人ではない
        let far = track(3, "", &[(20.0, 25.0)], 14.0);
        assert_eq!(size(&bridge(vec![gone.clone(), far]), 1), gone.points.len());
    }

    use crate::num::whole;

    #[test]
    fn clusters_are_the_same_as_opencv() {
        let data = [[31., 128., 130.], [60., 120., 140.], [33., 127., 131.], [58., 122., 139.], [10., 150., 150.], [29., 129., 128.], [61., 119., 142.], [11., 148., 152.], [45., 135., 120.], [46., 133., 121.]];
        assert_eq!(clusters(&data, 2), [0, 0, 0, 0, 1, 0, 0, 1, 0, 0]);
        assert_eq!(clusters(&data, 3), [2, 0, 2, 0, 1, 2, 0, 1, 2, 2]);
        assert_eq!(clusters(&data, 4), [2, 0, 2, 0, 1, 2, 0, 1, 3, 3]);
        assert_eq!(clusters(&data, 5), [0, 2, 0, 2, 1, 4, 2, 1, 3, 3]);
    }

    const H: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const RED: Lab = [150.0, 170.0, 150.0];
    const BLUE: Lab = [150.0, 130.0, 90.0];

    /// 0.5秒ごとに見えた、1色の服の人
    fn shirt(color: Lab, start: f64, end: f64) -> (Vec<f64>, Vec<Lab>) {
        let t: Vec<f64> = (0..=((end - start) * 2.0) as usize).map(|n| start + n as f64 * 0.5).collect();
        let c = vec![color; t.len()];
        (t, c)
    }

    fn all_day(colors: &[(Lab, usize)]) -> Vec<(Vec<f64>, Vec<Lab>)> {
        colors.iter().flat_map(|&(c, n)| vec![shirt(c, 0.0, 10.0); n]).collect()
    }

    /// 2人が別々のチームに入っていること
    fn opposed(a: i64, b: i64) -> bool {
        (a, b) == (0, 1) || (a, b) == (1, 0)
    }

    #[test]
    fn bystanders_are_not_a_team() {
        let (yellow, green, black) = ([200.0, 122.0, 178.0], [180.0, 94.0, 157.0], [60.0, 134.0, 118.0]);
        let teams = split_teams(&all_day(&[(yellow, 3), (green, 3), (black, 2)]));
        assert!(teams[..3].iter().all(|t| *t == teams[0]) && teams[3..6].iter().all(|t| *t == teams[3]) && teams[6] == teams[7]);
        assert!(opposed(teams[0], teams[3]));
        assert_eq!(teams[6], -1);
    }

    #[test]
    fn time_out_of_sight_does_not_count() {
        let (pink, purple, black) = ([180.0, 153.0, 126.0], [120.0, 146.0, 103.0], [42.0, 134.0, 121.0]);
        let mut all = all_day(&[(pink, 3), (purple, 3), (black, 1)]);
        // 桃の断片は最初と最後に映っただけ。ずっといた人と数えると、審判を紫に入れて4対4に見える
        all.push((vec![0.0, 0.5, 9.5, 10.0], vec![pink; 4]));
        let teams = split_teams(&all);
        assert!(opposed(teams[0], teams[3]));
        assert_eq!(teams[6], -1);
    }

    #[test]
    fn broken_tracks_count_once_per_moment() {
        let teams = split_teams(&[shirt(RED, 0.0, 10.0), shirt(RED, 0.0, 10.0), shirt(BLUE, 0.0, 5.0), shirt(BLUE, 5.5, 10.0), shirt(BLUE, 0.0, 10.0)]);
        assert_eq!(teams[0], teams[1]);
        assert!(opposed(teams[0], teams[2]));
        assert!(teams[2..].iter().all(|t| *t == teams[2]));
    }

    #[test]
    fn few_tracks() {
        // 審判が2人いて、紫のチームに色が近い
        let (purple, pink, dark) = ([100.0, 147.0, 100.0], [180.0, 154.0, 125.0], [40.0, 134.0, 121.0]);
        let mut all = all_day(&[(purple, 3), (pink, 3), (dark, 1)]);
        all.push(shirt(dark, 3.0, 10.0));
        assert_eq!(split_teams(&all)[6..], [-1, -1]);
        assert!(split_teams(&[]).is_empty());
        assert_eq!(split_teams(&all_day(&[(RED, 1)])), [0]);
    }

    /// はっきり読めた背番号
    fn worn(number: usize) -> Option<Vec<f32>> {
        Some((0..=NONE).map(|n| (n == number) as u8 as f32).collect())
    }

    /// つなぎ直す前の1本の軌跡。見えた時刻、位置、その時の人
    #[derive(Clone)]
    struct Walk(Vec<(f64, P, Person)>);

    fn walk(start: f64, end: f64, x: f64, speed: f64, color: Lab) -> Walk {
        let times = (whole(start * 10.0)..whole(end * 10.0)).map(|n| n as f64 / 10.0);
        Walk(times.map(|t| (t, (x + speed * (t - start), 5.0), Person { shirt: Some(color), ..Default::default() })).collect())
    }

    impl Walk {
        fn y(mut self, y: f64) -> Walk {
            self.0.iter_mut().for_each(|w| w.1.1 = y);
            self
        }

        fn no(mut self, number: usize) -> Walk {
            self.0.iter_mut().for_each(|w| w.2.number = worn(number));
            self
        }

        /// 色の分布の n 番目だけが多い見た目
        fn look(mut self, n: usize) -> Walk {
            self.0.iter_mut().for_each(|w| w.2.look = Some((0..8).map(|i| (i == n) as u8 as f32).collect()));
            self
        }

        fn then(mut self, next: Walk) -> Walk {
            self.0.extend(next.0);
            self
        }
    }

    fn joined(walks: &[Walk]) -> Vec<Whole> {
        stitch(walks.iter().map(|w| Line { t: w.0.iter().map(|x| x.0).collect(), p: w.0.iter().map(|x| x.1).collect(), who: w.0.iter().map(|x| &x.2).collect(), v: (0.0, 0.0), n: vec![] }).collect())
    }

    fn spans(walks: &[Walk]) -> Vec<P> {
        joined(walks).iter().map(|k| (round(k.t[0], 1), round(k.t[k.t.len() - 1], 1))).collect()
    }

    /// 背番号と、見えた回数
    fn sizes(walks: &[Walk]) -> Vec<(Option<usize>, usize)> {
        let mut out: Vec<_> = joined(walks).iter().map(|k| (k.number, k.t.len())).collect();
        out.sort();
        out
    }

    #[test]
    fn lost_player_continues() {
        assert_eq!(spans(&[walk(0.0, 3.0, 2.0, 1.0, RED), walk(4.0, 7.0, 6.0, 1.0, RED)]), [(0.0, 6.9)]);
    }

    #[test]
    fn crossing_opponents_keep_their_colors() {
        // すれ違った直後に番号が入れ替わった2本。見失った所で切り、色の合う方へつなぎ直す
        let found = joined(&[walk(0.0, 3.0, 2.0, 1.0, RED).then(walk(3.3, 6.0, 4.7, -1.0, BLUE)), walk(0.0, 3.0, 8.0, -1.0, BLUE).then(walk(3.3, 6.0, 5.3, 1.0, RED))]);
        assert_eq!(found.len(), 2);
        for k in found {
            assert!(k.c.iter().all(|c| *c == k.c[0]));
        }
    }

    #[test]
    fn people_seen_together_are_never_joined() {
        assert_eq!(joined(&[walk(0.0, 5.0, 2.0, 0.0, RED), walk(2.0, 7.0, 2.5, 0.0, RED)]).len(), 2);
    }

    #[test]
    fn teammates_told_apart_by_look() {
        let stay = |a, b, y, look| walk(a, b, 2.0, 0.0, RED).y(y).look(look);
        let found = joined(&[stay(0.0, 3.0, 5.0, 0), stay(0.0, 3.0, 6.0, 1), stay(4.0, 7.0, 5.5, 0), stay(4.0, 7.0, 5.4, 1)]);
        let mut looks: Vec<P> = found.iter().map(|k| (round(k.p[0].1, 1), round(k.p[k.p.len() - 1].1, 1))).collect();
        looks.sort_by(|a, b| a.partial_cmp(b).unwrap());
        looks.dedup();
        assert_eq!(looks, [(5.0, 5.5), (6.0, 5.4)]);
    }

    #[test]
    fn too_far_or_too_long_gone() {
        let first = walk(0.0, 3.0, 2.0, 0.0, RED);
        assert_eq!(joined(&[first.clone(), walk(3.5, 6.0, 12.0, 0.0, RED)]).len(), 2);
        assert_eq!(joined(&[first, walk(9.0, 12.0, 2.0, 0.0, RED)]).len(), 2);
    }

    #[test]
    fn swapped_teammates_are_untangled_by_numbers() {
        // 見失わずに番号だけが入れ替わった味方2人。最も近づいた時点(3秒)で切り、番号の合う方へつなぐ
        let found = joined(&[
            walk(0.0, 3.0, 2.0, 1.0, RED).no(4).then(walk(3.0, 6.0, 5.0, -1.0, RED).no(10)),
            walk(0.0, 3.0, 8.0, -1.0, RED).no(10).then(walk(3.0, 6.0, 5.0, 1.0, RED).no(4)).y(5.2),
        ]);
        let mut ends: Vec<_> = found.iter().map(|k| (k.number, round(k.p[0].0, 1), round(k.p[k.p.len() - 1].0, 1))).collect();
        ends.sort_by_key(|e| e.0);
        assert_eq!(ends, [(Some(4), 2.0, 7.9), (Some(10), 8.0, 2.1)]);
    }

    #[test]
    fn number_joins_after_a_long_absence() {
        let first = walk(0.0, 3.0, 2.0, 0.0, RED).no(7);
        assert_eq!(spans(&[first.clone(), walk(20.0, 23.0, 9.0, 0.0, RED).no(7)]), [(0.0, 22.9)]);
        assert_eq!(joined(&[first.clone(), walk(3.5, 6.0, 2.0, 0.0, RED).no(1)]).len(), 2);
        assert_eq!(joined(&[first, walk(3.5, 6.0, 2.0, 0.0, BLUE).no(7)]).len(), 2);
    }

    #[test]
    fn same_number_on_both_teams() {
        // 赤と青の7番は、同時に映っていなくても別人
        let walks = [walk(0.0, 5.0, 2.0, 0.0, RED).no(7), walk(0.0, 12.0, 4.0, 0.0, RED).y(7.0).no(3), walk(6.0, 12.0, 2.0, 0.0, BLUE).no(7), walk(0.0, 12.0, 9.0, 0.0, BLUE).y(9.0).no(3)];
        assert_eq!(sizes(&walks), [(Some(3), 120), (Some(3), 120), (Some(7), 50), (Some(7), 60)]);
    }

    #[test]
    fn fragment_goes_to_the_only_absent_teammate() {
        let with = |more: Walk| {
            let stay = |x, y, color, n| walk(0.0, 20.0, x, 0.0, color).y(y).no(n);
            [walk(0.0, 8.0, 2.0, 0.0, RED).no(4), walk(12.0, 20.0, 2.0, 0.0, RED).no(4), stay(5.0, 9.0, RED, 5), stay(9.0, 7.0, BLUE, 6), stay(12.0, 2.0, BLUE, 8), more]
        };
        let part = || walk(8.5, 11.5, 2.5, 0.0, RED);
        assert_eq!(sizes(&with(part())), [(Some(4), 190), (Some(5), 200), (Some(6), 200), (Some(8), 200)]);
        // 全員が映っている間に現れた人は、誰にも足さない
        assert_eq!(joined(&with(walk(2.0, 6.0, 7.0, 0.0, RED).y(1.0))).len(), 5);

        // 名簿にない番号は読み違いとみなし、同じチームの別の人の番号なら足さない
        let size = |n| {
            let mut all: Vec<usize> = joined(&with(part().no(n))).iter().map(|k| k.t.len()).collect();
            all.sort();
            all
        };
        assert_eq!(size(14), [190, 200, 200, 200]);
        assert_eq!(size(5), [30, 160, 200, 200, 200]);
    }

    #[test]
    fn names_only_for_players_seen_long_enough() {
        let people = [(0.0, 40.0, 2.0, RED, 4), (0.0, 40.0, 5.0, RED, 5), (0.0, 40.0, 8.0, BLUE, 6), (0.0, 40.0, 11.0, BLUE, 8), (0.0, 40.0, 14.0, [60.0, 134.0, 118.0], 3), (20.0, 25.0, 17.0, BLUE, 9)];
        let frames: Vec<Frame> = (0..400).map(|n| n as f64 / 10.0).map(|t| {
            let now = people.iter().filter(|p| p.0 <= t && t < p.1);
            Frame { t, people: now.map(|&(_, _, x, c, n)| Person { place: [x - 0.2, 3.0, x + 0.2, 5.0], shirt: Some(c), look: None, number: worn(n) }).collect() }
        }).collect();
        let mut names: Vec<String> = build_tracks(&frames, &H, false).into_iter().map(|k| k.name).collect();
        names.sort();
        assert_eq!(names, ["", "", "#4", "#5", "#6", "#8"]);
    }

    #[test]
    fn nine_seen_as_ninety_nine() {
        let mut k = walk(0.0, 6.0, 2.0, 0.0, RED).no(9);
        k.0[40..55].iter_mut().for_each(|w| w.2.number = worn(99));
        assert_eq!(sizes(&[k]), [(Some(9), 60)]);
    }

    #[test]
    fn a_few_misreadings_do_not_cut() {
        let mut k = walk(0.0, 6.0, 2.0, 0.0, RED).no(10);
        k.0[20..22].iter_mut().for_each(|w| w.2.number = worn(1));
        assert_eq!(sizes(&[k]), [(Some(10), 60)]);
    }

    #[test]
    fn build_tracks_without_people() {
        assert!(build_tracks(&[0.0, 0.1].map(|t| Frame { t, people: vec![] }), &H, false).is_empty());
    }

    /// spans (0.1秒単位) の間だけ、x に立っていた人
    fn stood(id: i64, name: &str, spans: &[(i64, i64)], x: f64) -> Track {
        let points = spans.iter().flat_map(|&(a, b)| a..b).map(|n| [n as f64 / 10.0, x, 5.0]).collect();
        Track { id, team: 0, name: name.into(), distance: 0.0, seconds: 0.0, points, rest: Default::default() }
    }

    fn ids(tracks: &[Track]) -> Vec<i64> {
        tracks.iter().map(|k| k.id).collect()
    }

    #[test]
    fn fragment_joins_the_only_player_who_was_missing() {
        let tracks = |x| vec![stood(1, "#1", &[(0, 100), (150, 300)], 2.0), stood(2, "#2", &[(0, 300)], 2.5), stood(3, "", &[(105, 145)], x)];
        let out = adopt(tracks(2.2));
        assert_eq!(ids(&out), [1, 2]);
        assert_eq!(out[0].points.len(), 290);
        assert!(out[0].seconds > 28.0);
        assert_eq!(adopt(tracks(12.0)).len(), 3); // 遠すぎて同じ人ではない
        let mut both = tracks(2.2);
        both[1].points.retain(|p| !(10.0..15.0).contains(&p[0]));
        assert_eq!(adopt(both).len(), 3); // どちらの人か決められない
    }

    #[test]
    fn fragment_joins_from_afar_when_only_one_player_is_missing() {
        let tracks = |end| vec![stood(1, "#1", &[(0, 100), (200, 300)], 2.0), stood(2, "#2", &[(0, 300)], 2.5), stood(3, "#3", &[(0, 300)], 4.0), stood(4, "", &[(105, end)], 12.0)];
        assert_eq!(ids(&adopt(tracks(195))), [1, 2, 3]);
        assert_eq!(adopt(tracks(120)).len(), 4); // 短すぎて決められない
        let mut few = tracks(195);
        few.remove(2);
        assert_eq!(adopt(few).len(), 3); // ほかの味方が足りない
    }

    #[test]
    fn teams_keep_their_side() {
        let track = |x: f64, team| Track { team, points: (0..60).map(|i| i as f64).map(|i| [i / 10.0, x + i / 50.0, 5.0]).collect(), ..stood(0, "", &[], 0.0) };
        let teams = |mut tracks: Vec<Track>, before: &[Track]| {
            keep_teams(&mut tracks, before);
            tracks.iter().map(|k| k.team).collect::<Vec<_>>()
        };
        let before = [track(1.0, 0), track(6.0, 1)];
        assert_eq!(teams(vec![track(1.0, 1), track(6.0, 0), track(9.0, -1)], &before), [0, 1, -1]);
        assert_eq!(teams(vec![track(1.0, 0), track(6.0, 1)], &before), [0, 1]);
        assert_eq!(teams(vec![track(1.0, 1)], &[]), [1]);
    }
}
