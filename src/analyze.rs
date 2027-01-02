//! 映像を1コマずつ受け取り、人・ボール・飛球の手がかりを溜める。
use std::collections::VecDeque;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use anyhow::{Result, anyhow};

use crate::air::{BALL, Blob, Nets};
use crate::ball::{Found, center, tint, weigh_by_tint};
use crate::compile::Snapshot;
use crate::geometry::{Box4, HALF, LENGTH, M3, WIDTH, Rim, foot, hoops, inverse, on_court, project};
use crate::image::{Image, look, moving, shirt};
use crate::num::{P, dist, least, whole};
use crate::stitch::{Frame, Person};
use crate::video::Video;

const WIDE: f64 = 1920.0; // px。これより大きいコマは、先になめらかに縮める。検出器は間引いて縮めるので、4Kのままではボールがつぶれる
const CLOSE: f64 = 1000.0; // px。拡大して探すときの1枚の長辺
const SPAN: f64 = 0.15; // 秒。飛球は、前後これだけ離れたコマと比べて探す

/// 人の箱と、ボールの候補を見つけるもの
pub trait Detect: Send {
    fn find(&mut self, image: &Image) -> Result<(Vec<Box4>, Vec<Found>)>;

    /// 拡大した画像からも、ボールを探し直すか
    fn close(&self) -> bool {
        false
    }
}

/// 背番号を読むもの。まとめて読むので、add で預けて read で受け取る
pub trait Numbers: Send {
    fn add(&mut self, image: &Image, person: &Box4) -> Result<usize>;
    fn read(&mut self) -> Result<Vec<Vec<f32>>>;
}

type Part = [usize; 4];

/// ボールを大きいまま探すための、コートのまわりを横に分けた範囲 (左, 上, 右, 下)
pub fn closeups(h: &M3, size: P, half: bool) -> Vec<Part> {
    const UP: f64 = 4.0; // m。コートの奥の端から上へ含める高さ
    const ASPECT: f64 = 1.5; // 1枚の横縦比の上限
    const LAP: f64 = 0.04; // 継ぎ目の重なり(幅に対する比)
    let Some(back) = inverse(h) else { return vec![] };
    let depth = if half { HALF } else { LENGTH };
    let grid = (0..29).flat_map(|x| (0..16).map(move |y| (depth * x as f64 / 28.0, WIDTH * y as f64 / 15.0)));
    // 手前の角は画面の外のことがある
    let seen: Vec<(P, P)> = grid.map(|g| (project(&back, g), g)).filter(|(p, _)| p.0 >= 0.0 && p.1 >= 0.0 && p.0 <= size.0 && p.1 <= size.1).collect();
    let Some(&(far, (gx, gy))) = least(&seen, |s| s.0.1) else { return vec![] };
    // 奥行きの向きは縮んで見えるので、長く見える方を、その場所の1mとする
    let meter = dist(far, project(&back, (gx + 0.5, gy))).max(dist(far, project(&back, (gx, gy + 0.5)))) * 2.0;
    let edge = |pick: fn(f64, f64) -> f64, from: f64| seen.iter().fold((from, from), |a, (p, _)| (pick(a.0, p.0), pick(a.1, p.1)));
    let (low, high) = (edge(f64::min, f64::INFINITY), edge(f64::max, f64::NEG_INFINITY));
    let (x1, y1) = ((low.0 - meter).max(0.0), (low.1 - UP * meter).max(0.0));
    let (x2, y2) = ((high.0 + meter).min(size.0), (high.1 + meter).min(size.1));
    if x2 - x1 < 64.0 || y2 - y1 < 64.0 {
        return vec![];
    }
    let n = ((x2 - x1) / (y2 - y1) / ASPECT).ceil().max(1.0);
    let (step, more) = ((x2 - x1) / n, if n > 1.0 { LAP * (x2 - x1) / 2.0 } else { 0.0 });
    (0..n as usize).map(|i| {
        let i = i as f64;
        [x1.max(x1 + i * step - more), y1, x2.min(x1 + (i + 1.0) * step + more), y2].map(|v| whole(v) as usize)
    }).collect()
}

/// 全体と拡大の両方で見つかった同じボールを、信頼度の高い方だけにする。
fn together(mut balls: Vec<Found>) -> Vec<Found> {
    balls.sort_by(|a, b| b[4].total_cmp(&a[4]));
    let mut kept: Vec<Found> = vec![];
    for b in balls {
        if !kept.iter().any(|k| dist(center(&b), center(k)) <= 0.6 * (k[2] - k[0]).max(k[3] - k[1]).max(b[2] - b[0])) {
            kept.push(b);
        }
    }
    kept
}

/// 飛球の手がかり: 動く小さな塊と、ネットの画像
struct Air {
    size: f64, // リング付近でのボールの直径(px)。小さすぎると雑音と区別できないので探さない
    span: usize,
    buffer: VecDeque<(f64, Image)>,
    boxes: Vec<Part>,
}

impl Air {
    fn add(&mut self, t: f64, frame: Image, out: &Mutex<State>) {
        let views: Vec<Vec<u8>> = self.boxes.iter().map(|b| frame.crop(b[0], b[1], b[2], b[3]).data).collect();
        let mut blobs = vec![];
        if self.size >= 6.0 {
            self.buffer.push_back((t, frame));
            if self.buffer.len() > 2 * self.span + 1 {
                self.buffer.pop_front();
            }
            if self.buffer.len() == 2 * self.span + 1 {
                blobs = self.scan(self.span);
            }
        }
        let mut out = lock(out);
        out.blobs.extend(blobs);
        out.nets.times.push(t);
        for (to, view) in out.nets.views.iter_mut().zip(views) {
            to.0 = view.len();
            to.1.extend(view);
        }
    }

    /// 最後の数コマは、手に入った最後のコマと比べる
    fn finish(&self, out: &Mutex<State>) {
        for i in self.span + 1..self.buffer.len().saturating_sub(1) {
            let found = self.scan(i);
            lock(out).blobs.extend(found);
        }
    }

    fn scan(&self, i: usize) -> Vec<Blob> {
        let ((t, now), s) = (&self.buffer[i], self.size);
        moving(now, &self.buffer[i - self.span].1, &self.buffer.back().unwrap().1).iter().filter(|l| {
            let (w, h, area) = (l.width as f64, l.height as f64, l.area as f64);
            area >= 0.25 * s * s && w.max(h) <= 4.0 * s && w.min(h) >= 0.4 * s && area >= 0.4 * w * h
        }).map(|l| [*t, l.center.0, l.center.1]).collect()
    }
}

/// 別々のスレッドが書き足していくもの
#[derive(Default)]
struct State {
    frames: Vec<Frame>,
    balls: Vec<(f64, Vec<Found>)>,
    tints: Vec<Vec<P>>,
    blobs: Vec<Blob>,
    nets: Nets,
    t: f64,
}

fn lock<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Job {
    t: f64,
    frame: Arc<Image>,
    parts: Vec<Image>,
}

type Reader = Arc<Mutex<Box<dyn Numbers>>>;

/// 人とボールの検出と、毎コマの飛球探しは、それぞれ別のスレッドで進める。結果の順は、1つずつ行ったときと変わらない。
pub struct Analyzer {
    plan: Plan,
    fps: f64,
    every: usize,
    count: usize,
    next: f64,
    so_far: SoFar,
    finder: Option<(SyncSender<Job>, JoinHandle<Result<()>>)>,
    chaser: Option<(SyncSender<(f64, Arc<Image>)>, JoinHandle<()>)>,
}

/// そこまでに溜めたもの。解析を続けながら、別のスレッドからも見られる
#[derive(Clone)]
pub struct SoFar {
    plan: Plan,
    state: Arc<Mutex<State>>,
    reader: Option<Reader>,
}

/// 映像の大きさとコートの位置から決まること
#[derive(Clone)]
struct Plan {
    h: M3,
    half: bool,
    width: f64,
    rims: Vec<Rim>,
    parts: Vec<Part>,
    /// 先に縮める倍率と、飛球を探すときの倍率。どちらも元の映像に対する比
    less: f64,
    small: f64,
    ball: f64,
}

/// 見つけた人の箱を、時刻とともに受け取る関数
pub type OnBoxes = Box<dyn FnMut(f64, &[Box4]) + Send>;

impl Analyzer {
    /// size: 映像の幅と高さ。source: 映像の毎秒のコマ数。fps: 人を探す毎秒の回数
    pub fn new(mut detect: Box<dyn Detect>, reader: Option<Box<dyn Numbers>>, h: M3, half: bool, size: P, source: f64, fps: f64, mut on_boxes: OnBoxes) -> Self {
        let rims = hoops(&h, size, half);
        let plan = Plan {
            parts: if detect.close() { closeups(&h, size, half) } else { vec![] }, h, half, width: size.0,
            less: (WIDE / size.0).min(1.0), small: (1280.0 / size.0).min(1.0),
            ball: rims.iter().map(|r| r.2).fold(0.0, f64::max) / 0.225 * BALL, rims,
        };
        // 飛んでいるボールは、毎秒30コマ・幅1280px程度に抑えた映像で別に探す
        let every = whole(source / 30.0).max(1) as usize;
        let mut boxes = vec![[0; 4]; plan.rims.iter().map(|r| r.3 + 1).max().unwrap_or(0)];
        for &(x, y, r, n) in &plan.rims {
            boxes[n] = [x - 1.3 * r, y + 0.3 * r, x + 1.3 * r + 1.0 / plan.small, y + 2.3 * r + 1.0 / plan.small].map(|v| (v * plan.small).max(0.0) as usize);
        }
        let state = Arc::new(Mutex::new(State { nets: Nets { times: vec![], views: vec![(0, vec![]); boxes.len()] }, ..Default::default() }));
        let reader: Option<Reader> = reader.map(|r| Arc::new(Mutex::new(r)));

        let (jobs, todo) = sync_channel::<Job>(0);
        let (p, out, read) = (plan.clone(), state.clone(), reader.clone());
        let finder = std::thread::spawn(move || {
            for job in todo {
                let (near, balls) = find(detect.as_mut(), &job, &p)?;
                // 元の映像の座標に戻す
                let boxes: Vec<Box4> = near.iter().map(|b| b.map(|v| v / p.less)).collect();
                let tints = balls.iter().map(|b| tint(&job.frame, b)).collect();
                let balls = balls.into_iter().map(|b| [b[0] / p.less, b[1] / p.less, b[2] / p.less, b[3] / p.less, b[4]]).collect();
                on_boxes(job.t, &boxes);
                let mut people = vec![];
                for (b, big) in near.iter().zip(boxes) {
                    let number = match &read {
                        // 番号の場所を、読み終えるまで仮の値として持っておく
                        Some(r) if on_court(foot(&p.h, &big), p.half) => Some(vec![lock(r).add(&job.frame, b)? as f32]),
                        _ => None,
                    };
                    people.push(Person { place: big, shirt: shirt(&job.frame, b), look: look(&job.frame, b), number });
                }
                let mut out = lock(&out);
                out.balls.push((job.t, balls));
                out.tints.push(tints);
                out.frames.push(Frame { t: job.t, people });
            }
            Ok(())
        });

        // 溜めすぎるとメモリーを使い切る
        let (frames, todo) = sync_channel::<(f64, Arc<Image>)>(30);
        let (k, out) = (plan.small / plan.less, state.clone());
        let mut air = Air { size: plan.ball * plan.small, span: whole(SPAN * source / every as f64).max(1) as usize, buffer: VecDeque::new(), boxes };
        let chaser = std::thread::spawn(move || {
            for (t, frame) in todo {
                air.add(t, frame.shrink(k), &out);
            }
            air.finish(&out);
        });
        Analyzer { so_far: SoFar { plan: plan.clone(), state, reader }, plan, fps, every, count: 0, next: 0.0, finder: Some((jobs, finder)), chaser: Some((frames, chaser)) }
    }

    /// 受け取ったコマの数
    pub fn count(&self) -> usize {
        self.count
    }

    /// read: コマの画像を返す関数。使わないコマは読まない
    pub fn add(&mut self, t: f64, read: impl FnOnce() -> Result<Option<Image>>) -> Result<()> {
        let (due, chase) = (t + 1e-6 >= self.next, self.plan.ball * self.plan.small >= 6.0 && self.count.is_multiple_of(self.every));
        self.count += 1;
        lock(&self.so_far.state).t = t;
        if !due && !chase {
            return Ok(());
        }
        let Some(mut frame) = read()? else { return Ok(()) };
        // 縮めると小さなボールはつぶれるので、縮める前のコマからも切り出す
        let parts = if due { self.plan.parts.iter().map(|b| frame.crop(b[0], b[1], b[2], b[3])).collect() } else { vec![] };
        if self.plan.less < 1.0 {
            frame = frame.shrink(self.plan.less);
        }
        let frame = Arc::new(frame);
        if chase && let Some((to, _)) = &self.chaser && to.send((t, frame.clone())).is_err() {
            return Err(anyhow!("飛球を探す処理が止まりました"));
        }
        if due {
            self.next = (self.next + 1.0 / self.fps).max(t);
            if self.finder.as_ref().is_some_and(|(to, _)| to.send(Job { t, frame, parts }).is_err()) {
                self.finish()?;
                return Err(anyhow!("人を探す処理が止まりました"));
            }
        }
        Ok(())
    }

    /// 頼んである分が終わるのを待つ
    pub fn finish(&mut self) -> Result<()> {
        if let Some((to, work)) = self.chaser.take() {
            drop(to);
            work.join().map_err(|_| anyhow!("飛球を探す処理が止まりました"))?;
        }
        if let Some((to, work)) = self.finder.take() {
            drop(to);
            work.join().map_err(|_| anyhow!("人を探す処理が止まりました"))??;
        }
        Ok(())
    }

    /// 人を探す毎秒の回数を変える
    pub fn pace(&mut self, fps: f64) {
        self.fps = fps;
    }

    pub fn so_far(&self) -> SoFar {
        self.so_far.clone()
    }
}

impl SoFar {
    pub fn is_empty(&self) -> bool {
        lock(&self.state).frames.is_empty()
    }

    /// いつでも呼べ、そこまでの分を compile() に渡せる形で返す
    pub fn snapshot(&self) -> Result<Snapshot> {
        let (mut frames, mut balls, tints, blobs, nets, duration) = {
            let s = lock(&self.state);
            (s.frames.clone(), s.balls.clone(), s.tints.clone(), s.blobs.clone(), s.nets.clone(), s.t)
        };
        weigh_by_tint(&mut balls, &tints);
        if let Some(r) = &self.reader {
            let read = lock(r).read()?;
            for p in frames.iter_mut().flat_map(|f| &mut f.people) {
                p.number = p.number.take().map(|n| read[n[0] as usize].clone());
            }
        }
        let Plan { h, half, width, rims, small, ball, .. } = self.plan.clone();
        Ok(Snapshot { frames, balls, blobs: blobs.into_iter().map(|[t, x, y]| [t, x / small, y / small]).collect(), nets, h, half, rims, size: ball, width, duration })
    }
}

/// 映像を until 秒まで読んで溜める。progress には進み具合(0〜1)を渡す
#[allow(clippy::too_many_arguments)]
pub fn watch(mut video: Box<dyn Video>, detect: Box<dyn Detect>, reader: Option<Box<dyn Numbers>>, h: M3, half: bool, until: f64, on_boxes: OnBoxes, mut progress: impl FnMut(f64)) -> Result<Snapshot> {
    let (total, fps) = (video.total().unwrap_or(1).max(1) as f64, video.fps());
    let mut look = Analyzer::new(detect, reader, h, half, video.size(), fps, 10.0, on_boxes);
    while let Some(mut t) = video.grab()?.filter(|t| *t <= until) {
        if look.count() > 0 && t <= 0.0 {
            t = look.count() as f64 / fps;
        }
        look.add(t, || video.frame().map(Some))?;
        progress((look.count() as f64 / total).min(1.0));
    }
    look.finish()?;
    look.so_far().snapshot()
}

fn find(detect: &mut dyn Detect, job: &Job, plan: &Plan) -> Result<(Vec<Box4>, Vec<Found>)> {
    let (near, mut balls) = detect.find(&job.frame)?;
    for (part, at) in job.parts.iter().zip(&plan.parts) {
        let k = (CLOSE / part.width.max(part.height) as f64).min(1.0);
        // ボールだけを使う。人は切れ目で分かれたり、二重に見つかったりする
        for b in detect.find(&part.shrink(k))?.1 {
            let back = |n: usize| (b[n] / k + at[n % 2] as f64) * plan.less;
            balls.push([back(0), back(1), back(2), back(3), b[4]]);
        }
    }
    Ok((near, if job.parts.is_empty() { balls } else { together(balls) }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::fit_homography;

    fn outdoor() -> M3 {
        let image = [(2699.0, 1172.0), (876.0, 1238.0), (3750.0, 1727.0), (108.0, 1970.0)];
        fit_homography(&image, &[(0.0, 0.0), (0.0, 15.0), (11.0, 0.0), (11.0, 15.0)]).unwrap().0
    }

    #[test]
    fn parts_cover_the_court_with_overlap() {
        let parts = closeups(&outdoor(), (3840.0, 2160.0), true);
        let [a, b] = parts[..] else { panic!("{parts:?}") };
        assert!(a[0] <= 108 && b[2] >= 3750);
        assert!(a[2] > b[0] + 60); // 継ぎ目のボールが切れない
        assert!(a[1] < 1172 - 300); // 奥の選手が頭の上に持ったボールも入る
        assert!(parts.iter().all(|p| p[0] < p[2] && p[2] <= 3840 && p[1] < p[3] && p[3] <= 2160));
    }

    #[test]
    fn court_outside_the_picture() {
        let image = [(9000.0, 9000.0), (9100.0, 9000.0), (9100.0, 9100.0), (9000.0, 9100.0)];
        let (h, _) = fit_homography(&image, &[(0.0, 0.0), (28.0, 0.0), (28.0, 15.0), (0.0, 15.0)]).unwrap();
        assert!(closeups(&h, (1280.0, 720.0), false).is_empty());
    }

    #[test]
    fn same_ball_is_kept_once() {
        let found = together(vec![[100.0, 100.0, 120.0, 120.0, 0.2], [103.0, 101.0, 124.0, 121.0, 0.8], [300.0, 100.0, 320.0, 120.0, 0.1]]);
        assert_eq!(found.iter().map(|b| b[4]).collect::<Vec<_>>(), [0.8, 0.1]);
    }

    /// 全体を縮めたコマでは何も見えず、拡大した方でだけ白いボールを見つける
    struct Near;

    impl Detect for Near {
        fn find(&mut self, image: &Image) -> Result<(Vec<Box4>, Vec<Found>)> {
            if image.width == 1920 {
                return Ok((vec![], vec![]));
            }
            let lit: Vec<P> = (0..image.width * image.height).filter(|i| image.data[i * 3] > 128).map(|i| ((i % image.width) as f64, (i / image.width) as f64)).collect();
            let edge = |pick: fn(f64, f64) -> f64| lit.iter().copied().reduce(|a, b| (pick(a.0, b.0), pick(a.1, b.1)));
            let ball = edge(f64::min).zip(edge(f64::max)).map(|(a, b)| [a.0, a.1, b.0 + 1.0, b.1 + 1.0, 0.9]);
            Ok((vec![[0.0, 0.0, 9.0, 9.0]], ball.into_iter().collect()))
        }

        fn close(&self) -> bool {
            true
        }
    }

    #[test]
    fn closeup_boxes_return_to_the_shared_scale() {
        // 4Kの映像の (3000, 1500) にある40pxのボール
        let mut image = Image::new(3840, 2160, vec![0; 3840 * 2160 * 3]);
        for y in 1480..1520 {
            image.data[(y * 3840 + 2980) * 3..(y * 3840 + 3020) * 3].fill(255);
        }
        let mut look = Analyzer::new(Box::new(Near), None, outdoor(), true, (3840.0, 2160.0), 30.0, 10.0, Box::new(|_, _| {}));
        look.add(0.0, || Ok(Some(image))).unwrap();
        look.finish().unwrap();
        let s = look.so_far().snapshot().unwrap();
        assert_eq!((s.balls.len(), s.balls[0].1.len()), (1, 1));
        let found = s.balls[0].1[0];
        assert!(found.iter().zip([2980.0, 1480.0, 3020.0, 1520.0]).all(|(a, b)| (a - b).abs() <= 4.0), "{found:?}");
        assert!(s.frames[0].people.is_empty()); // 人は全体の方だけを使う
    }

    #[test]
    fn blobs_follow_moving_ball_on_video() {
        let (meter, size) = (11.0 / BALL, 11.0);
        let truth: Vec<Blob> = (0..20).map(|i| i as f64 * 0.05).map(|t| [1.0 + t, 100.0 + 6.0 * meter * t, 250.0 - (5.0 * t - 4.9 * t * t) * meter]).collect();
        let mut seed = 1u64;
        // 一様な乱数を足し合わせた、標準偏差2の雑音
        let mut noise = || (0..12).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        }).sum::<f64>() * 2.0;
        let mut air = Air { size, span: whole(SPAN * 20.0) as usize, buffer: VecDeque::new(), boxes: vec![] };
        let out = Mutex::new(State::default());
        for &[t, x, y] in &truth {
            let (x, y) = (x.round(), y.round());
            let data = (0..600 * 400).flat_map(|i| if dist(((i % 600) as f64, (i / 600) as f64), (x, y)) <= 6.0 { [20.0, 60.0, 200.0] } else { [120.0; 3] });
            air.add(t, Image::new(600, 400, data.map(|v: f64| (v + noise()).clamp(0.0, 255.0) as u8).collect()), &out);
        }
        air.finish(&out);
        let found = &lock(&out).blobs;
        assert!(found.len() >= 14);
        for b in found {
            let at = truth.iter().find(|a| a[0] == b[0]).unwrap();
            assert!(dist((b[1], b[2]), (at[1], at[2])) < 2.0);
        }
    }
}
