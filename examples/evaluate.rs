//! TrackID3x3の正解(画像上の箱・コート座標)と比べ、工程ごとの誤差を出す。使い方: evaluate [rfdetr|motion] [クリップ…]
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use choukan::analyze::{Detect, Numbers, watch};
use choukan::compile::compile;
use choukan::geometry::{Box4, M3, fit_homography, foot, on_court};
use choukan::media::{MEDIA, detect, numbers};
use choukan::motion::Motion;
use choukan::num::{P, assign, dist, whole};
use choukan::track::Track;

const DIR: &str = "samples/trackid3x3";
/// 配布元の court_keypoints/Indoor.ndjson から。コート座標はエンドラインを x=0 とするFIBA寸法(m)
const IMAGE: [P; 8] = [(509.651, 346.444), (672.743, 365.434), (877.993, 388.851), (1182.068, 423.028), (478.793, 420.87), (710.793, 464.161), (121.543, 430.87), (983.043, 678.37)];
const COURT: [P; 8] = [(0.0, 0.0), (0.0, 5.05), (0.0, 9.95), (0.0, 15.0), (5.8, 5.05), (5.8, 9.95), (9.5, 0.0), (9.5, 15.0)];

/// コマの番号 → 人の番号 → 値
type Truth<T> = HashMap<i64, BTreeMap<i64, T>>;

fn truth<T>(path: String, make: impl Fn(&[f64]) -> T) -> Result<Truth<T>> {
    let mut out = Truth::new();
    for line in std::fs::read_to_string(&path).with_context(|| path.clone())?.lines() {
        let v: Vec<f64> = line.split(',').map_while(|v| v.trim().parse().ok()).collect();
        if v.len() < 4 {
            bail!("読めない行があります: {path}: {line}");
        }
        out.entry(v[0] as i64).or_default().insert(v[1] as i64, make(&v[2..]));
    }
    Ok(out)
}

fn iou(a: &Box4, b: &Box4) -> f64 {
    let (w, h) = (a[2].min(b[2]) - a[0].max(b[0]), a[3].min(b[3]) - a[1].max(b[1]));
    if w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let area = |r: &Box4| (r[2] - r[0]) * (r[3] - r[1]);
    w * h / (area(a) + area(b) - w * h)
}

/// (検出率, 1枚あたりの余分)
fn detection(boxes: &Truth<Box4>, seen: &[(f64, Vec<Box4>)], h: &M3, fps: f64) -> (f64, f64) {
    let (mut hit, mut total, mut extra) = (0, 0, 0);
    for (t, found) in seen {
        let found: Vec<&Box4> = found.iter().filter(|b| on_court(foot(h, b), false)).collect();
        let real: Vec<&Box4> = boxes.get(&(whole(t * fps) + 1)).into_iter().flat_map(|m| m.values()).collect();
        let cost: Vec<Vec<f64>> = real.iter().map(|a| found.iter().map(|b| -iou(a, b)).collect()).collect();
        let ok = if real.is_empty() || found.is_empty() { 0 } else { assign(&cost).iter().filter(|&&(i, j)| cost[i][j] <= -0.5).count() };
        (hit, total, extra) = (hit + ok, total + real.len(), extra + found.len() - ok);
    }
    (hit as f64 / total as f64, extra as f64 / seen.len() as f64)
}

/// 各時刻で軌跡と正解を1m以内で対応づけ、位置誤差・カバー率・ID切替を数える。
fn tracking(court: &Truth<P>, tracks: &[Track], fps: f64) -> String {
    const GATE: f64 = 1.0;
    let mut at: BTreeMap<i64, Vec<(i64, P)>> = BTreeMap::new();
    for k in tracks {
        for p in &k.points {
            let now = at.entry(whole(p[0] * fps) + 1).or_default();
            now.retain(|q| q.0 != k.id);
            now.push((k.id, (p[1], p[2])));
        }
    }
    let (mut gaps, mut total, mut extra, mut switches, mut last) = (vec![], 0, 0, 0, HashMap::new());
    for (f, now) in &at {
        let real: Vec<(i64, P)> = court.get(f).into_iter().flatten().map(|(i, p)| (*i, *p)).filter(|(_, p)| on_court(*p, false)).collect();
        total += real.len();
        let d: Vec<Vec<f64>> = real.iter().map(|a| now.iter().map(|b| dist(a.1, b.1)).collect()).collect();
        // CLEAR MOTと同じく、前の対応がまだ範囲内なら優先する(近接時の揺れを切替と数えない)
        let cost: Vec<Vec<f64>> = real.iter().zip(&d).map(|(a, row)| row.iter().zip(now).map(|(d, b)| {
            if *d > GATE { 1e3 } else if last.get(&a.0) == Some(&b.0) { d - 100.0 } else { *d }
        }).collect()).collect();
        let mut used = 0;
        for (i, j) in if real.is_empty() { vec![] } else { assign(&cost) } {
            if d[i][j] <= GATE {
                gaps.push(d[i][j]);
                used += 1;
                switches += last.insert(real[i].0, now[j].0).is_some_and(|k| k != now[j].0) as usize;
            }
        }
        extra += now.len() - used;
    }
    gaps.sort_by(f64::total_cmp);
    let n = gaps.len();
    let p90 = { let x = (n - 1) as f64 * 0.9; let i = x as usize; gaps[i] + (gaps[(i + 1).min(n - 1)] - gaps[i]) * x.fract() };
    format!("位置 平均{:.2}m P90 {p90:.2}m カバー{:.1}% 余分{:.2} ID切替{switches} 軌跡{}",
        gaps.iter().sum::<f64>() / n as f64, n as f64 / total as f64 * 100.0, extra as f64 / at.len() as f64, tracks.len())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let name = args.first().map_or("rfdetr", |s| s);
    let (h, error) = fit_homography(&IMAGE, &COURT)?;
    println!("位置合わせ誤差(クリック点) {error:.3} m");
    let clips: Vec<&str> = if args.len() > 1 { args[1..].iter().map(|s| s.as_str()).collect() } else { vec!["S1T1", "S3T4", "S2T4", "S5T4"] };
    for clip in clips {
        let path = format!("{DIR}/{clip}.mp4");
        let open = || (MEDIA.open)(path.as_ref());
        let boxes = truth(format!("{DIR}/{clip}.mot.txt"), |v| [v[0], v[1], v[0] + v[2], v[1] + v[3]])?;
        let court = truth(format!("{DIR}/{clip}.court.txt"), |v| (v[0] / 100.0, v[1] / 100.0))?;
        let finder: Box<dyn Detect> = if name == "motion" { Box::new(Motion::new(open()?)?) } else { detect()? };
        let reader: Box<dyn Numbers> = numbers()?;
        let (video, seen, start) = (open()?, Arc::new(Mutex::new(vec![])), Instant::now());
        let (fps, to) = (video.fps(), seen.clone());
        let s = watch(video, finder, Some(reader), h, false, f64::INFINITY, Box::new(move |t, b| to.lock().unwrap().push((t, b.to_vec()))), |_| {})?;
        let (result, seen) = (compile(&s), seen.lock().unwrap());
        let speed = seen.len() as f64 / start.elapsed().as_secs_f64();
        let (rate, extra) = detection(&boxes, &seen, &h, fps);
        println!("{clip} {name:7} 検出率{:.1}% 余分{extra:.2}人/枚 {speed:.1}枚/秒 | {}", rate * 100.0, tracking(&court, &result.tracks, fps));
    }
    Ok(())
}
