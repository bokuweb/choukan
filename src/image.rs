//! 画像の縮小、色の変換、つながった塊探し。Python版(OpenCV)と同じ画素になるようにしてある。
use std::sync::LazyLock;

use rayon::prelude::*;

use crate::geometry::Box4;
use crate::num::median;
use crate::stitch::Lab;

/// BGR、1画素3バイトの画像
#[derive(Clone, Default)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// 縮めるとき、どの画素をどれだけ混ぜるか (先, 元, 重さ)
fn shares(from: usize, to: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut out = vec![];
    for d in 0..to {
        let (a, b) = (d as f64 * scale, (d + 1) as f64 * scale);
        let cell = scale.min(from as f64 - a);
        let last = (b.floor() as usize).min(from - 1);
        let first = (a.ceil() as usize).min(last);
        if first as f64 - a > 1e-3 {
            out.push((d, first - 1, ((first as f64 - a) / cell) as f32));
        }
        out.extend((first..last).map(|s| (d, s, (1.0 / cell) as f32)));
        if b - last as f64 > 1e-3 {
            out.push((d, last, ((b - last as f64).min(1.0).min(cell) / cell) as f32));
        }
    }
    out
}

impl Image {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), width * height * 3);
        Image { width, height, data }
    }

    fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.width * 3..(y + 1) * self.width * 3]
    }

    /// 左上と右下で切り出す。はみ出した分は切り詰める
    pub fn crop(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> Image {
        let (x2, y2) = (x2.min(self.width), y2.min(self.height));
        let (width, height) = (x2.saturating_sub(x1), y2.saturating_sub(y1));
        if width == 0 || height == 0 {
            return Image::default();
        }
        Image { width, height, data: (y1..y2).flat_map(|y| &self.row(y)[x1 * 3..x2 * 3]).copied().collect() }
    }

    /// k倍に縮める。元の画素をならすので、小さなものもつぶれにくい
    pub fn shrink(&self, k: f64) -> Image {
        if k >= 1.0 {
            return self.clone();
        }
        let size = |n: usize| ((n as f64 * k).round_ties_even() as usize).max(1);
        let (width, height, scale) = (size(self.width), size(self.height), 1.0 / k);
        let mut data = vec![0; width * height * 3];
        if (scale - 2.0).abs() < f64::EPSILON && width * 2 <= self.width && height * 2 <= self.height {
            data.par_chunks_mut(width * 3).enumerate().for_each(|(y, out)| {
                let (a, b) = (self.row(y * 2), self.row(y * 2 + 1));
                for ((o, a), b) in out.chunks_exact_mut(3).zip(a.chunks_exact(6)).zip(b.chunks_exact(6)) {
                    for c in 0..3 {
                        o[c] = ((a[c] as u16 + a[c + 3] as u16 + b[c] as u16 + b[c + 3] as u16 + 2) >> 2) as u8;
                    }
                }
            });
            return Image { width, height, data };
        }
        let (xs, ys) = (shares(self.width, width, scale), shares(self.height, height, scale));
        let rows: Vec<&[(usize, usize, f32)]> = ys.chunk_by(|a, b| a.0 == b.0).collect();
        data.par_chunks_mut(width * 3).zip(rows).for_each(|(out, ys)| {
            let (mut sum, mut line) = (vec![0f32; width * 3], vec![0f32; width * 3]);
            for &(_, y, share) in ys {
                line.fill(0.0);
                let from = self.row(y);
                for &(d, s, w) in &xs {
                    for c in 0..3 {
                        line[d * 3 + c] += from[s * 3 + c] as f32 * w;
                    }
                }
                sum.iter_mut().zip(&line).for_each(|(s, l)| *s += l * share);
            }
            out.iter_mut().zip(&sum).for_each(|(o, s)| *o = s.round_ties_even() as u8);
        });
        Image { width, height, data }
    }
}

/// 明るさと色味を、表を引いて整数で求める
struct LabTable {
    light: [i32; 256],
    root: Vec<i32>,
}

static LAB: LazyLock<LabTable> = LazyLock::new(|| {
    let light = std::array::from_fn(|i| {
        let x = i as f64 / 255.0;
        let v = if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
        (v * 2040.0).round_ties_even() as i32
    });
    let root = (0..3072).map(|i| {
        let x = i as f64 / 2040.0;
        let v = if x < 0.008856 { x * 7.787 + 0.13793103448275862 } else { x.cbrt() };
        (v * 32768.0).round_ties_even() as i32
    }).collect();
    LabTable { light, root }
});

pub fn lab(p: &[u8]) -> [u8; 3] {
    let t = &*LAB;
    let (b, g, r) = (t.light[p[0] as usize], t.light[p[1] as usize], t.light[p[2] as usize]);
    let root = |k: [i32; 3]| t.root[((r * k[0] + g * k[1] + b * k[2] + 2048) >> 12) as usize];
    let (x, y, z) = (root([1777, 1541, 778]), root([871, 2929, 296]), root([73, 448, 3575]));
    let at = |v: i32| ((v + (1 << 14)) >> 15).clamp(0, 255) as u8;
    [at(296 * y - ((16 * 255 * (1 << 15) + 50) / 100)), at(500 * (x - y) + (128 << 15)), at(200 * (y - z) + (128 << 15))]
}

/// 箱の中の一部。left, right, top, bottom は箱の幅と高さに対する比
fn part(frame: &Image, b: &Box4, left: f64, right: f64, top: f64, bottom: f64) -> Image {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    frame.crop((b[0] + left * w).max(0.0) as usize, (b[1] + top * h).max(0.0) as usize, (b[0] + right * w).max(0.0) as usize, (b[1] + bottom * h).max(0.0) as usize)
}

/// 服の色
pub fn shirt(frame: &Image, b: &Box4) -> Option<Lab> {
    let crop = part(frame, b, 0.3, 0.7, 0.2, 0.5);
    if crop.data.is_empty() {
        return None;
    }
    // 背番号や白いTシャツ、影が混ざるので、鮮やかな側の半分の画素だけを使う
    let all: Vec<([u8; 3], f64)> = crop.data.chunks_exact(3).map(lab).map(|c| (c, (c[1] as f64 - 128.0).hypot(c[2] as f64 - 128.0))).collect();
    let half = median(all.iter().map(|c| c.1).collect());
    Some(std::array::from_fn(|n| median(all.iter().filter(|c| c.1 >= half).map(|c| c.0[n] as f64).collect())))
}

/// 頭・胴・腰・脚それぞれの色の分布。上着が同じ味方どうしを見分ける手がかりにする。
pub fn look(frame: &Image, b: &Box4) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(576);
    for (top, bottom) in [(0.0, 0.18), (0.18, 0.5), (0.45, 0.68), (0.68, 1.0)] {
        let crop = part(frame, b, 0.2, 0.8, top, bottom);
        if crop.data.is_empty() {
            return None;
        }
        let mut count = [0u32; 144];
        for c in crop.data.chunks_exact(3).map(lab) {
            let bin = |v: u8, low: i32, high: i32, n: i32| ((v as i32 - low) * n).div_euclid(high - low);
            let (l, a, b) = (bin(c[0], 0, 256, 4), bin(c[1], 80, 180, 6), bin(c[2], 60, 200, 6));
            if (0..6).contains(&a) && (0..6).contains(&b) {
                count[l as usize * 36 + a as usize * 6 + b as usize] += 1;
            }
        }
        let sum = count.iter().sum::<u32>().max(1) as f32;
        out.extend(count.iter().map(|&n| (n as f32 / sum).sqrt()));
    }
    Some(out)
}

/// つながった塊の大きさと中心
pub struct Lump {
    pub left: usize,
    pub top: usize,
    pub width: usize,
    pub height: usize,
    pub area: usize,
    pub center: (f64, f64),
}

/// 前とも後とも違う画素のうち、3×3の隙間を埋めてつながる塊を探す。
///
/// 前とも後とも違う場所だけを残すと、動いた跡ではなく今の位置だけになる。
pub fn moving(now: &Image, before: &Image, after: &Image) -> Vec<Lump> {
    let (w, h) = (now.width, now.height);
    // どれかの色が22より大きく変わった所
    let mut mask = vec![0u8; w * h];
    mask.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let rows = now.row(y).chunks_exact(3).zip(before.row(y).chunks_exact(3)).zip(after.row(y).chunks_exact(3));
        for (o, ((n, a), b)) in out.iter_mut().zip(rows) {
            *o = (0..3).fold(0, |m, c| m | (n[c].abs_diff(a[c]).min(n[c].abs_diff(b[c])) > 22) as u8);
        }
    });
    let mask = spread(&spread(&mask, w, (1, 1), u8::max), w, (1, 1), u8::min);
    lumps(&mask, w)
}

/// 左右 reach.0、上下 reach.1 までの範囲の最大か最小にする。画面の外は数えない
pub fn spread(from: &[u8], w: usize, reach: (usize, usize), pick: fn(u8, u8) -> u8) -> Vec<u8> {
    let h = from.len() / w;
    let mut out = vec![0; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let mut line = from[y * w..(y + 1) * w].to_vec();
        for n in (y.saturating_sub(reach.1)..(y + reach.1 + 1).min(h)).filter(|n| *n != y) {
            line.iter_mut().zip(&from[n * w..(n + 1) * w]).for_each(|(a, b)| *a = pick(*a, *b));
        }
        out.copy_from_slice(&line);
        for d in 1..=reach.0.min(w - 1) {
            out[d..].iter_mut().zip(&line).for_each(|(a, b)| *a = pick(*a, *b));
            out.iter_mut().zip(&line[d..]).for_each(|(a, b)| *a = pick(*a, *b));
        }
    });
    out
}

/// 0でない画素がつながった塊。左上から順に返す
pub fn lumps(mask: &[u8], w: usize) -> Vec<Lump> {
    struct Run {
        y: usize,
        start: usize,
        end: usize,
    }
    fn root(up: &mut [usize], mut n: usize) -> usize {
        while up[n] != n {
            up[n] = up[up[n]];
            n = up[n];
        }
        n
    }
    let (mut runs, mut up): (Vec<Run>, Vec<usize>) = (vec![], vec![]);
    let mut above = 0..0;
    for (y, row) in mask.chunks(w).enumerate() {
        let (first, mut x, mut n) = (runs.len(), 0, above.start);
        while let Some(s) = row[x..].iter().position(|&v| v > 0) {
            let start = x + s;
            let end = row[start..].iter().position(|&v| v == 0).map_or(w, |e| start + e);
            let me = runs.len();
            up.push(me);
            while n < above.end && runs[n].end < start {
                n += 1;
            }
            let mut k = n;
            while k < above.end && runs[k].start <= end {
                let (a, b) = (root(&mut up, me), root(&mut up, k));
                up[a.max(b)] = a.min(b);
                k += 1;
            }
            runs.push(Run { y, start, end });
            x = end;
        }
        above = first..runs.len();
    }
    // [最も左, 最も右, 最も上, 最も下, 画素数, xの合計, yの合計, 並べる順]
    let mut all: Vec<Option<[usize; 8]>> = (0..runs.len()).map(|_| None).collect();
    for (n, r) in runs.iter().enumerate() {
        let size = r.end - r.start;
        let s = all[root(&mut up, n)].get_or_insert([w, 0, r.y, r.y, 0, 0, 0, usize::MAX]);
        *s = [s[0].min(r.start), s[1].max(r.end), s[2], r.y, s[4] + size, s[5] + (r.start + r.end - 1) * size / 2, s[6] + r.y * size, s[7].min(r.y / 2 * w + r.start / 2)];
    }
    let mut all: Vec<[usize; 8]> = all.into_iter().flatten().collect();
    all.sort_by_key(|s| s[7]);
    all.iter().map(|s| Lump { left: s[0], top: s[2], width: s[1] - s[0], height: s[3] + 1 - s[2], area: s[4], center: (s[5] as f64 / s[4] as f64, s[6] as f64 / s[4] as f64) }).collect()
}
