//! 番号の付いた胴体の画像を合成する。実際の映像も外部のデータも使わない。
use std::f32::consts::TAU;
use std::path::Path;

use ab_glyph::{Font, FontVec, PxScale};
use choukan_video::jersey::{NONE, fit};
use choukan_video::picture::Picture;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

type Color = [f32; 3];
type At = (f32, f32);

const SKIN: [Color; 4] = [[120.0, 160.0, 215.0], [90.0, 130.0, 190.0], [60.0, 90.0, 140.0], [150.0, 185.0, 235.0]];

pub struct Dice(SmallRng);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Self(SmallRng::seed_from_u64(seed))
    }
    pub fn real(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.0.random::<f32>()
    }
    /// 両端を含む
    pub fn int(&mut self, a: i32, b: i32) -> i32 {
        self.0.random_range(a..=b)
    }
    pub fn lucky(&mut self, p: f32) -> bool {
        self.0.random::<f32>() < p
    }
    fn normal(&mut self, spread: f32) -> f32 {
        (-2.0 * (1.0 - self.0.random::<f32>()).ln()).sqrt() * (TAU * self.0.random::<f32>()).cos() * spread
    }
    pub fn pick<'a, T>(&mut self, from: &'a [T]) -> &'a T {
        &from[self.0.random_range(0..from.len())]
    }
}

/// 濃さ(0〜1)の面
#[derive(Clone, PartialEq)]
struct Plane {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl Plane {
    fn new(w: usize, h: usize) -> Self {
        Self { w, h, data: vec![0.0; w * h] }
    }

    fn get(&self, x: i32, y: i32) -> f32 {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h { 0.0 } else { self.data[y as usize * self.w + x as usize] }
    }

    /// 画素の間は直線でつなぎ、外は0とする
    fn between(&self, x: f32, y: f32) -> f32 {
        let (l, t) = (x.floor(), y.floor());
        let (a, b, l, t) = (x - l, y - t, l as i32, t as i32);
        (self.get(l, t) * (1.0 - a) + self.get(l + 1, t) * a) * (1.0 - b) + (self.get(l, t + 1) * (1.0 - a) + self.get(l + 1, t + 1) * a) * b
    }

    /// 太らせる
    fn thick(&self, n: i32) -> Self {
        let mut out = self.clone();
        for y in 0..self.h as i32 {
            for x in 0..self.w as i32 {
                out.data[y as usize * self.w + x as usize] = (0..n * n).map(|k| self.get(x + k % n - n / 2, y + k / n - n / 2)).fold(0.0, f32::max);
            }
        }
        out
    }
}

/// 1つのフォントの0〜9
pub struct Digits([Plane; 10]);

impl Digits {
    /// 0〜9がそれぞれ違う形で、極端に細くないフォントだけを使う。
    pub fn load(path: &Path) -> Option<Self> {
        let font = FontVec::try_from_vec(std::fs::read(path).ok()?).ok()?;
        let all: Vec<Plane> = ('0'..='9').map(|d| shape(&font, d, 60.0)).collect::<Option<_>>()?;
        let tall: Vec<usize> = all.iter().map(|s| s.h).collect();
        let (low, high) = (*tall.iter().min()?, *tall.iter().max()?);
        let ink = all.iter().map(|s| s.data.iter().filter(|&&v| v > 0.5).count() as f32 / s.data.len() as f32).sum::<f32>() / 10.0;
        let same = (0..10).any(|a| (0..a).any(|b| all[a] == all[b]));
        // 高さのそろわない飾り数字も除く
        if same || all.iter().any(|s| s.w < 8) || low < 24 || high > 80 || high - low > 6 || !(0.22..=0.75).contains(&ink) {
            return None;
        }
        let large: Vec<Plane> = ('0'..='9').map(|d| shape(&font, d, 90.0)).collect::<Option<_>>()?;
        large.try_into().ok().map(Self)
    }
}

fn shape(font: &FontVec, digit: char, size: f32) -> Option<Plane> {
    let scale = PxScale::from(size * font.height_unscaled() / font.units_per_em()?);
    let glyph = font.outline_glyph(font.glyph_id(digit).with_scale(scale))?;
    let b = glyph.px_bounds();
    let mut out = Plane::new(b.width() as usize, b.height() as usize);
    glyph.draw(|x, y, v| {
        if (x as usize) < out.w && (y as usize) < out.h {
            out.data[y as usize * out.w + x as usize] = v.min(1.0);
        }
    });
    Some(out)
}

fn digits(d: &mut Dice, text: &str, fonts: &[Digits]) -> Plane {
    let font = d.pick(fonts);
    let gap = d.int(-4, 10);
    let all: Vec<&Plane> = text.bytes().map(|c| &font.0[(c - b'0') as usize]).collect();
    let w = all.iter().map(|p| p.w as i32).sum::<i32>() + gap * (all.len() as i32 - 1);
    let mut out = Plane::new(w as usize, all.iter().map(|p| p.h).max().unwrap());
    let mut left = 0;
    for p in all {
        for (n, v) in p.data.iter().enumerate() {
            let (x, y) = (left + (n % p.w) as i32, out.h - p.h + n / p.w);
            if x >= 0 && x < w {
                out.data[y * w as usize + x as usize] = *v;
            }
        }
        left += p.w as i32 + gap;
    }
    if d.lucky(0.3) { out.thick(d.int(2, 5)) } else { out }
}

/// 服の色。鮮やかな色と、白・黒・灰色。
fn color(d: &mut Dice) -> Color {
    if d.lucky(0.35) {
        let v = d.int(0, 255) as f32;
        return std::array::from_fn(|_| (v + d.int(-8, 8) as f32).clamp(0.0, 255.0));
    }
    let (hue, s, v) = (d.int(0, 179) as f32 / 30.0, d.int(70, 255) as f32 / 255.0, d.int(70, 255) as f32);
    let level = |n: f32| {
        let k = (n + hue) % 6.0;
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [level(1.0), level(3.0), level(5.0)]
}

/// 服と見分けられる数字の色
fn far(d: &mut Dice, base: Color) -> Color {
    loop {
        let c = if d.lucky(0.4) { color(d) } else { [if d.lucky(0.5) { d.int(0, 60) } else { d.int(200, 255) } as f32; 3] };
        let mean = |c: Color| c.iter().sum::<f32>() / 3.0;
        if (mean(c) - mean(base)).abs() > 60.0 || c.iter().zip(base).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() > 130.0 {
            return c;
        }
    }
}

struct Canvas {
    w: usize,
    h: usize,
    data: Vec<Color>,
}

impl Canvas {
    fn new(w: usize, h: usize, c: Color) -> Self {
        Self { w, h, data: vec![c; w * h] }
    }

    fn each(&mut self, mut f: impl FnMut(At, usize, &mut Color)) {
        for (n, c) in self.data.iter_mut().enumerate() {
            f(((n % self.w) as f32, (n / self.w) as f32), n, c);
        }
    }

    fn fill(&mut self, c: Color, inside: impl Fn(At) -> bool) {
        self.each(|p, _, now| if inside(p) { *now = c });
    }

    fn shade(&mut self, by: &[f32]) {
        self.each(|_, n, c| *c = c.map(|v| v * by[n]));
    }

    fn clip(&mut self) {
        self.each(|_, _, c| *c = c.map(|v| v.clamp(0.0, 255.0)));
    }

    /// 周りの画素との重みつきの和。端の外は折り返す
    fn filter(&self, wide: usize, tall: usize, kernel: &[f32]) -> Self {
        let back = |v: i32, most: usize| {
            let m = most as i32 - 1;
            let v = v.abs();
            (if v > m { 2 * m - v } else { v }).clamp(0, m) as usize
        };
        let mut out = Self::new(self.w, self.h, [0.0; 3]);
        out.each(|(x, y), _, c| {
            for (n, k) in kernel.iter().enumerate().filter(|(_, k)| **k != 0.0) {
                let (sx, sy) = (x as i32 + (n % wide) as i32 - (wide / 2) as i32, y as i32 + (n / wide) as i32 - (tall / 2) as i32);
                let from = self.data[back(sy, self.h) * self.w + back(sx, self.w)];
                (0..3).for_each(|i| c[i] += from[i] * k);
            }
        });
        out
    }

    fn blur(&self, spread: f32) -> Self {
        let n = (spread * 8.0 + 1.0).round() as usize | 1;
        let mut kernel: Vec<f32> = (0..n).map(|i| (-(i as f32 - (n / 2) as f32).powi(2) / (2.0 * spread * spread)).exp()).collect();
        let sum: f32 = kernel.iter().sum();
        kernel.iter_mut().for_each(|k| *k /= sum);
        self.filter(n, 1, &kernel).filter(1, n, &kernel)
    }

    fn picture(&self) -> Picture {
        Picture { w: self.w, h: self.h, data: self.data.iter().flatten().map(|v| v.round().clamp(0.0, 255.0) as u8).collect() }
    }

    fn from(p: &Picture) -> Self {
        Self { w: p.w, h: p.h, data: p.data.as_chunks::<3>().0.iter().map(|c| c.map(f32::from)).collect() }
    }
}

/// 点から線分までの距離
fn gap(p: At, a: At, b: At) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let k = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / (dx * dx + dy * dy).max(1e-6)).clamp(0.0, 1.0);
    (p.0 - a.0 - k * dx).hypot(p.1 - a.1 - k * dy)
}

fn inside(p: At, shape: &[At]) -> bool {
    let mut odd = false;
    for (n, a) in shape.iter().enumerate() {
        let b = shape[(n + 1) % shape.len()];
        if (a.1 > p.1) != (b.1 > p.1) && p.0 < (b.0 - a.0) * (p.1 - a.1) / (b.1 - a.1) + a.0 {
            odd = !odd;
        }
    }
    odd
}

/// 粗い乱数の格子を、なめらかに w x h へ広げる。
fn smooth(d: &mut Dice, w: usize, h: usize, cells: usize, low: f32, high: f32) -> Vec<f32> {
    let rows = (cells * h / w).max(2);
    let grid: Vec<f32> = (0..rows * cells).map(|_| d.real(low, high)).collect();
    let weights = |from: usize, to: usize| -> Vec<[(usize, f32); 4]> {
        (0..to).map(|n| {
            let at = (n as f32 + 0.5) * from as f32 / to as f32 - 0.5;
            let (low, t) = (at.floor(), at - at.floor());
            const A: f32 = -0.75;
            let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            let away = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
            let k = [away(t + 1.0), near(t), near(1.0 - t), away(2.0 - t)];
            std::array::from_fn(|i| ((low as i32 - 1 + i as i32).clamp(0, from as i32 - 1) as usize, k[i]))
        }).collect()
    };
    let (across, down) = (weights(cells, w), weights(rows, h));
    let wide: Vec<f32> = (0..rows).flat_map(|r| across.iter().map(|k| k.iter().map(|(x, v)| grid[r * cells + x] * v).sum()).collect::<Vec<f32>>()).collect();
    down.iter().flat_map(|k| (0..w).map(|x| k.iter().map(|(y, v)| wide[y * w + x] * v).sum()).collect::<Vec<f32>>()).collect()
}

/// 布の細かいしわ、芝や床のざらつき。大小の模様を重ねる。
fn rough(d: &mut Dice, w: usize, h: usize, strength: f32) -> Vec<f32> {
    let mut out = vec![0.0; w * h];
    for cells in [8, 20, 48] {
        let k = d.real(0.0, strength);
        out.iter_mut().zip(smooth(d, w, h, cells, -1.0, 1.0)).for_each(|(o, v)| *o += v * k);
    }
    out
}

/// 格子や縞の床
fn floor(d: &mut Dice, img: &mut Canvas) {
    let (a, b, step) = (d.real(-0.6, 0.6), d.real(-0.6, 0.6), d.real(4.0, 14.0));
    let (other, k, add) = (step * d.real(0.6, 1.2), d.real(0.6, 1.4), d.real(-30.0, 30.0));
    img.each(|(x, y), _, c| {
        if (x + a * y).rem_euclid(step) < step * 0.3 || (y + b * x).rem_euclid(other) < step * 0.25 {
            *c = c.map(|v| v * k + add);
        }
    });
}

/// 描いた数字: 見えている濃さと、はみ出した分も含む濃さの合計
struct Ink {
    seen: Vec<f32>,
    whole: f32,
}

/// 胴体を1人描く。
fn person(d: &mut Dice, img: &mut Canvas, fonts: &[Digits], cx: f32, width: f32, number: Option<&str>) -> Option<Ink> {
    let (w, h) = (img.w, img.h);
    let tall = h as f32;
    let (top, bottom) = ((tall * d.real(-0.05, 0.15)).trunc(), (tall * d.real(0.8, 1.2)).trunc());
    let (shirt, lower) = (color(d), color(d));
    let sleeve = if d.lucky(0.6) { color(d) } else { *d.pick(&SKIN) };
    img.fill(lower, |(x, y)| y >= bottom - 4.0 && x >= (cx - width * 0.5).trunc() && x <= (cx + width * 0.48).trunc());
    for side in [-1.0, 1.0] {
        // 腕は胴の後ろ
        if d.lucky(0.8) {
            let a = (cx + side * width * 0.45, top + tall * 0.1);
            let b = (cx + side * width * d.real(0.5, 1.0), tall * d.real(0.25, 0.75));
            let thick = width * d.real(0.14, 0.28);
            img.fill(sleeve, |p| gap(p, a, b) <= thick / 2.0);
        }
    }
    let s = width / 2.0;
    let (l, r) = (s * d.real(0.85, 1.05), s * d.real(0.85, 1.05));
    let body = [
        (cx - s * 0.75, top), (cx - s * 0.25, top + tall * 0.03), (cx + s * 0.25, top + tall * 0.03), (cx + s * 0.75, top),
        (cx + s, top + tall * 0.3), (cx + r, bottom), (cx - l, bottom), (cx - s, top + tall * 0.3),
    ].map(|(x, y)| ((x + d.real(-0.05, 0.05) * width).trunc(), (y + d.real(-0.05, 0.05) * width).trunc()));
    let mut layer = Canvas::new(w, h, shirt);
    let mut drawn = None;
    if let Some(number) = number {
        let g = digits(d, number, fonts);
        let k = tall * d.real(0.22, 0.5) / g.h as f32; // 数字の高さ
        let mut squeeze = d.real(0.7, 1.1);
        let side = d.lucky(0.35);
        if side {
            squeeze *= d.real(0.45, 1.0); // 横を向いて細く見える
        }
        let (sin, cos) = d.normal(9f32.to_radians()).sin_cos();
        let shear = d.normal(0.12);
        let across = k * squeeze * (width * 0.85 / (g.w as f32 * k * squeeze)).min(1.0);
        // 回転 x 傾き x 大きさ
        let m = [cos * across, (cos * shear - sin) * k, sin * across, (sin * shear + cos) * k];
        let shift = if side { d.real(-0.6, 0.6) } else { d.normal(0.1) };
        let (mx, my) = (cx + shift * width, top + (bottom - top) * d.real(0.28, 0.6));
        let det = m[0] * m[3] - m[1] * m[2];
        let at = |x: f32, y: f32| {
            let (x, y) = (x - mx, y - my);
            g.between((m[3] * x - m[1] * y) / det + g.w as f32 / 2.0, (m[0] * y - m[2] * x) / det + g.h as f32 / 2.0)
        };
        let all: Vec<f32> = (0..w * h * 3).map(|n| at((n % (3 * w)) as f32 - w as f32, (n / (3 * w)) as f32)).collect();
        let ink: Vec<f32> = all.chunks_exact(3 * w).flat_map(|r| &r[w..2 * w]).copied().collect();
        let paint = far(d, shirt);
        layer.each(|_, n, c| (0..3).for_each(|i| c[i] += (paint[i] - c[i]) * ink[n]));
        drawn = Some(Ink { whole: all.iter().sum(), seen: ink });
    }
    if d.lucky(0.5) {
        // 縁取り
        let (c, thick) = (far(d, shirt), d.int(1, 7) as f32);
        layer.fill(c, |p| (0..8).any(|n| gap(p, body[n], body[(n + 1) % 8]) <= thick / 2.0));
    }
    let (cells, dark, strength) = (d.int(3, 7) as usize, d.real(0.55, 0.95), d.real(0.0, 0.16));
    layer.shade(&smooth(d, w, h, cells, dark, 1.12)); // しわと影
    layer.shade(&rough(d, w, h, strength).iter().map(|v| 1.0 + v).collect::<Vec<_>>());
    layer.clip();
    img.each(|p, n, c| {
        if inside(p, &body) {
            *c = layer.data[n];
        } else if let Some(ink) = &mut drawn {
            ink.seen[n] = 0.0;
        }
    });
    let hair = *d.pick(&[[25.0, 25.0, 30.0], [40.0, 50.0, 80.0], [150.0, 180.0, 220.0]]);
    let middle = top - (tall * 0.02).trunc();
    img.fill(hair, |(x, y)| ((x - cx) / (width * 0.2)).powi(2) + ((y - middle) / (tall * 0.1)).powi(2) <= 1.0);
    drawn
}

/// (画像, 番号)。数字の一部が隠れた画像は「読めない」とし、10の片方だけを見て1と読むのを防ぐ。
pub fn sample(d: &mut Dice, fonts: &[Digits]) -> (Picture, usize) {
    loop {
        if let Some(out) = attempt(d, fonts) {
            return out;
        }
    }
}

fn attempt(d: &mut Dice, fonts: &[Digits]) -> Option<(Picture, usize)> {
    let h = 104;
    let tall = h as f32;
    let w = (tall * if d.lucky(0.5) { 1.19 } else { d.real(0.6, 1.19) }) as usize;
    let wide = w as f32;
    let back = color(d);
    let mut img = Canvas::new(w, h, back);
    for _ in 0..d.int(0, 6) {
        let [a, b]: [At; 2] = std::array::from_fn(|_| (d.int(-20, w as i32 + 20) as f32, d.int(-20, h as i32 + 20) as f32));
        let c = color(d);
        if d.lucky(0.4) {
            img.fill(c, |(x, y)| x >= a.0.min(b.0) && x <= a.0.max(b.0) && y >= a.1.min(b.1) && y <= a.1.max(b.1));
        } else {
            let thick = d.int(1, 6) as f32;
            img.fill(c, |p| gap(p, a, b) <= thick / 2.0);
        }
    }
    if d.lucky(0.4) {
        floor(d, &mut img);
    }
    let strength = d.real(0.0, 0.25);
    let light: Vec<f32> = smooth(d, w, h, 5, 0.8, 1.1).iter().zip(rough(d, w, h, strength)).map(|(a, b)| a + b).collect();
    img.shade(&light);
    img.clip();
    let any = |d: &mut Dice| (if d.lucky(0.6) { d.int(0, 99) } else { d.int(0, 19) }).to_string();
    let other = |d: &mut Dice, img: &mut Canvas, out: f32, near: f32| {
        let x = if d.lucky(0.5) { d.real(-0.1, near) } else { d.real(out, 1.1) } * wide;
        let (size, number) = (tall * d.real(0.35, 0.55), d.lucky(0.7).then(|| any(d)));
        person(d, img, fonts, x, size, number.as_deref());
    };
    if d.lucky(0.35) {
        other(d, &mut img, 0.8, 0.2); // 後ろの別人
    }
    let text = d.lucky(0.9).then(|| any(d));
    let (x, size) = (wide * d.real(0.36, 0.64), (tall * d.real(0.5, 0.85)).min(wide * 0.98));
    let ink = person(d, &mut img, fonts, x, size, text.as_deref());
    let mut cover = vec![false; w * h];
    for _ in 0..*d.pick(&[0, 0, 0, 1, 1, 2]) {
        // 手前の腕やボール
        let tint = if d.lucky(0.8) { *d.pick(&SKIN) } else { color(d) };
        let (x, y) = (d.int(0, w as i32) as f32, d.int((tall * 0.2) as i32, h as i32) as f32);
        let (to, reach) = if d.lucky(0.75) {
            ((x + d.int(-50, 50) as f32, y + d.int(-42, 42) as f32), d.int(7, 17) as f32 / 2.0)
        } else {
            ((x, y), d.int(10, 17) as f32)
        };
        img.each(|p, n, c| if gap(p, (x, y), to) <= reach {
            (*c, cover[n]) = (tint, true);
        });
    }
    if d.lucky(0.15) {
        // 手前の別人
        let before = img.data.clone();
        other(d, &mut img, 0.85, 0.15);
        img.each(|_, n, c| cover[n] |= c.iter().zip(before[n]).any(|(a, b)| (a - b).abs() > 1.0));
    }
    let mut label = NONE;
    if let (Some(text), Some(ink)) = (&text, ink) {
        let shown = ink.seen.iter().zip(&cover).filter(|(_, c)| !**c).map(|(v, _)| v).sum::<f32>() / ink.whole.max(1.0);
        if shown > 0.9 {
            label = text.parse().unwrap();
        } else if shown > 0.72 {
            return None; // どちらとも言えない
        }
    }
    // 遠くの選手やぶれ
    let k = d.real(0.35, 1.4);
    let (p, small) = (img.picture(), |n: usize| (n as f32 * k).round_ties_even() as usize);
    let mut img = Canvas::from(&if k < 1.0 { p.shrink(small(w), small(h)) } else { p.grow(small(w), small(h)) });
    if d.lucky(0.35) {
        let n = d.int(2, 5) as usize;
        let mut line = Plane::new(n, n);
        (0..n).for_each(|i| line.data[i * (n + 1)] = 1.0);
        let ((sin, cos), c) = (d.real(0.0, TAU / 2.0).sin_cos(), n as f32 / 2.0);
        let mut kernel: Vec<f32> = (0..n * n).map(|i| {
            let (x, y) = ((i % n) as f32 - c, (i / n) as f32 - c);
            line.between(cos * x - sin * y + c, sin * x + cos * y + c)
        }).collect();
        let sum = kernel.iter().sum::<f32>().max(1e-3);
        kernel.iter_mut().for_each(|k| *k /= sum);
        img = img.filter(n, n, &kernel);
    }
    if d.lucky(0.5) {
        img = img.blur(d.real(0.3, 0.9));
    }
    if d.lucky(0.6) {
        // スマートフォンなどの輪郭強調
        let (soft, k) = (img.blur(d.real(0.8, 2.0)), d.real(0.3, 2.5));
        img.each(|_, n, c| (0..3).for_each(|i| c[i] += (c[i] - soft.data[n][i]) * k));
    }
    let (strong, add, noise) = (d.real(0.6, 1.2), d.real(-30.0, 30.0), d.real(0.0, 7.0));
    img.each(|_, _, c| *c = c.map(|v| (v - 128.0) * strong + 128.0 + add + d.normal(noise)));
    let file = img.picture().jpeg(d.int(40, 95) as u8).ok()?;
    Some((fit(&Picture::from_jpeg(&file).ok()?), label))
}
