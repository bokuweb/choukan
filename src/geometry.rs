//! 画像(px)とコート(m)の対応、カメラの位置、リングの写る場所。
use anyhow::{Result, bail};

use crate::num::{P, dist, highest, round};
use crate::track::HOOPS;

pub type M3 = [[f64; 3]; 3];
pub type Box4 = [f64; 4];

pub const LENGTH: f64 = 28.0; // FIBA (m)。原点は左エンドラインの奥の角
pub const WIDTH: f64 = 15.0;
pub const HALF: f64 = 11.0; // 3x3のハーフコートの奥行き(m)。リングは左の1つだけ
const RIM_HEIGHT: f64 = 3.05;
const LANDMARKS: [(&str, f64, f64); 14] = [
    ("左奥の角", 0.0, 0.0), ("左手前の角", 0.0, 15.0), ("右奥の角", 28.0, 0.0), ("右手前の角", 28.0, 15.0),
    ("センターライン奥", 14.0, 0.0), ("センターライン手前", 14.0, 15.0),
    ("左エンドラインとペイント奥", 0.0, 5.05), ("左エンドラインとペイント手前", 0.0, 9.95),
    ("左フリースローライン奥", 5.8, 5.05), ("左フリースローライン手前", 5.8, 9.95),
    ("右エンドラインとペイント奥", 28.0, 5.05), ("右エンドラインとペイント手前", 28.0, 9.95),
    ("右フリースローライン奥", 22.2, 5.05), ("右フリースローライン手前", 22.2, 9.95),
];

/// 位置合わせに使う目印
pub fn landmarks(half: bool) -> Vec<(&'static str, f64, f64)> {
    if !half {
        return LANDMARKS.to_vec();
    }
    let far = [("ゴールの反対側の奥の角", HALF, 0.0), ("ゴールの反対側の手前の角", HALF, 15.0)];
    LANDMARKS.into_iter().filter(|m| m.1 < HALF).chain(far).collect()
}

pub fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub fn inverse(m: &M3) -> Option<M3> {
    let c = |i: usize, j: usize| {
        let (a, b, x, y) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][x] * m[b][y] - m[a][y] * m[b][x]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * c(0, j)).sum();
    (det != 0.0 && det.is_finite()).then(|| std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det)))
}

pub fn project(h: &M3, p: P) -> P {
    let [x, y, w] = h.map(|r| r[0] * p.0 + r[1] * p.1 + r[2]);
    (x / w, y / w)
}

/// 連立一次方程式を、軸を選びながら掃き出して解く。解けなければ None
pub fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-14 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let k = a[r][c] / a[c][c];
            for j in c..n {
                a[r][j] -= k * a[c][j];
            }
            b[r] -= k * b[c];
        }
    }
    for c in (0..n).rev() {
        b[c] = (b[c] - (c + 1..n).map(|j| a[c][j] * b[j]).sum::<f64>()) / a[c][c];
    }
    Some(b)
}

/// 平均を0、広がりをそろえる変換。桁の違う値を混ぜて解くと誤差が大きくなる
fn level(pts: &[P]) -> M3 {
    let n = pts.len() as f64;
    let c = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    let s = 1.0 / (pts.iter().map(|p| dist(*p, c)).sum::<f64>() / n).max(1e-12);
    [[s, 0.0, -s * c.0], [0.0, s, -s * c.1], [0.0, 0.0, 1.0]]
}

/// 画像(px) -> コート(m) の射影変換と、クリック点での平均誤差(m)。
pub fn fit_homography(image: &[P], court: &[P]) -> Result<(M3, f64)> {
    if image.len() < 4 || image.len() != court.len() {
        bail!("対応点が4点以上必要です");
    }
    let Some(h) = homography(image, court) else { bail!("位置合わせできません。一直線に並ばない4点以上を選んでください") };
    let error = image.iter().zip(court).map(|(a, b)| dist(project(&h, *a), *b)).sum::<f64>() / image.len() as f64;
    Ok((h, error))
}

fn homography(image: &[P], court: &[P]) -> Option<M3> {
    let (ti, tc) = (level(image), level(court));
    let src: Vec<P> = image.iter().map(|p| project(&ti, *p)).collect();
    let dst: Vec<P> = court.iter().map(|p| project(&tc, *p)).collect();
    let square = |rows: &[([f64; 8], f64)], damp: f64| {
        let mut a = vec![vec![0.0; 8]; 8];
        let mut b = vec![0.0; 8];
        for (r, y) in rows {
            for i in 0..8 {
                (0..8).for_each(|j| a[i][j] += r[i] * r[j]);
                b[i] += r[i] * y;
            }
        }
        (0..8).for_each(|i| a[i][i] *= 1.0 + damp);
        solve(a, b)
    };
    let full = |v: &[f64]| [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], 1.0]];
    let rows: Vec<_> = src.iter().zip(&dst).flat_map(|(&(x, y), &(u, v))| {
        [([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u), ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v)]
    }).collect();
    let mut best = square(&rows, 0.0)?;
    // コート上のずれが最小になるまで直す。4点ならずれはなく、ここでは動かない
    let miss = |v: &[f64]| {
        let h = full(v);
        let t = inverse(&tc).unwrap();
        src.iter().zip(court).map(|(p, c)| { let q = project(&t, project(&h, *p)); (q.0 - c.0).powi(2) + (q.1 - c.1).powi(2) }).sum::<f64>()
    };
    let (mut low, mut damp) = (miss(&best), 1e-3);
    for _ in 0..50 {
        let h = full(&best);
        let rows: Vec<_> = src.iter().zip(&dst).flat_map(|(&(x, y), &(u, v))| {
            let w = h[2][0] * x + h[2][1] * y + 1.0;
            let (p, q) = project(&h, (x, y));
            [([x / w, y / w, 1.0 / w, 0.0, 0.0, 0.0, -p * x / w, -p * y / w], u - p), ([0.0, 0.0, 0.0, x / w, y / w, 1.0 / w, -q * x / w, -q * y / w], v - q)]
        }).collect();
        let Some(step) = square(&rows, damp) else { break };
        let next: Vec<f64> = best.iter().zip(&step).map(|(a, b)| a + b).collect();
        let now = miss(&next);
        if now < low {
            let small = low - now <= 1e-15 * low;
            (best, low, damp) = (next, now, damp / 10.0);
            if small { break }
        } else {
            damp *= 10.0;
        }
    }
    let mut h = mul(&inverse(&tc)?, &mul(&full(&best), &ti));
    let k = h[2][2];
    h.iter_mut().flatten().for_each(|v| *v /= k);
    let size = |m: &M3| m.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    (h.iter().flatten().all(|v| v.is_finite()) && size(&h) * size(&inverse(&h)?) <= 1e12).then_some(h)
}

/// 箱の足元の、コート上の位置
pub fn foot(h: &M3, b: &Box4) -> P {
    project(h, ((b[0] + b[2]) / 2.0, b[3]))
}

pub fn on_court(p: P, half: bool) -> bool {
    let end = if half { HALF } else { LENGTH };
    (-0.5..=end + 0.5).contains(&p.0) && (-0.5..=WIDTH + 0.5).contains(&p.1)
}

/// 床の射影変換から、高さも扱える3x4の投影行列を求める。
///
/// 画素が正方で光軸が画像の中心を通ると仮定する。切り抜いた映像や歪みの強い映像では成り立たない。
fn camera(h: &M3, size: P) -> Option<[[f64; 4]; 3]> {
    let (cx, cy) = (size.0 / 2.0, size.1 / 2.0);
    let mut m = mul(&[[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], &inverse(h)?);
    let (a, b) = (m.map(|r| r[0]), m.map(|r| r[1]));
    // 床の2軸は直交し長さが等しい、という2条件から焦点距離fを最小二乗で求める (w = 1/f^2)
    let p = [a[0] * b[0] + a[1] * b[1], a[0] * a[0] + a[1] * a[1] - b[0] * b[0] - b[1] * b[1]];
    let q = [-a[2] * b[2], -(a[2] * a[2] - b[2] * b[2])];
    let w = (p[0] * q[0] + p[1] * q[1]) / (p[0] * p[0] + p[1] * p[1]).max(1e-12);
    if !(w > 0.0) {
        return None;
    }
    let f = w.powf(-0.5);
    let long = |m: &M3, j: usize| (0..3).map(|i| m[i][j] * m[i][j]).sum::<f64>().sqrt();
    (0..3).for_each(|j| { m[0][j] /= f; m[1][j] /= f });
    let k = 2.0 / (long(&m, 0) + long(&m, 1));
    // 画面の下端中央に映る床は、必ずカメラの前にある
    let q = project(h, (cx, size.1));
    let k = if (m[2][0] * q.0 + m[2][1] * q.1 + m[2][2]) * k < 0.0 { -k } else { k };
    m.iter_mut().flatten().for_each(|v| *v *= k);
    let c = |j: usize| m.map(|r| r[j]);
    let (a, b, t) = (c(0), c(1), c(2));
    let mut up = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let r: M3 = std::array::from_fn(|i| [a[i], b[i], up[i]]);
    let eye: f64 = -(0..3).map(|i| inverse(&r).map_or(0.0, |r| r[2][i]) * t[i]).sum::<f64>();
    if eye < 0.0 {
        up = up.map(|v| -v); // カメラは床より上にある
    }
    let row = |i: usize| [a[i], b[i], up[i], t[i]];
    let z = row(2);
    Some([(f, cx), (f, cy), (1.0, 0.0)].iter().enumerate().map(|(i, (f, c))| std::array::from_fn(|j| f * row(i)[j] + c * z[j])).collect::<Vec<_>>().try_into().unwrap())
}

/// 画面に映るリング (x, y, 半径(px), HOOPSの番号)
pub type Rim = (f64, f64, f64, usize);

/// 画面に映るリング。求められなければ空。
pub fn hoops(h: &M3, size: P, half: bool) -> Vec<Rim> {
    let Some(p) = camera(h, size) else { return vec![] };
    HOOPS[..if half { 1 } else { 2 }].iter().enumerate().filter_map(|(n, (x, y))| {
        let ring = [(0.0, 0.0), (0.225, 0.0), (-0.225, 0.0), (0.0, 0.225), (0.0, -0.225)].map(|(dx, dy)| {
            let v = p.map(|r| r[0] * (x + dx) + r[1] * (y + dy) + r[2] * RIM_HEIGHT + r[3]);
            (v[2] > 0.0).then_some((v[0] / v[2], v[1] / v[2]))
        });
        let ring = ring.into_iter().collect::<Option<Vec<_>>>()?;
        let c = ring[0];
        let inside = (0.0..=size.0).contains(&c.0) && (0.0..=size.1).contains(&c.1);
        inside.then(|| (round(c.0, 1), round(c.1, 1), round(highest(ring[1..].iter().map(|q| (q.0 - c.0).abs())), 1), n))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hoop_from_floor_only() {
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let unit = |a: [f64; 3]| a.map(|v| v / dot(a, a).sqrt());
        let eye = [16.7, 17.2, 4.0];
        let z = unit([5.0 - eye[0], 7.0 - eye[1], 0.5 - eye[2]]);
        let x = unit(cross(z, [0.0, 0.0, 1.0]));
        // 焦点距離950px、画像の中心 (640, 360) のカメラの、3x4の投影行列
        let rows = [x, cross(z, x), z].map(|r| [r[0], r[1], r[2], -dot(r, eye)]);
        let p: [[f64; 4]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| [950.0, 950.0, 1.0][i] * rows[i][j] + [640.0, 360.0, 0.0][i] * rows[2][j]));
        let q = p.map(|r| r[0] * 1.575 + r[1] * 7.5 + r[2] * 3.05 + r[3]);
        let got = hoops(&inverse(&p.map(|r| [r[0], r[1], r[3]])).unwrap(), (1280.0, 720.0), false);
        assert_eq!(got[0].3, 0);
        assert!(dist((got[0].0, got[0].1), (q[0] / q[2], q[1] / q[2])) < 0.5);
    }

    #[test]
    fn half_court_behind_baseline_camera() {
        // 屋外3x3の実際の位置合わせ。カメラは11mの線の手前にあり、14m地点は画面に映らない
        let image = [(2699.0, 1172.0), (876.0, 1238.0), (3750.0, 1727.0), (108.0, 1970.0)];
        let (h, _) = fit_homography(&image, &[(0.0, 0.0), (0.0, 15.0), (11.0, 0.0), (11.0, 15.0)]).unwrap();
        let found = hoops(&h, (3840.0, 2160.0), true);
        assert_eq!(found.iter().map(|r| r.3).collect::<Vec<_>>(), [0]);
        assert!(dist((found[0].0, found[0].1), (1822.0, 857.0)) < 40.0); // 映像から目で読んだリングの中心
        assert!(on_court((11.4, 7.0), true));
        assert!(!on_court((12.0, 7.0), true));
        assert!(on_court((12.0, 7.0), false));
        assert!(landmarks(true).iter().all(|m| m.1 <= HALF));
    }
}
