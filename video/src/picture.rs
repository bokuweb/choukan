//! 画像の拡大・縮小と圧縮。結果は OpenCV の resize に合わせてある。
use anyhow::{Result, anyhow};

/// 詰めて並べた BGR8 の画像
#[derive(Clone)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Picture {
    pub fn black(w: usize, h: usize) -> Self {
        Self { w, h, data: vec![0; w * h * 3] }
    }

    /// 幅 stride の画像から、左上 (x, y)、大きさ (w, h) を切り出す。
    pub fn crop(image: &[u8], stride: usize, x: usize, y: usize, w: usize, h: usize) -> Self {
        let rows = (y..y + h).flat_map(|r| &image[(r * stride + x) * 3..(r * stride + x + w) * 3]);
        Self { w, h, data: rows.copied().collect() }
    }

    /// 面積の平均で縮める (INTER_AREA)。どちらの辺も大きくはできない。
    pub fn shrink(&self, w: usize, h: usize) -> Self {
        let (across, down) = (spans(self.w, w), spans(self.h, h));
        let mut out = Self::black(w, h);
        let mut row = vec![0f32; w * 3];
        // ちょうど整数分の1のときだけ、OpenCVは0.5を切り上げる
        let whole = self.w.is_multiple_of(w) && self.h.is_multiple_of(h);
        for (y, parts) in down.iter().enumerate() {
            let mut sum = vec![0f32; w * 3];
            for &(sy, b) in parts {
                let line = &self.data[sy * self.w * 3..(sy + 1) * self.w * 3];
                row.fill(0.0);
                for (x, parts) in across.iter().enumerate() {
                    for &(sx, a) in parts {
                        for c in 0..3 {
                            row[x * 3 + c] += line[sx * 3 + c] as f32 * a;
                        }
                    }
                }
                sum.iter_mut().zip(&row).for_each(|(s, v)| *s += v * b);
            }
            for (o, s) in out.data[y * w * 3..].iter_mut().zip(&sum) {
                *o = (if whole { (s + 0.5).floor() } else { s.round_ties_even() }).clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    /// 隣り合う画素を直線でつないで広げる (INTER_LINEAR)。
    pub fn grow(&self, w: usize, h: usize) -> Self {
        let (across, down) = (betweens(self.w, w), betweens(self.h, h));
        let mut out = Self::black(w, h);
        for (y, &(y0, y1, b0, b1)) in down.iter().enumerate() {
            for (x, &(x0, x1, a0, a1)) in across.iter().enumerate() {
                for c in 0..3 {
                    let at = |sx: usize, sy: usize| self.data[(sy * self.w + sx) * 3 + c] as i32;
                    let mix = |a: i32, b: i32, p: i32, q: i32| (a * p + b * q + 1024) >> 11;
                    let v = mix(mix(at(x0, y0), at(x1, y0), a0, a1), mix(at(x0, y1), at(x1, y1), a0, a1), b0, b1);
                    out.data[(y * w + x) * 3 + c] = v.clamp(0, 255) as u8;
                }
            }
        }
        out
    }

    pub fn jpeg(&self, quality: u8) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut encoder = jpeg_encoder::Encoder::new(&mut out, quality);
        encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_2);
        encoder.encode(&self.data, self.w as u16, self.h as u16, jpeg_encoder::ColorType::Bgr)?;
        Ok(out)
    }

    pub fn from_jpeg(file: &[u8]) -> Result<Self> {
        use zune_jpeg::{JpegDecoder, zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions}};
        let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::BGR);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(file), options);
        let data = decoder.decode().map_err(|e| anyhow!("画像を戻せません: {e:?}"))?;
        let (w, h) = decoder.dimensions().ok_or_else(|| anyhow!("画像の大きさが分かりません"))?;
        Ok(Self { w, h, data })
    }
}

/// 縮めた後の1画素ごとの、元の画素と重み
fn spans(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = from as f64 / to as f64;
    (0..to)
        .map(|n| {
            let (a, b) = (n as f64 * scale, (n as f64 + 1.0) * scale);
            let cell = scale.min(from as f64 - a);
            let (first, last) = ((a.ceil() as usize).min(from), (b.floor() as usize).min(from));
            let first = first.min(last);
            let mut out = Vec::new();
            if first as f64 - a > 1e-3 {
                out.push((first - 1, ((first as f64 - a) / cell) as f32));
            }
            out.extend((first..last).map(|s| (s, (1.0 / cell) as f32)));
            if b - last as f64 > 1e-3 && last < from {
                out.push((last, ((b - last as f64).min(1.0).min(cell) / cell) as f32));
            }
            out
        })
        .collect()
}

/// 広げた後の1画素ごとの、両隣の画素と重み(2048分のいくつか)
fn betweens(from: usize, to: usize) -> Vec<(usize, usize, i32, i32)> {
    let scale = from as f64 / to as f64;
    (0..to)
        .map(|n| {
            let at = ((n as f64 + 0.5) * scale - 0.5) as f32;
            let low = at.floor();
            let (low, part) = if low < 0.0 { (0, 0.0) } else if low as usize >= from - 1 { (from - 1, 0.0) } else { (low as usize, at - low) };
            let weight = |v: f32| (v * 2048.0).round_ties_even() as i32;
            (low, (low + 1).min(from - 1), weight(1.0 - part), weight(part))
        })
        .collect()
}
