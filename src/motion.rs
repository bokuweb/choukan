//! 背景との差分で人を探す。モデル不要だが、密集・影・静止した人に弱い動作確認用。
use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::analyze::Detect;
use crate::ball::Found;
use crate::geometry::Box4;
use crate::image::{Image, lumps, spread};
use crate::video::Video;

pub struct Motion {
    empty: Image,
}

impl Motion {
    /// 全体から15コマを選び、画素ごとの中央の値を背景とみなす
    pub fn new(mut video: Box<dyn Video>) -> Result<Self> {
        let last = video.total().unwrap_or(1).max(1) - 1;
        let want: Vec<usize> = (0..15).map(|n| (last as f64 * n as f64 / 14.0) as usize).collect();
        let (mut frames, mut i): (Vec<Image>, usize) = (vec![], 0);
        while video.grab()?.is_some() {
            if want.contains(&i) {
                frames.push(video.frame()?);
            }
            i += 1;
        }
        let Some(first) = frames.first() else { bail!("動画を読み込めません") };
        let n = frames.len();
        let data = (0..first.data.len()).into_par_iter().map(|x| {
            let mut v = [0u8; 15];
            v.iter_mut().zip(&frames).for_each(|(v, f)| *v = f.data[x]);
            v[..n].sort_unstable();
            ((v[(n - 1) / 2] as u16 + v[n / 2] as u16) / 2) as u8
        }).collect();
        Ok(Motion { empty: Image::new(first.width, first.height, data) })
    }
}

impl Detect for Motion {
    fn find(&mut self, image: &Image) -> Result<(Vec<Box4>, Vec<Found>)> {
        if (image.width, image.height) != (self.empty.width, self.empty.height) {
            // 大きな映像は縮めてから渡される
            self.empty = self.empty.shrink(image.width as f64 / self.empty.width as f64);
        }
        let w = image.width;
        let moved: Vec<u8> = image.data.par_chunks_exact(3).zip(self.empty.data.par_chunks_exact(3)).map(|(a, b)| a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > 35) as u8).collect();
        let open = spread(&spread(&moved, w, (1, 1), u8::min), w, (1, 1), u8::max);
        let solid = spread(&spread(&open, w, (2, 4), u8::max), w, (2, 4), u8::min);
        let least = (w * image.height) as f64 * 0.0002;
        let people = lumps(&solid, w).iter().filter(|l| l.area as f64 > least && l.height as f64 > l.width as f64 * 0.8)
            .map(|l| [l.left, l.top, l.left + l.width, l.top + l.height].map(|v| v as f64)).collect();
        Ok((people, vec![]))
    }
}
