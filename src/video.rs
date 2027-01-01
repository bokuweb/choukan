//! 映像の読み書きの口。中身は別のcrateにあり、起動時に渡す。
use std::io::{Read, Seek};
use std::path::Path;

use anyhow::Result;

use crate::image::Image;
use crate::num::P;

/// 先頭から順に読む映像
pub trait Video: Send {
    /// 向きを直した後の幅と高さ
    fn size(&self) -> P;
    /// 毎秒のコマ数
    fn fps(&self) -> f64;
    /// 全体のコマ数。分からないこともある
    fn total(&self) -> Option<usize>;
    /// 次のコマへ進み、その時刻(秒)を返す。終わりなら None。画像はまだ作らない
    fn grab(&mut self) -> Result<Option<f64>>;
    /// 今のコマの画像
    fn frame(&mut self) -> Result<Image>;
}

pub trait Source: Read + Seek + Send {}
impl<T: Read + Seek + Send> Source for T {}

/// 映像を扱う関数の組
#[derive(Clone, Copy)]
pub struct Media {
    pub open: fn(&Path) -> Result<Box<dyn Video>>,
    /// 書き足されている途中のファイルを読む
    pub stream: fn(Box<dyn Source>) -> Result<Box<dyn Video>>,
    /// 場面 (始まり, 終わり) だけをつないだ動画を作る
    pub cut: fn(&Path, &[(f64, f64)], &Path) -> Result<()>,
}
