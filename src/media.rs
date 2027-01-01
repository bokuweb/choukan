//! 映像の読み書きとモデルを、解析とサーバーにつなぐ。
use std::io::Write;

use anyhow::Result;
use candle_core::Device;
use choukan_video::{self as real, jersey::Reader};

use crate::analyze::{Detect, Numbers};
use crate::detr::Detr;
use crate::geometry::Box4;
use crate::image::Image;
use crate::num::P;
use crate::video::{Media, Video};
use crate::weights::DETR;

/// 背番号を読むモデル。合成したビブスの画像だけで学習した
const JERSEY: &[u8] = include_bytes!("../jersey.pt");

pub const MEDIA: Media = Media {
    open: |path| Ok(Box::new(real::Video::open(path)?)),
    stream: |source| Ok(Box::new(real::Video::stream(Box::new(source))?)),
    cut: |path, clips, out| real::cut(path, clips, out).map(|_| ()),
};

impl Video for real::Video {
    fn size(&self) -> P {
        let (w, h) = real::Video::size(self);
        (w as f64, h as f64)
    }
    fn fps(&self) -> f64 {
        real::Video::fps(self)
    }
    fn total(&self) -> Option<usize> {
        real::Video::total(self)
    }
    fn grab(&mut self) -> Result<Option<f64>> {
        real::Video::grab(self)
    }
    fn frame(&mut self) -> Result<Image> {
        let (w, h) = real::Video::size(self);
        Ok(Image::new(w, h, real::Video::frame(self)?))
    }
}

impl Numbers for Reader {
    fn add(&mut self, image: &Image, person: &Box4) -> Result<usize> {
        Reader::add(self, &image.data, image.width, image.height, *person)
    }
    fn read(&mut self) -> Result<Vec<Vec<f32>>> {
        Reader::read(self)
    }
}

fn device() -> Result<Device> {
    Ok(if cfg!(target_os = "macos") { Device::new_metal(0)? } else { Device::Cpu })
}

pub fn detect() -> Result<Box<dyn Detect>> {
    Ok(Box::new(Detr::load(&DETR.ready()?, &device()?)?))
}

pub fn numbers() -> Result<Box<dyn Numbers>> {
    let mut file = tempfile::NamedTempFile::new()?;
    file.write_all(JERSEY)?;
    Ok(Box::new(Reader::new(file.path(), &device()?)?))
}
