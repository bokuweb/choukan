//! 映像から溜めたものをまとめて、軌跡・飛球・ボールの位置を求める。
use serde::Serialize;

use crate::air::{self, Blob, Crowd, Nets};
use crate::ball::{self, Found};
use crate::geometry::{Box4, M3, Rim, foot};
use crate::stitch::{Frame, build_tracks};
use crate::track::{Flight, Seen, Track};

/// 映像を読みながら溜めるもの
#[derive(Default)]
pub struct Snapshot {
    pub frames: Vec<Frame>,
    pub balls: Vec<(f64, Vec<Found>)>,
    /// 動く小さな塊(元の映像の座標)。ボールが小さすぎて探せない映像では空
    pub blobs: Vec<Blob>,
    pub nets: Nets,
    pub h: M3,
    pub half: bool,
    pub rims: Vec<Rim>,
    /// リング付近でのボールの直径(px)
    pub size: f64,
    pub width: f64,
    pub duration: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Compiled {
    pub duration: f64,
    pub tracks: Vec<Track>,
    pub hoops: Vec<Rim>,
    pub flights: Vec<Flight>,
    pub ball: Vec<Seen>,
}

pub fn compile(s: &Snapshot) -> Compiled {
    let times: Vec<f64> = s.frames.iter().map(|f| f.t).collect();
    let people: Vec<Vec<Box4>> = s.frames.iter().map(|f| f.people.iter().map(|p| p.place).collect()).collect();
    let feet: Vec<Vec<_>> = people.iter().map(|b| b.iter().map(|b| foot(&s.h, b)).collect()).collect();
    let crowd = Crowd { times: &times, people: &people, feet: &feet };
    let flights = if s.blobs.is_empty() || times.is_empty() { vec![] } else { air::flights(&s.blobs, &crowd, &s.rims, s.size, &s.nets) };
    Compiled {
        duration: s.duration, tracks: build_tracks(&s.frames, &s.h, s.half), hoops: s.rims.clone(),
        ball: ball::locate(&s.balls, &people, &feet, s.width, &flights), flights,
    }
}
