//! 保持・パス・シュート・スクリーン・スタッツは保存せず、手で直した後の軌跡から毎回求める。
use serde::Serialize;

use crate::ball::{self, Possession};
use crate::flight::{self, Shot};
use crate::num::least;
use crate::report::{self, Drive};
use crate::scout::{self, Lapse, Spot, Worth};
use crate::tactics::{self, Attack, Screen, Stats};
use crate::track::{Analysed, HOOPS, Paths};

#[derive(Clone, Debug, Default, Serialize)]
pub struct Derived {
    pub possession: Option<Possession>,
    pub shots: Vec<Shot>,
    pub screens: Vec<Screen>,
    pub attacks: Vec<Attack>,
    pub lapses: Vec<Lapse>,
    pub spots: [Vec<Spot>; 2],
    pub worth: [Vec<Worth>; 2],
    pub drives: Vec<Drive>,
    pub links: Vec<(i64, i64, usize)>,
    pub stats: Option<Stats>,
}

pub fn derive(r: &Analysed, half: bool) -> Derived {
    let tracks = &r.tracks;
    let mut flights = r.flights.clone();
    for f in &mut flights {
        // 人が「シュートではない」とした飛球は、パスとして扱う
        if r.marks.get(&flight::key(f.start)).is_some_and(|m| m == "none") {
            f.hoop = None;
        }
    }
    let (possession, shooters) = ball::possession(&r.ball, tracks, &flights);
    let mut shots = flight::shots(&flights, tracks, &r.marks, &shooters, half);
    let hidden = |kind: &str, t: f64| r.hidden.get(kind).is_some_and(|h| h.iter().any(|x| (t - x).abs() <= 0.5));
    let mut screens = tactics::screens(tracks, &possession.holds, &shots);
    screens.retain(|s| !hidden("screen", s.t));
    let mut attacks = tactics::attacks(tracks, &possession, &shots, &screens);
    if flight::retype(&mut shots, &attacks, &r.types, tracks, half) {
        attacks = tactics::attacks(tracks, &possession, &shots, &screens); // 点が変わるので数え直す
    }
    let paths = Paths::new(tracks);
    let hoops: Vec<_> = attacks.iter().map(|a| scout::goal(a, &shots, &paths, half)).collect();
    for s in &mut screens {
        let near = least(0..attacks.len(), |&n| (attacks[n].t - s.t).max(s.t - attacks[n].end).max(0.0));
        scout::after_screen(s, &paths, near.map_or(HOOPS[0], |n| hoops[n]), &possession.moves, &shots);
    }
    let spots = scout::spots(&mut shots, &paths, half);
    let losses = tactics::losses(&paths, &possession.holds, &attacks);
    let drives = report::study(&mut attacks, &possession, &mut shots, &screens, &paths, &hoops, &r.types, half, &losses);
    let mut lapses = vec![];
    for (a, &hoop) in attacks.iter_mut().zip(&hoops) {
        a.plays = scout::plays(a, &screens, &possession, &shots, &paths, hoop);
        a.name = a.said(&r.plays).unwrap_or("").to_string();
        lapses.extend(scout::lapses(a, &possession, &shots, &paths, hoop, half));
    }
    lapses.retain(|x| !hidden("lapse", x.t));
    Derived {
        links: tactics::links(&possession.moves), stats: Some(tactics::stats(tracks, &possession, &shots, &screens, &losses)),
        worth: scout::worth(&attacks), possession: Some(possession), shots, screens, attacks, lapses, spots, drives,
    }
}
