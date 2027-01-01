//! 撮影しながらの解析と、コマの受け取り
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, bail};
use choukan::analyze::{Analyzer, Detect};
use choukan::ball::Found;
use choukan::geometry::{Box4, M3, fit_homography};
use choukan::image::Image;
use choukan::live::{Growing, Watch, follow};
use choukan::num::P;
use choukan::video::Video;

fn h() -> M3 {
    let image = [(100.0, 100.0), (500.0, 100.0), (500.0, 340.0), (100.0, 340.0)];
    fit_homography(&image, &[(0.0, 0.0), (11.0, 0.0), (11.0, 15.0), (0.0, 15.0)]).unwrap().0
}

struct Fake<F>(F);

impl<F: FnMut(&Image) -> Result<(Vec<Box4>, Vec<Found>)> + Send> Detect for Fake<F> {
    fn find(&mut self, image: &Image) -> Result<(Vec<Box4>, Vec<Found>)> {
        (self.0)(image)
    }
}

fn plain(w: usize, h: usize, v: u8) -> Image {
    Image::new(w, h, vec![v; w * h * 3])
}

/// 毎秒30コマの、何も映っていない映像
struct Blank {
    at: usize,
    count: usize,
}

impl Video for Blank {
    fn size(&self) -> P {
        (640.0, 360.0)
    }
    fn fps(&self) -> f64 {
        30.0
    }
    fn total(&self) -> Option<usize> {
        Some(self.count)
    }
    fn grab(&mut self) -> Result<Option<f64>> {
        self.at += 1;
        Ok((self.at <= self.count).then(|| (self.at - 1) as f64 / 30.0))
    }
    fn frame(&mut self) -> Result<Image> {
        Ok(plain(640, 360, 80 + (self.at % 50) as u8))
    }
}

fn walker() -> Box<dyn Detect> {
    let mut x = 200.0;
    Box::new(Fake(move |_: &Image| {
        x += 1.0;
        Ok((vec![[x, 150.0, x + 20.0, 220.0]], vec![]))
    }))
}

fn look(size: P, detect: Box<dyn Detect>) -> Analyzer {
    Analyzer::new(detect, None, h(), true, size, 30.0, 10.0, Box::new(|_, _| {}))
}

#[test]
fn parts_are_kept_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.mp4");
    let (g, mut f) = Growing::create(&path).unwrap();
    g.push(0, b"ab").unwrap();
    g.push(0, b"ab").unwrap(); // 通信のやり直し
    assert!(g.push(2, b"ef").is_err());
    g.push(1, b"cd").unwrap();
    assert!(f.seek(SeekFrom::End(0)).is_err()); // まだ長さは分からない
    let mut three = [0; 3];
    assert_eq!((f.read(&mut three).unwrap(), &three), (3, b"abc"));
    g.finish();
    let mut rest = vec![];
    f.read_to_end(&mut rest).unwrap();
    assert_eq!(rest, b"d");
    assert_eq!(std::fs::read(path).unwrap(), b"abcd");
    assert_eq!(f.seek(SeekFrom::End(0)).unwrap(), 4);
    assert!(g.push(2, b"ef").is_err());
}

#[test]
fn reader_waits_for_more() {
    let dir = tempfile::tempdir().unwrap();
    let (g, mut f) = Growing::create(&dir.path().join("out.mp4")).unwrap();
    let t = std::thread::spawn(move || {
        let mut four = [0; 4];
        f.read_exact(&mut four).unwrap();
        four
    });
    g.push(0, b"ab").unwrap();
    std::thread::sleep(Duration::from_millis(100));
    assert!(!t.is_finished());
    g.push(1, b"cd").unwrap();
    assert_eq!(&t.join().unwrap(), b"abcd");
}

#[test]
fn follow_a_recording() {
    let dir = tempfile::tempdir().unwrap();
    let (g, _f) = Growing::create(&dir.path().join("out.mp4")).unwrap();
    let got = Mutex::new(vec![]);
    let watch = |size| Watch { h: h(), half: true, size, detect: walker(), reader: None };
    follow(&g, Box::new(Blank { at: 0, count: 120 }), watch((640.0, 360.0)), |r| got.lock().unwrap().push(r)).unwrap();
    let (result, found, until) = got.lock().unwrap().pop().unwrap();
    assert!((until - 4.0).abs() < 0.1);
    assert_eq!(result.tracks.len(), 1);
    assert!(result.tracks[0].seconds > 3.0);
    assert!(found.stats.is_some());
    let e = follow(&g, Box::new(Blank { at: 0, count: 1 }), watch((360.0, 640.0)), |_| {}).unwrap_err();
    assert!(e.to_string().contains("大きさ"));
}

#[test]
fn slow_detection_keeps_the_order() {
    let mut a = look((640.0, 360.0), Box::new(Fake(|f: &Image| {
        let n = f.data[0];
        std::thread::sleep(Duration::from_millis(if n % 2 > 0 { 20 } else { 0 }));
        Ok((vec![[200.0 + n as f64, 150.0, 220.0 + n as f64, 220.0]], vec![]))
    })));
    for i in 0..30u8 {
        a.add(i as f64 / 30.0, || Ok(Some(plain(640, 360, i)))).unwrap();
    }
    a.finish().unwrap();
    let got: Vec<(f64, f64)> = a.so_far().snapshot().unwrap().frames.iter().map(|f| ((f.t * 30.0).round(), f.people[0].place[0] - 200.0)).collect();
    assert_eq!(got, (0..10).map(|i| (i as f64 * 3.0, i as f64 * 3.0)).collect::<Vec<_>>());
}

#[test]
fn large_frames_are_reduced_and_boxes_put_back() {
    let sizes = Arc::new(Mutex::new(vec![]));
    let seen = sizes.clone();
    let mut a = look((3840.0, 2160.0), Box::new(Fake(move |f: &Image| {
        seen.lock().unwrap().push((f.width, f.height));
        Ok((vec![[200.0, 150.0, 220.0, 220.0]], vec![[10.0, 20.0, 30.0, 40.0, 0.5]]))
    })));
    a.add(0.0, || Ok(Some(plain(3840, 2160, 0)))).unwrap();
    a.finish().unwrap();
    let s = a.so_far().snapshot().unwrap();
    assert_eq!(*sizes.lock().unwrap(), [(1920, 1080)]);
    assert_eq!(s.frames[0].people[0].place, [400.0, 300.0, 440.0, 440.0]);
    assert_eq!(s.balls[0].1, [[20.0, 40.0, 60.0, 80.0, 0.5]]);
}

#[test]
fn failed_detection_is_reported() {
    let mut a = look((640.0, 360.0), Box::new(Fake(|_: &Image| bail!("壊れています"))));
    a.add(0.0, || Ok(Some(plain(640, 360, 0)))).unwrap();
    assert!(a.finish().unwrap_err().to_string().contains("壊れています"));
}
