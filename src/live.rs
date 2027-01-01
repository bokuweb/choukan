//! 撮影しながらの解析。
//!
//! ブラウザーから少しずつ届く録画をファイルに書き足し、書きかけのファイルを先頭から読んで解析する。
//! 集計は軌跡のつなぎ直しからやり直すので時間がかかる。映像を読む処理を待たせないよう、別のスレッドで行う。
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};

use crate::analyze::{Analyzer, Detect, Numbers, SoFar};
use crate::compile::{Compiled, compile};
use crate::derive::{Derived, derive};
use crate::geometry::M3;
use crate::num::P;
use crate::stitch::keep_teams;
use crate::track::{Analysed, Track};
use crate::video::Video;

const SILENT: Duration = Duration::from_secs(120); // これだけ録画が届かなければ、撮影は終わったとみなす
const PAUSE: Duration = Duration::from_secs(2); // 集計と集計の間隔
/// 遅れが何秒未満なら、人とボールを毎秒何回探すか。録画は1秒ごとに届くので、2秒ほどは必ず遅れる
const RATES: [(f64, f64); 4] = [(3.0, 10.0), (5.0, 5.0), (9.0, 1.0 / 0.34), (f64::INFINITY, 2.0)];

struct Grown {
    writer: File,
    size: u64,
    parts: usize,
    ended: bool,
    begun: Option<Instant>,
}

/// 書き足されていくファイル
#[derive(Clone)]
pub struct Growing(Arc<(Mutex<Grown>, Condvar)>);

/// 書き足されていくファイルを読む側。続きが届くまで待つ
pub struct Follower {
    source: Growing,
    file: File,
    at: u64,
}

impl Growing {
    pub fn create(path: &Path) -> Result<(Growing, Follower)> {
        let writer = File::create(path)?;
        let source = Growing(Arc::new((Mutex::new(Grown { writer, size: 0, parts: 0, ended: false, begun: None }), Condvar::new())));
        Ok((source.clone(), Follower { source, file: File::open(path)?, at: 0 }))
    }

    fn lock(&self) -> MutexGuard<'_, Grown> {
        self.0.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// n番目の断片を書き足す。通信のやり直しで同じものが届いたら捨てる。
    pub fn push(&self, n: usize, data: &[u8]) -> Result<()> {
        let mut g = self.lock();
        if g.ended {
            bail!("撮影は終わっています");
        }
        if n > g.parts {
            bail!("録画の途中が抜けています");
        }
        if n == g.parts {
            g.writer.write_all(data)?;
            g.begun.get_or_insert_with(Instant::now);
            g.size += data.len() as u64;
            g.parts += 1;
            self.0.1.notify_all();
        }
        Ok(())
    }

    pub fn finish(&self) {
        self.lock().ended = true;
        self.0.1.notify_all();
    }

    /// 最初の断片が届いてからの秒数
    fn elapsed(&self) -> f64 {
        self.lock().begun.map_or(0.0, |b| b.elapsed().as_secs_f64())
    }
}

impl Read for Follower {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let want = self.at + out.len() as u64;
        let (mut g, late) = self.source.0.1.wait_timeout_while(self.source.lock(), SILENT, |g| !g.ended && g.size < want).unwrap_or_else(|e| e.into_inner());
        if late.timed_out() {
            g.ended = true;
        }
        drop(g);
        self.file.seek(SeekFrom::Start(self.at))?;
        let n = self.file.read(out)?;
        self.at += n as u64;
        Ok(n)
    }
}

impl Seek for Follower {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let (from, by) = match to {
            SeekFrom::Start(n) => (n, 0),
            SeekFrom::Current(n) => (self.at, n),
            SeekFrom::End(n) => {
                let g = self.source.lock();
                if !g.ended {
                    return Err(io::Error::new(io::ErrorKind::Unsupported, "全体の長さはまだ分かりません"));
                }
                (g.size, n)
            }
        };
        self.at = from.checked_add_signed(by).ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.at)
    }
}

/// 1回分の集計: 結果と、そこから求めたスタッツなど、読んだ秒数
pub type Report = (Compiled, Derived, f64);

fn report(so_far: &SoFar, half: bool, before: &[Track]) -> Result<Report> {
    let s = so_far.snapshot()?;
    let mut result = compile(&s);
    keep_teams(&mut result.tracks, before);
    let found = derive(&Analysed { tracks: result.tracks.clone(), flights: result.flights.clone(), ball: result.ball.clone(), ..Default::default() }, half);
    Ok((result, found, s.duration))
}

/// 解析するもの
pub struct Watch {
    pub h: M3,
    pub half: bool,
    /// 位置合わせをしたときの映像の大きさ
    pub size: P,
    pub detect: Box<dyn Detect>,
    pub reader: Option<Box<dyn Numbers>>,
}

/// 映像を読み終わるまで解析し、集計ができるたびに publish を呼ぶ。
pub fn follow(source: &Growing, mut video: Box<dyn Video>, watch: Watch, publish: impl Fn(Report) + Send + Sync) -> Result<()> {
    let (got, half) = (video.size(), watch.half);
    if got != watch.size {
        bail!("位置合わせのときと映像の大きさが違います（{}x{}）。端末の向きを変えずに撮ってください", got.0, got.1);
    }
    let mut look = Analyzer::new(watch.detect, watch.reader, watch.h, half, got, video.fps(), 10.0, Box::new(|_, _| {}));
    let (so_far, publish) = (look.so_far(), &publish);
    let (done, wait) = channel::<()>();
    let before = std::thread::scope(|s| -> Result<Vec<Track>> {
        let view = so_far.clone();
        let side = s.spawn(move || -> Result<Vec<Track>> {
            let mut before = vec![];
            while wait.recv_timeout(PAUSE) == Err(RecvTimeoutError::Timeout) {
                if !view.is_empty() {
                    let r = report(&view, half, &before)?;
                    before = r.0.tracks.clone();
                    publish(r);
                }
            }
            Ok(before)
        });
        let read = (|| -> Result<()> {
            while !side.is_finished() && let Some(t) = video.grab()? {
                let late = source.elapsed() - t;
                look.pace(RATES.iter().find(|r| late < r.0).map_or(2.0, |r| r.1));
                look.add(t, || video.frame().map(Some))?;
            }
            Ok(())
        })();
        drop(done);
        let before = side.join().map_err(|_| anyhow!("集計が途中で止まりました"))?;
        read?;
        before
    })?;
    look.finish()?;
    publish(report(&so_far, half, &before)?);
    Ok(())
}
