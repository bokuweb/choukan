//! FFmpegで映像を先頭から順に読む。
use std::ffi::{CString, c_int, c_void};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::ptr::{null, null_mut};

use anyhow::{Context, Result, anyhow, bail};
use ffmpeg::*;

pub trait Source: Read + Seek + Send {}
impl<T: Read + Seek + Send> Source for T {}

const CHUNK: usize = 1 << 12; // バイト。撮影中のファイルから一度に読む量

pub(crate) fn check(code: c_int, doing: &str) -> Result<c_int> {
    if code >= 0 {
        return Ok(code);
    }
    let mut text = [0 as std::ffi::c_char; 128];
    let why = unsafe {
        av_strerror(code, text.as_mut_ptr(), text.len());
        std::ffi::CStr::from_ptr(text.as_ptr()).to_string_lossy()
    };
    Err(anyhow!("{doing}: {why}"))
}

/// Rust側の読み口をFFmpegに渡すための入れ物
struct Feed {
    source: Box<dyn Source>,
    io: *mut AVIOContext,
}

unsafe extern "C" fn feed_read(feed: *mut c_void, to: *mut u8, size: c_int) -> c_int {
    let (feed, to) = unsafe { (&mut *(feed as *mut Feed), std::slice::from_raw_parts_mut(to, size as usize)) };
    loop {
        return match feed.source.read(to) {
            Ok(0) => AVERROR_EOF,
            Ok(n) => n as c_int,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => AVERROR(EIO),
        };
    }
}

unsafe extern "C" fn feed_seek(feed: *mut c_void, offset: i64, whence: c_int) -> i64 {
    let source = unsafe { &mut (*(feed as *mut Feed)).source };
    let moved = match whence & !(AVSEEK_FORCE as c_int) {
        w if w == AVSEEK_SIZE as c_int => source.stream_position().and_then(|at| {
            // 撮影中は全体の長さが分からず、ここで失敗する
            let size = source.seek(SeekFrom::End(0))?;
            source.seek(SeekFrom::Start(at))?;
            Ok(size)
        }),
        0 => source.seek(SeekFrom::Start(offset.max(0) as u64)),
        1 => source.seek(SeekFrom::Current(offset)),
        2 => source.seek(SeekFrom::End(offset)),
        _ => return -1,
    };
    moved.map_or(-1, |at| at as i64)
}

/// 映像1本。grab で1コマずつ進み、要るコマだけ frame で画像にする。
pub struct Video {
    file: *mut AVFormatContext,
    feed: Option<Box<Feed>>,
    stream: *mut AVStream,
    decoder: *mut AVCodecContext,
    packet: *mut AVPacket,
    now: *mut AVFrame,
    sws: *mut SwsContext,  // OpenCVと同じ変換
    fine: *mut SwsContext, // PyAVと同じ変換
    ended: bool,
    turn: u8, // 左回りに90度を何回か。端末を縦や逆さにして撮った映像で使う
}

// 中のポインターはすべてこの構造体だけが持ち、FFmpegは同時に触られなければどのスレッドからでもよい
unsafe impl Send for Video {}

impl Video {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let name = CString::new(path.to_str().context("ファイル名を読めません")?)?;
        Self::start(Some(&name), None).with_context(|| format!("{} を読めません", path.display()))
    }

    /// 書き足されている途中のものも読める。
    pub fn stream(source: Box<dyn Source>) -> Result<Self> {
        Self::start(None, Some(source)).context("録画を読めませんでした")
    }

    fn start(name: Option<&CString>, source: Option<Box<dyn Source>>) -> Result<Self> {
        let mut v = Self {
            file: null_mut(),
            feed: None,
            stream: null_mut(),
            decoder: null_mut(),
            packet: null_mut(),
            now: null_mut(),
            sws: null_mut(),
            fine: null_mut(),
            ended: false,
            turn: 0,
        };
        unsafe {
            av_log_set_level(AV_LOG_FATAL as c_int);
            v.file = avformat_alloc_context();
            if let Some(source) = source {
                let mut feed = Box::new(Feed { source, io: null_mut() });
                let buffer = av_malloc(CHUNK as _) as *mut u8;
                feed.io = avio_alloc_context(buffer, CHUNK as c_int, 0, &mut *feed as *mut Feed as *mut c_void, Some(feed_read), None, Some(feed_seek));
                (*v.file).pb = feed.io;
                // 何もしないと、MP4では目次を作るためにファイルの終わりまで読もうとし、撮影が終わるまで始まらない
                (*v.file).flags |= (AVFMT_FLAG_IGNIDX | AVFMT_FLAG_CUSTOM_IO) as c_int;
                v.feed = Some(feed);
            }
            // 失敗すると file は解放され、空になる
            check(avformat_open_input(&mut v.file, name.map_or(null(), |n| n.as_ptr()), null(), null_mut()), "開けません")?;
            check(avformat_find_stream_info(v.file, null_mut()), "形式が分かりません")?;
            let mut codec = null();
            let n = check(av_find_best_stream(v.file, AVMediaType::AVMEDIA_TYPE_VIDEO, -1, -1, &mut codec, 0), "映像がありません")?;
            v.stream = *(*v.file).streams.add(n as usize);
            for i in 0..(*v.file).nb_streams as usize {
                if i != n as usize {
                    (**(*v.file).streams.add(i)).discard = AVDiscard::AVDISCARD_ALL; // 音などは読み飛ばす
                }
            }
            let about = (*v.stream).codecpar;
            v.decoder = avcodec_alloc_context3(codec);
            check(avcodec_parameters_to_context(v.decoder, about), "形式が分かりません")?;
            (*v.decoder).pkt_timebase = (*v.stream).time_base;
            (*v.decoder).thread_count = 0;
            (*v.decoder).thread_type = (FF_THREAD_FRAME | FF_THREAD_SLICE) as c_int;
            check(avcodec_open2(v.decoder, codec, null_mut()), "読める形式ではありません")?;
            let side = av_packet_side_data_get((*about).coded_side_data, (*about).nb_coded_side_data, AVPacketSideDataType::AV_PKT_DATA_DISPLAYMATRIX);
            if !side.is_null() {
                let angle = av_display_rotation_get((*side).data as *const i32);
                if angle.is_finite() {
                    v.turn = ((angle / 90.0).round() as i32).rem_euclid(4) as u8;
                }
            }
            (v.packet, v.now) = (av_packet_alloc(), av_frame_alloc());
            if (*about).width <= 0 || (*about).height <= 0 {
                bail!("映像の大きさが分かりません");
            }
        }
        Ok(v)
    }

    /// 向きを直す前の幅と高さ
    pub(crate) fn stored(&self) -> (usize, usize) {
        unsafe { ((*(*self.stream).codecpar).width as usize, (*(*self.stream).codecpar).height as usize) }
    }

    /// 向きを直した後の幅と高さ
    pub fn size(&self) -> (usize, usize) {
        let (w, h) = self.stored();
        if self.turn % 2 == 1 { (h, w) } else { (w, h) }
    }

    /// ブラウザーの録画には、コマ数ではなく時刻の刻み(1000など)が書かれていることがある。
    pub fn fps(&self) -> f64 {
        let rate = unsafe { (*self.stream).avg_frame_rate };
        let fps = rate.num as f64 / rate.den as f64;
        if (1.0..=240.0).contains(&fps) { fps } else { 30.0 }
    }

    /// 全体のコマ数。撮影中や、ブラウザーの録画では分からない。
    pub fn total(&self) -> Option<usize> {
        let (count, length) = unsafe { ((*self.stream).nb_frames, (*self.file).duration) };
        if count > 0 {
            return Some(count as usize);
        }
        (length > 0).then(|| (length as f64 / AV_TIME_BASE as f64 * self.fps() + 0.5) as usize)
    }

    /// 次のコマへ進み、映像の始まりからの秒を返す。終わりなら None。画像はまだ作らない。
    pub fn grab(&mut self) -> Result<Option<f64>> {
        unsafe {
            loop {
                match avcodec_receive_frame(self.decoder, self.now) {
                    0 => return Ok(Some(self.time())),
                    AVERROR_EOF => return Ok(None),
                    e if e == AVERROR(EAGAIN) => {}
                    AVERROR_INVALIDDATA => continue, // 壊れたコマは飛ばす
                    e => return Err(check(e, "映像を読めません").unwrap_err()),
                }
                if self.ended {
                    return Ok(None);
                }
                match av_read_frame(self.file, self.packet) {
                    e if e == AVERROR(EAGAIN) => continue,
                    e if e < 0 => {
                        self.ended = true; // 途中で切れたファイルも、読めた所までは使う
                        avcodec_send_packet(self.decoder, null());
                        continue;
                    }
                    _ => {}
                }
                if (*self.packet).stream_index == (*self.stream).index {
                    let sent = avcodec_send_packet(self.decoder, self.packet);
                    av_packet_unref(self.packet);
                    if sent != AVERROR_INVALIDDATA {
                        check(sent, "映像を読めません")?;
                    }
                } else {
                    av_packet_unref(self.packet);
                }
            }
        }
    }

    fn time(&self) -> f64 {
        unsafe {
            let at = (*self.now).best_effort_timestamp;
            if at == AV_NOPTS_VALUE { 0.0 } else { (at - self.first()) as f64 * self.tick() }
        }
    }

    fn first(&self) -> i64 {
        let first = unsafe { (*self.stream).start_time };
        if first == AV_NOPTS_VALUE { 0 } else { first }
    }

    fn tick(&self) -> f64 {
        let base = unsafe { (*self.stream).time_base };
        base.num as f64 / base.den as f64
    }

    /// t秒より前の、そこから読み始められる所まで戻る。
    pub(crate) fn seek(&mut self, t: f64) -> Result<()> {
        unsafe {
            let at = self.first() + (t / self.tick()).max(0.0) as i64;
            check(av_seek_frame(self.file, (*self.stream).index, at, AVSEEK_FLAG_BACKWARD as c_int), "場面へ移れません")?;
            avcodec_flush_buffers(self.decoder);
        }
        self.ended = false;
        Ok(())
    }

    /// 今のコマの画像
    pub fn frame(&mut self) -> Result<Vec<u8>> {
        let (w, h) = self.stored();
        self.picture(w, h)
    }

    /// 今のコマを、向きを直す前で w x h の大きさにし、向きを直して返す。
    pub(crate) fn picture(&mut self, w: usize, h: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; w * h * 3];
        unsafe {
            let now = &*self.now;
            if now.data[0].is_null() {
                bail!("先に grab でコマへ進んでください");
            }
            let from: AVPixelFormat = std::mem::transmute(now.format);
            let small = (w, h) != self.stored();
            let deep = (*av_pix_fmt_desc_get(from)).comp[0].depth > 8;
            // Python版は、10ビットの映像と縮めた画像をPyAVで、ほかをOpenCVで作っていた。それぞれの既定に合わせる
            if deep || small {
                self.convert(w, h, &mut out)?;
            } else {
                self.sws = sws_getCachedContext(self.sws, now.width, now.height, from, w as c_int, h as c_int, AVPixelFormat::AV_PIX_FMT_BGR24, SwsFlags::SWS_BICUBIC as c_int, null_mut(), null_mut(), null());
                if self.sws.is_null() {
                    bail!("色を変換できない形式です");
                }
                let (planes, strides) = ([out.as_mut_ptr(), null_mut(), null_mut(), null_mut()], [w as c_int * 3, 0, 0, 0]);
                check(sws_scale(self.sws, now.data.as_ptr() as *const *const u8, now.linesize.as_ptr(), 0, now.height, planes.as_ptr(), strides.as_ptr()), "色を変換できません")?;
            }
        }
        Ok(turned(out, w, h, self.turn))
    }

    /// 映像に書かれた色の決まり(HDRなど)と、色の画素の位置を考えに入れて変換する。明るさの幅は縮めない。
    fn convert(&mut self, w: usize, h: usize, out: &mut [u8]) -> Result<()> {
        unsafe {
            if self.fine.is_null() {
                self.fine = sws_alloc_context();
                (*self.fine).flags = SwsFlags::SWS_BILINEAR as _;
                (*self.fine).threads = 0; // 空いているだけ使う
            }
            let to = av_frame_alloc();
            ((*to).width, (*to).height, (*to).format) = (w as c_int, h as c_int, AVPixelFormat::AV_PIX_FMT_BGR24 as c_int);
            ((*to).color_primaries, (*to).color_trc) = ((*self.now).color_primaries, (*self.now).color_trc); // 違うと、HDRを普通の明るさに直してしまう
            let done = check(av_frame_get_buffer(to, 0), "メモリーが足りません").and_then(|_| check(sws_scale_frame(self.fine, to, self.now), "色を変換できません"));
            if done.is_ok() {
                for (y, line) in out.chunks_exact_mut(w * 3).enumerate() {
                    line.copy_from_slice(std::slice::from_raw_parts((*to).data[0].add(y * (*to).linesize[0] as usize), w * 3));
                }
            }
            av_frame_free(&mut { to });
            done.map(|_| ())
        }
    }

    /// 向きを直した後の大きさにするとき、縦と横が入れ替わるか
    pub(crate) fn sideways(&self) -> bool {
        self.turn % 2 == 1
    }
}

impl Drop for Video {
    fn drop(&mut self) {
        unsafe {
            sws_freeContext(self.sws);
            sws_freeContext(self.fine);
            av_frame_free(&mut self.now);
            av_packet_free(&mut self.packet);
            avcodec_free_context(&mut self.decoder);
            avformat_close_input(&mut self.file);
            if let Some(feed) = &mut self.feed {
                av_freep(&mut (*feed.io).buffer as *mut *mut u8 as *mut c_void);
                avio_context_free(&mut feed.io);
            }
        }
    }
}

/// 左回りに90度を turn 回
fn turned(image: Vec<u8>, w: usize, h: usize, turn: u8) -> Vec<u8> {
    if turn == 0 {
        return image;
    }
    let (across, down) = if turn % 2 == 1 { (h, w) } else { (w, h) };
    let mut out = vec![0; image.len()];
    for (n, to) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (x, y) = (n % across, n / across);
        let (sx, sy) = match turn {
            1 => (w - 1 - y, x),
            2 => (w - 1 - x, h - 1 - y),
            _ => (y, h - 1 - x),
        };
        debug_assert!(y < down);
        to.copy_from_slice(&image[(sy * w + sx) * 3..][..3]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_to_the_left() {
        let image: Vec<u8> = (0..6).flat_map(|v| [v; 3]).collect(); // 0 1 2 / 3 4 5
        let first = |v: Vec<u8>| v.chunks(3).map(|p| p[0]).collect::<Vec<_>>();
        assert_eq!(first(turned(image.clone(), 3, 2, 1)), [2, 5, 1, 4, 0, 3]);
        assert_eq!(first(turned(image.clone(), 3, 2, 2)), [5, 4, 3, 2, 1, 0]);
        assert_eq!(first(turned(image, 3, 2, 3)), [3, 0, 4, 1, 5, 2]);
    }

    /// 撮影中のファイルのまね。全体の長さは分からず、どこまで読まれたかを残す。
    struct Growing(std::fs::File, std::sync::Arc<std::sync::atomic::AtomicU64>);

    impl Read for Growing {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.read(to)?;
            self.1.fetch_max(self.0.stream_position()?, std::sync::atomic::Ordering::Relaxed);
            Ok(n)
        }
    }

    impl Seek for Growing {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            if matches!(to, SeekFrom::End(_)) {
                return Err(std::io::Error::other("まだ分からない"));
            }
            self.0.seek(to)
        }
    }

    #[test]
    fn refuses_what_is_not_a_video() {
        assert!(Video::open("/no/such/file.mp4").is_err());
        assert!(Video::stream(Box::new(std::io::Cursor::new(vec![7u8; 5000]))).is_err());
    }

    /// Python版で読んだ画素と時刻(samples/ref)と比べる。手元の映像が要るので、ふだんは動かさない。
    #[test]
    #[ignore]
    fn agrees_with_python() {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../samples/ref");
        let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{folder}/video.json")).unwrap()).unwrap();
        let mut wrong = vec![];
        for case in cases.as_array().unwrap() {
            let (name, path) = (case["name"].as_str().unwrap(), case["path"].as_str().unwrap());
            let mut video = if name.starts_with("live_") { Video::stream(Box::new(Growing(std::fs::File::open(path).unwrap(), Default::default()))).unwrap() } else { Video::open(path).unwrap() };
            let times: Vec<f64> = case["times"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()).collect();
            let first = if name == "late10.mkv" { times[0] } else { 0.0 }; // Python版は、始まりが0でない10ビットの映像だけ、始まりを引いていなかった
            let (mut late, mut count, mut note) = (0f64, 0, String::new());
            while count < times.len() {
                let Some(t) = video.grab().unwrap() else { break };
                late = late.max((t - times[count] + first).abs());
                if case["raw"].as_array().unwrap().iter().any(|i| i.as_u64() == Some(count as u64)) {
                    let (got, want) = (video.frame().unwrap(), std::fs::read(format!("{folder}/{name}.{count}.raw")).unwrap());
                    assert_eq!(got.len(), want.len(), "{name}");
                    let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    let most = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
                    note += &format!(" [{count}] 違い{:.2}% 最大{most}", 100.0 * off as f64 / got.len() as f64);
                    if most > 0 {
                        wrong.push(format!("{name} {count}コマ目の画素"));
                    }
                }
                count += 1;
            }
            let (w, h) = video.size();
            let same = (w as u64, h as u64) == (case["w"].as_u64().unwrap(), case["h"].as_u64().unwrap())
                && (video.fps() - case["fps"].as_f64().unwrap()).abs() < 1e-6
                && video.total().map(|n| n as u64) == case["total"].as_u64();
            println!("{name} {w}x{h} {:.3} {:?} {count}/{}コマ 時刻の差{late:.5}{note}", video.fps(), video.total(), times.len());
            if !same || count != times.len() || late > 1e-6 {
                wrong.push(format!("{name} 大きさ・時刻・コマ数"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// 1秒ごとに届く録画を、終わりまで待たずに読み始められるか。
    #[test]
    #[ignore]
    fn starts_before_the_recording_ends() {
        for name in ["long.webm", "long_frag.mp4"] {
            let path = format!(concat!(env!("CARGO_MANIFEST_DIR"), "/../samples/ref/{}"), name);
            let (file, read) = (std::fs::File::open(path).unwrap(), std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)));
            let size = file.metadata().unwrap().len();
            let mut video = Video::stream(Box::new(Growing(file, read.clone()))).unwrap();
            let mut count = 0;
            while let Some(t) = video.grab().unwrap() {
                count += 1;
                let share = read.load(std::sync::atomic::Ordering::Relaxed) as f64 / size as f64;
                if count % 150 == 1 {
                    println!("{name} {t:.1}秒のコマまでに読んだ割合 {share:.3}");
                }
                assert!(t > 10.0 || share < 0.9, "{name}: {t}秒で{share}");
            }
            assert_eq!(count, 600);
        }
    }

    /// 速さの目安。環境変数 VIDEO の映像の、先頭300コマを読む。
    #[test]
    #[ignore]
    fn speed() {
        let Ok(path) = std::env::var("VIDEO") else { return };
        for pictures in [false, true] {
            let mut video = Video::open(&path).unwrap();
            let (begun, mut n) = (std::time::Instant::now(), 0);
            while n < 300 && video.grab().unwrap().is_some() {
                n += 1;
                if pictures {
                    video.frame().unwrap();
                }
            }
            println!("画像{} 毎秒{:.0}コマ", if pictures { "あり" } else { "なし" }, n as f64 / begun.elapsed().as_secs_f64());
        }
    }
}
