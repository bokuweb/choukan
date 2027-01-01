//! 選んだ場面だけをつないだ動画を作る。音は入れない。
use std::ffi::{CString, c_int};
use std::path::Path;
use std::ptr::{null, null_mut};

use anyhow::{Context, Result, bail};
use ffmpeg::*;
use openh264::{OpenH264API, encoder::{Encoder, EncoderConfig, FrameRate, IntraFramePeriod, QpRange, RateControlMode}, formats::YUVSlices};

use crate::video::{Video, check};

const WIDE: f64 = 1280.0; // px。送りやすい大きさに縮める
const RATE: i32 = 30; // 毎秒のコマ数

/// clips [(始まり, 終わり)] を順につなぎ、H.264のMP4にして、その長さ(秒)を返す。映っている場面が1つもなければ失敗する。
pub fn cut(path: impl AsRef<Path>, clips: &[(f64, f64)], out: impl AsRef<Path>) -> Result<f64> {
    let mut video = Video::open(path)?;
    let step = 1.0 / RATE as f64;
    let (w, h) = video.stored();
    let scale = (WIDE / video.size().0 as f64).min(1.0);
    let even = |n: usize| ((n as f64 * scale / 2.0).round_ties_even() as usize * 2).max(16);
    let (w, h) = (even(w), even(h));
    let size = if video.sideways() { (h, w) } else { (w, h) };
    let mut film: Option<Film> = None;
    for &(start, end) in clips {
        if video.seek(start).is_err() {
            continue; // 映像より後ろの場面
        }
        let mut due = start;
        while let Some(t) = video.grab()? {
            if t >= end {
                break;
            }
            // 60コマ/秒などの映像は間引く
            if t < start - 0.5 * step || t < due - 0.5 * step {
                continue;
            }
            let image = video.picture(w, h)?;
            let film = match &mut film {
                Some(film) => film,
                None => film.insert(Film::new(out.as_ref(), size)?),
            };
            film.paint(&image)?;
            // コマが抜けた映像でも、時間の流れは変えない
            while due <= t + 0.5 * step {
                film.add()?;
                due += step;
            }
        }
    }
    film.context("選んだ場面が映像にありません")?.finish()
}

/// 書き出し中の動画
struct Film {
    file: *mut AVFormatContext,
    encoder: Encoder,
    sws: *mut SwsContext,
    size: (usize, usize),
    yuv: Vec<u8>,
    count: i64,
}

impl Film {
    fn new(path: &Path, size: (usize, usize)) -> Result<Self> {
        let config = EncoderConfig::new()
            .max_frame_rate(FrameRate::from_hz(RATE as f32))
            .rate_control_mode(RateControlMode::Off)
            .qp(QpRange::new(24, 24))
            .skip_frames(false)
            .intra_frame_period(IntraFramePeriod::from_num_frames(RATE as u32 * 2));
        let encoder = Encoder::with_api_config(OpenH264API::from_source(), config)?;
        let name = CString::new(path.to_str().context("ファイル名を読めません")?)?;
        let mut film = Self { file: null_mut(), encoder, sws: null_mut(), size, yuv: vec![0; size.0 * size.1 * 3 / 2], count: 0 };
        unsafe {
            check(avformat_alloc_output_context2(&mut film.file, null(), c"mp4".as_ptr(), name.as_ptr()), "動画を作れません")?;
            check(avio_open(&mut (*film.file).pb, name.as_ptr(), AVIO_FLAG_WRITE as c_int), "動画を書けません")?;
        }
        Ok(film)
    }

    /// 次から足すコマの絵を決める。
    fn paint(&mut self, image: &[u8]) -> Result<()> {
        let (w, h) = self.size;
        let (wide, tall) = (w as c_int, h as c_int);
        unsafe {
            self.sws = sws_getCachedContext(self.sws, wide, tall, AVPixelFormat::AV_PIX_FMT_BGR24, wide, tall, AVPixelFormat::AV_PIX_FMT_YUV420P, SwsFlags::SWS_BILINEAR as c_int, null_mut(), null_mut(), null());
            if self.sws.is_null() {
                bail!("色を変換できません");
            }
            let y = self.yuv.as_mut_ptr();
            let to = [y, y.add(w * h), y.add(w * h * 5 / 4), null_mut()];
            check(sws_scale(self.sws, [image.as_ptr(), null(), null(), null()].as_ptr(), [wide * 3, 0, 0, 0].as_ptr(), 0, tall, to.as_ptr(), [wide, wide / 2, wide / 2, 0].as_ptr()), "色を変換できません")?;
        }
        Ok(())
    }

    fn add(&mut self) -> Result<()> {
        let (w, h) = self.size;
        let (y, color) = self.yuv.split_at(w * h);
        let (u, v) = color.split_at(w * h / 4);
        let coded = self.encoder.encode(&YUVSlices::new((y, u, v), (w, h), (w, w / 2, w / 2)))?;
        let key = matches!(coded.frame_type(), openh264::encoder::FrameType::IDR);
        let mut data = coded.to_vec();
        if self.count == 0 {
            self.begin(&data)?;
        }
        unsafe {
            let mut packet = av_packet_alloc();
            (*packet).data = data.as_mut_ptr();
            (*packet).size = data.len() as c_int;
            (*packet).flags = if key { AV_PKT_FLAG_KEY as c_int } else { 0 };
            ((*packet).pts, (*packet).dts, (*packet).duration) = (self.count, self.count, 1);
            av_packet_rescale_ts(packet, AVRational { num: 1, den: RATE }, (**(*self.file).streams).time_base);
            let done = av_write_frame(self.file, packet);
            av_packet_free(&mut packet);
            check(done, "動画を書けません")?;
        }
        self.count += 1;
        Ok(())
    }

    /// 最初のコマに付いてくる設定(SPSとPPS)を使って、ファイルの頭を書く。
    fn begin(&mut self, first: &[u8]) -> Result<()> {
        let head = settings(first);
        unsafe {
            let stream = avformat_new_stream(self.file, null());
            (*stream).time_base = AVRational { num: 1, den: RATE };
            (*stream).avg_frame_rate = AVRational { num: RATE, den: 1 };
            let about = (*stream).codecpar;
            (*about).codec_type = AVMediaType::AVMEDIA_TYPE_VIDEO;
            (*about).codec_id = AVCodecID::AV_CODEC_ID_H264;
            (*about).format = AVPixelFormat::AV_PIX_FMT_YUV420P as c_int;
            ((*about).width, (*about).height) = (self.size.0 as c_int, self.size.1 as c_int);
            (*about).extradata = av_mallocz((head.len() + AV_INPUT_BUFFER_PADDING_SIZE as usize) as _) as *mut u8;
            std::ptr::copy_nonoverlapping(head.as_ptr(), (*about).extradata, head.len());
            (*about).extradata_size = head.len() as c_int;
            let mut options = null_mut();
            av_dict_set(&mut options, c"movflags".as_ptr(), c"faststart".as_ptr(), 0); // 読み終わる前から再生できるようにする
            let done = avformat_write_header(self.file, &mut options);
            av_dict_free(&mut options);
            check(done, "動画を書けません")?;
        }
        Ok(())
    }

    fn finish(self) -> Result<f64> {
        unsafe { check(av_write_trailer(self.file), "動画を書けません")? };
        Ok(self.count as f64 / RATE as f64)
    }
}

impl Drop for Film {
    fn drop(&mut self) {
        unsafe {
            sws_freeContext(self.sws);
            if !self.file.is_null() {
                avio_closep(&mut (*self.file).pb);
                avformat_free_context(self.file);
            }
        }
    }
}

/// 開始の印(0 0 1)で区切られた並びから、SPSとPPSだけを印ごと取り出す。
fn settings(data: &[u8]) -> Vec<u8> {
    let starts: Vec<usize> = (0..data.len().saturating_sub(3)).filter(|&i| data[i..i + 3] == [0, 0, 1]).collect();
    let mut out = vec![];
    for (n, &at) in starts.iter().enumerate() {
        let end = starts.get(n + 1).map_or(data.len(), |&next| if data[next - 1] == 0 { next - 1 } else { next });
        if matches!(data[at + 3] & 31, 7 | 8) {
            out.extend([0, 0, 0, 1]);
            out.extend(&data[at + 3..end]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1秒ごとに明るくなる、毎秒30コマの10秒の映像
    fn footage(path: &Path) {
        let mut film = Film::new(path, (320, 180)).unwrap();
        for i in 0..300 {
            film.paint(&vec![20 * (i / 30) as u8; 320 * 180 * 3]).unwrap();
            film.add().unwrap();
        }
        assert_eq!(film.finish().unwrap(), 10.0);
    }

    #[test]
    fn joins_only_the_chosen_scenes() {
        let folder = std::env::temp_dir().join(format!("choukan-reel-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (src, out) = (folder.join("in.mp4"), folder.join("out.mp4"));
        footage(&src);
        assert!((cut(&src, &[(2.0, 3.0), (7.0, 9.0)], &out).unwrap() - 3.0).abs() <= 0.1);
        let mut video = Video::open(&out).unwrap();
        assert_eq!((video.size(), video.fps()), ((320, 180), 30.0));
        let (mut light, mut times) = (vec![], vec![]);
        while let Some(t) = video.grab().unwrap() {
            times.push(t);
            light.push(video.frame().unwrap().iter().map(|&v| v as f64).sum::<f64>() / (320.0 * 180.0 * 3.0));
        }
        assert!((light.len() as f64 / 30.0 - 3.0).abs() <= 0.1);
        for (at, want) in [(5, 40.0), (45, 140.0), (80, 160.0)] {
            assert!((light[at] - want).abs() < 4.0, "{at}: {}", light[at]);
        }
        assert!(times[0].abs() < 1e-6 && times.windows(2).all(|t| (t[1] - t[0] - 1.0 / 30.0).abs() < 1e-3));
        assert!(cut(&src, &[(50.0, 51.0)], &out).is_err());
        // 最初の箱に目次が来ていれば、読み終わる前から再生できる
        cut(&src, &[(0.0, 1.0)], &out).unwrap();
        let file = std::fs::read(&out).unwrap();
        let place = |name: &[u8]| file.windows(4).position(|w| w == name).unwrap();
        assert!(place(b"moov") < place(b"mdat"));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// 実際の映像から切り出す。環境変数 VIDEO と OUT を使う。
    #[test]
    #[ignore]
    fn cuts_real_footage() {
        let (Ok(src), Ok(out)) = (std::env::var("VIDEO"), std::env::var("OUT")) else { return };
        let begun = std::time::Instant::now();
        println!("{:?}秒 {:?}", cut(src, &[(20.0, 23.0), (60.0, 64.0)], out).unwrap(), begun.elapsed());
    }
}
