//! 使い方: cargo run --release -- 動画.mp4 [--port 8765] / 撮影しながら使うとき: cargo run --release -- --live
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::PathBuf;

use anyhow::{Context, Result};
use axum_server::tls_rustls::RustlsConfig;
use choukan::media;
use choukan::server::{App, Setup};
use clap::{ArgGroup, Parser};

/// 固定カメラのバスケ映像をコート平面に変換し、動きとスタッツを出す
#[derive(Parser)]
#[command(group(ArgGroup::new("source").required(true).args(["video", "live"])))]
struct Args {
    video: Option<PathBuf>,
    /// ブラウザーのカメラで撮影しながら解析する
    #[arg(long)]
    live: bool,
    #[arg(long, default_value_t = 8765)]
    port: u16,
    /// 同じWi-Fiの端末からも開けるようにする
    #[arg(long)]
    share: bool,
    /// HTTPSの証明書。他の端末のカメラを使うには必要
    #[arg(long, requires = "key")]
    cert: Option<PathBuf>,
    /// 証明書の秘密鍵
    #[arg(long, requires = "cert")]
    key: Option<PathBuf>,
}

/// 他の端末から見た、このパソコンのアドレス。通信はしない(UDPの宛先を決めるだけ)。
fn address() -> IpAddr {
    let find = || -> std::io::Result<IpAddr> {
        let s = UdpSocket::bind("0.0.0.0:0")?;
        s.connect("192.0.2.1:9")?;
        Ok(s.local_addr()?.ip())
    };
    find().unwrap_or(Ipv4Addr::LOCALHOST.into())
}

/// 推測できない合言葉
fn secret() -> Result<String> {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut raw = [0u8; 12];
    getrandom::fill(&mut raw).map_err(|e| anyhow::anyhow!("乱数を作れません: {e}"))?;
    Ok(raw.iter().map(|b| LETTERS[*b as usize % 64] as char).collect())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let video = args.video.map(|v| v.canonicalize().ok().filter(|p| p.is_file()).with_context(|| format!("動画がありません: {}", v.display()))).transpose()?;
    // cargo run ならこのプロジェクトの、そうでなければ今いるフォルダーの data に保存する
    let root = std::env::var_os("CARGO_MANIFEST_DIR").map_or_else(std::env::current_dir, |p| Ok(p.into()))?;
    let password = args.share.then(secret).transpose()?;
    let app = App::new(Setup { root, filming: args.live, password: password.clone(), secure: args.cert.is_some(), media: media::MEDIA, detect: media::detect, numbers: media::numbers }, video)?;
    if args.live {
        let app = app.clone();
        std::thread::spawn(move || app.prepare().inspect_err(|e| eprintln!("検出器を準備できません: {e:#}")));
    }
    let scheme = if args.cert.is_some() { "https" } else { "http" };
    let to = SocketAddr::new(if args.share { Ipv4Addr::UNSPECIFIED } else { Ipv4Addr::LOCALHOST }.into(), args.port);
    let service = app.router().into_make_service();
    match password {
        Some(p) => println!("他の端末ではこのURLを開いてください: {scheme}://{}:{}/?key={p}", address(), args.port),
        None => println!("{scheme}://127.0.0.1:{}/ を開いてください", args.port),
    }
    if let (Some(cert), Some(key)) = (args.cert, args.key) {
        #[allow(deprecated)] // 同じWi-Fiの中だけで使うので、量子計算機への備えは要らない
        rustls::crypto::ring::default_provider().install_default().ok();
        axum_server::bind_rustls(to, RustlsConfig::from_pem_file(cert, key).await?).serve(service).await?;
    } else {
        axum_server::bind(to).serve(service).await.with_context(|| format!("ポート {} を使えません", args.port))?;
    }
    Ok(())
}
