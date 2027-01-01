//! 公開されているモデルの重みを、初回だけ取ってくる。
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use md5::{Digest, Md5};
use ureq::Agent;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

/// 取得先と、中身が正しいかを確かめるMD5
pub struct Weights {
    pub name: &'static str,
    pub url: &'static str,
    pub md5: &'static str,
}

pub const DETR: Weights = Weights {
    name: "rf-detr-nano.pth",
    url: "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
    md5: "fb6504cce7fbdc783f7a46991f07639f",
};

impl Weights {
    /// Python版が取ってきたものがあれば、それを使う
    pub fn ready(&self) -> Result<PathBuf> {
        let home = std::env::home_dir().context("ホームフォルダーが分かりません")?;
        let path = home.join(".cache/roboflow/models").join(self.name);
        if !path.exists() {
            eprintln!("検出モデルを取得しています(初回だけ、約370MB)…");
            fetch(self.url, Some(self.md5), &path).with_context(|| format!("検出モデルを取得できませんでした ({})", self.url))?;
        }
        Ok(path)
    }
}

/// 通信の暗号化は、OSに入っているものを使う
fn agent() -> Agent {
    let tls = TlsConfig::builder().provider(TlsProvider::NativeTls).root_certs(RootCerts::PlatformVerifier).build();
    Agent::config_builder().tls_config(tls).build().into()
}

/// url の中身を path に保存する。
pub fn save(url: &str, path: &Path) -> Result<()> {
    fetch(url, None, path)
}

/// 途中で止まっても壊れたものが残らないよう、確かめてから名前を付ける
fn fetch(url: &str, md5: Option<&str>, path: &Path) -> Result<()> {
    let folder = path.parent().context("保存先がありません")?;
    std::fs::create_dir_all(folder)?;
    let mut tmp = tempfile::NamedTempFile::new_in(folder)?;
    let mut body = agent().get(url).call()?.into_body().into_with_config().limit(1 << 30).reader();
    let got = copy(&mut body, tmp.as_file_mut())?;
    if md5.is_some_and(|md5| got != md5) {
        bail!("取得したファイルが壊れています");
    }
    tmp.persist(path)?;
    Ok(())
}

fn copy(from: &mut impl Read, to: &mut File) -> Result<String> {
    let (mut sum, mut part) = (Md5::new(), vec![0; 1 << 20]);
    loop {
        let n = from.read(&mut part)?;
        if n == 0 {
            return Ok(sum.finalize().iter().map(|b| format!("{b:02x}")).collect());
        }
        sum.update(&part[..n]);
        to.write_all(&part[..n])?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn broken_files_are_not_kept() {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/w", server.local_addr().unwrap());
        std::thread::spawn(move || for s in server.incoming().take(2) {
            let mut s = s.unwrap();
            s.read(&mut [0; 2048]).unwrap();
            s.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 3\r\nconnection: close\r\n\r\nabc").unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a/w.pth");
        assert!(fetch(&url, Some("0"), &path).is_err());
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 0);
        fetch(&url, Some("900150983cd24fb0d6963f7d28e17f72"), &path).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"abc");
    }

    /// 通信するので、普段は動かさない: cargo test -- --ignored published
    #[test]
    #[ignore = "公開先へつなぐ"]
    fn published_file_is_reachable() {
        let r = agent().get(DETR.url).header("range", "bytes=0-0").call().unwrap();
        assert!(r.status().is_success());
    }
}
