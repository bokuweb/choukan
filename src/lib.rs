//! 固定カメラの映像をコート平面に変換し、動きとスタッツを出す。
pub mod air;
pub mod analyze;
pub mod ball;
pub mod compile;
pub mod derive;
pub mod detr;
pub mod edits;
pub mod flight;
pub mod geometry;
pub mod image;
#[cfg(target_os = "macos")]
mod kernels;
pub mod live;
pub mod media;
pub mod motion;
pub mod num;
pub mod report;
pub mod scout;
pub mod server;
pub mod stitch;
pub mod tactics;
pub mod track;
pub mod video;
pub mod weights;
