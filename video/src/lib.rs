//! 映像の読み書きと背番号の読み取り。画像はすべて、詰めて並べた BGR8 の `Vec<u8>`。
pub mod jersey;
pub mod picture;
pub mod reel;
pub mod video;

pub use reel::cut;
pub use video::Video;
