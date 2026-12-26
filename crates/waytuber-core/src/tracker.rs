use crate::FaceTrackingSample;
use anyhow::Result;
use std::time::Instant;

pub trait Tracker: Send {
    fn show(&mut self, width: u32, height: u32, rgb: &[u8], filmed: Instant) -> Result<()>;

    fn tell(&mut self, until: Option<Instant>, debug: bool) -> Result<Option<FaceTrackingSample>>;
}
