use anyhow::Result;
use std::sync::{Arc, Mutex};
use waytuber_pipewire::{MicMeter, MicMonitorHandle};
use waytuber_tracking::{Mouth, Voice, voice::RATE};

#[derive(Clone, Default)]
pub struct Microphone {
    meter: Arc<MicMeter>,
    mouth: Arc<Mutex<Mouth>>,
}

impl Microphone {
    pub fn listen(&self) -> Result<MicMonitorHandle> {
        let mut voice = Voice::load()?;
        let spoken = self.mouth.clone();
        MicMonitorHandle::start(self.meter.clone(), RATE, move |sound| match voice.hear(sound) {
            Ok(Some(mouth)) => *spoken.lock().expect("spoken mouth lock") = mouth,
            Ok(None) => {}
            Err(err) => tracing::warn!("voice lip-sync failed: {err:#}"),
        })
    }

    pub fn is_connected(&self) -> bool {
        self.meter.is_connected()
    }

    pub fn level(&self) -> f32 {
        self.meter.rms()
    }

    pub fn mouth(&self) -> Option<Mouth> {
        self.is_connected()
            .then(|| *self.mouth.lock().expect("spoken mouth lock"))
    }
}
