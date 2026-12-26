use anyhow::Result;
use pipewire as pw;
use pw::spa;
use spa::pod::Pod;
use spa::pod::serialize::PodSerializer;
use std::io::Cursor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::{self, JoinHandle};

pub struct MicMeter {
    rms: AtomicU32,
    connected: AtomicBool,
}

impl MicMeter {
    pub fn new() -> Self {
        Self {
            rms: AtomicU32::new(0.0f32.to_bits()),
            connected: AtomicBool::new(false),
        }
    }

    pub fn rms(&self) -> f32 {
        f32::from_bits(self.rms.load(Ordering::Relaxed))
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Relaxed)
    }

    fn update(&self, rms: f32) {
        self.rms.store(rms.to_bits(), Ordering::Relaxed);
    }
}

impl Default for MicMeter {
    fn default() -> Self {
        Self::new()
    }
}

enum AudioCommand {
    Shutdown,
}

pub struct MicMonitorHandle {
    sender: pw::channel::Sender<AudioCommand>,
    thread: Option<JoinHandle<()>>,
    meter: Arc<MicMeter>,
}

impl MicMonitorHandle {
    pub fn start(
        meter: Arc<MicMeter>,
        rate: u32,
        hear: impl FnMut(&[f32]) + Send + 'static,
    ) -> Result<Self> {
        crate::init_pipewire();
        let (tx, rx) = pw::channel::channel::<AudioCommand>();
        let meter_clone = meter.clone();

        let thread = thread::Builder::new()
            .name("waytuber-pw-mic".to_string())
            .spawn(move || {
                if let Err(err) = run_mic_loop(meter_clone.clone(), rate, hear, rx) {
                    tracing::warn!("PipeWire mic monitor stopped: {err:#}");
                }
                meter_clone.connected.store(false, Ordering::Relaxed);
                meter_clone.update(0.0);
            })?;

        Ok(Self {
            sender: tx,
            thread: Some(thread),
            meter,
        })
    }

    pub fn meter(&self) -> &Arc<MicMeter> {
        &self.meter
    }

    pub fn stop(mut self) {
        let _ = self.sender.send(AudioCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MicMonitorHandle {
    fn drop(&mut self) {
        let _ = self.sender.send(AudioCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn run_mic_loop(
    meter: Arc<MicMeter>,
    rate: u32,
    mut hear: impl FnMut(&[f32]) + 'static,
    rx: pw::channel::Receiver<AudioCommand>,
) -> Result<()> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextBox::new(mainloop.loop_(), None)?;
    let core = context.connect(None)?;

    let props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Communication",
        *pw::keys::NODE_NAME => "waytuber-mic-lipsync",
        *pw::keys::NODE_DESCRIPTION => "Waytuber Lip-Sync Mic Monitor",
        *pw::keys::APP_NAME => "Waytuber",
    };

    let stream = pw::stream::StreamBox::new(&core, "waytuber-mic-lipsync", props)?;
    let meter_state = meter.clone();
    let meter_proc = meter.clone();

    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(move |_, _, _, new| {
            let active = matches!(new, pw::stream::StreamState::Streaming);
            meter_state.connected.store(active, Ordering::Relaxed);
        })
        .process(move |stream, _| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let chunk_size = datas[0].chunk().size() as usize;
            let chunk_off = datas[0].chunk().offset() as usize;
            let Some(raw) = datas[0].data() else {
                return;
            };
            if chunk_off + chunk_size > raw.len() || chunk_size < 4 {
                return;
            }
            let bytes = &raw[chunk_off..chunk_off + chunk_size];
            let sound: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let power = sound.iter().map(|s| s * s).sum::<f32>() / sound.len() as f32;
            meter_proc.update(power.sqrt());
            hear(&sound);
        })
        .register()?;

    let mut audio_info = spa::param::audio::AudioInfoRaw::new();
    audio_info.set_format(spa::param::audio::AudioFormat::F32LE);
    audio_info.set_channels(1);
    audio_info.set_rate(rate);

    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: spa::param::ParamType::EnumFormat.as_raw(),
        properties: audio_info.into(),
    };
    let values = PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .expect("serializing audio format pod")
        .0
        .into_inner();
    let mut params = [Pod::from_bytes(&values).expect("valid audio format pod")];

    stream.connect(
        spa::utils::Direction::Input,
        None,
        pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
        &mut params,
    )?;

    let mainloop_weak = mainloop.downgrade();
    let _receiver = rx.attach(mainloop.loop_(), move |cmd| match cmd {
        AudioCommand::Shutdown => {
            if let Some(ml) = mainloop_weak.upgrade() {
                ml.quit();
            }
        }
    });

    mainloop.run();
    Ok(())
}
