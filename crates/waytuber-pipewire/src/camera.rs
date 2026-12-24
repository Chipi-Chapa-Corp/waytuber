use anyhow::{Result, anyhow};
use pipewire as pw;
use pw::spa;
use spa::pod::Pod;
use spa::pod::serialize::PodSerializer;
use std::cell::Cell;
use std::io::Cursor;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use waytuber_core::CameraConfig;

pub struct FrameExchange {
    rgba: Mutex<Vec<u8>>,
    width: AtomicU32,
    height: AtomicU32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Bgra,
    Rgba,
    Bgrx,
    Yuy2,
}

impl FrameExchange {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            rgba: Mutex::new(vec![0; (width * height * 4) as usize]),
            width: AtomicU32::new(width),
            height: AtomicU32::new(height),
        }
    }

    pub fn update_rgba(&self, width: u32, height: u32, pixels: &[u8]) {
        if let Ok(mut guard) = self.rgba.lock() {
            if guard.len() != pixels.len() {
                guard.resize(pixels.len(), 0);
            }
            guard.copy_from_slice(pixels);
            self.width.store(width, Ordering::Release);
            self.height.store(height, Ordering::Release);
        }
    }

    fn copy_to_pipewire(&self, dst: &mut [u8], width: u32, height: u32, fmt: OutputFormat) -> Option<(i32, u32)> {
        let guard = self.rgba.try_lock().ok()?;
        if self.width.load(Ordering::Acquire) != width
            || self.height.load(Ordering::Acquire) != height
        {
            return None;
        }
        let expected_rgba = (width * height * 4) as usize;
        if guard.len() < expected_rgba {
            return None;
        }
        match fmt {
            OutputFormat::Rgba => {
                if dst.len() < expected_rgba {
                    return None;
                }
                dst[..expected_rgba].copy_from_slice(&guard[..expected_rgba]);
                Some(((width * 4) as i32, expected_rgba as u32))
            }
            OutputFormat::Bgra | OutputFormat::Bgrx => {
                if dst.len() < expected_rgba {
                    return None;
                }
                let alpha_or: u32 = if fmt == OutputFormat::Bgrx {
                    0xFF00_0000
                } else {
                    0
                };
                for (s, d) in guard[..expected_rgba]
                    .chunks_exact(4)
                    .zip(dst[..expected_rgba].chunks_exact_mut(4))
                {
                    let px = u32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
                    let bgra = (px & 0xFF00_FF00)
                        | ((px & 0x00FF_0000) >> 16)
                        | ((px & 0x0000_00FF) << 16)
                        | alpha_or;
                    d.copy_from_slice(&bgra.to_ne_bytes());
                }
                Some(((width * 4) as i32, expected_rgba as u32))
            }
            OutputFormat::Yuy2 => {
                let expected_yuy2 = (width * height * 2) as usize;
                if dst.len() < expected_yuy2 {
                    return None;
                }
                for (pair, out) in guard[..expected_rgba]
                    .chunks_exact(8)
                    .zip(dst[..expected_yuy2].chunks_exact_mut(4))
                {
                    let (r0, g0, b0) = (pair[0] as i32, pair[1] as i32, pair[2] as i32);
                    let (r1, g1, b1) = (pair[4] as i32, pair[5] as i32, pair[6] as i32);
                    let y0 = (((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16).clamp(16, 235) as u8;
                    let y1 = (((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16).clamp(16, 235) as u8;
                    let r = (r0 + r1) >> 1;
                    let g = (g0 + g1) >> 1;
                    let b = (b0 + b1) >> 1;
                    let u = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(16, 240) as u8;
                    let v = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(16, 240) as u8;
                    out[0] = y0;
                    out[1] = u;
                    out[2] = y1;
                    out[3] = v;
                }
                Some(((width * 2) as i32, expected_yuy2 as u32))
            }
        }
    }
}

enum CameraCommand {
    Shutdown,
}

pub struct VirtualCameraHandle {
    sender: pw::channel::Sender<CameraCommand>,
    thread: Option<JoinHandle<()>>,
    streaming: Arc<AtomicBool>,
    node_id: Arc<AtomicU32>,
    config: CameraConfig,
}

impl VirtualCameraHandle {
    pub fn start(config: CameraConfig, exchange: Arc<FrameExchange>) -> Result<Self> {
        crate::init_pipewire();

        let (tx, rx) = pw::channel::channel::<CameraCommand>();
        let streaming = Arc::new(AtomicBool::new(false));
        let node_id = Arc::new(AtomicU32::new(0));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();

        let cfg_clone = config.clone();
        let streaming_clone = streaming.clone();
        let node_id_clone = node_id.clone();

        let thread = thread::Builder::new()
            .name("waytuber-pw-camera".to_string())
            .spawn(move || {
                if let Err(err) = run_camera_loop(
                    cfg_clone,
                    exchange,
                    rx,
                    streaming_clone,
                    node_id_clone,
                    ready_tx.clone(),
                ) {
                    tracing::error!("PipeWire virtual camera thread error: {err:#}");
                    let _ = ready_tx.send(Err(err));
                }
            })?;

        ready_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out waiting for PipeWire virtual camera startup"))??;

        Ok(Self {
            sender: tx,
            thread: Some(thread),
            streaming,
            node_id,
            config,
        })
    }

    pub fn is_streaming(&self) -> bool {
        self.streaming.load(Ordering::Relaxed)
    }

    pub fn node_id(&self) -> Option<u32> {
        let id = self.node_id.load(Ordering::Relaxed);
        (id != 0 && id != u32::MAX).then_some(id)
    }

    pub fn config(&self) -> &CameraConfig {
        &self.config
    }

    pub fn stop(mut self) {
        let _ = self.sender.send(CameraCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for VirtualCameraHandle {
    fn drop(&mut self) {
        let _ = self.sender.send(CameraCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn run_camera_loop(
    config: CameraConfig,
    exchange: Arc<FrameExchange>,
    rx: pw::channel::Receiver<CameraCommand>,
    streaming: Arc<AtomicBool>,
    node_id: Arc<AtomicU32>,
    ready_tx: std::sync::mpsc::Sender<Result<()>>,
) -> Result<()> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let core = context.connect_rc(None)?;

    let props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Video",
        *pw::keys::MEDIA_CATEGORY => "Source",
        *pw::keys::MEDIA_ROLE => "Camera",
        *pw::keys::MEDIA_CLASS => "Video/Source",
        *pw::keys::NODE_NAME => config.node_name.as_str(),
        *pw::keys::NODE_DESCRIPTION => config.node_description.as_str(),
        *pw::keys::NODE_NICK => config.node_description.as_str(),
        *pw::keys::APP_NAME => "Waytuber",
        "device.api" => "waytuber",
        "device.class" => "video/capture",
        "node.virtual" => "true",
        "node.pause-on-idle" => "false",
        "priority.session" => "1000",
    };

    let stream = pw::stream::StreamRc::new(core, &config.node_name, props)?;

    let negotiated_fmt = Rc::new(Cell::new(OutputFormat::Bgra));
    let negotiated_w = Rc::new(Cell::new(config.width));
    let negotiated_h = Rc::new(Cell::new(config.height));

    let streaming_cb = streaming.clone();
    let node_id_cb = node_id.clone();
    let negotiated_fmt_cb = negotiated_fmt.clone();
    let negotiated_w_cb = negotiated_w.clone();
    let negotiated_h_cb = negotiated_h.clone();
    let cfg_w = config.width;
    let cfg_h = config.height;

    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(move |stream, _, _old, new| {
            let id = stream.node_id();
            if id != 0 && id != u32::MAX {
                node_id_cb.store(id, Ordering::Relaxed);
            }
            let is_streaming = matches!(new, pw::stream::StreamState::Streaming);
            streaming_cb.store(is_streaming, Ordering::Relaxed);
            tracing::info!(node_id = id, state = ?new, "PipeWire virtual camera state changed");
        })
        .param_changed(move |stream, _, id, param| {
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }
            let Some(param) = param else {
                return;
            };
            let mut info = spa::param::video::VideoInfoRaw::new();
            if info.parse(param).is_ok() {
                let fmt = match info.format() {
                    spa::param::video::VideoFormat::RGBA | spa::param::video::VideoFormat::RGBx => {
                        OutputFormat::Rgba
                    }
                    spa::param::video::VideoFormat::YUY2 => OutputFormat::Yuy2,
                    spa::param::video::VideoFormat::BGRx => OutputFormat::Bgrx,
                    _ => OutputFormat::Bgra,
                };
                let bpp = if fmt == OutputFormat::Yuy2 { 2 } else { 4 };
                let size = info.size();
                let w = if size.width > 0 { size.width } else { cfg_w };
                let h = if size.height > 0 { size.height } else { cfg_h };
                negotiated_fmt_cb.set(fmt);
                negotiated_w_cb.set(w);
                negotiated_h_cb.set(h);

                let stride = (w * bpp) as i32;
                let buf_size = (w * h * bpp) as i32;
                let buf_pod = build_buffers_pod(buf_size, stride);
                let mut params = [Pod::from_bytes(&buf_pod).expect("valid buffers pod")];
                if let Err(err) = stream.update_params(&mut params) {
                    tracing::warn!("updating PipeWire buffer params failed: {err}");
                }
                tracing::info!(width = w, height = h, format = ?info.format(), "PipeWire camera format negotiated");
            }
        })
        .register()?;

    let format_pods = build_format_pods(config.width, config.height, config.fps);
    let mut params: Vec<&Pod> = format_pods
        .iter()
        .map(|bytes| Pod::from_bytes(bytes).expect("valid format pod"))
        .collect();

    stream.connect(
        spa::utils::Direction::Output,
        None,
        pw::stream::StreamFlags::DRIVER | pw::stream::StreamFlags::MAP_BUFFERS,
        &mut params,
    )?;

    let initial_id = stream.node_id();
    if initial_id != 0 && initial_id != u32::MAX {
        node_id.store(initial_id, Ordering::Relaxed);
    }

    let _ = ready_tx.send(Ok(()));

    let stream_timer = stream.clone();
    let exchange_timer = exchange.clone();
    let streaming_timer = streaming.clone();
    let negotiated_fmt_timer = negotiated_fmt.clone();
    let negotiated_w_timer = negotiated_w.clone();
    let negotiated_h_timer = negotiated_h.clone();
    let node_id_timer = node_id.clone();

    let timer = mainloop.loop_().add_timer(move |_| {
        let id = stream_timer.node_id();
        if id != 0 && id != u32::MAX {
            node_id_timer.store(id, Ordering::Relaxed);
        }
        if !streaming_timer.load(Ordering::Relaxed) {
            return;
        }
        let Some(mut buffer) = stream_timer.dequeue_buffer() else {
            return;
        };
        let w = negotiated_w_timer.get();
        let h = negotiated_h_timer.get();
        let fmt = negotiated_fmt_timer.get();
        let bpp = if fmt == OutputFormat::Yuy2 { 2 } else { 4 };
        let default_stride = (w * bpp) as i32;
        let default_size = w * h * bpp;

        let datas = buffer.datas_mut();
        if datas.is_empty() {
            return;
        }
        let data = &mut datas[0];
        let (stride, size) = data
            .data()
            .and_then(|slice| exchange_timer.copy_to_pipewire(slice, w, h, fmt))
            .unwrap_or((default_stride, default_size));
        let chunk = data.chunk_mut();
        *chunk.offset_mut() = 0;
        *chunk.stride_mut() = stride;
        *chunk.size_mut() = size;
    });

    let period_ns = 1_000_000_000u64 / config.fps.clamp(5, 120) as u64;
    let period = Duration::from_nanos(period_ns);
    timer.update_timer(Some(period), Some(period));

    let mainloop_weak = mainloop.downgrade();
    let _receiver = rx.attach(mainloop.loop_(), move |cmd| match cmd {
        CameraCommand::Shutdown => {
            if let Some(ml) = mainloop_weak.upgrade() {
                ml.quit();
            }
        }
    });

    mainloop.run();
    streaming.store(false, Ordering::Relaxed);
    node_id.store(0, Ordering::Relaxed);
    Ok(())
}

fn build_format_pods(width: u32, height: u32, fps: u32) -> Vec<Vec<u8>> {
    let formats = [
        spa::param::video::VideoFormat::YUY2,
        spa::param::video::VideoFormat::BGRA,
        spa::param::video::VideoFormat::RGBA,
        spa::param::video::VideoFormat::BGRx,
    ];
    let clamped_fps = fps.clamp(5, 120);
    formats
        .into_iter()
        .map(|fmt| {
            let obj = spa::pod::object!(
                spa::utils::SpaTypes::ObjectParamFormat,
                spa::param::ParamType::EnumFormat,
                spa::pod::property!(
                    spa::param::format::FormatProperties::MediaType,
                    Id,
                    spa::param::format::MediaType::Video
                ),
                spa::pod::property!(
                    spa::param::format::FormatProperties::MediaSubtype,
                    Id,
                    spa::param::format::MediaSubtype::Raw
                ),
                spa::pod::property!(
                    spa::param::format::FormatProperties::VideoFormat,
                    Id,
                    fmt
                ),
                spa::pod::property!(
                    spa::param::format::FormatProperties::VideoSize,
                    Rectangle,
                    spa::utils::Rectangle { width, height }
                ),
                spa::pod::property!(
                    spa::param::format::FormatProperties::VideoFramerate,
                    Fraction,
                    spa::utils::Fraction {
                        num: clamped_fps,
                        denom: 1
                    }
                )
            );
            PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
                .expect("serializing video format pod")
                .0
                .into_inner()
        })
        .collect()
}

fn build_buffers_pod(size: i32, stride: i32) -> Vec<u8> {
    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamBuffers.as_raw(),
        id: spa::param::ParamType::Buffers.as_raw(),
        properties: vec![
            spa::pod::Property {
                key: spa::sys::SPA_PARAM_BUFFERS_buffers,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Choice(spa::pod::ChoiceValue::Int(spa::utils::Choice(
                    spa::utils::ChoiceFlags::empty(),
                    spa::utils::ChoiceEnum::Range {
                        default: 4,
                        min: 2,
                        max: 8,
                    },
                ))),
            },
            spa::pod::Property {
                key: spa::sys::SPA_PARAM_BUFFERS_blocks,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Int(1),
            },
            spa::pod::Property {
                key: spa::sys::SPA_PARAM_BUFFERS_size,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Int(size),
            },
            spa::pod::Property {
                key: spa::sys::SPA_PARAM_BUFFERS_stride,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Int(stride),
            },
            spa::pod::Property {
                key: spa::sys::SPA_PARAM_BUFFERS_align,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Int(16),
            },
            spa::pod::Property {
                key: spa::sys::SPA_PARAM_BUFFERS_dataType,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Int(1 << spa::buffer::DataType::MemPtr.as_raw()),
            },
        ],
    };

    PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .expect("serializing video buffers pod")
        .0
        .into_inner()
}
