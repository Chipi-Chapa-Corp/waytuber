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

const STANDARD_SIZES: [(u32, u32); 6] = [(1920, 1080), (1280, 720), (960, 540), (640, 480), (640, 360), (320, 180)];
const SLOWEST_FPS: u32 = 5;
const FASTEST_FPS: u32 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Screen {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl Screen {
    fn of(config: &CameraConfig) -> Self {
        Self { width: config.width, height: config.height, fps: config.fps }
    }
}

struct Picture {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
}

pub struct FrameExchange {
    picture: Mutex<Picture>,
    screen: Mutex<Option<Screen>>,
    projector: Mutex<Option<pw::channel::Sender<CameraCommand>>>,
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
            picture: Mutex::new(Picture { rgba: Vec::new(), width, height }),
            screen: Mutex::new(None),
            projector: Mutex::new(None),
        }
    }

    pub fn screen(&self) -> Option<Screen> {
        *self.screen.lock().expect("camera screen lock")
    }

    fn show_on(&self, screen: Option<Screen>) {
        *self.screen.lock().expect("camera screen lock") = screen;
    }

    pub fn update_rgba(&self, width: u32, height: u32, pixels: &[u8]) {
        let mut picture = self.picture.lock().expect("camera picture lock");
        (picture.width, picture.height) = (width, height);
        picture.rgba.resize(pixels.len(), 0);
        picture.rgba.copy_from_slice(pixels);
        drop(picture);
        self.notify(CameraCommand::Show);
    }

    fn connect(&self, projector: Option<pw::channel::Sender<CameraCommand>>) {
        *self.projector.lock().expect("camera command lock") = projector;
    }

    fn notify(&self, command: CameraCommand) {
        if let Some(projector) = self.projector.lock().expect("camera command lock").as_ref() {
            let _ = projector.send(command);
        }
    }

    fn fits(&self, screen: Screen) -> bool {
        let picture = self.picture.lock().expect("camera picture lock");
        !picture.rgba.is_empty() && (picture.width, picture.height) == (screen.width, screen.height)
    }

    fn copy_to_pipewire(
        &self,
        dst: &mut [u8],
        width: u32,
        height: u32,
        fmt: OutputFormat,
    ) -> Option<(i32, u32)> {
        let guard = &self.picture.lock().expect("camera picture lock").rgba;
        let expected_rgba = (width * height * 4) as usize;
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
    Show,
    Shutdown,
}

pub struct VirtualCameraHandle {
    shutdown: Arc<AtomicBool>,
    exchange: Arc<FrameExchange>,
    thread: Option<JoinHandle<()>>,
    node_id: Arc<AtomicU32>,
    config: CameraConfig,
}

impl VirtualCameraHandle {
    pub fn start(config: CameraConfig, exchange: Arc<FrameExchange>) -> Result<Self> {
        crate::init_pipewire();

        let shutdown = Arc::new(AtomicBool::new(false));
        let node_id = Arc::new(AtomicU32::new(0));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();

        let cfg_clone = config.clone();
        let node_id_clone = node_id.clone();
        let shutdown_clone = shutdown.clone();
        let screen = exchange.clone();

        let thread = thread::Builder::new()
            .name("waytuber-pw-camera".to_string())
            .spawn(move || {
                let mut ready = Some(ready_tx);
                while !shutdown_clone.load(Ordering::Relaxed) {
                    let res = run_camera_session(
                        &cfg_clone,
                        &screen,
                        &shutdown_clone,
                        &node_id_clone,
                        &mut ready,
                    );
                    screen.connect(None);
                    screen.show_on(None);
                    node_id_clone.store(0, Ordering::Relaxed);
                    if shutdown_clone.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Err(err) = res {
                        tracing::warn!("PipeWire virtual camera session lost ({err:#}); reconnecting in 500ms");
                        if let Some(tx) = ready.take() {
                            let _ = tx.send(Err(err));
                            break;
                        }
                    } else {
                        tracing::warn!("PipeWire virtual camera disconnected; reconnecting in 500ms");
                    }
                    for _ in 0..10 {
                        if shutdown_clone.load(Ordering::Relaxed) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(50));
                    }
                }
            })?;

        ready_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| anyhow!("timed out waiting for PipeWire virtual camera startup"))??;

        Ok(Self {
            shutdown,
            exchange,
            thread: Some(thread),
            node_id,
            config,
        })
    }

    pub fn is_streaming(&self) -> bool {
        self.exchange.screen().is_some()
    }

    pub fn node_id(&self) -> Option<u32> {
        let id = self.node_id.load(Ordering::Relaxed);
        (id != 0 && id != u32::MAX).then_some(id)
    }

    pub fn config(&self) -> &CameraConfig {
        &self.config
    }

    pub fn stop(mut self) {
        self.signal_shutdown();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }

    fn signal_shutdown(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.exchange.notify(CameraCommand::Shutdown);
    }
}

impl Drop for VirtualCameraHandle {
    fn drop(&mut self) {
        self.signal_shutdown();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn run_camera_session(
    config: &CameraConfig,
    exchange: &Arc<FrameExchange>,
    shutdown: &Arc<AtomicBool>,
    node_id: &Arc<AtomicU32>,
    ready_tx: &mut Option<std::sync::mpsc::Sender<Result<()>>>,
) -> Result<()> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let core = context.connect_rc(None)?;

    let (tx, rx) = pw::channel::channel::<CameraCommand>();
    exchange.connect(Some(tx));

    let ml_core = mainloop.downgrade();
    let _core_listener = core
        .add_listener_local()
        .error(move |id, seq, res, msg| {
            tracing::warn!(id, seq, res, msg, "PipeWire virtual camera core error");
            if id == 0 {
                if let Some(ml) = ml_core.upgrade() {
                    ml.quit();
                }
            }
        })
        .register();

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
        "priority.session" => "500",
    };

    let stream = pw::stream::StreamRc::new(core, &config.node_name, props)?;

    let negotiated_fmt = Rc::new(Cell::new(OutputFormat::Bgra));
    let negotiated = Rc::new(Cell::new(Screen::of(config)));
    let seen_connected = Rc::new(Cell::new(false));

    let (exchange_state, negotiated_state) = (exchange.clone(), negotiated.clone());
    let node_id_cb = node_id.clone();
    let negotiated_fmt_cb = negotiated_fmt.clone();
    let (exchange_format, negotiated_cb) = (exchange.clone(), negotiated.clone());
    let seen_connected_cb = seen_connected.clone();
    let ml_state = mainloop.downgrade();

    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(move |stream, _, _old, new| {
            let id = stream.node_id();
            if id != 0 && id != u32::MAX {
                node_id_cb.store(id, Ordering::Relaxed);
            }
            let is_streaming = matches!(new, pw::stream::StreamState::Streaming);
            exchange_state.show_on(is_streaming.then(|| negotiated_state.get()));
            tracing::info!(node_id = id, state = ?new, "PipeWire virtual camera state changed");
            match new {
                pw::stream::StreamState::Connecting
                | pw::stream::StreamState::Paused
                | pw::stream::StreamState::Streaming => {
                    seen_connected_cb.set(true);
                }
                pw::stream::StreamState::Error(_) => {
                    node_id_cb.store(0, Ordering::Relaxed);
                    if let Some(ml) = ml_state.upgrade() {
                        ml.quit();
                    }
                }
                pw::stream::StreamState::Unconnected if seen_connected_cb.get() => {
                    node_id_cb.store(0, Ordering::Relaxed);
                    if let Some(ml) = ml_state.upgrade() {
                        ml.quit();
                    }
                }
                _ => {}
            }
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
                let (size, rate) = (info.size(), info.framerate());
                let (w, h, fps) = (size.width, size.height, rate.num / rate.denom);
                negotiated_fmt_cb.set(fmt);
                negotiated_cb.set(Screen { width: w, height: h, fps });
                if exchange_format.screen().is_some() {
                    exchange_format.show_on(Some(negotiated_cb.get()));
                }

                let stride = (w * bpp) as i32;
                let buf_size = (w * h * bpp) as i32;
                let buf_pod = build_buffers_pod(buf_size, stride);
                let mut params = [Pod::from_bytes(&buf_pod).expect("valid buffers pod")];
                if let Err(err) = stream.update_params(&mut params) {
                    tracing::warn!("updating PipeWire buffer params failed: {err}");
                }
                tracing::info!(width = w, height = h, fps, format = ?info.format(), "PipeWire camera format negotiated");
            }
        })
        .register()?;

    let format_pods = build_format_pods(Screen::of(config));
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

    if let Some(tx) = ready_tx.take() {
        let _ = tx.send(Ok(()));
    }

    let stream_shown = stream.clone();
    let exchange_shown = exchange.clone();
    let negotiated_fmt_shown = negotiated_fmt.clone();
    let node_id_shown = node_id.clone();

    let show = move || {
        let id = stream_shown.node_id();
        if id != 0 && id != u32::MAX {
            node_id_shown.store(id, Ordering::Relaxed);
        }
        let Some(screen) = exchange_shown.screen().filter(|&screen| exchange_shown.fits(screen)) else {
            return;
        };
        let Some(mut buffer) = stream_shown.dequeue_buffer() else {
            return;
        };
        let fmt = negotiated_fmt_shown.get();
        let datas = buffer.datas_mut();
        if datas.is_empty() {
            return;
        }
        let data = &mut datas[0];
        let (stride, size) = data
            .data()
            .and_then(|slice| exchange_shown.copy_to_pipewire(slice, screen.width, screen.height, fmt))
            .unwrap_or_default();
        let chunk = data.chunk_mut();
        *chunk.offset_mut() = 0;
        *chunk.stride_mut() = stride;
        *chunk.size_mut() = size;
    };

    let mainloop_weak = mainloop.downgrade();
    let _receiver = rx.attach(mainloop.loop_(), move |cmd| match cmd {
        CameraCommand::Show => show(),
        CameraCommand::Shutdown => {
            if let Some(ml) = mainloop_weak.upgrade() {
                ml.quit();
            }
        }
    });

    if !shutdown.load(Ordering::Relaxed) {
        mainloop.run();
    }
    Ok(())
}

fn build_format_pods(own: Screen) -> Vec<Vec<u8>> {
    let formats = [
        spa::param::video::VideoFormat::YUY2,
        spa::param::video::VideoFormat::BGRA,
        spa::param::video::VideoFormat::RGBA,
        spa::param::video::VideoFormat::BGRx,
    ];
    let others = STANDARD_SIZES.into_iter().filter(|&size| size != (own.width, own.height));
    std::iter::once((own.width, own.height))
        .chain(others)
        .flat_map(|size| formats.map(|format| (size, format)))
        .map(|((width, height), fmt)| {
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
                    Choice,
                    Range,
                    Fraction,
                    spa::utils::Fraction { num: own.fps, denom: 1 },
                    spa::utils::Fraction { num: SLOWEST_FPS, denom: 1 },
                    spa::utils::Fraction { num: FASTEST_FPS.max(own.fps), denom: 1 }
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
    let data_types = (1 << spa::buffer::DataType::MemPtr.as_raw())
        | (1 << spa::buffer::DataType::MemFd.as_raw());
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
                value: spa::pod::Value::Choice(spa::pod::ChoiceValue::Int(spa::utils::Choice(
                    spa::utils::ChoiceFlags::empty(),
                    spa::utils::ChoiceEnum::Flags {
                        default: data_types,
                        flags: vec![data_types],
                    },
                ))),
            },
        ],
    };

    PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .expect("serializing video buffers pod")
        .0
        .into_inner()
}
