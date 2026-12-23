use anyhow::Result;
use pipewire as pw;
use pw::spa;
use spa::pod::Pod;
use spa::pod::serialize::PodSerializer;
use std::cell::Cell;
use std::io::Cursor;
use std::os::fd::OwnedFd;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::{self, JoinHandle};

pub struct PortalCameraTelemetry {
    active: AtomicBool,
    yaw_hint: AtomicU32,
    pitch_hint: AtomicU32,
}

impl PortalCameraTelemetry {
    pub fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            yaw_hint: AtomicU32::new(0.0f32.to_bits()),
            pitch_hint: AtomicU32::new(0.0f32.to_bits()),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn yaw_hint(&self) -> f32 {
        f32::from_bits(self.yaw_hint.load(Ordering::Relaxed))
    }

    pub fn pitch_hint(&self) -> f32 {
        f32::from_bits(self.pitch_hint.load(Ordering::Relaxed))
    }
}

impl Default for PortalCameraTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

enum CaptureCommand {
    Shutdown,
}

pub struct PortalCameraHandle {
    sender: pw::channel::Sender<CaptureCommand>,
    thread: Option<JoinHandle<()>>,
    telemetry: Arc<PortalCameraTelemetry>,
}

impl PortalCameraHandle {
    pub fn start_from_portal_fd(
        fd: OwnedFd,
        telemetry: Arc<PortalCameraTelemetry>,
    ) -> Result<Self> {
        crate::init_pipewire();
        let (tx, rx) = pw::channel::channel::<CaptureCommand>();
        let tele_clone = telemetry.clone();

        let thread = thread::Builder::new()
            .name("waytuber-portal-cam".to_string())
            .spawn(move || {
                if let Err(err) = run_capture_loop(fd, tele_clone.clone(), rx) {
                    tracing::warn!("Portal camera capture loop stopped: {err:#}");
                }
                tele_clone.active.store(false, Ordering::Relaxed);
            })?;

        Ok(Self {
            sender: tx,
            thread: Some(thread),
            telemetry,
        })
    }

    pub fn telemetry(&self) -> &Arc<PortalCameraTelemetry> {
        &self.telemetry
    }

    pub fn stop(mut self) {
        let _ = self.sender.send(CaptureCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PortalCameraHandle {
    fn drop(&mut self) {
        let _ = self.sender.send(CaptureCommand::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn run_capture_loop(
    fd: OwnedFd,
    telemetry: Arc<PortalCameraTelemetry>,
    rx: pw::channel::Receiver<CaptureCommand>,
) -> Result<()> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextBox::new(mainloop.loop_(), None)?;
    let core = context.connect_fd(fd, None)?;

    let target_node_id = Rc::new(Cell::new(None::<u32>));
    let target_cb = target_node_id.clone();
    let registry = core.get_registry()?;
    let _reg_listener = registry
        .add_listener_local()
        .global(move |global| {
            if target_cb.get().is_some() {
                return;
            }
            if global.type_ != pw::types::ObjectType::Node {
                return;
            }
            let Some(props) = global.props else {
                return;
            };
            let is_video_source = props.get("media.class") == Some("Video/Source");
            let is_self = props.get("node.name") == Some("waytuber-camera")
                || props.get("device.api") == Some("waytuber");
            if is_video_source && !is_self {
                tracing::info!(
                    node_id = global.id,
                    name = props.get("node.description").unwrap_or("unknown"),
                    "selected physical camera via Camera portal"
                );
                target_cb.set(Some(global.id));
            }
        })
        .register();

    let done = Rc::new(Cell::new(false));
    let done_cb = done.clone();
    let pending = core.sync(0)?;
    let _core_listener = core
        .add_listener_local()
        .done(move |_, seq| {
            if seq == pending {
                done_cb.set(true);
            }
        })
        .register();
    while !done.get() {
        mainloop
            .loop_()
            .iterate(pw::loop_::Timeout::Finite(std::time::Duration::from_millis(20)));
    }

    let props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Video",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Camera",
        *pw::keys::NODE_NAME => "waytuber-portal-tracker",
        *pw::keys::APP_NAME => "Waytuber",
    };

    let stream = pw::stream::StreamBox::new(&core, "waytuber-portal-tracker", props)?;
    let width_cell = Rc::new(Cell::new(320u32));
    let height_cell = Rc::new(Cell::new(240u32));
    let is_yuy2_cell = Rc::new(Cell::new(false));
    let width_cb = width_cell.clone();
    let height_cb = height_cell.clone();
    let yuy2_cb = is_yuy2_cell.clone();
    let tele_state = telemetry.clone();
    let tele_proc = telemetry.clone();

    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(move |_, _, _, new| {
            tele_state
                .active
                .store(matches!(new, pw::stream::StreamState::Streaming), Ordering::Relaxed);
        })
        .param_changed(move |_, _, id, param| {
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }
            if let Some(param) = param {
                let mut info = spa::param::video::VideoInfoRaw::new();
                if info.parse(param).is_ok() {
                    let s = info.size();
                    if s.width > 0 && s.height > 0 {
                        width_cb.set(s.width);
                        height_cb.set(s.height);
                    }
                    yuy2_cb.set(info.format() == spa::param::video::VideoFormat::YUY2);
                }
            }
        })
        .process(move |stream, _| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            if datas.is_empty() {
                return;
            }
            let Some(raw) = datas[0].data() else {
                return;
            };
            let w = width_cell.get() as usize;
            let h = height_cell.get() as usize;
            let is_yuy2 = is_yuy2_cell.get();
            let bpp = if is_yuy2 { 2 } else { 4 };
            if w < 16 || h < 16 || raw.len() < w * h * bpp {
                return;
            }

            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut sum_w = 0.0f32;
            let step = 8usize;
            for y in (h / 6..(h * 5) / 6).step_by(step) {
                for x in (w / 6..(w * 5) / 6).step_by(step) {
                    let weight = if is_yuy2 {
                        let idx = (y * w + (x & !1)) * 2;
                        let y_val = raw[idx] as f32;
                        let u_val = raw[idx + 1] as f32;
                        let v_val = raw[idx + 3] as f32;
                        let skin_like = if (77.0..=127.0).contains(&u_val)
                            && (133.0..=173.0).contains(&v_val)
                        {
                            3.0
                        } else {
                            0.25
                        };
                        (y_val / 255.0) * skin_like
                    } else {
                        let idx = (y * w + x) * 4;
                        let b = raw[idx] as f32;
                        let g = raw[idx + 1] as f32;
                        let r = raw[idx + 2] as f32;
                        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                        let skin_like = if r > 80.0 && r > g && g > b * 0.85 {
                            2.5
                        } else {
                            0.35
                        };
                        (luma / 255.0) * skin_like
                    };
                    sum_x += (x as f32 / w as f32 - 0.5) * weight;
                    sum_y += (y as f32 / h as f32 - 0.5) * weight;
                    sum_w += weight;
                }
            }
            if sum_w > 1.0 {
                let yaw = (-sum_x / sum_w * 2.2).clamp(-0.5, 0.5);
                let pitch = (-sum_y / sum_w * 1.6).clamp(-0.35, 0.35);
                tele_proc.yaw_hint.store(yaw.to_bits(), Ordering::Relaxed);
                tele_proc
                    .pitch_hint
                    .store(pitch.to_bits(), Ordering::Relaxed);
            }
        })
        .register()?;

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
            Choice,
            Enum,
            Id,
            spa::param::video::VideoFormat::YUY2,
            spa::param::video::VideoFormat::YUY2,
            spa::param::video::VideoFormat::BGRA,
            spa::param::video::VideoFormat::BGRx,
            spa::param::video::VideoFormat::RGBA
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoSize,
            Choice,
            Range,
            Rectangle,
            spa::utils::Rectangle {
                width: 640,
                height: 480
            },
            spa::utils::Rectangle {
                width: 160,
                height: 120
            },
            spa::utils::Rectangle {
                width: 1280,
                height: 720
            }
        )
    );
    let pod_bytes = PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .expect("serializing portal capture format pod")
        .0
        .into_inner();
    let mut params = [Pod::from_bytes(&pod_bytes).expect("valid portal capture pod")];

    stream.connect(
        spa::utils::Direction::Input,
        target_node_id.get(),
        pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
        &mut params,
    )?;

    let mainloop_weak = mainloop.downgrade();
    let _receiver = rx.attach(mainloop.loop_(), move |cmd| match cmd {
        CaptureCommand::Shutdown => {
            if let Some(ml) = mainloop_weak.upgrade() {
                ml.quit();
            }
        }
    });

    mainloop.run();
    Ok(())
}
