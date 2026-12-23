use anyhow::Result;
use pipewire as pw;
use pw::spa;
use spa::pod::Pod;
use spa::pod::serialize::PodSerializer;
use std::cell::Cell;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use waytuber_core::FaceTrackingSample;

pub struct PortalCameraTelemetry {
    active: AtomicBool,
    sample: Mutex<FaceTrackingSample>,
}

impl PortalCameraTelemetry {
    pub fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            sample: Mutex::new(FaceTrackingSample::default()),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn sample(&self) -> FaceTrackingSample {
        self.sample.lock().map(|g| g.clone()).unwrap_or_default()
    }

    fn update(&self, next: FaceTrackingSample) {
        if let Ok(mut guard) = self.sample.lock() {
            *guard = next;
        }
    }
}

impl Default for PortalCameraTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

struct LatestFrameSlot {
    data: Mutex<Option<(u32, u32, Vec<u8>)>>,
    ready: Condvar,
    shutdown: AtomicBool,
}

impl LatestFrameSlot {
    fn new() -> Self {
        Self {
            data: Mutex::new(None),
            ready: Condvar::new(),
            shutdown: AtomicBool::new(false),
        }
    }

    fn publish(&self, w: u32, h: u32, rgb: Vec<u8>) {
        if let Ok(mut guard) = self.data.try_lock() {
            *guard = Some((w, h, rgb));
            self.ready.notify_one();
        }
    }

    fn take(&self) -> Option<(u32, u32, Vec<u8>)> {
        let mut guard = self.data.lock().ok()?;
        while guard.is_none() {
            if self.shutdown.load(Ordering::Acquire) {
                return None;
            }
            guard = self.ready.wait(guard).ok()?;
        }
        guard.take()
    }

    fn close(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.ready.notify_all();
    }
}

enum CaptureCommand {
    Shutdown,
}

pub struct PortalCameraHandle {
    sender: pw::channel::Sender<CaptureCommand>,
    pw_thread: Option<JoinHandle<()>>,
    tracker_thread: Option<JoinHandle<()>>,
    frame_slot: Arc<LatestFrameSlot>,
    telemetry: Arc<PortalCameraTelemetry>,
}

impl PortalCameraHandle {
    pub fn start_from_portal_fd(
        fd: OwnedFd,
        telemetry: Arc<PortalCameraTelemetry>,
    ) -> Result<Self> {
        crate::init_pipewire();
        let (tx, rx) = pw::channel::channel::<CaptureCommand>();
        let frame_slot = Arc::new(LatestFrameSlot::new());

        let slot_for_tracker = frame_slot.clone();
        let tele_for_tracker = telemetry.clone();
        let tracker_thread = thread::Builder::new()
            .name("waytuber-face-tracker".to_string())
            .spawn(move || {
                run_face_tracker_worker(slot_for_tracker, tele_for_tracker);
            })?;

        let slot_for_pw = frame_slot.clone();
        let tele_for_pw = telemetry.clone();
        let pw_thread = thread::Builder::new()
            .name("waytuber-portal-cam".to_string())
            .spawn(move || {
                if let Err(err) = run_capture_loop(fd, tele_for_pw.clone(), slot_for_pw, rx) {
                    tracing::warn!("Portal camera capture loop stopped: {err:#}");
                }
                tele_for_pw.active.store(false, Ordering::Relaxed);
                tele_for_pw.update(FaceTrackingSample::default());
            })?;

        Ok(Self {
            sender: tx,
            pw_thread: Some(pw_thread),
            tracker_thread: Some(tracker_thread),
            frame_slot,
            telemetry,
        })
    }

    pub fn telemetry(&self) -> &Arc<PortalCameraTelemetry> {
        &self.telemetry
    }

    pub fn stop(mut self) {
        let _ = self.sender.send(CaptureCommand::Shutdown);
        self.frame_slot.close();
        if let Some(handle) = self.pw_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.tracker_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PortalCameraHandle {
    fn drop(&mut self) {
        let _ = self.sender.send(CaptureCommand::Shutdown);
        self.frame_slot.close();
        if let Some(handle) = self.pw_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.tracker_thread.take() {
            let _ = handle.join();
        }
    }
}

fn find_tracker_script() -> Option<PathBuf> {
    let candidates = [
        std::env::var("WAYTUBER_TRACKER_BIN").ok().map(PathBuf::from),
        Some(PathBuf::from("/usr/local/libexec/waytuber-face-tracker")),
        Some(PathBuf::from("scripts/waytuber-face-tracker.py")),
    ];
    candidates.into_iter().flatten().find(|p| p.is_file())
}

fn run_face_tracker_worker(slot: Arc<LatestFrameSlot>, telemetry: Arc<PortalCameraTelemetry>) {
    let Some(script) = find_tracker_script() else {
        tracing::warn!("waytuber-face-tracker script not found; face blendshape tracking disabled");
        return;
    };

    let mut child = match Command::new("python3")
        .arg(&script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
    {
        Ok(c) => c,
        Err(err) => {
            tracing::error!("failed to spawn MediaPipe face tracker ({}): {err}", script.display());
            return;
        }
    };

    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        return;
    };
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        return;
    };
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    tracing::info!(script = %script.display(), "MediaPipe 52-blendshape face tracker started");

    while let Some((w, h, rgb)) = slot.take() {
        let mut hdr = [0u8; 8];
        hdr[0..4].copy_from_slice(&w.to_le_bytes());
        hdr[4..8].copy_from_slice(&h.to_le_bytes());
        if stdin.write_all(&hdr).is_err()
            || stdin.write_all(&rgb).is_err()
            || stdin.flush().is_err()
        {
            break;
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                if let Ok(sample) = serde_json::from_str::<FaceTrackingSample>(&line) {
                    telemetry.update(sample);
                }
            }
        }
    }

    drop(stdin);
    let _ = child.kill();
    let _ = child.wait();
}

fn run_capture_loop(
    fd: OwnedFd,
    telemetry: Arc<PortalCameraTelemetry>,
    frame_slot: Arc<LatestFrameSlot>,
    rx: pw::channel::Receiver<CaptureCommand>,
) -> Result<()> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextBox::new(mainloop.loop_(), None)?;
    let core = context.connect_fd(fd, None)?;

    let target_serial = Rc::new(std::cell::RefCell::new(None::<String>));
    let target_cb = target_serial.clone();
    let registry = core.get_registry()?;
    let _reg_listener = registry
        .add_listener_local()
        .global(move |global| {
            if target_cb.borrow().is_some() {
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
                let target = props
                    .get("object.serial")
                    .or_else(|| props.get("node.name"))
                    .map(String::from);
                tracing::info!(
                    node_id = global.id,
                    target = ?target,
                    name = props.get("node.description").unwrap_or("unknown"),
                    "selected physical camera via Camera portal"
                );
                *target_cb.borrow_mut() = target;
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

    let mut props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Video",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Camera",
        *pw::keys::NODE_NAME => "waytuber-portal-tracker",
        *pw::keys::APP_NAME => "Waytuber",
    };
    if let Some(target) = target_serial.borrow().as_deref() {
        props.insert("target.object", target);
    }

    let stream = pw::stream::StreamBox::new(&core, "waytuber-portal-tracker", props)?;
    let width_cell = Rc::new(Cell::new(640u32));
    let height_cell = Rc::new(Cell::new(480u32));
    let format_cell = Rc::new(Cell::new(spa::param::video::VideoFormat::YUY2));
    let width_cb = width_cell.clone();
    let height_cb = height_cell.clone();
    let format_cb = format_cell.clone();
    let tele_state = telemetry.clone();

    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(move |_, _, _, new| {
            tracing::info!(state = ?new, "Portal camera tracker stream state changed");
            tele_state
                .active
                .store(matches!(new, pw::stream::StreamState::Streaming), Ordering::Relaxed);
        })
        .param_changed(move |stream, _, id, param| {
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
                    format_cb.set(info.format());
                    tracing::info!(
                        width = s.width,
                        height = s.height,
                        format = ?info.format(),
                        "Portal camera tracker format negotiated"
                    );
                    let buf_pod = build_capture_buffers_pod();
                    let mut params = [Pod::from_bytes(&buf_pod).expect("valid capture buffers pod")];
                    let _ = stream.update_params(&mut params);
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
            let fmt = format_cell.get();
            if let Some((dw, dh, rgb)) = convert_to_downsampled_rgb(raw, w, h, fmt) {
                frame_slot.publish(dw, dh, rgb);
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
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoFramerate,
            Choice,
            Range,
            Fraction,
            spa::utils::Fraction { num: 30, denom: 1 },
            spa::utils::Fraction { num: 1, denom: 1 },
            spa::utils::Fraction { num: 60, denom: 1 }
        )
    );
    let pod_bytes = PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .expect("serializing portal capture format pod")
        .0
        .into_inner();
    let mut params = [Pod::from_bytes(&pod_bytes).expect("valid portal capture pod")];

    stream.connect(
        spa::utils::Direction::Input,
        None,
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

fn convert_to_downsampled_rgb(
    raw: &[u8],
    w: usize,
    h: usize,
    fmt: spa::param::video::VideoFormat,
) -> Option<(u32, u32, Vec<u8>)> {
    if w < 16 || h < 16 {
        return None;
    }
    let step = if w >= 640 { 2 } else { 1 };
    let dw = w / step;
    let dh = h / step;
    let mut rgb = Vec::with_capacity(dw * dh * 3);

    match fmt {
        spa::param::video::VideoFormat::YUY2 => {
            if raw.len() < w * h * 2 {
                return None;
            }
            for y in (0..h).step_by(step).take(dh) {
                let row = y * w * 2;
                for x in (0..w).step_by(step).take(dw) {
                    let pair = row + (x & !1) * 2;
                    let y_val = if x & 1 == 0 {
                        raw[pair] as i32
                    } else {
                        raw[pair + 2] as i32
                    };
                    let u_val = raw[pair + 1] as i32 - 128;
                    let v_val = raw[pair + 3] as i32 - 128;
                    let c = (y_val - 16).max(0);
                    let r = ((298 * c + 409 * v_val + 128) >> 8).clamp(0, 255) as u8;
                    let g = ((298 * c - 100 * u_val - 208 * v_val + 128) >> 8).clamp(0, 255) as u8;
                    let b = ((298 * c + 516 * u_val + 128) >> 8).clamp(0, 255) as u8;
                    rgb.extend_from_slice(&[r, g, b]);
                }
            }
        }
        spa::param::video::VideoFormat::RGBA | spa::param::video::VideoFormat::RGBx => {
            if raw.len() < w * h * 4 {
                return None;
            }
            for y in (0..h).step_by(step).take(dh) {
                for x in (0..w).step_by(step).take(dw) {
                    let idx = (y * w + x) * 4;
                    rgb.extend_from_slice(&[raw[idx], raw[idx + 1], raw[idx + 2]]);
                }
            }
        }
        _ => {
            if raw.len() < w * h * 4 {
                return None;
            }
            for y in (0..h).step_by(step).take(dh) {
                for x in (0..w).step_by(step).take(dw) {
                    let idx = (y * w + x) * 4;
                    rgb.extend_from_slice(&[raw[idx + 2], raw[idx + 1], raw[idx]]);
                }
            }
        }
    }
    Some((dw as u32, dh as u32, rgb))
}

fn build_capture_buffers_pod() -> Vec<u8> {
    let data_types = (1 << spa::buffer::DataType::MemPtr.as_raw())
        | (1 << spa::buffer::DataType::MemFd.as_raw())
        | (1 << spa::buffer::DataType::DmaBuf.as_raw());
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
                key: spa::sys::SPA_PARAM_BUFFERS_dataType,
                flags: spa::pod::PropertyFlags::empty(),
                value: spa::pod::Value::Int(data_types),
            },
        ],
    };
    PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .expect("serializing capture buffers pod")
        .0
        .into_inner()
}
