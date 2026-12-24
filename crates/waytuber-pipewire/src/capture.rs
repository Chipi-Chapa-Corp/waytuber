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
    debug_enabled: AtomicBool,
    frame_capture_enabled: AtomicBool,
    sample: Mutex<FaceTrackingSample>,
    active_device: Mutex<Option<String>>,
    debug_frame: Mutex<Option<Arc<(u32, u32, Vec<u8>)>>>,
}

impl PortalCameraTelemetry {
    pub fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            debug_enabled: AtomicBool::new(false),
            frame_capture_enabled: AtomicBool::new(false),
            sample: Mutex::new(FaceTrackingSample::default()),
            active_device: Mutex::new(None),
            debug_frame: Mutex::new(None),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn face_detected(&self) -> bool {
        self.sample.lock().map(|g| g.detected).unwrap_or(false)
    }

    pub fn set_debug_enabled(&self, enabled: bool) {
        self.debug_enabled.store(enabled, Ordering::Relaxed);
        if !enabled && !self.frame_capture_enabled.load(Ordering::Relaxed) {
            if let Ok(mut guard) = self.debug_frame.lock() {
                *guard = None;
            }
        }
    }

    pub fn set_frame_capture_enabled(&self, enabled: bool) {
        self.frame_capture_enabled.store(enabled, Ordering::Relaxed);
        if !enabled && !self.debug_enabled.load(Ordering::Relaxed) {
            if let Ok(mut guard) = self.debug_frame.lock() {
                *guard = None;
            }
        }
    }

    pub fn debug_enabled(&self) -> bool {
        self.debug_enabled.load(Ordering::Relaxed)
    }

    pub fn wants_frame(&self) -> bool {
        self.debug_enabled.load(Ordering::Relaxed)
            || self.frame_capture_enabled.load(Ordering::Relaxed)
    }

    pub fn active_device(&self) -> Option<String> {
        self.active_device.lock().ok().and_then(|g| g.clone())
    }

    pub fn latest_frame(&self) -> Option<Arc<(u32, u32, Vec<u8>)>> {
        self.debug_frame.lock().ok().and_then(|g| g.clone())
    }

    pub fn debug_frame(&self) -> Option<Arc<(u32, u32, Vec<u8>)>> {
        if !self.debug_enabled() {
            return None;
        }
        self.latest_frame()
    }

    pub fn sample(&self) -> FaceTrackingSample {
        self.sample.lock().map(|g| g.clone()).unwrap_or_default()
    }

    fn update(&self, next: FaceTrackingSample) {
        if let Ok(mut guard) = self.sample.lock() {
            *guard = next;
        }
    }

    fn set_active_device(&self, dev: Option<String>) {
        if let Ok(mut guard) = self.active_device.lock() {
            *guard = dev;
        }
    }

    fn update_debug_frame(&self, w: u32, h: u32, rgb: Vec<u8>) {
        if let Ok(mut guard) = self.debug_frame.try_lock() {
            *guard = Some(Arc::new((w, h, rgb)));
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
        preferred_device: Option<String>,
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
                if let Err(err) = run_capture_loop(
                    fd,
                    tele_for_pw.clone(),
                    slot_for_pw,
                    rx,
                    preferred_device,
                ) {
                    tracing::warn!("Portal camera capture loop stopped: {err:#}");
                }
                tele_for_pw.active.store(false, Ordering::Relaxed);
                tele_for_pw.set_active_device(None);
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

    pub fn is_finished(&self) -> bool {
        self.pw_thread.as_ref().is_none_or(|h| h.is_finished())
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
        let debug_on = telemetry.debug_enabled();
        if telemetry.wants_frame() {
            telemetry.update_debug_frame(w, h, rgb.clone());
        }
        let flags: u32 = if debug_on { 1 } else { 0 };
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(&w.to_le_bytes());
        hdr[4..8].copy_from_slice(&h.to_le_bytes());
        hdr[8..12].copy_from_slice(&flags.to_le_bytes());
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

struct CameraCandidate {
    node_id: u32,
    serial: Option<String>,
    name: String,
    description: String,
    priority: i32,
}

fn run_capture_loop(
    fd: OwnedFd,
    telemetry: Arc<PortalCameraTelemetry>,
    frame_slot: Arc<LatestFrameSlot>,
    rx: pw::channel::Receiver<CaptureCommand>,
    preferred_device: Option<String>,
) -> Result<()> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextBox::new(mainloop.loop_(), None)?;
    let core = context.connect_fd(fd, None)?;

    let candidates = Rc::new(std::cell::RefCell::new(Vec::<CameraCandidate>::new()));
    let candidates_cb = candidates.clone();
    let registry = core.get_registry()?;
    let _reg_listener = registry
        .add_listener_local()
        .global(move |global| {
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
                let name = props.get("node.name").unwrap_or("").to_string();
                let description = props.get("node.description").unwrap_or(&name).to_string();
                let serial = props.get("object.serial").map(String::from);
                let priority = props
                    .get("priority.session")
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(0);
                candidates_cb.borrow_mut().push(CameraCandidate {
                    node_id: global.id,
                    serial,
                    name,
                    description,
                    priority,
                });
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

    let chosen = {
        let mut list = candidates.borrow_mut();
        list.sort_by(|a, b| b.priority.cmp(&a.priority).then(a.node_id.cmp(&b.node_id)));
        let pref = preferred_device
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
        if let Some(p) = pref {
            list.iter()
                .find(|c| {
                    c.name == p
                        || c.serial.as_deref() == Some(p)
                        || c.description.eq_ignore_ascii_case(p)
                })
                .or_else(|| list.first())
                .map(|c| {
                    (
                        c.serial.clone().unwrap_or_else(|| c.name.clone()),
                        c.name.clone(),
                        c.description.clone(),
                        c.node_id,
                    )
                })
        } else {
            list.first().map(|c| {
                (
                    c.serial.clone().unwrap_or_else(|| c.name.clone()),
                    c.name.clone(),
                    c.description.clone(),
                    c.node_id,
                )
            })
        }
    };

    let mut props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Video",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Camera",
        *pw::keys::NODE_NAME => "waytuber-portal-tracker",
        *pw::keys::APP_NAME => "Waytuber",
    };
    if let Some((target, name, desc, node_id)) = chosen {
        tracing::info!(
            node_id,
            target = %target,
            name = %desc,
            "selected physical camera via Camera portal"
        );
        telemetry.set_active_device(Some(if desc.is_empty() { name } else { desc }));
        props.insert("target.object", target);
    }

    let stream = pw::stream::StreamBox::new(&core, "waytuber-portal-tracker", props)?;
    let width_cell = Rc::new(Cell::new(1280u32));
    let height_cell = Rc::new(Cell::new(720u32));
    let format_cell = Rc::new(Cell::new(spa::param::video::VideoFormat::YUY2));
    let mjpg_cell = Rc::new(Cell::new(false));
    let width_cb = width_cell.clone();
    let height_cb = height_cell.clone();
    let format_cb = format_cell.clone();
    let mjpg_cb = mjpg_cell.clone();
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
                let is_mjpg = spa::param::format_utils::parse_format(param)
                    .map(|(_, sub)| sub == spa::param::format::MediaSubtype::Mjpg)
                    .unwrap_or(false);
                mjpg_cb.set(is_mjpg);
                if is_mjpg {
                    tracing::info!("Portal camera tracker format negotiated format=MJPG");
                    let buf_pod = build_capture_buffers_pod();
                    let mut params = [Pod::from_bytes(&buf_pod).expect("valid capture buffers pod")];
                    let _ = stream.update_params(&mut params);
                } else {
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
            let chunk = datas[0].chunk();
            let offset = chunk.offset() as usize;
            let size = chunk.size() as usize;
            let Some(raw) = datas[0].data() else {
                return;
            };
            if mjpg_cell.get() {
                let end = offset.saturating_add(size).min(raw.len());
                if end > offset {
                    if let Some((dw, dh, rgb)) = decode_mjpg_to_rgb(&raw[offset..end]) {
                        frame_slot.publish(dw, dh, rgb);
                    }
                }
                return;
            }
            let w = width_cell.get() as usize;
            let h = height_cell.get() as usize;
            let fmt = format_cell.get();
            if let Some((dw, dh, rgb)) = convert_to_downsampled_rgb(raw, w, h, fmt) {
                frame_slot.publish(dw, dh, rgb);
            }
        })
        .register()?;

    let mjpg_obj = spa::pod::object!(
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
            spa::param::format::MediaSubtype::Mjpg
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoSize,
            Choice,
            Range,
            Rectangle,
            spa::utils::Rectangle {
                width: 1280,
                height: 720
            },
            spa::utils::Rectangle {
                width: 640,
                height: 360
            },
            spa::utils::Rectangle {
                width: 1920,
                height: 1080
            }
        ),
        spa::pod::property!(
            spa::param::format::FormatProperties::VideoFramerate,
            Choice,
            Range,
            Fraction,
            spa::utils::Fraction { num: 30, denom: 1 },
            spa::utils::Fraction { num: 15, denom: 1 },
            spa::utils::Fraction { num: 60, denom: 1 }
        )
    );
    let mjpg_pod_bytes = PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(mjpg_obj))
        .expect("serializing portal mjpg format pod")
        .0
        .into_inner();

    let raw_obj = spa::pod::object!(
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
                height: 360
            },
            spa::utils::Rectangle {
                width: 320,
                height: 180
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
            spa::utils::Fraction { num: 15, denom: 1 },
            spa::utils::Fraction { num: 60, denom: 1 }
        )
    );
    let raw_pod_bytes = PodSerializer::serialize(Cursor::new(Vec::new()), &spa::pod::Value::Object(raw_obj))
        .expect("serializing portal raw format pod")
        .0
        .into_inner();
    let mut params = [
        Pod::from_bytes(&mjpg_pod_bytes).expect("valid mjpg pod"),
        Pod::from_bytes(&raw_pod_bytes).expect("valid raw pod"),
    ];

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
    let step = if w >= 1280 { 2 } else { 1 };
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

fn decode_mjpg_to_rgb(jpeg: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
        .ok()?
        .to_rgb8();
    let w = img.width() as usize;
    let h = img.height() as usize;
    let raw = img.into_raw();
    if w >= 960 && h >= 540 {
        let dw = w / 2;
        let dh = h / 2;
        let mut out = Vec::with_capacity(dw * dh * 3);
        for y in 0..dh {
            let r0 = (y * 2) * w * 3;
            let r1 = (y * 2 + 1) * w * 3;
            for x in 0..dw {
                let c0 = x * 2 * 3;
                let c1 = (x * 2 + 1) * 3;
                for ch in 0..3 {
                    let sum = raw[r0 + c0 + ch] as u16
                        + raw[r0 + c1 + ch] as u16
                        + raw[r1 + c0 + ch] as u16
                        + raw[r1 + c1 + ch] as u16;
                    out.push((sum >> 2) as u8);
                }
            }
        }
        return Some((dw as u32, dh as u32, out));
    }
    Some((w as u32, h as u32, raw))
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
