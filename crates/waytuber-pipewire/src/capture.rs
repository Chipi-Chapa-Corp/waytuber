use anyhow::{Context, Result};
use pipewire as pw;
use pw::loop_::Timeout;
use pw::spa;
use spa::pod::Pod;
use spa::pod::serialize::PodSerializer;
use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Cursor, ErrorKind, Write};
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use waytuber_core::{FaceTrackingSample, Tracker};

const SAMPLE_STALE_TIMEOUT: Duration = Duration::from_millis(1500);
const SOONEST: f32 = 0.75;
const LATEST: f32 = 1.35;
const TEMPO: f32 = 0.1;
const RENDERING: f32 = 0.5;
const SLOW_START: Duration = Duration::from_secs(5);
const STALLED: Duration = Duration::from_secs(1);
const CHECKING: Duration = Duration::from_millis(250);
const RETRY: Duration = Duration::from_millis(500);
const HOPELESS: usize = 30;
const SLOWING: f32 = 1.2;

pub struct PortalCameraTelemetry {
    active: AtomicBool,
    debug_enabled: AtomicBool,
    frame_capture_enabled: AtomicBool,
    watched: AtomicBool,
    latest: Mutex<TrackedFrame>,
    before: Mutex<FaceTrackingSample>,
    interval: Mutex<Duration>,
    last_sample_at: Mutex<Option<Instant>>,
    arrival: Condvar,
    active_device: Mutex<Option<String>>,
    operator: Mutex<Option<pw::channel::Sender<CaptureCommand>>>,
}

pub type RgbFrame = (u32, u32, Vec<u8>);

#[derive(Clone, Default)]
pub struct TrackedFrame {
    pub sample: FaceTrackingSample,
    pub image: Option<Arc<RgbFrame>>,
    pub filmed: Option<Instant>,
}

impl PortalCameraTelemetry {
    pub fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            debug_enabled: AtomicBool::new(false),
            frame_capture_enabled: AtomicBool::new(false),
            watched: AtomicBool::new(false),
            latest: Mutex::new(TrackedFrame::default()),
            before: Mutex::new(FaceTrackingSample::default()),
            interval: Mutex::new(Duration::ZERO),
            last_sample_at: Mutex::new(None),
            arrival: Condvar::new(),
            active_device: Mutex::new(None),
            operator: Mutex::new(None),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    fn is_sample_fresh(&self) -> bool {
        self.is_active()
            && self
                .last_sample_at
                .lock()
                .ok()
                .and_then(|g| *g)
                .is_some_and(|t| t.elapsed() < SAMPLE_STALE_TIMEOUT)
    }

    pub fn face_detected(&self) -> bool {
        if !self.is_sample_fresh() {
            return false;
        }
        self.latest.lock().map(|g| g.sample.detected).unwrap_or(false)
    }

    pub fn set_watched(&self, watched: bool) {
        if self.watched.swap(watched, Ordering::Relaxed) != watched
            && let Some(operator) = self.operator.lock().expect("camera operator lock").as_ref()
        {
            let _ = operator.send(CaptureCommand::Film(watched));
        }
    }

    fn is_watched(&self) -> bool {
        self.watched.load(Ordering::Relaxed)
    }

    pub fn set_debug_enabled(&self, enabled: bool) {
        self.debug_enabled.store(enabled, Ordering::Relaxed);
        self.drop_unwanted_image();
    }

    pub fn set_frame_capture_enabled(&self, enabled: bool) {
        self.frame_capture_enabled.store(enabled, Ordering::Relaxed);
        self.drop_unwanted_image();
    }

    fn drop_unwanted_image(&self) {
        if !self.wants_frame()
            && let Ok(mut guard) = self.latest.lock()
        {
            guard.image = None;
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

    pub fn latest(&self, period: Duration) -> TrackedFrame {
        if !self.is_sample_fresh() {
            return TrackedFrame::default();
        }
        let seen = self.last_sample_at.lock().expect("camera sample lock");
        let latest = self.latest.lock().expect("camera sample lock").clone();
        match (*seen, self.slow_interval(period)) {
            (Some(at), Some(interval)) if latest.image.is_none() => {
                let share = at.elapsed().div_duration_f32(interval).min(1.0);
                let before = self.before.lock().expect("camera sample lock");
                TrackedFrame {
                    sample: FaceTrackingSample::between(&before, &latest.sample, share),
                    ..latest
                }
            }
            _ => latest,
        }
    }

    fn slow_interval(&self, period: Duration) -> Option<Duration> {
        let interval = *self.interval.lock().expect("camera sample lock");
        (interval > period.mul_f32(LATEST)).then_some(interval)
    }

    fn update(&self, sample: FaceTrackingSample, image: RgbFrame, filmed: Instant) {
        let image = self.wants_frame().then(|| Arc::new(image));
        let mut seen = self.last_sample_at.lock().expect("camera sample lock");
        let now = Instant::now();
        if let Some(at) = seen.replace(now).filter(|at| now - *at < SAMPLE_STALE_TIMEOUT) {
            let mut interval = self.interval.lock().expect("camera sample lock");
            *interval = interval.mul_f32(1.0 - TEMPO) + (now - at).mul_f32(TEMPO);
        }
        let mut latest = self.latest.lock().expect("camera sample lock");
        let shown = std::mem::replace(&mut *latest, TrackedFrame { sample, image, filmed: Some(filmed) });
        *self.before.lock().expect("camera sample lock") = shown.sample;
        self.arrival.notify_all();
    }

    pub fn await_show_time(&self, started: Instant, period: Duration) {
        if self.slow_interval(period).is_some() {
            let due = started + period.mul_f32(RENDERING);
            thread::sleep(due.saturating_duration_since(Instant::now()));
        }
    }

    pub fn soonest_after(last: Instant, period: Duration) -> Instant {
        last + period.mul_f32(SOONEST)
    }

    pub fn await_frame_time(&self, last: Instant, period: Duration) {
        thread::sleep(Self::soonest_after(last, period).saturating_duration_since(Instant::now()));
        let keeps_up = self.is_sample_fresh() && self.slow_interval(period).is_none();
        let patience = if keeps_up { LATEST } else { 1.0 };
        let wait = (last + period.mul_f32(patience)).saturating_duration_since(Instant::now());
        let seen = self.last_sample_at.lock().expect("camera sample lock");
        let _ = self
            .arrival
            .wait_timeout_while(seen, wait, |at| !keeps_up || at.is_none_or(|at| at <= last));
    }

    fn clear_sample(&self) {
        if let Ok(mut guard) = self.latest.lock() {
            *guard = TrackedFrame::default();
        }
        if let Ok(mut ts) = self.last_sample_at.lock() {
            *ts = None;
        }
    }

    fn set_active_device(&self, dev: Option<String>) {
        if let Ok(mut guard) = self.active_device.lock() {
            *guard = dev;
        }
    }
}

impl Default for PortalCameraTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

struct LatestFrameSlot {
    data: Mutex<Option<(RgbFrame, Instant)>>,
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

    fn publish(&self, frame: RgbFrame, filmed: Instant) {
        if let Ok(mut guard) = self.data.lock() {
            *guard = Some((frame, filmed));
            self.ready.notify_one();
        }
    }

    fn take(&self) -> Option<(RgbFrame, Instant)> {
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
        let _waiting = self.data.lock();
        self.shutdown.store(true, Ordering::Release);
        self.ready.notify_all();
    }
}

enum CaptureCommand {
    Film(bool),
    Shutdown,
}

pub type NativeTrackerFactory = Box<dyn Fn() -> Option<Box<dyn Tracker>> + Send>;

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
        Self::start_from_portal_fd_with_tracker(fd, telemetry, preferred_device, None)
    }

    pub fn start_from_portal_fd_with_tracker(
        fd: OwnedFd,
        telemetry: Arc<PortalCameraTelemetry>,
        preferred_device: Option<String>,
        native_factory: Option<NativeTrackerFactory>,
    ) -> Result<Self> {
        crate::init_pipewire();
        let (tx, rx) = pw::channel::channel::<CaptureCommand>();
        let frame_slot = Arc::new(LatestFrameSlot::new());

        let slot_for_tracker = frame_slot.clone();
        let tele_for_tracker = telemetry.clone();
        let tracker_thread = thread::Builder::new()
            .name("waytuber-face-tracker".to_string())
            .spawn(move || {
                match native_factory.and_then(|factory| Some((factory()?, factory))) {
                    Some((tracker, factory)) => {
                        run_native_tracker(tracker, factory, &slot_for_tracker, &tele_for_tracker);
                    }
                    None => run_face_tracker_worker(slot_for_tracker, tele_for_tracker),
                }
            })?;

        *telemetry.operator.lock().expect("camera operator lock") = Some(tx.clone());
        let slot_for_pw = frame_slot.clone();
        let tele_for_pw = telemetry.clone();
        let pw_thread = thread::Builder::new()
            .name("waytuber-portal-cam".to_string())
            .spawn(move || {
                if let Err(err) = run_capture_loop(
                    fd,
                    tele_for_pw.clone(),
                    slot_for_pw.clone(),
                    rx,
                    preferred_device,
                ) {
                    tracing::warn!("Portal camera capture loop stopped: {err:#}");
                }
                tele_for_pw.active.store(false, Ordering::Relaxed);
                tele_for_pw.set_active_device(None);
                tele_for_pw.clear_sample();
                slot_for_pw.close();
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

fn run_native_tracker(
    tracker: Box<dyn Tracker>,
    factory: NativeTrackerFactory,
    slot: &LatestFrameSlot,
    telemetry: &PortalCameraTelemetry,
) {
    tracing::info!("native Rust ONNX face/hand/body tracker active (0% Python)");
    let (mut tracker, mut failures) = (Some(tracker), 0);
    let mut shown = VecDeque::new();
    let mut tempo = Tempo::default();
    while let Some(((w, h, rgb), filmed)) = slot.take() {
        let next = tempo.next_after(filmed);
        let watched = tracker.as_mut().context("there is no tracker").and_then(|tracker| {
            tracker.show(w, h, &rgb, filmed)?;
            shown.push_back(((w, h, rgb), filmed));
            Ok(tracker)
        });
        let told = watched.and_then(|tracker| {
            while !shown.is_empty() {
                let told = tracker.tell(next, telemetry.debug_enabled());
                if matches!(told, Ok(None)) {
                    break;
                }
                let frame = shown.pop_front();
                if let Some((sample, (image, filmed))) = told?.zip(frame) {
                    failures = 0;
                    telemetry.update(sample, image, filmed);
                }
            }
            Ok(())
        });
        if let Err(err) = told {
            tracing::warn!("native sigrid tracker frame error: {err:#}");
            failures += 1;
        }
        if failures == HOPELESS {
            tracing::warn!("the tracker keeps failing; loading it again");
            failures = 0;
            shown.clear();
            drop(tracker.take());
            tracker = factory();
        }
    }
}

#[derive(Default)]
struct Tempo {
    last: Option<Instant>,
    period: Option<Duration>,
}

impl Tempo {
    fn next_after(&mut self, filmed: Instant) -> Option<Instant> {
        let since = self.last.replace(filmed).map(|last| filmed - last);
        self.period = since.map(|since| self.period.map_or(since, |period| since.min(period.mul_f32(SLOWING))));
        self.period.map(|period| filmed + period)
    }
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

    while let Some(((w, h, rgb), filmed)) = slot.take() {
        let debug_on = telemetry.debug_enabled();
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
                    telemetry.update(sample, (w, h, rgb), filmed);
                }
            }
        }
    }

    drop(stdin);
    let _ = child.kill();
    let _ = child.wait();
}

#[derive(Clone)]
struct CameraCandidate {
    node_id: u32,
    serial: Option<String>,
    name: String,
    description: String,
    priority: i32,
}

impl CameraCandidate {
    fn target(&self) -> &str {
        self.serial.as_deref().unwrap_or(&self.name)
    }
}

fn run_capture_loop(
    fd: OwnedFd,
    telemetry: Arc<PortalCameraTelemetry>,
    frame_slot: Arc<LatestFrameSlot>,
    rx: pw::channel::Receiver<CaptureCommand>,
    preferred_device: Option<String>,
) -> Result<()> {
    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let core = context.connect_fd_rc(fd, None)?;

    let stopped = Rc::new(Cell::new(false));
    let stopped_cmd = stopped.clone();
    let mainloop_weak = mainloop.downgrade();
    let filming: Rc<RefCell<Option<pw::stream::StreamRc>>> = Rc::default();
    let filming_cmd = filming.clone();
    let _receiver = rx.attach(mainloop.loop_(), move |cmd| match cmd {
        CaptureCommand::Film(watched) => {
            if let Some(Err(err)) = filming_cmd.borrow().as_ref().map(|camera| camera.set_active(watched)) {
                tracing::warn!("could not switch the physical camera: {err}");
            }
        }
        CaptureCommand::Shutdown => {
            stopped_cmd.set(true);
            if let Some(ml) = mainloop_weak.upgrade() {
                ml.quit();
            }
        }
    });

    let ml_core = mainloop.downgrade();
    let stopped_core = stopped.clone();
    let _core_err_listener = core
        .add_listener_local()
        .error(move |id, seq, res, msg| {
            let gone = std::io::Error::from_raw_os_error(-res).kind() == ErrorKind::BrokenPipe;
            if id != 0 || !gone {
                tracing::debug!(id, seq, res, msg, "Portal camera PipeWire object error");
            } else {
                tracing::warn!(msg, "PipeWire is gone");
                stopped_core.set(true);
                if let Some(ml) = ml_core.upgrade() {
                    ml.quit();
                }
            }
        })
        .register();

    let candidates = Rc::new(RefCell::new(Vec::<CameraCandidate>::new()));
    let (candidates_cb, candidates_gone) = (candidates.clone(), candidates.clone());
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
        .global_remove(move |id| candidates_gone.borrow_mut().retain(|camera| camera.node_id != id))
        .register();
    let wait = |patience| mainloop.loop_().iterate(patience);

    while !stopped.get() {
        while candidates.borrow().is_empty() {
            if stopped.get() {
                return Ok(());
            }
            wait(Timeout::Infinite);
        }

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
        while !done.get() && !stopped.get() {
            wait(Timeout::Infinite);
        }

        let Some(camera) = best_camera(&candidates.borrow(), preferred_device.as_deref()) else {
            continue;
        };
        tracing::info!(
            node_id = camera.node_id,
            target = %camera.target(),
            name = %camera.description,
            "selected physical camera via Camera portal"
        );
        film(&mainloop, &core, &camera, &filming, &telemetry, &frame_slot)?;
        filming.replace(None);
        telemetry.active.store(false, Ordering::Relaxed);
        telemetry.set_active_device(None);
        telemetry.clear_sample();
        let lost_at = Instant::now();
        while !stopped.get() && lost_at.elapsed() < RETRY {
            wait(Timeout::Finite(RETRY.saturating_sub(lost_at.elapsed())));
        }
    }
    Ok(())
}

fn best_camera(cameras: &[CameraCandidate], preferred: Option<&str>) -> Option<CameraCandidate> {
    let wanted = preferred.map(str::trim);
    let chosen = cameras.iter().find(|camera| {
        wanted.is_some_and(|wanted| {
            camera.name == wanted
                || camera.serial.as_deref() == Some(wanted)
                || camera.description.eq_ignore_ascii_case(wanted)
        })
    });
    chosen
        .or_else(|| cameras.iter().min_by_key(|camera| (Reverse(camera.priority), camera.node_id)))
        .cloned()
}

fn film(
    mainloop: &pw::main_loop::MainLoopRc,
    core: &pw::core::CoreRc,
    camera: &CameraCandidate,
    filming: &RefCell<Option<pw::stream::StreamRc>>,
    telemetry: &Arc<PortalCameraTelemetry>,
    frame_slot: &Arc<LatestFrameSlot>,
) -> Result<()> {
    let props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Video",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Camera",
        *pw::keys::NODE_NAME => "waytuber-portal-tracker",
        *pw::keys::APP_NAME => "Waytuber",
        "target.object" => camera.target(),
        "node.dont-fallback" => "true",
        "node.dont-reconnect" => "true",
    };
    telemetry.set_active_device(Some(camera.description.clone()));

    let stream = pw::stream::StreamRc::new(core.clone(), "waytuber-portal-tracker", props)?;
    let width_cell = Rc::new(Cell::new(1280u32));
    let height_cell = Rc::new(Cell::new(720u32));
    let format_cell = Rc::new(Cell::new(spa::param::video::VideoFormat::YUY2));
    let mjpg_cell = Rc::new(Cell::new(false));
    let width_cb = width_cell.clone();
    let height_cb = height_cell.clone();
    let format_cb = format_cell.clone();
    let mjpg_cb = mjpg_cell.clone();
    let tele_state = telemetry.clone();
    let tele_wd = telemetry.clone();
    let frame_slot = frame_slot.clone();
    let seen_connected = Rc::new(Cell::new(false));
    let seen_connected_cb = seen_connected.clone();
    let last_frame_at = Rc::new(Cell::new(Instant::now()));
    let last_frame_proc = last_frame_at.clone();
    let last_frame_wd = last_frame_at.clone();
    let rolling = Rc::new(Cell::new(false));
    let (rolling_state, rolling_wd) = (rolling.clone(), rolling.clone());
    let ml_state = mainloop.downgrade();

    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(move |_, _, _, new| {
            tracing::info!(state = ?new, "Portal camera tracker stream state changed");
            let is_streaming = matches!(new, pw::stream::StreamState::Streaming);
            tele_state.active.store(is_streaming, Ordering::Relaxed);
            match new {
                pw::stream::StreamState::Connecting | pw::stream::StreamState::Paused => {
                    seen_connected_cb.set(true);
                }
                pw::stream::StreamState::Streaming => {
                    seen_connected_cb.set(true);
                    last_frame_at.set(Instant::now());
                    rolling_state.set(false);
                }
                pw::stream::StreamState::Error(_) => {
                    tele_state.clear_sample();
                    if let Some(ml) = ml_state.upgrade() {
                        ml.quit();
                    }
                }
                pw::stream::StreamState::Unconnected if seen_connected_cb.get() => {
                    tele_state.clear_sample();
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
            while let Some(newer) = stream.dequeue_buffer() {
                buffer = newer;
            }
            let filmed = Instant::now();
            last_frame_proc.set(filmed);
            rolling.set(true);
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
                    if let Some(frame) = decode_mjpg_to_rgb(&raw[offset..end]) {
                        frame_slot.publish(frame, filmed);
                    }
                }
                return;
            }
            let w = width_cell.get() as usize;
            let h = height_cell.get() as usize;
            let fmt = format_cell.get();
            if let Some(frame) = convert_to_downsampled_rgb(raw, w, h, fmt) {
                frame_slot.publish(frame, filmed);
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
        pw::stream::StreamFlags::AUTOCONNECT
            | pw::stream::StreamFlags::MAP_BUFFERS
            | pw::stream::StreamFlags::INACTIVE,
        &mut params,
    )?;

    let ml_wd = mainloop.downgrade();
    stream.set_active(telemetry.is_watched())?;
    filming.replace(Some(stream.clone()));
    let watchdog = mainloop.loop_().add_timer(move |_| {
        if !tele_wd.is_watched() {
            last_frame_wd.set(Instant::now());
            rolling_wd.set(false);
        }
        let patience = if rolling_wd.get() { STALLED } else { SLOW_START };
        if last_frame_wd.get().elapsed() > patience {
            tracing::warn!(?patience, "Portal camera stalled; triggering reconnect");
            if let Some(ml) = ml_wd.upgrade() {
                ml.quit();
            }
        }
    });
    watchdog.update_timer(Some(CHECKING), Some(CHECKING)).into_result()?;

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
    let step = if w > 1280 { 2 } else { 1 };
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
    let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(jpeg));
    decoder.decode_headers().ok()?;
    let (w, h) = decoder.dimensions()?;
    let raw = decoder.decode().ok()?;
    if raw.len() == w * h * 3 {
        return Some((w as u32, h as u32, raw));
    }
    let img = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
        .ok()?
        .to_rgb8();
    Some((img.width(), img.height(), img.into_raw()))
}

fn build_capture_buffers_pod() -> Vec<u8> {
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
        .expect("serializing capture buffers pod")
        .0
        .into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slow_camera_still_moves_on_every_shown_frame() {
        const PERIOD: Duration = Duration::from_millis(33);
        const SAMPLES: usize = 60;
        let telemetry = Arc::new(PortalCameraTelemetry::new());
        telemetry.active.store(true, Ordering::Relaxed);
        let camera = telemetry.clone();
        let filming = thread::spawn(move || {
            for number in 0..SAMPLES {
                let sample = FaceTrackingSample {
                    detected: true,
                    head_yaw: number as f32,
                    ..Default::default()
                };
                camera.update(sample, (0, 0, Vec::new()), Instant::now());
                thread::sleep(Duration::from_millis(66));
            }
        });
        let (mut last, mut shown) = (Instant::now(), Vec::new());
        while !filming.is_finished() {
            telemetry.await_frame_time(last, PERIOD);
            let now = Instant::now();
            shown.push((now - last, telemetry.latest(PERIOD).sample.head_yaw));
            last = now;
        }
        filming.join().unwrap();
        let settled = &shown[shown.len() / 2..shown.len() - 3];
        for pair in settled.windows(2) {
            let step = pair[1].1 - pair[0].1;
            assert!((0.3..0.7).contains(&step), "{settled:?}");
        }
        let late = settled.iter().filter(|(gap, _)| *gap >= Duration::from_millis(40)).count();
        assert!(late <= 1, "{settled:?}");
    }

    #[test]
    fn a_tracker_slower_than_the_camera_misses_no_frame() {
        const PERIOD: Duration = Duration::from_millis(20);
        const AT_ONCE: usize = 3;
        const FRAMES: usize = 40;
        struct Slow {
            shown: VecDeque<Instant>,
            told: Arc<Mutex<Vec<Instant>>>,
        }
        impl Tracker for Slow {
            fn show(&mut self, _: u32, _: u32, _: &[u8], filmed: Instant) -> Result<()> {
                self.shown.push_back(filmed);
                Ok(())
            }

            fn tell(&mut self, until: Option<Instant>, _: bool) -> Result<Option<FaceTrackingSample>> {
                let filmed = self.shown.pop_front().context("nothing was shown")?;
                let ready = filmed + PERIOD * 2;
                if let Some(until) = until.filter(|until| *until < ready && self.shown.len() + 1 < AT_ONCE) {
                    self.shown.push_front(filmed);
                    thread::sleep(until.saturating_duration_since(Instant::now()));
                    return Ok(None);
                }
                thread::sleep(ready.saturating_duration_since(Instant::now()));
                self.told.lock().unwrap().push(filmed);
                Ok(Some(FaceTrackingSample::default()))
            }
        }
        let told = Arc::new(Mutex::new(Vec::new()));
        let slow = Box::new(Slow { shown: VecDeque::new(), told: told.clone() });
        let slot = Arc::new(LatestFrameSlot::new());
        let publisher = slot.clone();
        let camera = thread::spawn(move || {
            for _ in 0..FRAMES {
                publisher.publish((1, 1, vec![0; 3]), Instant::now());
                thread::sleep(PERIOD);
            }
            publisher.close();
        });
        run_native_tracker(slow, Box::new(|| None), &slot, &PortalCameraTelemetry::new());
        camera.join().unwrap();
        let told = told.lock().unwrap();
        assert!(told.is_sorted());
        assert!(told.len() >= FRAMES - AT_ONCE, "{} of {FRAMES} frames", told.len());
    }

    #[test]
    fn a_broken_tracker_is_replaced_only_after_it_is_gone() {
        let held = Arc::new(());
        struct Fake {
            _held: Arc<()>,
            broken: bool,
        }
        impl Tracker for Fake {
            fn show(&mut self, _: u32, _: u32, _: &[u8], _: Instant) -> Result<()> {
                Ok(())
            }

            fn tell(&mut self, _: Option<Instant>, _: bool) -> Result<Option<FaceTrackingSample>> {
                anyhow::ensure!(!self.broken, "broken");
                Ok(Some(FaceTrackingSample::default()))
            }
        }
        let make = |held: Arc<()>, broken: bool| -> Box<dyn Tracker> { Box::new(Fake { _held: held, broken }) };
        let broken = make(held.clone(), true);
        let factory: NativeTrackerFactory =
            Box::new(move || (Arc::strong_count(&held) == 1).then(|| make(held.clone(), false)));
        let (slot, telemetry) = (&LatestFrameSlot::new(), &PortalCameraTelemetry::new());
        thread::scope(|scope| {
            scope.spawn(move || run_native_tracker(broken, factory, slot, telemetry));
            let started = Instant::now();
            while telemetry.last_sample_at.lock().unwrap().is_none() {
                assert!(started.elapsed() < Duration::from_secs(5), "the tracker never came back");
                slot.publish((0, 0, Vec::new()), Instant::now());
                thread::sleep(Duration::from_millis(1));
            }
            slot.close();
        });
    }

    #[test]
    fn every_tracked_frame_is_shown_once_and_right_away() {
        const SAMPLES: usize = 30;
        const PERIOD: Duration = Duration::from_millis(33);
        let telemetry = Arc::new(PortalCameraTelemetry::new());
        telemetry.active.store(true, Ordering::Relaxed);
        telemetry.update(FaceTrackingSample::default(), (0, 0, Vec::new()), Instant::now());
        let camera = telemetry.clone();
        let filming = thread::spawn(move || {
            for number in 1..=SAMPLES {
                thread::sleep(Duration::from_millis(if number % 2 == 0 { 30 } else { 36 }));
                let sample = FaceTrackingSample { head_yaw: number as f32, ..Default::default() };
                camera.update(sample, (0, 0, Vec::new()), Instant::now());
            }
        });
        let (mut last, mut shown, mut ages) = (Instant::now(), Vec::new(), Vec::new());
        while !filming.is_finished() {
            telemetry.await_frame_time(last, PERIOD);
            last = Instant::now();
            shown.push(telemetry.latest(PERIOD).sample.head_yaw as usize);
            ages.push(telemetry.last_sample_at.lock().unwrap().unwrap().elapsed());
        }
        filming.join().unwrap();
        ages.sort();
        assert!(ages[ages.len() / 2] < Duration::from_millis(5), "{ages:?}");
        shown.dedup();
        assert!(shown.len() >= SAMPLES - 2, "{shown:?}");
    }

    #[test]
    fn a_camera_switched_on_after_a_pause_keeps_its_tempo() {
        let telemetry = PortalCameraTelemetry::new();
        let period = Duration::from_millis(33);
        telemetry.update(FaceTrackingSample::default(), (0, 0, Vec::new()), Instant::now());
        *telemetry.last_sample_at.lock().unwrap() = Instant::now().checked_sub(Duration::from_secs(60));
        telemetry.update(FaceTrackingSample::default(), (0, 0, Vec::new()), Instant::now());
        assert_eq!(telemetry.slow_interval(period), None);
    }

    #[test]
    fn closing_the_slot_always_wakes_the_tracker() {
        let (done, finished) = std::sync::mpsc::channel();
        thread::spawn(move || {
            for _ in 0..20_000 {
                let slot = Arc::new(LatestFrameSlot::new());
                let taker = slot.clone();
                let tracker = thread::spawn(move || while taker.take().is_some() {});
                slot.publish((1, 1, vec![0; 3]), Instant::now());
                slot.close();
                tracker.join().unwrap();
            }
            let _ = done.send(());
        });
        finished.recv_timeout(Duration::from_secs(60)).expect("the tracker sleeps for ever");
    }
}
