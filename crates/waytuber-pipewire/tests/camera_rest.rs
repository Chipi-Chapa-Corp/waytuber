use std::{
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use waytuber_core::{FaceTrackingSample, Tracker};
use waytuber_pipewire::{PortalCameraHandle, PortalCameraTelemetry, capture::NativeTrackerFactory};

const LONGER_THAN_A_STALL: Duration = Duration::from_secs(6);

struct Studio {
    folder: PathBuf,
    staff: Vec<Child>,
}

impl Studio {
    fn open(name: &str) -> Self {
        let folder = std::env::temp_dir().join(format!("waytuber-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut studio = Self { folder, staff: Vec::new() };
        studio.hire("pipewire", &[]);
        assert!(within(Duration::from_secs(5), || studio.door().is_some()));
        studio.hire("wireplumber", &["-p", "policy"]);
        studio.plug_webcam();
        studio
    }

    fn plug_webcam(&mut self) {
        self.hire(
            "gst-launch-1.0",
            &[
                "videotestsrc",
                "is-live=true",
                "!",
                "video/x-raw,format=YUY2,width=640,height=360,framerate=30/1",
                "!",
                "pipewiresink",
                "mode=provide",
                "use-bufferpool=false",
                "stream-properties=props,media.class=Video/Source,node.name=webcam",
            ],
        );
    }

    fn unplug_webcam(&mut self) {
        dismiss(self.staff.pop().unwrap());
    }

    fn signal_webcam(&self, signal: &str) {
        let webcam = self.staff.last().unwrap().id().to_string();
        assert!(Command::new("kill").args([signal, &webcam]).status().unwrap().success());
    }

    fn hire(&mut self, program: &str, tasks: &[&str]) {
        let folder: &Path = &self.folder;
        let worker = Command::new(program)
            .args(tasks)
            .env("XDG_RUNTIME_DIR", folder)
            .env("PIPEWIRE_RUNTIME_DIR", folder)
            .env("XDG_STATE_HOME", folder)
            .env("DBUS_SESSION_BUS_ADDRESS", "disabled:")
            .env_remove("PIPEWIRE_REMOTE")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap_or_else(|err| panic!("{program}: {err}"));
        self.staff.push(worker);
    }

    fn door(&self) -> Option<UnixStream> {
        UnixStream::connect(self.folder.join("pipewire-0")).ok()
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        self.staff.drain(..).rev().for_each(dismiss);
        std::fs::remove_dir_all(&self.folder).unwrap();
    }
}

fn dismiss(mut worker: Child) {
    worker.kill().unwrap();
    worker.wait().unwrap();
}

fn within(patience: Duration, mut done: impl FnMut() -> bool) -> bool {
    let started = Instant::now();
    while !done() {
        if started.elapsed() > patience {
            return false;
        }
        thread::sleep(Duration::from_millis(20));
    }
    true
}

fn open_camera(studio: &Studio, tracker: NativeTrackerFactory) -> (Arc<PortalCameraTelemetry>, PortalCameraHandle) {
    let telemetry = Arc::new(PortalCameraTelemetry::new());
    let door = studio.door().unwrap().into();
    let camera =
        PortalCameraHandle::start_from_portal_fd_with_tracker(door, telemetry.clone(), None, Some(tracker)).unwrap();
    assert!(within(Duration::from_secs(10), || telemetry.active_device().is_some()));
    (telemetry, camera)
}

struct Fake<F>(F);

impl<F: FnMut() -> anyhow::Result<FaceTrackingSample> + Send> Tracker for Fake<F> {
    fn show(&mut self, _: u32, _: u32, _: &[u8], _: Instant) -> anyhow::Result<()> {
        Ok(())
    }

    fn tell(&mut self, _: Option<Instant>, _: bool) -> anyhow::Result<Option<FaceTrackingSample>> {
        (self.0)().map(Some)
    }
}

fn counting(counter: &Arc<AtomicUsize>) -> NativeTrackerFactory {
    let counter = counter.clone();
    Box::new(move || {
        let counter = counter.clone();
        Some(Box::new(Fake(move || {
            counter.fetch_add(1, Ordering::Relaxed);
            Ok(FaceTrackingSample::default())
        })))
    })
}

#[test]
fn the_camera_films_only_while_somebody_watches() {
    let studio = Studio::open("rest");
    let filmed = Arc::new(AtomicUsize::new(0));
    let (telemetry, camera) = open_camera(&studio, counting(&filmed));
    thread::sleep(Duration::from_secs(1));
    assert_eq!(filmed.load(Ordering::Relaxed), 0);
    for _ in 0..2 {
        telemetry.set_watched(true);
        let before = filmed.load(Ordering::Relaxed);
        assert!(within(Duration::from_secs(5), || filmed.load(Ordering::Relaxed) > before + 10));
        telemetry.set_watched(false);
        assert!(within(Duration::from_secs(2), || !telemetry.is_active()));
        let after = filmed.load(Ordering::Relaxed);
        thread::sleep(LONGER_THAN_A_STALL);
        assert!(filmed.load(Ordering::Relaxed) <= after + 1);
        assert!(!camera.is_finished());
    }
    camera.stop();
}

#[test]
fn a_webcam_plugged_in_again_films_on() {
    let mut studio = Studio::open("replug");
    let filmed = Arc::new(AtomicUsize::new(0));
    let (telemetry, camera) = open_camera(&studio, counting(&filmed));
    telemetry.set_watched(true);
    for _ in 0..2 {
        let before = filmed.load(Ordering::Relaxed);
        assert!(within(Duration::from_secs(10), || filmed.load(Ordering::Relaxed) > before + 10));
        studio.unplug_webcam();
        assert!(within(Duration::from_secs(5), || telemetry.active_device().is_none()));
        studio.plug_webcam();
    }
    assert!(!camera.is_finished());
    camera.stop();
}

#[test]
fn a_webcam_that_froze_films_on() {
    let studio = Studio::open("frozen");
    let filmed = Arc::new(AtomicUsize::new(0));
    let (telemetry, camera) = open_camera(&studio, counting(&filmed));
    telemetry.set_watched(true);
    assert!(within(Duration::from_secs(10), || filmed.load(Ordering::Relaxed) > 10));
    studio.signal_webcam("-STOP");
    assert!(within(Duration::from_secs(4), || telemetry.active_device().is_none()));
    studio.signal_webcam("-CONT");
    let before = filmed.load(Ordering::Relaxed);
    assert!(within(LONGER_THAN_A_STALL * 2, || filmed.load(Ordering::Relaxed) > before + 10));
    camera.stop();
}

#[test]
fn a_tracker_that_keeps_failing_is_replaced() {
    let studio = Studio::open("failing");
    let loaded = Arc::new(AtomicUsize::new(0));
    let counter = loaded.clone();
    let (telemetry, camera) = open_camera(
        &studio,
        Box::new(move || {
            let healthy = counter.fetch_add(1, Ordering::Relaxed) > 0;
            Some(Box::new(Fake(move || {
                anyhow::ensure!(healthy, "broken");
                Ok(FaceTrackingSample { detected: true, ..Default::default() })
            })))
        }),
    );
    telemetry.set_watched(true);
    assert!(within(Duration::from_secs(15), || telemetry.face_detected()));
    assert_eq!(loaded.load(Ordering::Relaxed), 2);
    camera.stop();
}
