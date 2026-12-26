pub mod arms;
pub mod body;
mod download;
pub mod face;
pub mod hands;
pub mod hold;
pub mod lids;
pub mod mimic;
mod mood;
pub mod net;
pub mod objects;
pub mod puppet;
mod seat;
pub mod tongue;
pub mod watch;

use self::{
    arms::Arms,
    face::{Anatomy, CENTRE, Marks, Person, Reader},
    hands::{Area, Hand},
    mimic::Mimic,
    net::{Engine, Image},
    objects::{Head, Lookout, Objects, Pace},
    puppet::{Mime, Puppet, SHAPES},
    tongue::Glimpse,
    watch::{Sight, Watch},
};
use crate::voice::vowels;
use anyhow::{Context, Result, anyhow};
use glam::{Quat, Vec2, Vec3};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use waytuber_core::{
    CalibrationCheckItem, CalibrationState, FaceTrackingSample, GAZE_REACH, HandPose, ObjectsConfig, Thing, Tracker,
    types::{FaceCropAnchors, TrackingDebugData},
};

const TARGET_W: usize = 1280;
const TARGET_H: usize = 720;
const ASLEEP: Duration = Duration::from_secs(1);
const FIRST_FRAME: Duration = Duration::from_millis(33);
const FACES_AT_ONCE: usize = 3;
const STUDY_CALM_SEC: f32 = 3.0;
const STUDY_MOVE_SEC: f32 = 7.0;
const STUDY_TOTAL_SEC: f32 = STUDY_CALM_SEC + STUDY_MOVE_SEC;
const STUDY_SAMPLE_INTERVAL: f32 = 0.20;

enum StudyPhase {
    Idle,
    Completed,
    Recording {
        age: f32,
        last_sample: f32,
        calm: Vec<Marks>,
        turned: Vec<Marks>,
    },
    Fitting(JoinHandle<Person>),
}

struct StudyInner {
    phase: StudyPhase,
    person_path: PathBuf,
    profile_saved: bool,
    face_detected: bool,
    hands_detected: u8,
    pending_reset: bool,
}

pub struct StudyController {
    inner: Mutex<StudyInner>,
}

impl StudyController {
    pub fn new(mask_root: &Path) -> Self {
        let person_path = mask_root.join("person.bin");
        let profile_saved = person_path.is_file();
        Self {
            inner: Mutex::new(StudyInner {
                phase: StudyPhase::Idle,
                person_path,
                profile_saved,
                face_detected: false,
                hands_detected: 0,
                pending_reset: false,
            }),
        }
    }

    pub fn start(&self) -> CalibrationState {
        if let Ok(mut g) = self.inner.lock() {
            g.phase = StudyPhase::Recording {
                age: 0.0,
                last_sample: -1.0,
                calm: Vec::new(),
                turned: Vec::new(),
            };
        }
        self.snapshot()
    }

    pub fn cancel(&self) -> CalibrationState {
        if let Ok(mut g) = self.inner.lock() {
            g.phase = StudyPhase::Idle;
        }
        self.snapshot()
    }

    pub fn reset(&self) -> CalibrationState {
        if let Ok(mut g) = self.inner.lock() {
            let _ = std::fs::remove_file(&g.person_path);
            g.profile_saved = false;
            g.pending_reset = true;
            g.phase = StudyPhase::Idle;
        }
        self.snapshot()
    }

    pub fn advance(&self) -> CalibrationState {
        if let Ok(mut g) = self.inner.lock() {
            if let StudyPhase::Recording { age, calm, .. } = &mut g.phase {
                if !calm.is_empty() {
                    if *age < STUDY_CALM_SEC {
                        *age = STUDY_CALM_SEC;
                    } else {
                        *age = STUDY_TOTAL_SEC;
                    }
                }
            }
        }
        self.snapshot()
    }

    pub fn back(&self) -> CalibrationState {
        if let Ok(mut g) = self.inner.lock() {
            if let StudyPhase::Recording {
                age,
                last_sample,
                calm,
                turned,
            } = &mut g.phase
            {
                if *age >= STUDY_CALM_SEC {
                    *age = 0.0;
                    *last_sample = -1.0;
                    calm.clear();
                    turned.clear();
                } else {
                    g.phase = StudyPhase::Idle;
                }
            }
        }
        self.snapshot()
    }

    pub fn is_active(&self) -> bool {
        self.inner
            .lock()
            .map(|g| matches!(g.phase, StudyPhase::Recording { .. } | StudyPhase::Fitting(_)))
            .unwrap_or(false)
    }

    pub fn set_live_detection(&self, face_detected: bool, hands_detected: u8) {
        if let Ok(mut g) = self.inner.lock() {
            g.face_detected = face_detected;
            g.hands_detected = hands_detected;
        }
    }

    pub fn snapshot(&self) -> CalibrationState {
        let Ok(g) = self.inner.lock() else {
            return CalibrationState::default();
        };
        let item = |id: &str, label: &str, done: bool| CalibrationCheckItem {
            id: id.to_string(),
            label: label.to_string(),
            done,
        };
        match &g.phase {
            StudyPhase::Idle => CalibrationState {
                active: false,
                completed: false,
                step_id: "idle".into(),
                step_title: String::new(),
                instruction: String::new(),
                step_index: 0,
                total_steps: 2,
                step_progress: 0.0,
                hold_progress: 0.0,
                face_detected: g.face_detected,
                hands_detected: g.hands_detected,
                checklist: Vec::new(),
                profile_saved: g.profile_saved,
            },
            StudyPhase::Completed => CalibrationState {
                active: false,
                completed: true,
                step_id: "done".into(),
                step_title: "3D face profile saved".into(),
                instruction: "Your personal 3D face anatomy (126 traits + neutral anchor) is saved and active.".into(),
                step_index: 2,
                total_steps: 2,
                step_progress: 1.0,
                hold_progress: 0.0,
                face_detected: g.face_detected,
                hands_detected: g.hands_detected,
                checklist: Vec::new(),
                profile_saved: g.profile_saved,
            },
            StudyPhase::Recording { age, calm, turned, .. } => {
                if *age < STUDY_CALM_SEC {
                    let p = (*age / STUDY_CALM_SEC).clamp(0.0, 1.0);
                    CalibrationState {
                        active: true,
                        completed: false,
                        step_id: "neutral".into(),
                        step_title: "Look straight & relax".into(),
                        instruction: "Hold a relaxed neutral face for 3 seconds to lock your anchor.".into(),
                        step_index: 0,
                        total_steps: 2,
                        step_progress: p,
                        hold_progress: p,
                        face_detected: g.face_detected,
                        hands_detected: g.hands_detected,
                        checklist: vec![
                            item("face", "Face visible in camera", g.face_detected),
                            item("calm", &format!("Captured {} neutral frames", calm.len()), *age >= STUDY_CALM_SEC),
                        ],
                        profile_saved: g.profile_saved,
                    }
                } else {
                    let p = ((*age - STUDY_CALM_SEC) / STUDY_MOVE_SEC).clamp(0.0, 1.0);
                    CalibrationState {
                        active: true,
                        completed: false,
                        step_id: "movement".into(),
                        step_title: "Move naturally (7s)".into(),
                        instruction: "Slowly turn your head side to side, smile, and open your mouth.".into(),
                        step_index: 1,
                        total_steps: 2,
                        step_progress: p,
                        hold_progress: p,
                        face_detected: g.face_detected,
                        hands_detected: g.hands_detected,
                        checklist: vec![
                            item("face", "Face visible in camera", g.face_detected),
                            item("turned", &format!("Captured {} motion frames", turned.len()), p >= 1.0),
                        ],
                        profile_saved: g.profile_saved,
                    }
                }
            }
            StudyPhase::Fitting(_) => CalibrationState {
                active: true,
                completed: false,
                step_id: "fitting".into(),
                step_title: "Fitting 3D face…".into(),
                instruction: "Solving 126 personal face anatomy traits from your captured frames.".into(),
                step_index: 1,
                total_steps: 2,
                step_progress: 0.95,
                hold_progress: 0.95,
                face_detected: g.face_detected,
                hands_detected: g.hands_detected,
                checklist: vec![item("solve", "Computing personal 3D face mesh", false)],
                profile_saved: g.profile_saved,
            },
        }
    }

    fn tick(
        &self,
        dt: f32,
        marks: Option<&Marks>,
        hands_detected: u8,
        anatomy: &Arc<Anatomy>,
        focal: f64,
    ) -> (bool, Option<Person>) {
        let Ok(mut g) = self.inner.lock() else {
            return (false, None);
        };
        g.face_detected = marks.is_some();
        g.hands_detected = hands_detected;

        let reset = std::mem::take(&mut g.pending_reset);
        let phase = std::mem::replace(&mut g.phase, StudyPhase::Idle);
        match phase {
            StudyPhase::Recording {
                mut age,
                mut last_sample,
                mut calm,
                mut turned,
            } => {
                if let Some(m) = marks {
                    age += dt;
                    if age - last_sample >= STUDY_SAMPLE_INTERVAL {
                        last_sample = age;
                        if age < STUDY_CALM_SEC {
                            calm.push(m.clone());
                        } else {
                            turned.push(m.clone());
                        }
                    }
                }
                if age >= STUDY_TOTAL_SEC && !calm.is_empty() {
                    let anat = anatomy.clone();
                    g.phase = StudyPhase::Fitting(std::thread::spawn(move || {
                        Person::learn(&anat, focal, &calm, &turned)
                    }));
                } else {
                    g.phase = StudyPhase::Recording {
                        age,
                        last_sample,
                        calm,
                        turned,
                    };
                }
                (reset, None)
            }
            StudyPhase::Fitting(handle) => {
                if handle.is_finished() {
                    if let Ok(person) = handle.join() {
                        if let Err(err) = person.save(&g.person_path) {
                            tracing::warn!("saving person.bin failed: {err:#}");
                        } else {
                            tracing::info!(path = %g.person_path.display(), "saved personal 3D face anatomy");
                            g.profile_saved = true;
                        }
                        g.phase = StudyPhase::Completed;
                        return (reset, Some(person));
                    }
                    g.phase = StudyPhase::Idle;
                    (reset, None)
                } else {
                    g.phase = StudyPhase::Fitting(handle);
                    (reset, None)
                }
            }
            other => {
                g.phase = other;
                (reset, None)
            }
        }
    }
}

const HAND_SPANS: f32 = 3.5;
const GLANCES: usize = 4;
const SETTLING: usize = 6;
const REST_BAKED: [(&str, f32); 1] = [("close", 0.10)];

const HAND_EDGES: [(usize, usize); 21] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
];

pub fn discover_sigrid_mask_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(p) = std::env::var("WAYTUBER_SIGRID_MASK_DIR") {
        candidates.push(PathBuf::from(p));
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(&home).join(".local/share/waytuber/sigrid-mask"));
    }
    candidates.push(PathBuf::from("/usr/local/share/waytuber/sigrid-mask"));
    candidates.into_iter().find(|dir| {
        dir.join("assets/mask/face.bin").is_file()
            && dir.join("assets/mask/mimic.bin").is_file()
            && dir.join("work/models/weights/glr16.onnx").is_file()
    })
}

pub struct NativeSigridTracker {
    watch: Watch,
    tongue: tongue::Watcher,
    objects: Option<Objects>,
    mind: Mind,
    asked: VecDeque<Asked>,
    last_filmed: Option<Instant>,
}

struct Asked {
    size: (u32, u32),
    filmed: Instant,
}

pub struct Mind {
    anatomy: Arc<Anatomy>,
    person: Person,
    reader: Reader,
    puppet: Puppet,
    arms: Arms,
    study: Option<Arc<StudyController>>,
    last_body: Option<body::Body>,
    here: bool,
    leaving: bool,
    unheard_sec: f32,
    unfelt_sec: f32,
    face_missing_sec: f32,
    fps_ema: f32,
    focal: f64,
}

impl NativeSigridTracker {
    pub fn load(mask_root: &Path, diagonal_fov_deg: f32) -> Result<Self> {
        Self::open(mask_root, diagonal_fov_deg, None, 1)
    }

    pub fn load_live(
        mask_root: &Path,
        diagonal_fov_deg: f32,
        study: Option<Arc<StudyController>>,
    ) -> Result<Self> {
        Self::open(mask_root, diagonal_fov_deg, study, FACES_AT_ONCE)
    }

    fn open(
        mask_root: &Path,
        diagonal_fov_deg: f32,
        study: Option<Arc<StudyController>>,
        faces: usize,
    ) -> Result<Self> {
        if !mask_root.join("assets/mask/face.bin").is_file() {
            return Err(anyhow!("missing face anatomy in {}", mask_root.display()));
        }
        let focal = focal_length(diagonal_fov_deg);
        let engine = Engine::new(&mask_root.join("work/models/weights"));
        Ok(Self {
            watch: Watch::new(&engine, focal as f32, faces).context("loading sigrid ONNX watchers")?,
            tongue: tongue::Watcher::new().context("loading the tongue watcher")?,
            objects: None,
            mind: Mind::load(mask_root, diagonal_fov_deg, study)?,
            asked: VecDeque::new(),
            last_filmed: None,
        })
    }

    pub fn watch_objects(&mut self, folder: &Path, config: ObjectsConfig) -> Result<()> {
        self.objects = Some(Objects::new(self.mind.lookout(folder, config)?, Pace::Live));
        Ok(())
    }

    pub fn stranger(mask_root: &Path, diagonal_fov_deg: f32) -> Result<Self> {
        let mut tracker = Self::load(mask_root, diagonal_fov_deg)?;
        tracker.mind.person = Person::stranger(&tracker.mind.anatomy);
        Ok(tracker)
    }

    pub fn stare(
        &mut self,
        rgb: &[u8],
        eyes: Vec3,
        hands: &[HandPose; 2],
    ) -> Result<[Option<HandPose>; 2]> {
        let focal = self.mind.focal as f32;
        let areas = hands.map(|hand| {
            let [right, up, _] = hand.palm_at;
            Area {
                centre: CENTRE.as_vec2() + (eyes.truncate() + Vec2::new(right, -up)) * focal / eyes.z,
                extent: HAND_SPANS * focal / eyes.z,
            }
        });
        let mut seen = [None; 2];
        self.watch.expect(areas)?;
        for _ in 0..GLANCES {
            let (sight, _) = self.look(rgb)?;
            for _ in 0..SETTLING {
                let eyes = eyes * Reader::eye_span(&self.mind.person);
                self.mind.arms.assume_eyes(eyes);
                let size = (TARGET_W as u32, TARGET_H as u32);
                seen = self.mind.follow(&sight, |_| Ok(Glimpse::default()), size, 0.1, false)?.hands;
            }
        }
        Ok(seen)
    }

    pub fn look(&mut self, rgb: &[u8]) -> Result<(Sight, Option<Glimpse>)> {
        let image = Arc::new(normalize_to_1280x720(TARGET_W, TARGET_H, rgb));
        let sight = self.watch.see(&image)?;
        let tongue = sight.marks.as_ref().map(|marks| self.tongue.see(&image, marks));
        Ok((sight, tongue.transpose()?))
    }
}

impl Tracker for NativeSigridTracker {
    fn show(&mut self, w: u32, h: u32, rgb: &[u8], filmed: Instant) -> Result<()> {
        let last = self.asked.back().map(|asked| asked.filmed).or(self.last_filmed);
        if last.is_some_and(|last| filmed - last > ASLEEP) {
            self.watch.wake()?;
        }
        self.watch.show(Arc::new(normalize_to_1280x720(w as usize, h as usize, rgb)))?;
        self.asked.push_back(Asked { size: (w, h), filmed });
        Ok(())
    }

    fn tell(&mut self, until: Option<Instant>, debug_on: bool) -> Result<Option<FaceTrackingSample>> {
        let rival = || self.objects.as_mut().map_or(Ok(false), Objects::wants_turn);
        let told = self.watch.glimpse(until, rival);
        if matches!(told, Ok(None)) {
            return Ok(None);
        }
        let Some((Asked { size, filmed }, (image, sight))) = self.asked.pop_front().zip(told?) else {
            return Ok(None);
        };
        let since_last = self.last_filmed.map_or(FIRST_FRAME, |last| filmed - last);
        self.last_filmed = Some(filmed);
        if since_last > ASLEEP {
            self.mind.forget();
        }
        let dt = since_last.as_secs_f32().clamp(0.005, 0.1);
        let tongue = &mut self.tongue;
        let mut sample = self.mind.follow(&sight, |marks| tongue.see(&image, marks), size, dt, debug_on)?;
        if let Some(objects) = &mut self.objects {
            sample.things = self.mind.things(objects, &image, &sight, &sample, dt, !self.watch.busy())?;
        }
        Ok(Some(sample))
    }
}

impl Mind {
    pub fn load(
        mask_root: &Path,
        diagonal_fov_deg: f32,
        study: Option<Arc<StudyController>>,
    ) -> Result<Self> {
        let focal = focal_length(diagonal_fov_deg);
        let mask_dir = mask_root.join("assets/mask");
        let anatomy = Arc::new(Anatomy::load(&mask_dir).context("loading face anatomy")?);
        let person_file = mask_root.join("person.bin");
        let person = if person_file.is_file() {
            Person::load(&anatomy, &person_file).unwrap_or_else(|err| {
                tracing::warn!("ignoring the unreadable {}: {err:#}", person_file.display());
                Person::stranger(&anatomy)
            })
        } else {
            Person::stranger(&anatomy)
        };
        let mimic = Mimic::load(&mask_dir, &SHAPES).context("loading mimic Jacobian")?;
        Ok(Self {
            anatomy,
            person,
            focal,
            reader: Reader::new(focal),
            puppet: Puppet::new(mimic),
            arms: Arms::default(),
            study,
            last_body: None,
            here: false,
            leaving: false,
            unheard_sec: 0.0,
            unfelt_sec: 0.0,
            face_missing_sec: 0.0,
            fps_ema: 30.0,
        })
    }

    fn forget(&mut self) {
        self.reader = Reader::new(self.focal);
        self.arms = Arms::default();
        self.last_body = None;
    }

    pub fn lookout(&self, folder: &Path, config: ObjectsConfig) -> Result<Lookout> {
        Lookout::new(folder, config, self.focal as f32).context("loading the object detector")
    }

    pub fn things(
        &mut self,
        objects: &mut Objects,
        image: &Arc<Image>,
        sight: &Sight,
        sample: &FaceTrackingSample,
        dt: f32,
        turn: bool,
    ) -> Result<Vec<Thing>> {
        let head = self.reader.eyes(&self.person).map(|eyes| Head {
            eyes: eyes.as_vec3(),
            turn: self.reader.turn.as_mat3(),
            span: Reader::eye_span(&self.person),
        });
        let things = objects.follow(image, &sight.hands, head, &sample.hands, dt, turn);
        for side in 0..2 {
            self.arms.hold(side, objects.holds(side), (self.focal as f32, CENTRE.as_vec2()), dt);
        }
        things
    }

    pub fn follow(
        &mut self,
        sight: &Sight,
        tongue: impl FnOnce(&Marks) -> Result<Glimpse> + Send,
        (w, h): (u32, u32),
        dt: f32,
        debug_on: bool,
    ) -> Result<FaceTrackingSample> {
        self.fps_ema = self.fps_ema * 0.85 + (1.0 / dt) * 0.15;

        if let Some(ref b) = sight.body {
            self.last_body = Some(b.clone());
        }

        let mouth_shown = std::thread::scope(|scope| -> Result<f32> {
            let licking = sight.marks.as_ref().map(|marks| scope.spawn(move || tongue(marks)));

            match &sight.marks {
                Some(marks) => {
                    self.face_missing_sec = 0.0;
                    self.reader.follow(&self.anatomy, &self.person, marks, &sight.hands);
                }
                None => {
                    self.face_missing_sec += dt;
                    if self.face_missing_sec > 1.2 {
                        self.reader = Reader::new(self.focal);
                    }
                }
            }

            let glimpse = licking
                .map(|handle| handle.join().map_err(|_| anyhow!("tongue worker panicked"))?)
                .transpose()?
                .unwrap_or_default();
            let mouth_shown = sight.marks.as_ref().map_or(0.0, |marks| {
                let size = glam::DVec2::new(TARGET_W as f64, TARGET_H as f64);
                self.reader.shown(marks, &sight.hands, size, 18.0) as f32 * marks.lips_bare() * glimpse.bare() * marks.whole(size.x)
            });
            self.puppet.tongue.follow(&glimpse, mouth_shown, dt);

            let masked = sight.marks.is_none() && sight.hands.iter().any(Option::is_some);
            let since_news = self.unheard_sec + dt;
            self.unheard_sec = if sight.news { 0.0 } else { since_news };
            let since_body = self.unfelt_sec + dt;
            self.unfelt_sec = if sight.body.is_some() { 0.0 } else { since_body };
            if let Some(body) = sight.body.as_ref().filter(|_| !masked) {
                self.puppet.trunk(
                    body,
                    self.reader.aside(),
                    sight.marks.as_ref().map(|_| self.reader.sway()),
                    since_body,
                );
            }
            self.puppet.follow(
                &self.person,
                sight.marks.as_ref().map(|marks| (&self.reader, marks)),
                &sight.hands,
                mouth_shown,
                dt,
            );
            let eyes = self.reader.eyes(&self.person).map(|p| p.as_vec3());
            if sight.news {
                self.arms.follow(
                    &sight.hands,
                    sight.marks.as_ref(),
                    eyes,
                    self.reader.shown_turn().as_mat3(),
                    sight.body.as_ref(),
                    (self.focal as f32, CENTRE.as_vec2()),
                    since_news,
                );
            }

            Ok(mouth_shown)
        })?;

        if let Some(study) = &self.study {
            let hands_cnt = sight.hands.iter().flatten().filter(|h| h.fresh).count() as u8;
            let (reset, learned) =
                study.tick(dt, sight.marks.as_ref(), hands_cnt, &self.anatomy, self.focal);
            if reset {
                self.person = Person::stranger(&self.anatomy);
                self.reader = Reader::new(self.focal);
                self.puppet.calm();
            }
            if let Some(new_person) = learned {
                self.person = new_person;
                self.reader = Reader::new(self.focal);
                self.puppet.calm();
            }
        }

        let mime = self.puppet.update(dt);
        self.leaving = sight.marks.as_ref().map_or(self.leaving, |marks| marks.beside(TARGET_W as f64) > 0.0);
        self.here = still_here(self.here, self.leaving, sight);
        if !self.here {
            self.arms.lower();
        }
        let mut bones = self.arms.body_bones(dt);
        if mime.trunk_yaw.abs() > 0.005 {
            let q = Quat::from_rotation_y(mime.trunk_yaw.clamp(-0.6, 0.6));
            bones.insert("spine".into(), [q.x, q.y, q.z, q.w]);
        }

        let mut sample = mime_to_sample(&mime, bones, self.here || self.arms.raised());
        sample.hands = self.arms.hands(Reader::eye_span(&self.person), dt);
        sample.mouth_shown = Some(mouth_shown);
        if let Some(marks) = sight.marks.as_ref() {
            sample.crops = Some(build_crop_anchors(marks, w as usize, h as usize));
        }
        if debug_on {
            sample.debug = Some(build_debug(
                sight.marks.as_ref(),
                self.last_body.as_ref(),
                &sight.hands,
                mouth_shown,
                self.fps_ema,
                self.focal as f32,
            ));
        }
        Ok(sample)
    }
}

fn still_here(before: bool, leaving: bool, sight: &Sight) -> bool {
    sight.marks.is_some() || before && !leaving && sight.hands.iter().any(Option::is_some)
}

fn focal_length(diagonal_fov_deg: f32) -> f64 {
    (TARGET_W as f64).hypot(TARGET_H as f64) / 2.0
        / (f64::from(diagonal_fov_deg).to_radians() / 2.0).tan()
}

fn rest_unbake(name: &str, v: f32) -> f32 {
    for (k, rest) in REST_BAKED {
        if k == name {
            return (v - rest) / (1.0 - rest);
        }
    }
    v
}

fn mime_to_sample(
    mime: &Mime,
    bones: BTreeMap<String, [f32; 4]>,
    detected: bool,
) -> FaceTrackingSample {
    let mut raw_morphs = BTreeMap::new();
    for (k, &name) in SHAPES.iter().enumerate() {
        let [l, r] = mime.sides[k];
        if name.ends_with('L') || name.ends_with('R') || matches!(name, "jaw" | "shift" | "close") || name.starts_with("tongue") {
            let v = rest_unbake(name, l);
            if v.abs() > 0.002 {
                raw_morphs.insert(name.to_string(), v);
            }
        } else {
            let lname = format!("{name}L");
            let rname = format!("{name}R");
            let vl = rest_unbake(&lname, l);
            let vr = rest_unbake(&rname, r);
            if vl.abs() > 0.002 {
                raw_morphs.insert(lname, vl);
            }
            if vr.abs() > 0.002 {
                raw_morphs.insert(rname, vr);
            }
        }
    }

    let get = |name: &str| raw_morphs.get(name).copied().unwrap_or(0.0);
    let mut arkit = BTreeMap::new();
    let paired = [
        ("eyeBlink", "blink"),
        ("eyeSquint", "squint"),
        ("cheekSquint", "cheek"),
        ("browDown", "browDown"),
        ("browOuterUp", "browOuter"),
        ("noseSneer", "sneer"),
        ("mouthSmile", "smile"),
        ("mouthFrown", "frown"),
        ("mouthDimple", "dimple"),
        ("mouthStretch", "stretch"),
        ("mouthPress", "press"),
        ("mouthUpperUp", "upperUp"),
        ("mouthLowerDown", "lowerDown"),
    ];
    for (ak, src) in paired {
        let vl = get(&format!("{src}L")).max(0.0);
        let vr = get(&format!("{src}R")).max(0.0);
        if vl > 0.002 {
            arkit.insert(format!("{ak}Left"), vl);
        }
        if vr > 0.002 {
            arkit.insert(format!("{ak}Right"), vr);
        }
    }
    let bl_neg = (-get("blinkL")).max(0.0);
    let br_neg = (-get("blinkR")).max(0.0);
    if bl_neg > 0.01 {
        arkit.insert("eyeWideLeft".into(), (bl_neg / 0.34).clamp(0.0, 1.2));
    }
    if br_neg > 0.01 {
        arkit.insert("eyeWideRight".into(), (br_neg / 0.34).clamp(0.0, 1.2));
    }

    let avg = |a: &str, b: &str| 0.5 * (get(a) + get(b));
    let single = [
        ("browInnerUp", avg("browInnerL", "browInnerR")),
        ("jawOpen", get("jaw")),
        ("mouthClose", get("close").max(0.0)),
        ("mouthFunnel", avg("funnelL", "funnelR")),
        ("mouthPucker", avg("puckerL", "puckerR")),
        ("mouthRollLower", avg("rollL", "rollR")),
        ("mouthRollUpper", avg("rollUpL", "rollUpR")),
        ("mouthShrugLower", avg("chinL", "chinR")),
        ("mouthShrugUpper", avg("shrugL", "shrugR")),
        ("cheekPuff", avg("puffL", "puffR")),
        ("tongueOut", get("tongue")),
    ];
    for (ak, v) in single {
        if v > 0.002 {
            arkit.insert(ak.to_string(), v);
        }
    }
    let shift = get("shift");
    if shift > 0.002 {
        arkit.insert("mouthLeft".into(), shift);
    } else if shift < -0.002 {
        arkit.insert("mouthRight".into(), -shift);
    }

    let jaw = get("jaw").clamp(0.0, 1.2);
    let funnel = avg("funnelL", "funnelR").clamp(0.0, 1.2);
    let pucker = avg("puckerL", "puckerR").clamp(0.0, 1.2);
    let stretch = avg("stretchL", "stretchR").clamp(0.0, 1.2);
    let smile = avg("smileL", "smileR").clamp(0.0, 1.2);
    let frown = avg("frownL", "frownR").clamp(0.0, 1.2);
    let brow_down = avg("browDownL", "browDownR").clamp(0.0, 1.5);
    let brow_up = avg("browInnerL", "browInnerR").clamp(0.0, 1.5);

    let lower = avg("lowerDownL", "lowerDownR");
    let [mouth_aa, mouth_ih, mouth_ou, mouth_ee, mouth_oh] =
        vowels(jaw, funnel, pucker, stretch, smile, lower);

    FaceTrackingSample {
        things: Vec::new(),
        hands: [None; 2],
        detected,
        head_yaw: mime.head_deg[0].to_radians(),
        head_pitch: -mime.head_deg[1].to_radians(),
        head_roll: -mime.head_deg[2].to_radians(),
        head_x: mime.place.x.clamp(-0.55, 0.55),
        head_y: mime.place.y.clamp(-0.45, 0.40),
        head_z: mime.place.z.clamp(-0.65, 0.55),
        eye_gaze_x: mime.gaze[0] / GAZE_REACH[0],
        eye_gaze_y: mime.gaze[1] / GAZE_REACH[1],
        blink_left: mime.lids[0].clamp(0.0, 1.0),
        blink_right: mime.lids[1].clamp(0.0, 1.0),
        mouth_aa,
        mouth_ih,
        mouth_ou,
        mouth_ee,
        mouth_oh,
        happy: (smile * 0.85).clamp(0.0, 1.0),
        angry: (brow_down * 0.7).clamp(0.0, 1.0),
        sad: (frown * 0.65 + brow_up * 0.35).clamp(0.0, 1.0),
        surprised: (brow_up * 0.6 + bl_neg.max(br_neg) * 1.2).clamp(0.0, 1.0),
        tongue_side: mime.lick[0],
        tongue_up: mime.lick[1],
        arkit,
        raw_morphs,
        native_direct: true,
        bone_rotations: bones,
        debug: None,
        crops: None,
        body: None,
        lip_gap_norm: None,
        mouth_shown: None,
    }
}

fn build_crop_anchors(marks: &Marks, src_w: usize, src_h: usize) -> FaceCropAnchors {
    let scale = (TARGET_W as f64 / src_w.max(1) as f64).min(TARGET_H as f64 / src_h.max(1) as f64);
    let nw = (src_w as f64 * scale).round().clamp(1.0, TARGET_W as f64);
    let nh = (src_h as f64 * scale).round().clamp(1.0, TARGET_H as f64);
    let ox = ((TARGET_W as f64 - nw) * 0.5).floor();
    let oy = ((TARGET_H as f64 - nh) * 0.5).floor();
    let to_norm = |p: glam::DVec2| -> [f32; 2] {
        [
            ((p.x - ox) / nw).clamp(0.0, 1.0) as f32,
            ((p.y - oy) / nh).clamp(0.0, 1.0) as f32,
        ]
    };

    let avg_pts = |idxs: &[usize]| -> glam::DVec2 {
        idxs.iter().map(|&i| marks.at[i]).sum::<glam::DVec2>() / idxs.len() as f64
    };
    let le_c = avg_pts(&[171, 178, 170, 179, 183, 180]);
    let re_c = avg_pts(&[542, 549, 541, 550, 554, 551]);
    let eye_vec = le_c - re_c;
    let eye_dist = eye_vec.length().max(24.0);
    let roll = eye_vec.y.atan2(eye_vec.x) as f32;

    let make_box = |center: glam::DVec2, w_px: f64, h_px: f64| -> [f32; 4] {
        let [cx, cy] = to_norm(center);
        [cx, cy, (w_px / nw) as f32, (h_px / nh) as f32]
    };

    let nose = marks.at[147];
    let eyes_mid = (le_c + re_c) * 0.5;
    let down = nose - eyes_mid;
    let mouth_c = nose + down * 0.8;
    let mouth_side = (down.length() * 2.0).max(eye_dist * 0.95);

    FaceCropAnchors {
        left_eye: make_box(le_c, eye_dist * 0.58, eye_dist * 0.38),
        right_eye: make_box(re_c, eye_dist * 0.58, eye_dist * 0.38),
        mouth: make_box(mouth_c, mouth_side, mouth_side),
        roll,
    }
}

fn build_debug(
    marks: Option<&Marks>,
    body: Option<&body::Body>,
    hands: &[Option<Hand>; 2],
    mouth_shown: f32,
    fps: f32,
    focal: f32,
) -> TrackingDebugData {
    let mut face_pts = Vec::new();
    let mut eye_pts = Vec::new();
    let mut lip_pts = Vec::new();
    if let Some(m) = marks {
        for (i, p) in m.at.iter().enumerate() {
            if i % 6 == 0 {
                face_pts.push([(p.x / TARGET_W as f64) as f32, (p.y / TARGET_H as f64) as f32]);
            }
        }
        for &i in &[171usize, 178, 170, 179, 183, 180, 542, 549, 541, 550, 554, 551] {
            if let Some(p) = m.at.get(i) {
                eye_pts.push([(p.x / TARGET_W as f64) as f32, (p.y / TARGET_H as f64) as f32]);
            }
        }
        for &i in &[226usize, 233, 311, 320, 224, 228, 309, 315, 219, 590] {
            if let Some(p) = m.at.get(i) {
                lip_pts.push([(p.x / TARGET_W as f64) as f32, (p.y / TARGET_H as f64) as f32]);
            }
        }
    }

    let pose_lines = match (body, marks) {
        (Some(b), Some(m)) => b.debug_lines(m, hands, focal, TARGET_W as f32, TARGET_H as f32),
        _ => Vec::new(),
    };

    let mut hand_lines = Vec::new();
    let mut hands_detected = 0u8;
    for h in hands.iter().flatten().filter(|h| h.fresh) {
        hands_detected += 1;
        for &(a, b) in &HAND_EDGES {
            hand_lines.push([
                h.flat[a].x / TARGET_W as f32,
                h.flat[a].y / TARGET_H as f32,
                h.flat[b].x / TARGET_W as f32,
                h.flat[b].y / TARGET_H as f32,
            ]);
        }
    }

    TrackingDebugData {
        face_pts,
        eye_pts,
        lip_pts,
        pose_lines,
        hand_lines,
        mouth_shown,
        tracker_fps: fps,
        hands_detected,
    }
}

fn normalize_to_1280x720(w: usize, h: usize, rgb: &[u8]) -> Image {
    if w == TARGET_W && h == TARGET_H && rgb.len() >= w * h * 3 {
        return Image {
            wide: TARGET_W,
            high: TARGET_H,
            pixels: rgb[..TARGET_W * TARGET_H * 3].to_vec(),
        };
    }
    let mut out = vec![0u8; TARGET_W * TARGET_H * 3];
    if w == 0 || h == 0 || rgb.len() < w * h * 3 {
        return Image {
            wide: TARGET_W,
            high: TARGET_H,
            pixels: out,
        };
    }
    let scale = (TARGET_W as f32 / w as f32).min(TARGET_H as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as usize).clamp(1, TARGET_W);
    let nh = ((h as f32 * scale).round() as usize).clamp(1, TARGET_H);
    let ox = (TARGET_W - nw) / 2;
    let oy = (TARGET_H - nh) / 2;
    for y in 0..nh {
        let sy = (y * h / nh).min(h - 1);
        for x in 0..nw {
            let sx = (x * w / nw).min(w - 1);
            let si = (sy * w + sx) * 3;
            let di = ((oy + y) * TARGET_W + (ox + x)) * 3;
            out[di..di + 3].copy_from_slice(&rgb[si..si + 3]);
        }
    }
    Image {
        wide: TARGET_W,
        high: TARGET_H,
        pixels: out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hand_alone_keeps_somebody_here_but_brings_nobody() {
        let face = || Some(Marks { at: Vec::new(), blur: Vec::new() });
        let hand = || Some(Hand { flat: [Vec2::ZERO; 21], solid: [Vec3::ZERO; 21], depth: 0.5, sure: 1.0, fresh: true });
        let sight = |marks, hand| Sight { marks, body: None, hands: [hand, None], news: true };
        let story = [(None, hand(), false), (face(), None, true), (None, hand(), true), (None, None, false), (None, hand(), false)];
        story.into_iter().fold(false, |before, (marks, hand, expected)| {
            let hand_is_left = still_here(before, true, &sight(marks.clone(), hand.clone()));
            assert_eq!(hand_is_left, marks.is_some());
            let here = still_here(before, false, &sight(marks, hand));
            assert_eq!(here, expected);
            here
        });
    }

    #[test]
    fn native_sigrid_tracker_loads_all_onnx_models_and_benchmarks_frame() {
        let Some(dir) = discover_sigrid_mask_dir() else {
            return;
        };
        let t_load = Instant::now();
        let load = || NativeSigridTracker::load(&dir, 78.0).expect("load native sigrid tracker");
        drop(load());
        let mut tracker = load();
        let load_ms = t_load.elapsed().as_secs_f32() * 1000.0;

        let blank = vec![128u8; 1280 * 720 * 3];
        let mut times = Vec::new();
        for _ in 0..4 {
            let t0 = Instant::now();
            let sample = tracker
                .show(1280, 720, &blank, t0)
                .and_then(|()| tracker.tell(None, true))
                .expect("process frame")
                .expect("a sample for the frame");
            times.push(t0.elapsed().as_secs_f32() * 1000.0);
            assert!(sample.native_direct);
        }
        eprintln!("native sigrid ONNX: load={load_ms:.1}ms frame_ms={times:?}");
    }

    #[test]
    fn focal_length_follows_the_camera_datasheet() {
        assert!((focal_length(58.0) - 1324.7).abs() < 0.1);
        assert!((focal_length(78.4214) - 900.0).abs() < 0.1);
    }

    #[test]
    fn study_controller_two_step_transitions() {
        let dir = std::env::temp_dir().join(format!("waytuber-study-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let study = StudyController::new(&dir);
        let idle = study.snapshot();
        assert!(!idle.active);
        assert_eq!(idle.total_steps, 2);

        let started = study.start();
        assert!(started.active);
        assert_eq!(started.step_id, "neutral");
        assert_eq!(started.step_index, 0);
        assert_eq!(started.total_steps, 2);

        study.set_live_detection(false, 0);
        assert!(!study.snapshot().face_detected);

        let cancelled = study.cancel();
        assert!(!cancelled.active);
        assert_eq!(cancelled.step_id, "idle");
    }
}
