use anyhow::{Context, Result};
use glam::Quat;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use waytuber_core::{CalibrationCheckItem, CalibrationState, FaceTrackingSample};

const TOTAL_STEPS: u32 = 6;
const NEUTRAL_HOLD_SEC: f32 = 1.8;
const AUTO_ADVANCE_SEC: f32 = 0.75;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CalibrationProfile {
    pub version: u32,
    pub calibrated: bool,
    pub pose_zero: [f32; 5],
    pub pose_scale: [f32; 3],
    pub gaze_zero: [f32; 2],
    pub gaze_scale: [f32; 2],
    pub blink_rest: [f32; 2],
    pub blink_peak: [f32; 2],
    pub arkit_rest: BTreeMap<String, f32>,
    pub arkit_peak: BTreeMap<String, f32>,
}

impl Default for CalibrationProfile {
    fn default() -> Self {
        Self {
            version: 1,
            calibrated: false,
            pose_zero: [0.0; 5],
            pose_scale: [1.0, 1.0, 1.0],
            gaze_zero: [0.0; 2],
            gaze_scale: [1.0, 1.0],
            blink_rest: [0.0, 0.0],
            blink_peak: [1.0, 1.0],
            arkit_rest: BTreeMap::new(),
            arkit_peak: BTreeMap::new(),
        }
    }
}

impl CalibrationProfile {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading calibration {}", path.display()))?;
        let profile: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing calibration {}", path.display()))?;
        Ok(profile)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating calibration dir {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self).context("serializing calibration")?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json)
            .with_context(|| format!("writing temp calibration {}", tmp.display()))?;
        fs::rename(&tmp, path)
            .with_context(|| format!("committing calibration {}", path.display()))?;
        Ok(())
    }

    pub fn apply_pose(&self, f: &FaceTrackingSample) -> [f32; 5] {
        [
            ((f.head_yaw - self.pose_zero[0]) * self.pose_scale[0]).clamp(-0.95, 0.95),
            ((f.head_pitch - self.pose_zero[1]) * self.pose_scale[1]).clamp(-0.75, 0.75),
            ((f.head_roll - self.pose_zero[2]) * self.pose_scale[2]).clamp(-0.70, 0.70),
            (f.head_x - self.pose_zero[3]).clamp(-1.0, 1.0),
            (f.head_y - self.pose_zero[4]).clamp(-1.0, 1.0),
        ]
    }

    pub fn apply_gaze(&self, f: &FaceTrackingSample) -> [f32; 2] {
        [
            ((f.eye_gaze_x - self.gaze_zero[0]) * self.gaze_scale[0]).clamp(-1.0, 1.0),
            ((f.eye_gaze_y - self.gaze_zero[1]) * self.gaze_scale[1]).clamp(-1.0, 1.0),
        ]
    }

    pub fn apply_blinks(&self, f: &FaceTrackingSample) -> [f32; 2] {
        if !self.calibrated {
            return [f.blink_left.clamp(0.0, 1.0), f.blink_right.clamp(0.0, 1.0)];
        }
        let span_l = (self.blink_peak[0] - self.blink_rest[0]).max(0.32);
        let span_r = (self.blink_peak[1] - self.blink_rest[1]).max(0.32);
        [
            ((f.blink_left - self.blink_rest[0]) / span_l).clamp(0.0, 1.0),
            ((f.blink_right - self.blink_rest[1]) / span_r).clamp(0.0, 1.0),
        ]
    }

    pub fn apply_arkit(&self, name: &str, raw: f32) -> Option<f32> {
        if !self.calibrated || name == "mouthClose" {
            return None;
        }
        let rest = self.arkit_rest.get(name).copied().unwrap_or(0.0);
        let peak = self.arkit_peak.get(name).copied();
        match peak {
            Some(p) if p - rest >= 0.16 => Some(((raw - rest) / (p - rest)).clamp(0.0, 1.0)),
            _ if rest > 0.015 => Some(((raw - rest) / (1.0 - rest).max(0.25)).clamp(0.0, 1.0)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepKind {
    Neutral,
    Head,
    Eyes,
    Face,
    Arms,
    Hands,
}

impl StepKind {
    fn from_index(idx: u32) -> Option<Self> {
        match idx {
            0 => Some(Self::Neutral),
            1 => Some(Self::Head),
            2 => Some(Self::Eyes),
            3 => Some(Self::Face),
            4 => Some(Self::Arms),
            5 => Some(Self::Hands),
            _ => None,
        }
    }

    fn meta(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Neutral => (
                "neutral",
                "Neutral pose",
                "Look naturally at the screen and relax your face",
            ),
            Self::Head => (
                "head",
                "Head & neck",
                "Turn left and right, nod up and down, then tilt side to side",
            ),
            Self::Eyes => (
                "eyes",
                "Eyes & gaze",
                "Blink both eyes, wink left and right, and glance side to side",
            ),
            Self::Face => (
                "face",
                "Mouth & brows",
                "Open wide, smile, pucker lips, then raise and furrow eyebrows",
            ),
            Self::Arms => (
                "arms",
                "Torso & arms",
                "Lean left and right, then lift your left and right arms",
            ),
            Self::Hands => (
                "hands",
                "Hands & fingers",
                "Show both hands, open palms wide, then close into fists",
            ),
        }
    }
}

pub struct CalibrationSession {
    active: bool,
    completed: bool,
    step_index: u32,
    draft: CalibrationProfile,
    auto_advance_sec: f32,

    neutral_sec: f32,
    neutral_samples: u32,
    pose_sum: [f32; 5],
    gaze_sum: [f32; 2],
    blink_sum: [f32; 2],
    arkit_sum: BTreeMap<String, f32>,
    rest_arm_left: Option<Quat>,
    rest_arm_right: Option<Quat>,

    turn_left: bool,
    turn_right: bool,
    look_up: bool,
    look_down: bool,
    tilt_left: bool,
    tilt_right: bool,
    max_yaw: f32,
    max_pitch: f32,
    max_roll: f32,

    blink_both: bool,
    wink_left: bool,
    wink_right: bool,
    gaze_left: bool,
    gaze_right: bool,
    max_gaze_x: f32,
    max_gaze_y: f32,
    max_blink_l: f32,
    max_blink_r: f32,

    mouth_open: bool,
    mouth_smile: bool,
    mouth_pucker: bool,
    brows_up: bool,
    brows_down: bool,

    lean_left: bool,
    lean_right: bool,
    arm_left_moved: bool,
    arm_right_moved: bool,

    hand_left_seen: bool,
    hand_right_seen: bool,
    palm_open: bool,
    fist_closed: bool,

    last_face_detected: bool,
    last_hands_detected: u8,
}

impl Default for CalibrationSession {
    fn default() -> Self {
        Self::new()
    }
}

impl CalibrationSession {
    pub fn new() -> Self {
        Self {
            active: false,
            completed: false,
            step_index: 0,
            draft: CalibrationProfile::default(),
            auto_advance_sec: 0.0,
            neutral_sec: 0.0,
            neutral_samples: 0,
            pose_sum: [0.0; 5],
            gaze_sum: [0.0; 2],
            blink_sum: [0.0; 2],
            arkit_sum: BTreeMap::new(),
            rest_arm_left: None,
            rest_arm_right: None,
            turn_left: false,
            turn_right: false,
            look_up: false,
            look_down: false,
            tilt_left: false,
            tilt_right: false,
            max_yaw: 0.0,
            max_pitch: 0.0,
            max_roll: 0.0,
            blink_both: false,
            wink_left: false,
            wink_right: false,
            gaze_left: false,
            gaze_right: false,
            max_gaze_x: 0.0,
            max_gaze_y: 0.0,
            max_blink_l: 0.0,
            max_blink_r: 0.0,
            mouth_open: false,
            mouth_smile: false,
            mouth_pucker: false,
            brows_up: false,
            brows_down: false,
            lean_left: false,
            lean_right: false,
            arm_left_moved: false,
            arm_right_moved: false,
            hand_left_seen: false,
            hand_right_seen: false,
            palm_open: false,
            fist_closed: false,
            last_face_detected: false,
            last_hands_detected: 0,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn start(&mut self, existing: &CalibrationProfile) {
        *self = Self::new();
        self.active = true;
        self.draft = existing.clone();
        self.draft.calibrated = false;
        self.draft.arkit_rest.clear();
        self.draft.arkit_peak.clear();
    }

    pub fn cancel(&mut self) {
        self.active = false;
        self.completed = false;
        self.auto_advance_sec = 0.0;
    }

    pub fn back(&mut self) {
        if !self.active || self.step_index == 0 {
            return;
        }
        self.step_index -= 1;
        self.auto_advance_sec = 0.0;
        self.reset_step(self.step_index);
    }

    pub fn next(&mut self) -> Option<CalibrationProfile> {
        if !self.active {
            return None;
        }
        self.commit_step(self.step_index);
        self.auto_advance_sec = 0.0;
        if self.step_index + 1 >= TOTAL_STEPS {
            return Some(self.finish());
        }
        self.step_index += 1;
        self.reset_step(self.step_index);
        None
    }

    pub fn skip(&mut self) -> Option<CalibrationProfile> {
        if !self.active {
            return None;
        }
        self.auto_advance_sec = 0.0;
        if self.step_index + 1 >= TOTAL_STEPS {
            return Some(self.finish());
        }
        self.step_index += 1;
        self.reset_step(self.step_index);
        None
    }

    fn reset_step(&mut self, idx: u32) {
        match StepKind::from_index(idx) {
            Some(StepKind::Neutral) => {
                self.neutral_sec = 0.0;
                self.neutral_samples = 0;
                self.pose_sum = [0.0; 5];
                self.gaze_sum = [0.0; 2];
                self.blink_sum = [0.0; 2];
                self.arkit_sum.clear();
                self.rest_arm_left = None;
                self.rest_arm_right = None;
            }
            Some(StepKind::Head) => {
                self.turn_left = false;
                self.turn_right = false;
                self.look_up = false;
                self.look_down = false;
                self.tilt_left = false;
                self.tilt_right = false;
                self.max_yaw = 0.0;
                self.max_pitch = 0.0;
                self.max_roll = 0.0;
            }
            Some(StepKind::Eyes) => {
                self.blink_both = false;
                self.wink_left = false;
                self.wink_right = false;
                self.gaze_left = false;
                self.gaze_right = false;
                self.max_gaze_x = 0.0;
                self.max_gaze_y = 0.0;
                self.max_blink_l = 0.0;
                self.max_blink_r = 0.0;
            }
            Some(StepKind::Face) => {
                self.mouth_open = false;
                self.mouth_smile = false;
                self.mouth_pucker = false;
                self.brows_up = false;
                self.brows_down = false;
            }
            Some(StepKind::Arms) => {
                self.lean_left = false;
                self.lean_right = false;
                self.arm_left_moved = false;
                self.arm_right_moved = false;
            }
            Some(StepKind::Hands) => {
                self.hand_left_seen = false;
                self.hand_right_seen = false;
                self.palm_open = false;
                self.fist_closed = false;
            }
            None => {}
        }
    }

    fn commit_step(&mut self, idx: u32) {
        match StepKind::from_index(idx) {
            Some(StepKind::Neutral) => {
                if self.neutral_samples > 0 {
                    let inv = 1.0 / self.neutral_samples as f32;
                    for i in 0..5 {
                        self.draft.pose_zero[i] = self.pose_sum[i] * inv;
                    }
                    self.draft.gaze_zero = [self.gaze_sum[0] * inv, self.gaze_sum[1] * inv];
                    self.draft.blink_rest = [
                        (self.blink_sum[0] * inv).clamp(0.0, 0.25),
                        (self.blink_sum[1] * inv).clamp(0.0, 0.25),
                    ];
                    self.draft.arkit_rest.clear();
                    for (k, &sum) in &self.arkit_sum {
                        let mean = (sum * inv).clamp(0.0, 0.30);
                        if mean > 0.01 {
                            self.draft.arkit_rest.insert(k.clone(), mean);
                        }
                    }
                }
            }
            Some(StepKind::Head) => {
                self.draft.pose_scale = [
                    if self.max_yaw > 0.18 {
                        (0.65 / self.max_yaw).clamp(0.80, 1.65)
                    } else {
                        1.0
                    },
                    if self.max_pitch > 0.14 {
                        (0.48 / self.max_pitch).clamp(0.80, 1.65)
                    } else {
                        1.0
                    },
                    if self.max_roll > 0.14 {
                        (0.45 / self.max_roll).clamp(0.80, 1.65)
                    } else {
                        1.0
                    },
                ];
            }
            Some(StepKind::Eyes) => {
                self.draft.blink_peak = [
                    if self.max_blink_l > 0.35 {
                        self.max_blink_l.clamp(0.45, 1.0)
                    } else {
                        1.0
                    },
                    if self.max_blink_r > 0.35 {
                        self.max_blink_r.clamp(0.45, 1.0)
                    } else {
                        1.0
                    },
                ];
                self.draft.gaze_scale = [
                    if self.max_gaze_x > 0.22 {
                        (0.82 / self.max_gaze_x).clamp(0.85, 1.85)
                    } else {
                        1.0
                    },
                    if self.max_gaze_y > 0.18 {
                        (0.75 / self.max_gaze_y).clamp(0.85, 1.85)
                    } else {
                        1.0
                    },
                ];
            }
            _ => {}
        }
    }

    fn finish(&mut self) -> CalibrationProfile {
        self.active = false;
        self.completed = true;
        self.draft.calibrated = true;
        self.draft.clone()
    }

    pub fn update(&mut self, dt: f32, f: &FaceTrackingSample) -> Option<CalibrationProfile> {
        self.last_face_detected = f.detected;
        self.last_hands_detected = count_hands(f);
        if !self.active {
            return None;
        }

        let dt = dt.clamp(0.001, 0.1);
        let Some(step) = StepKind::from_index(self.step_index) else {
            return None;
        };

        match step {
            StepKind::Neutral => {
                if f.detected {
                    self.neutral_sec = (self.neutral_sec + dt).min(NEUTRAL_HOLD_SEC);
                    self.neutral_samples += 1;
                    self.pose_sum[0] += f.head_yaw;
                    self.pose_sum[1] += f.head_pitch;
                    self.pose_sum[2] += f.head_roll;
                    self.pose_sum[3] += f.head_x;
                    self.pose_sum[4] += f.head_y;
                    self.gaze_sum[0] += f.eye_gaze_x;
                    self.gaze_sum[1] += f.eye_gaze_y;
                    self.blink_sum[0] += f.blink_left;
                    self.blink_sum[1] += f.blink_right;
                    for (k, &v) in &f.arkit {
                        if k == "mouthClose" {
                            continue;
                        }
                        *self.arkit_sum.entry(k.clone()).or_insert(0.0) += v;
                    }
                    if self.rest_arm_left.is_none() {
                        self.rest_arm_left = bone_quat(f, "leftUpperArm");
                    }
                    if self.rest_arm_right.is_none() {
                        self.rest_arm_right = bone_quat(f, "rightUpperArm");
                    }
                }
            }
            StepKind::Head => {
                if f.detected {
                    let dyaw = f.head_yaw - self.draft.pose_zero[0];
                    let dpitch = f.head_pitch - self.draft.pose_zero[1];
                    let droll = f.head_roll - self.draft.pose_zero[2];
                    if dyaw < -0.22 {
                        self.turn_left = true;
                    }
                    if dyaw > 0.22 {
                        self.turn_right = true;
                    }
                    if dpitch < -0.14 {
                        self.look_up = true;
                    }
                    if dpitch > 0.14 {
                        self.look_down = true;
                    }
                    if droll < -0.13 {
                        self.tilt_left = true;
                    }
                    if droll > 0.13 {
                        self.tilt_right = true;
                    }
                    self.max_yaw = self.max_yaw.max(dyaw.abs());
                    self.max_pitch = self.max_pitch.max(dpitch.abs());
                    self.max_roll = self.max_roll.max(droll.abs());
                }
            }
            StepKind::Eyes => {
                if f.detected {
                    let bl = (f.blink_left - self.draft.blink_rest[0]).max(0.0);
                    let br = (f.blink_right - self.draft.blink_rest[1]).max(0.0);
                    self.max_blink_l = self.max_blink_l.max(f.blink_left);
                    self.max_blink_r = self.max_blink_r.max(f.blink_right);
                    if bl > 0.45 && br > 0.45 {
                        self.blink_both = true;
                    }
                    if bl > 0.42 && bl - br > 0.22 {
                        self.wink_left = true;
                    }
                    if br > 0.42 && br - bl > 0.22 {
                        self.wink_right = true;
                    }
                    let gx = f.eye_gaze_x - self.draft.gaze_zero[0];
                    let gy = f.eye_gaze_y - self.draft.gaze_zero[1];
                    if gx < -0.22 {
                        self.gaze_left = true;
                    }
                    if gx > 0.22 {
                        self.gaze_right = true;
                    }
                    self.max_gaze_x = self.max_gaze_x.max(gx.abs());
                    self.max_gaze_y = self.max_gaze_y.max(gy.abs());
                }
            }
            StepKind::Face => {
                if f.detected {
                    for (k, &v) in &f.arkit {
                        if k == "mouthClose" {
                            continue;
                        }
                        if v > 0.18 {
                            let entry = self.draft.arkit_peak.entry(k.clone()).or_insert(0.0);
                            *entry = entry.max(v.clamp(0.0, 1.0));
                        }
                    }
                    let jaw = f
                        .arkit
                        .get("jawOpen")
                        .copied()
                        .unwrap_or(0.0)
                        .max(f.mouth_aa);
                    let smile = f
                        .arkit
                        .get("mouthSmileLeft")
                        .copied()
                        .unwrap_or(0.0)
                        .max(f.arkit.get("mouthSmileRight").copied().unwrap_or(0.0))
                        .max(f.happy);
                    let pucker = f
                        .arkit
                        .get("mouthPucker")
                        .copied()
                        .unwrap_or(0.0)
                        .max(f.arkit.get("mouthFunnel").copied().unwrap_or(0.0))
                        .max(f.mouth_ou)
                        .max(f.mouth_oh);
                    let brow_up = f
                        .arkit
                        .get("browInnerUp")
                        .copied()
                        .unwrap_or(0.0)
                        .max(f.arkit.get("browOuterUpLeft").copied().unwrap_or(0.0))
                        .max(f.arkit.get("browOuterUpRight").copied().unwrap_or(0.0));
                    let brow_down = f
                        .arkit
                        .get("browDownLeft")
                        .copied()
                        .unwrap_or(0.0)
                        .max(f.arkit.get("browDownRight").copied().unwrap_or(0.0));

                    if jaw > 0.36 {
                        self.mouth_open = true;
                    }
                    if smile > 0.35 {
                        self.mouth_smile = true;
                    }
                    if pucker > 0.28 {
                        self.mouth_pucker = true;
                    }
                    if brow_up > 0.24 {
                        self.brows_up = true;
                    }
                    if brow_down > 0.22 {
                        self.brows_down = true;
                    }
                }
            }
            StepKind::Arms => {
                if f.detected {
                    let dx = f.head_x - self.draft.pose_zero[3];
                    if dx < -0.06 {
                        self.lean_left = true;
                    }
                    if dx > 0.06 {
                        self.lean_right = true;
                    }
                }
                if arm_moved(f, "leftUpperArm", self.rest_arm_left) || has_hand(f, "left") {
                    self.arm_left_moved = true;
                }
                if arm_moved(f, "rightUpperArm", self.rest_arm_right) || has_hand(f, "right") {
                    self.arm_right_moved = true;
                }
            }
            StepKind::Hands => {
                let left = has_hand(f, "left");
                let right = has_hand(f, "right");
                if left {
                    self.hand_left_seen = true;
                }
                if right {
                    self.hand_right_seen = true;
                }
                if let Some(curl) = average_finger_curl(f) {
                    if curl < 0.34 {
                        self.palm_open = true;
                    }
                    if curl > 0.62 {
                        self.fist_closed = true;
                    }
                }
            }
        }

        let checklist = self.checklist_for(step);
        let all_done = !checklist.is_empty() && checklist.iter().all(|c| c.done);
        if all_done {
            self.auto_advance_sec += dt;
            if self.auto_advance_sec >= AUTO_ADVANCE_SEC {
                return self.next();
            }
        } else {
            self.auto_advance_sec = 0.0;
        }
        None
    }

    fn checklist_for(&self, step: StepKind) -> Vec<CalibrationCheckItem> {
        let item = |id: &str, label: &str, done: bool| CalibrationCheckItem {
            id: id.to_string(),
            label: label.to_string(),
            done,
        };
        match step {
            StepKind::Neutral => vec![
                item("face", "Face detected", self.last_face_detected),
                item("hold", "Hold still to lock center", self.neutral_sec >= NEUTRAL_HOLD_SEC),
            ],
            StepKind::Head => vec![
                item("turn_left", "Turn head left", self.turn_left),
                item("turn_right", "Turn head right", self.turn_right),
                item("nod", "Look up & down", self.look_up && self.look_down),
                item("tilt", "Tilt head left & right", self.tilt_left && self.tilt_right),
            ],
            StepKind::Eyes => vec![
                item("blink", "Blink both eyes", self.blink_both),
                item("wink_left", "Wink left eye", self.wink_left),
                item("wink_right", "Wink right eye", self.wink_right),
                item("gaze", "Look left & right", self.gaze_left && self.gaze_right),
            ],
            StepKind::Face => vec![
                item("jaw", "Open mouth wide", self.mouth_open),
                item("smile", "Smile wide", self.mouth_smile),
                item("pucker", "Pucker / O mouth", self.mouth_pucker),
                item("brows_up", "Raise eyebrows", self.brows_up),
                item("brows_down", "Furrow eyebrows", self.brows_down),
            ],
            StepKind::Arms => vec![
                item("lean", "Shift shoulders left & right", self.lean_left && self.lean_right),
                item("left_arm", "Raise left arm", self.arm_left_moved),
                item("right_arm", "Raise right arm", self.arm_right_moved),
            ],
            StepKind::Hands => vec![
                item("left_hand", "Show left hand", self.hand_left_seen),
                item("right_hand", "Show right hand", self.hand_right_seen),
                item("open", "Spread fingers open", self.palm_open),
                item("fist", "Close into a fist", self.fist_closed),
            ],
        }
    }

    pub fn snapshot(&self, profile_saved: bool) -> CalibrationState {
        if !self.active {
            return CalibrationState {
                active: false,
                completed: self.completed,
                step_id: if self.completed { "done" } else { "idle" }.to_string(),
                step_title: if self.completed { "Calibration complete" } else { "" }.to_string(),
                instruction: if self.completed {
                    "Your personal face, eye, and body calibration is saved and active."
                } else {
                    ""
                }
                .to_string(),
                step_index: if self.completed { TOTAL_STEPS } else { 0 },
                total_steps: TOTAL_STEPS,
                step_progress: if self.completed { 1.0 } else { 0.0 },
                hold_progress: 0.0,
                face_detected: self.last_face_detected,
                hands_detected: self.last_hands_detected,
                checklist: Vec::new(),
                profile_saved,
            };
        }

        let step = StepKind::from_index(self.step_index).unwrap_or(StepKind::Neutral);
        let (step_id, step_title, instruction) = step.meta();
        let checklist = self.checklist_for(step);
        let step_progress = if step == StepKind::Neutral {
            (self.neutral_sec / NEUTRAL_HOLD_SEC).clamp(0.0, 1.0)
        } else {
            let done = checklist.iter().filter(|c| c.done).count() as f32;
            (done / checklist.len().max(1) as f32).clamp(0.0, 1.0)
        };
        CalibrationState {
            active: true,
            completed: false,
            step_id: step_id.to_string(),
            step_title: step_title.to_string(),
            instruction: instruction.to_string(),
            step_index: self.step_index,
            total_steps: TOTAL_STEPS,
            step_progress,
            hold_progress: (self.auto_advance_sec / AUTO_ADVANCE_SEC).clamp(0.0, 1.0),
            face_detected: self.last_face_detected,
            hands_detected: self.last_hands_detected,
            checklist,
            profile_saved,
        }
    }
}

fn bone_quat(f: &FaceTrackingSample, name: &str) -> Option<Quat> {
    let q = f.bone_rotations.get(name)?;
    let quat = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
    (quat.length_squared() > 1e-6).then(|| quat.normalize())
}

fn arm_moved(f: &FaceTrackingSample, name: &str, rest: Option<Quat>) -> bool {
    let Some(cur) = bone_quat(f, name) else {
        return false;
    };
    let reference = rest.unwrap_or(Quat::IDENTITY);
    let angle = reference.angle_between(cur);
    angle > 0.34
}

fn has_hand(f: &FaceTrackingSample, prefix: &str) -> bool {
    let hand_key = format!("{prefix}Hand");
    let finger_key = format!("{prefix}IndexProximal");
    f.bone_rotations.contains_key(&hand_key) || f.bone_rotations.contains_key(&finger_key)
}

fn count_hands(f: &FaceTrackingSample) -> u8 {
    if let Some(dbg) = &f.debug {
        return dbg.hands_detected;
    }
    u8::from(has_hand(f, "left")) + u8::from(has_hand(f, "right"))
}

fn average_finger_curl(f: &FaceTrackingSample) -> Option<f32> {
    let mut sum = 0.0f32;
    let mut count = 0u32;
    for prefix in ["left", "right"] {
        for finger in ["Index", "Middle", "Ring", "Little"] {
            let key = format!("{prefix}{finger}Proximal");
            if let Some(q) = bone_quat(f, &key) {
                let angle = 2.0 * q.w.abs().clamp(0.0, 1.0).acos();
                sum += (angle / 1.40).clamp(0.0, 1.0);
                count += 1;
            }
        }
    }
    (count > 0).then(|| sum / count as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guided_calibration_captures_neutral_and_scales_personal_range() {
        let mut session = CalibrationSession::new();
        session.start(&CalibrationProfile::default());

        let mut rest_sample = FaceTrackingSample {
            detected: true,
            head_yaw: 0.12,
            head_pitch: -0.18,
            head_roll: 0.04,
            blink_left: 0.08,
            blink_right: 0.06,
            ..Default::default()
        };
        rest_sample.arkit.insert("browDownLeft".into(), 0.14);

        for _ in 0..90 {
            session.update(1.0 / 30.0, &rest_sample);
        }
        assert_eq!(session.snapshot(false).step_id, "head");

        let mut head = rest_sample.clone();
        head.head_yaw = 0.12 - 0.40;
        session.update(0.05, &head);
        head.head_yaw = 0.12 + 0.40;
        session.update(0.05, &head);
        head.head_pitch = -0.18 - 0.25;
        session.update(0.05, &head);
        head.head_pitch = -0.18 + 0.25;
        session.update(0.05, &head);
        head.head_roll = 0.04 - 0.22;
        session.update(0.05, &head);
        head.head_roll = 0.04 + 0.22;
        for _ in 0..25 {
            session.update(0.05, &head);
        }
        assert_eq!(session.snapshot(false).step_id, "eyes");

        let mut eyes = rest_sample.clone();
        eyes.blink_left = 0.72;
        eyes.blink_right = 0.70;
        session.update(0.05, &eyes);
        eyes.blink_left = 0.72;
        eyes.blink_right = 0.10;
        session.update(0.05, &eyes);
        eyes.blink_left = 0.10;
        eyes.blink_right = 0.70;
        session.update(0.05, &eyes);
        eyes.eye_gaze_x = -0.4;
        session.update(0.05, &eyes);
        eyes.eye_gaze_x = 0.4;
        for _ in 0..25 {
            session.update(0.05, &eyes);
        }
        assert_eq!(session.snapshot(false).step_id, "face");

        let mut face = rest_sample.clone();
        face.arkit.insert("jawOpen".into(), 0.65);
        face.arkit.insert("mouthSmileLeft".into(), 0.60);
        face.arkit.insert("mouthPucker".into(), 0.55);
        face.arkit.insert("browInnerUp".into(), 0.50);
        face.arkit.insert("browDownLeft".into(), 0.64);
        for _ in 0..25 {
            session.update(0.05, &face);
        }
        assert_eq!(session.snapshot(false).step_id, "arms");

        let profile = session.skip().or_else(|| session.skip()).expect("profile completed");
        assert!(profile.calibrated);
        assert!((profile.pose_zero[0] - 0.12).abs() < 0.01);
        assert!((profile.pose_zero[1] + 0.18).abs() < 0.01);

        let centered = profile.apply_pose(&rest_sample);
        assert!(centered[0].abs() < 0.01);
        assert!(centered[1].abs() < 0.01);

        let blink_at_peak = profile.apply_blinks(&FaceTrackingSample {
            blink_left: 0.72,
            blink_right: 0.70,
            ..Default::default()
        });
        assert!(blink_at_peak[0] > 0.95);
        assert!(blink_at_peak[1] > 0.95);

        let brow_rest = profile.apply_arkit("browDownLeft", 0.14).unwrap();
        let brow_peak = profile.apply_arkit("browDownLeft", 0.64).unwrap();
        assert!(brow_rest < 0.02);
        assert!(brow_peak > 0.95);
    }
}
