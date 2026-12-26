use crate::calibration::{CalibrationProfile, CalibrationSession};
use crate::idle::IdleAnimator;
use crate::kinematics::BodyKinematicsEngine;
use crate::presence::Presence;
use crate::steady::{Band, Flow, NoiseFloor, RestingCalibrator, Steady, smoothstep};
use crate::vmc::VmcSnapshot;
use crate::voice::{Mouth, vowels_open};
use glam::Quat;
use std::collections::BTreeMap;
use std::time::Duration;
use waytuber_core::{CalibrationState, FaceTrackingSample, TrackingConfig, TrackingFrame};

const UNSEEN: f32 = 0.3;
const SEEN: f32 = 0.7;
const ARTICULATION: f32 = 0.02;
const HANDOVER: f32 = 0.08;
const BAND_BROWS: usize = 0;
const BAND_EYES: usize = 1;
const BAND_SMILE: usize = 2;
const BAND_MOUTH: usize = 3;

const FLOW_BANDS: [Band; 4] = [
    Band { still: 1.6, quick: 18.0 },
    Band { still: 2.2, quick: 24.0 },
    Band { still: 1.8, quick: 20.0 },
    Band { still: 2.4, quick: 26.0 },
];

const ARKIT_FLOW_CHANNELS: [(&str, usize); 50] = [
    ("browDownLeft", BAND_BROWS),
    ("browDownRight", BAND_BROWS),
    ("browInnerUp", BAND_BROWS),
    ("browOuterUpLeft", BAND_BROWS),
    ("browOuterUpRight", BAND_BROWS),
    ("eyeLookDownLeft", BAND_EYES),
    ("eyeLookDownRight", BAND_EYES),
    ("eyeLookInLeft", BAND_EYES),
    ("eyeLookInRight", BAND_EYES),
    ("eyeLookOutLeft", BAND_EYES),
    ("eyeLookOutRight", BAND_EYES),
    ("eyeLookUpLeft", BAND_EYES),
    ("eyeLookUpRight", BAND_EYES),
    ("eyeSquintLeft", BAND_EYES),
    ("eyeSquintRight", BAND_EYES),
    ("eyeWideLeft", BAND_EYES),
    ("eyeWideRight", BAND_EYES),
    ("cheekSquintLeft", BAND_SMILE),
    ("cheekSquintRight", BAND_SMILE),
    ("noseSneerLeft", BAND_SMILE),
    ("noseSneerRight", BAND_SMILE),
    ("mouthSmileLeft", BAND_SMILE),
    ("mouthSmileRight", BAND_SMILE),
    ("mouthFrownLeft", BAND_SMILE),
    ("mouthFrownRight", BAND_SMILE),
    ("mouthDimpleLeft", BAND_SMILE),
    ("mouthDimpleRight", BAND_SMILE),
    ("jawForward", BAND_MOUTH),
    ("jawLeft", BAND_MOUTH),
    ("jawOpen", BAND_MOUTH),
    ("jawRight", BAND_MOUTH),
    ("mouthClose", BAND_MOUTH),
    ("mouthFunnel", BAND_MOUTH),
    ("mouthLeft", BAND_MOUTH),
    ("mouthLowerDownLeft", BAND_MOUTH),
    ("mouthLowerDownRight", BAND_MOUTH),
    ("mouthPressLeft", BAND_MOUTH),
    ("mouthPressRight", BAND_MOUTH),
    ("mouthPucker", BAND_MOUTH),
    ("mouthRight", BAND_MOUTH),
    ("mouthRollLower", BAND_MOUTH),
    ("mouthRollUpper", BAND_MOUTH),
    ("mouthShrugLower", BAND_MOUTH),
    ("mouthShrugUpper", BAND_MOUTH),
    ("mouthStretchLeft", BAND_MOUTH),
    ("mouthStretchRight", BAND_MOUTH),
    ("mouthUpperUpLeft", BAND_MOUTH),
    ("mouthUpperUpRight", BAND_MOUTH),
    ("cheekPuff", BAND_MOUTH),
    ("tongueOut", BAND_MOUTH),
];

const TONGUE_HUSH_KEYS: [&str; 13] = [
    "mouthClose",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthFunnel",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthLeft",
    "mouthRight",
];

const TONGUE_DIR_NOISE: NoiseFloor = NoiseFloor {
    floor: 4.0,
    size: 0.04,
};

const SIDELONG_ATTEN: [(&str, f32); 4] = [
    ("mouthPucker", 0.45),
    ("mouthFunnel", 0.45),
    ("mouthRollLower", 0.75),
    ("mouthRollUpper", 0.75),
];

fn elastic_shape(v: f32, gain: f32, max_w: f32) -> f32 {
    let v = v.max(0.0);
    if gain <= 1.0 {
        return v.min(max_w);
    }
    let knee = 0.0375 * (gain - 1.0);
    let shaped = v * gain * (v * v) / (v * v + knee * knee + 1e-6);
    shaped.clamp(0.0, max_w)
}

fn post_arkit_elastic(name: &str, v: f32, calibrated: bool) -> f32 {
    let (gain, max_w) = if calibrated {
        match name {
            "browDownLeft" | "browDownRight" => (1.85, 2.15),
            "browInnerUp" => (1.55, 1.70),
            "browOuterUpLeft" | "browOuterUpRight" => (1.35, 1.45),
            "mouthFrownLeft" | "mouthFrownRight" => (1.35, 1.38),
            "mouthSmileLeft" | "mouthSmileRight" => (1.24, 1.35),
            "noseSneerLeft" | "noseSneerRight" => (1.28, 1.38),
            "cheekPuff" => (1.30, 1.38),
            "mouthPucker" => (1.15, 1.18),
            "mouthLeft" | "mouthRight" => (1.20, 1.05),
            "tongueOut" => (1.18, 1.15),
            "eyeBlinkLeft" | "eyeBlinkRight" | "mouthClose" => (1.0, 1.05),
            _ => (1.18, 1.32),
        }
    } else {
        match name {
            "browDownLeft" | "browDownRight" => (2.40, 2.20),
            "browInnerUp" => (1.80, 1.72),
            "browOuterUpLeft" | "browOuterUpRight" => (1.52, 1.48),
            "mouthFrownLeft" | "mouthFrownRight" => (1.55, 1.40),
            "mouthSmileLeft" | "mouthSmileRight" => (1.36, 1.38),
            "noseSneerLeft" | "noseSneerRight" => (1.42, 1.40),
            "cheekPuff" => (1.45, 1.40),
            "mouthLeft" | "mouthRight" => (1.35, 1.05),
            "jawOpen" => (1.28, 1.25),
            "mouthFunnel" | "mouthPucker" => (1.25, 1.20),
            "mouthUpperUpLeft" | "mouthUpperUpRight" | "mouthLowerDownLeft" | "mouthLowerDownRight" => (1.30, 1.35),
            "mouthStretchLeft" | "mouthStretchRight" => (1.28, 1.35),
            "tongueOut" => (1.25, 1.15),
            "eyeBlinkLeft" | "eyeBlinkRight" | "mouthClose" => (1.0, 1.05),
            _ => (1.18, 1.32),
        }
    };
    elastic_shape(v, gain, max_w)
}

#[derive(Debug, Default)]
pub struct ExternalTrackingInput {
    pub mic_rms: f32,
    pub mouth: Option<Mouth>,
    pub face: FaceTrackingSample,
    pub vmc: VmcSnapshot,
    pub manual_expressions: BTreeMap<String, f32>,
}

pub struct TrackingCombiner {
    idle: IdleAnimator,
    presence: Presence,
    current: TrackingFrame,
    talk_hold_sec: f32,
    mouth: Mouth,
    hidden: f32,
    bone_hold: BTreeMap<String, f32>,
    pose_steady: [Steady; 7],
    tongue_dir_steady: [Steady; 2],
    arkit_flow: Flow,
    arkit_steady: BTreeMap<String, Steady>,
    kinematics: BodyKinematicsEngine,
    kinematics_active: bool,
    calibrator: RestingCalibrator,
    profile: CalibrationProfile,
    session: CalibrationSession,
    pending_pose_zero: bool,
}

impl TrackingCombiner {
    pub fn new() -> Self {
        Self {
            idle: IdleAnimator::new(),
            presence: Presence::default(),
            current: TrackingFrame::default(),
            talk_hold_sec: 0.0,
            mouth: Mouth::default(),
            hidden: 0.0,
            bone_hold: BTreeMap::new(),
            pose_steady: [Steady::default(); 7],
            tongue_dir_steady: [Steady::default(); 2],
            arkit_flow: Flow::new(
                FLOW_BANDS.to_vec(),
                ARKIT_FLOW_CHANNELS.iter().map(|(_, g)| *g),
            ),
            arkit_steady: BTreeMap::new(),
            kinematics: BodyKinematicsEngine::new(),
            kinematics_active: false,
            calibrator: RestingCalibrator::default(),
            profile: CalibrationProfile::default(),
            session: CalibrationSession::new(),
            pending_pose_zero: false,
        }
    }

    pub fn set_profile(&mut self, profile: CalibrationProfile) {
        self.profile = profile;
        self.calibrator.reset();
        self.arkit_flow.reset();
    }

    pub fn profile(&self) -> &CalibrationProfile {
        &self.profile
    }

    pub fn is_calibrating(&self) -> bool {
        self.session.is_active()
    }

    pub fn calibration_state(&self) -> CalibrationState {
        self.session.snapshot(self.profile.calibrated)
    }

    pub fn start_calibration(&mut self) -> CalibrationState {
        self.session.start(&self.profile);
        self.calibration_state()
    }

    pub fn calibration_next(&mut self) -> (CalibrationState, Option<CalibrationProfile>) {
        let completed = self.session.next();
        if let Some(ref p) = completed {
            self.set_profile(p.clone());
        }
        (self.calibration_state(), completed)
    }

    pub fn calibration_back(&mut self) -> CalibrationState {
        self.session.back();
        self.calibration_state()
    }

    pub fn calibration_skip(&mut self) -> (CalibrationState, Option<CalibrationProfile>) {
        let completed = self.session.skip();
        if let Some(ref p) = completed {
            self.set_profile(p.clone());
        }
        (self.calibration_state(), completed)
    }

    pub fn cancel_calibration(&mut self) -> CalibrationState {
        self.session.cancel();
        self.calibration_state()
    }

    pub fn reset_calibration(&mut self) -> CalibrationState {
        self.session.cancel();
        self.set_profile(CalibrationProfile::default());
        self.calibration_state()
    }

    pub fn tick_calibration(&mut self, dt: f32, face: &FaceTrackingSample) -> Option<CalibrationProfile> {
        let completed = if face.bone_rotations.is_empty() && !self.current.bone_rotations.is_empty() {
            let mut merged = face.clone();
            merged.bone_rotations = self.current.bone_rotations.clone();
            self.session.update(dt, &merged)
        } else {
            self.session.update(dt, face)
        };
        if let Some(ref p) = completed {
            self.set_profile(p.clone());
        }
        completed
    }

    pub fn recalibrate(&mut self) {
        self.calibrator.reset();
        self.arkit_flow.reset();
        self.pending_pose_zero = true;
    }

    pub fn update(
        &mut self,
        dt: f32,
        cfg: &TrackingConfig,
        frozen: bool,
        input: &ExternalTrackingInput,
    ) -> &TrackingFrame {
        if frozen {
            return &self.current;
        }

        let mut target = TrackingFrame::default();
        let idle = self.idle.step(dt);

        let vmc_fresh = cfg.vmc_enabled
            && input
                .vmc
                .last_packet
                .is_some_and(|t| t.elapsed() < Duration::from_secs(2));
        let elsewhere = vmc_fresh || (input.face.detected && !input.face.native_direct);
        let native = (cfg.camera_portal_enabled && !elsewhere)
            .then(|| self.presence.follow(&input.face, cfg.idle_enabled.then_some(&idle), dt));
        let shown = if let Some(face) = &native {
            face.mouth_shown.unwrap_or(1.0)
        } else if cfg.camera_portal_enabled && input.face.detected {
            input.face.mouth_shown.unwrap_or(1.0)
        } else {
            f32::from(vmc_fresh && !input.vmc.blendshapes.is_empty())
        };
        let hidden = input.mouth.map_or(0.0, |mouth| {
            self.mouth.follow(&mouth, 1.0 - (-dt / ARTICULATION).exp());
            1.0 - smoothstep(shown, UNSEEN, SEEN)
        });
        self.hidden += (hidden - self.hidden) * (1.0 - (-dt / HANDOVER).exp());

        if cfg.idle_enabled {
            target.head_yaw += idle.head_yaw;
            target.head_pitch += idle.head_pitch;
            target.head_roll += idle.head_roll;
            target.eye_gaze_x = idle.gaze_x;
            target.eye_gaze_y = idle.gaze_y;
            target.blink_left = idle.blink;
            target.blink_right = idle.blink;
            target.breath = idle.breath;
            target.body_sway = idle.body_sway;
        }

        if let Some(f) = native {
            self.current.head_yaw = f.head_yaw;
            self.current.head_pitch = f.head_pitch;
            self.current.head_roll = f.head_roll;
            self.current.head_x = f.head_x;
            self.current.head_y = f.head_y;
            self.current.head_z = f.head_z;
            self.current.eye_gaze_x = f.eye_gaze_x;
            self.current.eye_gaze_y = f.eye_gaze_y;
            self.current.blink_left = f.blink_left;
            self.current.blink_right = f.blink_right;
            self.current.mouth_aa = f.mouth_aa;
            self.current.mouth_ih = f.mouth_ih;
            self.current.mouth_ou = f.mouth_ou;
            self.current.mouth_ee = f.mouth_ee;
            self.current.mouth_oh = f.mouth_oh;
            self.current.mouth_open =
                vowels_open([f.mouth_aa, f.mouth_ih, f.mouth_ou, f.mouth_ee, f.mouth_oh]);
            self.current.tongue_side = f.tongue_side;
            self.current.tongue_up = f.tongue_up;
            self.current.arkit = f.arkit;
            self.current.raw_morphs = f.raw_morphs;
            self.current.native_direct = true;
            self.current.hands = f.hands;
            self.current.things = f.things;
            self.current.bone_rotations = f.bone_rotations;
            self.mouth.speak(&mut self.current, self.hidden);
            self.current.breath = target.breath;
            self.current.body_sway = target.body_sway;

            if cfg.mic_enabled {
                let level =
                    ((input.mic_rms - cfg.mic_threshold).max(0.0) * cfg.mic_gain).clamp(0.0, 1.0);
                self.current.audio_level = level;
                if level > 0.08 {
                    self.talk_hold_sec = 0.14;
                } else {
                    self.talk_hold_sec = (self.talk_hold_sec - dt).max(0.0);
                }
                self.current.talking = self.talk_hold_sec > 0.0 || self.current.mouth_open > 0.18;
            } else {
                self.current.audio_level = 0.0;
                self.current.talking = self.current.mouth_open > 0.18;
            }

            self.current.expressions.clear();
            for (expr, &w) in &input.manual_expressions {
                if w > 0.002 {
                    self.current.expressions.insert(expr.clone(), w);
                }
            }
            return &self.current;
        }
        self.current.native_direct = false;
        self.current.hands = [None; 2];
        self.current.things.clear();
        self.current.raw_morphs.clear();

        let mut rust_kinematics_bones = false;
        if cfg.camera_portal_enabled && input.face.body.is_some() {
            self.kinematics_active = true;
        }

        if cfg.camera_portal_enabled && input.face.detected {
            let f = &input.face;
            if self.pending_pose_zero {
                self.profile.pose_zero = [f.head_yaw, f.head_pitch, f.head_roll, f.head_x, f.head_y];
                self.pending_pose_zero = false;
            }
            let pose = self.profile.apply_pose(f);
            let gaze = self.profile.apply_gaze(f);
            let blinks = self.profile.apply_blinks(f);
            target.head_yaw = pose[0];
            target.head_pitch = pose[1];
            target.head_roll = pose[2];
            target.head_x = pose[3];
            target.head_y = pose[4];
            target.eye_gaze_x = gaze[0];
            target.eye_gaze_y = gaze[1];
            target.blink_left = blinks[0];
            target.blink_right = blinks[1];
            target.mouth_aa = f.mouth_aa;
            target.mouth_ih = f.mouth_ih;
            target.mouth_ou = f.mouth_ou;
            target.mouth_ee = f.mouth_ee;
            target.mouth_oh = f.mouth_oh;
            target.tongue_side = f.tongue_side.clamp(-1.0, 1.0);
            target.tongue_up = f.tongue_up.clamp(-1.0, 1.0);
            target.mouth_open = f
                .mouth_aa
                .max(f.mouth_oh * 0.9)
                .max(f.mouth_ee * 0.65)
                .max(f.mouth_ih * 0.6)
                .max(f.mouth_ou * 0.65);

            if f.happy > 0.02 {
                target.expressions.insert("happy".into(), f.happy);
            }
            if f.angry > 0.02 {
                target.expressions.insert("angry".into(), f.angry);
            }
            if f.sad > 0.02 {
                target.expressions.insert("sad".into(), f.sad);
            }
            if f.surprised > 0.02 {
                target.expressions.insert("surprised".into(), f.surprised);
            }
            if !f.arkit.is_empty() {
                let calm_face = f.mouth_aa < 0.14
                    && f.happy < 0.25
                    && f.angry < 0.25
                    && f.surprised < 0.25
                    && target.head_yaw.abs() < 0.35
                    && target.head_pitch.abs() < 0.30;
                self.calibrator.advance(dt, calm_face);
                for (name, &raw) in &f.arkit {
                    let cal = if name == "eyeBlinkLeft" {
                        blinks[0]
                    } else if name == "eyeBlinkRight" {
                        blinks[1]
                    } else if let Some(v) = self.profile.apply_arkit(name, raw) {
                        v
                    } else {
                        self.calibrator.calibrate_channel(name, raw, dt, calm_face)
                    };
                    let boosted = post_arkit_elastic(name, cal, self.profile.calibrated);
                    if boosted > 0.002 {
                        target.arkit.insert(name.clone(), boosted);
                    }
                }

                let bd_l = target.arkit.get("browDownLeft").copied().unwrap_or(0.0);
                let bd_r = target.arkit.get("browDownRight").copied().unwrap_or(0.0);
                if bd_l > 0.01 || bd_r > 0.01 {
                    let least = bd_l.min(bd_r);
                    target.arkit.insert("browDownLeft".into(), bd_l + (least - bd_l) * 0.28);
                    target.arkit.insert("browDownRight".into(), bd_r + (least - bd_r) * 0.28);
                }

                let shift_mag = target
                    .arkit
                    .get("mouthLeft")
                    .copied()
                    .unwrap_or(0.0)
                    .max(target.arkit.get("mouthRight").copied().unwrap_or(0.0));
                let askew = smoothstep(shift_mag, 0.18, 0.80);
                if askew > 0.01 {
                    for (key, share) in SIDELONG_ATTEN {
                        if let Some(v) = target.arkit.get_mut(key) {
                            *v *= 1.0 - askew * share;
                        }
                    }
                }

                if let Some(gap) = f.lip_gap_norm {
                    if gap < 0.022 {
                        let jaw = target.arkit.get("jawOpen").copied().unwrap_or(0.0);
                        if jaw < 0.30 {
                            let dampened = jaw * 0.25;
                            target.arkit.insert("jawOpen".into(), dampened);
                            if dampened > 0.08 {
                                let close = ((dampened - 0.08) * 1.4).clamp(0.0, 0.45);
                                let entry = target.arkit.entry("mouthClose".into()).or_insert(0.0);
                                *entry = entry.max(close);
                            } else {
                                target.arkit.remove("mouthClose");
                            }
                        }
                    }
                } else {
                    let jaw = target.arkit.get("jawOpen").copied().unwrap_or(0.0);
                    let close = target.arkit.get("mouthClose").copied().unwrap_or(0.0);
                    if close > 0.05 && jaw < 0.45 {
                        let closed_jaw = (jaw - close * 0.65).max(0.0);
                        target.arkit.insert("jawOpen".into(), closed_jaw);
                    }
                }

                let tongue = target.arkit.get("tongueOut").copied().unwrap_or(0.0);
                if tongue > 0.15 {
                    let hush = 1.0 - smoothstep(tongue, 0.15, 0.45) * 0.85;
                    for key in TONGUE_HUSH_KEYS {
                        if let Some(v) = target.arkit.get_mut(key) {
                            *v *= hush;
                        }
                    }
                    let jaw = target.arkit.entry("jawOpen".into()).or_insert(0.0);
                    *jaw = jaw.max((tongue * 0.36).min(0.45));
                }

                if self.profile.calibrated {
                    if let Some(&jaw_cal) = target.arkit.get("jawOpen") {
                        target.mouth_aa = target.mouth_aa.max(jaw_cal);
                        target.mouth_open = target.mouth_open.max(jaw_cal);
                    }
                    if let Some(&funnel_cal) = target.arkit.get("mouthFunnel") {
                        target.mouth_oh = target.mouth_oh.max(funnel_cal * 0.9);
                    }
                    if let Some(&pucker_cal) = target.arkit.get("mouthPucker") {
                        target.mouth_ou = target.mouth_ou.max(pucker_cal);
                    }
                }
            }
            if !self.kinematics_active {
                for (bone, &rot) in &f.bone_rotations {
                    target.bone_rotations.insert(bone.clone(), rot);
                }
            }
        }

        if cfg.camera_portal_enabled && self.kinematics_active && !vmc_fresh {
            target.bone_rotations = self.kinematics.update(input.face.body.as_ref(), dt);
            rust_kinematics_bones = true;
        }

        if vmc_fresh {
            target.head_yaw = input.vmc.head_yaw;
            target.head_pitch = input.vmc.head_pitch;
            target.head_roll = input.vmc.head_roll;
            for (bone, &rot) in &input.vmc.bone_rotations {
                target.bone_rotations.insert(bone.clone(), rot);
            }

            let b = &input.vmc.blendshapes;
            let blink = b.get("blink").copied().unwrap_or(0.0);
            target.blink_left = b.get("blink_l").or(b.get("blinkleft")).copied().unwrap_or(blink);
            target.blink_right = b.get("blink_r").or(b.get("blinkright")).copied().unwrap_or(blink);
            target.mouth_aa = b.get("a").or(b.get("aa")).copied().unwrap_or(0.0);
            target.mouth_ih = b.get("i").or(b.get("ih")).copied().unwrap_or(0.0);
            target.mouth_ou = b.get("u").or(b.get("ou")).copied().unwrap_or(0.0);
            target.mouth_ee = b.get("e").or(b.get("ee")).copied().unwrap_or(0.0);
            target.mouth_oh = b.get("o").or(b.get("oh")).copied().unwrap_or(0.0);
            target.mouth_open = target
                .mouth_aa
                .max(target.mouth_oh)
                .max(target.mouth_ee * 0.8)
                .max(target.mouth_ih * 0.6)
                .max(target.mouth_ou * 0.7);

            for (name, &val) in b {
                match name.as_str() {
                    "joy" | "happy" => {
                        target.expressions.insert("happy".into(), val);
                    }
                    "sorrow" | "sad" => {
                        target.expressions.insert("sad".into(), val);
                    }
                    "angry" => {
                        target.expressions.insert("angry".into(), val);
                    }
                    "fun" | "relaxed" => {
                        target.expressions.insert("relaxed".into(), val);
                    }
                    "surprised" => {
                        target.expressions.insert("surprised".into(), val);
                    }
                    _ => {
                        if val > 0.002 {
                            target.arkit.insert(name.clone(), val.clamp(0.0, 1.0));
                        }
                    }
                }
            }
        }

        if cfg.mic_enabled {
            let level = ((input.mic_rms - cfg.mic_threshold).max(0.0) * cfg.mic_gain).clamp(0.0, 1.0);
            target.audio_level = level;
            if level > 0.08 {
                self.talk_hold_sec = 0.14;
            } else {
                self.talk_hold_sec = (self.talk_hold_sec - dt).max(0.0);
            }
            target.talking = self.talk_hold_sec > 0.0;
        }
        self.mouth.speak(&mut target, self.hidden);

        for (expr, &w) in &input.manual_expressions {
            let entry = target.expressions.entry(expr.clone()).or_insert(0.0);
            *entry = entry.max(w);
        }

        let alpha_pose = 1.0 - (-16.0 * dt).exp();
        let alpha_mouth = 1.0 - (-26.0 * dt).exp();
        let alpha_blink = 1.0 - (-32.0 * dt).exp();

        if cfg.camera_portal_enabled && input.face.detected {
            self.current.head_yaw = self.pose_steady[0].next(target.head_yaw, NoiseFloor::POSE, dt);
            self.current.head_pitch = self.pose_steady[1].next(target.head_pitch, NoiseFloor::POSE, dt);
            self.current.head_roll = self.pose_steady[2].next(target.head_roll, NoiseFloor::POSE, dt);
            self.current.head_x = self.pose_steady[3].next(target.head_x, NoiseFloor::POSE, dt);
            self.current.head_y = self.pose_steady[4].next(target.head_y, NoiseFloor::POSE, dt);
            self.current.eye_gaze_x = self.pose_steady[5].next(target.eye_gaze_x, NoiseFloor::BLENDSHAPE, dt);
            self.current.eye_gaze_y = self.pose_steady[6].next(target.eye_gaze_y, NoiseFloor::BLENDSHAPE, dt);
        } else {
            self.current.head_yaw = lerp(self.current.head_yaw, target.head_yaw, alpha_pose);
            self.current.head_pitch = lerp(self.current.head_pitch, target.head_pitch, alpha_pose);
            self.current.head_roll = lerp(self.current.head_roll, target.head_roll, alpha_pose);
            self.current.head_x = lerp(self.current.head_x, target.head_x, alpha_pose);
            self.current.head_y = lerp(self.current.head_y, target.head_y, alpha_pose);
            self.current.eye_gaze_x = lerp(self.current.eye_gaze_x, target.eye_gaze_x, alpha_pose);
            self.current.eye_gaze_y = lerp(self.current.eye_gaze_y, target.eye_gaze_y, alpha_pose);
        }
        self.current.blink_left = lerp(self.current.blink_left, target.blink_left, alpha_blink);
        self.current.blink_right = lerp(self.current.blink_right, target.blink_right, alpha_blink);
        self.current.mouth_open = lerp(self.current.mouth_open, target.mouth_open, alpha_mouth);
        self.current.mouth_aa = lerp(self.current.mouth_aa, target.mouth_aa, alpha_mouth);
        self.current.mouth_ih = lerp(self.current.mouth_ih, target.mouth_ih, alpha_mouth);
        self.current.mouth_ou = lerp(self.current.mouth_ou, target.mouth_ou, alpha_mouth);
        self.current.mouth_ee = lerp(self.current.mouth_ee, target.mouth_ee, alpha_mouth);
        self.current.mouth_oh = lerp(self.current.mouth_oh, target.mouth_oh, alpha_mouth);
        self.current.audio_level = lerp(self.current.audio_level, target.audio_level, alpha_mouth);
        self.current.breath = target.breath;
        self.current.body_sway = target.body_sway;
        self.current.talking = target.talking || target.mouth_open > 0.18;

        let tongue_active = target.arkit.get("tongueOut").copied().unwrap_or(0.0) > 0.08;
        let tgt_tside = if tongue_active { target.tongue_side } else { 0.0 };
        let tgt_tup = if tongue_active { target.tongue_up } else { 0.0 };
        self.current.tongue_side = self.tongue_dir_steady[0]
            .next(tgt_tside, TONGUE_DIR_NOISE, dt)
            .clamp(-1.0, 1.0);
        self.current.tongue_up = self.tongue_dir_steady[1]
            .next(tgt_tup, TONGUE_DIR_NOISE, dt)
            .clamp(-1.0, 1.0);

        let mut all_keys: Vec<String> = self.current.expressions.keys().cloned().collect();
        for k in target.expressions.keys() {
            if !self.current.expressions.contains_key(k) {
                all_keys.push(k.clone());
            }
        }
        for k in all_keys {
            let cur = self.current.expressions.get(&k).copied().unwrap_or(0.0);
            let tgt = target.expressions.get(&k).copied().unwrap_or(0.0);
            let next = lerp(cur, tgt, alpha_pose);
            if next < 0.002 && tgt == 0.0 {
                self.current.expressions.remove(&k);
            } else {
                self.current.expressions.insert(k, next);
            }
        }

        if !target.arkit.is_empty() || !self.current.arkit.is_empty() {
            let mut seen = [0.0f32; ARKIT_FLOW_CHANNELS.len()];
            let steps = [dt; ARKIT_FLOW_CHANNELS.len()];
            for (i, (name, _)) in ARKIT_FLOW_CHANNELS.iter().enumerate() {
                seen[i] = target.arkit.get(*name).copied().unwrap_or(0.0);
            }
            let smoothed = self.arkit_flow.next(&seen, &steps);
            for ((name, _), val) in ARKIT_FLOW_CHANNELS.iter().zip(smoothed) {
                let next = val.clamp(0.0, 2.4);
                if next < 0.002 && target.arkit.get(*name).copied().unwrap_or(0.0) == 0.0 {
                    self.current.arkit.remove(*name);
                } else {
                    self.current.arkit.insert((*name).to_string(), next);
                }
            }

            let mut extra_keys: Vec<String> = self
                .current
                .arkit
                .keys()
                .chain(target.arkit.keys())
                .filter(|k| !ARKIT_FLOW_CHANNELS.iter().any(|(c, _)| c == &k.as_str()))
                .cloned()
                .collect();
            extra_keys.sort();
            extra_keys.dedup();
            for k in extra_keys {
                let tgt = target.arkit.get(&k).copied().unwrap_or(0.0);
                let floor = if k.starts_with("eyeBlink") {
                    NoiseFloor::BLINK
                } else {
                    NoiseFloor::BLENDSHAPE
                };
                let next = self
                    .arkit_steady
                    .entry(k.clone())
                    .or_default()
                    .next(tgt, floor, dt)
                    .clamp(0.0, 1.0);
                if next < 0.002 && tgt == 0.0 {
                    self.current.arkit.remove(&k);
                } else {
                    self.current.arkit.insert(k, next);
                }
            }
        }

        if rust_kinematics_bones {
            self.current.bone_rotations = target.bone_rotations;
            self.bone_hold.clear();
        } else {
            let mut bone_keys: Vec<String> = self.current.bone_rotations.keys().cloned().collect();
            for k in target.bone_rotations.keys() {
                if !self.current.bone_rotations.contains_key(k) {
                    bone_keys.push(k.clone());
                }
            }
            for k in bone_keys {
                if let Some(&t) = target.bone_rotations.get(&k) {
                    let raw = Quat::from_xyzw(t[0], t[1], t[2], t[3]);
                    let tgt = if raw.length_squared() > 1e-8 {
                        raw.normalize()
                    } else {
                        Quat::IDENTITY
                    };
                    let next = match self.current.bone_rotations.get(&k) {
                        Some(prev) => {
                            let cur = Quat::from_xyzw(prev[0], prev[1], prev[2], prev[3]);
                            cur.slerp(tgt, alpha_pose)
                        }
                        None => tgt,
                    };
                    self.current
                        .bone_rotations
                        .insert(k.clone(), [next.x, next.y, next.z, next.w]);
                    self.bone_hold.insert(k, 0.25);
                } else {
                    let remaining = self.bone_hold.get(&k).copied().unwrap_or(0.0) - dt;
                    if remaining <= 0.0 {
                        self.bone_hold.remove(&k);
                        self.current.bone_rotations.remove(&k);
                    } else {
                        self.bone_hold.insert(k, remaining);
                    }
                }
            }
        }

        &self.current
    }
}

impl Default for TrackingCombiner {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice::SPOKEN;

    #[test]
    fn mic_lipsync_drives_mouth_and_talking_state() {
        let mut combiner = TrackingCombiner::new();
        let cfg = TrackingConfig::default();
        let ext = ExternalTrackingInput {
            mic_rms: 0.1,
            mouth: Some(wide_open()),
            ..Default::default()
        };
        for _ in 0..10 {
            combiner.update(0.05, &cfg, false, &ext);
        }
        let frame = combiner.update(0.05, &cfg, false, &ext);
        assert!(frame.talking);
        assert!(frame.mouth_open > 0.6);
        assert!(frame.arkit["jawOpen"] > 0.6);
    }

    fn wide_open() -> Mouth {
        Mouth(SPOKEN.map(|(name, _)| if name == "jawOpen" { 0.8 } else { 0.0 }))
    }

    #[test]
    fn the_voice_moves_the_lips_only_while_the_camera_cannot_see_them() {
        let mut combiner = TrackingCombiner::new();
        let cfg = TrackingConfig {
            camera_portal_enabled: true,
            ..TrackingConfig::default()
        };
        let input = |mouth: Option<Mouth>, mouth_shown: f32| ExternalTrackingInput {
            mouth,
            face: FaceTrackingSample {
                detected: true,
                native_direct: true,
                mouth_shown: Some(mouth_shown),
                raw_morphs: BTreeMap::from([("jaw".into(), 0.1), ("browInnerL".into(), 0.4)]),
                ..Default::default()
            },
            ..Default::default()
        };
        (0..60).for_each(|_| _ = combiner.update(1.0 / 60.0, &cfg, false, &input(None, 1.0)));
        let mut jaw = |mouth: Option<Mouth>, mouth_shown: f32| {
            let ext = input(mouth, mouth_shown);
            let mut before = combiner.update(1.0 / 60.0, &cfg, false, &ext).raw_morphs["jaw"];
            for _ in 0..60 {
                let morphs = &combiner.update(1.0 / 60.0, &cfg, false, &ext).raw_morphs;
                assert!((morphs["jaw"] - before).abs() < 0.2, "the jaw jumped");
                assert_eq!(morphs["browInnerL"], 0.4);
                before = morphs["jaw"];
            }
            before
        };
        assert!((jaw(Some(wide_open()), 1.0) - 0.1).abs() < 1e-3);
        assert!((jaw(Some(wide_open()), 0.0) - 0.8).abs() < 1e-2);
        assert!((jaw(Some(wide_open()), 1.0) - 0.1).abs() < 1e-3);
        assert!((jaw(None, 0.0) - 0.1).abs() < 1e-3);
    }

    #[test]
    fn face_tracker_drives_mouth_blink_gaze_and_pose() {
        let mut combiner = TrackingCombiner::new();
        let mut cfg = TrackingConfig::default();
        cfg.camera_portal_enabled = true;
        cfg.mic_enabled = false;
        let ext = ExternalTrackingInput {
            face: FaceTrackingSample {
                detected: true,
                head_yaw: 0.3,
                blink_left: 0.9,
                mouth_aa: 0.85,
                happy: 0.7,
                ..Default::default()
            },
            ..Default::default()
        };
        let frame = combiner.update(0.2, &cfg, false, &ext);
        assert!(frame.head_yaw > 0.2);
        assert!(frame.blink_left > 0.7);
        assert!(frame.mouth_aa > 0.7);
        assert!(frame.expressions.get("happy").copied().unwrap_or(0.0) > 0.5);
    }

    #[test]
    fn frozen_pose_holds_previous_frame() {
        let mut combiner = TrackingCombiner::new();
        let cfg = TrackingConfig::default();
        let mut ext = ExternalTrackingInput::default();
        ext.manual_expressions.insert("happy".into(), 1.0);
        let before = combiner.update(0.2, &cfg, false, &ext).clone();

        ext.manual_expressions.clear();
        ext.mic_rms = 0.4;
        let frozen = combiner.update(0.2, &cfg, true, &ext);
        assert_eq!(before, *frozen);
    }

    #[test]
    fn arkit_passthrough_coordinates_lip_gap_and_tongue() {
        let mut combiner = TrackingCombiner::new();
        let mut cfg = TrackingConfig::default();
        cfg.camera_portal_enabled = true;
        cfg.mic_enabled = false;

        let mut rest_arkit = BTreeMap::new();
        rest_arkit.insert("jawOpen".into(), 0.04);
        rest_arkit.insert("mouthClose".into(), 0.20);
        let rest_ext = ExternalTrackingInput {
            face: FaceTrackingSample {
                detected: true,
                lip_gap_norm: Some(0.01),
                arkit: rest_arkit,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut close_at_rest = 1.0;
        for _ in 0..15 {
            let f = combiner.update(1.0 / 30.0, &cfg, false, &rest_ext);
            close_at_rest = f.arkit.get("mouthClose").copied().unwrap_or(0.0);
        }
        assert!(
            close_at_rest < 0.05,
            "resting closed lips should not pin mouthClose high, got {close_at_rest}"
        );

        let mut tongue_arkit = BTreeMap::new();
        tongue_arkit.insert("jawOpen".into(), 0.05);
        tongue_arkit.insert("mouthPucker".into(), 0.70);
        tongue_arkit.insert("tongueOut".into(), 0.75);
        let tongue_ext = ExternalTrackingInput {
            face: FaceTrackingSample {
                detected: true,
                lip_gap_norm: Some(0.10),
                arkit: tongue_arkit,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut jaw = 0.0;
        let mut pucker = 1.0;
        let mut tongue = 0.0;
        for _ in 0..20 {
            let f = combiner.update(1.0 / 30.0, &cfg, false, &tongue_ext);
            jaw = f.arkit.get("jawOpen").copied().unwrap_or(0.0);
            pucker = f.arkit.get("mouthPucker").copied().unwrap_or(0.0);
            tongue = f.arkit.get("tongueOut").copied().unwrap_or(0.0);
        }
        assert!(tongue > 0.65, "tongueOut should pass strongly, got {tongue}");
        assert!(jaw > 0.20, "tongueOut should open jaw enough to avoid clipping, got {jaw}");
        assert!(pucker < 0.25, "tongueOut should hush conflicting pucker, got {pucker}");
    }
}
