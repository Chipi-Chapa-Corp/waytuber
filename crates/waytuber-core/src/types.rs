use crate::things::Thing;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::time::Duration;

pub const GAZE_REACH: [f32; 2] = [0.55, 0.40];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorRgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl ColorRgba {
    pub const TRANSPARENT: Self = Self {
        r: 0,
        g: 0,
        b: 0,
        a: 0,
    };
    pub const CHROMA_GREEN: Self = Self {
        r: 0,
        g: 255,
        b: 0,
        a: 255,
    };
    pub const DEFAULT_STUDIO: Self = Self {
        r: 18,
        g: 22,
        b: 34,
        a: 255,
    };

    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub fn to_f64_array(self) -> [f64; 4] {
        [
            self.r as f64 / 255.0,
            self.g as f64 / 255.0,
            self.b as f64 / 255.0,
            self.a as f64 / 255.0,
        ]
    }

    pub fn to_hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}{:02x}", self.r, self.g, self.b, self.a)
    }
}

impl Default for ColorRgba {
    fn default() -> Self {
        Self::DEFAULT_STUDIO
    }
}

impl fmt::Display for ColorRgba {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

#[derive(Debug, thiserror::Error)]
#[error("invalid color '{0}': expected #RRGGBB, #RRGGBBAA, 'transparent', 'chroma', or 'studio'")]
pub struct ColorParseError(pub String);

impl FromStr for ColorRgba {
    type Err = ColorParseError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "transparent" | "none" => return Ok(Self::TRANSPARENT),
            "chroma" | "green" | "greenscreen" => return Ok(Self::CHROMA_GREEN),
            "studio" | "default" => return Ok(Self::DEFAULT_STUDIO),
            _ => {}
        }
        let hex = s.strip_prefix('#').unwrap_or(&s);
        let parse_byte = |i: usize| -> Result<u8, ColorParseError> {
            u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| ColorParseError(raw.to_string()))
        };
        match hex.len() {
            6 => Ok(Self::new(parse_byte(0)?, parse_byte(2)?, parse_byte(4)?, 255)),
            8 => Ok(Self::new(
                parse_byte(0)?,
                parse_byte(2)?,
                parse_byte(4)?,
                parse_byte(6)?,
            )),
            _ => Err(ColorParseError(raw.to_string())),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraConfig {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub node_name: String,
    pub node_description: String,
    pub background: ColorRgba,
    pub auto_start: bool,
    pub lazy_render: bool,
}

impl CameraConfig {
    pub fn frame_period(&self) -> Duration {
        Duration::from_secs(1) / self.fps.clamp(5, 120)
    }
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: 30,
            node_name: "waytuber-camera".to_string(),
            node_description: "Waytuber Virtual Camera".to_string(),
            background: ColorRgba::DEFAULT_STUDIO,
            auto_start: true,
            lazy_render: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoseOverride {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub zoom: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub look_x: f32,
    pub look_y: f32,
    pub frozen: bool,
}

impl Default for PoseOverride {
    fn default() -> Self {
        Self {
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            zoom: 1.0,
            offset_x: 0.0,
            offset_y: 0.0,
            look_x: 0.0,
            look_y: 0.0,
            frozen: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ObjectsConfig {
    pub props: bool,
    pub camera_cutouts: bool,
}

impl Default for ObjectsConfig {
    fn default() -> Self {
        Self { props: true, camera_cutouts: false }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackingConfig {
    pub mic_enabled: bool,
    pub mic_threshold: f32,
    pub mic_gain: f32,
    pub vmc_enabled: bool,
    pub vmc_port: u16,
    pub camera_portal_enabled: bool,
    pub idle_enabled: bool,
    #[serde(default)]
    pub camera_device: Option<String>,
    #[serde(default = "TrackingConfig::typical_webcam_fov")]
    pub camera_diagonal_fov_deg: f32,
    #[serde(default)]
    pub debug_overlay: bool,
    #[serde(default)]
    pub objects: ObjectsConfig,
}

impl TrackingConfig {
    pub fn typical_webcam_fov() -> f32 {
        78.0
    }
}

impl Default for TrackingConfig {
    fn default() -> Self {
        Self {
            camera_diagonal_fov_deg: Self::typical_webcam_fov(),
            mic_enabled: true,
            mic_threshold: 0.008,
            mic_gain: 14.0,
            vmc_enabled: true,
            vmc_port: 39539,
            camera_portal_enabled: false,
            idle_enabled: true,
            camera_device: None,
            debug_overlay: false,
            objects: ObjectsConfig::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TrackingDebugData {
    #[serde(default)]
    pub face_pts: Vec<[f32; 2]>,
    #[serde(default)]
    pub eye_pts: Vec<[f32; 2]>,
    #[serde(default)]
    pub lip_pts: Vec<[f32; 2]>,
    #[serde(default)]
    pub pose_lines: Vec<[f32; 4]>,
    #[serde(default)]
    pub hand_lines: Vec<[f32; 4]>,
    #[serde(default)]
    pub mouth_shown: f32,
    #[serde(default)]
    pub tracker_fps: f32,
    #[serde(default)]
    pub hands_detected: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct FaceCropAnchors {
    pub left_eye: [f32; 4],
    pub right_eye: [f32; 4],
    pub mouth: [f32; 4],
    pub roll: f32,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RawPoseObservation {
    pub shoulders_2d: [[f32; 3]; 2],
    pub elbows_2d: [[f32; 3]; 2],
    pub wrists_2d: [[f32; 3]; 2],
    pub shoulders_3d: [[f32; 3]; 2],
    pub elbows_3d: [[f32; 3]; 2],
    pub wrists_3d: [[f32; 3]; 2],
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RawHandObservation {
    pub handedness: String,
    pub score: f32,
    pub flat: Vec<[f32; 3]>,
    pub world: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RawBodyObservation {
    #[serde(default)]
    pub face_span: f32,
    #[serde(default)]
    pub pose: Option<RawPoseObservation>,
    #[serde(default)]
    pub hands: Vec<RawHandObservation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceTrackingSample {
    pub detected: bool,
    #[serde(default)]
    pub head_yaw: f32,
    #[serde(default)]
    pub head_pitch: f32,
    #[serde(default)]
    pub head_roll: f32,
    #[serde(default)]
    pub head_x: f32,
    #[serde(default)]
    pub head_y: f32,
    #[serde(default)]
    pub head_z: f32,
    #[serde(default)]
    pub eye_gaze_x: f32,
    #[serde(default)]
    pub eye_gaze_y: f32,
    #[serde(default)]
    pub blink_left: f32,
    #[serde(default)]
    pub blink_right: f32,
    #[serde(default)]
    pub mouth_aa: f32,
    #[serde(default)]
    pub mouth_ih: f32,
    #[serde(default)]
    pub mouth_ou: f32,
    #[serde(default)]
    pub mouth_ee: f32,
    #[serde(default)]
    pub mouth_oh: f32,
    #[serde(default)]
    pub happy: f32,
    #[serde(default)]
    pub angry: f32,
    #[serde(default)]
    pub sad: f32,
    #[serde(default)]
    pub surprised: f32,
    #[serde(default)]
    pub arkit: BTreeMap<String, f32>,
    #[serde(default)]
    pub bone_rotations: BTreeMap<String, [f32; 4]>,
    #[serde(default)]
    pub debug: Option<TrackingDebugData>,
    #[serde(default)]
    pub crops: Option<FaceCropAnchors>,
    #[serde(default)]
    pub body: Option<RawBodyObservation>,
    #[serde(default)]
    pub lip_gap_norm: Option<f32>,
    #[serde(default)]
    pub mouth_shown: Option<f32>,
    #[serde(default)]
    pub tongue_side: f32,
    #[serde(default)]
    pub tongue_up: f32,
    #[serde(default)]
    pub raw_morphs: BTreeMap<String, f32>,
    #[serde(default)]
    pub native_direct: bool,
    #[serde(default)]
    pub hands: [Option<HandPose>; 2],
    #[serde(skip)]
    pub things: Vec<Thing>,
}

impl Default for FaceTrackingSample {
    fn default() -> Self {
        Self {
            hands: [None; 2],
            things: Vec::new(),
            detected: false,
            head_yaw: 0.0,
            head_pitch: 0.0,
            head_roll: 0.0,
            head_x: 0.0,
            head_y: 0.0,
            head_z: 0.0,
            eye_gaze_x: 0.0,
            eye_gaze_y: 0.0,
            blink_left: 0.0,
            blink_right: 0.0,
            mouth_aa: 0.0,
            mouth_ih: 0.0,
            mouth_ou: 0.0,
            mouth_ee: 0.0,
            mouth_oh: 0.0,
            happy: 0.0,
            angry: 0.0,
            sad: 0.0,
            surprised: 0.0,
            arkit: BTreeMap::new(),
            bone_rotations: BTreeMap::new(),
            debug: None,
            crops: None,
            body: None,
            lip_gap_norm: None,
            mouth_shown: None,
            tongue_side: 0.0,
            tongue_up: 0.0,
            raw_morphs: BTreeMap::new(),
            native_direct: false,
        }
    }
}

fn mix(from: f32, to: f32, share: f32) -> f32 {
    from + (to - from) * share
}

fn mix_each<const N: usize>(from: [f32; N], to: [f32; N], share: f32) -> [f32; N] {
    std::array::from_fn(|i| mix(from[i], to[i], share))
}

fn mix_turn(from: [f32; 4], to: [f32; 4], share: f32) -> [f32; 4] {
    let along: f32 = from.iter().zip(to).map(|(a, b)| a * b).sum();
    let near = from.map(|v| v * along.signum());
    let mixed = mix_each(near, to, share);
    let known = |turn: &[f32; 4]| turn.iter().map(|v| v * v).sum::<f32>().sqrt();
    let scale = mix(known(&from), known(&to), share) / known(&mixed).max(f32::MIN_POSITIVE);
    mixed.map(|v| v * scale)
}

const UNKNOWN_TURN: [f32; 4] = [0.0; 4];

fn mix_named<T: Copy>(
    from: &BTreeMap<String, T>,
    to: &mut BTreeMap<String, T>,
    unnamed: T,
    mixer: impl Fn(T, T) -> T,
) {
    for name in from.keys() {
        to.entry(name.clone()).or_insert(unnamed);
    }
    for (name, value) in to {
        *value = mixer(from.get(name).copied().unwrap_or(unnamed), *value);
    }
}

impl FaceTrackingSample {
    pub fn between(from: &Self, to: &Self, share: f32) -> Self {
        let mut mixed = to.clone();
        if !(from.detected && to.detected) {
            return mixed;
        }
        for (before, value) in [
            (from.head_yaw, &mut mixed.head_yaw),
            (from.head_pitch, &mut mixed.head_pitch),
            (from.head_roll, &mut mixed.head_roll),
            (from.head_x, &mut mixed.head_x),
            (from.head_y, &mut mixed.head_y),
            (from.head_z, &mut mixed.head_z),
            (from.eye_gaze_x, &mut mixed.eye_gaze_x),
            (from.eye_gaze_y, &mut mixed.eye_gaze_y),
            (from.blink_left, &mut mixed.blink_left),
            (from.blink_right, &mut mixed.blink_right),
            (from.mouth_aa, &mut mixed.mouth_aa),
            (from.mouth_ih, &mut mixed.mouth_ih),
            (from.mouth_ou, &mut mixed.mouth_ou),
            (from.mouth_ee, &mut mixed.mouth_ee),
            (from.mouth_oh, &mut mixed.mouth_oh),
            (from.tongue_side, &mut mixed.tongue_side),
            (from.tongue_up, &mut mixed.tongue_up),
        ] {
            *value = mix(before, *value, share);
        }
        mix_named(&from.arkit, &mut mixed.arkit, 0.0, |a, b| mix(a, b, share));
        mix_named(&from.raw_morphs, &mut mixed.raw_morphs, 0.0, |a, b| mix(a, b, share));
        mix_named(&from.bone_rotations, &mut mixed.bone_rotations, UNKNOWN_TURN, |a, b| mix_turn(a, b, share));
        for (before, hand) in from.hands.iter().zip(&mut mixed.hands) {
            if let (Some(before), Some(hand)) = (before, hand) {
                *hand = HandPose::between(before, hand, share);
            }
        }
        mixed
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HandPose {
    pub share: f32,
    pub palm_at: [f32; 3],
    pub joints: [[f32; 3]; 21],
    pub elbow: [f32; 3],
    pub touch: f32,
}

impl HandPose {
    fn between(from: &Self, to: &Self, share: f32) -> Self {
        Self {
            share: mix(from.share, to.share, share),
            palm_at: mix_each(from.palm_at, to.palm_at, share),
            joints: std::array::from_fn(|k| mix_each(from.joints[k], to.joints[k], share)),
            elbow: mix_each(from.elbow, to.elbow, share),
            touch: mix(from.touch, to.touch, share),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Likeness {
    pub flesh: Option<[[f32; 3]; 21]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackingFrame {
    #[serde(default)]
    pub hands: [Option<HandPose>; 2],
    #[serde(skip)]
    pub things: Vec<Thing>,
    pub head_yaw: f32,
    pub head_pitch: f32,
    pub head_roll: f32,
    pub head_x: f32,
    pub head_y: f32,
    pub head_z: f32,
    pub eye_gaze_x: f32,
    pub eye_gaze_y: f32,
    pub blink_left: f32,
    pub blink_right: f32,
    pub mouth_open: f32,
    pub mouth_aa: f32,
    pub mouth_ih: f32,
    pub mouth_ou: f32,
    pub mouth_ee: f32,
    pub mouth_oh: f32,
    pub talking: bool,
    pub audio_level: f32,
    pub breath: f32,
    pub body_sway: f32,
    #[serde(default)]
    pub tongue_side: f32,
    #[serde(default)]
    pub tongue_up: f32,
    #[serde(default)]
    pub raw_morphs: BTreeMap<String, f32>,
    #[serde(default)]
    pub native_direct: bool,
    pub expressions: BTreeMap<String, f32>,
    #[serde(default)]
    pub arkit: BTreeMap<String, f32>,
    pub bone_rotations: BTreeMap<String, [f32; 4]>,
}

impl Default for TrackingFrame {
    fn default() -> Self {
        Self {
            hands: [None; 2],
            things: Vec::new(),
            head_yaw: 0.0,
            head_pitch: 0.0,
            head_roll: 0.0,
            head_x: 0.0,
            head_y: 0.0,
            head_z: 0.0,
            eye_gaze_x: 0.0,
            eye_gaze_y: 0.0,
            blink_left: 0.0,
            blink_right: 0.0,
            mouth_open: 0.0,
            mouth_aa: 0.0,
            mouth_ih: 0.0,
            mouth_ou: 0.0,
            mouth_ee: 0.0,
            mouth_oh: 0.0,
            talking: false,
            audio_level: 0.0,
            breath: 0.0,
            body_sway: 0.0,
            tongue_side: 0.0,
            tongue_up: 0.0,
            raw_morphs: BTreeMap::new(),
            native_direct: false,
            expressions: BTreeMap::new(),
            arkit: BTreeMap::new(),
            bone_rotations: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelKind {
    Vrm,
    Gltf,
    PngTuber,
}

impl fmt::Display for ModelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vrm => f.write_str("vrm"),
            Self::Gltf => f.write_str("gltf"),
            Self::PngTuber => f.write_str("pngtuber"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub name: String,
    pub kind: ModelKind,
    pub source: String,
    pub expressions: Vec<String>,
    pub bones: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackingStatus {
    pub config: TrackingConfig,
    pub mic_connected: bool,
    pub mic_level: f32,
    pub vmc_listening: bool,
    pub vmc_packets_received: u64,
    pub camera_portal_active: bool,
    #[serde(default)]
    pub face_detected: bool,
    #[serde(default)]
    pub active_camera_device: Option<String>,
    #[serde(default)]
    pub calibrated: bool,
    #[serde(default)]
    pub eyes_model_loaded: bool,
    #[serde(default)]
    pub objects_ready: bool,
    pub talking: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingEmoteProgress {
    pub id: String,
    pub title: String,
    pub instruction: String,
    pub captured: u32,
    pub target: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainedModelSummary {
    pub name: String,
    pub onnx_path: String,
    pub samples: u32,
    pub val_loss: f32,
    pub val_score: f32,
    pub score_label: String,
    pub active: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingState {
    pub phase: String,
    pub emote_index: u32,
    pub total_emotes: u32,
    pub emote_id: String,
    pub emote_title: String,
    pub instruction: String,
    pub recording: bool,
    pub countdown_sec: f32,
    pub current_captured: u32,
    pub current_target: u32,
    pub total_captured: u32,
    pub has_saved_dataset: bool,
    pub emotes: Vec<TrainingEmoteProgress>,
    pub active_model_stage: String,
    pub epoch: u32,
    pub total_epochs: u32,
    pub progress: f32,
    pub train_loss: f32,
    pub val_metric: f32,
    pub elapsed_sec: f32,
    pub face_detected: bool,
    pub error: Option<String>,
    pub trained_models: Vec<TrainedModelSummary>,
}

impl Default for TrainingState {
    fn default() -> Self {
        Self {
            phase: "idle".to_string(),
            emote_index: 0,
            total_emotes: 7,
            emote_id: String::new(),
            emote_title: String::new(),
            instruction: String::new(),
            recording: false,
            countdown_sec: 0.0,
            current_captured: 0,
            current_target: 36,
            total_captured: 0,
            has_saved_dataset: false,
            emotes: Vec::new(),
            active_model_stage: String::new(),
            epoch: 0,
            total_epochs: 0,
            progress: 0.0,
            train_loss: 0.0,
            val_metric: 0.0,
            elapsed_sec: 0.0,
            face_detected: false,
            error: None,
            trained_models: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationCheckItem {
    pub id: String,
    pub label: String,
    pub done: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationState {
    pub active: bool,
    pub completed: bool,
    pub step_id: String,
    pub step_title: String,
    pub instruction: String,
    pub step_index: u32,
    pub total_steps: u32,
    pub step_progress: f32,
    pub hold_progress: f32,
    pub face_detected: bool,
    pub hands_detected: u8,
    pub checklist: Vec<CalibrationCheckItem>,
    pub profile_saved: bool,
}

impl Default for CalibrationState {
    fn default() -> Self {
        Self {
            active: false,
            completed: false,
            step_id: "idle".to_string(),
            step_title: String::new(),
            instruction: String::new(),
            step_index: 0,
            total_steps: 6,
            step_progress: 0.0,
            hold_progress: 0.0,
            face_detected: false,
            hands_detected: 0,
            checklist: Vec::new(),
            profile_saved: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PortalCapabilities {
    pub file_chooser: bool,
    pub global_shortcuts: bool,
    pub camera: bool,
    pub camera_present: bool,
    pub notification: bool,
    pub background: bool,
    pub settings: bool,
    pub bound_shortcuts: Vec<String>,
    pub accent_color: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub running: bool,
    pub version: String,
    pub camera_enabled: bool,
    pub camera_streaming: bool,
    pub pipewire_node_id: Option<u32>,
    pub camera_config: CameraConfig,
    pub active_model: ModelEntry,
    pub active_expression: String,
    pub expression_weights: BTreeMap<String, f32>,
    pub pose: PoseOverride,
    pub tracking: TrackingStatus,
    pub portals: PortalCapabilities,
    pub renderer_backend: String,
    pub actual_fps: f32,
    pub frames_rendered: u64,
    pub notifications_enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum DaemonEvent {
    CameraChanged {
        enabled: bool,
        streaming: bool,
        pipewire_node_id: Option<u32>,
    },
    ModelChanged {
        model: ModelEntry,
    },
    ExpressionChanged {
        active: String,
        weights: BTreeMap<String, f32>,
    },
    PoseChanged {
        pose: PoseOverride,
    },
    TrackingChanged {
        tracking: TrackingStatus,
    },
    ShortcutTriggered {
        shortcut_id: String,
    },
    Metrics {
        fps: f32,
        streaming: bool,
        mic_level: f32,
        talking: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_nobody_told_before_is_told_little_by_little() {
        let nobody = FaceTrackingSample { detected: true, ..Default::default() };
        let raised = BTreeMap::from([("leftUpperArm".into(), [0.0, 0.0, 0.6, 0.8])]);
        let somebody = FaceTrackingSample { bone_rotations: raised, ..nobody.clone() };
        for (from, to, share) in [(&nobody, &somebody, 0.25), (&somebody, &nobody, 0.75)] {
            let turn = FaceTrackingSample::between(from, to, share).bone_rotations["leftUpperArm"];
            assert!(turn.iter().zip([0.0, 0.0, 0.15, 0.2]).all(|(a, b)| (a - b).abs() < 1e-6), "{turn:?}");
        }
    }

    #[test]
    fn a_pose_between_two_frames_lies_between_them() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let from = FaceTrackingSample {
            detected: true,
            head_yaw: 0.2,
            raw_morphs: BTreeMap::from([("jaw".into(), 0.0)]),
            bone_rotations: BTreeMap::from([("head".into(), [0.0, 0.0, 0.0, -1.0])]),
            ..Default::default()
        };
        let to = FaceTrackingSample {
            head_yaw: 0.4,
            raw_morphs: BTreeMap::from([("jaw".into(), 1.0)]),
            bone_rotations: BTreeMap::from([("head".into(), [0.0, half, 0.0, half])]),
            ..from.clone()
        };
        let middle = FaceTrackingSample::between(&from, &to, 0.5);
        assert!((middle.head_yaw - 0.3).abs() < 1e-6);
        assert!((middle.raw_morphs["jaw"] - 0.5).abs() < 1e-6);
        let eighth = std::f32::consts::FRAC_PI_8;
        assert!((middle.bone_rotations["head"][1] - eighth.sin()).abs() < 1e-6);
        assert!((middle.bone_rotations["head"][3] - eighth.cos()).abs() < 1e-6);
        assert_eq!(FaceTrackingSample::between(&from, &to, 1.0).raw_morphs, to.raw_morphs);

        let lost = FaceTrackingSample::default();
        assert_eq!(FaceTrackingSample::between(&lost, &to, 0.5), to);
        assert_eq!(FaceTrackingSample::between(&to, &lost, 0.5), lost);
    }

    #[test]
    fn parses_color_formats() {
        assert_eq!(ColorRgba::from_str("#ff8800").unwrap(), ColorRgba::new(255, 136, 0, 255));
        assert_eq!(ColorRgba::from_str("#11223344").unwrap(), ColorRgba::new(0x11, 0x22, 0x33, 0x44));
        assert_eq!(ColorRgba::from_str("transparent").unwrap(), ColorRgba::TRANSPARENT);
        assert_eq!(ColorRgba::from_str("chroma").unwrap(), ColorRgba::CHROMA_GREEN);
        assert!(ColorRgba::from_str("not-a-color").is_err());
    }
}
