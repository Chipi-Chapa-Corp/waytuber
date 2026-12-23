use crate::idle::IdleAnimator;
use crate::vmc::VmcSnapshot;
use glam::Quat;
use std::collections::BTreeMap;
use std::time::Duration;
use waytuber_core::{FaceTrackingSample, TrackingConfig, TrackingFrame};

#[derive(Debug, Default)]
pub struct ExternalTrackingInput {
    pub mic_rms: f32,
    pub mic_zcr: f32,
    pub face: FaceTrackingSample,
    pub vmc: VmcSnapshot,
    pub manual_expressions: BTreeMap<String, f32>,
}

pub struct TrackingCombiner {
    idle: IdleAnimator,
    current: TrackingFrame,
    talk_hold_sec: f32,
    bone_hold: BTreeMap<String, f32>,
}

impl TrackingCombiner {
    pub fn new() -> Self {
        Self {
            idle: IdleAnimator::new(),
            current: TrackingFrame::default(),
            talk_hold_sec: 0.0,
            bone_hold: BTreeMap::new(),
        }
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

        if cfg.camera_portal_enabled && input.face.detected {
            let f = &input.face;
            target.head_yaw = f.head_yaw;
            target.head_pitch = f.head_pitch;
            target.head_roll = f.head_roll;
            target.head_x = f.head_x;
            target.head_y = f.head_y;
            target.eye_gaze_x = f.eye_gaze_x;
            target.eye_gaze_y = f.eye_gaze_y;
            target.blink_left = f.blink_left;
            target.blink_right = f.blink_right;
            target.mouth_aa = f.mouth_aa;
            target.mouth_ih = f.mouth_ih;
            target.mouth_ou = f.mouth_ou;
            target.mouth_ee = f.mouth_ee;
            target.mouth_oh = f.mouth_oh;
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
            for (bone, &rot) in &f.bone_rotations {
                target.bone_rotations.insert(bone.clone(), rot);
            }
        }

        let vmc_fresh = cfg.vmc_enabled
            && input
                .vmc
                .last_packet
                .is_some_and(|t| t.elapsed() < Duration::from_secs(2));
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
                let norm = match name.as_str() {
                    "joy" | "happy" => "happy",
                    "sorrow" | "sad" => "sad",
                    "angry" => "angry",
                    "fun" | "relaxed" => "relaxed",
                    "surprised" => "surprised",
                    _ => continue,
                };
                target.expressions.insert(norm.to_string(), val);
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
            if level > target.mouth_open {
                target.mouth_open = level;
                if input.mic_zcr > 0.16 {
                    target.mouth_ee = target.mouth_ee.max(level * 0.85);
                    target.mouth_aa = target.mouth_aa.max(level * 0.45);
                } else if input.mic_zcr < 0.07 {
                    target.mouth_oh = target.mouth_oh.max(level * 0.85);
                    target.mouth_ou = target.mouth_ou.max(level * 0.45);
                } else {
                    target.mouth_aa = target.mouth_aa.max(level);
                }
            }
        }

        for (expr, &w) in &input.manual_expressions {
            let entry = target.expressions.entry(expr.clone()).or_insert(0.0);
            *entry = entry.max(w);
        }

        let alpha_pose = 1.0 - (-16.0 * dt).exp();
        let alpha_mouth = 1.0 - (-26.0 * dt).exp();
        let alpha_blink = 1.0 - (-32.0 * dt).exp();

        self.current.head_yaw = lerp(self.current.head_yaw, target.head_yaw, alpha_pose);
        self.current.head_pitch = lerp(self.current.head_pitch, target.head_pitch, alpha_pose);
        self.current.head_roll = lerp(self.current.head_roll, target.head_roll, alpha_pose);
        self.current.head_x = lerp(self.current.head_x, target.head_x, alpha_pose);
        self.current.head_y = lerp(self.current.head_y, target.head_y, alpha_pose);
        self.current.eye_gaze_x = lerp(self.current.eye_gaze_x, target.eye_gaze_x, alpha_pose);
        self.current.eye_gaze_y = lerp(self.current.eye_gaze_y, target.eye_gaze_y, alpha_pose);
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

    #[test]
    fn mic_lipsync_drives_mouth_and_talking_state() {
        let mut combiner = TrackingCombiner::new();
        let cfg = TrackingConfig::default();
        let ext = ExternalTrackingInput {
            mic_rms: 0.1,
            mic_zcr: 0.1,
            ..Default::default()
        };
        let frame = combiner.update(0.05, &cfg, false, &ext);
        assert!(frame.talking);
        assert!(frame.mouth_open > 0.2);
        assert!(frame.mouth_aa > 0.2);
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
}
