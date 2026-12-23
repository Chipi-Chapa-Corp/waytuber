use crate::idle::IdleAnimator;
use crate::vmc::VmcSnapshot;
use std::collections::BTreeMap;
use std::time::Duration;
use waytuber_core::{TrackingConfig, TrackingFrame};

#[derive(Debug, Default)]
pub struct ExternalTrackingInput {
    pub mic_rms: f32,
    pub mic_zcr: f32,
    pub portal_yaw: f32,
    pub portal_pitch: f32,
    pub portal_active: bool,
    pub vmc: VmcSnapshot,
    pub manual_expressions: BTreeMap<String, f32>,
}

pub struct TrackingCombiner {
    idle: IdleAnimator,
    current: TrackingFrame,
    talk_hold_sec: f32,
}

impl TrackingCombiner {
    pub fn new() -> Self {
        Self {
            idle: IdleAnimator::new(),
            current: TrackingFrame::default(),
            talk_hold_sec: 0.0,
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

        if cfg.camera_portal_enabled && input.portal_active {
            target.head_yaw = input.portal_yaw;
            target.head_pitch = input.portal_pitch;
            target.eye_gaze_x = (input.portal_yaw * 1.4).clamp(-1.0, 1.0);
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
                    target.mouth_ee = level * 0.85;
                    target.mouth_aa = level * 0.35;
                } else if input.mic_zcr < 0.07 {
                    target.mouth_oh = level * 0.85;
                    target.mouth_ou = level * 0.45;
                } else {
                    target.mouth_aa = level;
                }
            }
        }

        for (expr, &w) in &input.manual_expressions {
            let entry = target.expressions.entry(expr.clone()).or_insert(0.0);
            *entry = entry.max(w);
        }

        let alpha_pose = 1.0 - (-12.0 * dt).exp();
        let alpha_mouth = 1.0 - (-22.0 * dt).exp();
        let alpha_blink = 1.0 - (-28.0 * dt).exp();

        self.current.head_yaw = lerp(self.current.head_yaw, target.head_yaw, alpha_pose);
        self.current.head_pitch = lerp(self.current.head_pitch, target.head_pitch, alpha_pose);
        self.current.head_roll = lerp(self.current.head_roll, target.head_roll, alpha_pose);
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
        self.current.talking = target.talking || target.mouth_open > 0.2;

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
            mic_rms: 0.2,
            mic_zcr: 0.1,
            ..Default::default()
        };
        let frame = combiner.update(0.05, &cfg, false, &ext);
        assert!(frame.talking);
        assert!(frame.mouth_open > 0.2);
        assert!(frame.mouth_aa > 0.2);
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
