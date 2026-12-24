use std::collections::BTreeMap;
use std::f32::consts::TAU;

const SENSE: f32 = 4.0;
const EAGER: f32 = 1.6;
const DEAF: f32 = 2.5;

#[derive(Clone, Copy)]
pub struct NoiseFloor {
    pub floor: f32,
    pub size: f32,
}

impl NoiseFloor {
    pub const POSE: Self = Self {
        floor: 2.6,
        size: 0.006,
    };
    pub const BLENDSHAPE: Self = Self {
        floor: 3.4,
        size: 0.012,
    };
    pub const BLINK: Self = Self {
        floor: 7.5,
        size: 0.010,
    };

    fn pull(self, gap: f32, dt: f32) -> f32 {
        share(self.floor + EAGER * (gap / self.size - DEAF).max(0.0), dt)
    }
}

fn share(cutoff: f32, dt: f32) -> f32 {
    1.0 - (-TAU * cutoff * dt.clamp(0.001, 0.1)).exp()
}

#[derive(Clone, Copy, Default)]
pub struct Steady {
    at: Option<[f32; 2]>,
    gap: f32,
}

impl Steady {
    pub fn next(&mut self, x: f32, noise: NoiseFloor, dt: f32) -> f32 {
        let [near, at] = self.at.unwrap_or([x; 2]);
        self.gap += (x - at - self.gap) * share(SENSE, dt);
        let pull = noise.pull(self.gap.abs(), dt);
        let near = near + (x - near) * pull;
        let at = at + (near - at) * pull;
        self.at = Some([near, at]);
        at
    }
}

#[derive(Default)]
pub struct RestingCalibrator {
    baselines: BTreeMap<String, f32>,
    elapsed_sec: f32,
}

impl RestingCalibrator {
    pub fn reset(&mut self) {
        self.baselines.clear();
        self.elapsed_sec = 0.0;
    }

    pub fn calibrate_channel(&mut self, name: &str, raw: f32, dt: f32, calm_face: bool) -> f32 {
        if !should_calibrate(name) {
            return raw.clamp(0.0, 1.0);
        }
        let val = raw.clamp(0.0, 1.0);
        let entry = self.baselines.entry(name.to_string()).or_insert(val.min(0.14));
        if calm_face {
            let speed = if self.elapsed_sec < 8.0 { 0.85 } else { 0.08 };
            let alpha = 1.0 - (-speed * dt.clamp(0.001, 0.1)).exp();
            if val < *entry {
                *entry = (*entry + (val - *entry) * (alpha * 2.5)).clamp(0.0, 0.18);
            } else if val < 0.22 {
                *entry = (*entry + (val - *entry) * alpha).clamp(0.0, 0.18);
            }
        }
        let base = (*entry).clamp(0.0, 0.18);
        if base < 0.01 {
            return val;
        }
        ((val - base) / (1.0 - base)).clamp(0.0, 1.0)
    }

    pub fn advance(&mut self, dt: f32, calm_face: bool) {
        if calm_face {
            self.elapsed_sec = (self.elapsed_sec + dt).min(60.0);
        }
    }
}

fn should_calibrate(name: &str) -> bool {
    matches!(
        name,
        "browDownLeft"
            | "browDownRight"
            | "browInnerUp"
            | "browOuterUpLeft"
            | "browOuterUpRight"
            | "mouthFrownLeft"
            | "mouthFrownRight"
            | "mouthSmileLeft"
            | "mouthSmileRight"
            | "cheekSquintLeft"
            | "cheekSquintRight"
            | "noseSneerLeft"
            | "noseSneerRight"
            | "eyeSquintLeft"
            | "eyeSquintRight"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_suppresses_jitter_but_tracks_real_motion() {
        let mut s = Steady::default();
        let dt = 1.0 / 30.0;
        let mut vals = Vec::new();
        for i in 0..90 {
            let x = if i % 2 == 0 { 0.01 } else { -0.01 };
            vals.push(s.next(x, NoiseFloor::BLENDSHAPE, dt));
        }
        let jitter = vals[45..]
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(jitter < 0.008, "jitter too high: {jitter}");

        let mut ramp = Steady::default();
        let mut last = 0.0;
        for i in 0..30 {
            last = ramp.next((i as f32 / 29.0).min(1.0), NoiseFloor::BLENDSHAPE, dt);
        }
        assert!(last > 0.90, "motion lagged too much: {last}");
    }

    #[test]
    fn resting_calibrator_zeros_neutral_bias() {
        let mut cal = RestingCalibrator::default();
        let mut out = 1.0;
        for _ in 0..120 {
            cal.advance(1.0 / 30.0, true);
            out = cal.calibrate_channel("browDownLeft", 0.14, 1.0 / 30.0, true);
        }
        assert!(out < 0.03, "neutral bias should calibrate near 0, got {out}");
        let active = cal.calibrate_channel("browDownLeft", 0.85, 1.0 / 30.0, false);
        assert!(active > 0.80, "strong browDown should remain strong, got {active}");
    }
}
