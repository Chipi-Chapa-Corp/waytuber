use glam::{Quat, Vec3};
use std::collections::BTreeMap;
use std::f32::consts::TAU;

const AGREE: f32 = 0.6;
const SENSE: f32 = 4.0;
const EAGER: f32 = 1.6;
const DEAF: f32 = 2.5;
const GUESS: f32 = 0.05;
const FINE: f32 = 0.003;
const BEND: f32 = 1.652;
const LEARN: f32 = 0.02;
const NOTICE: f32 = 6.0;
const PLAIN: f32 = 144.0;
const STIRRED: [f32; 2] = [0.7, 3.0];
const SETTLE: f32 = 1.5;

#[inline]
pub fn smoothstep(x: f32, lo: f32, hi: f32) -> f32 {
    if hi <= lo {
        return if x >= hi { 1.0 } else { 0.0 };
    }
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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

    pub fn thick(self, dim: f32) -> Self {
        let d = dim.clamp(0.05, 1.0);
        Self {
            floor: self.floor * d,
            size: self.size / d,
        }
    }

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

    pub fn reset(&mut self) {
        self.at = None;
        self.gap = 0.0;
    }
}

#[derive(Clone, Copy, Default)]
pub struct Steady3([Steady; 3]);

impl Steady3 {
    pub fn next(&mut self, x: Vec3, noise: [NoiseFloor; 3], dt: f32) -> Vec3 {
        Vec3::from_array(std::array::from_fn(|i| self.0[i].next(x[i], noise[i], dt)))
    }

    pub fn reset(&mut self) {
        for s in &mut self.0 {
            s.reset();
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Swivel {
    at: Option<[Quat; 2]>,
    last: Quat,
    gap: Vec3,
}

impl Swivel {
    pub fn agreement(&self, turn: Quat) -> f32 {
        if self.at.is_none() {
            1.0
        } else {
            (-(self.last.angle_between(turn) / AGREE).powi(2)).exp()
        }
    }

    pub fn next(&mut self, turn: Quat, noise: NoiseFloor, dt: f32) -> Quat {
        let [near, at] = self.at.unwrap_or([turn; 2]);
        let apart = at.inverse() * turn;
        let axis_angle = if apart.w < 0.0 { -apart } else { apart }.to_scaled_axis();
        self.gap += (axis_angle - self.gap) * share(SENSE, dt);
        let pull = noise.pull(self.gap.length(), dt);
        let near = near.slerp(turn, pull).normalize();
        let at = at.slerp(near, pull).normalize();
        self.at = Some([near, at]);
        self.last = turn;
        at
    }

    pub fn reset(&mut self) {
        self.at = None;
        self.last = Quat::IDENTITY;
        self.gap = Vec3::ZERO;
    }
}

#[derive(Clone, Copy, Default)]
pub struct Spring {
    pub at: Vec3,
    speed: Vec3,
}

impl Spring {
    pub fn rest(at: Vec3) -> Self {
        Self {
            at,
            speed: Vec3::ZERO,
        }
    }

    pub fn pull(&mut self, goal: Vec3, lag: f32, dt: f32) -> Vec3 {
        let dt = dt.clamp(0.001, 0.1);
        let rate = 2.0 / lag.max(0.005);
        let fade = (-rate * dt).exp();
        let off = self.at - goal;
        let drift = (self.speed + off * rate) * dt;
        self.speed = (self.speed - drift * rate) * fade;
        self.at = goal + (off + drift) * fade;
        self.at
    }
}

#[derive(Clone, Copy)]
pub struct Band {
    pub still: f32,
    pub quick: f32,
}

#[derive(Clone, Copy)]
struct Strand {
    group: usize,
    at: [f32; 2],
    last: [f32; 2],
    gap: f32,
    noise: f32,
    stir: f32,
}

pub struct Flow {
    bands: Vec<Band>,
    strands: Vec<Strand>,
    fresh: bool,
}

impl Flow {
    pub fn new(bands: Vec<Band>, groups: impl Iterator<Item = usize>) -> Self {
        let strand = |group| Strand {
            group,
            at: [0.0; 2],
            last: [0.0; 2],
            gap: 0.0,
            noise: GUESS,
            stir: 0.0,
        };
        Self {
            bands,
            strands: groups.map(strand).collect(),
            fresh: true,
        }
    }

    pub fn reset(&mut self) {
        self.fresh = true;
    }

    pub fn next(&mut self, seen: &[f32], steps: &[f32]) -> Vec<f32> {
        if std::mem::take(&mut self.fresh) {
            for (strand, &x) in self.strands.iter_mut().zip(seen) {
                strand.at = [x; 2];
                strand.last = [x; 2];
                strand.gap = 0.0;
                strand.stir = 0.0;
            }
        }
        let mut crowd = vec![[0.0f32; 2]; self.bands.len()];
        let odds: Vec<f32> = self
            .strands
            .iter_mut()
            .zip(seen)
            .zip(steps)
            .map(|((strand, &x), &dt)| {
                let bend = (x - 2.0 * strand.last[0] + strand.last[1]).abs() / BEND;
                strand.last = [x, strand.last[0]];
                strand.noise = (strand.noise * (LEARN * (bend - strand.noise).signum()).exp()).max(FINE);
                strand.gap += (x - strand.at[1] - strand.gap) * share(NOTICE, dt);
                let odd = (strand.gap / strand.noise).powi(2).min(PLAIN);
                crowd[strand.group][0] += odd;
                crowd[strand.group][1] += 1.0;
                odd
            })
            .collect();
        self.strands
            .iter_mut()
            .zip(seen)
            .zip(steps)
            .zip(odds)
            .map(|(((strand, &x), &dt), odd)| {
                let [sum, count] = crowd[strand.group];
                let avg = if count > 0.0 { sum / count } else { odd };
                let moved = smoothstep((0.5 * (odd + avg)).sqrt(), STIRRED[0], STIRRED[1]);
                strand.stir = moved.max(strand.stir + (moved - strand.stir) * share(SETTLE, dt));
                let Band { still, quick } = self.bands[strand.group];
                let pull = share(still * (quick / still).powf(strand.stir), dt);
                strand.at[0] += (x - strand.at[0]) * pull;
                strand.at[1] += (strand.at[0] - strand.at[1]) * pull;
                strand.at[1]
            })
            .collect()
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

    #[test]
    fn flow_suppresses_learned_jitter_and_tracks_step() {
        let mut flow = Flow::new(
            vec![Band {
                still: 1.5,
                quick: 22.0,
            }],
            [0usize; 3].into_iter(),
        );
        let dt = 1.0 / 30.0;
        let steps = [dt; 3];
        let mut out = vec![0.0; 3];
        for i in 0..90 {
            let n = if i % 2 == 0 { 0.015 } else { -0.015 };
            out = flow.next(&[0.1 + n, 0.1 - n, 0.1 + n * 0.5], &steps);
        }
        let max_dev = out.iter().map(|v| (v - 0.1).abs()).fold(0.0f32, f32::max);
        assert!(max_dev < 0.012, "flow should quiet alternating jitter, got {max_dev}");

        for _ in 0..12 {
            out = flow.next(&[0.9, 0.85, 0.8], &steps);
        }
        assert!(out[0] > 0.78, "flow should track strong motion quickly, got {}", out[0]);
    }

    #[test]
    fn swivel_detects_orientation_spike_and_spring_has_no_overshoot() {
        let mut sw = Swivel::default();
        let dt = 1.0 / 30.0;
        let base = Quat::IDENTITY;
        sw.next(base, NoiseFloor::POSE, dt);
        let small = Quat::from_rotation_z(0.05);
        let spike = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        assert!(sw.agreement(small) > 0.95);
        assert!(sw.agreement(spike) < 0.01);

        let mut sp = Spring::rest(Vec3::ZERO);
        let mut peak = 0.0f32;
        for _ in 0..90 {
            let v = sp.pull(Vec3::X, 0.12, dt).x;
            peak = peak.max(v);
        }
        assert!(peak <= 1.001, "critically damped spring overshot: {peak}");
        assert!(sp.at.x > 0.99);
    }
}
