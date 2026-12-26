use crate::sigrid::{
    face::floats,
    net::{Engine, Net},
};
use anyhow::Result;
use std::collections::BTreeMap;
use glam::{DMat3, DQuat, DVec3};
use ort::value::TensorRef;
use serde::Deserialize;
use waytuber_core::TrackingFrame;

pub const RATE: u32 = 16_000;
const FRAME: usize = 640;
const WIDTH: usize = 256;
const FORESIGHT: usize = 4;
const HINDSIGHT: usize = 2;
const FRESH: usize = FORESIGHT + 1;
const HISTORY: usize = 72;
const TRUNK: usize = 4;
const SLOW: usize = 6;
const LOUD: f32 = 1e-5;
const HOLD: usize = 10;
const CLOSING: f64 = 0.2;
const OPENING: f64 = 0.45;
const HISS: f64 = 1e-4;
const MUSCLES: usize = 100;
const POINTS: usize = 21;
const LIPS: usize = 11;
const CORNERS: [usize; 2] = [4, 5];
const GAPS: [[usize; 2]; 3] = [[0, 1], [7, 8], [9, 10]];
const CLUES: usize = LIPS * 3 + GAPS.len();
const WIDE_MM: f64 = 50.0;
const VIVID: f64 = 1.5;
const ROUNDS: usize = 60;
const FAINT: f32 = 0.002;

pub const SPOKEN: [(&str, &[&str]); 28] = [
    ("cheekPuff", &[]),
    ("jawForward", &[]),
    ("jawLeft", &[]),
    ("jawOpen", &["jaw"]),
    ("jawRight", &[]),
    ("mouthClose", &["close"]),
    ("mouthDimpleLeft", &["dimpleL"]),
    ("mouthDimpleRight", &["dimpleR"]),
    ("mouthFrownLeft", &["frownL"]),
    ("mouthFrownRight", &["frownR"]),
    ("mouthFunnel", &["funnelL", "funnelR"]),
    ("mouthLeft", &[]),
    ("mouthLowerDownLeft", &["lowerDownL"]),
    ("mouthLowerDownRight", &["lowerDownR"]),
    ("mouthPressLeft", &["pressL"]),
    ("mouthPressRight", &["pressR"]),
    ("mouthPucker", &["puckerL", "puckerR"]),
    ("mouthRight", &[]),
    ("mouthRollLower", &["rollL", "rollR"]),
    ("mouthRollUpper", &["rollUpL", "rollUpR"]),
    ("mouthShrugLower", &["chinL", "chinR"]),
    ("mouthShrugUpper", &["shrugL", "shrugR"]),
    ("mouthSmileLeft", &["smileL"]),
    ("mouthSmileRight", &["smileR"]),
    ("mouthStretchLeft", &["stretchL"]),
    ("mouthStretchRight", &["stretchR"]),
    ("mouthUpperUpLeft", &["upperUpL"]),
    ("mouthUpperUpRight", &["upperUpR"]),
];

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Mouth(pub [f32; SPOKEN.len()]);

impl Mouth {
    pub fn follow(&mut self, goal: &Mouth, share: f32) {
        for (at, goal) in self.0.iter_mut().zip(goal.0) {
            *at += (goal - *at) * share;
        }
    }

    pub fn speak(&self, frame: &mut TrackingFrame, share: f32) {
        let blend = |seen: f32, said: f32| seen + (said - seen) * share;
        let put = |shapes: &mut BTreeMap<String, f32>, name: &str, said: f32| {
            let weight = blend(shapes.get(name).copied().unwrap_or(0.0), said);
            if weight.abs() > FAINT {
                shapes.insert(name.into(), weight);
            } else {
                shapes.remove(name);
            }
        };
        for ((arkit, morphs), said) in SPOKEN.iter().zip(self.0).filter(|((_, m), _)| !m.is_empty()) {
            put(&mut frame.arkit, arkit, said);
            if frame.native_direct {
                morphs.iter().for_each(|name| put(&mut frame.raw_morphs, name, said));
            }
        }
        let of = |name: &str| {
            let sides = SPOKEN.iter().zip(self.0).filter(|((arkit, _), _)| arkit.starts_with(name));
            let (sum, count) = sides.fold((0.0, 0.0), |(sum, count), (_, v)| (sum + v, count + 1.0));
            sum / count
        };
        let said = vowels(
            of("jawOpen"),
            of("mouthFunnel"),
            of("mouthPucker"),
            of("mouthStretch"),
            of("mouthSmile"),
            of("mouthLowerDown"),
        );
        let seen = [
            &mut frame.mouth_aa,
            &mut frame.mouth_ih,
            &mut frame.mouth_ou,
            &mut frame.mouth_ee,
            &mut frame.mouth_oh,
        ];
        for (seen, said) in seen.into_iter().zip(said) {
            *seen = blend(*seen, said);
        }
        frame.mouth_open = blend(frame.mouth_open, vowels_open(said));
    }
}

pub fn vowels(jaw: f32, funnel: f32, pucker: f32, stretch: f32, smile: f32, lower: f32) -> [f32; 5] {
    [
        jaw,
        stretch * 0.6 + lower * 0.4,
        pucker,
        stretch * 0.8 + smile * 0.25,
        funnel * 0.85 + jaw * 0.15,
    ]
    .map(|v| v.clamp(0.0, 1.0))
}

pub fn vowels_open([aa, ih, ou, ee, oh]: [f32; 5]) -> f32 {
    aa.max(oh * 0.9).max(ee * 0.65).max(ih * 0.6).max(ou * 0.65)
}

#[derive(Deserialize)]
struct Meta {
    closed: Vec<f64>,
}

struct Track {
    lag: usize,
    columns: Vec<f32>,
}

impl Track {
    fn new(lag: usize) -> Self {
        Self {
            lag,
            columns: vec![0.0; HISTORY * WIDTH],
        }
    }

    fn advance(&mut self, fresh: &[f32], heard: usize) {
        let start = (HISTORY - FRESH) * WIDTH;
        let unborn = (self.lag + 1).saturating_sub(heard).min(FRESH) * WIDTH;
        self.columns.copy_within(WIDTH.., 0);
        self.columns[start..].copy_from_slice(fresh);
        self.columns[start..start + unborn].fill(0.0);
    }

    fn newest(&self) -> &[f32] {
        &self.columns[(HISTORY - 1) * WIDTH..]
    }
}

struct Layer {
    net: Net,
    step: usize,
    track: Track,
}

impl Layer {
    fn follow(&mut self, source: &Track, heard: usize) -> Result<()> {
        let mut taps = vec![0.0; FRESH * WIDTH * 3];
        for (i, block) in taps.chunks_exact_mut(WIDTH * 3).enumerate() {
            for k in 0..3 {
                let column = HISTORY - FRESH + i - (2 - k) * self.step;
                for (tap, &v) in block[k..]
                    .iter_mut()
                    .step_by(3)
                    .zip(&source.columns[column * WIDTH..])
                {
                    *tap = v;
                }
            }
        }
        let taps = TensorRef::from_array_view(([FRESH, WIDTH, 3], &taps[..]))?;
        let found = self.net.run(&[("x", taps.upcast_ref())])?;
        self.track.advance(&found[0], heard);
        Ok(())
    }
}

struct Lips {
    points: Vec<DVec3>,
    muscles: Vec<Vec<DVec3>>,
    bends: Vec<Vec<DVec3>>,
    hung: Vec<f64>,
    hinge: DVec3,
    hinge_muscles: Vec<DVec3>,
    pulls: Vec<f64>,
    clues: Vec<f64>,
    rest: Vec<DVec3>,
    scale: f64,
    at: [f64; SPOKEN.len()],
}

impl Lips {
    fn new(data: &[u8], closed: &[f64]) -> Self {
        let data = floats(data);
        let mut left = data.as_slice();
        let mut take = |count: usize| {
            let (own, rest) = left.split_at(count);
            left = rest;
            own
        };
        let solid = |flat: &[f64]| flat.chunks_exact(3).map(DVec3::from_slice).collect::<Vec<_>>();
        let grid = |flat: &[f64]| flat.chunks_exact(3 * POINTS).map(solid).collect::<Vec<_>>();
        let mut lips = Self {
            points: solid(take(3 * POINTS)),
            muscles: grid(take(MUSCLES * 3 * POINTS)),
            bends: grid(take(9 * 3 * POINTS)),
            hung: take(POINTS).to_vec(),
            hinge: DVec3::from_slice(take(3)),
            hinge_muscles: solid(take(3 * MUSCLES)),
            pulls: take(SPOKEN.len() * SPOKEN.len()).to_vec(),
            clues: take(SPOKEN.len() * CLUES).to_vec(),
            rest: Vec::new(),
            scale: 1.0,
            at: [0.0; SPOKEN.len()],
        };
        lips.rest = lips.place(closed);
        lips.scale = VIVID * WIDE_MM / lips.rest[CORNERS[0]].distance(lips.rest[CORNERS[1]]);
        lips
    }

    fn place(&self, face: &[f64]) -> Vec<DVec3> {
        let (muscles, jaw) = face.split_at(MUSCLES);
        let turn = DMat3::from_quat(DQuat::from_scaled_axis(DVec3::from_slice(jaw)));
        let bent = (turn - DMat3::IDENTITY).transpose().to_cols_array();
        let hinge = self.hinge
            + muscles.iter().zip(&self.hinge_muscles).map(|(&m, &way)| m * way).sum::<DVec3>();
        (0..LIPS)
            .map(|p| {
                let still = self.points[p]
                    + muscles.iter().zip(&self.muscles).map(|(&m, way)| m * way[p]).sum::<DVec3>()
                    + bent.iter().zip(&self.bends).map(|(&b, way)| b * way[p]).sum::<DVec3>();
                still.lerp(turn * (still - hinge) + hinge, self.hung[p])
            })
            .collect()
    }

    fn read(&mut self, face: &[f64]) -> Mouth {
        let moved: Vec<DVec3> = self
            .place(face)
            .iter()
            .zip(&self.rest)
            .map(|(at, rest)| (at - rest) * self.scale)
            .collect();
        let clues: Vec<f64> = moved
            .iter()
            .flat_map(|way| way.to_array())
            .chain(GAPS.map(|[upper, lower]| moved[upper].y - moved[lower].y))
            .collect();
        for _ in 0..ROUNDS {
            for (i, (pulls, way)) in self
                .pulls
                .chunks_exact(SPOKEN.len())
                .zip(self.clues.chunks_exact(CLUES))
                .enumerate()
            {
                let lack = dot(way, &clues) - dot(pulls, &self.at);
                self.at[i] = (self.at[i] + lack / pulls[i]).clamp(0.0, 1.0);
            }
        }
        Mouth(self.at.map(|v| v as f32))
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

struct Hiss(u32);

impl Hiss {
    fn roll(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let t = (self.0 ^ (self.0 >> 15)).wrapping_mul(self.0 | 1);
        let t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    fn next(&mut self) -> f64 {
        2.0 * HISS * (self.roll() + self.roll() + self.roll() - 1.5)
    }
}

pub struct Voice {
    ear: Net,
    sound: Track,
    layers: Vec<Layer>,
    face: Net,
    lips: Lips,
    closed: Vec<f64>,
    hiss: Hiss,
    pending: Vec<f32>,
    recent: Vec<f32>,
    heard: usize,
    hush: usize,
    shut: f64,
}

macro_rules! graph {
    ($name:literal, $wanted:expr) => {
        Engine::held(include_bytes!(concat!("../voice/", $name, ".onnx")), $wanted)?
    };
}

impl Voice {
    pub fn load() -> Result<Self> {
        let Meta { closed } = serde_json::from_slice(include_bytes!("../voice/meta.json"))?;
        let layer = |net, step, lag| Layer {
            net,
            step,
            track: Track::new(lag),
        };
        Ok(Self {
            ear: graph!("fe", &["e"]),
            sound: Track::new(0),
            layers: vec![
                layer(graph!("t0", &["y"]), 1, 1),
                layer(graph!("t1", &["y"]), 1, 2),
                layer(graph!("t2", &["y"]), 2, 4),
                layer(graph!("t3", &["y"]), 4, 4),
                layer(graph!("t4", &["y"]), 8, 4),
                layer(graph!("s0", &["y"]), 16, 4),
                layer(graph!("s1", &["y"]), 32, 4),
            ],
            face: graph!("out", &["expr", "jaw"]),
            lips: Lips::new(include_bytes!("../voice/arkit.bin"), &closed),
            closed,
            hiss: Hiss(0x5BD1_E995),
            pending: Vec::new(),
            recent: vec![0.0; (HINDSIGHT + FRESH) * FRAME],
            heard: 0,
            hush: HOLD + 1,
            shut: 0.0,
        })
    }

    pub fn hear(&mut self, sound: &[f32]) -> Result<Option<Mouth>> {
        self.pending.extend_from_slice(sound);
        let whole = self.pending.len() / FRAME * FRAME;
        let ready: Vec<f32> = self.pending.drain(..whole).collect();
        let mut mouth = None;
        for frame in ready.chunks_exact(FRAME) {
            mouth = Some(self.step(frame)?);
        }
        Ok(mouth)
    }

    fn step(&mut self, frame: &[f32]) -> Result<Mouth> {
        self.heard += 1;
        let loud = frame.iter().map(|v| v * v).sum::<f32>() / FRAME as f32 > LOUD;
        self.hush = if loud { 0 } else { self.hush + 1 };
        let start = HINDSIGHT * FRAME;
        self.recent.copy_within(FRAME..start + FRAME, 0);
        for (v, &heard) in self.recent[start..start + FRAME].iter_mut().zip(frame) {
            *v = (f64::from(heard) + self.hiss.next()) as f32;
        }

        let sound = TensorRef::from_array_view(([1, self.recent.len()], &self.recent[..]))?;
        let found = self.ear.run(&[("audio", sound.upcast_ref())])?;
        self.sound.advance(&found[0][HINDSIGHT * WIDTH..], self.heard);
        let mut source = &self.sound;
        for layer in &mut self.layers {
            layer.follow(source, self.heard)?;
            source = &layer.track;
        }

        let [h, s] = [TRUNK, SLOW].map(|k| self.layers[k].track.newest());
        let [h, s] = [h, s].map(|column| TensorRef::from_array_view(([1, WIDTH], column)));
        let found = self.face.run(&[("h", h?.upcast_ref()), ("s", s?.upcast_ref())])?;
        if self.hush > HOLD {
            self.shut += CLOSING * (1.0 - self.shut);
        } else {
            self.shut *= OPENING;
        }
        let face: Vec<f64> = found
            .concat()
            .iter()
            .zip(&self.closed)
            .map(|(&said, closed)| f64::from(said) + (closed - f64::from(said)) * self.shut)
            .collect();
        Ok(self.lips.read(&face))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_silent_room_keeps_the_mouth_shut() {
        let mut voice = Voice::load().unwrap();
        let mouth = voice.hear(&[0.0; 40 * FRAME]).unwrap().unwrap();
        assert!(mouth.0.iter().all(|&weight| weight < 0.02), "{mouth:?}");
    }

    #[test]
    fn the_mouth_does_not_depend_on_how_the_sound_was_cut() {
        let tone: Vec<f32> = (0..20 * FRAME)
            .map(|k| {
                let time = k as f32 / RATE as f32;
                let throat = (time * 120.0).fract() - 0.5;
                0.3 * throat * (time * 4.0 * std::f32::consts::TAU).sin().max(0.0)
            })
            .collect();
        let say = |piece: usize| {
            let mut voice = Voice::load().unwrap();
            tone.chunks(piece)
                .filter_map(|sound| voice.hear(sound).unwrap())
                .last()
                .unwrap()
        };
        let whole = say(FRAME);
        assert_eq!(say(341), whole);
        assert_ne!(whole, Mouth::default());
    }
}
