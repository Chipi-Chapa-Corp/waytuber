use super::{
    face::Marks,
    mimic::Sides,
    net::{Engine, Image, Net},
};
use crate::steady::{NoiseFloor, Steady, smoothstep};
use anyhow::Result;
use glam::{DVec2, Vec2};
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};

const SIDE: usize = 64;
const TAPS: usize = 2;
const EYES: [usize; 4] = [171, 178, 542, 549];
const CORNERS: [usize; 4] = [134, 135, 510, 511];
const FACE_SHARE: f64 = 0.65;
const BELOW: f64 = 0.35;
const SEEN: NoiseFloor = NoiseFloor {
    floor: 6.0,
    size: 0.30,
};
const PEEK: [f32; 2] = [0.35, 0.55];
const TIP: f32 = 0.75;
const LICK: f32 = 0.84;
const ASIDE_TIP: f32 = 0.62;
const BETWEEN_LIPS: f32 = 0.25;
const CORNER: f32 = 0.45;
const PAST_LIPS: f32 = 0.6;
const FAR: f32 = 0.95;
const CLING: f32 = 0.2;
const DOUBT: f32 = 0.25;
const FORWARD: [f32; 2] = [0.05, 0.25];
const ASIDE: f32 = 0.9;
const UP: f32 = 0.7;
const COVERED: [f32; 2] = [0.3, 0.7];

const HUSHED: [&str; 10] = [
    "close", "press", "pucker", "roll", "rollUp", "chin", "shrug", "puff", "stretch", "funnel",
];
const LIPS: [(&str, f32, f32); 7] = [
    ("smileL", -1.8, 0.67),
    ("smileR", -2.0, 0.72),
    ("sneer", 1.5, 0.38),
    ("frown", 0.8, -0.29),
    ("dimple", -1.8, 0.43),
    ("upperUp", 2.3, 0.21),
    ("lowerDown", 5.8, -1.2),
];
const HINGE: (f32, f32) = (31.9, -2.52);
const GAP: [f32; 2] = [7.0, 15.0];
const AJAR: f32 = 0.42;
const WIDEST: [f32; 2] = [0.24, 0.65];
const DROOP: f32 = 0.35;
const MIRTH: f32 = 0.65;
const OPENS: f32 = 0.05;
const CLOSES: f32 = 1.0;

pub struct Muzzle {
    pub middle: DVec2,
    pub down: DVec2,
}

impl Muzzle {
    pub fn of(marks: &Marks) -> Self {
        let mean = |own: [usize; 4]| own.iter().map(|&k| marks.at[k]).sum::<DVec2>() / own.len() as f64;
        let middle = mean(CORNERS);
        Self {
            middle,
            down: (middle - mean(EYES)) * FACE_SHARE,
        }
    }

    pub fn holds(&self, at: DVec2) -> bool {
        at.distance(self.middle) < self.down.length()
    }
}

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
pub struct Glimpse {
    pub out: f32,
    pub tip: Vec2,
    pub covered: f32,
}

impl Glimpse {
    pub fn bare(&self) -> f32 {
        1.0 - smoothstep(self.covered, COVERED[0], COVERED[1])
    }

    fn far(&self) -> f32 {
        smoothstep(self.tip.length(), BETWEEN_LIPS, PAST_LIPS)
    }

    fn long(&self) -> f32 {
        let far = self.tip.length();
        let [aside, hanging] = (self.tip / far.max(BETWEEN_LIPS)).to_array();
        let aside = aside.abs();
        let leaves = BETWEEN_LIPS + (CORNER - BETWEEN_LIPS) * aside;
        let least = TIP + (ASIDE_TIP - TIP) * aside;
        let whole = LICK + (1.0 - LICK) * hanging.max(0.0);
        least + (whole - least) * ((far - leaves) / (FAR - leaves)).clamp(0.0, 1.0)
    }

    fn way(&self) -> Vec2 {
        let up = FORWARD[0] + (FORWARD[1] - FORWARD[0]) * self.far() - self.tip.y;
        let reach = if up > 0.0 { UP } else { FAR };
        Vec2::new(self.tip.x / ASIDE, up / reach).clamp_length_max(1.0)
    }
}

fn shown(out: f32, cling: f32) -> f32 {
    smoothstep(out + cling, PEEK[0], PEEK[1])
}

pub struct Watcher {
    net: Net,
    pixels: Vec<f32>,
}

impl Watcher {
    pub fn new() -> Result<Self> {
        Ok(Self {
            net: Engine::held(include_bytes!("../../tongue/tongue.onnx"), &["seen"])?,
            pixels: vec![0.0; 3 * SIDE * SIDE],
        })
    }

    pub fn see(&mut self, image: &Image, marks: &Marks) -> Result<Glimpse> {
        let Muzzle { middle, down } = Muzzle::of(marks);
        let across = DVec2::new(down.y, -down.x);
        let corner = middle + down * (BELOW - 1.0) - across;
        for k in 0..SIDE * SIDE {
            let mut sum = [0.0; 3];
            for tap in 0..TAPS * TAPS {
                let at = |v: usize, tap: usize| (v as f64 + (tap as f64 + 0.5) / TAPS as f64) * 2.0 / SIDE as f64;
                let tone = image.tone(corner + across * at(k % SIDE, tap % TAPS) + down * at(k / SIDE, tap / TAPS));
                (0..3).for_each(|c| sum[c] += tone[c]);
            }
            (0..3).for_each(|c| self.pixels[c * SIDE * SIDE + k] = sum[c] / (TAPS * TAPS) as f32);
        }
        let seen = &self.net.run(&[(
            "mouth",
            TensorRef::from_array_view(([1, 3, SIDE, SIDE], &self.pixels[..]))?.upcast_ref(),
        )])?[0];
        Ok(Glimpse {
            out: seen[0],
            tip: Vec2::new(seen[1], seen[2]),
            covered: seen[3],
        })
    }
}

pub struct Tongue {
    hushed: Vec<usize>,
    lips: Vec<(usize, f32, f32)>,
    own: [usize; 4],
    jaw: usize,
    frown: usize,
    smile: [usize; 2],
    steady: [Steady; 3],
    trust: f32,
    hinge: f32,
    way: Vec2,
    long: f32,
    far: f32,
    pub at: [f32; 3],
}

impl Tongue {
    pub fn new(id: impl Fn(&str) -> usize) -> Self {
        Self {
            hushed: HUSHED.iter().map(|name| id(name)).collect(),
            lips: LIPS
                .iter()
                .map(|&(name, gap, lift)| (id(name), gap, lift))
                .collect(),
            own: ["tongue", "tongueLift", "tongueFall", "tongueSide"].map(&id),
            jaw: id("jaw"),
            frown: id("frown"),
            smile: ["smileL", "smileR"].map(&id),
            steady: Default::default(),
            trust: 0.0,
            hinge: 0.0,
            way: Vec2::ZERO,
            long: TIP,
            far: 0.0,
            at: [0.0; 3],
        }
    }

    pub fn follow(&mut self, seen: &Glimpse, mouth_shown: f32, dt: f32) {
        let bare = smoothstep(mouth_shown, 0.35, 0.70);
        self.trust += (seen.out - self.trust).clamp(-dt / DOUBT, dt / DOUBT);
        let sure = bare * shown(seen.out, 0.0);
        self.way = self.way.lerp(seen.way(), sure);
        self.long += (seen.long() - self.long) * sure;
        self.far += (seen.far() - self.far) * sure;
        let out = self.long * bare * shown(self.trust, CLING * smoothstep(self.at[0], 0.0, TIP));
        let [aside, up] = self.way.to_array();
        self.at = std::array::from_fn(|k| self.steady[k].next([out, aside, up][k], SEEN, dt));
    }

    pub fn lick(&self) -> [f32; 2] {
        let [out, aside, up] = self.at;
        [aside, up].map(|way| way * smoothstep(out, 0.12, 0.42))
    }

    pub fn pose(&mut self, sides: &mut [Sides], dt: f32) {
        let [out, ..] = self.at;
        let clear = smoothstep(out, 0.02, 0.18);
        if clear == 0.0 {
            self.hinge = sides[self.jaw][0];
            return;
        }
        for &shape in &self.hushed {
            sides[shape].iter_mut().for_each(|v| *v *= 1.0 - clear);
        }
        for (shape, kept) in [(self.frown, DROOP), (self.smile[0], MIRTH), (self.smile[1], MIRTH)] {
            sides[shape].iter_mut().for_each(|v| *v *= 1.0 - clear * (1.0 - kept));
        }
        let sum = |pick: fn(&(usize, f32, f32)) -> f32| {
            self.lips
                .iter()
                .map(|lip| sides[lip.0][0].midpoint(sides[lip.0][1]) * pick(lip))
                .sum::<f32>()
        };
        let (parted, raised) = (sum(|lip| lip.1), sum(|lip| lip.2));
        let gap = GAP[0] + (GAP[1] - GAP[0]) * smoothstep(out, TIP, 1.0);
        let widest = WIDEST[0] + (WIDEST[1] - WIDEST[0]) * self.far;
        let wanted = sides[self.jaw][0].min(widest).max((gap - parted) / HINGE.0);
        let pace = if wanted > self.hinge { OPENS } else { CLOSES };
        self.hinge = self.hinge.min(widest.max(wanted));
        self.hinge += (wanted - self.hinge) * (1.0 - (-dt / pace).exp());
        let jaw = sides[self.jaw][0] * (1.0 - clear) + clear * self.hinge;
        let lift = clear
            * (0.55 - 0.35 * smoothstep(out, 0.55, 1.0)
                + 0.6 * (raised + HINGE.1 * (jaw - AJAR)));
        let fall = smoothstep(out, 0.65, 1.0) * 0.45;
        let [side, _] = self.lick();
        sides[self.jaw] = [jaw; 2];
        for (shape, value) in self.own.into_iter().zip([out, lift.clamp(0.0, 1.25), fall, side]) {
            sides[shape] = [value; 2];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sigrid::puppet::SHAPES;

    fn settled(out: f32, tip: [f32; 2], mouth_shown: f32) -> [f32; 3] {
        let mut tongue = Tongue::new(|name| SHAPES.iter().position(|s| *s == name).unwrap());
        let glimpse = Glimpse { out, tip: tip.into(), covered: 0.0 };
        (0..60).for_each(|_| tongue.follow(&glimpse, mouth_shown, 1.0 / 30.0));
        tongue.at
    }

    #[test]
    fn a_tongue_is_as_long_as_its_tip_is_far() {
        let shown = |out, tip| settled(out, tip, 1.0)[0];
        assert_eq!(shown(0.20, [0.0; 2]), 0.0);
        for (tip, expected) in [([0.0, 0.1], TIP), ([-CORNER, 0.0], ASIDE_TIP), ([0.0, FAR], 1.0), ([FAR, 0.0], LICK), ([0.0, -FAR], LICK)] {
            let long = shown(0.99, tip);
            assert!((long - expected).abs() < 0.02, "a tongue with its tip at {tip:?} is {long} long");
        }
    }

    #[test]
    fn a_tip_between_the_lips_does_not_throw_the_jaw_open() {
        let id = |name: &str| SHAPES.iter().position(|s| *s == name).unwrap();
        let jaw = |tip: Vec2| {
            let mut tongue = Tongue::new(id);
            let mut sides = vec![[0.0; 2]; SHAPES.len()];
            for _ in 0..30 {
                tongue.follow(&Glimpse { out: 1.0, tip, covered: 0.0 }, 1.0, 1.0 / 30.0);
                sides[id("jaw")] = [1.0; 2];
                tongue.pose(&mut sides, 1.0 / 30.0);
            }
            sides[id("jaw")][0]
        };
        let (tip, lick) = (jaw(Vec2::new(0.0, 0.1)), jaw(Vec2::new(-PAST_LIPS, 0.1)));
        assert!(tip < 0.4 && lick > 0.6, "the jaw opens {tip} for a tip and {lick} for a lick");
    }

    #[test]
    fn a_covered_mouth_shows_no_tongue() {
        let bottle = Glimpse { out: 1.0, covered: 0.9, ..Glimpse::default() };
        assert_eq!(settled(bottle.out, [0.0; 2], bottle.bare())[0], 0.0);
    }

    #[test]
    fn a_jaw_swung_aside_stays_aside_with_the_tongue_out() {
        let id = |name: &str| SHAPES.iter().position(|s| *s == name).unwrap();
        let mut tongue = Tongue::new(id);
        tongue.at = [1.0, 0.0, 0.0];
        for swing in [-0.6, 0.6] {
            let mut sides = vec![[0.0; 2]; SHAPES.len()];
            sides[id("shift")] = [swing; 2];
            tongue.pose(&mut sides, 1.0 / 30.0);
            assert_eq!(sides[id("shift")], [swing; 2]);
        }
    }

    #[test]
    fn the_tongue_licks_wherever_its_tip_goes() {
        for degrees in (0..360).step_by(15) {
            let (side, up) = (degrees as f32).to_radians().sin_cos();
            let [_, aside, high] = settled(1.0, [side, FORWARD[1] - up], 1.0);
            assert!(aside.hypot(high) > 0.99, "at {degrees} degrees the tongue reaches only {aside} {high}");
            let off = Vec2::new(aside, high).angle_to(Vec2::new(side, up)).to_degrees();
            assert!(off.abs() < 12.0, "at {degrees} degrees the tongue is {off} degrees off");
        }
        assert_eq!(settled(1.0, [0.0, FORWARD[0]], 1.0)[1..], [0.0; 2]);
    }

    #[test]
    fn a_tongue_pulled_in_keeps_its_way() {
        let mut tongue = Tongue::new(|name| SHAPES.iter().position(|s| *s == name).unwrap());
        let aside = Glimpse { out: 1.0, tip: Vec2::new(ASIDE, FORWARD[1]), covered: 0.0 };
        (0..60).for_each(|_| tongue.follow(&aside, 1.0, 1.0 / 30.0));
        (0..5).for_each(|_| tongue.follow(&Glimpse::default(), 1.0, 1.0 / 30.0));
        assert!(tongue.at[1] > 0.95, "the tongue swung to {}", tongue.at[1]);
    }

    #[test]
    fn a_tongue_held_out_outlives_a_doubt_and_a_flash_is_no_tongue() {
        let mut tongue = Tongue::new(|name| SHAPES.iter().position(|s| *s == name).unwrap());
        let mut live = |outs: &[f32]| -> Vec<f32> {
            outs.iter()
                .map(|&out| {
                    tongue.follow(&Glimpse { out, ..Glimpse::default() }, 1.0, 1.0 / 30.0);
                    tongue.at[0]
                })
                .collect()
        };
        assert!(live(&[0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]).iter().all(|&at| at < 0.15));
        live(&[1.0; 30]);
        let held = live(&[1.0, 0.1, 0.1, 1.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]);
        assert!(held.iter().all(|&at| at > 0.6), "{held:?}");
        assert!(live(&[0.0; 15])[14] < 0.05);
    }

    #[test]
    fn a_jaw_misread_behind_the_tongue_does_not_flap() {
        let id = |name: &str| SHAPES.iter().position(|s| *s == name).unwrap();
        let mut tongue = Tongue::new(id);
        tongue.at = [0.75, 0.0, 0.0];
        let jaws: Vec<f32> = (0..60)
            .map(|frame| {
                let mut sides = vec![[0.0; 2]; SHAPES.len()];
                sides[id("jaw")] = [[0.1, 0.6][frame / 5 % 2]; 2];
                tongue.pose(&mut sides, 1.0 / 30.0);
                sides[id("jaw")][0]
            })
            .collect();
        let (low, high) = jaws[20..].iter().fold((f32::MAX, f32::MIN), |(low, high), &jaw| (low.min(jaw), high.max(jaw)));
        assert!(high - low < 0.15, "the jaw flaps between {low} and {high}");
    }
}
