use super::{
    arms::frame,
    face::CENTRE,
    hands::{Hand, JOINTS, PALM},
    hold::{self, EDGE, Lie, drinkable, shifted, slid, whole},
    net::{Crop, Engine, Image, Net},
    watch::Worker,
};
use crate::steady::smoothstep;
use anyhow::{Context, Result};
use glam::{Mat3, Vec2, Vec3};
use ort::value::TensorRef;
use std::{collections::BTreeMap, path::Path, sync::Arc};
use waytuber_core::{HandPose, Hold, Look, ObjectsConfig, Picture, Prop, Spot, Thing};

pub const WEIGHTS: &str = "objects.onnx";
const SIDE: usize = 640;
const KINDS: usize = 366;
const PADDING: u8 = 114;
const PERIOD: f32 = 1.0 / 6.0;
const CURIOUS: f32 = PERIOD / 2.0;
const BREATHER: f32 = 2.0;
const NOTICED: f32 = 0.15;
const MEMORY: f32 = 0.35;
const HELD_MEMORY: f32 = 1.0;
const WORN_MEMORY: f32 = 3.0;
const DOUBTED: f32 = 0.3;
const LOOKS: f32 = 1.5;
const VANISHES: f32 = 0.2;
const PLAIN: f32 = 0.35;
const OUTVOTED: f32 = 2.0;
const MOST_VOTES: f32 = 10.0;
const POP: f32 = 0.12;
const GONE: f32 = 0.02;
const HUMAN_SIZES: [f32; 2] = [0.4, 1.8];
const HANDHELD: [f32; 2] = [0.03, 0.45];
const TOUCHING: usize = 4;
const TIPS: [usize; 4] = [8, 12, 16, 20];
const OPENED: f32 = 0.015;
const STOOD: f32 = 0.85;
const STOOD_LOOKS: u32 = 3;
const GRIP_ROOM: f32 = 0.02;
const ARM_ROOM: f32 = 0.3;
const HEAD_ROOM: f32 = 0.24;
const SAME: f32 = 0.7;
const STILL_THERE: f32 = 0.3;
const ONE_THING: f32 = 0.5;
const LET_GO: f32 = 0.05;
const RESTS: f32 = 0.03;
const SETTLED: u32 = 9;
const FORGOTTEN: u32 = 18;
const LEFT_BEHIND: f32 = 0.07;
const CARRIED: f32 = 0.05;
const STRAYS: f32 = 0.5;
const PRESENT: f32 = 0.8;
const LOYAL: f32 = 2.0;
const LEARN: f32 = 0.8;
const TURN_LAG: f32 = 0.05;
const SLIDE_LAG: f32 = 0.15;
const SIZE_LAG: f32 = 0.5;
const NEAR_LAG: f32 = 0.06;
const HELP_LAG: f32 = 0.15;
const MOUTH: Vec3 = Vec3::new(0.0, -1.15, 0.41);
const EAR: Vec3 = Vec3::new(1.1, -0.35, -1.2);
const SIPS: [f32; 2] = [0.025, 0.06];
const BY_THE_MOUTH: [f32; 2] = [0.06, 0.16];
const CALLS: [f32; 2] = [0.06, 0.14];
const TIPS_OVER: [f32; 2] = [0.2, 0.9];
const BEFORE_THE_FACE: f32 = 0.14;
const GREY: Vec3 = Vec3::splat(0.6);
const COLOUR_SETTLED: f32 = 0.02;

const SEGMENT_SIDE: usize = 1024;
const MASK_SIDE: usize = 256;
const MASK_ROOM: f32 = 1.2;
const CLEAN_CUT: f32 = 0.85;
const SHARP: f32 = 2.0;
const FINGER: f32 = 0.012;
const COVERED: f32 = 1.5;
const PROOF: usize = 9;
const PICTURE_PERIOD: f32 = 0.5;
const TONE: [[f32; 2]; 3] = [[0.485, 0.229], [0.456, 0.224], [0.406, 0.225]];

type Kind = usize;

const PEOPLE_CLOTHES_AND_SCREENS: [Kind; 29] = [
    1, 2, 4, 5, 8, 15, 17, 18, 20, 23, 30, 33, 34, 37, 38, 43, 44, 46, 52, 58, 74, 80, 126, 149, 152,
    208, 209, 244, 363,
];

const fn prop(kind: Kind) -> Option<Prop> {
    Some(match kind {
        11 => Prop::Mug,
        9 => Prop::Bottle,
        65 => Prop::Can,
        62 => Prop::Phone,
        161 => Prop::ToiletRoll,
        304 => Prop::ChipsBag,
        126 => Prop::Headphones,
        8 => Prop::Glasses,
        5 => Prop::Hat,
        _ => return None,
    })
}

const fn proof(kind: Kind) -> f32 {
    match prop(kind) {
        Some(Prop::Mug | Prop::Bottle | Prop::Can) => 0.55,
        Some(Prop::Hat) => 0.7,
        _ => 0.6,
    }
}

const fn usual(kind: Kind) -> f32 {
    match prop(kind) {
        Some(Prop::Can) => 0.8,
        _ => 1.0,
    }
}

fn alike(one: Kind, other: Kind) -> bool {
    one == other || [one, other].iter().all(|&kind| prop(kind).is_some_and(drinkable))
}

#[derive(Clone, Copy, Debug)]
pub struct Finding {
    pub kind: Kind,
    pub sure: f32,
    pub low: Vec2,
    pub high: Vec2,
}

impl Finding {
    fn centre(&self) -> Vec2 {
        (self.low + self.high) / 2.0
    }

    fn holds(&self, at: Vec2, room: f32) -> bool {
        self.away(at) <= room
    }

    fn away(&self, at: Vec2) -> f32 {
        (self.low - at).max(at - self.high).max_element()
    }

    fn whole(&self) -> bool {
        self.low.min_element() >= EDGE && self.high.cmple(CENTRE.as_vec2() * 2.0 - EDGE).all()
    }

    fn moved(&self, [low, high]: [Vec2; 2]) -> f32 {
        self.low.distance(low).max(self.high.distance(high))
    }

    fn area(&self) -> f32 {
        (self.high - self.low).max(Vec2::ZERO).element_product()
    }

    fn common(&self, other: &Self) -> f32 {
        Self { low: self.low.max(other.low), high: self.high.min(other.high), ..*self }.area()
    }

    fn within(&self, other: &Self) -> f32 {
        self.common(other) / self.area()
    }

    fn overlap(&self, other: &Self) -> f32 {
        let common = self.common(other);
        common / (self.area() + other.area() - common)
    }

    fn follows(&self, last: &Self) -> bool {
        let reach = (last.high - last.low).max_element();
        alike(self.kind, last.kind) && self.centre().distance(last.centre()) < reach
    }

    fn same_as(&self, other: &Self) -> bool {
        self.within(other).max(other.within(self)) > ONE_THING
    }

    fn shifted_from(&self, before: &Self) -> Vec2 {
        let last = CENTRE.as_vec2() * 2.0;
        let along = |axis: usize| shifted([before.low[axis], before.high[axis]], [self.low[axis], self.high[axis]], last[axis]);
        Vec2::new(along(0), along(1))
    }

    fn carried_off(&self, from: &Self) -> f32 {
        let last = CENTRE.as_vec2() * 2.0;
        let along = |axis: usize| {
            let ends = [(from.low, self.low), (from.high, self.high)].map(|(from, to)| (from[axis], to[axis]));
            let uncut = ends.into_iter().filter(|&(from, to)| from.min(to) > EDGE && from.max(to) < last[axis] - EDGE);
            let went = uncut.map(|(from, to)| to - from);
            went.reduce(|one, other| if one * other > 0.0 { one.abs().min(other.abs()) } else { 0.0 }).unwrap_or(0.0)
        };
        Vec2::new(along(0), along(1)).length()
    }

    fn sized(&self, [wide, high]: [f32; 2], pixels_per_metre: f32) -> bool {
        let share = (self.high - self.low).max_element() / pixels_per_metre / wide.max(high);
        (HUMAN_SIZES[0]..HUMAN_SIZES[1]).contains(&share)
    }
}

#[derive(Clone)]
struct Palm {
    flat: [Vec2; JOINTS],
    across: Vec3,
    facing: Vec3,
    spread: f32,
    pixels_per_metre: f32,
}

impl Palm {
    fn centre(&self) -> Vec2 {
        PALM.map(|k| self.flat[k]).iter().sum::<Vec2>() / PALM.len() as f32
    }

    fn holds(&self, found: &Finding, config: ObjectsConfig) -> bool {
        let fits = match prop(found.kind) {
            Some(prop) => config.props && !prop.worn() && found.sized(prop.metres(), self.pixels_per_metre),
            None => config.camera_cutouts && self.carries(found),
        };
        fits && self.touches(found)
    }

    fn carries(&self, found: &Finding) -> bool {
        let metres = (found.high - found.low).max_element() / self.pixels_per_metre;
        !PEOPLE_CLOTHES_AND_SCREENS.contains(&found.kind) && (HANDHELD[0]..HANDHELD[1]).contains(&metres)
    }

    fn touches(&self, found: &Finding) -> bool {
        let room = GRIP_ROOM * self.pixels_per_metre;
        self.flat.iter().filter(|&&joint| found.holds(joint, room)).count() >= TOUCHING
    }

    fn bare(&self, found: &Finding) -> f32 {
        let room = FINGER * self.pixels_per_metre;
        let hand = self.flat.iter().fold(Finding { low: Vec2::MAX, high: Vec2::MIN, ..*found }, |hand, &joint| Finding {
            low: hand.low.min(joint - room),
            high: hand.high.max(joint + room),
            ..hand
        });
        1.0 - found.within(&hand)
    }

    fn beside(&self, at: Vec2) -> f32 {
        let bone = |joint: usize| [self.flat[if joint % 4 == 1 { 0 } else { joint - 1 }], self.flat[joint]];
        let off = |[from, to]: [Vec2; 2]| {
            let way = to - from;
            let along = ((at - from).dot(way) / way.length_squared()).clamp(0.0, 1.0);
            at.distance(from + way * along)
        };
        (1..JOINTS).map(|joint| off(bone(joint))).fold(f32::MAX, f32::min)
    }

    fn let_go(&self, found: &Finding) -> bool {
        let nearest = self.flat.iter().map(|&joint| found.away(joint)).fold(f32::MAX, f32::min);
        nearest > LET_GO * self.pixels_per_metre
    }
}

#[derive(Clone, Copy)]
pub struct Head {
    pub eyes: Vec3,
    pub turn: Mat3,
    pub span: f32,
}

impl Head {
    fn up(&self) -> Vec2 {
        self.turn.y_axis.truncate().normalize()
    }

    fn feature(&self, from_eyes: Vec3) -> Vec3 {
        self.eyes + self.turn * from_eyes * self.span
    }
}

#[derive(Clone)]
struct Scene {
    hands: [Option<Palm>; 2],
    turns: [Option<Mat3>; 2],
    kept: [Option<Finding>; 2],
    laid: [Option<Finding>; 2],
    head: Option<Head>,
    focal: f32,
}

fn turn(hand: &HandPose) -> Mat3 {
    frame(&PALM.map(|k| Vec3::from_array(hand.joints[k])))
}

impl Scene {
    fn eyes_seen(&self) -> Option<(Vec2, f32)> {
        self.head.map(|Head { eyes, .. }| {
            let scale = self.focal / eyes.z;
            (CENTRE.as_vec2() + eyes.truncate() * scale, scale)
        })
    }

    fn worth_a_look(&self) -> Option<[Vec2; 2]> {
        let around = |points: &[Vec2], room: f32| {
            points
                .iter()
                .fold([Vec2::MAX, Vec2::MIN], |[low, high], &at| [low.min(at - room), high.max(at + room)])
        };
        let head = self.eyes_seen().map(|(at, scale)| around(&[at], HEAD_ROOM * scale));
        let palms = self.hands.iter().flatten().map(|palm| around(&palm.flat, ARM_ROOM * palm.pixels_per_metre));
        let laid = self.laid.iter().chain(&self.kept).flatten().map(|laid| around(&[laid.low, laid.high], 0.0));
        palms.chain(head).chain(laid).reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])])
    }

    fn held(&self, side: usize, found: &[Finding], config: ObjectsConfig) -> Option<Finding> {
        let palm = self.hands[side].as_ref()?;
        let same = |found: &Finding| {
            let kept = self.kept[side].filter(|kept| prop(kept.kind).is_some() && found.overlap(kept) > STILL_THERE)?;
            (palm.carries(found) && palm.touches(found)).then_some(Finding { kind: kept.kind, ..*found })
        };
        let surest = |findings: &mut dyn Iterator<Item = Finding>| findings.max_by(|a, b| a.sure.total_cmp(&b.sure));
        let gripped = |known: bool| {
            surest(&mut found.iter().copied().filter(|found| prop(found.kind).is_some() == known && palm.holds(found, config)))
        };
        let grasped = gripped(true)
            .or_else(|| surest(&mut found.iter().filter_map(same)))
            .or_else(|| gripped(false))?;
        let boxed = found.iter().filter(|other| palm.carries(other) && other.overlap(&grasped) > SAME);
        let [first, second] = boxed.fold([(grasped.kind, 0.0); 2], |[first, second], other| {
            let own = (other.kind, other.sure);
            match own {
                _ if own.1 > first.1 && own.0 == first.0 => [own, second],
                _ if own.1 > first.1 => [own, first],
                _ if own.1 > second.1 && own.0 != first.0 => [first, own],
                _ => [first, second],
            }
        });
        let doubt = (1.0 - first.1) * (1.0 - second.1);
        Some(Finding { sure: 1.0 - doubt.powf(1.0 + palm.bare(&grasped)), ..grasped })
    }

    fn grasps(&self, found: &[Finding], config: ObjectsConfig) -> [Option<Finding>; 2] {
        let mut both = [0, 1].map(|side| self.held(side, found, config));
        if let [Some(one), Some(other)] = both
            && one.same_as(&other)
        {
            let far = |side: usize| {
                let from = self.hands[side].as_ref().map_or(f32::MAX, |palm| palm.centre().distance(both[side].unwrap_or(one).centre()));
                from / if self.kept[side].is_some() { LOYAL } else { 1.0 }
            };
            let (first, second) = if far(1) < far(0) { (other, 0) } else { (one, 1) };
            let rest: Vec<Finding> = found.iter().filter(|found| !found.same_as(&first)).copied().collect();
            both[second] = self.held(second, &rest, config);
        }
        both
    }

    fn lie(&self, side: usize, found: &Finding, prop: Prop, grip: Option<&Grip>) -> Option<Lie> {
        let (palm, turn) = (self.hands[side].as_ref()?, self.turns[side]?);
        let flat = |feature: Vec3| self.head.map(|head| head.feature(feature)).map(|at| {
            CENTRE.as_vec2() + at.truncate() * self.focal / at.z
        });
        let mouth = flat(MOUTH);
        let calls = flat(ear(side)).filter(|&ear| prop == Prop::Phone && found.holds(ear, CALLS[1] * palm.pixels_per_metre));
        let to_ear = calls.zip(mouth).map(|(ear, mouth)| ((ear - mouth) * Vec2::new(1.0, -1.0)).normalize().extend(0.0));
        let look = hold::Look {
            low: found.low,
            high: found.high,
            pixels_per_metre: palm.pixels_per_metre,
            palm: palm.centre(),
            across: to_ear.unwrap_or(palm.across),
            facing: palm.facing,
            mouth,
            before: grip.map(|grip| turn * grip.up),
            size: grip.map_or(prop.metres(), |grip| grip.size),
        };
        Some(look.lie(prop))
    }

    fn colour(&self, side: usize, lie: &Lie, image: &Image) -> Option<Vec3> {
        let palm = self.hands[side].as_ref()?;
        let middle = palm.centre() + lie.off * Vec2::new(1.0, -1.0) * palm.pixels_per_metre;
        let bare = |at: &Vec2| {
            let nearest = self.hands.iter().flatten().map(|hand| hand.beside(*at)).fold(f32::MAX, f32::min);
            nearest > FINGER * COVERED * palm.pixels_per_metre
        };
        let edge = Vec2::new(image.wide as f32, image.high as f32);
        let spots = lie.spread().map(|off| middle + off * palm.pixels_per_metre);
        let tones: Vec<[f32; 3]> = spots
            .filter(bare)
            .filter(|at| at.cmpge(Vec2::ZERO).all() && at.cmplt(edge).all())
            .map(|at| image.tone(at.as_dvec2()))
            .collect();
        (tones.len() >= PROOF).then(|| {
            Vec3::from_array(std::array::from_fn(|channel| {
                let mut tones: Vec<f32> = tones.iter().map(|tone| tone[channel]).collect();
                tones.sort_by(f32::total_cmp);
                tones[tones.len() / 2] / 255.0
            }))
        })
    }

    fn hand_at_head(&self) -> bool {
        self.eyes_seen().is_some_and(|(eyes, scale)| {
            self.hands.iter().flatten().any(|palm| palm.centre().distance(eyes) < HEAD_ROOM * scale)
        })
    }

    fn wears(&self, prop: Prop, found: &Finding) -> bool {
        let (Some((eyes, scale)), Some(up)) = (self.eyes_seen(), self.head.map(|head| head.up())) else {
            return false;
        };
        let off = (found.centre() - eyes) / scale;
        let (above, aside) = (off.dot(up), off.perp_dot(up).abs());
        let placed = match prop {
            Prop::Headphones => (-0.07..0.12).contains(&above) && aside < 0.1,
            Prop::Glasses => off.length() < 0.04,
            Prop::Hat => (0.03..0.2).contains(&above) && aside < 0.1,
            _ => false,
        };
        placed && found.sized(prop.metres(), scale)
    }
}

struct Glance {
    image: Arc<Image>,
    scene: Scene,
    found: Vec<Finding>,
    pictures: [Option<(Kind, Arc<Picture>)>; 2],
}

struct Finder {
    net: Net,
    pixels: Vec<u8>,
    tones: Vec<f32>,
}

impl Finder {
    fn see(&mut self, image: &Image, [low, high]: [Vec2; 2]) -> Result<Vec<Finding>> {
        let edge = Vec2::new(image.wide as f32, image.high as f32);
        let [low, high] = [low.clamp(Vec2::ZERO, edge), high.clamp(Vec2::ZERO, edge)];
        let extent = (high - low).max_element();
        let room = (edge - extent).max(Vec2::ZERO);
        let corner = ((low + high - extent) / 2.0).clamp(Vec2::ZERO, room);
        let crop = Crop::around((corner + extent / 2.0).to_array(), extent, SIDE);
        crop.cut(image, [SIDE, SIDE], PADDING, &mut self.pixels);
        for (channel, tones) in self.tones.chunks_exact_mut(SIDE * SIDE).enumerate() {
            let pixels = self.pixels.chunks_exact(3);
            tones.iter_mut().zip(pixels).for_each(|(tone, pixel)| *tone = f32::from(pixel[channel]) / 255.0);
        }
        let found = self.net.run(&[(
            "pixel_values",
            TensorRef::from_array_view(([1, 3, SIDE, SIDE], &self.tones[..]))?.upcast_ref(),
        )])?;
        let boxes = found[1].chunks_exact(4).map(|b| b.iter().map(|v| v * SIDE as f32).collect::<Vec<_>>());
        Ok(found[0]
            .chunks_exact(KINDS)
            .zip(boxes)
            .flat_map(|(scores, at)| {
                let corner = |way: f32| Vec2::from(crop.back(at[0] + at[2] * way, at[1] + at[3] * way));
                let (low, high) = (corner(-0.5), corner(0.5));
                scores.iter().enumerate().filter_map(move |(kind, score)| {
                    let sure = 1.0 / (1.0 + (-score).exp());
                    (sure > NOTICED).then_some(Finding { kind, sure, low, high })
                })
            })
            .collect())
    }
}

fn hints(found: &Finding, palm: &Palm) -> Vec<(Vec2, bool)> {
    let half = (found.high - found.low) / 2.0;
    let skin = FINGER * palm.pixels_per_metre;
    let bare = |at: &Vec2| palm.flat.iter().all(|joint| joint.distance(*at) > skin);
    let cross = [Vec2::ZERO, Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y].map(|way| found.centre() + way * half * 0.45);
    let corners = [Vec2::ONE, Vec2::NEG_ONE, Vec2::new(1.0, -1.0), Vec2::new(-1.0, 1.0)];
    let around = corners.map(|way| found.centre() + way * half * 1.1);
    let joints = palm.flat.into_iter().filter(|&joint| found.holds(joint, 0.0));
    let wanted = cross.into_iter().filter(bare).map(|at| (at, true));
    wanted.chain(around.into_iter().chain(joints).map(|at| (at, false))).collect()
}

struct Scissors {
    sketch: Net,
    outline: Net,
}

impl Scissors {
    fn new(engine: &Engine) -> Result<Self> {
        Ok(Self {
            sketch: engine.open_sized(
                "objects-mask-encoder.onnx",
                &["image_embeddings", "image_positional_embeddings"],
                &[("batch_size", 1)],
            )?,
            outline: engine.small("objects-mask-decoder.onnx", &["iou_scores", "pred_masks"])?,
        })
    }

    fn cut(&mut self, image: &Image, found: &Finding, palm: &Palm) -> Result<Option<Picture>> {
        let extent = (found.high - found.low).max_element() * MASK_ROOM;
        let centre = found.centre();
        let crop = Crop::around(centre.to_array(), extent, SEGMENT_SIDE);
        let mut pixels = vec![0; SEGMENT_SIDE * SEGMENT_SIDE * 3];
        crop.cut(image, [SEGMENT_SIDE; 2], 0, &mut pixels);
        let tones: Vec<f32> = (0..3)
            .flat_map(|channel| {
                let [mean, spread] = TONE[channel];
                pixels.chunks_exact(3).map(move |pixel| (f32::from(pixel[channel]) / 255.0 - mean) / spread)
            })
            .collect();
        let sketch = self.sketch.run(&[(
            "pixel_values",
            TensorRef::from_array_view(([1, 3, SEGMENT_SIDE, SEGMENT_SIDE], &tones[..]))?.upcast_ref(),
        )])?;
        let inside = |at: Vec2| (at - centre) * crop.scale + SEGMENT_SIDE as f32 / 2.0;
        let (points, labels): (Vec<Vec2>, Vec<i64>) =
            hints(found, palm).into_iter().map(|(at, wanted)| (inside(at), i64::from(wanted))).unzip();
        let points: Vec<f32> = points.iter().flat_map(Vec2::to_array).collect();
        let around = [1, 256, 64, 64];
        let outline = self.outline.run(&[
            ("input_points", TensorRef::from_array_view(([1, 1, labels.len(), 2], &points[..]))?.upcast_ref()),
            ("input_labels", TensorRef::from_array_view(([1, 1, labels.len()], &labels[..]))?.upcast_ref()),
            ("image_embeddings", TensorRef::from_array_view((around, &sketch[0][..]))?.upcast_ref()),
            ("image_positional_embeddings", TensorRef::from_array_view((around, &sketch[1][..]))?.upcast_ref()),
        ])?;
        let (sure, mask) = outline[0]
            .iter()
            .zip(outline[1].chunks_exact(MASK_SIDE * MASK_SIDE))
            .max_by(|a, b| a.0.total_cmp(b.0))
            .context("the segmenter returned no mask")?;
        if *sure < CLEAN_CUT {
            return Ok(None);
        }
        let small = Crop::around(centre.to_array(), extent, MASK_SIDE);
        let mut pixels = vec![0; MASK_SIDE * MASK_SIDE * 3];
        small.cut(image, [MASK_SIDE; 2], 0, &mut pixels);
        let from_palm = (centre - palm.centre()) / palm.pixels_per_metre * Vec2::new(1.0, -1.0);
        Ok(Some(Picture {
            side: MASK_SIDE as u32,
            rgba: pixels
                .chunks_exact(3)
                .zip(mask)
                .enumerate()
                .flat_map(|(k, (pixel, &sure))| {
                    let at = small.back((k % MASK_SIDE) as f32, (k / MASK_SIDE) as f32);
                    let alpha = if found.holds(Vec2::from(at), 0.0) { smoothstep(sure, 0.0, SHARP) } else { 0.0 };
                    [pixel[0], pixel[1], pixel[2], (alpha * 255.0) as u8]
                })
                .collect(),
            metres: extent / palm.pixels_per_metre,
            from_palm: from_palm.to_array(),
        }))
    }
}

struct Helper {
    slide: f32,
    palm: Vec2,
    thing: Finding,
    unseen: u32,
}

struct Grip {
    prop: Prop,
    turn: Mat3,
    up: Vec3,
    off: Vec3,
    slide: f32,
    size: [f32; 2],
    share: [f32; 2],
    pixels_per_metre: f32,
    helper: Option<Helper>,
    colour: Vec3,
    clearest: f32,
    looks: f32,
    shown: Hold,
    tint: Vec3,
}

impl Grip {
    fn new(prop: Prop, lie: Lie, turn: Mat3, colour: Vec3) -> Self {
        let shown = Hold { up: lie.up.to_array(), slide: lie.slide, size: lie.share(prop), ..Hold::default() };
        Self {
            prop,
            turn,
            up: turn.transpose() * lie.up,
            off: turn.transpose() * lie.off.extend(0.0),
            slide: lie.slide,
            size: lie.size,
            share: lie.share(prop),
            pixels_per_metre: lie.pixels_per_metre,
            helper: None,
            colour,
            clearest: 0.0,
            looks: 1.0,
            shown,
            tint: colour,
        }
    }

    fn learn(&mut self, lie: Lie, turn: Mat3) {
        let learn = LEARN * lie.visible;
        self.up = self.up.lerp(turn.transpose() * lie.up, learn).normalize_or(self.up);
        self.off = self.off.lerp(turn.transpose() * lie.off.extend(0.0), learn);
        self.slide += (lie.slide - self.slide) * learn;
        (self.size, self.share, self.pixels_per_metre) = (lie.size, lie.share(self.prop), lie.pixels_per_metre);
    }

    fn turned_with(&mut self, hand: &HandPose, seen: bool) {
        let turn = turn(hand);
        if !seen {
            let back = turn.transpose() * self.turn;
            (self.up, self.off) = (back * self.up, back * self.off);
        }
        self.turn = turn;
    }

    fn follow(&mut self, hand: &HandPose, side: usize, head: Option<&Head>, dt: f32) -> Hold {
        let part = |lag: f32| 1.0 - (-dt / lag).exp();
        let ease = |from: f32, to: f32, lag: f32| from + (to - from) * part(lag);
        let shown = &mut self.shown;
        let up = Vec3::from_array(shown.up).lerp(self.turn * self.up, part(TURN_LAG));
        shown.up = up.normalize_or(Vec3::Y).to_array();
        shown.slide = ease(shown.slide, self.slide, SLIDE_LAG);
        shown.size = std::array::from_fn(|axis| ease(shown.size[axis], self.share[axis], SIZE_LAG));
        self.tint = self.tint.lerp(self.colour, part(SIZE_LAG));
        shown.helped = ease(shown.helped, f32::from(u8::from(self.helper.is_some())), HELP_LAG);
        if let Some(helper) = &self.helper {
            shown.helper_slide = ease(shown.helper_slide, helper.slide, SLIDE_LAG);
        }
        let off = self.turn * self.off;
        if let Some(head) = head {
            let Closeness { near, gap, tip } = at_the_face(self.prop, &self.shown, off, hand, side, head);
            self.shown.near = ease(self.shown.near, near, NEAR_LAG);
            self.shown.gap = Vec2::from_array(self.shown.gap).lerp(gap, part(NEAR_LAG)).to_array();
            self.shown.tip = ease(self.shown.tip, tip, SLIDE_LAG);
        }
        self.shown
    }
}

fn ear(side: usize) -> Vec3 {
    EAR * Vec3::new([1.0, -1.0][side], 1.0, 1.0)
}

struct Closeness {
    near: f32,
    gap: Vec2,
    tip: f32,
}

fn at_the_face(prop: Prop, hold: &Hold, off: Vec3, hand: &HandPose, side: usize, head: &Head) -> Closeness {
    let [wide, tall] = std::array::from_fn(|axis| prop.metres()[axis] * hold.size[axis]);
    let palm = Vec3::from_array(hand.palm_at) * head.span;
    let closer = head.eyes.z / (head.eyes.z - palm.z);
    let top = tall / 2.0;
    let (goal, half, lowest, reach) = match prop {
        Prop::Phone => (ear(side), 0.0, -top, CALLS),
        Prop::Mug | Prop::Can => (MOUTH, wide / 2.0, -top, BY_THE_MOUTH),
        Prop::Bottle => (MOUTH, 0.0, top, BY_THE_MOUTH),
        _ => return Closeness { near: 0.0, gap: Vec2::ZERO, tip: 0.0 },
    };
    let goal = head.feature(goal);
    let seen = (goal.truncate() / goal.z * head.eyes.z - head.eyes.truncate()) * Vec2::new(1.0, -1.0) / closer;
    let up = Vec3::from_array(hold.up).truncate();
    let away = seen - (palm.truncate() / closer + off.truncate());
    let [aside, along] = [up.perp(), up].map(|way| away.dot(way.normalize_or_zero()));
    let shown = up.length();
    let met = Vec2::new(aside.clamp(-half, half), along.clamp(lowest * shown, top * shown));
    let missed = Vec2::new(aside, along) - met;
    let gap = -(up.perp() * missed.x + up * missed.y) / shown.max(f32::EPSILON) * closer;
    let far = Vec2::new(gap.length(), (palm.z - BEFORE_THE_FACE).max(0.0) / 2.0).length();
    let apart = if prop == Prop::Phone { 0.0 } else { smoothstep(gap.length(), SIPS[0], SIPS[1]) };
    let covered = if half > 0.0 { (top * shown - met.y) / wide } else { 0.0 };
    Closeness { near: 1.0 - smoothstep(far, reach[0], reach[1]), gap: gap * apart / head.span, tip: covered.clamp(TIPS_OVER[0], TIPS_OVER[1]) }
}

#[derive(Clone, Copy)]
struct Rest {
    thing: [Vec2; 2],
    palm: Option<Vec2>,
    unseen: u32,
}

#[derive(Clone, Copy)]
struct Belief {
    mean: f32,
    looks: f32,
}

impl Default for Belief {
    fn default() -> Self {
        Self { mean: DOUBTED, looks: 1.0 }
    }
}

impl Belief {
    fn learn(&mut self, sure: f32, kept: f32) {
        let looks = self.looks * kept;
        *self = Self { mean: (self.mean * looks + sure) / (looks + 1.0), looks: looks + 1.0 };
    }

    fn proves(&self, kind: Kind) -> bool {
        self.mean > proof(kind) && self.looks > 1.0 + LOOKS
    }
}

#[derive(Clone, Copy)]
struct Seat {
    palm: Vec2,
    spread: f32,
    thing: Finding,
}

#[derive(Default)]
struct Slot {
    rest: Option<Rest>,
    belief: Belief,
    votes: BTreeMap<Kind, f32>,
    plain: f32,
    shown: Option<Kind>,
    look: Option<Look>,
    last: Option<Finding>,
    first: Option<Seat>,
    seat: Option<Seat>,
    pinned: Option<Vec2>,
    carried: bool,
    stood: Option<Finding>,
    picture: Option<(Kind, Arc<Picture>)>,
    outline: Option<[Vec2; 2]>,
    grip: Option<Grip>,
    share: f32,
}

impl Slot {
    fn learn(&mut self, seen: Option<Finding>, found: &[Finding], kept: f32) {
        self.belief.learn(seen.map_or(0.0, |seen| seen.sure), kept);
        if self.shown.is_none() && self.belief.mean < DOUBTED {
            (self.belief, self.plain) = Default::default();
            self.votes.clear();
        }
        if let Some(seen) = seen {
            for other in found.iter().filter(|other| prop(other.kind).is_some() == prop(seen.kind).is_some() && other.overlap(&seen) > SAME) {
                *self.votes.entry(other.kind).or_default() += other.sure * usual(other.kind);
                self.plain = self.plain.max(other.sure);
            }
            self.votes.entry(seen.kind).or_default();
            let most = self.votes.values().copied().fold(0.0, f32::max);
            self.votes.values_mut().for_each(|votes| *votes *= (MOST_VOTES / most).min(1.0));
        }
        let own = self.shown.map_or(0.0, |kind| self.votes[&kind]);
        let best = self.votes.iter().max_by(|a, b| a.1.total_cmp(b.1)).map(|(&kind, &votes)| (kind, votes));
        let held = self.shown.filter(|_| self.belief.mean > VANISHES);
        let rival = best.filter(|&(kind, votes)| match held {
            Some(_) => votes > own * OUTVOTED,
            None => self.belief.proves(kind) && self.plain > PLAIN && !self.doubtful(kind),
        });
        self.shown = rival.map(|(kind, _)| kind).or(held);
        self.last = seen.or(self.last);
    }

    fn doubtful(&self, kind: Kind) -> bool {
        !self.carried && (self.stood.is_some() || prop(kind).is_none())
    }

    fn prop(&self) -> Option<Prop> {
        self.shown.and_then(prop)
    }

    fn grasp(&mut self, scene: &Scene, side: usize, found: &Finding, image: &Image) {
        let Some(prop) = self.prop() else { return };
        self.grip.take_if(|grip| grip.prop != prop);
        let (Some(lie), Some(turn)) = (scene.lie(side, found, prop, self.grip.as_ref()), scene.turns[side]) else {
            return;
        };
        let colour = scene.colour(side, &lie, image).filter(|_| self.grip.as_ref().is_none_or(|grip| lie.visible >= grip.clearest));
        let grip = self.grip.get_or_insert_with(|| Grip::new(prop, lie, turn, colour.unwrap_or(GREY)));
        grip.learn(lie, turn);
        if let Some(colour) = colour {
            grip.colour = grip.colour.lerp(colour, (1.0 / grip.looks).max(COLOUR_SETTLED));
            grip.looks += 1.0;
            grip.clearest = lie.visible;
        }
        let helper = scene.hands[1 - side].as_ref();
        grip.helper = grip.helper.take().filter(|_| helper.is_none_or(|other| !other.let_go(found)));
        if let Some(helper) = &mut grip.helper {
            helper.unseen += 1;
        }
        grip.helper.take_if(|helper| helper.unseen > FORGOTTEN);
        if let Some(other) = helper.filter(|other| other.touches(found)) {
            let own = scene.hands[side].as_ref().map_or(Vec2::ZERO, Palm::centre);
            let up = lie.up.truncate() * Vec2::new(1.0, -1.0);
            let apart = (other.centre() - own).dot(up.normalize_or_zero()) / other.pixels_per_metre / lie.size[1];
            let slide = slid(lie.slide - apart, lie.size[1]);
            grip.helper = Some(Helper { slide, palm: other.centre(), thing: *found, unseen: 0 });
        }
    }

    fn left_by(&mut self, palm: &Palm, found: &Finding) -> bool {
        let still = self.still(found, Some(palm.centre()), palm.pixels_per_metre);
        still.palm.is_some_and(|first| first.distance(palm.centre()) > LEFT_BEHIND * palm.pixels_per_metre)
    }

    fn still(&mut self, found: &Finding, palm: Option<Vec2>, pixels_per_metre: f32) -> Rest {
        let near = |rest: &Rest| found.moved(rest.thing) < RESTS * pixels_per_metre;
        let rest = self.rest.filter(near).unwrap_or(Rest {
            thing: [found.low, found.high],
            palm: None,
            unseen: 0,
        });
        let unseen = if palm.is_some() { 0 } else { rest.unseen + 1 };
        *self.rest.insert(Rest { unseen, palm: rest.palm.or(palm), ..rest })
    }

    fn moved_by(&self, palm: &Palm, found: &Finding) -> bool {
        self.rest.is_none_or(|rest| found.moved(rest.thing) > RESTS * palm.pixels_per_metre)
    }

    fn kept(&self) -> Option<Finding> {
        self.shown.and_then(|kind| self.last.map(|last| Finding { kind, ..last }))
    }

    fn sit(&mut self, palm: Option<&Palm>, seen: &Finding) {
        let Some(palm) = palm else {
            self.pinned = self.seat.map(|seat| seat.palm + seen.shifted_from(&seat.thing));
            return;
        };
        self.stood = self.stood.filter(|from| seen.carried_off(from) < RESTS * palm.pixels_per_metre);
        let seat = Seat { palm: palm.centre(), spread: palm.spread, thing: *seen };
        let first = *self.first.get_or_insert(seat);
        let went = seat.palm - first.palm;
        if went.length() > CARRIED * palm.pixels_per_metre {
            self.carried |= seen.shifted_from(&first.thing).distance(went) < STRAYS * went.length();
            self.first = Some(seat);
        }
        (self.seat, self.pinned) = (Some(seat), None);
    }

    fn helped_at(&self) -> Option<Vec2> {
        let helper = self.grip.as_ref()?.helper.as_ref()?;
        self.last.map(|thing| helper.palm + thing.shifted_from(&helper.thing))
    }

    fn patience(&self, palm: Option<&Palm>) -> f32 {
        match (palm, self.seat) {
            (None, _) => WORN_MEMORY,
            (Some(palm), Some(seat)) if (palm.spread - seat.spread).abs() < OPENED => HELD_MEMORY,
            _ => MEMORY,
        }
    }

    fn passed_on(self) -> Self {
        Self { rest: None, first: None, seat: None, pinned: None, grip: None, ..self }
    }

    fn pop(&mut self, dt: f32) -> Option<(Look, f32)> {
        let now = match (self.shown, self.prop()) {
            (_, Some(prop)) => (prop.worn() || self.grip.is_some()).then_some(Look::Prop(prop)),
            (Some(kind), None) => {
                self.picture.as_ref().filter(|(own, _)| *own == kind).map(|(_, picture)| Look::Picture(picture.clone()))
            }
            (None, None) => None,
        };
        let step = 1.0 - (-dt / MEMORY).exp();
        self.outline = self.last.map(|Finding { low, high, .. }| {
            self.outline.map_or([low, high], |[own_low, own_high]| [own_low.lerp(low, step), own_high.lerp(high, step)])
        });
        let up = f32::from(u8::from(now.is_some()));
        self.share += (up - self.share) * (1.0 - (-dt / POP).exp());
        self.look = now.or(self.look.take().filter(|_| self.share > GONE));
        self.look.clone().map(|look| (look, self.share))
    }
}

struct Stand {
    thing: Finding,
    looks: u32,
}

#[derive(Default)]
struct Things {
    standing: Vec<Stand>,
    held: [Slot; 2],
    laid: [Slot; 2],
    worn: [Slot; 3],
}

const WORN: [Prop; 3] = [Prop::Headphones, Prop::Glasses, Prop::Hat];

impl Things {
    fn stood(&self, found: &Finding) -> Option<&Stand> {
        self.standing.iter().filter(|stand| stand.thing.overlap(found) > STOOD).max_by_key(|stand| stand.looks)
    }

    fn hand_over(&mut self, both: &[Option<Finding>; 2], found: &[Finding]) {
        for side in 0..2 {
            let Some(seen) = both[side] else { continue };
            let one_kind = |slot: &Slot| slot.shown.is_some_and(|kind| alike(kind, seen.kind));
            let elsewhere = |slot: &Slot| {
                slot.last.is_some_and(|last| found.iter().any(|found| found.follows(&last) && !found.same_as(&seen)))
            };
            let empty = self.held[side].shown.is_none();
            let other = &mut self.held[1 - side];
            if both[1 - side].is_none() && one_kind(other) && (empty || other.last.is_some_and(|last| last.same_as(&seen))) {
                let other = std::mem::take(other);
                if empty {
                    self.held[side] = other.passed_on();
                }
            } else if let Some(laid) = self.laid.iter_mut().find(|laid| empty && one_kind(laid) && !elsewhere(laid)) {
                let last = laid.last.map(|last| last.same_as(&seen));
                if last == Some(false) {
                    self.held[side] = std::mem::take(laid).passed_on();
                }
            }
            let taken = self.laid.iter().position(|laid| laid.kept().is_some_and(|last| alike(last.kind, seen.kind) && last.same_as(&seen)));
            if taken == Some(1 - side) {
                self.laid.swap(0, 1);
            }
        }
    }

    fn learn(&mut self, Glance { image, scene, found, pictures }: &Glance, config: ObjectsConfig, dt: f32) {
        let kept = |memory: f32| (-dt / memory).exp();
        let both = scene.grasps(found, config);
        self.hand_over(&both, found);
        for side in 0..2 {
            let mut grasped = both[side];
            let passed_on = both[1 - side];
            let nearby = |slot: &Slot| {
                let last = slot.kept().filter(|last| prop(last.kind).is_some())?;
                let same = |found: &&Finding| {
                    found.follows(&last) && passed_on.is_none_or(|passed| !passed.same_as(found))
                };
                found.iter().filter(same).max_by(|a, b| a.sure.total_cmp(&b.sure)).copied()
            };
            let palm = scene.hands[side].as_ref();
            let laid = nearby(&self.laid[side]);
            if let (Some(seen), Some(laid), Some(palm)) = (grasped, laid, palm)
                && seen.overlap(&laid) > STILL_THERE
            {
                if self.laid[side].moved_by(palm, &laid) {
                    self.held[side] = std::mem::take(&mut self.laid[side]);
                } else {
                    grasped = None;
                }
            } else if let Some(seen) = grasped.or_else(|| nearby(&self.held[side])) {
                let stood = self.stood(&seen).filter(|stand| stand.looks >= STOOD_LOOKS).map(|stand| stand.thing);
                let held = &mut self.held[side];
                if held.last.is_none() {
                    held.stood = stood;
                }
                let alone = match (palm, held.grip.as_ref().map(|grip| grip.pixels_per_metre)) {
                    (Some(palm), _) => palm.let_go(&seen) || held.left_by(palm, &seen),
                    (None, Some(scale)) => held.still(&seen, None, scale).unseen > SETTLED && seen.whole(),
                    (None, None) => false,
                };
                grasped = (!alone).then_some(seen);
                if alone {
                    let left = std::mem::take(held);
                    self.standing.push(Stand { thing: seen, looks: STOOD_LOOKS });
                    if left.kept().is_some() {
                        let rest = Rest { thing: [seen.low, seen.high], palm: None, unseen: 0 };
                        self.laid[side] = Slot { last: Some(seen), rest: Some(rest), ..left };
                    }
                } else {
                    held.sit(palm, &seen);
                }
            }
            let slot = &mut self.held[side];
            slot.pinned = slot.pinned.filter(|_| grasped.is_some());
            slot.learn(grasped, found, kept(if grasped.is_some() { HELD_MEMORY } else { slot.patience(palm) }));
            if let Some(found) = grasped {
                slot.grasp(scene, side, &found, image);
            }
            slot.picture = pictures[side].clone().or(slot.picture.take());
            let still = nearby(&self.laid[side]);
            self.laid[side].learn(still, found, kept(if still.is_some() { HELD_MEMORY } else { MEMORY }));
        }
        for (slot, prop) in self.worn.iter_mut().zip(WORN).filter(|_| config.props && scene.head.is_some()) {
            let on = found.iter().filter(|found| self::prop(found.kind) == Some(prop) && scene.wears(prop, found));
            let best = on.max_by(|a, b| a.sure.total_cmp(&b.sure)).copied();
            let memory = if best.is_some() || !scene.hand_at_head() { WORN_MEMORY } else { MEMORY };
            slot.learn(best, best.as_slice(), kept(memory));
        }
        let touched = |found: &Finding| scene.hands.iter().flatten().any(|palm| palm.touches(found));
        let stands = found.iter().filter_map(|found| {
            let free = !touched(found);
            let (thing, looks) = self.stood(found).map_or((*found, 0), |stand| (stand.thing, stand.looks));
            (free || looks > 0).then_some(Stand { thing, looks: looks + u32::from(free) })
        });
        self.standing = stands.collect();
    }

    fn undecided(&self) -> bool {
        self.held.iter().any(|slot| slot.shown.is_none() && slot.belief.looks > 1.0)
    }

    fn scene(&self, hands: &[Option<Hand>; 2], poses: &[Option<HandPose>; 2], head: Option<Head>, focal: f32) -> Scene {
        let palm = |hand: &Hand| {
            let across = (hand.solid[5] - hand.solid[17]).normalize_or(Vec3::NEG_Y) * Vec3::new(1.0, -1.0, -1.0);
            let facing = across.cross((hand.solid[9] - hand.solid[0]) * Vec3::new(1.0, -1.0, -1.0)).normalize_or(Vec3::Z);
            let middle = PALM.map(|k| hand.solid[k]).iter().sum::<Vec3>() / PALM.len() as f32;
            let spread = TIPS.map(|k| hand.solid[k].distance(middle)).iter().sum::<f32>() / TIPS.len() as f32;
            Palm { flat: hand.flat, across, facing, spread, pixels_per_metre: focal / hand.depth }
        };
        Scene {
            hands: hands.each_ref().map(|hand| hand.as_ref().filter(|hand| hand.fresh).map(palm)),
            turns: std::array::from_fn(|side| {
                let there = |pose: &&HandPose| pose.share > PRESENT || hands[side].as_ref().is_some_and(|hand| hand.fresh);
                poses[side].as_ref().filter(there).map(turn)
            }),
            kept: self.held.each_ref().map(Slot::kept),
            laid: self.laid.each_ref().map(Slot::kept),
            head,
            focal,
        }
    }

    fn shown(&mut self, hands: &[Option<HandPose>; 2], head: Option<&Head>, focal: f32, dt: f32) -> Vec<Thing> {
        let mut things = Vec::new();
        for (side, (slot, hand)) in self.held.iter_mut().zip(hands).enumerate() {
            if let (Some((look, share)), Some(hand)) = (slot.pop(dt), hand) {
                let seen = slot.pinned.is_none();
                let hold = slot.grip.as_mut().map_or_else(Hold::default, |grip| {
                    grip.turned_with(hand, seen);
                    grip.follow(hand, side, head, dt)
                });
                let tint = slot.grip.as_ref().map(|grip| grip.tint.to_array());
                things.push(Thing { look, spot: Spot::Hand { side, hold }, share: share.min(smoothstep(hand.share, 0.0, PRESENT)), tint });
            }
        }
        for slot in &mut self.laid {
            if let (Some((_, share)), Some([low, high]), Some(head)) = (slot.pop(dt), slot.outline, head)
                && let Some(Grip { pixels_per_metre: scale, size, prop, shown, tint, .. }) = slot.grip
            {
                let middle = whole(low.y, high.y, CENTRE.y as f32 * 2.0, size[1] * scale);
                let depth = focal / scale;
                let aside = (Vec2::new((low.x + high.x) / 2.0, middle) - CENTRE.as_vec2()) / scale - head.eyes.truncate();
                let at = Vec3::new(aside.x, -aside.y, head.eyes.z - depth) / head.span;
                things.push(Thing { look: Look::Prop(prop), spot: Spot::Space { at: at.to_array(), size: shown.size }, share, tint: Some(tint.to_array()) });
            }
        }
        for slot in &mut self.worn {
            if let Some((look, share)) = slot.pop(dt) {
                things.push(Thing { look, spot: Spot::Head, share, tint: None });
            }
        }
        things
    }
}

pub struct Lookout {
    finder: Finder,
    scissors: Option<Scissors>,
    config: ObjectsConfig,
    focal: f32,
    since_cut: f32,
}

impl Lookout {
    pub fn new(folder: &Path, config: ObjectsConfig, focal: f32) -> Result<Self> {
        let engine = Engine::new(folder);
        let mut finder = Finder {
            net: engine.open_sized(
                WEIGHTS,
                &["logits", "pred_boxes"],
                &[("batch_size", 1), ("height", SIDE), ("width", SIDE)],
            )?,
            pixels: vec![0; SIDE * SIDE * 3],
            tones: vec![0.0; SIDE * SIDE * 3],
        };
        let blank = Image { wide: SIDE, high: SIDE, pixels: vec![0; SIDE * SIDE * 3] };
        finder.see(&blank, [Vec2::ZERO, Vec2::splat(SIDE as f32)])?;
        Ok(Self {
            finder,
            scissors: config.camera_cutouts.then(|| Scissors::new(&engine)).transpose()?,
            config,
            focal,
            since_cut: PICTURE_PERIOD,
        })
    }

    fn look(&mut self, image: Arc<Image>, scene: Scene) -> Result<Glance> {
        let found = match scene.worth_a_look() {
            Some(area) => self.finder.see(&image, area)?,
            None => Vec::new(),
        };
        let mut pictures = [None, None];
        self.since_cut += PERIOD;
        if let Some(scissors) = self.scissors.as_mut().filter(|_| self.since_cut >= PICTURE_PERIOD) {
            let grasps = scene.grasps(&found, self.config);
            for (side, (picture, held)) in pictures.iter_mut().zip(grasps).enumerate() {
                let held = held.filter(|found| prop(found.kind).is_none() && found.whole());
                if let (Some(held), Some(palm)) = (held, &scene.hands[side]) {
                    *picture = scissors.cut(&image, &held, palm)?.map(|picture| (held.kind, Arc::new(picture)));
                    self.since_cut = 0.0;
                }
            }
        }
        Ok(Glance { image, scene, found, pictures })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    Live,
    Rehearsal,
}

pub struct Objects {
    pace: Pace,
    lookout: Worker<(Arc<Image>, Scene), Glance>,
    things: Things,
    config: ObjectsConfig,
    focal: f32,
    since_asked: f32,
    since_heard: f32,
    took: f32,
}

impl Objects {
    pub fn new(mut lookout: Lookout, pace: Pace) -> Self {
        Self {
            pace,
            config: lookout.config,
            focal: lookout.focal,
            lookout: Worker::new(move |(image, scene): (Arc<Image>, Scene), _| lookout.look(image, scene)),
            things: Things::default(),
            since_asked: PERIOD,
            since_heard: 0.0,
            took: 0.0,
        }
    }

    pub fn holds(&self, side: usize) -> Option<Vec2> {
        let [own, other] = [side, 1 - side].map(|side| &self.things.held[side]);
        own.pinned.filter(|_| own.shown.is_some()).or_else(|| other.helped_at())
    }

    pub fn wants_turn(&mut self) -> Result<bool> {
        self.listen()?;
        Ok(self.lookout.busy() || self.due())
    }

    fn listen(&mut self) -> Result<()> {
        let news = match self.pace {
            _ if !self.lookout.busy() => None,
            Pace::Live => self.lookout.ready().unwrap_or_else(|err| {
                tracing::warn!("the object detector missed a frame: {err:#}");
                None
            }),
            Pace::Rehearsal => Some(self.lookout.finish()?),
        };
        if let Some(glance) = news {
            self.things.learn(&glance, self.config, self.since_heard);
            (self.since_heard, self.took) = (0.0, self.since_asked);
        }
        Ok(())
    }

    fn due(&self) -> bool {
        let period = if self.things.undecided() { CURIOUS } else { PERIOD };
        self.since_asked >= period.max(self.took * BREATHER)
    }

    pub fn follow(
        &mut self,
        image: &Arc<Image>,
        seen: &[Option<Hand>; 2],
        head: Option<Head>,
        poses: &[Option<HandPose>; 2],
        dt: f32,
        turn: bool,
    ) -> Result<Vec<Thing>> {
        (self.since_asked, self.since_heard) = (self.since_asked + dt, self.since_heard + dt);
        self.listen()?;
        if turn && !self.lookout.busy() && self.due() {
            self.lookout.start((image.clone(), self.things.scene(seen, poses, head, self.focal)));
            self.since_asked = 0.0;
        }
        Ok(self.things.shown(poses, head.as_ref(), self.focal, dt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOCAL: f32 = 900.0;
    const EYES: Vec3 = Vec3::new(0.0, 0.0, 0.6);
    const HEAD: Head = Head { eyes: EYES, turn: Mat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0)), span: 0.063 };
    const MUG: Kind = 11;
    const BOTTLE: Kind = 9;
    const CAN: Kind = 65;
    const PHONE: Kind = 62;
    const BANANA: Kind = 113;
    const HEADPHONES: Kind = 126;
    const GLASSES: Kind = 8;
    const PROPS: ObjectsConfig = ObjectsConfig { props: true, camera_cutouts: false };

    fn palm(at: Vec2, depth: f32) -> Palm {
        let pixels_per_metre = FOCAL / depth;
        let flat = std::array::from_fn(|k| {
            let (finger, along) = ((k + 3) / 4, (k + 3) % 4);
            at + Vec2::new(finger as f32 * 0.02 - 0.05, 0.03 - along as f32 * 0.02) * pixels_per_metre
        });
        Palm { flat, across: Vec3::Y, facing: Vec3::Z, spread: 0.06, pixels_per_metre }
    }

    fn found(kind: Kind, at: Vec2, metres: [f32; 2], depth: f32) -> Finding {
        let half = Vec2::from_array(metres) * FOCAL / depth / 2.0;
        Finding { kind, sure: 0.8, low: at - half, high: at + half }
    }

    fn glance(palm: Option<Palm>, found: &[Finding]) -> Glance {
        let turns = [None, palm.as_ref().map(|_| Mat3::IDENTITY)];
        let scene = Scene { hands: [None, palm], turns, kept: [None; 2], laid: [None; 2], head: Some(HEAD), focal: FOCAL };
        let image = Arc::new(Image { wide: 1280, high: 720, pixels: vec![90; 1280 * 720 * 3] });
        Glance { image, scene, found: found.to_vec(), pictures: [None, None] }
    }

    fn show(things: &mut Things, glance: &Glance, times: usize) -> Vec<Thing> {
        let hand = HandPose {
            share: 1.0,
            palm_at: [0.0; 3],
            joints: [[0.0; 3]; JOINTS],
            elbow: [0.0; 3],
            touch: 0.0,
        };
        (0..times).for_each(|_| things.learn(glance, PROPS, PERIOD));
        things.shown(&[None, Some(hand)], Some(&HEAD), FOCAL, 1.0)
    }

    fn spots(things: &[Thing]) -> Vec<(Look, &'static str)> {
        let name = |thing: &Thing| match thing.spot {
            Spot::Hand { .. } => "hand",
            Spot::Head => "head",
            Spot::Space { .. } => "space",
        };
        things.iter().map(|thing| (thing.look.clone(), name(thing))).collect()
    }

    #[test]
    fn the_detector_waits_for_its_turn_and_then_gives_way() {
        let nothing = |(image, scene): (Arc<Image>, Scene), _: &dyn Fn(Glance)| {
            Ok(Glance { image, scene, found: Vec::new(), pictures: [None, None] })
        };
        let mut objects = Objects {
            pace: Pace::Live,
            lookout: Worker::new(nothing),
            things: Things::default(),
            config: PROPS,
            focal: FOCAL,
            since_asked: 0.0,
            since_heard: 0.0,
            took: 0.0,
        };
        let blank = Arc::new(Image { wide: 1, high: 1, pixels: vec![0; 3] });
        let follow = |objects: &mut Objects, dt: f32, turn: bool| {
            objects.follow(&blank, &[None, None], None, &[None, None], dt, turn).unwrap();
        };
        follow(&mut objects, PERIOD / 2.0, true);
        assert!(!objects.wants_turn().unwrap());
        follow(&mut objects, PERIOD / 2.0, false);
        assert!(!objects.lookout.busy() && objects.wants_turn().unwrap());
        follow(&mut objects, 0.0, true);
        assert_eq!(objects.since_asked, 0.0);
        while objects.wants_turn().unwrap() {}
        assert!(!objects.lookout.busy());
    }

    #[test]
    fn a_mug_in_the_hand_appears_soon_and_does_not_flicker() {
        let at = Vec2::new(300.0, 400.0);
        let (held, missed) = (
            glance(Some(palm(at, 0.5)), &[found(MUG, at, [0.08, 0.09], 0.5)]),
            glance(Some(palm(at, 0.5)), &[]),
        );
        let mut things = Things::default();
        assert!(show(&mut things, &held, 1).is_empty(), "one glimpse is not enough");
        let mug = vec![(Look::Prop(Prop::Mug), "hand")];
        assert_eq!(spots(&show(&mut things, &held, 3)), mug);
        assert_eq!(spots(&show(&mut things, &missed, 2)), mug, "two missed glances keep it");
        assert!(show(&mut things, &missed, 9).is_empty(), "it leaves once it is gone");
    }

    #[test]
    fn a_bottle_taken_for_a_can_or_a_mug_now_and_then_stays_one_bottle() {
        let at = Vec2::new(300.0, 400.0);
        let seen = |kind: Kind, sure: f32| Finding { kind, sure, ..found(BOTTLE, at, [0.07, 0.17], 0.5) };
        let mut things = Things::default();
        for looks in [[(BOTTLE, 0.8), (CAN, 0.3)], [(CAN, 0.6), (BOTTLE, 0.4)], [(MUG, 0.7), (CAN, 0.5)], [(BOTTLE, 0.7), (MUG, 0.2)]].repeat(4) {
            show(&mut things, &glance(Some(palm(at, 0.5)), &looks.map(|(kind, sure)| seen(kind, sure))), 1);
            assert!(things.held[1].shown.is_none_or(|kind| kind == BOTTLE), "{:?}", things.held[1].shown);
        }
        assert_eq!(things.held[1].shown, Some(BOTTLE));
    }

    #[test]
    fn a_hand_that_only_now_and_then_looks_like_a_phone_holds_nothing() {
        let at = Vec2::new(300.0, 400.0);
        let phone = Finding { sure: 0.5, ..found(PHONE, at, [0.07, 0.09], 0.5) };
        let mut things = Things::default();
        for looks in [&[phone][..], &[phone], &[]].repeat(8) {
            assert!(show(&mut things, &glance(Some(palm(at, 0.5)), looks), 1).is_empty());
        }
    }

    #[test]
    fn a_thing_that_stood_there_before_the_hand_came_is_held_once_it_is_moved() {
        let at = Vec2::new(600.0, 400.0);
        let mug = |up: f32| [found(MUG, at - Vec2::Y * up, [0.08, 0.09], 0.5)];
        let reached = |up: f32| glance(Some(palm(at - Vec2::Y * up, 0.5)), &mug(up));
        let mut things = Things::default();
        show(&mut things, &glance(None, &mug(0.0)), 1);
        assert_eq!(spots(&show(&mut things, &reached(0.0), 5)), [(Look::Prop(Prop::Mug), "hand")], "a hand seen late");
        let mut things = Things::default();
        show(&mut things, &glance(None, &mug(0.0)), STOOD_LOOKS as usize + 1);
        assert!(show(&mut things, &reached(0.0), 10).is_empty(), "a hand before a shelf");
        let lifted = RESTS * 1.5 * FOCAL / 0.5;
        assert_eq!(spots(&show(&mut things, &reached(lifted), 3)), [(Look::Prop(Prop::Mug), "hand")]);
    }

    #[test]
    fn a_cup_stays_under_the_chin_and_tips_over_as_it_covers_the_mouth() {
        let mouth = HEAD.feature(MOUTH);
        let [_, tall] = Prop::Mug.metres();
        let hold = |below: f32| {
            let hand = HandPose {
                share: 1.0,
                palm_at: ((mouth - EYES) * Vec3::new(1.0, -1.0, -1.0) / HEAD.span).to_array(),
                joints: [[0.0; 3]; JOINTS],
                elbow: [0.0; 3],
                touch: 0.0,
            };
            at_the_face(Prop::Mug, &Hold::default(), Vec3::NEG_Y * (tall / 2.0 + below), &hand, 1, &HEAD)
        };
        let sip = hold(0.01);
        assert!(sip.near == 1.0 && sip.gap == Vec2::ZERO && sip.tip < 0.3, "{} {}", sip.near, sip.gap);
        let below = hold(0.06);
        assert!(below.near > 0.9 && (below.gap.y * HEAD.span + 0.06).abs() < 0.015, "{} {}", below.near, below.gap);
        let drained = hold(-0.07);
        assert!(drained.near == 1.0 && drained.gap == Vec2::ZERO && drained.tip > 0.7, "{} {} {}", drained.near, drained.gap, drained.tip);
        assert_eq!(hold(0.2).near, 0.0);
    }

    #[test]
    fn dark_eye_sockets_are_not_glasses() {
        let eyes = CENTRE.as_vec2();
        let on = |sure: f32| glance(None, &[Finding { sure, ..found(GLASSES, eyes, [0.14, 0.05], EYES.z) }]);
        assert!(show(&mut Things::default(), &on(0.45), 30).is_empty());
        assert_eq!(spots(&show(&mut Things::default(), &on(0.93), 5)), [(Look::Prop(Prop::Glasses), "head")]);
    }

    #[test]
    fn things_behind_the_hand_or_out_of_it_are_not_held() {
        let at = Vec2::new(300.0, 400.0);
        let far = Vec2::new(900.0, 400.0);
        for shelf in [found(BOTTLE, at, [0.065, 0.22], 2.5), found(BOTTLE, far, [0.065, 0.22], 0.5)] {
            let mut things = Things::default();
            assert!(show(&mut things, &glance(Some(palm(at, 0.4)), &[shelf]), 20).is_empty());
        }
    }

    #[test]
    fn a_thing_put_down_stays_where_it_was_left_until_taken_again() {
        let (at, desk) = (Vec2::new(300.0, 400.0), Vec2::new(300.0, 420.0));
        let mut things = Things::default();
        show(&mut things, &glance(Some(palm(at, 0.5)), &[found(MUG, at, [0.08, 0.09], 0.5)]), 5);
        let left = glance(Some(palm(Vec2::new(900.0, 300.0), 0.5)), &[found(MUG, desk, [0.08, 0.09], 0.5)]);
        let shown = show(&mut things, &left, 10);
        assert_eq!(spots(&shown), [(Look::Prop(Prop::Mug), "space")]);
        let Spot::Space { at: [x, y, _], .. } = shown[0].spot else { unreachable!() };
        assert!(x < 0.0 && y < 0.0, "left and below the eyes: {x} {y}");
        let mut look = |hand: Vec2, mug: Vec2| {
            spots(&show(&mut things, &glance(Some(palm(hand, 0.5)), &[found(MUG, mug, [0.08, 0.09], 0.5)]), 5))
        };
        assert_eq!(look(desk, desk), [(Look::Prop(Prop::Mug), "space")], "a hand passing by takes nothing");
        assert_eq!(look(desk - Vec2::Y * 90.0, desk), [(Look::Prop(Prop::Mug), "space")]);
        let lifted = desk - Vec2::Y * 90.0;
        assert_eq!(look(lifted, lifted), [(Look::Prop(Prop::Mug), "hand")]);
    }

    #[test]
    fn a_thing_an_unseen_hand_takes_out_of_the_picture_is_not_put_down() {
        let at = |step: usize| Vec2::new(300.0 + 40.0 * step as f32, 400.0 + 22.0 * step as f32);
        let mut things = Things::default();
        let bottle = |step: usize| [found(BOTTLE, at(step), [0.07, 0.2], 0.5)];
        show(&mut things, &glance(Some(palm(at(0), 0.5)), &bottle(0)), 5);
        for step in 1..6 {
            let shown = show(&mut things, &glance(None, &bottle(step)), 1);
            assert_eq!(spots(&shown), [(Look::Prop(Prop::Bottle), "hand")]);
        }
        let shown = show(&mut things, &glance(None, &bottle(5)), SETTLED as usize + 1);
        assert_eq!(spots(&shown), [(Look::Prop(Prop::Bottle), "space")]);
    }

    #[test]
    fn a_bottle_of_which_only_the_cap_is_left_to_see_keeps_its_place_in_the_hand() {
        let at = Vec2::new(300.0, 500.0);
        let mut things = Things::default();
        let mut slide = |hand: Vec2, seen: Finding| {
            let shown = show(&mut things, &glance(Some(palm(hand, 0.5)), &[seen]), 5);
            let Spot::Hand { hold, .. } = shown[0].spot else { unreachable!() };
            hold.slide
        };
        let held = slide(at, found(BOTTLE, at, [0.07, 0.22], 0.5));
        let cap = slide(at + Vec2::Y * 100.0, found(BOTTLE, at, [0.04, 0.06], 0.5));
        assert!((cap - held).abs() < 0.05, "{held} {cap}");
    }

    #[test]
    fn a_phone_at_the_ear_leans_the_way_from_the_mouth_to_the_ear() {
        for (side, lean) in [(0, 0.2f32), (1, -0.2)] {
            let ear = HEAD.feature(ear(side));
            let at = CENTRE.as_vec2() + ear.truncate() * FOCAL / ear.z + Vec2::Y * 40.0;
            let [wide, tall] = Prop::Phone.metres();
            let leaning = [wide * lean.cos() + tall * lean.abs().sin(), tall * lean.cos() + wide * lean.abs().sin()];
            let phone = found(62, at, leaning, 0.6);
            let mut hands = [None, None];
            hands[side] = Some(Palm { across: Vec3::Z, ..palm(at, 0.6) });
            let scene = Scene { hands, turns: [Some(Mat3::IDENTITY); 2], ..glance(None, &[]).scene };
            let up = scene.lie(side, &phone, Prop::Phone, None).expect("the hand is there").up;
            assert!((up.x.atan2(up.y) - lean).abs() < 0.1, "{side}: {up}");
        }
    }

    #[test]
    fn a_thing_the_hand_leaves_behind_is_put_down() {
        let at = Vec2::new(300.0, 400.0);
        let mut things = Things::default();
        let mug = [found(MUG, at, [0.08, 0.09], 0.5)];
        show(&mut things, &glance(Some(palm(at, 0.5)), &mug), 5);
        let still_touching = at - Vec2::Y * LEFT_BEHIND * 1.1 * FOCAL / 0.5;
        assert!(palm(still_touching, 0.5).touches(&mug[0]));
        let shown = show(&mut things, &glance(Some(palm(still_touching, 0.5)), &mug), 1);
        assert_eq!(spots(&shown), [(Look::Prop(Prop::Mug), "space")]);
    }

    #[test]
    fn a_thing_passed_to_the_other_hand_is_shown_once() {
        let [at, away] = [300.0, 900.0].map(|x| Vec2::new(x, 400.0));
        let mug = found(MUG, at, [0.08, 0.09], 0.5);
        let mut passed = glance(Some(palm(away, 0.5)), &[mug]);
        passed.scene.hands[0] = Some(palm(at, 0.5));
        let mut things = Things::default();
        show(&mut things, &glance(Some(palm(at, 0.5)), &[mug]), 5);
        show(&mut things, &passed, 10);
        assert_eq!(things.laid.iter().filter(|slot| slot.shown.is_some()).count(), 0);
        assert_eq!(things.held.each_ref().map(Slot::prop), [Some(Prop::Mug), None]);
    }

    #[test]
    fn a_thing_changing_hands_or_boxed_twice_is_one_thing() {
        let [at, other] = [600.0, 640.0].map(|x| Vec2::new(x, 400.0));
        let boxes = [found(MUG, at, [0.08, 0.09], 0.5), found(MUG, other, [0.1, 0.09], 0.5)];
        let mut things = Things::default();
        show(&mut things, &glance(Some(palm(other, 0.5)), &boxes[1..]), 5);
        let mut passed = glance(Some(palm(other, 0.5)), &boxes);
        passed.scene.hands[0] = Some(palm(at, 0.5));
        passed.scene.kept = things.held.each_ref().map(Slot::kept);
        show(&mut things, &passed, 5);
        assert_eq!(things.held.each_ref().map(Slot::prop), [None, Some(Prop::Mug)], "two boxes of one mug");
        passed.scene.hands[1] = None;
        passed.scene.kept = things.held.each_ref().map(Slot::kept);
        show(&mut things, &passed, 1);
        assert_eq!(things.held.each_ref().map(Slot::prop), [Some(Prop::Mug), None], "the mug moves to the other hand at once");
    }

    #[test]
    fn a_second_hand_on_a_bottle_holds_the_same_bottle() {
        let low = Vec2::new(600.0, 420.0);
        let high = low - Vec2::Y * 0.1 * FOCAL / 0.5;
        let bottle = found(BOTTLE, (low + high) / 2.0, [0.065, 0.22], 0.5);
        let mut both = glance(Some(palm(low, 0.5)), &[bottle]);
        let mut things = Things::default();
        show(&mut things, &both, 5);
        both.scene.hands[0] = Some(palm(high, 0.5));
        both.scene.kept = things.held.each_ref().map(Slot::kept);
        let shown = show(&mut things, &both, 5);
        assert_eq!(spots(&shown), [(Look::Prop(Prop::Bottle), "hand")]);
        let Spot::Hand { side: 1, hold } = shown[0].spot else { panic!("the first hand keeps it") };
        assert!(hold.helped > 0.9 && hold.slide > 0.1 && hold.helper_slide < -0.1, "{hold:?}");
        both.scene.hands[0] = None;
        both.found = vec![found(BOTTLE, (low + high) / 2.0 + Vec2::X * 40.0, [0.065, 0.22], 0.5)];
        show(&mut things, &both, 1);
        let helping = things.held[1].helped_at().expect("a hidden helper still helps");
        assert!(helping.distance(palm(high, 0.5).centre() + Vec2::X * 40.0) < 1.0, "{helping}");
        show(&mut things, &both, FORGOTTEN as usize);
        assert!(things.held[1].helped_at().is_none(), "but not for ever");
    }

    #[test]
    fn a_thing_does_not_turn_with_a_hand_that_is_not_seen() {
        let bottle = found(BOTTLE, Vec2::new(600.0, 400.0), [0.065, 0.22], 0.5);
        let mut things = Things::default();
        show(&mut things, &glance(Some(palm(bottle.centre(), 0.5)), &[bottle]), 5);
        let mut tilt = |seen: Option<Palm>, turned: f32| {
            things.learn(&glance(seen, &[bottle]), PROPS, PERIOD);
            let joints = std::array::from_fn(|k| Vec3::new(k as f32 * 0.1, (k % 4) as f32 * 0.3, 0.0));
            let joints = joints.map(|joint| (Mat3::from_rotation_z(turned) * joint).to_array());
            let hand = HandPose { share: 1.0, palm_at: [0.0; 3], joints, elbow: [0.0; 3], touch: 0.0 };
            let shown = (0..30).map(|_| things.shown(&[None, Some(hand.clone())], Some(&HEAD), FOCAL, 1.0 / 30.0)).last();
            let Spot::Hand { hold, .. } = shown.expect("it is held")[0].spot else { unreachable!() };
            hold.up[0].atan2(hold.up[1])
        };
        tilt(None, 0.0);
        let before = tilt(None, 0.0);
        let after = tilt(None, 1.2);
        assert!((after - before).abs() < 0.05, "{before} {after}");
    }

    #[test]
    fn a_thing_cut_by_the_edge_of_the_picture_is_not_whole() {
        let across = |at: Vec2| found(BANANA, at, [0.1, 0.1], 0.5);
        assert!(across(CENTRE.as_vec2()).whole());
        assert!(!across(Vec2::new(CENTRE.x as f32, 0.0)).whole());
        assert!(!across(Vec2::new(CENTRE.x as f32 * 2.0, CENTRE.y as f32)).whole());
    }

    #[test]
    fn a_thing_takes_the_colour_of_the_real_one() {
        let at = Vec2::new(600.0, 400.0);
        let mut seen = glance(Some(palm(at, 0.5)), &[found(BOTTLE, at, [0.065, 0.22], 0.5)]);
        seen.image = Arc::new(Image { wide: 1280, high: 720, pixels: [30, 200, 60].repeat(1280 * 720) });
        let shown = show(&mut Things::default(), &seen, 5);
        let [red, green, blue] = shown[0].tint.expect("a bottle has a colour");
        assert!(green > 0.7 && red < 0.2 && blue < 0.3);
    }

    #[test]
    fn the_hand_before_a_thing_does_not_lend_it_its_colour() {
        let at = Vec2::new(600.0, 400.0);
        let hand = palm(at, 0.5);
        let mut seen = glance(Some(hand.clone()), &[found(BOTTLE, at, [0.065, 0.22], 0.5)]);
        let skin = FINGER * FOCAL / 0.5;
        let pixels = (0..1280 * 720).flat_map(|k| {
            let spot = Vec2::new((k % 1280) as f32, (k / 1280) as f32);
            if hand.beside(spot) < skin { [220, 150, 120] } else { [30, 200, 60] }
        });
        seen.image = Arc::new(Image { wide: 1280, high: 720, pixels: pixels.collect() });
        let [red, green, _] = show(&mut Things::default(), &seen, 5)[0].tint.expect("a bottle has a colour");
        assert!(green > 0.7 && red < 0.2, "{red} {green}");
    }

    #[test]
    fn a_thing_sliding_out_of_the_picture_keeps_its_colour() {
        let at = Vec2::new(600.0, 400.0);
        let painted = |colour: [u8; 3], thing: Finding| Glance {
            image: Arc::new(Image { wide: 1280, high: 720, pixels: colour.repeat(1280 * 720) }),
            ..glance(Some(palm(thing.centre(), 0.5)), &[thing])
        };
        let mut things = Things::default();
        show(&mut things, &painted([30, 200, 60], found(BOTTLE, at, [0.065, 0.22], 0.5)), 5);
        let sliver = Finding { high: Vec2::new(at.x + 60.0, 720.0), ..found(BOTTLE, Vec2::new(at.x, 740.0), [0.065, 0.1], 0.5) };
        let shown = show(&mut things, &painted([200, 30, 30], sliver), 10);
        let [red, green, _] = shown[0].tint.expect("a bottle has a colour");
        assert!(green > 0.7 && red < 0.2, "{red} {green}");
    }

    #[test]
    fn a_resting_thing_does_not_jump_with_every_look() {
        let at = Vec2::new(300.0, 400.0);
        let mut things = Things::default();
        show(&mut things, &glance(Some(palm(at, 0.5)), &[found(MUG, at, [0.08, 0.09], 0.5)]), 5);
        let resting = |metres: f32| glance(None, &[found(MUG, at, [metres, metres], 0.5)]);
        show(&mut things, &resting(0.09), SETTLED as usize + 1);
        let mut place = |metres: f32| {
            things.learn(&resting(metres), PROPS, PERIOD);
            let shown = things.shown(&[None, None], Some(&HEAD), FOCAL, 1.0 / 30.0);
            let Spot::Space { at: spot, .. } = shown[0].spot else { unreachable!() };
            Vec3::from_array(spot)
        };
        let (before, after) = (place(0.09), place(0.1));
        let jump = Vec3::from_array([0.0, 0.0, 0.05 / 0.063]);
        assert!(before.distance(after) < jump.length() / 5.0, "{before} {after}");
    }

    #[test]
    fn an_old_picture_never_stands_in_for_a_new_thing() {
        let picture = Picture { side: 1, rgba: vec![0; 4], metres: 0.1, from_palm: [0.0; 2] };
        let [banana, apple] = [BANANA, BANANA + 1];
        let mut slot = Slot { shown: Some(banana), picture: Some((banana, Arc::new(picture))), ..Slot::default() };
        assert!(slot.pop(1.0).is_some());
        slot.shown = Some(apple);
        assert_eq!((0..5).filter_map(|_| slot.pop(1.0)).count(), 0);
    }

    #[test]
    fn headphones_are_worn_on_the_ears_but_not_around_the_neck() {
        let eyes = CENTRE.as_vec2();
        let below = |metres: f32| eyes + Vec2::Y * metres * FOCAL / EYES.z;
        let mut things = Things::default();
        let on = glance(None, &[found(HEADPHONES, below(-0.01), [0.2, 0.18], EYES.z)]);
        assert_eq!(spots(&show(&mut things, &on, 5)), [(Look::Prop(Prop::Headphones), "head")]);
        let turned_away = glance(None, &[]);
        assert_eq!(show(&mut things, &turned_away, 8).len(), 1, "only a hand takes headphones off");
        assert!(show(&mut things, &glance(Some(palm(eyes, EYES.z)), &[]), 9).is_empty());
        let neck = glance(None, &[found(HEADPHONES, below(0.2), [0.2, 0.18], EYES.z)]);
        assert!(show(&mut Things::default(), &neck, 20).is_empty());
    }

    #[test]
    fn the_cutter_is_told_to_leave_the_fingers_out() {
        let at = Vec2::new(300.0, 400.0);
        let palm = palm(at, 0.5);
        let held = found(BANANA, at, [0.18, 0.1], 0.5);
        let hints = hints(&held, &palm);
        assert!(hints.iter().any(|&(_, wanted)| wanted));
        for joint in palm.flat.iter().filter(|joint| held.holds(**joint, 0.0)) {
            assert!(hints.contains(&(*joint, false)));
        }
    }

    #[test]
    fn camera_pixels_are_only_wanted_when_allowed_and_never_of_people() {
        let at = Vec2::new(300.0, 400.0);
        let person = 1;
        let seen = glance(
            Some(palm(at, 0.5)),
            &[found(person, at, [0.2, 0.3], 0.5), found(BANANA, at, [0.18, 0.06], 0.5)],
        );
        let allowed = ObjectsConfig { camera_cutouts: true, ..PROPS };
        assert!(!ObjectsConfig::default().camera_cutouts);
        assert!(seen.scene.held(1, &seen.found, PROPS).is_none());
        assert_eq!(seen.scene.held(1, &seen.found, allowed).map(|found| found.kind), Some(BANANA));
    }
}
