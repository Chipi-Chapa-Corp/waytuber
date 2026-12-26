use super::{
    body::Aim,
    face::CENTRE,
    net::{Crop, Engine, Image, Net},
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use glam::{Vec2, Vec3};
use ort::value::TensorRef;

pub const JOINTS: usize = 21;
const KNUCKLE: usize = 9;
pub const PALM: [usize; 4] = [0, 5, KNUCKLE, 17];
const FOUND: usize = JOINTS * 5 + 3;
const SIDE: usize = 320;
const WIDE: usize = 640;
const HIGH: usize = 384;
const BAR: f32 = 12.0;
const SURE: f32 = 0.26;
const AT_HAND: f32 = 0.06;
const VISIBLE: usize = 9;
const APART: f32 = 0.5;
const ROOM: f32 = 0.8;
const NARROWEST: f32 = 32.0;
const BESIDE: f32 = 0.3;
const ALIKE: f32 = 1.6;
const WANDERS: f32 = 0.25;
const SOUND: f32 = 0.6;
const FRESH: f32 = 0.36;
const KEPT: f32 = 0.14;
const SAME: f32 = 0.25;
const ATOP: f32 = 0.18;
const FAMILIAR: f32 = 0.5;
const PATIENCE: usize = 3;
const UNSEEN: usize = 3;
const HOLD_FRAMES: usize = 10;
const GROWTH: f32 = 1.04;
const MAX_EXTENT: f32 = 460.0;
const FORESIGHT: f32 = 0.55;
const SPARE: f32 = 1.25;

#[derive(Clone, Serialize, Deserialize)]
pub struct Hand {
    pub flat: [Vec2; JOINTS],
    pub solid: [Vec3; JOINTS],
    pub depth: f32,
    pub sure: f32,
    pub fresh: bool,
}

const FLESH: f32 = 0.2;
const BACK: [usize; 9] = [0, 1, 2, 5, 7, 11, 15, 19, 17];

impl Hand {
    pub fn covers(&self, at: Vec2, border: f32) -> f32 {
        let ends = || {
            BACK.into_iter()
                .zip(BACK.into_iter().cycle().skip(1))
                .map(|(a, b)| (self.flat[a] - at, self.flat[b] - at))
        };
        let inside = ends()
            .filter(|(a, b)| (a.y > 0.0) != (b.y > 0.0) && a.x + (b.x - a.x) * a.y / (a.y - b.y) > 0.0)
            .count()
            % 2
            == 1;
        let edge = ends()
            .map(|(a, b)| {
                a.lerp(b, (-a.dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0))
                    .length()
            })
            .fold(f32::MAX, f32::min);
        let flesh = self.flat[5].distance(self.flat[17]) * FLESH;
        ((if inside { edge } else { -edge } + flesh) / border).clamp(0.0, 1.0)
    }

    pub fn palm(&self) -> Vec2 {
        PALM.map(|joint| self.flat[joint]).iter().sum::<Vec2>() / PALM.len() as f32
    }
}

#[derive(Clone, Copy)]
pub struct Area {
    pub centre: Vec2,
    pub extent: f32,
}

impl Area {
    pub fn of(points: impl Iterator<Item = Vec2> + Clone, room: f32) -> Self {
        let (low, high) = points.fold((Vec2::MAX, Vec2::MIN), |(l, h), p| (l.min(p), h.max(p)));
        Self {
            centre: (low + high) / 2.0,
            extent: (high - low).max_element() * room,
        }
    }

    fn overlap(&self, other: &Area) -> f32 {
        let both = ((self.extent + other.extent) / 2.0 - (self.centre - other.centre).abs())
            .clamp(Vec2::ZERO, Vec2::splat(self.extent.min(other.extent)));
        both.x * both.y / self.extent.min(other.extent).powi(2)
    }

    fn fits(&self, other: &Area) -> bool {
        self.centre.distance(other.centre) < other.extent * BESIDE
            && (1.0 / ALIKE..ALIKE).contains(&(self.extent / other.extent))
    }
}

pub struct Finder {
    net: Net,
    pixels: Vec<u8>,
    crop: Crop,
}

impl Finder {
    pub fn new(engine: &Engine) -> Result<Self> {
        Ok(Self {
            net: engine.open("palms.onnx", &["found"])?,
            pixels: vec![0; WIDE * HIGH * 3],
            crop: Crop::around(CENTRE.as_vec2().to_array(), WIDE as f32, WIDE),
        })
    }

    pub fn start(&mut self, image: &Image) -> Result<()> {
        self.crop.scale = WIDE as f32 / image.wide as f32;
        self.crop.shift = [0.0, -BAR / self.crop.scale];
        self.crop.cut(image, [WIDE, HIGH], 114, &mut self.pixels);
        self.net.start(&[(
            "image",
            TensorRef::from_array_view(([1, HIGH, WIDE, 3], &self.pixels[..]))?.upcast_ref(),
        )])
    }

    pub fn finish(&mut self, held: [Option<Area>; 2]) -> Result<[Option<Area>; 2]> {
        let found = self.net.finish()?;
        let palms: Vec<([f32; 2], Area)> = found[0]
            .chunks_exact(6)
            .map(|found| {
                let centre = Vec2::from(self.crop.back(found[0], found[1]));
                let extent = found[2].max(found[3]) / self.crop.scale * SPARE;
                ([found[4], found[5]], Area { centre, extent })
            })
            .collect();
        Ok([0, 1].map(|side| {
            let known = |area: &Area| if held[side].is_some_and(|held| held.fits(area)) { SURE - AT_HAND } else { 0.0 };
            palms
                .iter()
                .filter(|(shares, _)| shares[side] > shares[1 - side])
                .map(|(shares, area)| (shares[side] + known(area), *area))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .filter(|&(share, _)| share > SURE)
                .map(|(_, area)| area)
        }))
    }
}

fn sided(found: [Option<Area>; 2], aim: &Aim) -> [Option<Area>; 2] {
    let [left, right] = found;
    let swapped = match found {
        [Some(alone), None] => aim.shows_the_other(alone.centre, 0),
        [None, Some(alone)] => aim.shows_the_other(alone.centre, 1),
        _ => false,
    };
    let [left, right] = if swapped { [right, left] } else { [left, right] };
    [left.filter(|area| aim.reaches(area.centre, 0)), right.filter(|area| aim.reaches(area.centre, 1))]
}

fn stale(hand: Hand) -> Hand {
    Hand { fresh: false, ..hand }
}

pub struct Watcher {
    net: Net,
    pixels: Vec<u8>,
    crops: [Option<Crop>; 2],
    edge: Vec2,
    areas: [Option<Area>; 2],
    last_hand: [Option<Hand>; 2],
    pace: [Vec2; 2],
    missed: [usize; 2],
    seen: [bool; 2],
    vouched: [Option<Area>; 2],
    unseen: [usize; 2],
    focal: f32,
}

impl Watcher {
    pub fn new(engine: &Engine, focal: f32) -> Result<Self> {
        Ok(Self {
            focal,
            net: engine.open("hands.onnx", &["found"])?,
            pixels: vec![0; 2 * SIDE * SIDE * 3],
            crops: [None, None],
            edge: Vec2::ZERO,
            areas: [None; 2],
            last_hand: [None, None],
            pace: [Vec2::ZERO; 2],
            missed: [0; 2],
            seen: [false; 2],
            vouched: [None; 2],
            unseen: [0; 2],
        })
    }

    pub fn missing(&self, aim: Option<&Aim>) -> bool {
        let near = |aim: &Aim, side: usize| {
            let palm = aim.palms[side];
            palm.cmpgt(Vec2::splat(-aim.face)).all() && palm.cmplt(self.edge + aim.face).all()
        };
        (0..2).any(|side| {
            if self.lost(side) {
                return aim.is_none_or(|aim| near(aim, side));
            }
            let unsound = self.last_hand[side].as_ref().is_some_and(|hand| hand.sure < SOUND);
            self.unseen[side] > 0 || unsound || self.wandered(side)
        })
    }

    pub fn held(&self) -> [Option<Area>; 2] {
        [0, 1].map(|side| self.areas[side].map(|area| Area { centre: area.centre - self.pace[side], ..area }))
    }

    fn wandered(&self, side: usize) -> bool {
        self.held()[side].zip(self.vouched[side]).is_none_or(|(held, vouched)| held.centre.distance(vouched.centre) > vouched.extent * WANDERS)
    }

    fn lost(&self, side: usize) -> bool {
        self.areas[side].is_none() || self.missed[side] > 0
    }

    pub fn expect(&mut self, areas: [Area; 2]) {
        self.areas = areas.map(Some);
        self.pace = [Vec2::ZERO; 2];
        self.seen = [false; 2];
        self.vouched = areas.map(Some);
    }

    pub fn offer(&mut self, found: [Option<Area>; 2], aim: Option<&Aim>) {
        let found = aim.map_or(found, |aim| sided(found, aim));
        for side in 0..2 {
            let taken = |area: &Area| {
                !self.lost(1 - side)
                    && self.areas[1 - side].is_some_and(|other| other.overlap(area) > APART)
            };
            self.vouched[side] = found[side].filter(|area| !taken(area));
            let Some(area) = self.vouched[side] else {
                self.unseen[side] += 1;
                if self.unseen[side] >= UNSEEN {
                    (self.areas[side], self.seen[side]) = (None, false);
                }
                continue;
            };
            self.unseen[side] = 0;
            if self.lost(side) || !self.held()[side].is_some_and(|held| held.fits(&area)) {
                (self.areas[side], self.pace[side], self.missed[side], self.seen[side]) =
                    (Some(area), Vec2::ZERO, 1, false);
            }
        }
    }

    pub fn warm(&mut self, image: &Image) -> Result<()> {
        self.areas = [Some(Area {
            centre: CENTRE.as_vec2(),
            extent: SIDE as f32,
        }); 2];
        self.start(image, None)?;
        self.finish()?;
        self.forget();
        Ok(())
    }

    pub fn forget(&mut self) {
        self.areas = [None; 2];
        self.last_hand = [None, None];
        self.pace = [Vec2::ZERO; 2];
        self.missed = [0; 2];
        self.seen = [false; 2];
        self.vouched = [None; 2];
        self.unseen = [0; 2];
    }

    pub fn start(&mut self, image: &Image, aim: Option<&Aim>) -> Result<()> {
        self.crops = [None, None];
        self.edge = Vec2::new(image.wide as f32, image.high as f32);
        let (focal, middle, last) = (self.focal, CENTRE.as_vec2(), image.wide as f32 - 1.0);
        let (mut rays, mut conditions) = ([[0.0f32; 4]; 2], [[0.0f32; 3]; 2]);
        let least = aim.map_or(NARROWEST, |aim| aim.face * ROOM);
        for side in 0..2 {
            let Some(Area { centre, extent }) = self.areas[side] else {
                continue;
            };
            let extent = extent.max(least);
            let mirrored = side == 0;
            let x = if mirrored { last - centre.x } else { centre.x };
            let mut crop = Crop::around([x, centre.y], extent, SIDE);
            crop.mirrored = mirrored;
            crop.cut(
                image,
                [SIDE, SIDE],
                0,
                &mut self.pixels[side * SIDE * SIDE * 3..(side + 1) * SIDE * SIDE * 3],
            );
            let step = 1.0 / crop.scale / focal;
            rays[side] = [
                step,
                (crop.shift[0] - middle.x) / focal,
                step,
                (crop.shift[1] - middle.y) / focal,
            ];
            conditions[side] = [
                (x - middle.x) / focal,
                (centre.y - middle.y) / focal,
                extent / focal,
            ];
            self.crops[side] = Some(crop);
        }
        if self.crops.iter().all(Option::is_none) {
            return Ok(());
        }
        self.net.start(&[
            (
                "image",
                TensorRef::from_array_view(([2, SIDE, SIDE, 3], &self.pixels[..]))?.upcast_ref(),
            ),
            (
                "ray",
                TensorRef::from_array_view(([2, 4], rays.as_flattened()))?.upcast_ref(),
            ),
            (
                "cond",
                TensorRef::from_array_view(([2, 3], conditions.as_flattened()))?.upcast_ref(),
            ),
        ])
    }

    pub fn finish(&mut self) -> Result<[Option<Hand>; 2]> {
        let mut hands = [None, None];
        if self.crops.iter().all(Option::is_none) {
            return Ok(hands);
        }
        let (focal, last) = (self.focal, self.edge.x - 1.0);
        let found = self.net.finish()?;
        let share = |x: f32| 1.0 / (1.0 + (-x).exp());
        for (side, found) in found[0].chunks_exact(FOUND).enumerate() {
            let Some(crop) = &self.crops[side] else { continue };
            let (flat, rest) = found.split_at(JOINTS * 2);
            let (solid, rest) = rest.split_at(JOINTS * 3);
            let (depth, checks) = rest.split_at(1);
            let [present, sound] = [0, 1].map(|check| share(checks[check]));
            let hand = Hand {
                flat: std::array::from_fn(|j| {
                    let [x, y] = crop.back(flat[j * 2] * SIDE as f32, flat[j * 2 + 1] * SIDE as f32);
                    Vec2::new(if crop.mirrored { last - x } else { x }, y)
                }),
                solid: std::array::from_fn(|j| {
                    Vec3::from_slice(&solid[j * 3..])
                        * if crop.mirrored {
                            Vec3::new(-1.0, 1.0, 1.0)
                        } else {
                            Vec3::ONE
                        }
                }),
                depth: depth[0].exp() * focal * crop.scale / SIDE as f32,
                sure: present.min(sound),
                fresh: true,
            };
            let inside = hand
                .flat
                .iter()
                .filter(|p| p.cmpgt(Vec2::ZERO).all() && p.cmplt(self.edge).all())
                .count();
            let own = Area::of(hand.flat.iter().copied(), SPARE);
            let believed = if self.seen[side] {
                present > KEPT
            } else {
                present.min(sound) > FRESH && self.vouched[side].is_some_and(|area| own.fits(&area))
            };
            hands[side] = (believed && inside >= VISIBLE).then_some(hand);
        }
        if let [Some(left), Some(right)] = &hands {
            let areas = [left, right].map(|h| Area::of(h.flat.iter().copied(), 1.0));
            let size = areas[0].extent.min(areas[1].extent);
            let near = left
                .flat
                .iter()
                .zip(&right.flat)
                .map(|(a, b)| a.distance(*b))
                .sum::<f32>()
                / JOINTS as f32;
            if near < size * SAME || areas[0].centre.distance(areas[1].centre) < size * ATOP {
                let trust =
                    |hand: &Hand, side: usize| hand.sure + if self.seen[side] { FAMILIAR } else { 0.0 };
                let worse = usize::from(trust(left, 0) > trust(right, 1));
                (hands[worse], self.areas[worse]) = (None, None);
            }
        }
        for (side, hand) in hands.iter_mut().enumerate() {
            if let Some(h) = hand.as_ref() {
                let area = Area::of(h.flat.iter().copied(), SPARE);
                let step = self.areas[side]
                    .filter(|_| self.seen[side] && self.missed[side] == 0)
                    .map_or(Vec2::ZERO, |last| area.centre - (last.centre - self.pace[side]));
                (self.pace[side], self.missed[side], self.seen[side]) =
                    (step * FORESIGHT, 0, true);
                self.areas[side] = Some(Area {
                    centre: area.centre + self.pace[side],
                    extent: area.extent.min(MAX_EXTENT),
                });
                if self.unseen[side] == 0 {
                    self.last_hand[side] = hand.clone();
                } else {
                    *hand = self.last_hand[side].clone().map(stale);
                }
            } else {
                self.missed[side] += 1;
                self.pace[side] *= 0.5;
                if self.missed[side] <= HOLD_FRAMES {
                    *hand = self.last_hand[side].clone().map(stale);
                } else {
                    self.last_hand[side] = None;
                }
                if self.missed[side] > PATIENCE {
                    self.seen[side] = false;
                    self.areas[side] = None;
                    self.pace[side] = Vec2::ZERO;
                } else {
                    self.areas[side] = self.areas[side].map(|area| Area {
                        extent: (area.extent * GROWTH).min(MAX_EXTENT),
                        ..area
                    });
                }
            }
        }
        Ok(hands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(x: f32, y: f32) -> Area {
        Area { centre: Vec2::new(x, y), extent: 160.0 }
    }

    #[test]
    fn a_hand_is_where_the_finder_sees_a_palm_of_its_size() {
        let palm = area(300.0, 400.0);
        assert!(area(330.0, 420.0).fits(&palm));
        assert!(!area(360.0, 400.0).fits(&palm), "a hand far from the palm is believed");
        assert!(!Area { extent: 60.0, ..palm }.fits(&palm), "a hand shrunk onto nothing is believed");
        assert!(!Area { extent: 400.0, ..palm }.fits(&palm), "a hand spread over the body is believed");
    }

    #[test]
    fn the_body_names_the_side_of_a_lone_hand_but_never_swaps_two() {
        let aim = Aim { palms: [Vec2::new(900.0, 400.0), Vec2::new(300.0, 400.0)], face: 200.0 };
        let (left, right) = (area(880.0, 400.0), area(320.0, 400.0));
        let sides = |found: [Option<Area>; 2]| sided(found, &aim).map(|area| area.map(|area| area.centre.x));
        assert_eq!(sides([Some(right), None]), [None, Some(320.0)]);
        assert_eq!(sides([Some(left), None]), [Some(880.0), None]);
        let crossed = Aim { palms: [Vec2::new(500.0, 400.0), Vec2::new(700.0, 400.0)], face: 200.0 };
        let both = sided([Some(area(700.0, 400.0)), Some(area(500.0, 400.0))], &crossed);
        assert_eq!(both.map(|area| area.map(|area| area.centre.x)), [Some(700.0), Some(500.0)]);
        assert_eq!(sides([Some(area(900.0, 1000.0)), None]), [None, None], "a hand of somebody else is taken");
    }
}
