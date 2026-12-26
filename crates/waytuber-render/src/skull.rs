use crate::figure::{Gauge, MOUTH, Triangle, crossing, most_moved};
use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use waytuber_core::Prop;

const LENS_ASIDE: f32 = 0.52;
const LENS_RADIUS: f32 = 0.44;
const LENSES_OVER_TEMPLES: f32 = 1.08;
const LENSES_UP: [f32; 4] = [-0.04, 0.02, 0.08, 0.14];
const LENS_TALL: f32 = 0.92;
const LENS_ROOM: f32 = 0.1;
const WRAP: f32 = 0.7;
const BRIDGE_UP: f32 = 0.1;
const TEMPLE_UP: f32 = 0.08;
const TEMPLES: [f32; 2] = [-0.2, 0.6];
const BROW_UP: f32 = 0.3;
const FRONT: f32 = 0.5;
const BACK: f32 = 2.4;
const HALF: f32 = 1.05;
const EAR: Vec3 = Vec3::new(0.0, -0.35, -1.3);
const CHEEK: f32 = 0.35;
const SCREEN_ABOVE: f32 = 0.6;
const SCREEN_ASIDE: f32 = 0.57;
const CHEEKS: usize = 8;
const JOWL: f32 = 0.7;
const LIPS_ASIDE: f32 = 0.15;
const LIP_DEPTH: f32 = 0.06;
const SIP: Vec3 = Vec3::new(0.0, -0.04, 0.0);
const SLICE: f32 = 0.15;
const SPIKE: f32 = 1.1;
const HAIRLINE: f32 = 0.42;
pub const ARC: usize = 13;
const RIM: usize = 16;

pub struct Crown {
    pub centre: Vec3,
    pub top: f32,
    pub radii: Vec2,
}

#[derive(Clone, Copy)]
pub struct Lenses {
    pub middle: Vec3,
    pub radius: f32,
    pub across: Vec3,
    pub bridge: Vec3,
    pub temple: Vec3,
}

impl Lenses {
    fn on(skin: impl Fn(Vec3) -> Option<f32>, up: f32, radius: f32, edge: f32, behind: Vec3) -> Self {
        let front = |x: f32| skin(Vec3::new(x, up, 0.0)).unwrap_or(0.0);
        let [inner, outer] = [edge - 2.0 * radius, edge / LENSES_OVER_TEMPLES.powi(2)];
        let wrap = WRAP * ((front(inner) - front(outer)) / (outer - inner)).max(0.0).atan();
        let across = Vec3::new(wrap.cos(), 0.0, -wrap.sin());
        let flat = Self {
            middle: Vec3::new((edge - radius * across.x).min(LENS_ASIDE), up, 0.0),
            radius,
            across,
            bridge: Vec3::Y * (up + BRIDGE_UP),
            temple: behind.with_x(behind.x.max(edge)),
        };
        let ahead = (0..RIM).filter_map(|k| {
            let at = flat.rim(TAU * k as f32 / RIM as f32);
            Some(skin(at)? - at.z)
        });
        let middle = flat.middle + Vec3::Z * (ahead.fold(0.0, f32::max) + LENS_ROOM);
        let nose = (-2..=2).filter_map(|k| skin(flat.bridge + Vec3::X * inner * k as f32 / 2.0)).fold(0.0, f32::max);
        Self { middle, bridge: flat.bridge.with_z(nose + LENS_ROOM), ..flat }
    }

    pub fn rim(&self, turn: f32) -> Vec3 {
        let (up, aside) = turn.sin_cos();
        self.middle + (self.across * aside + Vec3::Y * up * LENS_TALL) * self.radius
    }
}

pub struct Skull {
    pub mouth: Vec3,
    pub cheek: Vec3,
    pub ear: Vec3,
    pub half: f32,
    pub lenses: Lenses,
    pub around: [f32; ARC],
    pub crown: Crown,
}

impl Skull {
    pub fn contact(&self, prop: Prop, side: usize) -> Option<Vec3> {
        match prop {
            Prop::Mug | Prop::Bottle | Prop::Can => Some(self.mouth),
            Prop::Phone => Some(self.cheek * Vec3::new([1.0, -1.0][side], 1.0, 1.0)),
            _ => None,
        }
    }

    pub fn of(flesh: &Gauge) -> Self {
        let reach = |own: &[Triangle], from: Vec3, way: Vec3| own.iter().filter_map(|triangle| crossing(triangle, from, way)).filter(|&far| far >= 0.0).reduce(f32::max);
        let covered = |from: Vec3, way: Vec3| {
            [&flesh.head, &flesh.hair].into_iter().filter_map(|own| reach(own, from, way)).reduce(f32::max)
        };
        let front = reach(&flesh.head, Vec3::Y * BROW_UP, Vec3::Z).unwrap_or(FRONT);
        let skin = |at: Vec3| reach(&flesh.head, at.with_z(0.0), Vec3::Z).filter(|front| front - at.z < LIP_DEPTH);
        let mut lower: Vec<Vec3> = most_moved(&flesh.jaw).map(|(at, _)| at).filter(|at| at.x.abs() < LIPS_ASIDE).collect();
        lower.sort_unstable_by(|one, other| other.y.total_cmp(&one.y));
        let lips = Vec3::Y * lower.into_iter().find(|&at| skin(at).is_some()).map_or(MOUTH.y, |at| at.y);
        let mouth = lips.with_z(reach(&flesh.head, lips, Vec3::Z).unwrap_or(MOUTH.z)) + SIP;
        let back = reach(&flesh.head, Vec3::ZERO, Vec3::NEG_Z).unwrap_or(BACK);
        let ear = EAR.with_z(front + (front + back) * (EAR.z - FRONT) / (FRONT + BACK));
        let half = [Vec3::X, Vec3::NEG_X].iter().filter_map(|&way| reach(&flesh.head, ear, way)).fold(HALF, f32::max);
        let [before, behind] = [TEMPLES[0], ear.z + TEMPLES[1]].map(|z| {
            let from = Vec3::new(0.0, TEMPLE_UP, z);
            from.with_x(reach(&flesh.head, from, Vec3::X).unwrap_or(half))
        });
        let edge = before.x * LENSES_OVER_TEMPLES;
        let radius = LENS_RADIUS * (edge / (LENS_ASIDE + LENS_RADIUS)).min(1.0);
        let lenses = LENSES_UP
            .map(|up| Lenses::on(|at: Vec3| reach(&flesh.head, at.with_z(0.0), Vec3::Z), up, radius, edge, behind))
            .into_iter()
            .min_by(|one, other| (one.middle.z + one.middle.y).total_cmp(&(other.middle.z + other.middle.y)))
            .expect("there is a height to wear glasses at");
        let beside = |share: f32| {
            let at = ear.with_z(ear.z + (front - ear.z) * share);
            let ups = [ear.y, mouth.y * JOWL, ear.y + SCREEN_ABOVE];
            ups[..2].iter().find_map(|&up| reach(&flesh.head, at.with_y(up), Vec3::X))?;
            let screen = [-SCREEN_ASIDE, 0.0, SCREEN_ASIDE].into_iter().flat_map(|aside| ups.map(|up| Vec3::new(0.0, up, at.z + aside)));
            screen.filter_map(|from| covered(from, Vec3::X)).reduce(f32::max).map(|wide| at.with_x(wide))
        };
        let cheek = (0..CHEEKS).find_map(|k| beside(CHEEK + (1.0 - CHEEK) * k as f32 / CHEEKS as f32)).unwrap_or(ear.with_x(half));
        let raw: [f32; ARC] = std::array::from_fn(|k| {
            let way = Vec2::from_angle(PI * k as f32 / (ARC - 1) as f32).extend(0.0);
            let slices = [-SLICE, 0.0, SLICE].iter().filter_map(|&aside| covered(ear + Vec3::Z * aside, way));
            slices.fold(half, f32::max)
        });
        let around = std::array::from_fn(|k| {
            let mut near = raw[k.saturating_sub(2)..(k + 3).min(ARC)].to_vec();
            near.sort_by(f32::total_cmp);
            raw[k].min(near[near.len() / 2] * SPIKE)
        });
        let spot = |k: usize| Vec2::from_angle(PI * k as f32 / (ARC - 1) as f32) * around[k];
        let top = ear.y + (0..ARC).map(|k| spot(k).y).fold(0.0, f32::max);
        let rim = Vec3::Y * top * HAIRLINE;
        let wide = (0..ARC).map(spot).filter(|at| ear.y + at.y > rim.y).map(|at| at.x.abs()).fold(half, f32::max);
        let [ahead, behind] = [(Vec3::Z, front), (Vec3::NEG_Z, back)].map(|(way, own)| covered(rim, way).unwrap_or(own));
        let centre = rim.with_z((ahead - behind) / 2.0);
        let radii = Vec2::new(wide, (ahead + behind) / 2.0);
        let bulge = |k: usize| {
            let way = Vec2::from_angle(PI * k as f32 / 32.0);
            covered(centre, Vec3::new(way.x, 0.0, way.y)).map(|far| (way * far / radii).length())
        };
        let radii = radii * (0..64).filter_map(bulge).fold(1.0, f32::max);
        let crown = Crown { centre, top, radii };
        Skull { mouth, cheek, ear, half, lenses, around, crown }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::figure::tests::block;

    #[test]
    fn people_drink_from_between_the_lips() {
        let head = block(Vec3::new(-1.2, -1.6, -2.4), Vec3::new(1.2, 1.6, 0.6));
        let inner = (Vec3::new(0.0, -0.4, 0.2), 1.0);
        let jaw = vec![(Vec3::new(0.0, -0.3, 0.6), 0.1), inner, (Vec3::new(0.05, -0.7, 0.6), 1.0), (Vec3::new(0.0, -1.4, 0.6), 0.9)];
        let mouth = Skull::of(&Gauge { head, jaw, ..Gauge::default() }).mouth;
        assert!(mouth.distance(Vec3::new(0.0, -0.7, 0.6) + SIP) < 1e-3, "{mouth}");
    }

    #[test]
    fn glasses_wrap_around_a_muzzle_and_sit_before_the_eyes() {
        for (wide, muzzle) in [(1.05, 0.45), (0.7, 1.1)] {
            let mut head = block(Vec3::new(-wide, -1.6, -2.4), Vec3::new(wide, 1.6, 0.1));
            head.extend(block(Vec3::new(-0.3, -1.6, 0.0), Vec3::new(0.3, 0.2, muzzle)));
            let lenses = Skull::of(&Gauge { head, ..Gauge::default() }).lenses;
            let off = lenses.middle.truncate() - Vec2::X * 0.5;
            assert!(off.length() < lenses.radius * 0.6, "a lens misses the eye by {off}");
            let sunk = |at: &Vec3| at.x.abs() < 0.3 && at.y < 0.2 && at.z < muzzle;
            assert!((0..RIM).map(|k| lenses.rim(TAU * k as f32 / RIM as f32)).find(sunk).is_none());
            assert!(lenses.bridge.z > muzzle && lenses.rim(0.0).x < wide * 1.1);
        }
    }

    #[test]
    fn a_phone_lies_on_the_cheek_of_a_head_without_a_back() {
        let mut head = block(Vec3::new(-0.7, -1.6, -0.6), Vec3::new(0.7, 1.6, 0.45));
        head.retain(|triangle| triangle.iter().any(|corner| corner.z > 0.0));
        let cheek = Skull::of(&Gauge { head, ..Gauge::default() }).cheek;
        assert!((cheek.x - 0.7).abs() < 1e-3 && (-0.6..0.45).contains(&cheek.z), "{cheek}");
    }

    #[test]
    fn a_coarse_head_is_measured_and_its_headwear_covers_its_corners() {
        let hair = block(Vec3::new(-1.4, 0.5, -2.7), Vec3::new(1.4, 1.9, 0.6));
        let head = block(Vec3::new(-1.2, -1.6, -2.4), Vec3::new(1.2, 1.6, 0.45));
        let skull = Skull::of(&Gauge { head, hair, ..Gauge::default() });
        assert!((skull.half - 1.2).abs() < 1e-3);
        let Crown { centre, top, radii } = skull.crown;
        assert!((top - 1.9).abs() < 1e-3 && centre.y < top);
        assert!((Vec2::new(1.4, 0.6 - centre.z) / radii).length() < 1.02, "a corner sticks out");
    }
}
