use crate::solid::{COARSE, Solid, TALL, bounds};
use glam::{Mat3, Vec3};

const RIDGE: f32 = 0.5;
const NEAREST: f32 = 0.4;
pub const MOUTH: Vec3 = Vec3::new(0.0, -1.15, 0.41);
const CHIN: Vec3 = Vec3::new(0.0, -1.9, 0.12);
const BROW: Vec3 = Vec3::new(0.0, 0.3, 0.5);
const FRONT: [Vec3; 3] = [Vec3::new(0.0, -0.55, 0.82), BROW, Vec3::new(0.0, 0.83, 0.39)];
const SIDES: [Vec3; 2] = [Vec3::new(1.05, -0.25, -0.75), Vec3::new(0.84, -1.26, -0.5)];
const CROWN: Vec3 = Vec3::new(0.0, 1.8, -1.0);
const BACK: Vec3 = Vec3::new(0.0, 0.0, -2.4);
const NAPE_UP: [f32; 3] = [BACK.y, BROW.y, FRONT[2].y];
const SHOULDER: Vec3 = Vec3::new(2.8, -3.5, -1.3);
const CHEST: Vec3 = Vec3::new(0.0, -4.6, 0.2);
pub const HEAD: Vec3 = Vec3::new(0.0, -0.3, -1.0);
pub const HEAD_ROOM: Vec3 = Vec3::new(1.15, 2.0, 1.75);
const FAR: f32 = 100.0;

pub type Triangle = [Vec3; 3];
pub type Moved = (Vec3, f32);

#[derive(Default)]
pub struct Gauge {
    pub head: Vec<Triangle>,
    pub hair: Vec<Triangle>,
    pub trunk: Vec<Triangle>,
    pub legs: Vec<Triangle>,
    pub rest: Vec<Triangle>,
    pub lips: Vec<Moved>,
    pub jaw: Vec<Moved>,
}

pub struct Figure {
    face: Vec<(Vec3, Vec3)>,
    trunk: Vec<(Vec3, Vec3)>,
    pub head: Option<Solid>,
    pub body: Option<Solid>,
}

pub fn crossing([a, b, c]: &Triangle, from: Vec3, way: Vec3) -> Option<f32> {
    let (ab, ac) = (b - a, c - a);
    let normal = ab.cross(ac);
    let slope = normal.dot(way);
    if slope.abs() < 1e-9 {
        return None;
    }
    let off = from - a;
    let turn = way.cross(off);
    let (u, v) = (ac.dot(turn) / slope, ab.dot(turn) / -slope);
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| -normal.dot(off) / slope)
}

fn surface(flesh: &[Triangle], through: Vec3, way: Vec3) -> Option<Vec3> {
    flesh
        .iter()
        .filter_map(|triangle| crossing(triangle, through - way * FAR, way))
        .max_by(f32::total_cmp)
        .map(|far| through + way * (far - FAR))
}

pub fn most_moved(moved: &[Moved]) -> impl Iterator<Item = Moved> {
    let most = moved.iter().map(|&(_, by)| by).fold(0.0, f32::max);
    moved.iter().copied().filter(move |&(_, by)| by > most * 0.5)
}

pub fn middle(moved: &[Moved]) -> Option<Vec3> {
    let (sum, weight) =
        most_moved(moved).fold((Vec3::ZERO, 0.0), |(sum, weight), (at, by)| (sum + at * by, weight + by));
    (weight > 0.0).then(|| sum / weight)
}

impl Gauge {
    pub fn seen(mut self, from_eyes: impl Fn(Vec3) -> Vec3) -> Self {
        let corners = self.head.iter_mut().chain(&mut self.hair).chain(&mut self.trunk).chain(&mut self.legs).chain(&mut self.rest).flatten();
        let moved = self.lips.iter_mut().chain(&mut self.jaw).map(|(at, _)| at);
        corners.chain(moved).for_each(|at| *at = from_eyes(*at));
        self
    }

    pub fn measure(self, shoulders: Option<[Vec3; 2]>, reach: f32) -> Figure {
        let mouth_up = middle(&self.lips).map_or(MOUTH.y, |mouth| mouth.y);
        let tall = mouth_up / MOUTH.y;
        let chin_up = most_moved(&self.jaw)
            .map(|(at, _)| at.y)
            .fold(f32::MAX, f32::min)
            .clamp(mouth_up * 2.5, mouth_up * 1.2);
        let ahead = |human: Vec3, up: f32| Some((human, surface(&self.head, Vec3::Y * up, Vec3::Z)?));
        let mut face: Vec<_> = FRONT
            .iter()
            .filter_map(|&human| ahead(human, human.y * tall))
            .chain(ahead(MOUTH, mouth_up))
            .chain(ahead(CHIN, chin_up * 0.95))
            .collect();
        let front = ahead(BROW, BROW.y * tall).map(|(_, at)| at.z);
        let back = NAPE_UP.iter().find_map(|&up| surface(&self.head, Vec3::Y * up * tall, Vec3::NEG_Z).filter(|at| at.z < 0.0));
        face.extend(back.map(|back| (BACK, back.with_y(0.0))));
        if let (Some(front), Some(back)) = (front, back) {
            let deep = |human: Vec3| {
                let share = (BROW.z - human.z) / (BROW.z - BACK.z);
                Vec3::new(0.0, human.y * tall, front + (back.z - front) * share)
            };
            for human in SIDES {
                face.extend([1.0, -1.0].into_iter().filter_map(|side| {
                    let mirror = Vec3::new(side, 1.0, 1.0);
                    Some((human * mirror, surface(&self.head, deep(human), Vec3::X * side)?))
                }));
            }
            face.extend(surface(&self.head, deep(CROWN), Vec3::Y).map(|crown| (CROWN, crown)));
        }
        let mut trunk = Vec::new();
        if let Some([left, right]) = shoulders {
            trunk.extend([(SHOULDER, left), (SHOULDER * Vec3::new(-1.0, 1.0, 1.0), right)]);
            let below = (left.y + right.y) / 2.0 / SHOULDER.y * CHEST.y;
            trunk.extend(surface(&self.trunk, Vec3::Y * below, Vec3::Z).map(|chest| (CHEST, chest)));
        }
        let scalp = self.hair.iter().filter(|triangle| triangle.iter().all(|corner| corner.y > mouth_up));
        let head: Vec<Triangle> = self.head.iter().chain(scalp).copied().collect();
        let near = |corner: &Vec3| shoulders.is_some_and(|both| both.iter().any(|shoulder| shoulder.distance(*corner) < reach));
        let lap = self.legs.iter().filter(|triangle| triangle.iter().any(near));
        let head_within = bounds(head.iter().flatten().copied());
        let body_within = bounds(self.trunk.iter().chain(lap).flatten().copied());
        let [below, above] = [[&self.trunk[..], &self.legs].concat(), [&self.head[..], &self.hair, &self.rest].concat()];
        Figure {
            face,
            trunk,
            head: head_within.map(|within| Solid::part(&head, &[&self.trunk[..], &self.hair, &self.rest].concat(), within, COARSE)),
            body: body_within.map(|within| Solid::part(&below, &above, within, TALL)),
        }
    }
}

impl Figure {
    pub fn posed(&self, head: Mat3) -> Warp {
        let face = self.face.iter().map(|&(human, own)| (head * human, head * own));
        Warp(face.chain(self.trunk.iter().copied()).collect())
    }
}

pub struct Warp(Vec<(Vec3, Vec3)>);

impl Warp {
    pub fn at(&self, point: Vec3) -> Vec3 {
        let pull = |human: Vec3| (human.distance_squared(point) + NEAREST * NEAREST).powi(-2);
        let total: f32 = self.0.iter().map(|&(human, _)| pull(human)).sum();
        if total == 0.0 {
            return point;
        }
        let share = |human: Vec3| pull(human) / total;
        let middle: Vec3 = self.0.iter().map(|&(human, _)| human * share(human)).sum();
        let own_middle: Vec3 = self.0.iter().map(|&(human, own)| own * share(human)).sum();
        let ridge = Mat3::from_diagonal(Vec3::splat(RIDGE));
        let (mut spread, mut across) = (ridge, ridge);
        for &(human, own) in &self.0 {
            let (off, own_off) = (human - middle, own - own_middle);
            spread += Mat3::from_cols(off * off.x, off * off.y, off * off.z) * share(human);
            across += Mat3::from_cols(own_off * off.x, own_off * off.y, own_off * off.z) * share(human);
        }
        own_middle + across * spread.inverse() * (point - middle)
    }
}

pub fn off_the_face(point: Vec3) -> f32 {
    let off = point - HEAD;
    let far = (off / HEAD_ROOM).length().max(1e-3);
    (far - 1.0) / far * off.length()
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn block(low: Vec3, high: Vec3) -> Vec<Triangle> {
        let corner = |k: usize| {
            Vec3::from_array(std::array::from_fn(|axis| if k >> axis & 1 == 0 { low[axis] } else { high[axis] }))
        };
        [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
            .into_iter()
            .flat_map(|[a, b, c, d]| [[a, b, c], [a, c, d]].map(|t| t.map(corner)))
            .collect()
    }

    fn creature(wide: f32, muzzle: f32, mouth_up: f32, shoulder: Vec3) -> Figure {
        let mut head = block(Vec3::new(-wide, mouth_up * 1.8, -2.5), Vec3::new(wide, 2.0, 0.4));
        head.extend(block(Vec3::new(-0.6, mouth_up * 1.6, 0.0), Vec3::new(0.6, mouth_up * 0.4, muzzle)));
        Gauge {
            head,
            trunk: block(Vec3::new(-2.0, -12.0, -2.0), Vec3::new(2.0, shoulder.y, 0.5)),
            lips: vec![(Vec3::new(0.0, mouth_up, 0.0), 1.0)],
            jaw: vec![(Vec3::new(0.0, mouth_up * 1.6, 0.0), 1.0)],
            ..Gauge::default()
        }
        .measure(Some([shoulder, shoulder * Vec3::new(-1.0, 1.0, 1.0)]), FAR)
    }

    fn creatures() -> [Figure; 4] {
        [
            creature(1.05, 0.5, -1.15, SHOULDER),
            creature(2.0, 2.5, -1.0, Vec3::new(1.6, -2.6, -1.0)),
            creature(0.8, 0.4, -0.5, Vec3::new(1.0, -1.4, -0.6)),
            creature(3.0, 0.6, -2.0, Vec3::new(4.5, -6.0, -2.0)),
        ]
    }

    #[test]
    fn a_touch_lands_on_the_same_feature_of_any_creature() {
        for figure in creatures() {
            let warp = figure.posed(Mat3::from_rotation_y(0.4));
            for &(human, own) in &warp.0 {
                let missed = warp.at(human).distance(own);
                assert!(missed < 0.12, "missed {own} by {missed} eye spans");
            }
        }
    }

    #[test]
    fn a_head_that_grows_out_of_a_high_neck_still_has_a_back() {
        let mut head = block(Vec3::new(-1.0, 0.2, -2.5), Vec3::new(1.0, 2.0, 0.4));
        head.extend(block(Vec3::new(-1.0, -2.0, 0.0), Vec3::new(1.0, 0.2, 0.4)).into_iter().filter(|triangle| triangle.iter().any(|corner| corner.z > 0.0)));
        let figure = Gauge { head, ..Gauge::default() }.measure(None, FAR);
        let back = figure.face.iter().find(|(human, _)| *human == BACK).map(|(_, own)| *own);
        assert_eq!(back, Some(Vec3::new(0.0, 0.0, -2.5)));
    }

    #[test]
    fn a_human_body_keeps_every_place() {
        let mut figure = creature(1.05, 0.5, -1.15, SHOULDER);
        for (human, own) in figure.face.iter_mut().chain(&mut figure.trunk) {
            *own = *human;
        }
        let warp = figure.posed(Mat3::IDENTITY);
        for point in [Vec3::new(4.0, 1.0, 2.0), Vec3::new(0.3, -1.0, 0.6), Vec3::new(-6.0, -5.0, 3.0)] {
            assert!(warp.at(point).distance(point) < 1e-3);
        }
    }

    #[test]
    fn space_in_front_of_any_creature_never_folds() {
        const STEP: f32 = 0.05;
        for figure in creatures() {
            let warp = figure.posed(Mat3::IDENTITY);
            for k in 0..15 * 15 * 6 {
                let point = Vec3::new((k % 15) as f32 - 7.0, (k / 15 % 15) as f32 * 0.7 - 7.0, (k / 225) as f32 * 0.8 + 0.7);
                let slope = Vec3::AXES.map(|axis| (warp.at(point + axis * STEP) - warp.at(point)) / STEP);
                let volume = Mat3::from_cols_array_2d(&slope.map(|v| v.to_array())).determinant();
                assert!(volume > 0.0, "space folds at {point}: {volume}");
            }
        }
    }
}
