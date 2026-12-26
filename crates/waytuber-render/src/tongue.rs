use crate::figure::Triangle;
use crate::solid::{FINE, Solid};
use glam::{Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::f32::consts::TAU;

const WAYS: usize = 12;
const RINGS: [(f32, f32); 3] = [(0.55, 0.75), (0.9, 0.75), (1.0, 1.0)];
pub const CURLS: usize = WAYS * RINGS.len();
const TONGUE_SHARE: f32 = 0.25;
const SLICES: usize = 24;
const STEPS: usize = 40;
const TIP: f32 = 0.85;
const ROOT: f32 = 0.45;
const WALL: f32 = 0.6;
const BENT_BY: f32 = 0.28;
const ROOM: f32 = 1.7;
const HUG: f32 = 0.45;
const EMERGED: f32 = 0.1;
const PUSHES: usize = 3;
const TOPSIDE: f32 = 0.6;
const UNDERSIDE: f32 = 0.8;
const LEVEL: f32 = 0.7;
const ARCH: f32 = 0.7;
const UNDECIDED: f32 = 0.15;
const FLIP_SECS: f32 = 0.1;
const NEARBY: f32 = 1.6;
const SLENDER: f32 = 6.0;
const SUPPLE: usize = 12;
const SPREAD: usize = STEPS / 4;
const CLEARS_LIPS: [f32; 2] = [0.55, 1.0];

pub struct Tongue {
    points: Vec<(Vec3, Vec3)>,
    moved: Vec<bool>,
    faces: Vec<[usize; 3]>,
    joined: Vec<usize>,
    ahead: Vec3,
    along: Vec3,
}

#[derive(Clone, Copy)]
struct Bend {
    at: Vec3,
    along: Vec3,
    turn: Quat,
}

struct Spine {
    knots: Vec<(f32, Bend)>,
}

impl Spine {
    fn through(points: Vec<Vec3>) -> Self {
        let mut knots: Vec<(f32, Bend)> = Vec::with_capacity(points.len());
        for (k, &at) in points.iter().enumerate() {
            let along = (points[(k + 1).min(points.len() - 1)] - points[k.saturating_sub(1)]).normalize();
            let (far, turn) = knots.last().map_or((0.0, Quat::IDENTITY), |(far, last)| {
                (far + last.at.distance(at), Quat::from_rotation_arc(last.along, along) * last.turn)
            });
            knots.push((far, Bend { at, along, turn }));
        }
        Self { knots }
    }

    fn long(&self) -> f32 {
        self.knots[self.knots.len() - 1].0
    }

    fn at(&self, far: f32) -> Bend {
        let next = self.knots.iter().position(|knot| knot.0 > far).unwrap_or(self.knots.len() - 1).max(1);
        let ((from_far, from), (to_far, to)) = (self.knots[next - 1], self.knots[next]);
        let share = (far - from_far) / (to_far - from_far);
        let within = share.clamp(0.0, 1.0);
        Bend {
            at: from.at.lerp(to.at, share),
            along: from.along.lerp(to.along, within).normalize(),
            turn: from.turn.slerp(to.turn, within),
        }
    }

    fn along(&self, point: Vec3) -> f32 {
        let last = self.knots.len() - 2;
        self.knots
            .windows(2)
            .enumerate()
            .map(|(k, ends)| {
                let ((far, from), (_, to)) = (ends[0], ends[1]);
                let way = to.at - from.at;
                let low = if k == 0 { f32::MIN } else { 0.0 };
                let high = if k == last { f32::MAX } else { 1.0 };
                let share = ((point - from.at).dot(way) / way.length_squared()).clamp(low, high);
                (point.distance_squared(from.at + way * share), far + way.length() * share)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0.0, |nearest| nearest.1)
    }
}

fn eased(share: f32) -> f32 {
    let share = share.clamp(0.0, 1.0);
    share * share * (3.0 - 2.0 * share)
}

fn supple(mut line: Vec<Vec3>) -> Vec<Vec3> {
    for _ in 0..SUPPLE {
        let eased: Vec<Vec3> = line.windows(3).map(|near| (near[0] + near[1] * 2.0 + near[2]) / 4.0).collect();
        line[1..=eased.len()].copy_from_slice(&eased);
    }
    line
}

fn spread(pushes: &[(f32, Vec3)]) -> Vec<Vec3> {
    let near = |step: usize| {
        let weighed = pushes.iter().map(move |&(at, push)| push * eased(1.0 - (at - step as f32).abs() / SPREAD as f32));
        let furthest = weighed.clone().map(Vec3::length).fold(0.0, f32::max);
        weighed.sum::<Vec3>().normalize_or_zero() * furthest
    };
    (0..=STEPS).map(near).collect()
}

fn seen_from_below(up: f32) -> bool {
    up > LEVEL
}

fn emerged(step: f32) -> f32 {
    eased(step / (STEPS as f32 * EMERGED))
}

impl Tongue {
    pub fn find(
        points: Vec<(Vec3, Vec3)>,
        faces: Vec<[usize; 3]>,
        pushed: &[Vec3],
        furthest: f32,
        ahead: Vec3,
    ) -> Option<Self> {
        let moved: Vec<bool> = pushed.iter().map(|by| by.dot(ahead) > furthest * TONGUE_SHARE).collect();
        let middle_of = |pushed_by: &dyn Fn(f32) -> bool| {
            let own = || (0..points.len()).filter(|&k| moved[k] && pushed_by(pushed[k].dot(ahead) / furthest));
            own().map(|k| points[k].0).sum::<Vec3>() / own().count() as f32
        };
        let along = (middle_of(&|share| share > TIP) - middle_of(&|share| share < ROOT)).normalize_or(ahead);
        let along = if along.is_finite() { along } else { ahead };
        let faces = faces.into_iter().filter(|face| face.iter().all(|&k| moved[k])).collect();
        let mut first = HashMap::new();
        let joined = points.iter().enumerate().map(|(k, (at, _))| *first.entry(at.to_array().map(f32::to_bits)).or_insert(k)).collect();
        moved.contains(&true).then_some(Self { points, moved, faces, joined, ahead, along })
    }

    pub fn owns(&self, k: usize) -> bool {
        self.moved[k]
    }

    fn own(&self) -> impl Iterator<Item = Vec3> {
        self.points.iter().zip(&self.moved).filter(|(_, moved)| **moved).map(|(&(at, _), _)| at)
    }

    fn normals(&self, at: &[Vec3]) -> Vec<Vec3> {
        let mut facing = vec![Vec3::ZERO; at.len()];
        for face in &self.faces {
            let [a, b, c] = face.map(|k| at[k]);
            face.iter().for_each(|&k| facing[self.joined[k]] += (b - a).cross(c - a));
        }
        self.joined.iter().zip(&self.points).map(|(&k, &(_, modelled))| facing[k].normalize_or(modelled)).collect()
    }

    pub fn surroundings(&self, flesh: &[Triangle]) -> Option<Solid> {
        let long = self.spine().long();
        let mouth = self.own().map(|at| at.y).fold(f32::MIN, f32::max);
        let near = |corner: Vec3| (corner.y - mouth).abs() < long * NEARBY;
        Solid::of(&flesh.iter().filter(|triangle| triangle.iter().copied().all(near)).copied().collect::<Vec<_>>(), FINE)
    }

    fn spine(&self) -> Spine {
        let straight = Spine::through(self.sliced(|at| at.dot(self.along)));
        let bowed = Spine::through(self.sliced(|at| straight.along(at)));
        Spine::through(self.sliced(|at| bowed.along(at)))
    }

    fn sliced(&self, far: impl Fn(Vec3) -> f32) -> Vec<Vec3> {
        let [root, tip] = self.own().map(&far).fold([f32::MAX, f32::MIN], |[low, high], far| [low.min(far), high.max(far)]);
        let mut boxes = [[Vec3::MAX, Vec3::MIN]; SLICES];
        for at in self.own() {
            let slice = ((far(at) - root) / (tip - root) * SLICES as f32) as usize;
            let [low, high] = &mut boxes[slice.min(SLICES - 1)];
            (*low, *high) = (low.min(at), high.max(at));
        }
        supple(boxes.iter().filter(|[low, high]| low.cmple(*high).all()).map(|[low, high]| (low + high) / 2.0).collect())
    }

    fn bent(start: Bend, long: f32, [out, way]: [Vec3; 2], gape: f32, twist: f32, solid: &Solid, [half, thick]: [f32; 2]) -> Vec<Bend> {
        let step = long / STEPS as f32;
        let whole = start.along.angle_between(way);
        let astray = start.along.cross(way).normalize_or_zero();
        let roll = |along: Vec3, k: usize| Quat::from_axis_angle(along, twist * eased(k as f32 / (STEPS as f32 * BENT_BY)));
        let Bend { mut at, mut along, mut turn } = start;
        let mut ways = vec![along];
        for k in 0..STEPS {
            let way = if (at - start.at).dot(out) < gape { out } else { way };
            let left = along.angle_between(way);
            let edgewise = way.reject_from_normalized(along).normalize_or_zero().dot(roll(along, k) * turn * Vec3::X).abs();
            let by = (whole / (STEPS as f32 * BENT_BY)).min(left).min(step / (half * ROOM * edgewise));
            let wanted = if left > 1e-3 { Quat::from_axis_angle(along.cross(way).normalize(), by) * along } else { along };
            let mut next = at + wanted * step;
            let deep = solid.depth(next) + thick;
            if deep > 0.0 {
                next += solid.way_out(next).reject_from_normalized(astray) * deep.min(step) * emerged(k as f32);
            }
            let now = (next - at).normalize();
            turn = Quat::from_rotation_arc(along, now) * turn;
            (at, along) = (next, now);
            ways.push(along);
        }
        ways.push(along);
        let ways = supple(ways);
        let mut last = start;
        ways[..=STEPS]
            .iter()
            .enumerate()
            .map(|(k, way)| {
                let along = way.normalize();
                let at = if k == 0 { start.at } else { last.at + along * step };
                last = Bend { at, along, turn: Quat::from_rotation_arc(last.along, along) * last.turn };
                Bend { turn: roll(along, k) * last.turn, ..last }
            })
            .collect()
    }

    fn turned_to_us(&self, bends: &[Bend], up: f32) -> f32 {
        let (face, share) = if seen_from_below(up) { (Vec3::NEG_Y, UNDERSIDE) } else { (Vec3::Y, TOPSIDE) };
        let seen = |bend: &Bend| {
            let shown = bend.turn * bends[0].turn.conjugate() * face;
            let [shown, us] = [shown, self.ahead].map(|way| way.reject_from_normalized(bend.along));
            Vec2::new(shown.dot(us), bend.along.dot(shown.cross(us)))
        };
        bends[(STEPS as f32 * BENT_BY) as usize..].iter().map(seen).sum::<Vec2>().to_angle() * share
    }

    fn lips(spine: &Spine, solid: &Solid, way: Vec3) -> (f32, f32) {
        let long = spine.long();
        let step = |k: usize| long * k as f32 / STEPS as f32;
        let gape = |far: f32| (0..=STEPS).map(|k| step(k) * WALL).find(|&high| solid.depth(spine.at(far).at + way * high) > 0.0);
        (0..=2 * STEPS).rev().map(step).find_map(|far| Some((far, gape(far)?))).unwrap_or_default()
    }

    pub fn curls(&self, solid: &Solid, to_side: f32) -> Vec<Vec<(usize, Vec3, Vec3)>> {
        let spine = self.spine();
        let tongue = spine.long();
        let own: Vec<(usize, f32)> = (0..self.points.len())
            .filter(|&k| self.moved[k])
            .map(|k| (k, spine.along(self.points[k].0).clamp(0.0, tongue)))
            .collect();
        let across = |k: usize, far: f32| (self.points[k].0 - spine.at(far).at).x;
        let half = own.iter().map(|&(k, far)| across(k, far).abs()).fold(0.0, f32::max);
        let tall = own.iter().map(|&(k, far)| (self.points[k].0 - spine.at(far).at).y.abs()).fold(0.0, f32::max);
        (0..CURLS)
            .map(|curl| {
                let angle = (curl % WAYS) as f32 / WAYS as f32 * TAU;
                let (turned, reaching) = RINGS[curl / WAYS];
                let (side, up) = (angle.sin(), angle.cos());
                let out = Vec3::new(side * to_side, up, 0.0);
                let (lips, gape) = Self::lips(&spine, solid, out);
                let start = spine.at(lips);
                let ways = [out, (out - self.ahead * HUG).normalize()].map(|full| {
                    let axis = start.along.cross(full).normalize();
                    Quat::from_axis_angle(axis, start.along.angle_between(full) * turned) * start.along
                });
                let arch = ARCH * turned * side.abs() * (1.0 - up.abs());
                let reaching = reaching * (SLENDER * half / tongue).min(1.0);
                let bent = |twist: f32| Self::bent(start, tongue * reaching, ways, gape, twist, solid, [half, tall]);
                let bends = bent(self.turned_to_us(&bent(0.0), up) * turned);
                let placed: Vec<_> = own
                    .iter()
                    .map(|&(k, far)| {
                        let at = self.points[k].0;
                        let was = spine.at(far);
                        let path = far + lips * far / tongue;
                        let placed = |now: Bend, arch: f32| {
                            let arched = at - was.at - Vec3::Y * arch * across(k, far).powi(2) / half;
                            now.at + now.turn * was.turn.conjugate() * arched
                        };
                        if path <= lips {
                            return (k, placed(spine.at(path), 0.0), 0.0);
                        }
                        let step = (path - lips) / tongue * STEPS as f32;
                        let before = (step as usize).min(STEPS - 1);
                        let (from, to, share) = (bends[before], bends[before + 1], step - before as f32);
                        let bend = Bend {
                            at: from.at.lerp(to.at, share),
                            along: to.along,
                            turn: from.turn.slerp(to.turn, share),
                        };
                        (k, placed(bend, arch * eased(step / (STEPS as f32 * BENT_BY))), step)
                    })
                    .collect();
                let out_of_face = |own: Vec3| solid.way_out(own) * (solid.depth(own) + solid.cell).max(0.0);
                let clear = (0..PUSHES).fold(placed, |placed, _| {
                    let pushes: Vec<_> = placed.iter().map(|&(_, own, step)| (step, out_of_face(own) * emerged(step))).collect();
                    let pushed = spread(&pushes);
                    placed
                        .into_iter()
                        .map(|(k, own, step)| {
                            let before = (step as usize).min(STEPS - 1);
                            (k, own + pushed[before].lerp(pushed[before + 1], step - before as f32) * emerged(step), step)
                        })
                        .collect()
                });
                let mut licking: Vec<Vec3> = self.points.iter().map(|point| point.0).collect();
                clear.iter().for_each(|&(k, own, _)| licking[k] = own);
                let normals = self.normals(&licking);
                clear.into_iter().map(|(k, own, _)| (k, own - self.points[k].0, normals[k] - self.points[k].1)).collect()
            })
            .collect()
    }
}

pub fn bend(out: f32) -> f32 {
    eased((out - CLEARS_LIPS[0]) / (CLEARS_LIPS[1] - CLEARS_LIPS[0]))
}

#[derive(Default)]
pub struct Flip {
    topside: bool,
    turned: f32,
}

impl Flip {
    pub fn follow(&mut self, side: f32, up: f32, dt: f32) {
        let steep = up / side.hypot(up) - LEVEL;
        if steep.abs() > UNDECIDED {
            self.topside = steep < 0.0;
        }
        let step = if self.topside { dt } else { -dt } / FLIP_SECS;
        self.turned = (self.turned + step).clamp(0.0, 1.0);
    }

    pub fn shares(&self, side: f32, up: f32) -> impl Iterator<Item = (usize, f32)> {
        let far = side.hypot(up).min(1.0);
        let turn = side.atan2(up).rem_euclid(TAU) / TAU * WAYS as f32;
        let (way, between) = (turn as usize, turn.fract());
        let below = |way: usize| seen_from_below((way as f32 / WAYS as f32 * TAU).cos());
        let between = match (below(way), below(way + 1)) {
            (true, false) => eased(self.turned),
            (false, true) => eased(1.0 - self.turned),
            _ => between,
        };
        (0..RINGS.len()).flat_map(move |ring| {
            let past = far * RINGS.len() as f32 - (ring + 1) as f32;
            let share = if ring + 1 == RINGS.len() { 1.0 + past } else { 1.0 - past.abs() }.max(0.0);
            [(way, 1.0 - between), (way + 1, between)].map(|(way, part)| (ring * WAYS + way % WAYS, share * part))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::figure::tests::block;

    fn tongue() -> (Tongue, Solid) {
        let grid = |k: usize| Vec3::new([-0.2, 0.0, 0.2][k % 3], [-0.05, 0.05][k / 3 % 2], (k / 6) as f32 * 0.1 - 0.5);
        let points: Vec<_> = (0..6 * 21).map(|k| (grid(k), Vec3::Y)).collect();
        let pushed = vec![Vec3::Z; points.len()];
        let head = block(Vec3::new(-1.0, -1.0, -2.0), Vec3::new(1.0, 1.5, 0.0));
        let ring = [3, 4, 5, 2, 1, 0];
        let faces = (0..20 * 6).flat_map(|k| {
            let [here, next] = [ring[k % 6], ring[(k + 1) % 6]].map(|corner| corner + k / 6 * 6);
            [[here, here + 6, next], [next, here + 6, next + 6]]
        });
        (Tongue::find(points, faces.collect(), &pushed, 1.0, Vec3::Z).unwrap(), Solid::of(&head, FINE).unwrap())
    }

    #[test]
    fn the_tongue_licks_all_the_way_round_without_entering_the_face() {
        let (tongue, solid) = tongue();
        let tip = tongue.points.len() - 5;
        for (curl, moved) in tongue.curls(&solid, 1.0).into_iter().enumerate().skip(CURLS - WAYS) {
            let angle = (curl % WAYS) as f32 / WAYS as f32 * TAU;
            let at = |k: usize| moved.iter().find(|entry| entry.0 == k).map(|entry| tongue.points[k].0 + entry.1).unwrap();
            let reached = at(tip).truncate();
            assert!(reached.length() > 0.7, "curl {curl} only reaches {reached}");
            assert!(reached.normalize().dot(glam::Vec2::new(angle.sin(), angle.cos())) > 0.95, "curl {curl} goes to {reached}");
            let deepest = moved
                .iter()
                .map(|&(k, by, _)| tongue.points[k].0 + by)
                .filter(|at| at.truncate().length() > 0.4)
                .map(|at| solid.depth(at))
                .fold(f32::MIN, f32::max);
            assert!((-0.2..0.05).contains(&deepest), "curl {curl} is {deepest} deep");
        }
    }

    #[test]
    fn a_tongue_leaves_a_mouth_that_gapes_as_far_as_half_the_tongue_before_it_bends() {
        let (tongue, _) = tongue();
        let palate = Solid::of(&block(Vec3::new(-1.0, 0.9, -2.0), Vec3::new(1.0, 1.5, 0.0)), FINE).unwrap();
        let (lips, _) = Tongue::lips(&tongue.spine(), &palate, Vec3::Y);
        assert!((lips - 0.5).abs() < 0.1, "the tongue bends {lips} from its root");
    }

    #[test]
    fn a_tongue_on_its_way_out_never_cuts_through_the_chin() {
        const PUSH: f32 = 1.6;
        let (tongue, solid) = tongue();
        let curls = tongue.curls(&solid, 1.0);
        for (degrees, tenths) in (0..12).flat_map(|k| (1..=10).map(move |tenths| (k * 30, tenths))) {
            let out = tenths as f32 / 10.0;
            let (side, up) = (degrees as f32).to_radians().sin_cos();
            let bent = bend(out);
            let mut flip = Flip::default();
            flip.follow(side, up, FLIP_SECS);
            let mut at: Vec<Vec3> = tongue.points.iter().map(|&(at, _)| at - Vec3::Z * PUSH * (1.0 - out)).collect();
            for (curl, share) in flip.shares(side * bent, up * bent) {
                curls[curl].iter().for_each(|&(k, by, _)| at[k] += by * share * out);
            }
            let deepest = at
                .iter()
                .filter(|at| at.truncate().length() > 0.4)
                .map(|&at| solid.depth(at))
                .fold(f32::MIN, f32::max);
            assert!(deepest < 0.1, "at {degrees} degrees and {out} out the tongue is {deepest} deep");
        }
    }

    #[test]
    fn the_tongue_shows_its_flat_whichever_way_it_licks() {
        let (tongue, solid) = tongue();
        let curls = tongue.curls(&solid, 1.0);
        let [left, right] = [tongue.points.len() - 18, tongue.points.len() - 16];
        let mut flip = Flip::default();
        for degrees in (0..720).step_by(5) {
            let (side, up) = (degrees as f32).to_radians().sin_cos();
            flip.follow(side, up, FLIP_SECS);
            let at = |k: usize| {
                let moved = |curl: usize| curls[curl].iter().find(|entry| entry.0 == k).unwrap().1;
                tongue.points[k].0 + flip.shares(side, up).map(|(curl, share)| moved(curl) * share).sum::<Vec3>()
            };
            let wide = at(left).truncate().distance(at(right).truncate());
            assert!(wide > 0.2, "licking to {degrees} degrees shows only {wide} of 0.4");
        }
    }

    #[test]
    fn a_wide_tongue_turns_to_the_side_without_folding_its_inner_edge() {
        let far = Solid::of(&block(Vec3::new(-9.0, -9.0, -9.0), Vec3::new(9.0, -8.0, 9.0)), FINE).unwrap();
        let (half, long) = (0.5, 2.0);
        let start = Bend { at: Vec3::ZERO, along: Vec3::Z, turn: Quat::IDENTITY };
        let bends = Tongue::bent(start, long, [Vec3::X; 2], 0.0, 0.0, &far, [half, 0.05]);
        let edge: Vec<Vec3> = bends.iter().map(|bend| bend.at + bend.turn * Vec3::X * half).collect();
        let kept = edge.windows(2).zip(&bends).map(|(ends, bend)| (ends[1] - ends[0]).dot(bend.along)).fold(f32::MAX, f32::min);
        assert!(kept > 0.3 * long / STEPS as f32, "two neighbours on the edge are {kept} apart");
    }

    #[test]
    fn a_tongue_that_winds_out_of_the_throat_still_lies_flat_on_the_nose() {
        let (mut tongue, solid) = tongue();
        let wound = |at: Vec3| at + Vec3::X * 5.0 * (-0.4 - at.z).max(0.0) - Vec3::Y * 5.0 * (-0.2 - at.z).clamp(0.0, 0.2);
        tongue.points.iter_mut().for_each(|(at, _)| *at = wound(*at));
        let up = &tongue.curls(&solid, 1.0)[CURLS - WAYS];
        let at = |k: usize| up.iter().find(|entry| entry.0 == k).map(|entry| tongue.points[k].0 + entry.1).unwrap();
        let wide = at(tongue.points.len() - 18).truncate().distance(at(tongue.points.len() - 16).truncate());
        assert!(wide > 0.35, "the tongue shows only {wide} of 0.4");
    }

    #[test]
    fn a_bumpy_cheek_lifts_the_tongue_without_tearing_it() {
        let (tongue, _) = tongue();
        let cheek = |right: f32| block(Vec3::new(right - 0.04, -0.3, -0.1), Vec3::new(right + 0.04, 0.0, 0.15));
        let mut face = block(Vec3::new(-1.0, -1.0, -2.0), Vec3::new(1.0, 1.5, 0.0));
        face.extend([-0.6, 0.6].into_iter().flat_map(cheek));
        for (curl, moved) in tongue.curls(&Solid::of(&face, FINE).unwrap(), 1.0).into_iter().enumerate() {
            let at: Vec<Vec3> = moved.iter().map(|&(k, by, _)| tongue.points[k].0 + by).collect();
            let widths: Vec<f32> = at.chunks(3).map(|row| row[0].distance(row[2])).collect();
            let torn = widths.windows(3).step_by(2).map(|near| (near[2] - near[0]).abs()).fold(0.0, f32::max);
            assert!(torn < 0.02, "curl {curl} changes its width by {torn} between neighbours");
        }
    }

    #[test]
    fn a_licking_tongue_is_lit_as_it_lies_whatever_its_modelled_normals_say() {
        let (mut tongue, solid) = tongue();
        tongue.points.iter_mut().enumerate().for_each(|(k, (_, normal))| *normal = Vec3::new((k as f32).sin(), 1.0, 0.0).normalize());
        let up = &tongue.curls(&solid, 1.0)[CURLS - WAYS];
        let lit = |k: usize| up.iter().find(|entry| entry.0 == k).map(|entry| tongue.points[k].1 + entry.2).unwrap();
        for under in (tongue.points.len() - 41..tongue.points.len() - 6).step_by(6) {
            assert!(lit(under).z > 0.9, "the underside we see is lit along {}", lit(under));
        }
    }

    fn drooping(row: impl Fn(f32) -> f32) -> Tongue {
        let (mut tongue, _) = tongue();
        tongue.points.iter_mut().for_each(|(at, _)| {
            at.z = row(at.z);
            at.y -= 0.4 * at.z.max(0.0).powi(2);
        });
        tongue
    }

    #[test]
    fn a_drooping_tongue_modelled_in_uneven_rows_straightens_without_ripples() {
        let tongue = drooping(|z| 1.5 - 2.0 * (0.75 - z / 2.0).powf(1.6));
        let ways: Vec<Vec3> = tongue.spine().knots.windows(2).map(|ends| (ends[1].1.at - ends[0].1.at).normalize()).collect();
        let bends: Vec<f32> = ways.windows(2).map(|near| near[0].cross(near[1]).x).collect();
        let rippled = bends.windows(2).map(|near| (near[1] - near[0]).abs()).fold(0.0, f32::max);
        assert!(rippled < 0.03, "neighbouring slices bend {rippled} apart");
    }

    #[test]
    fn a_drooping_tongue_licks_over_the_upper_lip_and_not_behind_it() {
        let tongue = drooping(|z| z);
        let tip = tongue.points.len() - 5;
        for gape in [0.2, 0.5, 0.8] {
            let lip = Solid::of(&block(Vec3::new(-1.0, gape, -0.3), Vec3::new(1.0, 1.5, 0.0)), FINE).unwrap();
            let curls = tongue.curls(&lip, 1.0);
            for ring in 0..RINGS.len() {
                let reached = tongue.points[tip].0 + curls[ring * WAYS].iter().find(|entry| entry.0 == tip).unwrap().1;
                assert!(reached.z > 0.0, "ring {ring} of a mouth open by {gape} ends at {reached}");
            }
        }
    }

    #[test]
    fn a_tongue_held_between_two_ways_keeps_to_one_of_them() {
        let mut flip = Flip::default();
        for start in [0.0_f32, 90.0] {
            (0..10).for_each(|_| flip.follow(start.to_radians().sin(), start.to_radians().cos(), FLIP_SECS / 3.0));
            let kept = flip.turned;
            for trembling in [44.0_f32, 47.0, 43.0, 46.0] {
                flip.follow(trembling.to_radians().sin(), trembling.to_radians().cos(), FLIP_SECS / 3.0);
                assert_eq!(flip.turned, kept);
            }
        }
    }

    #[test]
    fn any_direction_is_a_smooth_mix_of_its_neighbours() {
        for k in 0..100 {
            let (angle, far) = (k as f32 * 0.37, (k % 10) as f32 / 10.0);
            let flip = Flip { topside: true, turned: far };
            let weight: f32 = flip.shares(angle.sin() * far, angle.cos() * far).map(|(_, share)| share).sum();
            assert!((weight - (far * RINGS.len() as f32).min(1.0)).abs() < 1e-3);
            assert!(flip.shares(angle.sin(), angle.cos()).all(|(curl, share)| curl < CURLS && share >= 0.0));
        }
    }
}
