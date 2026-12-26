use glam::{Mat3, Quat, Vec2, Vec3};
use waytuber_core::Lens;

pub const MARKS: usize = 21;
pub const BONES: usize = 16;
pub const PALM: [usize; 4] = [0, 5, 9, 17];
const UNKNOWNS: usize = BONES * 3;
const ROUNDS: usize = 4;
const THUMB: usize = 4;
const HABIT: f32 = 0.3;
const DEEP: f32 = 0.3;

type Matrix = [[f32; UNKNOWNS]; UNKNOWNS];

pub struct Rig {
    pub known: [bool; BONES],
    pub rest: [Vec3; BONES],
    pub flesh: [Vec3; MARKS],
}

pub struct Grip {
    pub turns: [Quat; BONES],
    pub marks: [Vec3; MARKS],
}

pub const fn carrier(mark: usize) -> usize {
    if mark == 0 {
        return 0;
    }
    let (finger, along) = ((mark - 1) / 4, (mark - 1) % 4);
    1 + finger * 3 + if along == 3 { 2 } else { along }
}

const fn above(bone: usize) -> Option<usize> {
    match bone {
        0 => None,
        1 | 4 | 7 | 10 | 13 => Some(0),
        _ => Some(bone - 1),
    }
}

fn chain(bone: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(bone), |&bone| above(bone))
}

pub fn centre(marks: &[Vec3; MARKS]) -> Vec3 {
    PALM.map(|k| marks[k]).iter().sum::<Vec3>() / PALM.len() as f32
}

pub fn palm_frame(marks: &[Vec3; MARKS]) -> Mat3 {
    let [wrist, index, middle, little] = PALM.map(|k| marks[k]);
    let along = (middle - wrist).normalize_or(Vec3::Y);
    let across = (index - little)
        .reject_from_normalized(along)
        .try_normalize()
        .unwrap_or_else(|| along.any_orthonormal_vector());
    Mat3::from_cols(across, along, across.cross(along))
}

fn folded(hinge: Vec3, from: Vec3, to: Vec3) -> Quat {
    let [from, to] = [from, to].map(|way| way.reject_from_normalized(hinge));
    Quat::from_axis_angle(hinge, hinge.dot(from.cross(to)).atan2(from.dot(to)))
}

fn spread(marks: &[Vec3; MARKS], known: &[bool; MARKS]) -> f32 {
    let count = known.iter().filter(|&&known| known).count() as f32;
    let sum: f32 = marks.iter().zip(known).filter(|(_, known)| **known).map(|(at, _)| at.truncate().length_squared()).sum();
    (sum / count).sqrt()
}

fn solve(matrix: &mut Matrix, side: &mut [f32; UNKNOWNS]) {
    for i in 0..UNKNOWNS {
        for j in 0..=i {
            let known: f32 = (0..j).map(|k| matrix[i][k] * matrix[j][k]).sum();
            let left = matrix[i][j] - known;
            matrix[i][j] = if i == j { left.sqrt() } else { left / matrix[j][j] };
        }
    }
    for i in 0..UNKNOWNS {
        let known: f32 = (0..i).map(|k| matrix[i][k] * side[k]).sum();
        side[i] = (side[i] - known) / matrix[i][i];
    }
    for i in (0..UNKNOWNS).rev() {
        let known: f32 = (i + 1..UNKNOWNS).map(|k| matrix[k][i] * side[k]).sum();
        side[i] = (side[i] - known) / matrix[i][i];
    }
}

impl Rig {
    pub fn known_marks(&self) -> [bool; MARKS] {
        std::array::from_fn(|mark| self.known[carrier(mark)])
    }

    pub fn joints(&self, turns: &[Quat; BONES]) -> [Vec3; BONES] {
        let mut at = [Vec3::ZERO; BONES];
        for bone in 1..BONES {
            let root = above(bone).unwrap_or(0);
            at[bone] = at[root] + turns[root] * (self.rest[bone] - self.rest[root]);
        }
        at
    }

    pub fn marks(&self, turns: &[Quat; BONES]) -> [Vec3; MARKS] {
        let joints = self.joints(turns);
        std::array::from_fn(|mark| {
            let bone = carrier(mark);
            joints[bone] + turns[bone] * self.flesh[mark]
        })
    }

    fn copied(&self, wanted: &[Vec3; MARKS]) -> [Quat; BONES] {
        let rest = self.marks(&[Quat::IDENTITY; BONES]);
        let still = palm_frame(&rest);
        let palm = Quat::from_mat3(&(palm_frame(wanted) * still.transpose())).normalize();
        let mut turns = [palm; BONES];
        for mark in (1..MARKS).filter(|mark| mark % 4 != 0) {
            let way = |marks: &[Vec3; MARKS]| (marks[mark + 1] - marks[mark]).try_normalize();
            if let (true, Some(own), Some(asked)) = (self.known[carrier(mark)], way(&rest), way(wanted)) {
                let asked = palm.conjugate() * asked;
                let curl = if mark > THUMB { folded(still.x_axis, own, asked) } else { Quat::IDENTITY };
                turns[carrier(mark)] = palm * Quat::from_rotation_arc(curl * own, asked) * curl;
            }
        }
        turns
    }

    pub fn grip(&self, wanted: &[Vec3; MARKS], lens: Lens, palm_at: Vec3) -> Grip {
        let known = self.known_marks();
        let asked_size = spread(wanted, &known);
        let mut turns = self.copied(wanted);
        let mut strayed = [0.0; UNKNOWNS];
        for _ in 0..ROUNDS {
            let joints = self.joints(&turns);
            let marks = self.marks(&turns);
            let place = palm_at - centre(&marks);
            let seen = marks.map(|at| lens.seen(place + at));
            let middle = centre(&seen);
            let seen = seen.map(|at| at - middle);
            let size = spread(&seen, &known);

            let mut slopes = [[Vec3::ZERO; UNKNOWNS]; MARKS];
            for mark in (0..MARKS).filter(|&mark| known[mark]) {
                let at = place + marks[mark];
                let near = lens.0.z / (lens.0.z - at.z);
                let slant: Vec2 = (at - lens.0).truncate() * near / (lens.0.z - at.z);
                for bone in chain(carrier(mark)) {
                    let arm = marks[mark] - joints[bone];
                    for (axis, way) in Vec3::AXES.into_iter().enumerate() {
                        let moved = way.cross(arm);
                        slopes[mark][bone * 3 + axis] =
                            (moved.truncate() * near + slant * moved.z).extend(moved.z) / size;
                    }
                }
            }
            let count = known.iter().filter(|&&known| known).count() as f32;
            let mut matrix = [[0.0; UNKNOWNS]; UNKNOWNS];
            let mut side: [f32; UNKNOWNS] = std::array::from_fn(|k| -HABIT * HABIT * strayed[k]);
            let drift: [Vec3; UNKNOWNS] =
                std::array::from_fn(|k| PALM.iter().map(|&mark| slopes[mark][k]).sum::<Vec3>() / PALM.len() as f32);
            let growth: [f32; UNKNOWNS] = std::array::from_fn(|k| {
                let grown = |mark: usize| seen[mark].truncate().dot((slopes[mark][k] - drift[k]).truncate());
                (0..MARKS).filter(|&mark| known[mark]).map(grown).sum::<f32>() / (count * size)
            });
            for mark in (0..MARKS).filter(|&mark| known[mark]) {
                let shape = seen[mark] / size;
                let gap = wanted[mark] / asked_size - shape;
                let slope: [Vec3; UNKNOWNS] =
                    std::array::from_fn(|k| slopes[mark][k] - drift[k] - shape * growth[k]);
                for (axis, trust) in [1.0, 1.0, DEEP * DEEP].into_iter().enumerate() {
                    let row: [f32; UNKNOWNS] = std::array::from_fn(|k| slope[k][axis]);
                    for i in 0..UNKNOWNS {
                        side[i] += trust * row[i] * gap[axis];
                        let pull = trust * row[i];
                        for j in 0..=i {
                            matrix[i][j] += pull * row[j];
                        }
                    }
                }
            }
            (0..UNKNOWNS).for_each(|k| matrix[k][k] += HABIT * HABIT);
            solve(&mut matrix, &mut side);
            let mut above_turns = [Quat::IDENTITY; BONES];
            for bone in 0..BONES {
                let own = Quat::from_scaled_axis(Vec3::from_slice(&side[bone * 3..]));
                above_turns[bone] = above(bone).map_or(Quat::IDENTITY, |root| above_turns[root]) * own;
                turns[bone] = (above_turns[bone] * turns[bone]).normalize();
            }
            strayed.iter_mut().zip(side).for_each(|(sum, step)| *sum += step);
        }
        Grip { turns, marks: self.marks(&turns) }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    const LENS: Lens = Lens(Vec3::new(0.0, 0.3, 16.0));

    fn rig(phalanx: f32, palm: f32, puffed: f32) -> Rig {
        let mut rest = [Vec3::ZERO; BONES];
        for finger in 0..5 {
            let across = 0.45 - 0.22 * finger as f32;
            let root = if finger == 0 { Vec3::new(0.35, 0.3, 0.2) } else { Vec3::new(across + 0.1, 1.0, 0.0) } * palm;
            let way = if finger == 0 { Vec3::new(0.6, 0.7, 0.3).normalize() } else { Vec3::Y };
            (0..3).for_each(|k| rest[1 + finger * 3 + k] = root + way * phalanx * k as f32);
        }
        let flesh = std::array::from_fn(|mark| {
            let tip = if mark > 0 && mark % 4 == 0 { Vec3::Y * phalanx } else { Vec3::ZERO };
            tip + Vec3::new(0.0, 0.3, 1.0) * puffed
        });
        Rig { known: [true; BONES], rest, flesh }
    }

    fn gesture(rig: &Rig, bends: [f32; 5]) -> [Vec3; MARKS] {
        let palm = Quat::from_euler(glam::EulerRot::YXZ, 0.3, -0.2, 0.25);
        let mut turns = [palm; BONES];
        for bone in 1..BONES {
            let root = above(bone).unwrap_or(0);
            turns[bone] = turns[root] * Quat::from_rotation_x(bends[(bone - 1) / 3]);
        }
        let marks = rig.marks(&turns);
        let middle = centre(&marks);
        let seen = marks.map(|at| LENS.seen(Vec3::new(3.0, -1.0, 2.0) + at - middle));
        let middle = centre(&seen);
        seen.map(|at| at - middle)
    }

    fn looks_off(grip: &Grip, wanted: &[Vec3; MARKS]) -> f32 {
        let known = [true; MARKS];
        let middle = centre(&grip.marks);
        let seen = grip.marks.map(|at| LENS.seen(Vec3::new(3.0, -1.0, 2.0) + at - middle));
        let middle = centre(&seen);
        let seen = seen.map(|at| at - middle);
        let (own, asked) = (spread(&seen, &known), spread(wanted, &known));
        (0..MARKS).map(|k| (seen[k] / own - wanted[k] / asked).truncate().length()).sum::<f32>() / MARKS as f32
    }

    #[test]
    fn a_gesture_looks_the_same_on_hands_built_differently() {
        let human = rig(0.36, 1.0, 0.0);
        for bends in [[0.0; 5], [0.3, 0.1, 1.2, 1.3, 1.3], [0.5, 0.9, 0.9, 0.9, 0.9], [0.2, 0.0, 0.0, 1.3, 1.4]] {
            let wanted = gesture(&human, bends);
            let same = looks_off(&human.grip(&wanted, LENS, Vec3::new(3.0, -1.0, 2.0)), &wanted);
            assert!(same < 0.01, "a human hand changed its look by {same}");
            for other in [rig(0.25, 1.2, 0.1), rig(0.5, 0.8, 0.05), rig(0.18, 0.9, 0.15)] {
                let copied = Grip { turns: other.copied(&wanted), marks: other.marks(&other.copied(&wanted)) };
                let (before, after) = (
                    looks_off(&copied, &wanted),
                    looks_off(&other.grip(&wanted, LENS, Vec3::new(3.0, -1.0, 2.0)), &wanted),
                );
                assert!(after < 0.75 * before, "{bends:?}: {before} became only {after}");
            }
        }
    }

    #[test]
    fn a_fist_folds_over_the_palm_without_rolling_the_fingers() {
        let human = rig(0.36, 1.0, 0.0);
        let fist = |lean: f32| Quat::from_rotation_x(1.7) * Quat::from_rotation_z(lean);
        for lean in [-0.2, 0.0, 0.2] {
            let mut turns = [Quat::IDENTITY; BONES];
            (4..BONES).for_each(|bone| turns[bone] = fist(lean));
            let copied = human.copied(&human.marks(&turns));
            for bone in (4..BONES).step_by(3) {
                let off = copied[bone].angle_between(fist(lean));
                assert!(off < 0.12, "finger bone {bone} leaning by {lean} is turned {off} too far");
            }
        }
    }

    #[test]
    fn a_paw_without_all_the_fingers_still_follows() {
        let mut paw = rig(0.2, 0.7, 0.1);
        (10..13).for_each(|bone| paw.known[bone] = false);
        let wanted = gesture(&rig(0.36, 1.0, 0.0), [0.4; 5]);
        let grip = paw.grip(&wanted, LENS, Vec3::new(3.0, -1.0, 2.0));
        assert!(grip.turns.iter().all(|turn| turn.is_finite()));
        let palms = [palm_frame(&grip.marks), palm_frame(&wanted)].map(|palm| Quat::from_mat3(&palm));
        assert!(palms[0].angle_between(palms[1]) < 0.35);
    }
}
