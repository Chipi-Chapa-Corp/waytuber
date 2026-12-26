use crate::figure::{Figure, HEAD_ROOM, Moved, middle, off_the_face};
use crate::grip::{BONES, Grip, MARKS, Rig, carrier, centre, palm_frame};
use crate::solid::Solid;
use glam::{Affine3A, FloatExt, Mat3, Mat4, Quat, Vec3};
use std::{
    collections::{BTreeMap, HashMap},
    f32::consts::SQRT_2,
};
use waytuber_core::{HandPose, Lens, Likeness};

const FINGERS: [[&str; 3]; 5] = [
    ["ThumbMetacarpal", "ThumbProximal", "ThumbDistal"],
    ["IndexProximal", "IndexIntermediate", "IndexDistal"],
    ["MiddleProximal", "MiddleIntermediate", "MiddleDistal"],
    ["RingProximal", "RingIntermediate", "RingDistal"],
    ["LittleProximal", "LittleIntermediate", "LittleDistal"],
];
const EYES_FROM_HEAD: Vec3 = Vec3::new(0.0, 0.068, 0.09);
const HUMAN_EYE_SPAN: f32 = 0.063;
const HUMAN_EYE_DEPTH: f32 = 0.012;
pub const HUMAN_HAND: f32 = 0.188;
const HUMAN_PALM_WIDTH: f32 = 0.085;
pub const HUMAN_PALM_DEPTH: f32 = 0.014;
const HUMAN_REACH: f32 = 8.4;
const HEAD: Vec3 = Vec3::new(0.0, 0.08, -1.2);
const HEAD_RADIUS: f32 = 2.06;
const TOUCH_DEPTH: f32 = 0.5;
const CHEST: Vec3 = Vec3::new(0.0, -2.6, -1.5);
const TORSO_RADIUS: f32 = 2.46;
const BESIDE: f32 = 3.0;
const CLOSE: f32 = 0.35;
const CONTACT: f32 = 6.0;
const FACE_DEPTH: f32 = 0.5;
pub const STILL: f32 = 1e-3;
const PINCHES: [usize; 3] = [24, 32, 64];
const SOFT: f32 = 0.02;
pub const SUNK: f32 = 0.06;
const PUSHES: usize = 40;
const ASIDE: [Vec3; 7] = [Vec3::new(0.0, 0.0, 1.5), Vec3::new(0.0, -1.0, 1.0), Vec3::new(0.7, 0.0, 0.0), Vec3::new(0.7, 0.4, 0.3), Vec3::new(1.5, 0.0, 0.0), Vec3::new(1.2, 0.0, 1.5), Vec3::new(1.2, 0.0, -1.5)];
const ELBOW_WORTH: f32 = 1.0;
const GRASP_WORTH: f32 = 10.0;
const DEAR: Vec3 = Vec3::new(1.2, 1.2, 0.7);
const HABIT: f32 = 0.5;
const DREAD: f32 = 1e5;
const LEAP_DREAD: f32 = 1e2;
const PATIENCE: f32 = 0.2;
const STRIDES: usize = 5;
const WALL_DREAD: f32 = 30.0;
const DETOURS: [Vec3; 6] = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];
const HIDDEN_WORTH: f32 = 100.0;
const BESIDE_HEAD: [f32; 2] = [-2.0, -1.0];
const SIGHT_STEPS: usize = 8;
const NUDGE_LAG: f32 = 0.07;
const HALFWAY: f32 = 0.5;
const SWIFTEST: f32 = 4.0;
const BOW: f32 = 0.8;
const HAND_THRUST: f32 = 700.0;
const HANGING: [Vec3; 2] = [Vec3::new(0.325, -0.945, 0.05), Vec3::new(0.255, -0.95, 0.175)];
const HUNG_ASIDE: Vec3 = Vec3::new(-0.5, 0.0, 0.866);
const HUNG_WIDEST: usize = 90;
const ELBOW_HABIT: Vec3 = Vec3::new(0.165, -0.21, 0.035);
const HELD_OUT: Vec3 = Vec3::new(0.5, 0.5, 0.7);
const STRETCH: f32 = 0.985;
const STIFF: f32 = 0.05;
const ELBOW_SHARE: f32 = 0.5;
const FOREARM_SHARE: f32 = 0.5;
const MAX_FOREARM_TWIST: f32 = 1.5;
const ELBOW_TRIES: i32 = 12;
const MAX_ELBOW_TURN: f32 = 1.8;
const EASY_WRIST: f32 = 0.9;
const WRIST_WORTH: f32 = 3.0;
const ELBOW_BLUR: f32 = 0.1;
const ELBOW_NEAR: f32 = 0.3;
const SHOULDER_BACK: [f32; 2] = [0.1, 0.4];
const FOREARM_BACK: f32 = 0.3;
const SHOULDER_ACROSS: f32 = 0.4;
const AWKWARD_WORTH: f32 = 8.0;
const FOLDED: f32 = 0.6;
const ARMPIT: Vec3 = Vec3::new(0.0, -0.35, -0.35);
const ELBOW_DREAD: f32 = 4.0;
const OWN_ELBOW: f32 = 2.0;
const ELBOW_STAY: f32 = 0.5;
const ELBOW_RAISED: f32 = 3.0;
const ELBOW_LAG: f32 = 0.08;
const ELBOW_PACE: f32 = 4.0;
const MAX_WRIST_SWING: f32 = 1.2;
const MAX_WRIST_TWIST: f32 = 1.2;

pub struct Eyes {
    head: usize,
    offset: Vec3,
    pub span: f32,
}

#[derive(Clone, Copy)]
pub struct View<'a> {
    pub world: &'a [Mat4],
    pub rest: &'a [Quat],
    pub camera: Vec3,
    pub facing: Quat,
}

impl View<'_> {
    pub fn at(&self, node: usize) -> Vec3 {
        self.world[node].w_axis.truncate()
    }

    fn turned(&self, node: usize) -> Quat {
        let turn = self.world[node].to_scale_rotation_translation().1 * self.rest[node].conjugate();
        (self.facing.conjugate() * turn * self.facing).normalize()
    }
}

impl Eyes {
    pub fn find(bones: &HashMap<String, usize>, world: &[Mat4], facing: Quat, lids: &[Moved]) -> Option<Self> {
        let head = *bones.get("head")?;
        let at = |bone: &str| bones.get(bone).map(|&node| world[node].w_axis.truncate());
        let origin = world[head].w_axis.truncate();
        let lid = |side: f32| {
            let own = lids.iter().filter(|(at, _)| (facing.conjugate() * (at - origin)).x * side > 0.0);
            middle(&own.copied().collect::<Vec<_>>())
        };
        let (left, right) = (at("leftEye").or(lid(1.0)), at("rightEye").or(lid(-1.0)));
        let (offset, span) = match (left, right) {
            (Some(left), Some(right)) => ((left + right) / 2.0 - origin, left.distance(right)),
            _ => (facing * EYES_FROM_HEAD, HUMAN_EYE_SPAN),
        };
        Some(Self { head, offset, span })
    }

    pub fn scale(&self) -> f32 {
        self.span / HUMAN_EYE_SPAN
    }

    pub fn turn(&self, depth: f32) -> f32 {
        (HUMAN_EYE_DEPTH * self.scale() / depth).min(1.0)
    }

    pub fn from_between(&self, view: &View, point: Vec3) -> Vec3 {
        view.facing.conjugate() * (point - self.at(view)) / self.span
    }

    pub fn to_world(&self, view: &View) -> Mat4 {
        Mat4::from_scale_rotation_translation(Vec3::splat(self.span), view.facing, self.at(view))
    }

    pub fn head_turn(&self, view: &View) -> Quat {
        view.turned(self.head)
    }

    pub fn lens(&self, view: &View) -> Lens {
        Lens(self.from_between(view, view.camera))
    }

    fn at(&self, view: &View) -> Vec3 {
        let turn = view.facing * view.turned(self.head) * view.facing.conjugate();
        view.at(self.head) + turn * self.offset
    }
}

pub fn mirrored(way: Vec3, side: usize) -> Vec3 {
    way * Vec3::new([1.0, -1.0][side], 1.0, 1.0)
}

struct Flesh {
    part: usize,
    node: usize,
    off: Vec3,
    spared: [f32; PLACES],
}

struct Stick {
    node: usize,
    ends: [Vec3; 2],
    thick: f32,
}

pub struct Rod {
    ends: [Vec3; 2],
    thick: f32,
}

impl Rod {
    fn off(&self, point: Vec3) -> Vec3 {
        let [from, to] = self.ends;
        let along = to - from;
        let share = (point - from).dot(along) / along.length_squared().max(f32::MIN_POSITIVE);
        point - from - along * share.clamp(0.0, 1.0)
    }

    fn depth(&self, point: Vec3) -> f32 {
        self.thick - self.off(point).length()
    }
}

struct Place<'a> {
    shape: Shape<'a>,
    into: Affine3A,
}

enum Shape<'a> {
    Body(&'a Solid),
    Hand(&'a [Rod]),
}

impl Shape<'_> {
    fn depth(&self, point: Vec3) -> f32 {
        match self {
            Self::Body(solid) => solid.depth(point),
            Self::Hand(rods) => rods.iter().map(|rod| rod.depth(point)).fold(f32::MIN, f32::max),
        }
    }

    fn way_out(&self, point: Vec3) -> Vec3 {
        match self {
            Self::Body(solid) => solid.way_out(point),
            Self::Hand(rods) => rods
                .iter()
                .max_by(|a, b| a.depth(point).total_cmp(&b.depth(point)))
                .map_or(Vec3::Z, |rod| rod.off(point).normalize_or(Vec3::Z)),
        }
    }
}

struct Now {
    at: [Vec3; 3],
    turned: [Quat; 3],
    flesh: Vec<Vec3>,
    carried: Vec<Vec3>,
    bulk: [(Vec3, f32); 3],
    trunk: Quat,
    idle: f32,
}

pub struct Palm {
    pub scale: f32,
    pub thick: f32,
}

#[derive(Clone, Copy)]
struct Sunk {
    deep: f32,
    point: Vec3,
    out: Vec3,
}

#[derive(Clone, Copy, Default)]
pub struct Swing {
    nudge: [Vec3; 2],
    push: [Vec3; 2],
    aside: f32,
    waited: f32,
    idle: Vec3,
    wish: Vec3,
    reach: Vec3,
    pace: Vec3,
}

impl Swing {
    fn follow(&mut self, reach: Vec3, thrust: f32, dt: f32, allowed: impl Fn(Vec3) -> Vec3) -> Vec3 {
        let gap = reach - self.reach;
        let (whole, brake) = (gap.length() / dt, thrust * dt);
        let braking = (((1.0 + 8.0 * whole / brake).sqrt() - 1.0) / 2.0).floor();
        let soonest = whole / (braking + 1.0) + brake * braking / 2.0;
        self.pace += (gap.normalize_or_zero() * soonest - self.pace).clamp_length_max(brake);
        let next = allowed(self.reach + self.pace * dt);
        self.pace = (next - self.reach) / dt;
        self.reach = next;
        next
    }
}

const PLACES: usize = 3;
type Places<'a> = [Place<'a>; PLACES];
type Pose = ([Vec3; 3], [Quat; 3]);

pub struct ArmRig {
    trunk: usize,
    trunk_at: Vec3,
    joints: [usize; 3],
    lengths: [f32; 2],
    ways: [Vec3; 2],
    straight: Quat,
    nodes: [Option<usize>; BONES],
    rig: Rig,
    bare: [Vec3; MARKS],
    flesh: Vec<Flesh>,
    sticks: Vec<Stick>,
    pub palm: Palm,
    side: usize,
}

pub fn scattered(points: &[(usize, Vec3)], count: usize) -> Vec<(usize, Vec3)> {
    let mut far = vec![f32::MAX; points.len()];
    let mut next = 0;
    (0..count.min(points.len()))
        .map(|_| {
            let picked = points[next];
            for (far, (_, at)) in far.iter_mut().zip(points) {
                *far = far.min(at.distance_squared(picked.1));
            }
            next = (0..points.len()).max_by(|&a, &b| far[a].total_cmp(&far[b])).unwrap_or(0);
            picked
        })
        .collect()
}

fn patches(points: &[(usize, Vec3)], count: usize) -> Vec<(usize, Vec3)> {
    let mut patches: Vec<_> = scattered(points, count).into_iter().map(|(node, at)| (node, at, Vec3::ZERO, 0.0)).collect();
    for &(node, at) in points {
        let own = patches.iter_mut().filter(|patch| patch.0 == node);
        if let Some((_, _, sum, members)) = own.min_by(|a, b| a.1.distance_squared(at).total_cmp(&b.1.distance_squared(at))) {
            (*sum, *members) = (*sum + at, *members + 1.0);
        }
    }
    patches.into_iter().filter(|patch| patch.3 > 0.0).map(|(node, _, sum, members)| (node, sum / members)).collect()
}

fn frame(along: Vec3, hinge: Vec3) -> Mat3 {
    let hinge = hinge
        .reject_from_normalized(along)
        .try_normalize()
        .unwrap_or_else(|| along.any_orthonormal_vector());
    Mat3::from_cols(along, hinge, along.cross(hinge))
}

fn between(from: Mat3, to: Mat3) -> Quat {
    Quat::from_mat3(&(to * from.transpose())).normalize()
}

fn raised(way: Vec3, side: usize) -> Quat {
    Quat::from_rotation_arc(way, mirrored(Vec3::X, side))
}

fn straightened(forearm: Vec3, marks: &[Vec3; MARKS], side: usize) -> Quat {
    let along = mirrored(Vec3::X, side);
    let held_out = Mat3::from_cols(Vec3::Z, along, Vec3::Z.cross(along));
    raised(forearm, side).conjugate() * between(palm_frame(marks), held_out)
}

fn limited(turn: Quat, most: f32) -> Quat {
    let turn = if turn.w < 0.0 { -turn } else { turn };
    let (axis, angle) = turn.to_axis_angle();
    Quat::from_axis_angle(axis, angle.min(most))
}

fn twist_about(turn: Quat, axis: Vec3) -> f32 {
    let turn = if turn.w < 0.0 { -turn } else { turn };
    2.0 * turn.xyz().dot(axis).atan2(turn.w)
}

fn awkward(trunk: Quat, ways: [Vec3; 2], side: usize) -> f32 {
    let [upper, forearm] = ways.map(|way| trunk.conjugate() * way);
    let [level, hanging] = SHOULDER_BACK;
    let behind = -upper.z - level - hanging * (-upper.y).max(0.0);
    let twisted = -forearm.reject_from_normalized(upper).z - FOREARM_BACK;
    let across = -mirrored(upper, side).x - SHOULDER_ACROSS;
    (behind.max(0.0) + twisted.max(0.0) + across.max(0.0)) * AWKWARD_WORTH
}

fn apart(from: [Vec3; 2], to: [Vec3; 2]) -> f32 {
    from[0].distance(to[0]) + from[1].distance(to[1])
}

fn outside(point: Vec3, centre: Vec3, radius: f32, way: Vec3) -> Vec3 {
    let off = point - centre;
    if off.length() >= radius {
        return point;
    }
    centre + (off + way * radius * 0.25).try_normalize().unwrap_or(way) * radius
}

fn off_the_body(palm_at: Vec3, touch: f32, side: usize) -> Vec3 {
    let behind = 0.9 * ((palm_at.z - HEAD.z) / HALFWAY).tanh();
    let slide = mirrored(Vec3::new(0.35, 0.05, behind), side).normalize();
    let palm_at = outside(palm_at, HEAD, HEAD_RADIUS - TOUCH_DEPTH * touch, slide);
    let aside = palm_at.x.abs();
    let past = (aside - TORSO_RADIUS).max(0.0) + (palm_at.y - CHEST.y).max(0.0);
    let front = CHEST.z + (TORSO_RADIUS * TORSO_RADIUS - aside * aside).max(0.0).sqrt() - BESIDE * past;
    palm_at.with_z(palm_at.z.max(front))
}

pub fn within_reach(far: f32, reach: f32, touch: f32) -> f32 {
    let knee = reach * (reach / HUMAN_REACH).min(1.0).max(touch);
    if far <= knee {
        return far;
    }
    let room = reach - knee;
    knee + room * (1.0 - ((knee - far) / room).exp())
}

impl Palm {
    fn of(rig: &Rig, skin: &[(usize, Vec3)], hand: usize, side: usize) -> Self {
        let along = [0, 7, 8, 9].map(|bone| rig.rest[bone]);
        let long = along.windows(2).map(|ends| ends[0].distance(ends[1])).sum::<f32>() + rig.flesh[12].length();
        let marks = rig.marks(&[Quat::IDENTITY; BONES]);
        let own = palm_frame(&marks).transpose();
        let knuckles = own * marks[9];
        let skin: Vec<Vec3> = skin
            .iter()
            .filter(|&&(node, _)| node == hand)
            .map(|&(_, at)| own * at)
            .filter(|at| (0.3..1.0).contains(&(at.y / knuckles.y)))
            .collect();
        let farthest = |way: Vec3| skin.iter().map(|at| (*at - knuckles).dot(way)).fold(0.0, f32::max);
        let wide = farthest(Vec3::X) + farthest(Vec3::NEG_X);
        let [index, little] = [5, 17].map(|mark| (own * marks[mark]).x);
        let mut palmar: Vec<f32> = skin
            .iter()
            .filter(|at| (index.min(little)..index.max(little)).contains(&at.x))
            .map(|at| at.z * [-1.0, 1.0][side])
            .filter(|&proud| proud > 0.0)
            .collect();
        palmar.sort_by(f32::total_cmp);
        let scale = (long / HUMAN_HAND).max(wide / HUMAN_PALM_WIDTH);
        Self { scale, thick: palmar.get(palmar.len() / 2).copied().unwrap_or(HUMAN_PALM_DEPTH * scale) }
    }
}

impl ArmRig {
    pub fn find(
        bones: &HashMap<String, usize>,
        view: &View,
        tips: &HashMap<usize, Vec<Vec3>>,
        eyes: &Eyes,
        side: usize,
        above: impl Fn(usize) -> Option<usize>,
    ) -> Option<Self> {
        let prefix = ["left", "right"][side];
        let node = |bone: &str| bones.get(&format!("{prefix}{bone}")).copied();
        let joints = [node("UpperArm")?, node("LowerArm")?, node("Hand")?];
        [node("IndexProximal")?, node("MiddleProximal")?, node("LittleProximal")?];
        let trunk = ["upperChest", "chest", "spine", "hips"].iter().find_map(|&bone| bones.get(bone).copied())?;
        let inward = |way: Vec3| view.facing.conjugate() * way / eyes.span;
        let [upper, lower] = [0, 1].map(|k| inward(view.at(joints[k + 1]) - view.at(joints[k])));

        let mut nodes = [None; BONES];
        nodes[0] = Some(joints[2]);
        let mut rest = [Vec3::ZERO; BONES];
        for (finger, names) in FINGERS.iter().enumerate() {
            for (k, name) in names.iter().enumerate() {
                let bone = 1 + finger * 3 + k;
                let above = if k == 0 { 0 } else { bone - 1 };
                nodes[bone] = nodes[above].and_then(|_| node(name));
                rest[bone] = nodes[bone].map_or(rest[above], |node| inward(view.at(node) - view.at(joints[2])));
            }
        }
        let bare = std::array::from_fn(|mark| {
            let bone = carrier(mark);
            let Some(node) = nodes[bone].filter(|_| mark > 0 && mark % 4 == 0) else {
                return Vec3::ZERO;
            };
            let way = (rest[bone] - rest[bone - 1]).normalize_or(Vec3::Y);
            let far = tips.get(&node).into_iter().flatten().map(|&at| inward(at - view.at(node)).dot(way));
            way * far.fold(rest[bone].distance(rest[bone - 1]) * 0.8, f32::max)
        });
        let carried = |node: usize| {
            let own = |node: &usize| joints.contains(node) || nodes.contains(&Some(*node));
            let holder = std::iter::successors(Some(node), |&node| above(node)).find(own)?;
            Some((joints.iter().position(|&joint| joint == holder).unwrap_or(2), holder))
        };
        let mut parts: [Vec<(usize, Vec3)>; 3] = Default::default();
        for (&node, points) in tips.iter().collect::<BTreeMap<_, _>>() {
            if let Some((part, holder)) = carried(node) {
                parts[part].extend(points.iter().map(|&at| (holder, inward(at - view.at(holder)))));
            }
        }
        let outline = |node: usize, ends: Vec<[Vec3; 2]>| {
            let near = |at: Vec3| ends.iter().map(|&ends| Rod { ends, thick: 0.0 }.off(at).length()).fold(f32::MAX, f32::min);
            let mut far: Vec<f32> = parts.iter().flatten().filter(|&&(holder, _)| holder == node).map(|&(_, at)| near(at)).collect();
            far.sort_by(f32::total_cmp);
            let thick = far.get(far.len() / 2).copied().unwrap_or(0.0);
            ends.into_iter().map(move |ends| Stick { node, ends, thick })
        };
        let knuckles = [4, 7, 10, 13].into_iter().filter(|&bone| nodes[bone].is_some()).map(|bone| [Vec3::ZERO, rest[bone]]);
        let phalanges = (1..BONES).filter_map(|bone| {
            let to = if bone % 3 == 0 { bare[bone / 3 * 4] } else { rest[bone + 1] - rest[bone] };
            Some((nodes[bone]?, vec![[Vec3::ZERO, to]]))
        });
        let sticks = [(joints[1], vec![[Vec3::ZERO, lower]]), (joints[0], vec![[Vec3::ZERO, upper]]), (joints[2], knuckles.collect())]
            .into_iter()
            .chain(phalanges)
            .flat_map(|(node, ends)| outline(node, ends))
            .collect();
        let halfway = (upper.length() / 2.0, upper.normalize());
        parts[0].retain(|(_, off)| off.dot(halfway.1) > halfway.0);
        let place = |node: usize| inward(view.at(node));
        let flesh = parts
            .iter()
            .enumerate()
            .flat_map(|(part, points)| {
                let points: Vec<_> = points.iter().map(|&(node, off)| (node, place(node) + off)).collect();
                patches(&points, PINCHES[part]).into_iter().map(move |(node, at)| Flesh { part, node, off: at - place(node), spared: [f32::MAX; PLACES] })
            })
            .collect();
        let rig = Rig { known: nodes.map(|node| node.is_some()), rest, flesh: bare };
        let palm = Palm::of(&rig, &parts[2], joints[2], side);
        let ways = [upper, lower].map(Vec3::normalize);
        let straight = straightened(ways[1], &rig.marks(&[Quat::IDENTITY; BONES]), side);
        Some(Self {
            trunk,
            trunk_at: eyes.from_between(view, view.at(trunk)),
            joints,
            lengths: [upper, lower].map(Vec3::length),
            ways,
            straight,
            nodes,
            rig,
            bare,
            flesh,
            sticks,
            palm,
            side,
        })
    }

    pub fn bones(&self) -> [usize; 3] {
        self.joints
    }

    pub fn from_t_pose(&self, [upper, lower, hand]: [Quat; 3]) -> [Quat; 3] {
        let [raise, unfold] = self.ways.map(|way| raised(way, self.side));
        [upper * raise, raise.conjugate() * lower * unfold, unfold.conjugate() * hand * unfold * self.straight]
    }

    pub fn clothe(&mut self, likeness: &Likeness) {
        self.rig.flesh = likeness.flesh.map_or(self.bare, |flesh| {
            flesh.map(|off| mirrored(Vec3::from_array(off), self.side))
        });
    }

    pub fn marks(&self, eyes: &Eyes, view: &View) -> [Vec3; MARKS] {
        std::array::from_fn(|mark| {
            let node = self.nodes[carrier(mark)].unwrap_or(self.joints[2]);
            eyes.from_between(view, view.at(node)) + view.turned(node) * self.bare[mark]
        })
    }

    pub fn marks_from_lens(&self, eyes: &Eyes, view: &View) -> [Affine3A; MARKS] {
        let lens = eyes.lens(view);
        std::array::from_fn(|mark| {
            let node = self.nodes[carrier(mark)].unwrap_or(self.joints[2]);
            let at = eyes.from_between(view, view.at(node));
            let near = lens.0.z / (lens.0.z - at.z);
            let slant = ((at - lens.0) * near / (lens.0.z - at.z)).with_z(0.0);
            let seen = Mat3::from_cols(Vec3::X * near, Vec3::Y * near, slant + Vec3::Z);
            let mirror = Mat3::from_diagonal(mirrored(Vec3::ONE, self.side));
            Affine3A::from_mat3_translation(seen * Mat3::from_quat(view.turned(node)) * mirror, lens.seen(at))
        })
    }

    pub fn span(&self) -> f32 {
        self.lengths.iter().sum::<f32>() + self.palm.scale * HUMAN_HAND
    }

    fn farthest(&self) -> f32 {
        self.lengths.iter().sum::<f32>() * STRETCH
    }

    fn thrust(&self) -> f32 {
        HAND_THRUST * self.farthest() / HUMAN_REACH
    }

    fn folded(&self) -> f32 {
        let [upper, lower] = self.lengths;
        (upper * upper + lower * lower - 2.0 * upper * lower * FOLDED.cos()).sqrt()
    }

    fn out_of_the_fold(&self, reach: Vec3) -> Vec3 {
        let reach = reach.with_z(reach.z.max(-reach.y.abs() * HALFWAY - STIFF * self.farthest()));
        let closest = self.folded();
        let armpit = ARMPIT * closest;
        if reach.length() >= closest {
            return reach;
        }
        let way = (reach - armpit).normalize_or(Vec3::Z);
        let along = armpit.dot(way);
        armpit + way * ((along * along + closest * closest - armpit.length_squared()).sqrt() - along)
    }

    fn bent(&self, reach: Vec3, pole: Vec3) -> [Vec3; 2] {
        let [upper, lower] = self.lengths;
        let along = reach.normalize();
        let far = reach.length().max(self.folded());
        let lead = (upper * upper - lower * lower + far * far) / (2.0 * far);
        let elbow = along * lead + pole * (upper * upper - lead * lead).max(0.0).sqrt();
        [elbow.normalize(), (along * far - elbow).normalize()]
    }

    fn easier_elbow(&self, reach: Vec3, pole: Vec3, easy: Vec3, trunk: Quat, last: f32, sunk: impl Fn(Vec3) -> f32) -> f32 {
        let along = reach.normalize();
        let tries = (-ELBOW_TRIES..=ELBOW_TRIES).map(|k| {
            let aside = MAX_ELBOW_TURN * k as f32 / ELBOW_TRIES as f32;
            let [upper, forearm] = self.bent(reach, Quat::from_axis_angle(along, aside) * pole);
            let strain = (forearm.angle_between(easy) - EASY_WRIST).max(0.0) * WRIST_WORTH;
            let elbow = upper * self.lengths[0];
            let deep = [0.0, HALFWAY].map(|far| sunk(elbow + forearm * far * self.lengths[1])).into_iter().fold(0.0, f32::max);
            (aside, strain * strain + (deep * ELBOW_DREAD).powi(2) + awkward(trunk, [upper, forearm], self.side).powi(2) + ELBOW_RAISED * upper.y.max(0.0).powi(2) + OWN_ELBOW * aside * aside + ELBOW_STAY * (aside - last).powi(2))
        });
        let (best, least) = tries.clone().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or_default();
        let (sum, weight) = tries.fold((0.0, 0.0), |(sum, weight), (aside, loss)| {
            let share = ((least - loss) / ELBOW_BLUR - ((aside - best) / ELBOW_NEAR).powi(2)).exp();
            (sum + aside * share, weight + share)
        });
        sum / weight
    }

    fn swung(&self, now: &Now, share: f32, [elbow, wrist]: [Vec3; 2]) -> Pose {
        let shoulder = now.at[0];
        let reach = (wrist - shoulder).clamp_length_max(self.farthest().max(now.at[2].distance(shoulder)));
        let pole = (elbow - shoulder)
            .reject_from(reach)
            .try_normalize()
            .unwrap_or_else(|| reach.any_orthonormal_vector());
        let was = [now.at[1] - shoulder, now.at[2] - now.at[1]].map(Vec3::normalize);
        let ways = self.bent(reach, pole);
        let [upper, lower] = [0, 1].map(|k| Quat::from_rotation_arc(was[k], ways[k]) * now.turned[k]);
        let carried = lower * now.turned[1].conjugate() * now.turned[2];
        let hand = lower * self.wrist_bend(lower.conjugate() * carried.slerp(now.turned[2], share));
        let elbow = shoulder + ways[0] * self.lengths[0];
        ([shoulder, elbow, elbow + ways[1] * self.lengths[1]], [upper, lower, hand])
    }

    fn sunk(&self, now: &Now, places: &Places, (at, turns): &Pose) -> [[Option<Sunk>; PLACES]; 3] {
        let swing: [Quat; 3] = std::array::from_fn(|k| turns[k] * now.turned[k].conjugate());
        let mut deepest = [[None::<Sunk>; PLACES]; 3];
        let near: [[bool; PLACES]; 3] = std::array::from_fn(|part| {
            let (middle, wide) = now.bulk[part];
            let middle = at[part] + swing[part] * middle;
            places.each_ref().map(|Place { shape, into }| shape.depth(into.transform_point3(middle)) + wide * SQRT_2 > SOFT)
        });
        let own = self.flesh.iter().zip(&now.flesh).map(|(flesh, &off)| (flesh.part, off, flesh.spared.map(|spared| spared * [1.0, now.idle, now.idle][flesh.part])));
        let carried = now.carried.iter().map(|&off| (2, off, [0.0, 0.0, f32::MAX]));
        for (part, off, spared) in own.chain(carried).filter(|&(part, ..)| near[part] != [false; PLACES]) {
            let point = at[part] + swing[part] * off;
            for (k, Place { shape, into }) in places.iter().enumerate().filter(|&(k, _)| near[part][k]) {
                let own = into.transform_point3(point);
                let deep = shape.depth(own) - spared[k];
                let most = &mut deepest[part][k];
                if deep > most.as_ref().map_or(SOFT, |sunk| sunk.deep) {
                    let out = into.inverse().transform_vector3(shape.way_out(own));
                    *most = Some(Sunk { deep, point, out });
                }
            }
        }
        deepest
    }

    fn freed(&self, now: &Now, share: f32, places: &Places, start: [Vec3; 2]) -> Pose {
        let mut pose = self.swung(now, share, start);
        for _ in 0..PUSHES {
            let sunk = self.sunk(now, places, &pose);
            if sunk.iter().flatten().all(Option::is_none) {
                return pose;
            }
            let [shoulder, elbow, wrist] = pose.0;
            let (mut elbow_by, mut wrist_by) = (Vec3::ZERO, Vec3::ZERO);
            for (part, sunk) in sunk.iter().enumerate().flat_map(|(part, sunk)| sunk.iter().flatten().map(move |sunk| (part, sunk))) {
                let push = sunk.out * (sunk.deep - SOFT / 2.0);
                let share = |from: Vec3, to: Vec3| (sunk.point - from).dot(to - from) / (to - from).length_squared();
                match part {
                    0 => elbow_by += push / share(shoulder, elbow).clamp(0.4, 1.0),
                    1 => {
                        let far = share(elbow, wrist).clamp(0.0, 1.0);
                        let whole = far * far + (1.0 - far) * (1.0 - far);
                        elbow_by += push * (1.0 - far) / whole;
                        wrist_by += push * far / whole;
                    }
                    _ => wrist_by += push,
                }
            }
            pose = self.swung(now, share, [elbow + elbow_by, wrist + wrist_by]);
        }
        pose
    }

    fn deep(&self, now: &Now, places: &Places, pose: &Pose) -> f32 {
        let sunk = self.sunk(now, places, pose);
        sunk.iter().flatten().flatten().map(|sunk| sunk.deep).fold(0.0, f32::max)
    }

    fn hidden(&self, now: &Now, places: &Places, lens: Vec3, (at, turns): &Pose) -> f32 {
        let swing = turns[2] * now.turned[2].conjugate();
        let hand = || self.flesh.iter().zip(&now.flesh).filter(|(flesh, _)| flesh.part == 2).step_by(SIGHT_STEPS);
        let behind = |point: Vec3| {
            let way = (lens - point).normalize() * HEAD_ROOM.max_element() / SIGHT_STEPS as f32 * 2.0;
            (1..=SIGHT_STEPS).any(|step| {
                let spot = point + way * step as f32;
                places.iter().any(|Place { shape, into }| matches!(shape, Shape::Body(solid) if solid.depth(into.transform_point3(spot)) > SUNK))
            })
        };
        hand().filter(|&(_, &off)| behind(at[2] + swing * off)).count() as f32 / hand().count() as f32
    }

    fn strayed(&self, now: &Now, wish: Vec3, grip: f32, before: [Vec3; 2], pose: &Pose) -> f32 {
        let [elbow, wrist] = [1, 2].map(|joint| pose.0[joint]);
        let missed = |at: Vec3, wanted: Vec3| ((at - wanted) * DEAR.lerp(Vec3::ONE, grip)).length_squared();
        let far = missed(wrist, wish) * 1.0.lerp(GRASP_WORTH, grip) + ELBOW_WORTH * missed(elbow, now.at[1]) + HABIT * wrist.distance_squared(before[1]);
        let ways = [elbow - pose.0[0], wrist - elbow].map(Vec3::normalize);
        far * (HUMAN_REACH / self.farthest()).powi(2) + awkward(now.trunk, ways, self.side).powi(2)
    }

    fn easiest(&self, now: &Now, places: &Places, poses: impl Iterator<Item = Pose>, loss: impl Fn(&Pose) -> f32) -> Pose {
        poses
            .map(|pose| {
                let over = (self.deep(now, places, &pose) - SUNK / 2.0).max(0.0);
                (loss(&pose) + over * over * DREAD, pose)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or((now.at, now.turned), |(_, pose)| pose)
    }

    fn ways_around(&self, now: &Now, wish: Vec3, before: [Vec3; 2]) -> impl Iterator<Item = [Vec3; 2]> {
        let wanted = [now.at[1], now.at[2]];
        let [_, elbow, wrist] = self.hanging(now.at[0]);
        let aside = ASIDE.map(|way| mirrored(way, self.side));
        let starts = aside.into_iter().flat_map(move |by| [wanted.map(|at| at + by), [wanted[0], wanted[1] + by]]);
        [before, wanted, [wanted[0], wish], [elbow, wrist]].into_iter().chain(starts)
    }

    fn way_between(&self, now: &Now, places: &Places, share: f32, from: [Vec3; 2], to: [Vec3; 2]) -> [Vec3; 2] {
        let blocked = |from: [Vec3; 2], to: [Vec3; 2]| {
            let along = (1..STRIDES).map(|k| [0, 1].map(|joint| from[joint].lerp(to[joint], k as f32 / STRIDES as f32)));
            along.map(|at| self.deep(now, places, &self.swung(now, share, at))).fold(SUNK, f32::max) - SUNK
        };
        if blocked(from, to) == 0.0 {
            return to;
        }
        let aside = |start: [Vec3; 2]| ASIDE.map(|way| start.map(|at| at + mirrored(way, self.side) * self.farthest() / HUMAN_REACH));
        [to].into_iter()
            .chain(aside(from))
            .chain(aside(to))
            .map(|via| (apart(from, via) + apart(via, to) + (blocked(from, via) + blocked(via, to)) * WALL_DREAD, via))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(to, |(_, via)| via)
    }

    fn hanging(&self, shoulder: Vec3) -> [Vec3; 3] {
        let elbow = shoulder + mirrored(HANGING[0], self.side).normalize() * self.lengths[0];
        [shoulder, elbow, elbow + mirrored(HANGING[1], self.side).normalize() * self.lengths[1]]
    }

    fn now(&self, carried: &[Vec3], idle: f32, eyes: &Eyes, view: &View) -> Now {
        let at = self.joints.map(|joint| eyes.from_between(view, view.at(joint)));
        let flesh: Vec<Vec3> = self
            .flesh
            .iter()
            .map(|flesh| eyes.from_between(view, view.at(flesh.node)) + view.turned(flesh.node) * flesh.off - at[flesh.part])
            .collect();
        let carried: Vec<Vec3> = carried.iter().map(|&point| point - at[2]).collect();
        let bulk = std::array::from_fn(|part| {
            let own = self.flesh.iter().zip(&flesh).filter(|(flesh, _)| flesh.part == part).map(|(_, &off)| off);
            let own = || own.clone().chain(carried.iter().copied().filter(|_| part == 2));
            let middle = own().sum::<Vec3>() / own().count().max(1) as f32;
            (middle, own().map(|off| off.distance(middle)).fold(0.0, f32::max))
        });
        Now {
            at,
            turned: self.joints.map(|joint| view.turned(joint)),
            flesh,
            carried,
            bulk,
            trunk: view.turned(self.trunk),
            idle,
        }
    }

    pub fn rods(&self, eyes: &Eyes, view: &View) -> Vec<Rod> {
        let rod = |&Stick { node, ends, thick }: &Stick| {
            let (at, turn) = (eyes.from_between(view, view.at(node)), view.turned(node));
            Rod { ends: ends.map(|end| at + turn * end), thick }
        };
        self.sticks.iter().map(rod).collect()
    }

    pub fn body<'a>(&self, eyes: &Eyes, figure: &'a Figure, view: &View) -> Option<[(&'a Solid, Affine3A); 2]> {
        let from_head = Affine3A::from_quat(view.turned(eyes.head).conjugate());
        let trunk_now = Affine3A::from_rotation_translation(view.turned(self.trunk), eyes.from_between(view, view.at(self.trunk)));
        let from_trunk = Affine3A::from_translation(self.trunk_at) * trunk_now.inverse();
        Some([(figure.head.as_ref()?, from_head), (figure.body.as_ref()?, from_trunk)])
    }

    fn places<'a>(&self, other: &'a [Rod], eyes: &Eyes, figure: &'a Figure, view: &View) -> Option<Places<'a>> {
        let [head, trunk] = self.body(eyes, figure, view)?.map(|(solid, into)| Place { shape: Shape::Body(solid), into });
        Some([head, trunk, Place { shape: Shape::Hand(other), into: Affine3A::IDENTITY }])
    }

    pub fn hung_beside(&self, eyes: &Eyes, figure: &Figure, view: &View) -> Quat {
        let Some([_, trunk, _]) = self.places(&[], eyes, figure, view) else { return Quat::IDENTITY };
        let now = self.now(&[], 0.0, eyes, view);
        let shoulder = now.at[0];
        let hand: Vec<Vec3> = self
            .flesh
            .iter()
            .zip(&now.flesh)
            .filter(|(flesh, _)| flesh.part == 2)
            .map(|(_, off)| now.at[2] - shoulder + off)
            .collect();
        let aside = HUNG_ASIDE * Vec3::new(1.0, 1.0, [1.0, -1.0][self.side]);
        (0..=HUNG_WIDEST)
            .map(|degrees| Quat::from_axis_angle(aside, (degrees as f32).to_radians()))
            .find(|&turn| hand.iter().all(|&off| trunk.shape.depth(trunk.into.transform_point3(shoulder + turn * off)) < SOFT))
            .unwrap_or(Quat::IDENTITY)
    }

    pub fn spare_where_it_rests(&mut self, eyes: &Eyes, figure: &Figure, views: [&View; 2]) {
        let depths: Vec<[f32; PLACES]> = {
            let seen = views.map(|view| self.places(&[], eyes, figure, view).map(|places| (places, self.now(&[], 0.0, eyes, view))));
            let [Some(modelled), Some(idle)] = seen else { return };
            let deep = |(places, now): &(Places, Now), k: usize| {
                let point = now.at[self.flesh[k].part] + now.flesh[k];
                places.each_ref().map(|Place { shape, into }| shape.depth(into.transform_point3(point)).max(0.0))
            };
            (0..self.flesh.len())
                .map(|k| {
                    let (modelled, idle) = (deep(&modelled, k), deep(&idle, k));
                    std::array::from_fn(|place| modelled[place].max(idle[place]))
                })
                .collect()
        };
        self.flesh.iter_mut().zip(depths).for_each(|(flesh, spared)| flesh.spared = spared);
    }

    #[cfg(test)]
    pub fn unsettled(&mut self) {
        self.flesh.iter_mut().for_each(|flesh| flesh.spared = [f32::MAX; PLACES]);
    }

    #[cfg(test)]
    pub fn feels(&self, node: usize) -> bool {
        self.flesh.iter().any(|flesh| flesh.node == node)
    }

    pub fn deepest(&self, other: &[Rod], eyes: &Eyes, figure: &Figure, view: &View) -> f32 {
        let now = self.now(&[], 0.0, eyes, view);
        self.places(other, eyes, figure, view).map_or(0.0, |places| self.deep(&now, &places, &(now.at, now.turned)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn keep_out(
        &self,
        hand: Option<&HandPose>,
        grip: f32,
        carried: &[Vec3],
        other: &[Rod],
        swing: &mut Swing,
        dt: f32,
        eyes: &Eyes,
        figure: &Figure,
        view: &View,
    ) -> Vec<(usize, Quat)> {
        let (share, seen) = hand.map_or((0.0, 0.0), |hand| {
            let share = hand.share.clamp(0.0, 1.0);
            let [behind, beside] = BESIDE_HEAD;
            (share, share * ((hand.palm_at[2] - behind) / (beside - behind)).clamp(0.0, 1.0))
        });
        let now = self.now(carried, 1.0 - share, eyes, view);
        if share == 0.0 {
            swing.idle = now.at[2] - now.at[0];
            (swing.wish, swing.reach, swing.pace) = (swing.idle, swing.idle, Vec3::ZERO);
        }
        let Some(places) = self.places(other, eyes, figure, view) else { return Vec::new() };
        let lens = eyes.lens(view).0;
        let unseen = |pose: &Pose| if seen == 0.0 { 0.0 } else { seen * self.hidden(&now, &places, lens, pose) };
        let untouched = (now.at, now.turned);
        let before = [0, 1].map(|k| now.at[k + 1] + swing.nudge[k]);
        let wish = now.at[0] + swing.wish;
        let freed = |start: [Vec3; 2]| self.freed(&now, share, &places, start);
        let goal = if self.deep(&now, &places, &untouched) == 0.0 && unseen(&untouched) == 0.0 {
            untouched
        } else {
            self.easiest(&now, &places, self.ways_around(&now, wish, before).map(freed), |pose| {
                self.strayed(&now, wish, grip, before, pose) + HIDDEN_WORTH * unseen(pose).powi(2)
            })
        };
        let step = SWIFTEST * self.farthest() * dt;
        let wanted = [goal.0[1], goal.0[2]];
        let via = self.way_between(&now, &places, share, before, wanted);
        let hurry = 1.0 - (-dt / NUDGE_LAG).exp();
        let eased = [0, 1].map(|k| {
            let pace = (via[k] - before[k]) * hurry / dt;
            let push = swing.push[k] + (pace - swing.push[k]).clamp_length_max(self.thrust() * dt);
            before[k] + (push * dt).clamp_length_max(step)
        });
        let gap = |pose: &Pose, to: [Vec3; 2]| apart([pose.0[1], pose.0[2]], to);
        let leap = |pose: &Pose| (gap(pose, before) - 2.0 * step).max(0.0);
        let straight = freed(eased);
        let (at, turns) = if self.deep(&now, &places, &straight) < SUNK && leap(&straight) == 0.0 {
            straight
        } else {
            let around = [Vec3::ZERO].into_iter().chain(DETOURS).flat_map(|way| [eased, before].map(|from| from.map(|at| at + way * step)));
            let through = self.swung(&now, share, eased);
            let haste = HUMAN_REACH / self.farthest() * (1.0 + swing.waited / PATIENCE);
            self.easiest(&now, &places, around.map(freed).chain([through]), |pose| gap(pose, via) * haste + leap(pose).powi(2) * LEAP_DREAD)
        };
        swing.waited = if gap(&(at, turns), wanted) < step { 0.0 } else { swing.waited + dt };
        swing.push = [0, 1].map(|k| (at[k + 1] - before[k]) / dt);
        swing.nudge = [1, 2].map(|joint| at[joint] - now.at[joint]);
        if swing.nudge.iter().all(|by| by.length() < STILL) {
            swing.nudge = [Vec3::ZERO; 2];
            return Vec::new();
        }
        self.joints
            .into_iter()
            .zip(turns)
            .map(|(joint, turn)| (joint, view.facing * turn * view.facing.conjugate()))
            .collect()
    }

    fn wrist_bend(&self, bend: Quat) -> Quat {
        let bend = bend * self.straight.conjugate();
        let roll = twist_about(bend, self.ways[1]);
        let swing = bend * Quat::from_axis_angle(self.ways[1], -roll);
        limited(swing, MAX_WRIST_SWING)
            * Quat::from_axis_angle(self.ways[1], roll.clamp(-MAX_WRIST_TWIST, MAX_WRIST_TWIST))
            * self.straight
    }

    pub fn solve(
        &self,
        hand: &HandPose,
        pulled: Vec3,
        swing: &mut Swing,
        dt: f32,
        eyes: &Eyes,
        figure: &Figure,
        view: &View,
    ) -> Vec<(usize, Quat)> {
        let share = hand.share.clamp(0.0, 1.0);
        let touch = hand.touch.clamp(0.0, 1.0);
        let lens = eyes.lens(view);
        let head = Mat3::from_quat(view.turned(eyes.head));
        let warp = figure.posed(head);

        let joints = hand.joints.map(Vec3::from_array);
        let palm_at = off_the_body(Vec3::from_array(hand.palm_at), touch, self.side);
        let palm = lens.solid(warp.at(palm_at));
        let Grip { turns: grip, marks } = self.rig.grip(&joints, lens, palm);
        let known = self.rig.known_marks();
        let free = palm - centre(&marks);
        let (sum, weight) = (0..MARKS)
            .filter(|&mark| known[mark])
            .map(|mark| {
                let human = palm_at + joints[mark];
                let over = human.with_z(human.z.min(FACE_DEPTH));
                let gap = off_the_face(head.transpose() * over).max(0.0) / CLOSE;
                let feature = warp.at(over);
                let depth = (free + marks[mark]).z;
                let at = lens.solid(feature.with_z(depth + (feature.z - depth) * touch));
                (at - marks[mark], CONTACT * (-gap * gap).exp())
            })
            .fold((free, 1.0), |(sum, weight), (at, pull)| (sum + at * pull, weight + pull));
        let wrist = sum / weight + pulled;

        let shoulder = eyes.from_between(view, view.at(self.joints[0]));
        let reach = wrist - shoulder;
        let farthest = self.farthest();
        let across = reach.truncate().normalize_or_zero() * within_reach(reach.truncate().length(), farthest, touch);
        let deep = (farthest * farthest - across.length_squared()).max(0.0).sqrt();
        let trunk = view.turned(self.trunk);
        let unfolded = |reach: Vec3| trunk * self.out_of_the_fold(trunk.conjugate() * reach);
        let reach = unfolded(across.extend(within_reach(reach.z.abs(), farthest, touch).min(deep).copysign(reach.z)));
        let [idle_elbow, idle_wrist] = [1, 2].map(|joint| eyes.from_between(view, view.at(self.joints[joint])) - shoulder);
        swing.reach += (idle_wrist - swing.idle) * (1.0 - share);
        (swing.idle, swing.wish) = (idle_wrist, idle_wrist.lerp(wrist - shoulder, share));
        let bow = trunk * Vec3::Z * BOW * idle_wrist.distance(reach) * share * (1.0 - share);
        let reach = swing.follow(idle_wrist.lerp(reach, share) + bow, self.thrust(), dt, |reach| reach.lerp(unfolded(reach), share));
        let along = reach.normalize();
        let habit = Quat::from_rotation_arc(mirrored(HELD_OUT, self.side).normalize(), along) * mirrored(ELBOW_HABIT, self.side);
        let pole = (Vec3::from_array(hand.elbow) + habit)
            .reject_from_normalized(along)
            .try_normalize()
            .unwrap_or_else(|| along.any_orthonormal_vector());
        let forearm = grip[0] * self.straight.conjugate();
        let easy = forearm * self.ways[1];
        let places = self.places(&[], eyes, figure, view);
        let thick = self.sticks.first().map_or(0.0, |forearm| forearm.thick);
        let sunk = |off: Vec3| {
            let deep = places.iter().flatten().map(|place| place.shape.depth(place.into.transform_point3(shoulder + off)));
            (deep.fold(f32::MIN, f32::max) + thick).max(0.0)
        };
        let aside = self.easier_elbow(reach, pole, easy, trunk, swing.aside, sunk);
        swing.aside += ((aside - swing.aside) * (1.0 - (-dt / ELBOW_LAG).exp())).clamp(-ELBOW_PACE * dt, ELBOW_PACE * dt);
        let pole = Quat::from_axis_angle(along, swing.aside) * pole;
        let pole = idle_elbow
            .reject_from_normalized(along)
            .normalize_or(pole)
            .lerp(pole, share)
            .reject_from_normalized(along)
            .normalize_or(pole);
        let [first, second] = self.bent(reach, pole);
        let hinge = pole.cross(along);
        let rest_hinge = Vec3::NEG_Z.cross(self.ways[0]);
        let upper_turn = between(frame(self.ways[0], rest_hinge), frame(first, hinge));
        let twist = twist_about(upper_turn * Quat::from_rotation_arc(self.ways[0], first).conjugate(), first);
        let upper_turn = Quat::from_axis_angle(first, -twist * ELBOW_SHARE) * upper_turn;
        let lower_turn = between(frame(self.ways[1], rest_hinge), frame(second, hinge));

        let hand_turn = grip[0];
        let twist = twist_about(forearm * lower_turn.conjugate(), second)
            .clamp(-MAX_FOREARM_TWIST, MAX_FOREARM_TWIST);
        let lower_turn = Quat::from_axis_angle(second, twist * FOREARM_SHARE) * lower_turn;
        let bend = self.wrist_bend(lower_turn.conjugate() * hand_turn);

        let now = |node: usize| view.turned(node);
        let [a, b, c] = self.joints;
        let eased = |node: usize, turn: Quat, bone: usize, way: Vec3| {
            let turn = now(node).slerp(turn, share);
            Quat::from_rotation_arc(turn * self.ways[bone], way) * turn
        };
        let (upper_turn, lower_turn) = (eased(a, upper_turn, 0, first), eased(b, lower_turn, 1, second));
        let hand_turn = lower_turn * (now(b).conjugate() * now(c)).slerp(bend, share);
        let fingers = self.nodes.into_iter().zip(grip).skip(1).filter_map(|(node, turn)| {
            Some((node?, hand_turn * Quat::IDENTITY.slerp(grip[0].conjugate() * turn, share)))
        });
        [(a, upper_turn), (b, lower_turn), (c, hand_turn)]
            .into_iter()
            .chain(fingers)
            .map(|(node, turn)| (node, view.facing * turn * view.facing.conjugate()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::figure::tests::block;
    use crate::solid::COARSE;

    fn arm(ways: [Vec3; 2]) -> ArmRig {
        ArmRig {
            trunk: 0,
            trunk_at: Vec3::ZERO,
            joints: [0; 3],
            lengths: [0.5; 2],
            ways,
            straight: Quat::IDENTITY,
            nodes: [None; BONES],
            rig: Rig { known: [false; BONES], rest: [Vec3::ZERO; BONES], flesh: [Vec3::ZERO; MARKS] },
            bare: [Vec3::ZERO; MARKS],
            flesh: Vec::new(),
            sticks: Vec::new(),
            palm: Palm { scale: 1.0, thick: 0.0 },
            side: 0,
        }
    }

    #[test]
    fn fur_that_stands_out_here_or_there_leaves_an_arm_as_thick_as_it_is() {
        let skin = (0..2000).map(|k| (0, Quat::from_rotation_y(k as f32 * 2.4) * Vec3::new(0.1, k as f32 / 2000.0, 0.0)));
        let fur = |every: usize| skin.clone().step_by(every).map(|(node, at)| (node, at + at.with_y(0.0) * 0.8));
        for every in [97, 211, 503] {
            let furred: Vec<_> = skin.clone().chain(fur(every)).collect();
            let thickest = patches(&furred, PINCHES[0]).iter().map(|(_, at)| at.with_y(0.0).length()).fold(0.0, f32::max);
            assert!((0.08..0.11).contains(&thickest), "an arm 0.1 thick with a hair on every {every}th spot measures {thickest}");
        }
    }

    #[test]
    fn arms_point_where_the_person_points_whatever_pose_the_model_rests_in() {
        let ways = [Vec3::new(0.4, -0.8, 0.3), Vec3::new(0.1, -0.2, 0.9)].map(Vec3::normalize);
        let [down, forward] = [Vec3::NEG_Y, Vec3::Z].map(|way| Quat::from_rotation_arc(Vec3::X, way));
        let [upper, lower, _] = arm(ways).from_t_pose([down, down.conjugate() * forward, Quat::IDENTITY]);
        assert!((upper * ways[0]).distance(Vec3::NEG_Y) < 1e-3);
        assert!((upper * lower * ways[1]).distance(Vec3::Z) < 1e-3);
    }

    #[test]
    fn a_hand_at_the_shoulder_leaves_the_fold_of_the_arm_without_a_leap() {
        let arm = arm([Vec3::X; 2]);
        let shown = |step: i32| arm.out_of_the_fold(Vec3::new(0.05, 0.3 - step as f32 * 0.01, 0.02));
        for step in 0..50 {
            let (at, next) = (shown(step), shown(step + 1));
            assert!(at.length() > arm.folded() - 1e-3, "the arm folds into itself at {at}");
            assert!(at.distance(next) < 0.05, "a step of 0.01 moves the hand from {at} to {next}");
        }
        assert!(shown(30).z > 0.0, "a hand at the shoulder goes behind it");
    }

    #[test]
    fn a_hand_the_camera_sees_over_the_trunk_is_in_front_of_it() {
        let shown = |x: f32, y: f32| off_the_body(Vec3::new(x, y, -3.1), 0.0, 0);
        for (x, y) in [(1.1, -3.7), (-1.5, -5.0), (0.0, -8.0)] {
            assert!(shown(x, y).z > CHEST.z, "a hand at {x} {y} is behind the trunk");
        }
        assert!(shown(1.0, 0.0).z < HEAD.z, "a hand on the neck is torn to the front");
        for step in 0..90 {
            let [here, next] = [step, step + 1].map(|step| shown(step as f32 * 0.05, -3.7));
            assert!(here.distance(next) < 0.6, "a step aside throws the hand from {here} to {next}");
        }
    }

    #[test]
    fn a_hand_at_shoulder_height_never_goes_behind_the_shoulder() {
        let arm = arm([Vec3::X; 2]);
        for (height, deepest) in [(0.0, STIFF), (0.6, 0.6 * HALFWAY + STIFF)] {
            let shown = arm.out_of_the_fold(Vec3::new(-0.7, height, -0.9));
            assert!(shown.z > -deepest - 1e-3, "a hand {height} above the shoulder is {} behind it", -shown.z);
        }
    }

    #[test]
    fn a_shown_hand_flies_like_a_weight_and_lands_where_the_person_holds_it() {
        const DT: f32 = 1.0 / 30.0;
        let mut swing = Swing::default();
        let there = Vec3::new(3.0, 4.0, -2.0);
        let path: Vec<Vec3> = (0..40).map(|_| swing.follow(there, HAND_THRUST, DT, |at| at)).collect();
        let kick = path.windows(3).map(|at| (at[2] - 2.0 * at[1] + at[0]).length()).fold(0.0, f32::max);
        assert!(kick < HAND_THRUST * DT * DT * 1.01, "the hand is kicked by {kick} eye spans within a frame");
        assert!(path[14..].iter().all(|at| at.distance(there) < 1e-2), "the hand misses its place or swings around it");
        for (far, dt) in (1..30).flat_map(|k| [1.0 / 60.0, DT, 0.05].map(|dt| (k as f32 * 0.3, dt))) {
            let mut swing = Swing::default();
            let farthest = (0..90).map(|_| swing.follow(Vec3::X * far, HAND_THRUST, dt, |at| at).x).fold(0.0, f32::max);
            assert!((farthest - far).abs() < 1e-2, "a hand on its way {far} eye spans far flies {farthest}");
        }
    }

    #[test]
    fn a_model_that_rests_with_bent_hands_still_holds_them_straight() {
        for (side, bend) in [(0, -1.4), (1, 0.6)] {
            let forearm = Vec3::new(0.2, -0.9, 0.3).normalize();
            let bent = Quat::from_rotation_z(bend) * raised(forearm, side).conjugate();
            let mut marks = [Vec3::ZERO; MARKS];
            for (mark, at) in [(5, Vec3::new(1.0, 0.0, 0.3)), (9, Vec3::X), (17, Vec3::new(0.9, 0.0, -0.3))] {
                marks[mark] = bent * mirrored(at, side);
            }
            let straight = straightened(forearm, &marks, side);
            assert!((straight * marks[9]).distance(forearm) < 1e-3, "the hand of side {side} is not in line with its arm");
        }
    }

    #[test]
    fn an_elbow_never_goes_behind_the_back() {
        let arm = arm([Vec3::X; 2]);
        let (reach, behind) = (Vec3::new(-0.1, 0.3, 0.1), Vec3::new(0.3, -0.2, -1.0));
        let along = reach.normalize();
        let pole = behind.reject_from_normalized(along).normalize();
        let aside = arm.easier_elbow(reach, pole, along, Quat::IDENTITY, 0.0, |_| 0.0);
        let back = |aside: f32| -arm.bent(reach, Quat::from_axis_angle(along, aside) * pole)[0].z;
        assert!(back(0.0) > 0.5 && back(aside) < SHOULDER_BACK[0] + SHOULDER_BACK[1], "the elbow is {} behind", back(aside));
    }

    #[test]
    fn a_hand_that_holds_something_stays_on_it_when_the_elbow_leaves_the_body() {
        let at = [Vec3::new(2.8, -3.3, -1.6), Vec3::new(2.0, -5.2, 2.0), Vec3::new(0.5, -1.8, 0.8)];
        let flesh = |part: usize, along: f32| (Flesh { part, node: 0, off: Vec3::ZERO, spared: [0.0; PLACES] }, (at[part + 1] - at[part]) * along);
        let (flesh, off) = [(0, 0.6), (0, 0.9), (1, 0.3)].map(|(part, along)| flesh(part, along)).into_iter().unzip();
        let own = arm([at[1] - at[0], at[2] - at[1]].map(Vec3::normalize));
        let own = ArmRig { lengths: [at[1].distance(at[0]), at[2].distance(at[1])], flesh, ..own };
        let now = Now { at, turned: [Quat::IDENTITY; 3], flesh: off, carried: Vec::new(), bulk: [(Vec3::ZERO, 90.0); 3], trunk: Quat::IDENTITY, idle: 0.0 };
        let body = Solid::of(&block(Vec3::new(-2.5, -12.0, -3.0), Vec3::new(2.5, -3.0, 1.0)), COARSE).unwrap();
        let far = Affine3A::from_translation(Vec3::Y * 90.0);
        let places = [(Shape::Body(&body), far), (Shape::Body(&body), Affine3A::IDENTITY), (Shape::Hand(&[]), far)].map(|(shape, into)| Place { shape, into });
        assert!(own.deep(&now, &places, &(now.at, now.turned)) > SUNK);
        let before = [at[1], at[2]];
        let poses = own.ways_around(&now, at[2], before).map(|start| own.freed(&now, 1.0, &places, start));
        let pose = own.easiest(&now, &places, poses, |pose| own.strayed(&now, at[2], 1.0, before, pose));
        assert!(own.deep(&now, &places, &pose) < SUNK && pose.0[2].distance(at[2]) < 0.3, "{:?}", pose.0);
    }

    #[test]
    fn short_arms_play_the_whole_gesture_and_long_arms_copy_it() {
        for reach in [0.8, 3.0, 8.0, 12.0] {
            let steps: Vec<f32> = (0..=84).map(|k| within_reach(k as f32 * 0.1, reach, 0.0)).collect();
            assert!(steps.windows(2).all(|w| w[1] > w[0]), "a reach of {reach} stops following");
            assert!(steps.iter().all(|&far| far <= reach + 1e-3));
        }
        assert_eq!(within_reach(5.0, 12.0, 0.0), 5.0);
        assert_eq!(within_reach(5.0, 3.0, 1.0), 3.0);
        assert_eq!(within_reach(2.0, 3.0, 1.0), 2.0);
    }
}
