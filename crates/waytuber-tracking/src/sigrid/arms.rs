use super::{
    body::{Aim, Body, PALM as PAST_WRIST},
    face::Marks,
    hands::{Area, Hand, JOINTS, PALM},
};
use crate::steady::{NoiseFloor, Spring, Steady, Steady3, Swivel, smoothstep};
use glam::{EulerRot, Mat3, Quat, Vec2, Vec3};
use std::collections::BTreeMap;
use waytuber_core::HandPose;

const KNUCKLE: usize = 9;
const TIPS: [usize; 6] = [4, 8, 12, 16, 20, 9];
const HOLD: f32 = 2.4;
const RIM: f32 = 0.5;
const DOUBT: f32 = 0.15;
const GONE: f32 = 0.004;
const BEHIND: f32 = -0.22;
const RISE: f32 = 0.14;
const FALL: f32 = 0.45;
const RAISED: f32 = 0.93;
const LOWERED: f32 = 1.03;
const HEIGHT_LAG: f32 = 0.15;
const LAG: f32 = 0.03;
const ARM_LAG: f32 = 0.06;
const CATCH_UP: f32 = 0.12;
const CAUGHT: f32 = 0.2;
const BLIND_PACE: f32 = 1.2;
const PIN_LAG: f32 = 0.12;
const LEAP: f32 = 0.28;
const DEEPEN: f32 = 0.4;
const NECK_BACK: f32 = 0.13;
const DISPUTED: f32 = 0.12;
const HIDING: f32 = 0.25;
const HIDES: f32 = 0.12;
const EMERGES: f32 = -0.8;
const HEAD: Vec3 = Vec3::new(0.0, -0.02, -0.08);
const NAPE: f32 = 0.11;
const OVERLAP: usize = 12;
const SILHOUETTE: f32 = 1.3;
const BESIDE: f32 = 1.8;
const BACKWARDS: f32 = 0.2;
const BEYOND: f32 = 0.09;
const TURN_LAG: f32 = 0.1;
const FACE_BOX: Vec2 = Vec2::new(0.082, 0.118);
const CHIN: f32 = 0.030;
const SKIN: f32 = 0.008;
const CONTACT: NoiseFloor = NoiseFloor {
    floor: 0.8,
    size: 0.06,
};
const PLACE: NoiseFloor = NoiseFloor {
    floor: 0.8,
    size: 0.0018,
};
const DEPTH: NoiseFloor = NoiseFloor {
    floor: 0.5,
    size: 0.006,
};
const TURN: NoiseFloor = NoiseFloor {
    floor: 3.0,
    size: 0.035,
};
const SURE: [f32; 2] = [0.55, 0.97];
const TRUST: f32 = 0.08;
const ELBOW: NoiseFloor = NoiseFloor {
    floor: 0.5,
    size: 0.012,
};
const BODY_ARM: NoiseFloor = NoiseFloor {
    floor: 0.75,
    size: 0.045,
};
const JOINT: [NoiseFloor; 3] = [
    NoiseFloor { floor: 3.0, size: 0.0045 },
    NoiseFloor { floor: 3.0, size: 0.0045 },
    NoiseFloor { floor: 3.0, size: 0.012 },
];

#[derive(Clone, Copy)]
struct Reach {
    share: f32,
    palm_at: Vec3,
    elbow: Vec3,
    joints: [Vec3; JOINTS],
    touch: f32,
}

impl Default for Reach {
    fn default() -> Self {
        Self {
            share: 0.0,
            palm_at: Vec3::ZERO,
            elbow: Vec3::new(0.0, -1.0, -0.35).normalize(),
            joints: [Vec3::ZERO; JOINTS],
            touch: 0.0,
        }
    }
}

pub fn frame(points: &[Vec3; 4]) -> Mat3 {
    let [wrist, index, middle, pinky] = *points;
    let along = (middle - wrist).normalize_or_zero();
    let across = (index - pinky).reject_from_normalized(along).normalize_or_zero();
    if along.length_squared() < 0.5 || across.length_squared() < 0.5 {
        return Mat3::IDENTITY;
    }
    Mat3::from_cols(across, along, across.cross(along))
}

fn facing(point: Vec3) -> Vec3 {
    point * Vec3::new(1.0, -1.0, -1.0)
}

fn basis(along: Vec3, hinge: Vec3) -> Mat3 {
    let hinge = hinge
        .reject_from_normalized(along)
        .try_normalize()
        .unwrap_or_else(|| along.any_orthonormal_vector());
    Mat3::from_cols(along, hinge, along.cross(hinge))
}

impl Reach {
    fn glide(&mut self, goal: &Self, part: f32) {
        self.elbow = self.elbow.lerp(goal.elbow, part);
        for (joint, goal) in self.joints.iter_mut().zip(goal.joints) {
            *joint = joint.lerp(goal, part);
        }
    }
}

#[derive(Clone, Copy)]
struct Skull(Vec3);

impl Default for Skull {
    fn default() -> Self {
        Self(HEAD)
    }
}

impl Skull {
    fn off(self, aside: Vec2) -> f32 {
        ((aside - self.0.truncate()) / FACE_BOX).length()
    }

    fn nape(self, aside: Vec2) -> f32 {
        self.0.z - NAPE * (1.0 - self.off(aside).powi(2)).max(0.0).sqrt()
    }
}

fn glide(lag: f32, dt: f32) -> f32 {
    1.0 - (-dt / lag).exp()
}

#[derive(Clone, Copy, Default)]
struct Trunk {
    palm_height: Option<f32>,
    raised: bool,
    share: Spring,
    upper: Vec3,
    lower: Vec3,
    shown: [Spring; 2],
    steady_upper: Steady3,
    steady_lower: Steady3,
    shrug: f32,
    steady_shrug: Steady,
    ahead: Option<f32>,
    shoulder_rest_y: Option<f32>,
}

impl Trunk {
    fn backwards(&self) -> bool {
        self.ahead.is_some_and(|ahead| ahead < BEYOND)
    }
}

#[derive(Default)]
struct Track {
    goal: Reach,
    shown: Reach,
    absent: f32,
    indoors: bool,
    wrist: Option<Vec3>,
    anchor: Vec3,
    place: Steady3,
    depth: Steady,
    elbow: Steady3,
    turn: Swivel,
    joints: [Steady3; JOINTS],
    contact: Steady,
    spring: Spring,
    rise: Spring,
    catching_up: f32,
    hiding: bool,
    hidden: f32,
    tucked: f32,
    skull: Skull,
    pinned: bool,
    trunk: Trunk,
}

impl Track {
    fn vanish(&mut self, dt: f32) {
        (self.absent, self.hiding) = (self.absent + dt, false);
        if self.goal.share > 0.0 && !self.pinned {
            let was = self.goal.palm_at;
            let guess = self.place.next(self.anchor + self.wrist.unwrap_or_default(), [PLACE; 3], dt);
            self.goal.palm_at = was + (guess - was).clamp_length_max(BLIND_PACE * dt);
        }
    }

    fn watch_body(&mut self, body: &Body, side: usize, aim: Option<&Aim>, lens: (f32, Vec2), dt: f32) {
        let [shoulder, elbow, wrist] =
            [body.shoulders[side], body.elbows[side], body.wrists[side]].map(facing);
        let neck = facing((body.shoulders[0] + body.shoulders[1]) / 2.0);
        let trunk = &mut self.trunk;
        let upper = (elbow - shoulder).normalize_or_zero();
        let lower = (wrist - elbow).normalize_or_zero();
        if upper.length_squared() > 0.5 && lower.length_squared() > 0.5 {
            trunk.upper = trunk
                .steady_upper
                .next(upper, [BODY_ARM; 3], dt)
                .normalize_or_zero();
            trunk.lower = trunk
                .steady_lower
                .next(lower, [BODY_ARM; 3], dt)
                .normalize_or_zero();
            if let Some(aim) = aim {
                let height = aim.palms[side].y / (2.0 * lens.1.y);
                let steady = trunk.palm_height.get_or_insert(height);
                *steady += (height - *steady) * glide(HEIGHT_LAG, dt);
                trunk.raised = *steady < if trunk.raised { LOWERED } else { RAISED };
            }
            let front = facing(body.shoulders[0] - body.shoulders[1]).cross(Vec3::Y).normalize_or(Vec3::Z);
            let ahead = (wrist + lower * PAST_WRIST - neck + lower * BACKWARDS).dot(front);
            let steady = trunk.ahead.get_or_insert(ahead);
            *steady += (ahead - *steady) * glide(TURN_LAG, dt);
        }
        let high = shoulder.y - neck.y;
        let rest = *trunk.shoulder_rest_y.get_or_insert(high);
        trunk.shoulder_rest_y = Some(rest * 0.995 + high * 0.005);
        trunk.shrug = trunk
            .steady_shrug
            .next(((high - rest) * 2.6).clamp(-0.25, 0.35), ELBOW, dt);
        let arm = (wrist - shoulder).normalize_or_zero();
        let pole = (elbow - shoulder).reject_from(arm);
        if arm.length_squared() > 0.5 && pole.length_squared() > 1e-5 {
            self.goal.elbow = self.elbow.next(pole, [ELBOW; 3], dt);
        }
        self.wrist = Some(wrist - neck);
    }

    fn behind_the_head(&self, aim: &Aim, side: usize, across: impl Fn(Vec2) -> Vec2) -> Option<Vec2> {
        let aside = across(aim.palms[side]);
        (self.trunk.raised && self.trunk.backwards() && self.goal.share > 0.0 && self.skull.off(aside) < SILHOUETTE).then_some(aside)
    }

    fn hide(&mut self, aside: Vec2, side: usize, dt: f32) {
        (self.absent, self.hiding, self.indoors) = (0.0, true, true);
        self.tucked = (self.tucked + dt / HIDES).min(1.0);
        self.reach_for(aside, self.skull.nape(aside), DEPTH, dt);
        let palm = frame(&PALM.map(|joint| self.goal.joints[joint]));
        let cupped = self.cupped(side) * palm.transpose();
        for (joint, steady) in self.goal.joints.iter_mut().zip(&mut self.joints) {
            *joint = steady.next(cupped * *joint, JOINT, dt);
        }
    }

    fn reach_for(&mut self, aside: Vec2, ahead: f32, depth: NoiseFloor, dt: f32) {
        let ahead = self.depth.next(ahead, depth, dt);
        let aside = self.place.next(aside.extend(0.0), [PLACE; 3], dt).truncate();
        let was = self.goal.palm_at;
        let most = if self.goal.share > 0.0 { DEEPEN * dt + aside.distance(was.truncate()) } else { f32::MAX };
        self.goal.palm_at = aside.extend(was.z + (ahead - was.z).clamp(-most, most));
        self.anchor = self.goal.palm_at - self.wrist.unwrap_or_default();
    }

    fn cupped(&self, side: usize) -> Mat3 {
        let inward = (self.skull.0 - self.goal.palm_at).normalize_or(Vec3::Z) * [-1.0, 1.0][side];
        let along = basis(inward, self.trunk.lower + Vec3::NEG_Z).y_axis;
        Mat3::from_cols(along.cross(inward), along, inward)
    }
}

#[derive(Default)]
pub struct Arms {
    tracks: [Track; 2],
    eyes: Option<Vec3>,
    aim: Option<Aim>,
}

impl Arms {
    pub fn assume_eyes(&mut self, eyes: Vec3) {
        self.eyes = Some(eyes);
    }

    pub fn follow(
        &mut self,
        hands: &[Option<Hand>; 2],
        marks: Option<&Marks>,
        eyes: Option<Vec3>,
        head_turn: Mat3,
        body: Option<&Body>,
        lens: (f32, Vec2),
        dt: f32,
    ) {
        self.eyes = eyes.or(self.eyes);
        self.aim = body.zip(marks).map(|(body, marks)| body.aim(marks, lens.0)).or(self.aim.take());
        let aim = self.aim.as_ref();
        for (side, track) in self.tracks.iter_mut().enumerate() {
            track.skull = Skull(head_turn * HEAD);
            if let Some(body) = body {
                track.watch_body(body, side, aim, lens, dt * 2.0);
            }
            let Some(eyes) = self.eyes else { continue };
            let across = |at: Vec2| (at - lens.1) / lens.0 * eyes.z - eyes.truncate();
            let upright = |at: Vec2| across(at) * Vec2::new(1.0, -1.0);
            let Some(hand) = hands[side].as_ref().filter(|hand| hand.fresh) else {
                match aim.and_then(|aim| track.behind_the_head(aim, side, upright)) {
                    Some(aside) => track.hide(aside, side, dt),
                    None => track.vanish(dt),
                }
                continue;
            };
            if track.goal.share == 0.0 {
                *track = Track {
                    goal: track.goal,
                    elbow: track.elbow,
                    wrist: track.wrist,
                    skull: track.skull,
                    trunk: track.trunk,
                    ..Track::default()
                };
            }
            let ahead = |j: usize| eyes.z - hand.depth - hand.solid[j].z;
            let misread = track.wrist.map_or(0.0, |wrist| {
                let gap = ahead(0) - (wrist.z - NECK_BACK);
                let lag = if gap < -HIDING { HIDES } else { EMERGES };
                track.hidden = (track.hidden + dt / lag).clamp(0.0, 1.0);
                gap - gap.clamp(-DISPUTED - HIDING * track.hidden, DISPUTED)
            });
            let aside = upright(hand.palm());
            let lag = match marks.and_then(|marks| marks.veiled_by(hand, OVERLAP)) {
                Some(false) => HIDES,
                None if track.trunk.backwards() && track.skull.off(aside) < BESIDE => f32::INFINITY,
                None if track.skull.off(aside) < 1.0 => EMERGES,
                Some(true) | None => -HIDES,
            };
            track.tucked = (track.tucked + dt / lag).clamp(0.0, 1.0);
            let misread = misread + (ahead(KNUCKLE) - misread - track.skull.nape(aside)).max(0.0) * track.tucked;
            let nearer = |j: usize| ahead(j) - misread;
            let far = track.goal.palm_at.truncate().distance(aside);
            if track.goal.share > 0.0 && (far > LEAP || track.hiding || track.absent > DOUBT) {
                (track.place, track.depth) = Default::default();
                track.catching_up = CATCH_UP * track.goal.share;
            }
            (track.absent, track.hiding) = (0.0, false);
            let rim = hand.flat[KNUCKLE].min(lens.1 * 2.0 - hand.flat[KNUCKLE]).min_element();
            track.indoors = rim > Area::of(hand.flat.iter().copied(), RIM).extent;
            let solid: [Vec3; JOINTS] = hand.solid.map(facing);
            let palm = frame(&PALM.map(|j| solid[j]));
            let ray = -(eyes.truncate() * Vec2::new(1.0, -1.0) + aside).extend(nearer(KNUCKLE) - eyes.z);
            let turn = Quat::from_rotation_arc(ray.normalize(), Vec3::Z) * Quat::from_mat3(&palm);
            let trust =
                TRUST.max(smoothstep(hand.sure, SURE[0], SURE[1]) * track.turn.agreement(turn));
            let over = |j: usize| {
                let off = (across(hand.flat[j]) - Vec2::new(0.0, CHIN)) / FACE_BOX;
                (1.0 - smoothstep(off.length(), 0.9, 1.25))
                    * (1.0 - smoothstep((nearer(j) - 0.015).abs(), 0.05, 0.11))
            };
            let (touch_raw, ahead_tip) = TIPS
                .iter()
                .map(|&j| (over(j), nearer(j)))
                .fold((0.0f32, f32::MAX), |(most, least), (share, ahead)| {
                    (
                        most.max(share),
                        if share > 0.3 { least.min(ahead) } else { least },
                    )
                });
            let touch = track.contact.next(touch_raw, CONTACT, dt);
            let rest = nearer(KNUCKLE).max(BEHIND);
            let resting = if ahead_tip < f32::MAX {
                rest + (SKIN - ahead_tip) * touch
            } else {
                rest
            };
            track.reach_for(aside, resting, DEPTH.thick(trust), dt);
            track.goal.touch = touch;
            track.turn.next(turn, TURN, dt);
            let closer = eyes.z / (eyes.z - nearer(KNUCKLE));
            let deep = PALM.map(|j| solid[j].z).iter().sum::<f32>() / PALM.len() as f32;
            let middle = across(hand.palm());
            let cupped = track.cupped(side) * palm.transpose();
            let heart = PALM.map(|j| solid[j]).iter().sum::<Vec3>() / PALM.len() as f32;
            for (joint, steady) in track.joints.iter_mut().enumerate() {
                let off = (across(hand.flat[joint]) - middle).extend((deep - solid[joint].z) * closer);
                let off = facing(off).lerp(cupped * (solid[joint] - heart), track.tucked);
                track.goal.joints[joint] = steady.next(off, JOINT, dt);
            }
        }
    }

    pub fn lower(&mut self) {
        for track in &mut self.tracks {
            track.absent = HOLD;
            track.trunk.raised = false;
        }
    }

    pub fn raised(&self) -> bool {
        self.tracks.iter().any(|track| track.goal.share > 0.0 || track.trunk.share.at.x > GONE)
    }

    pub fn hold(&mut self, side: usize, at: Option<Vec2>, lens: (f32, Vec2), dt: f32) {
        let track = &mut self.tracks[side];
        let there = at.zip(self.eyes).filter(|_| track.goal.share > 0.0 && track.absent > 0.0);
        track.pinned = there.is_some();
        if let Some((at, eyes)) = there {
            let aside = ((at - lens.1) / lens.0 * eyes.z - eyes.truncate()) * Vec2::new(1.0, -1.0);
            let goal = aside.extend(track.goal.palm_at.z);
            track.goal.palm_at = track.goal.palm_at.lerp(goal, 1.0 - (-dt / PIN_LAG).exp());
            track.anchor = track.goal.palm_at - track.wrist.unwrap_or_default();
            track.absent = f32::MIN_POSITIVE;
        }
    }

    pub fn hands(&mut self, eye_span: f32, dt: f32) -> [Option<HandPose>; 2] {
        self.tracks.each_mut().map(|track| {
            let patience = if track.indoors && track.trunk.raised { HOLD } else { DOUBT };
            let up = track.goal.palm_at != Vec3::ZERO && track.absent < patience;
            if track.goal.share == 0.0 {
                track.spring = Spring::rest(track.goal.palm_at);
                track.shown = track.goal;
            }
            track.catching_up *= (-dt / CAUGHT).exp();
            let lag = LAG + track.catching_up;
            track.shown.glide(&track.goal, glide(lag, dt));
            let share = track
                .rise
                .pull(Vec3::X * f32::from(u8::from(up)), if up { RISE } else { FALL }, dt)
                .x
                .clamp(0.0, 1.0);
            track.goal.share = if !up && share < GONE { 0.0 } else { share };
            let palm_at = track.spring.pull(track.goal.palm_at, lag, dt);
            let Reach { share, touch, .. } = track.goal;
            let Reach { elbow, joints, .. } = track.shown;
            (share > GONE).then(|| HandPose {
                share,
                palm_at: (palm_at / eye_span).to_array(),
                joints: joints.map(|joint| (joint / eye_span).to_array()),
                elbow: elbow.to_array(),
                touch,
            })
        })
    }

    pub fn body_bones(&mut self, dt: f32) -> BTreeMap<String, [f32; 4]> {
        let mut bones = BTreeMap::new();
        for (track, (prefix, sign)) in self.tracks.iter_mut().zip([("left", 1.0f32), ("right", -1.0)]) {
            let trunk = &mut track.trunk;
            if trunk.shrug.abs() > 0.005 {
                let shrug = Quat::from_rotation_z(trunk.shrug * sign);
                bones.insert(format!("{prefix}Shoulder"), shrug.to_array());
            }
            let lag = if trunk.raised { RISE } else { FALL };
            let share = trunk
                .share
                .pull(Vec3::X * f32::from(u8::from(trunk.raised)), lag, dt)
                .x
                .clamp(0.0, 1.0);
            if share <= GONE {
                continue;
            }
            let [upper, lower] = &mut trunk.shown;
            let upper = upper.pull(trunk.upper, ARM_LAG, dt).normalize_or(trunk.upper);
            let lower = lower.pull(trunk.lower, ARM_LAG, dt).normalize_or(trunk.lower);
            let out = Vec3::X * sign;
            let rest_up = out.cross(Vec3::Z);
            let hinge = [lower, Vec3::NEG_Z]
                .map(|other| upper.cross(other))
                .into_iter()
                .find(|hinge| hinge.length_squared() > 1e-4)
                .unwrap_or(rest_up);
            let turned = |way: Vec3, hinge: Vec3| {
                Quat::from_mat3(&(basis(way, hinge) * basis(out, rest_up).transpose())).normalize()
            };
            let prone = turned(lower, hinge.normalize() + Vec3::NEG_Y * sign);
            let [upper, lower] = [upper, lower].map(|way| turned(way, hinge));
            let forearm = lower.slerp(prone, 0.5);
            let lowered_upper = Quat::from_euler(EulerRot::ZXY, -1.24 * sign, -0.05, 0.06 * sign);
            let lowered_lower = Quat::from_euler(EulerRot::YXZ, -0.18 * sign, 0.0, -0.06 * sign);
            bones.insert(
                format!("{prefix}UpperArm"),
                lowered_upper.slerp(upper, share).normalize().to_array(),
            );
            bones.insert(
                format!("{prefix}LowerArm"),
                lowered_lower
                    .slerp(upper.conjugate() * forearm, share)
                    .normalize()
                    .to_array(),
            );
            bones.insert(
                format!("{prefix}Hand"),
                Quat::IDENTITY.slerp(forearm.conjugate() * prone, share).normalize().to_array(),
            );
        }
        bones
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec2;

    const DT: f32 = 1.0 / 30.0;
    const FOCAL: f32 = 900.0;
    const LENS: (f32, Vec2) = (FOCAL, Vec2::new(640.0, 360.0));
    const EYES: Vec3 = Vec3::new(0.0, 0.0, 0.65);
    const EYE_SPAN: f32 = 0.063;
    const HAND_THICK: f32 = 0.03;

    fn synthetic_hand(cx: f32, cy: f32, side: usize) -> Hand {
        let mut solid = [Vec3::ZERO; JOINTS];
        let s = [1.0, -1.0][side];
        solid[5] = Vec3::new(0.03 * s, -0.09, 0.0);
        solid[9] = Vec3::new(0.0, -0.10, 0.0);
        solid[13] = Vec3::new(-0.015 * s, -0.095, 0.0);
        solid[17] = Vec3::new(-0.03 * s, -0.085, 0.0);
        for base in [5, 9, 13, 17] {
            for k in 1..4 {
                solid[base + k] = solid[base] + Vec3::new(0.0, -0.025 * k as f32, 0.0);
            }
        }
        solid[1] = Vec3::new(0.03 * s, -0.02, 0.0);
        solid[2] = Vec3::new(0.05 * s, -0.04, 0.0);
        solid[3] = Vec3::new(0.06 * s, -0.06, 0.0);
        solid[4] = Vec3::new(0.07 * s, -0.08, 0.0);
        Hand {
            flat: solid.map(|at| Vec2::new(cx, cy) + at.truncate() * 400.0),
            solid,
            depth: 0.45,
            sure: 0.95,
            fresh: true,
        }
    }

    fn body(elbow: Vec3, wrist: Vec3) -> Body {
        let mirrored = Vec3::new(-1.0, 1.0, 1.0);
        Body {
            yaw: 0.0,
            shoulders: [Vec3::new(0.18, 0.0, 0.0), Vec3::new(-0.18, 0.0, 0.0)],
            elbows: [elbow, elbow * mirrored],
            wrists: [wrist, wrist * mirrored],
        }
    }

    fn face(blur: f64) -> Marks {
        let at = (0..1600).map(|k| DVec2::new(540.0 + f64::from(k % 40) * 5.1, 260.0 + f64::from(k / 40) * 7.1)).collect();
        Marks { at, blur: vec![blur; 1600] }
    }

    #[test]
    fn a_lost_hand_keeps_moving_with_the_body() {
        const STEP: f32 = 0.01;
        const LOST_FROM: usize = 40;
        const LOST_FOR: usize = 10;
        let palm_after = |lose: bool| {
            let mut arms = Arms::default();
            for frame in 0..LOST_FROM + LOST_FOR {
                let shift = STEP * frame.saturating_sub(LOST_FROM / 2) as f32;
                let mut body = body(Vec3::new(0.30, 0.20, -0.05), Vec3::new(0.10, -0.05, -0.20));
                body.wrists[0].x += shift;
                let mut hand = synthetic_hand(780.0 + shift * FOCAL / EYES.z, 420.0, 0);
                if lose && frame >= LOST_FROM {
                    hand = synthetic_hand(780.0, 420.0, 0);
                    hand.fresh = false;
                }
                arms.follow(&[Some(hand), None], None, Some(EYES), Mat3::IDENTITY, Some(&body), LENS, DT);
                arms.hands(EYE_SPAN, DT);
            }
            arms.tracks[0].goal.palm_at
        };
        let (seen, lost) = (palm_after(false), palm_after(true));
        let travelled = STEP * LOST_FOR as f32;
        assert!(
            seen.distance(lost) < travelled * 0.4,
            "hand drifted {} m from the truth while lost",
            seen.distance(lost)
        );
    }

    #[test]
    fn a_hand_lost_from_sight_goes_with_the_thing_it_holds() {
        let mut arms = Arms::default();
        let at = |x: f32| Vec2::new(x, 420.0);
        let mut shown = None;
        for frame in 0..60 {
            let seen = (frame < 30).then(|| synthetic_hand(780.0, 420.0, 0));
            arms.follow(&[seen, None], None, Some(EYES), Mat3::IDENTITY, None, LENS, DT);
            arms.hold(0, (frame >= 30).then(|| at(880.0)), LENS, DT);
            shown = arms.hands(EYE_SPAN, DT)[0].clone();
        }
        let hand = shown.expect("the thing keeps the hand up");
        assert!((hand.palm_at[0] - 240.0 / FOCAL * EYES.z / EYE_SPAN).abs() < 0.2 && hand.share > 0.99, "{:?}", hand.palm_at);
    }

    #[test]
    fn a_seen_hand_is_reported_in_eye_spans_with_straight_fingers() {
        let mut arms = Arms::default();
        let hands = [
            Some(synthetic_hand(780.0, 420.0, 0)),
            Some(synthetic_hand(500.0, 420.0, 1)),
        ];
        let mut poses = [None; 2];
        for _ in 0..30 {
            arms.follow(&hands, None, Some(EYES), Mat3::IDENTITY, None, LENS, DT);
            poses = arms.hands(EYE_SPAN, DT);
        }
        for (pose, expected) in poses.iter().zip([140.0, -140.0]) {
            let pose = pose.expect("a visible hand must be reported");
            assert!(pose.share > 0.99);
            assert!((pose.palm_at[0] - expected / FOCAL * EYES.z / EYE_SPAN).abs() < 0.05);
            let joints = pose.joints.map(Vec3::from_array);
            for tip in [8, 12, 16, 20] {
                assert!((joints[tip] - joints[tip - 3]).normalize().dot(Vec3::Y) > 0.99);
            }
        }
    }

    #[test]
    fn a_misread_depth_never_throws_the_hand_across_the_head() {
        let mut arms = Arms::default();
        let mut depths = Vec::new();
        for frame in 0..60 {
            let mut hand = synthetic_hand(780.0, 420.0, 0);
            hand.depth += if frame % 20 < 10 { 0.0 } else { 0.25 };
            arms.follow(&[Some(hand), None], None, Some(EYES), Mat3::IDENTITY, None, LENS, DT);
            depths.extend(arms.hands(EYE_SPAN, DT)[0].map(|hand| hand.palm_at[2] * EYE_SPAN));
        }
        let step = depths.windows(2).map(|pair| (pair[1] - pair[0]).abs()).fold(0.0, f32::max);
        assert!(step < 0.02, "the hand moved {step} m towards the camera within a frame");
    }

    #[test]
    fn a_hand_goes_behind_the_body_only_when_it_is_seen_there_again_and_again() {
        let sunk = |misread: fn(usize) -> bool| {
            let shown = |depth: f32| {
                let mut arms = Arms::default();
                let body = body(Vec3::new(0.30, 0.20, -0.05), Vec3::new(0.10, -0.05, -0.20));
                for frame in 0..60 {
                    let mut hand = synthetic_hand(780.0, 420.0, 0);
                    hand.depth += if misread(frame) { depth } else { 0.0 };
                    arms.follow(&[Some(hand), None], None, Some(EYES), Mat3::IDENTITY, Some(&body), LENS, DT);
                    arms.hands(EYE_SPAN, DT);
                }
                arms.tracks[0].goal.palm_at.z
            };
            shown(0.0) - shown(0.8)
        };
        let (glitch, hidden) = (sunk(|frame| frame % 10 == 9), sunk(|_| true));
        assert!(glitch < DISPUTED, "one bad reading puts the hand {glitch} m behind the face");
        assert!(hidden > DISPUTED * 2.0, "a hand behind the head is shown {hidden} m behind the face");
    }

    #[test]
    fn a_hand_that_leaves_the_face_marks_sharp_is_behind_the_head_with_the_palm_on_it() {
        let body = body(Vec3::new(0.40, 0.05, -0.05), Vec3::new(0.12, -0.20, 0.05));
        let shown = |blur: f64| {
            let mut arms = Arms::default();
            for _ in 0..60 {
                arms.follow(&[Some(synthetic_hand(660.0, 380.0, 0)), None], Some(&face(blur)), Some(EYES), Mat3::IDENTITY, Some(&body), LENS, DT);
                arms.hands(EYE_SPAN, DT);
            }
            arms.tracks[0].goal
        };
        let (veiled, sharp) = (shown(5.0), shown(1.0));
        assert!(veiled.palm_at.z > -HAND_THICK, "a hand before the face is shown {} m from it", veiled.palm_at.z);
        assert!(sharp.palm_at.z < HEAD.z - NAPE / 2.0, "a hand behind the head is shown {} m from the face", sharp.palm_at.z);
        let palm = -frame(&PALM.map(|j| sharp.joints[j])).z_axis;
        assert!(palm.dot((HEAD - sharp.palm_at).normalize()) > 0.95, "the palm behind the head looks along {palm}");
    }

    #[test]
    fn a_hand_that_comes_back_elsewhere_glides_there() {
        let mut arms = Arms::default();
        let mut path = Vec::new();
        for frame in 0..75 {
            let mut hand = synthetic_hand(if frame < 40 { 780.0 } else { 1060.0 }, 420.0, 0);
            hand.fresh = !(30..40).contains(&frame);
            let body = body(Vec3::new(0.40, 0.05, -0.05), Vec3::new(0.30, -0.20, -0.10));
            arms.follow(&[Some(hand), None], None, Some(EYES), Mat3::IDENTITY, Some(&body), LENS, DT);
            path.extend(arms.hands(EYE_SPAN, DT)[0].map(|hand| Vec3::from_array(hand.palm_at) * EYE_SPAN));
        }
        let step = path.windows(2).map(|pair| pair[1].distance(pair[0])).fold(0.0, f32::max);
        assert!(step < 0.06, "the hand snapped {step} m within a frame");
        assert!((path[path.len() - 1].x - 420.0 / FOCAL * EYES.z).abs() < 0.01, "the hand never arrived");
    }

    #[test]
    fn arms_of_a_person_who_left_are_lowered_gently_and_then_let_go() {
        let mut arms = Arms::default();
        let body = body(Vec3::new(0.40, 0.05, -0.05), Vec3::new(0.30, -0.20, -0.10));
        for _ in 0..30 {
            arms.follow(&[Some(synthetic_hand(780.0, 420.0, 0)), None], None, Some(EYES), Mat3::IDENTITY, Some(&body), LENS, DT);
            (arms.hands(EYE_SPAN, DT), arms.body_bones(DT));
        }
        assert!(arms.raised());
        let shares: Vec<f32> = (0..90)
            .map(|_| {
                arms.lower();
                arms.body_bones(DT);
                arms.hands(EYE_SPAN, DT)[0].map_or(0.0, |hand| hand.share)
            })
            .collect();
        assert!(shares[0] > 0.9 && shares.windows(2).all(|pair| pair[0] - pair[1] < 0.15), "the hand is dropped at once");
        assert!(!arms.raised(), "the arms of a person who left stay up");
    }

    #[test]
    fn a_hand_nobody_sees_rests_with_the_palm_down() {
        let reaching = body(Vec3::new(0.35, -0.12, -0.10), Vec3::new(0.30, -0.20, -0.35));
        let mut arms = Arms::default();
        for _ in 0..60 {
            arms.follow(&[None, None], Some(&face(1.0)), Some(EYES), Mat3::IDENTITY, Some(&reaching), LENS, DT);
            arms.body_bones(DT);
        }
        let bones = arms.body_bones(DT);
        for prefix in ["left", "right"] {
            let turn = ["UpperArm", "LowerArm", "Hand"].map(|bone| Quat::from_array(bones[&format!("{prefix}{bone}")])).into_iter().product::<Quat>();
            let palm = turn * Vec3::NEG_Y;
            assert!(palm.y < -0.8, "the {prefix} palm looks along {palm}");
        }
    }

    #[test]
    fn an_arm_the_camera_cannot_see_stays_lowered() {
        let below_the_frame = body(Vec3::new(0.32, 0.25, -0.05), Vec3::new(0.45, 0.24, -0.20));
        let in_the_frame = body(Vec3::new(0.40, 0.05, -0.05), Vec3::new(0.30, -0.20, -0.10));
        let behind_the_head = body(Vec3::new(0.38, -0.15, 0.05), Vec3::new(0.12, -0.32, 0.14));
        let mut arms = Arms::default();
        let mut driven_after_two_seconds = |body: &Body| {
            let mut bones = BTreeMap::new();
            for _ in 0..60 {
                arms.follow(&[None, None], Some(&face(1.0)), Some(EYES), Mat3::IDENTITY, Some(body), LENS, DT);
                bones = arms.body_bones(DT);
            }
            ["leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm"]
                .map(|bone| bones.contains_key(bone))
        };
        assert_eq!(driven_after_two_seconds(&below_the_frame), [false; 4]);
        assert_eq!(driven_after_two_seconds(&in_the_frame), [true; 4]);
        assert_eq!(driven_after_two_seconds(&below_the_frame), [false; 4]);
        assert_eq!(driven_after_two_seconds(&behind_the_head), [true; 4]);
    }
}
