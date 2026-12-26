use crate::steady::{NoiseFloor, Spring, Steady, Steady3, Swivel, smoothstep};
use glam::{Mat3, Quat, Vec2, Vec3};
use std::collections::BTreeMap;
use waytuber_core::{RawBodyObservation, RawHandObservation, RawPoseObservation};

const HAND_TAKEN: f32 = 0.48;
const HAND_KEPT: f32 = 0.26;
const HAND_HOLD_SEC: f32 = 0.65;
const HAND_RISE_LAG: f32 = 0.13;
const HAND_FALL_LAG: f32 = 0.24;
const PALM_SPRING_LAG: f32 = 0.065;
const LEAP_DIST: f32 = 0.22;
const LEAP_PROOF_SEC: f32 = 0.085;
const SAME_HAND_DIST: f32 = 0.085;
const GONE_EPS: f32 = 0.005;

const PLACE_NOISE: NoiseFloor = NoiseFloor {
    floor: 1.2,
    size: 0.004,
};
const DEPTH_NOISE: NoiseFloor = NoiseFloor {
    floor: 0.7,
    size: 0.010,
};
const ELBOW_NOISE: NoiseFloor = NoiseFloor {
    floor: 0.9,
    size: 0.016,
};
const WRIST_NOISE: NoiseFloor = NoiseFloor {
    floor: 1.2,
    size: 0.045,
};
const FINGER_NOISE: NoiseFloor = NoiseFloor {
    floor: 1.4,
    size: 0.035,
};
const SPREAD_NOISE: NoiseFloor = NoiseFloor {
    floor: 1.0,
    size: 0.022,
};
const SPREAD_LIMITS: [[f32; 2]; 4] = [
    [-0.12, 0.38],
    [-0.16, 0.14],
    [-0.26, 0.10],
    [-0.48, 0.06],
];
const SPINE_NOISE: NoiseFloor = NoiseFloor {
    floor: 0.9,
    size: 0.015,
};

#[derive(Clone)]
struct ResolvedHand {
    handedness: String,
    wrist_2d: Vec2,
    palm_2d: Vec2,
    score: f32,
    flat: [Vec3; 21],
    world: [Vec3; 21],
}

#[derive(Default)]
struct FingerFilters {
    curls: [[Steady; 3]; 4],
    spreads: [Steady; 4],
    thumb: [Steady; 3],
    thumb_opp: Steady,
    last_curls: [[f32; 3]; 4],
    last_spreads: [f32; 4],
    last_thumb: [f32; 3],
    last_thumb_opp: f32,
}

impl FingerFilters {
    fn update(&mut self, flat: &[Vec3; 21], world: &[Vec3; 21], trust: f32, dt: f32) {
        let defs = [
            (5, 6, 7, 8),
            (9, 10, 11, 12),
            (13, 14, 15, 16),
            (17, 18, 19, 20),
        ];
        let t = trust.clamp(0.25, 1.0);
        let noise = FINGER_NOISE.thick(t);
        let spread_noise = SPREAD_NOISE.thick(t);

        let palm_ahead = (world[9] - world[0]).normalize_or_zero();
        let palm_across_raw = world[5] - world[17];
        let palm_across = (palm_across_raw - palm_ahead * palm_across_raw.dot(palm_ahead)).normalize_or_zero();
        let palm_normal = palm_ahead.cross(palm_across).normalize_or_zero();
        let has_palm = palm_ahead.length_squared() > 0.5 && palm_across.length_squared() > 0.5;

        for (fi, (mcp, pip, dip, tip)) in defs.into_iter().enumerate() {
            let mut c1 = finger_curl(flat, 0, mcp, pip);
            let mut c2 = finger_curl(flat, mcp, pip, dip);
            let mut c3 = finger_curl(flat, pip, dip, tip);
            let clenched = smoothstep(c1 + c2 + c3, 1.55, 2.25);
            c1 = (c1 + (1.0 - c1) * clenched * 0.65).clamp(0.0, 1.0);
            c2 = (c2 + (1.0 - c2) * clenched * 0.75).clamp(0.0, 1.0);
            c3 = (c3 + (1.0 - c3) * clenched * 0.65).clamp(0.0, 1.0);
            self.last_curls[fi][0] = self.curls[fi][0].next(c1, noise, dt);
            self.last_curls[fi][1] = self.curls[fi][1].next(c2, noise, dt);
            self.last_curls[fi][2] = self.curls[fi][2].next(c3, noise, dt);

            let raw_spread = if has_palm {
                let seg = (world[pip] - world[mcp]).normalize_or_zero();
                let x = seg.dot(palm_across);
                let y = seg.dot(palm_ahead).hypot(seg.dot(palm_normal));
                let ang = x.atan2(y.max(1e-4)).clamp(SPREAD_LIMITS[fi][0], SPREAD_LIMITS[fi][1]);
                ang * (1.0 - smoothstep(c1, 0.52, 0.92))
            } else {
                0.0
            };
            self.last_spreads[fi] = self.spreads[fi].next(raw_spread, spread_noise, dt);
        }

        // Prevent neighboring fingers from overlapping during splay.
        self.last_spreads[0] = self.last_spreads[0].max(self.last_spreads[1] + 0.03);
        self.last_spreads[2] = self.last_spreads[2].min(self.last_spreads[1] - 0.03);
        self.last_spreads[3] = self.last_spreads[3].min(self.last_spreads[2] - 0.04);

        let tc0 = finger_curl(flat, 0, 1, 2);
        let tc1 = finger_curl(flat, 1, 2, 3);
        let tc2 = finger_curl(flat, 2, 3, 4);
        self.last_thumb[0] = self.thumb[0].next(tc0, noise, dt);
        self.last_thumb[1] = self.thumb[1].next(tc1, noise, dt);
        self.last_thumb[2] = self.thumb[2].next(tc2, noise, dt);

        let raw_opp = if has_palm {
            let tdir = (world[3] - world[1]).normalize_or_zero();
            let across_in = (-tdir.dot(palm_across)).clamp(-0.35, 0.85);
            across_in
        } else {
            0.0
        };
        self.last_thumb_opp = self.thumb_opp.next(raw_opp, spread_noise, dt);
    }

    fn relax(&mut self, dt: f32) {
        for fi in 0..4 {
            for k in 0..3 {
                self.last_curls[fi][k] = self.curls[fi][k].next(0.14, FINGER_NOISE, dt);
            }
            self.last_spreads[fi] = self.spreads[fi].next(0.0, SPREAD_NOISE, dt);
        }
        for k in 0..3 {
            self.last_thumb[k] = self.thumb[k].next(0.10, FINGER_NOISE, dt);
        }
        self.last_thumb_opp = self.thumb_opp.next(0.0, SPREAD_NOISE, dt);
    }
}

struct ArmTrack {
    side: f32,
    prefix: &'static str,
    active_hand: bool,
    last_wrist_2d: Option<Vec2>,
    absent_sec: f32,
    leap_sec: f32,
    share: f32,
    rise_spring: Spring,
    palm_goal: Vec3,
    palm_spring: Spring,
    palm_filter: Steady3,
    pole_filter: Steady3,
    pole_goal: Vec3,
    wrist_swivel: Swivel,
    last_hand_world: Option<Quat>,
    fingers: FingerFilters,
    pose_wrist_delta: Vec3,
    pose_anchor: Vec3,
}

impl ArmTrack {
    fn new(prefix: &'static str, side: f32) -> Self {
        let rest_palm = Vec3::new(0.10 * side, -0.44, 0.08);
        let rest_pole = Vec3::new(0.35 * side, -1.0, -0.35).normalize();
        Self {
            side,
            prefix,
            active_hand: false,
            last_wrist_2d: None,
            absent_sec: f32::MAX,
            leap_sec: 0.0,
            share: 0.0,
            rise_spring: Spring::rest(Vec3::ZERO),
            palm_goal: rest_palm,
            palm_spring: Spring::rest(rest_palm),
            palm_filter: Steady3::default(),
            pole_filter: Steady3::default(),
            pole_goal: rest_pole,
            wrist_swivel: Swivel::default(),
            last_hand_world: None,
            fingers: FingerFilters::default(),
            pose_wrist_delta: Vec3::ZERO,
            pose_anchor: Vec3::ZERO,
        }
    }

    fn rest_palm(&self) -> Vec3 {
        Vec3::new(0.10 * self.side, -0.44, 0.08)
    }

    fn rest_pole(&self) -> Vec3 {
        Vec3::new(0.35 * self.side, -1.0, -0.35).normalize()
    }

    fn update_elbow_hint(&mut self, pose: &RawPoseObservation, pose_idx: usize, dt: f32) {
        let sh2 = pose.shoulders_2d[pose_idx];
        let el2 = pose.elbows_2d[pose_idx];
        let wr2 = pose.wrists_2d[pose_idx];
        if sh2[2] >= 0.40 && el2[2] >= 0.38 && in_frame_xy(el2[0], el2[1], -0.08) {
            let sh3 = Vec3::from_array(pose.shoulders_3d[pose_idx]);
            let el3 = Vec3::from_array(pose.elbows_3d[pose_idx]);
            let wr3 = Vec3::from_array(pose.wrists_3d[pose_idx]);
            let upper = pose_delta_to_vrm(sh3, el3);
            let target_pole = if wr2[2] >= 0.35 {
                let arm_dir = pose_delta_to_vrm(sh3, wr3);
                let rej = upper - arm_dir * upper.dot(arm_dir);
                if rej.length_squared() > 1e-4 {
                    rej.normalize()
                } else {
                    self.rest_pole()
                }
            } else {
                (upper + self.rest_pole() * 0.5).normalize_or_zero()
            };
            if target_pole.length_squared() > 1e-4 {
                let blended = (target_pole * 0.65 + self.rest_pole() * 0.35).normalize();
                self.pole_goal = self
                    .pole_filter
                    .next(blended, [ELBOW_NOISE; 3], dt)
                    .normalize_or_zero();
                if self.pole_goal.length_squared() < 1e-4 {
                    self.pole_goal = self.rest_pole();
                }
            }
        } else {
            self.pole_goal = self
                .pole_filter
                .next(self.rest_pole(), [ELBOW_NOISE; 3], dt)
                .normalize_or_zero();
            if self.pole_goal.length_squared() < 1e-4 {
                self.pole_goal = self.rest_pole();
            }
        }

        if sh2[2] >= 0.40 && wr2[2] >= 0.38 {
            let sh3 = Vec3::from_array(pose.shoulders_3d[pose_idx]);
            let wr3 = Vec3::from_array(pose.wrists_3d[pose_idx]);
            self.pose_wrist_delta = Vec3::new(
                -(wr3.x - sh3.x),
                -(wr3.y - sh3.y),
                (-(wr3.z - sh3.z) * 0.55).clamp(-0.35, 0.45),
            );
        }
    }

    fn compute_palm_target_from_hand(
        &self,
        hand: &ResolvedHand,
        pose: Option<&RawPoseObservation>,
        pose_idx: usize,
        face_span: f32,
    ) -> Vec3 {
        let center_2d = hand.wrist_2d.lerp(hand.palm_2d, 0.35);
        let (rx, ry) = if let Some(p) = pose {
            let sh = p.shoulders_2d[pose_idx];
            if sh[2] >= 0.38 {
                let sh_width = (p.shoulders_2d[0][0] - p.shoulders_2d[1][0]).abs().max(0.16);
                let scale = 0.30 / sh_width;
                (
                    (-(center_2d.x - sh[0]) * scale).clamp(-0.38, 0.38),
                    (-(center_2d.y - sh[1]) * scale).clamp(-0.44, 0.38),
                )
            } else {
                let anchor_x = if self.side > 0.0 { 0.36 } else { 0.64 };
                (
                    (-(center_2d.x - anchor_x) * 0.85).clamp(-0.38, 0.38),
                    (-(center_2d.y - 0.62) * 0.85).clamp(-0.42, 0.36),
                )
            }
        } else {
            let anchor_x = if self.side > 0.0 { 0.36 } else { 0.64 };
            (
                (-(center_2d.x - anchor_x) * 0.85).clamp(-0.38, 0.38),
                (-(center_2d.y - 0.62) * 0.85).clamp(-0.42, 0.36),
            )
        };

        let palm_span = (hand.flat[9].truncate() - hand.flat[0].truncate()).length();
        let rel_size = if face_span > 0.04 {
            (palm_span / face_span).clamp(0.25, 1.35)
        } else {
            0.55
        };
        let rz = (0.16 + rel_size * 0.24 + (ry + 0.15).max(0.0) * 0.14).clamp(0.16, 0.42);
        Vec3::new(rx, ry, rz)
    }

    fn compute_palm_target_from_pose(
        &self,
        pose: &RawPoseObservation,
        pose_idx: usize,
    ) -> Option<Vec3> {
        let sh2 = pose.shoulders_2d[pose_idx];
        let el2 = pose.elbows_2d[pose_idx];
        let wr2 = pose.wrists_2d[pose_idx];
        if sh2[2] < 0.45 || el2[2] < 0.45 || wr2[2] < 0.48 {
            return None;
        }
        if !in_frame_xy(wr2[0], wr2[1], -0.02) {
            return None;
        }
        let sh_width = (pose.shoulders_2d[0][0] - pose.shoulders_2d[1][0]).abs().max(0.16);
        let scale = 0.30 / sh_width;
        let rx = (-(wr2[0] - sh2[0]) * scale).clamp(-0.38, 0.38);
        let ry = (-(wr2[1] - sh2[1]) * scale).clamp(-0.44, 0.36);
        let sh3 = Vec3::from_array(pose.shoulders_3d[pose_idx]);
        let wr3 = Vec3::from_array(pose.wrists_3d[pose_idx]);
        let rz = (0.20 + (-(wr3.z - sh3.z) * 0.55)).clamp(0.12, 0.40);
        Some(Vec3::new(rx, ry, rz))
    }

    fn step(
        &mut self,
        hand: Option<&ResolvedHand>,
        pose: Option<&RawPoseObservation>,
        pose_idx: usize,
        face_span: f32,
        dt: f32,
        out_bones: &mut BTreeMap<String, [f32; 4]>,
    ) {
        if let Some(p) = pose {
            self.update_elbow_hint(p, pose_idx, dt);
        }

        let target_from_hand = hand.map(|h| self.compute_palm_target_from_hand(h, pose, pose_idx, face_span));
        let target_from_pose = if target_from_hand.is_none() {
            pose.and_then(|p| self.compute_palm_target_from_pose(p, pose_idx))
        } else {
            None
        };

        let mut observed_target = target_from_hand.or(target_from_pose);

        if let Some(raw_target) = observed_target {
            if self.share > 0.05
                && self.palm_goal.distance(raw_target) > LEAP_DIST
                && self.leap_sec < LEAP_PROOF_SEC
            {
                self.leap_sec += dt;
                observed_target = None;
            } else {
                if self.leap_sec >= LEAP_PROOF_SEC {
                    self.palm_filter.reset();
                }
                self.leap_sec = 0.0;
            }
        } else {
            self.leap_sec = 0.0;
        }

        if let Some(raw_target) = observed_target {
            self.absent_sec = 0.0;
            if self.share <= GONE_EPS {
                self.palm_filter.reset();
                self.palm_spring = Spring::rest(raw_target);
                self.palm_goal = raw_target;
            } else {
                self.palm_goal = self.palm_filter.next(
                    raw_target,
                    [PLACE_NOISE, PLACE_NOISE, DEPTH_NOISE],
                    dt,
                );
            }
            self.pose_anchor = self.palm_goal - self.pose_wrist_delta;

            if let Some(h) = hand {
                self.active_hand = true;
                self.last_wrist_2d = Some(h.wrist_2d);
                if let Some(raw_quat) = compute_hand_world_quat(&h.world, self.side) {
                    let agree = self.wrist_swivel.agreement(raw_quat);
                    let score_trust = smoothstep(h.score, 0.40, 0.90);
                    let trust = (0.12f32).max(score_trust * agree);
                    let filtered = self.wrist_swivel.next(raw_quat, WRIST_NOISE.thick(trust), dt);
                    self.last_hand_world = Some(filtered);
                    self.fingers.update(&h.flat, &h.world, trust, dt);
                } else {
                    self.fingers.update(&h.flat, &h.world, 0.6, dt);
                }
            } else {
                self.active_hand = false;
                self.fingers.relax(dt);
            }
        } else {
            self.absent_sec = (self.absent_sec + dt).min(10.0);
            if self.absent_sec > HAND_HOLD_SEC {
                self.active_hand = false;
                self.last_wrist_2d = None;
            } else if self.share > 0.0 && self.pose_wrist_delta.length_squared() > 1e-4 {
                let coast = self.pose_anchor + self.pose_wrist_delta;
                self.palm_goal = self.palm_filter.next(
                    coast,
                    [PLACE_NOISE, PLACE_NOISE, DEPTH_NOISE],
                    dt,
                );
            }
            self.fingers.relax(dt);
        }

        let want_up = self.absent_sec < HAND_HOLD_SEC;
        let target_share = if want_up { 1.0 } else { 0.0 };
        let lag = if want_up { HAND_RISE_LAG } else { HAND_FALL_LAG };
        let next_share = self
            .rise_spring
            .pull(Vec3::X * target_share, lag, dt)
            .x
            .clamp(0.0, 1.0);
        self.share = if !want_up && next_share < GONE_EPS {
            self.last_hand_world = None;
            self.wrist_swivel.reset();
            0.0
        } else {
            next_share
        };

        if self.share <= GONE_EPS {
            return;
        }

        let smoothed_palm = self.palm_spring.pull(self.palm_goal, PALM_SPRING_LAG, dt);
        let blended_palm = self.rest_palm().lerp(smoothed_palm, self.share);
        let (upper_vec, lower_vec) =
            solve_two_bone_arm_ik(blended_palm, self.side, self.pole_goal, 0.26, 0.22);

        let q_upper = solve_upper_arm_basis(upper_vec, lower_vec, self.side);
        let rest_dir = Vec3::new(self.side, 0.0, 0.0);
        let lower_local = q_upper.conjugate() * lower_vec;
        let q_lower = clamp_quat_angle(
            Quat::from_rotation_arc(rest_dir, lower_local.normalize_or_zero()),
            145.0_f32.to_radians(),
        );
        let q_lower_world = (q_upper * q_lower).normalize();

        out_bones.insert(
            format!("{}UpperArm", self.prefix),
            [q_upper.x, q_upper.y, q_upper.z, q_upper.w],
        );
        out_bones.insert(
            format!("{}LowerArm", self.prefix),
            [q_lower.x, q_lower.y, q_lower.z, q_lower.w],
        );

        if let Some(q_hand_world) = self.last_hand_world {
            let q_hand_local = (q_lower_world.conjugate() * q_hand_world).normalize();
            let q_hand_clamped = clamp_quat_angle(q_hand_local, 70.0_f32.to_radians());
            let q_hand = Quat::IDENTITY.slerp(q_hand_clamped, self.share).normalize();
            out_bones.insert(
                format!("{}Hand", self.prefix),
                [q_hand.x, q_hand.y, q_hand.z, q_hand.w],
            );
        }

        let finger_names = ["Index", "Middle", "Ring", "Little"];
        let curl_axis = Vec3::new(0.0, 0.0, -self.side);
        let spread_axis = Vec3::new(0.0, -self.side, 0.0);
        for (fi, fname) in finger_names.into_iter().enumerate() {
            let [c1, c2, c3] = self.fingers.last_curls[fi];
            let splay = self.fingers.last_spreads[fi];
            let q1 = (Quat::from_axis_angle(spread_axis, splay * self.share)
                * Quat::from_axis_angle(curl_axis, c1 * 1.45 * self.share))
                .normalize();
            let q2 = Quat::from_axis_angle(curl_axis, c2 * 1.65 * self.share);
            let q3 = Quat::from_axis_angle(curl_axis, c3 * 1.10 * self.share);
            out_bones.insert(format!("{}{}Proximal", self.prefix, fname), [q1.x, q1.y, q1.z, q1.w]);
            out_bones.insert(format!("{}{}Intermediate", self.prefix, fname), [q2.x, q2.y, q2.z, q2.w]);
            out_bones.insert(format!("{}{}Distal", self.prefix, fname), [q3.x, q3.y, q3.z, q3.w]);
        }
        let thumb_axis = Vec3::new(0.0, -self.side, -0.35 * self.side).normalize();
        let thumb_opp_axis = Vec3::new(0.35 * self.side, 0.0, -self.side).normalize();
        let qt0 = (Quat::from_axis_angle(thumb_opp_axis, self.fingers.last_thumb_opp * 0.75 * self.share)
            * Quat::from_axis_angle(thumb_axis, self.fingers.last_thumb[0] * 0.55 * self.share))
            .normalize();
        let qt1 = Quat::from_axis_angle(thumb_axis, self.fingers.last_thumb[1] * 0.95 * self.share);
        let qt2 = Quat::from_axis_angle(thumb_axis, self.fingers.last_thumb[2] * 1.05 * self.share);
        out_bones.insert(format!("{}ThumbMetacarpal", self.prefix), [qt0.x, qt0.y, qt0.z, qt0.w]);
        out_bones.insert(format!("{}ThumbProximal", self.prefix), [qt1.x, qt1.y, qt1.z, qt1.w]);
        out_bones.insert(format!("{}ThumbDistal", self.prefix), [qt2.x, qt2.y, qt2.z, qt2.w]);
    }
}

pub struct BodyKinematicsEngine {
    arms: [ArmTrack; 2], // 0 = left (side +1), 1 = right (side -1)
    spine_roll: Steady,
    last_pose: Option<RawPoseObservation>,
    pose_age_sec: f32,
}

impl Default for BodyKinematicsEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl BodyKinematicsEngine {
    pub fn new() -> Self {
        Self {
            arms: [ArmTrack::new("left", 1.0), ArmTrack::new("right", -1.0)],
            spine_roll: Steady::default(),
            last_pose: None,
            pose_age_sec: f32::MAX,
        }
    }

    pub fn update(
        &mut self,
        raw: Option<&RawBodyObservation>,
        dt: f32,
    ) -> BTreeMap<String, [f32; 4]> {
        let mut bones = BTreeMap::new();
        let face_span = raw.map(|r| r.face_span).filter(|&s| s > 0.04).unwrap_or(0.22);

        if let Some(p) = raw.and_then(|r| r.pose.as_ref()) {
            self.last_pose = Some(p.clone());
            self.pose_age_sec = 0.0;
        } else {
            self.pose_age_sec = (self.pose_age_sec + dt).min(10.0);
            if self.pose_age_sec > 0.35 {
                self.last_pose = None;
            }
        }
        let pose_ref = self.last_pose.as_ref();

        let resolved = self.assign_hands(raw.map(|r| r.hands.as_slice()).unwrap_or(&[]), pose_ref, face_span);

        // Pose arrays: index 0 = MediaPipe landmark 11 (avatar right), index 1 = landmark 12 (avatar left).
        self.arms[0].step(resolved[0].as_ref(), pose_ref, 1, face_span, dt, &mut bones);
        self.arms[1].step(resolved[1].as_ref(), pose_ref, 0, face_span, dt, &mut bones);

        if let Some(p) = pose_ref {
            let s0 = p.shoulders_2d[0];
            let s1 = p.shoulders_2d[1];
            if s0[2] > 0.50 && s1[2] > 0.50 && in_frame_xy(s0[0], s0[1], 0.0) && in_frame_xy(s1[0], s1[1], 0.0) {
                let sh_vec = pose_delta_to_vrm(
                    Vec3::from_array(p.shoulders_3d[0]),
                    Vec3::from_array(p.shoulders_3d[1]),
                );
                let raw_roll = (sh_vec.y.atan2(sh_vec.x.abs() + 1e-4) * 0.45).clamp(-0.30, 0.30);
                let roll = self.spine_roll.next(raw_roll, SPINE_NOISE, dt);
                let q = Quat::from_axis_angle(Vec3::Z, roll);
                bones.insert("spine".into(), [q.x, q.y, q.z, q.w]);
            }
        }

        bones
    }

    pub fn active_hand_count(&self) -> u8 {
        self.arms.iter().filter(|a| a.share > 0.15).count() as u8
    }

    fn assign_hands(
        &self,
        raw_hands: &[RawHandObservation],
        pose: Option<&RawPoseObservation>,
        face_span: f32,
    ) -> [Option<ResolvedHand>; 2] {
        let mut candidates: Vec<ResolvedHand> = Vec::new();
        for h in raw_hands {
            if h.flat.len() < 21 || h.world.len() < 21 {
                continue;
            }
            let wrist_2d = Vec2::new(h.flat[0][0], h.flat[0][1]);
            if !in_frame_xy(wrist_2d.x, wrist_2d.y, -0.05) {
                continue;
            }
            let palm_2d = Vec2::new(h.flat[9][0], h.flat[9][1]);
            let palm_span = wrist_2d.distance(palm_2d);
            if palm_span < (face_span * 0.13).max(0.022) || palm_span > (face_span * 2.6).max(0.65) {
                continue;
            }
            let flat: [Vec3; 21] = std::array::from_fn(|i| Vec3::from_array(h.flat[i]));
            let world: [Vec3; 21] = std::array::from_fn(|i| Vec3::from_array(h.world[i]));
            candidates.push(ResolvedHand {
                handedness: h.handedness.clone(),
                wrist_2d,
                palm_2d,
                score: h.score,
                flat,
                world,
            });
        }

        let mut assigned: [Option<ResolvedHand>; 2] = [None, None];
        let mut used = vec![false; candidates.len()];

        // Pass 1: assign by continuity to currently tracked hands & pose wrist anchors.
        for (idx, cand) in candidates.iter().enumerate() {
            let mut cost = [f32::MAX; 2];
            for side_idx in 0..2 {
                let threshold = if self.arms[side_idx].active_hand {
                    HAND_KEPT
                } else {
                    HAND_TAKEN
                };
                if cand.score < threshold {
                    continue;
                }
                let mut c = 0.0f32;
                let mut anchored = false;
                if let Some(prev) = self.arms[side_idx].last_wrist_2d {
                    let d = cand.wrist_2d.distance(prev);
                    if d < 0.28 {
                        c += d * 1.4;
                        anchored = true;
                    } else {
                        c += 0.45;
                    }
                }
                if let Some(p) = pose {
                    // side_idx 0 = avatar left -> pose index 1 (lm 16); side_idx 1 = avatar right -> pose index 0 (lm 15)
                    let wr = p.wrists_2d[1 - side_idx];
                    if wr[2] > 0.35 {
                        let d = cand.wrist_2d.distance(Vec2::new(wr[0], wr[1]));
                        if d < 0.26 {
                            c += d;
                            anchored = true;
                        } else {
                            c += 0.35;
                        }
                    }
                }
                let label_match = (side_idx == 0 && cand.handedness == "Left")
                    || (side_idx == 1 && cand.handedness == "Right");
                if !anchored {
                    c += if label_match { 0.25 } else { 0.55 };
                } else if !label_match {
                    c += 0.08;
                }
                cost[side_idx] = c;
            }
            let best_side = if cost[0] <= cost[1] { 0 } else { 1 };
            if cost[best_side] < 0.9 && assigned[best_side].is_none() {
                assigned[best_side] = Some(cand.clone());
                used[idx] = true;
            }
        }

        // Pass 2: assign any remaining valid hand to the free side if not duplicating the other hand.
        for (idx, cand) in candidates.iter().enumerate() {
            if used[idx] {
                continue;
            }
            for side_idx in 0..2 {
                if assigned[side_idx].is_some() {
                    continue;
                }
                let threshold = if self.arms[side_idx].active_hand {
                    HAND_KEPT
                } else {
                    HAND_TAKEN
                };
                if cand.score < threshold {
                    continue;
                }
                let duplicates_other = assigned[1 - side_idx]
                    .as_ref()
                    .is_some_and(|other| other.wrist_2d.distance(cand.wrist_2d) < SAME_HAND_DIST);
                if !duplicates_other {
                    assigned[side_idx] = Some(cand.clone());
                    break;
                }
            }
        }

        // Deduplicate if both sides landed on the same physical hand.
        if let [Some(l), Some(r)] = &assigned {
            if l.wrist_2d.distance(r.wrist_2d) < SAME_HAND_DIST {
                let trust_l = l.score + if self.arms[0].active_hand { 0.4 } else { 0.0 };
                let trust_r = r.score + if self.arms[1].active_hand { 0.4 } else { 0.0 };
                if trust_l >= trust_r {
                    assigned[1] = None;
                } else {
                    assigned[0] = None;
                }
            }
        }

        assigned
    }
}

fn in_frame_xy(x: f32, y: f32, margin: f32) -> bool {
    x >= margin && x <= 1.0 - margin && y >= margin && y <= 1.0 - margin
}

fn pose_delta_to_vrm(a: Vec3, b: Vec3) -> Vec3 {
    let dx = -(b.x - a.x);
    let dy = -(b.y - a.y);
    let dz = (-(b.z - a.z) * 0.55).clamp(-0.55, 0.75);
    Vec3::new(dx, dy, dz).normalize_or_zero()
}

fn push_out_body_capsules(wrist_rel: Vec3, side: f32) -> Vec3 {
    let shoulder_world = Vec3::new(0.16 * side, 0.0, 0.0);
    let mut p = shoulder_world + wrist_rel;

    let head_c = Vec3::new(0.0, 0.21, 0.01);
    let head_r = 0.135;
    let dh = p - head_c;
    let dist_h = dh.length();
    if dist_h < head_r {
        let n = if dist_h > 1e-5 {
            dh / dist_h
        } else {
            Vec3::new(0.3 * side, 0.0, 1.0).normalize()
        };
        p = head_c + n * head_r;
    }

    let a = Vec3::new(0.0, 0.04, 0.0);
    let b = Vec3::new(0.0, -0.34, 0.0);
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
    let closest = a + ab * t;
    let torso_r = 0.155;
    let dt = p - closest;
    let dist_t = dt.length();
    if dist_t < torso_r {
        let n = if dist_t > 1e-5 {
            dt / dist_t
        } else {
            Vec3::new(0.2 * side, 0.0, 1.0).normalize()
        };
        p = closest + n * torso_r;
    }

    p - shoulder_world
}

fn solve_two_bone_arm_ik(
    target_rel: Vec3,
    side: f32,
    pole_hint: Vec3,
    l1: f32,
    l2: f32,
) -> (Vec3, Vec3) {
    let target_rel = push_out_body_capsules(target_rel, side);
    let max_reach = (l1 + l2) * 0.96;
    let min_reach = (l1 - l2).abs() + 0.04;
    let dist = target_rel.length().clamp(min_reach, max_reach);
    let dir_t = if target_rel.length_squared() > 1e-8 {
        target_rel.normalize()
    } else {
        Vec3::new(0.3 * side, -0.8, 0.5).normalize()
    };
    let target = dir_t * dist;

    let cos_a = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();

    let pole = if pole_hint.length_squared() > 1e-4 {
        pole_hint.normalize()
    } else {
        Vec3::new(0.35 * side, -1.0, -0.35).normalize()
    };
    let mut perp = pole - dir_t * pole.dot(dir_t);
    if perp.length_squared() < 1e-4 {
        perp = Vec3::NEG_Y;
    }
    perp = perp.normalize();

    let elbow_pos = dir_t * (l1 * cos_a) + perp * (l1 * sin_a);
    let upper_vec = elbow_pos.normalize_or_zero();
    let lower_vec = (target - elbow_pos).normalize_or_zero();
    (upper_vec, lower_vec)
}

fn solve_upper_arm_basis(upper_vec: Vec3, lower_vec: Vec3, side: f32) -> Quat {
    let x_axis = upper_vec.normalize_or_zero() * side;
    let mut ref_fwd = Vec3::Z;
    let bend = upper_vec.cross(lower_vec) * side;
    let bend_len = bend.length();
    if bend_len > 0.25 {
        let mut hint_z = x_axis.cross(bend / bend_len).normalize_or_zero();
        if hint_z.dot(ref_fwd) < 0.0 {
            hint_z = -hint_z;
        }
        let blend = ((bend_len - 0.25) / 0.45).clamp(0.0, 1.0) * 0.35;
        ref_fwd = (ref_fwd * (1.0 - blend) + hint_z * blend).normalize_or_zero();
    }
    let mut y_axis = ref_fwd.cross(x_axis);
    if y_axis.length_squared() < 1e-4 {
        y_axis = Vec3::Y.cross(x_axis);
    }
    y_axis = y_axis.normalize_or_zero();
    let z_axis = x_axis.cross(y_axis).normalize_or_zero();
    Quat::from_mat3(&Mat3::from_cols(x_axis, y_axis, z_axis)).normalize()
}

fn compute_hand_world_quat(world: &[Vec3; 21], side: f32) -> Option<Quat> {
    let v = |i: usize| Vec3::new(-world[i].x, -world[i].y, -world[i].z);
    let w = v(0);
    let fwd = (v(9) - w).normalize_or_zero();
    let idx = v(5) - w;
    let pnk = v(17) - w;
    if fwd.length_squared() < 1e-4 || idx.length_squared() < 1e-4 || pnk.length_squared() < 1e-4 {
        return None;
    }
    let x_axis = fwd * side;
    let z_raw = (idx - pnk) * side;
    let mut z_axis = z_raw - x_axis * z_raw.dot(x_axis);
    if z_axis.length_squared() < 1e-4 {
        return None;
    }
    z_axis = z_axis.normalize();
    let y_axis = z_axis.cross(x_axis).normalize_or_zero();
    let z_axis = x_axis.cross(y_axis).normalize_or_zero();
    Some(Quat::from_mat3(&Mat3::from_cols(x_axis, y_axis, z_axis)).normalize())
}

fn finger_curl(flat: &[Vec3; 21], base_i: usize, mid_i: usize, tip_i: usize) -> f32 {
    let v1 = (flat[mid_i] - flat[base_i]).normalize_or_zero();
    let v2 = (flat[tip_i] - flat[mid_i]).normalize_or_zero();
    if v1.length_squared() < 1e-6 || v2.length_squared() < 1e-6 {
        return 0.0;
    }
    let angle = v1.dot(v2).clamp(-1.0, 1.0).acos();
    (angle / 1.42).clamp(0.0, 1.0)
}

fn clamp_quat_angle(q: Quat, max_rad: f32) -> Quat {
    let q = if q.w < 0.0 { -q } else { q }.normalize();
    let (axis, angle) = q.to_axis_angle();
    if angle <= max_rad || angle < 1e-5 {
        q
    } else {
        Quat::from_axis_angle(axis, max_rad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_hand(wrist_x: f32, wrist_y: f32, label: &str, score: f32) -> RawHandObservation {
        let mut flat = vec![[wrist_x, wrist_y, 0.0]; 21];
        let mut world = vec![[0.0, 0.0, 0.0]; 21];
        flat[5] = [wrist_x - 0.02, wrist_y - 0.08, 0.0];
        flat[9] = [wrist_x, wrist_y - 0.10, 0.0];
        flat[17] = [wrist_x + 0.02, wrist_y - 0.08, 0.0];
        world[5] = [-0.03, -0.08, 0.0];
        world[9] = [0.0, -0.09, 0.0];
        world[17] = [0.03, -0.08, 0.0];
        RawHandObservation {
            handedness: label.to_string(),
            score,
            flat,
            world,
        }
    }

    #[test]
    fn single_frame_leap_is_rejected_and_dropout_fades_smoothly() {
        let mut eng = BodyKinematicsEngine::new();
        let dt = 1.0 / 30.0;
        let steady_obs = RawBodyObservation {
            face_span: 0.22,
            pose: None,
            hands: vec![fake_hand(0.32, 0.58, "Left", 0.9)],
        };
        for _ in 0..15 {
            eng.update(Some(&steady_obs), dt);
        }
        let before = eng.arms[0].palm_goal;
        assert!(eng.arms[0].share > 0.7);

        // A single-frame teleport glitch should be ignored.
        let glitch = RawBodyObservation {
            face_span: 0.22,
            pose: None,
            hands: vec![fake_hand(0.88, 0.12, "Left", 0.9)],
        };
        eng.update(Some(&glitch), dt);
        assert!(
            eng.arms[0].palm_goal.distance(before) < 0.05,
            "single-frame leap should not jump palm"
        );

        // Missing frames hold smoothly and then fade down instead of vanishing on frame 1.
        let empty = RawBodyObservation {
            face_span: 0.22,
            pose: None,
            hands: vec![],
        };
        let bones_after_short_miss = eng.update(Some(&empty), dt);
        assert!(bones_after_short_miss.contains_key("leftUpperArm"));

        for _ in 0..60 {
            eng.update(Some(&empty), dt);
        }
        assert!(eng.arms[0].share < 0.05);
    }

    #[test]
    fn handedness_flip_does_not_swap_tracked_hand() {
        let mut eng = BodyKinematicsEngine::new();
        let dt = 1.0 / 30.0;
        for _ in 0..8 {
            let obs = RawBodyObservation {
                face_span: 0.22,
                pose: None,
                hands: vec![fake_hand(0.30, 0.55, "Left", 0.9)],
            };
            eng.update(Some(&obs), dt);
        }
        assert!(eng.arms[0].active_hand);
        // Same physical hand position but MediaPipe mislabels it "Right" for one frame.
        let mislabeled = RawBodyObservation {
            face_span: 0.22,
            pose: None,
            hands: vec![fake_hand(0.31, 0.55, "Right", 0.85)],
        };
        let bones = eng.update(Some(&mislabeled), dt);
        assert!(bones.contains_key("leftUpperArm"));
        assert!(!bones.contains_key("rightUpperArm"));
    }
}
