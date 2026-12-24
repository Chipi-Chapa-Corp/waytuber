#!/usr/bin/env python3
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from concurrent.futures import ThreadPoolExecutor
import json
import math
import struct
import sys
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


class OneEuroScalar:
    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.8, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: float | None = None
        self.dx_prev: float = 0.0
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: float, t: float) -> float:
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        dt = max(t - self.t_prev, 1e-3)
        if dt > 0.5:
            self.x_prev = x
            self.dx_prev = 0.0
            self.t_prev = t
            return x
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class OneEuroVec3:
    def __init__(self, min_cutoff: float = 1.8, beta: float = 1.2):
        self.fx = OneEuroScalar(min_cutoff, beta)
        self.fy = OneEuroScalar(min_cutoff, beta)
        self.fz = OneEuroScalar(min_cutoff, beta)

    def filter(self, v: np.ndarray, t: float) -> np.ndarray:
        return np.array(
            [
                self.fx.filter(float(v[0]), t),
                self.fy.filter(float(v[1]), t),
                self.fz.filter(float(v[2]), t),
            ],
            dtype=np.float64,
        )

    def reset(self) -> None:
        self.fx.x_prev = None
        self.fy.x_prev = None
        self.fz.x_prev = None


def find_asset(filename: str, env_var: str = "") -> str | None:
    candidates = [
        os.environ.get(env_var, "") if env_var else "",
        f"/usr/local/share/waytuber/{filename}",
        os.path.join(os.path.dirname(__file__), "..", "assets", filename),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return None


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smoothstep(x: float, lo: float, hi: float) -> float:
    t = clamp01((x - lo) / max(hi - lo, 1e-6))
    return t * t * (3.0 - 2.0 * t)


def remap(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return clamp01((x - lo) / (hi - lo))


def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.array([0.0, 0.0, 0.0], dtype=np.float64)


def in_frame(lm, margin: float = 0.025) -> bool:
    return margin <= lm.x <= (1.0 - margin) and margin <= lm.y <= (1.0 - margin)


def quat_from_two_vectors(u: np.ndarray, v: np.ndarray) -> list[float]:
    u = normalize(u)
    v = normalize(v)
    if np.linalg.norm(u) < 1e-5 or np.linalg.norm(v) < 1e-5:
        return [0.0, 0.0, 0.0, 1.0]
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.9999:
        return [0.0, 0.0, 0.0, 1.0]
    if dot < -0.9999:
        ortho = np.cross(np.array([0.0, 1.0, 0.0]), u)
        if np.linalg.norm(ortho) < 1e-4:
            ortho = np.cross(np.array([0.0, 0.0, 1.0]), u)
        axis = normalize(ortho)
        return [float(axis[0]), float(axis[1]), float(axis[2]), 0.0]
    c = np.cross(u, v)
    w = 1.0 + dot
    q = np.array([c[0], c[1], c[2], w], dtype=np.float64)
    q /= np.linalg.norm(q)
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def quat_from_rot_matrix(m: np.ndarray) -> list[float]:
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-8:
        q /= n
    if q[3] < 0.0:
        q = -q
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def quat_mul(a: list[float], b: list[float]) -> list[float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    q = np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )
    n = float(np.linalg.norm(q))
    if n > 1e-8:
        q /= n
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def quat_conj(q: list[float]) -> list[float]:
    return [-q[0], -q[1], -q[2], q[3]]


def quat_rotate_vec(q: list[float], v: np.ndarray) -> np.ndarray:
    vq = [float(v[0]), float(v[1]), float(v[2]), 0.0]
    res = quat_mul(quat_mul(q, vq), quat_conj(q))
    return np.array([res[0], res[1], res[2]], dtype=np.float64)


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> list[float]:
    axis = normalize(axis)
    half = angle * 0.5
    s = math.sin(half)
    return [float(axis[0] * s), float(axis[1] * s), float(axis[2] * s), float(math.cos(half))]


def clamp_quat_angle(q: list[float], max_rad: float) -> list[float]:
    x, y, z, w = q
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    w = min(1.0, max(-1.0, w))
    angle = 2.0 * math.acos(w)
    if angle <= max_rad or angle < 1e-6:
        return [x, y, z, w]
    sin_half = math.sin(angle * 0.5)
    if sin_half < 1e-6:
        return [0.0, 0.0, 0.0, 1.0]
    axis = np.array([x / sin_half, y / sin_half, z / sin_half], dtype=np.float64)
    return quat_from_axis_angle(axis, max_rad)


def matrix_to_euler(m: np.ndarray) -> tuple[float, float, float, float, float]:
    sy = math.sqrt(m[0, 0] * m[0, 0] + m[1, 0] * m[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(m[2, 1], m[2, 2])
        yaw = math.atan2(-m[2, 0], sy)
        roll = math.atan2(m[1, 0], m[0, 0])
    else:
        pitch = math.atan2(-m[1, 2], m[1, 1])
        yaw = math.atan2(-m[2, 0], sy)
        roll = 0.0
    tx = float(np.clip(m[0, 3] / 18.0, -1.0, 1.0))
    ty = float(np.clip(m[1, 3] / 18.0, -1.0, 1.0))
    return float(yaw), float(pitch), float(roll), tx, ty


def pose_to_vrm_vec(lm_a, lm_b) -> np.ndarray:
    dx = -(lm_b.x - lm_a.x)
    dy = -(lm_b.y - lm_a.y)
    dz = float(np.clip(-(lm_b.z - lm_a.z) * 0.55, -0.55, 0.75))
    return normalize(np.array([dx, dy, dz], dtype=np.float64))


def solve_upper_arm_basis(upper_vec: np.ndarray, lower_vec: np.ndarray | None, side: float) -> list[float]:
    x_axis = normalize(upper_vec) * side
    ref_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if lower_vec is not None:
        bend = np.cross(upper_vec, lower_vec) * side
        bend_len = float(np.linalg.norm(bend))
        if bend_len > 0.25:
            hint_z = normalize(np.cross(x_axis, normalize(bend)))
            if np.dot(hint_z, ref_fwd) < 0.0:
                hint_z = -hint_z
            blend = clamp01((bend_len - 0.25) / 0.45) * 0.35
            ref_fwd = normalize(ref_fwd * (1.0 - blend) + hint_z * blend)

    y_axis = np.cross(ref_fwd, x_axis)
    if float(np.linalg.norm(y_axis)) < 1e-4:
        y_axis = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), x_axis)
    y_axis = normalize(y_axis)
    z_axis = normalize(np.cross(x_axis, y_axis))
    rot = np.column_stack((x_axis, y_axis, z_axis))
    return quat_from_rot_matrix(rot)


def push_out_body_capsules(wrist_rel: np.ndarray, side: float) -> np.ndarray:
    shoulder_world = np.array([0.16 * side, 0.0, 0.0], dtype=np.float64)
    p = shoulder_world + wrist_rel

    head_c = np.array([0.0, 0.21, 0.01], dtype=np.float64)
    head_r = 0.135
    dh = p - head_c
    dist_h = float(np.linalg.norm(dh))
    if dist_h < head_r:
        n = dh / dist_h if dist_h > 1e-5 else np.array([0.3 * side, 0.0, 1.0], dtype=np.float64)
        p = head_c + normalize(n) * head_r

    a = np.array([0.0, 0.04, 0.0], dtype=np.float64)
    b = np.array([0.0, -0.34, 0.0], dtype=np.float64)
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
    closest = a + ab * t
    torso_r = 0.155
    dt = p - closest
    dist_t = float(np.linalg.norm(dt))
    if dist_t < torso_r:
        n = dt / dist_t if dist_t > 1e-5 else np.array([0.2 * side, 0.0, 1.0], dtype=np.float64)
        p = closest + normalize(n) * torso_r

    return p - shoulder_world


def solve_two_bone_arm_ik(target_rel: np.ndarray, side: float, l1: float = 0.26, l2: float = 0.22) -> tuple[np.ndarray, np.ndarray]:
    target_rel = push_out_body_capsules(target_rel, side)
    dist = float(np.linalg.norm(target_rel))
    max_reach = (l1 + l2) * 0.96
    min_reach = abs(l1 - l2) + 0.04
    dist = max(min_reach, min(max_reach, dist))
    dir_t = normalize(target_rel)
    if np.linalg.norm(dir_t) < 1e-5:
        dir_t = normalize(np.array([0.3 * side, -0.8, 0.5], dtype=np.float64))
    target = dir_t * dist

    cos_a = float(np.clip((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    pole = normalize(np.array([0.35 * side, -1.0, -0.35], dtype=np.float64))
    perp = pole - dir_t * float(np.dot(pole, dir_t))
    if float(np.linalg.norm(perp)) < 1e-4:
        perp = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    perp = normalize(perp)

    elbow_pos = dir_t * (l1 * cos_a) + perp * (l1 * sin_a)
    upper_vec = normalize(elbow_pos)
    lower_vec = normalize(target - elbow_pos)
    return upper_vec, lower_vec


def finger_curl(lm, base_i: int, mid_i: int, tip_i: int) -> float:
    v1 = normalize(np.array([lm[mid_i].x - lm[base_i].x, lm[mid_i].y - lm[base_i].y, lm[mid_i].z - lm[base_i].z]))
    v2 = normalize(np.array([lm[tip_i].x - lm[mid_i].x, lm[tip_i].y - lm[mid_i].y, lm[tip_i].z - lm[mid_i].z]))
    dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    angle = math.acos(dot)
    return clamp01(angle / 1.42)


FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
]
EYE_IDX = [
    33, 160, 158, 133, 153, 144, 468,
    362, 385, 387, 263, 373, 380, 473,
]
LIP_IDX = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    324, 318, 402, 317, 14, 87, 178, 88, 95,
]
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

ARKIT_GAINS = {
    "jawOpen": 1.28,
    "mouthSmileLeft": 1.25,
    "mouthSmileRight": 1.25,
    "mouthFrownLeft": 1.45,
    "mouthFrownRight": 1.45,
    "browDownLeft": 1.65,
    "browDownRight": 1.65,
    "browInnerUp": 1.50,
    "browOuterUpLeft": 1.35,
    "browOuterUpRight": 1.35,
    "noseSneerLeft": 1.35,
    "noseSneerRight": 1.35,
    "cheekSquintLeft": 1.25,
    "cheekSquintRight": 1.25,
    "cheekPuff": 1.35,
    "mouthFunnel": 1.25,
    "mouthPucker": 1.25,
    "mouthUpperUpLeft": 1.25,
    "mouthUpperUpRight": 1.25,
    "mouthLowerDownLeft": 1.25,
    "mouthLowerDownRight": 1.25,
    "tongueOut": 1.30,
}

MOUTH_ARKIT_KEYS = {
    "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "cheekPuff", "tongueOut",
}


def compute_hand_world_quat(wlm, side: float) -> list[float]:
    wrist = np.array([wlm[0].x, wlm[0].y, wlm[0].z], dtype=np.float64)
    idx_mcp = np.array([wlm[5].x, wlm[5].y, wlm[5].z], dtype=np.float64)
    mid_mcp = np.array([wlm[9].x, wlm[9].y, wlm[9].z], dtype=np.float64)
    pnk_mcp = np.array([wlm[17].x, wlm[17].y, wlm[17].z], dtype=np.float64)

    def to_vrm(v: np.ndarray) -> np.ndarray:
        return np.array([-v[0], -v[1], -v[2]], dtype=np.float64)

    finger_dir = normalize(to_vrm(mid_mcp - wrist))
    across = normalize(to_vrm(idx_mcp - pnk_mcp))
    if np.linalg.norm(finger_dir) < 1e-5 or np.linalg.norm(across) < 1e-5:
        return [0.0, 0.0, 0.0, 1.0]

    x_axis = finger_dir * side
    z_axis = normalize(across - x_axis * float(np.dot(across, x_axis)))
    if np.linalg.norm(z_axis) < 1e-5:
        return [0.0, 0.0, 0.0, 1.0]
    y_axis = normalize(np.cross(z_axis, x_axis))
    z_axis = normalize(np.cross(x_axis, y_axis))
    rot = np.column_stack((x_axis, y_axis, z_axis))
    return quat_from_rot_matrix(rot)


class BodyKinematicsTracker:
    def __init__(self) -> None:
        self.upper_filters = {
            "left": OneEuroVec3(1.8, 1.4),
            "right": OneEuroVec3(1.8, 1.4),
        }
        self.lower_filters = {
            "left": OneEuroVec3(2.0, 1.6),
            "right": OneEuroVec3(2.0, 1.6),
        }
        self.spine_roll_filter = OneEuroScalar(1.4, 0.7)
        self.last_hands: dict[str, tuple[object, object, object, float]] = {}

    def solve_body_and_hands(
        self, pose_res, hand_res, t_sec: float, face_span: float = 0.22
    ) -> tuple[dict[str, list[float]], dict[str, tuple[object, object, object]]]:
        bones: dict[str, list[float]] = {}
        has_pose = bool(pose_res and pose_res.pose_world_landmarks and pose_res.pose_landmarks)
        wlm = pose_res.pose_world_landmarks[0] if has_pose else None
        ilm = pose_res.pose_landmarks[0] if has_pose else None

        detected_hands: dict[str, tuple[object, object, object]] = {}
        if hand_res and hand_res.hand_landmarks and hand_res.hand_world_landmarks:
            for idx, (hlm, hwlm) in enumerate(zip(hand_res.hand_landmarks, hand_res.hand_world_landmarks)):
                wrist_2d = hlm[0]
                if not in_frame(wrist_2d, -0.04):
                    continue
                conf = 1.0
                if hand_res.handedness and idx < len(hand_res.handedness) and hand_res.handedness[idx]:
                    conf = float(getattr(hand_res.handedness[idx][0], "score", 1.0))
                if conf < 0.45:
                    continue
                palm_span = math.hypot(hlm[9].x - hlm[0].x, hlm[9].y - hlm[0].y)
                if palm_span < max(0.022, face_span * 0.13) or palm_span > max(0.65, face_span * 2.6):
                    continue

                prefix = None
                if ilm is not None:
                    d_left_avatar = math.hypot(wrist_2d.x - ilm[16].x, wrist_2d.y - ilm[16].y)
                    d_right_avatar = math.hypot(wrist_2d.x - ilm[15].x, wrist_2d.y - ilm[15].y)
                    vis16 = getattr(ilm[16], "visibility", 0.0)
                    vis15 = getattr(ilm[15], "visibility", 0.0)
                    if min(d_left_avatar, d_right_avatar) < 0.24 and max(vis15, vis16) > 0.35:
                        prefix = "left" if d_left_avatar <= d_right_avatar else "right"
                if prefix is None:
                    if hand_res.handedness and idx < len(hand_res.handedness) and hand_res.handedness[idx]:
                        label = hand_res.handedness[idx][0].category_name
                        prefix = "left" if label == "Left" else "right"
                    else:
                        prefix = "left" if wrist_2d.x < 0.5 else "right"
                if prefix not in detected_hands:
                    detected_hands[prefix] = (hlm, hwlm, wrist_2d)
                    self.last_hands[prefix] = (hlm, hwlm, wrist_2d, t_sec)

        for prefix in ("left", "right"):
            if prefix not in detected_hands and prefix in self.last_hands:
                hlm, hwlm, wrist_2d, seen_t = self.last_hands[prefix]
                if t_sec - seen_t <= 0.22:
                    detected_hands[prefix] = (hlm, hwlm, wrist_2d)
                else:
                    del self.last_hands[prefix]

        arm_configs = [
            ("right", 11, 13, 15, -1.0),
            ("left", 12, 14, 16, 1.0),
        ]
        lower_world_quats: dict[str, list[float]] = {}

        for prefix, sh_idx, el_idx, wr_idx, side in arm_configs:
            rest_dir = np.array([side, 0.0, 0.0], dtype=np.float64)
            upper_vec: np.ndarray | None = None
            lower_vec: np.ndarray | None = None

            if ilm is not None and wlm is not None:
                vis_sh = getattr(ilm[sh_idx], "visibility", 0.0)
                vis_el = getattr(ilm[el_idx], "visibility", 0.0)
                vis_wr = getattr(ilm[wr_idx], "visibility", 0.0)
                el_ok = vis_sh >= 0.42 and vis_el >= 0.42 and in_frame(ilm[el_idx], -0.06)
                wr_ok = vis_wr >= 0.42 and in_frame(ilm[wr_idx], -0.06)

                if el_ok:
                    upper_vec = pose_to_vrm_vec(wlm[sh_idx], wlm[el_idx])
                    if wr_ok:
                        lower_vec = pose_to_vrm_vec(wlm[el_idx], wlm[wr_idx])
                elif prefix in detected_hands and vis_sh >= 0.45:
                    _, _, wrist_2d = detected_hands[prefix]
                    sh_2d = ilm[sh_idx]
                    sh_width = max(abs(ilm[11].x - ilm[12].x), 0.16)
                    scale = 0.29 / sh_width
                    rx = float(np.clip(-(wrist_2d.x - sh_2d.x) * scale, -0.38, 0.38))
                    ry = float(np.clip(-(wrist_2d.y - sh_2d.y) * scale, -0.42, 0.36))
                    rz = float(np.clip(0.24 + max(0.0, ry + 0.15) * 0.25, 0.18, 0.38))
                    upper_vec, lower_vec = solve_two_bone_arm_ik(
                        np.array([rx, ry, rz], dtype=np.float64), side
                    )

            elif prefix in detected_hands:
                _, _, wrist_2d = detected_hands[prefix]
                anchor_x = 0.36 if prefix == "left" else 0.64
                rx = float(np.clip(-(wrist_2d.x - anchor_x) * 0.85, -0.36, 0.36))
                ry = float(np.clip(-(wrist_2d.y - 0.62) * 0.85, -0.35, 0.35))
                rz = 0.28
                upper_vec, lower_vec = solve_two_bone_arm_ik(
                    np.array([rx, ry, rz], dtype=np.float64), side
                )

            if upper_vec is None:
                self.upper_filters[prefix].reset()
                self.lower_filters[prefix].reset()
                continue

            upper_vec = normalize(self.upper_filters[prefix].filter(upper_vec, t_sec))
            if lower_vec is not None:
                lower_vec = normalize(self.lower_filters[prefix].filter(lower_vec, t_sec))
            else:
                self.lower_filters[prefix].reset()

            q_upper = solve_upper_arm_basis(upper_vec, lower_vec, side)
            bones[f"{prefix}UpperArm"] = q_upper

            if lower_vec is not None:
                lower_local = quat_rotate_vec(quat_conj(q_upper), lower_vec)
                q_lower = clamp_quat_angle(quat_from_two_vectors(rest_dir, lower_local), math.radians(145.0))
                bones[f"{prefix}LowerArm"] = q_lower
                lower_world_quats[prefix] = quat_mul(q_upper, q_lower)
            else:
                q_lower = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), -0.22 * side)
                bones[f"{prefix}LowerArm"] = q_lower
                lower_world_quats[prefix] = quat_mul(q_upper, q_lower)

        if ilm is not None and wlm is not None:
            if (
                getattr(ilm[11], "visibility", 0.0) > 0.55
                and getattr(ilm[12], "visibility", 0.0) > 0.55
                and in_frame(ilm[11], 0.02)
                and in_frame(ilm[12], 0.02)
            ):
                sh_vec = pose_to_vrm_vec(wlm[11], wlm[12])
                raw_roll = float(np.clip(math.atan2(sh_vec[1], abs(sh_vec[0]) + 1e-4) * 0.45, -0.30, 0.30))
                roll = self.spine_roll_filter.filter(raw_roll, t_sec)
                bones["spine"] = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), roll)

        finger_defs = [
            ("Index", 5, 6, 7, 8),
            ("Middle", 9, 10, 11, 12),
            ("Ring", 13, 14, 15, 16),
            ("Little", 17, 18, 19, 20),
        ]

        for prefix, (hlm, hwlm, _) in detected_hands.items():
            side = 1.0 if prefix == "left" else -1.0
            if prefix in lower_world_quats:
                q_hand_world = compute_hand_world_quat(hwlm, side)
                q_hand_local = quat_mul(quat_conj(lower_world_quats[prefix]), q_hand_world)
                bones[f"{prefix}Hand"] = clamp_quat_angle(q_hand_local, math.radians(70.0))

            curl_axis = np.array([0.0, 0.0, -side], dtype=np.float64)
            for fname, mcp, pip, dip, tip in finger_defs:
                c1 = finger_curl(hlm, 0, mcp, pip)
                c2 = finger_curl(hlm, mcp, pip, dip)
                c3 = finger_curl(hlm, pip, dip, tip)
                clenched = smoothstep(c1 + c2 + c3, 1.55, 2.25)
                c1 = min(1.0, c1 + (1.0 - c1) * clenched * 0.65)
                c2 = min(1.0, c2 + (1.0 - c2) * clenched * 0.75)
                c3 = min(1.0, c3 + (1.0 - c3) * clenched * 0.65)
                bones[f"{prefix}{fname}Proximal"] = quat_from_axis_angle(curl_axis, c1 * 1.40)
                bones[f"{prefix}{fname}Intermediate"] = quat_from_axis_angle(curl_axis, c2 * 1.65)
                bones[f"{prefix}{fname}Distal"] = quat_from_axis_angle(curl_axis, c3 * 1.10)

            tc1 = finger_curl(hlm, 1, 2, 3)
            tc2 = finger_curl(hlm, 2, 3, 4)
            thumb_axis = np.array([0.0, -side, -0.35 * side], dtype=np.float64)
            bones[f"{prefix}ThumbProximal"] = quat_from_axis_angle(thumb_axis, tc1 * 0.95)
            bones[f"{prefix}ThumbDistal"] = quat_from_axis_angle(thumb_axis, tc2 * 1.05)

        return bones, detected_hands


def read_exact(stream, n: int) -> bytes | None:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def mirror_arkit_name(name: str) -> str:
    if name.endswith("Left"):
        return name[:-4] + "Right"
    if name.endswith("Right"):
        return name[:-5] + "Left"
    return name


def build_debug_payload(
    face_lms, pose_res, detected_hands, mouth_shown: float, tracker_fps: float
) -> dict:
    face_pts: list[list[float]] = []
    eye_pts: list[list[float]] = []
    lip_pts: list[list[float]] = []
    if face_lms:
        n = len(face_lms)
        for i in FACE_OVAL_IDX:
            if i < n:
                face_pts.append([round(float(face_lms[i].x), 4), round(float(face_lms[i].y), 4)])
        for i in EYE_IDX:
            if i < n:
                eye_pts.append([round(float(face_lms[i].x), 4), round(float(face_lms[i].y), 4)])
        for i in LIP_IDX:
            if i < n:
                lip_pts.append([round(float(face_lms[i].x), 4), round(float(face_lms[i].y), 4)])

    pose_lines: list[list[float]] = []
    if pose_res and pose_res.pose_landmarks:
        plm = pose_res.pose_landmarks[0]
        for a, b in POSE_EDGES:
            if getattr(plm[a], "visibility", 0.0) > 0.45 and getattr(plm[b], "visibility", 0.0) > 0.45:
                pose_lines.append([
                    round(float(plm[a].x), 4), round(float(plm[a].y), 4),
                    round(float(plm[b].x), 4), round(float(plm[b].y), 4),
                ])

    hand_lines: list[list[float]] = []
    for _, (hlm, _, _) in detected_hands.items():
        for a, b in HAND_EDGES:
            hand_lines.append([
                round(float(hlm[a].x), 4), round(float(hlm[a].y), 4),
                round(float(hlm[b].x), 4), round(float(hlm[b].y), 4),
            ])

    return {
        "face_pts": face_pts,
        "eye_pts": eye_pts,
        "lip_pts": lip_pts,
        "pose_lines": pose_lines,
        "hand_lines": hand_lines,
        "mouth_shown": round(float(mouth_shown), 3),
        "tracker_fps": round(float(tracker_fps), 1),
        "hands_detected": len(detected_hands),
    }


def compute_mouth_shown(face_lms, detected_hands) -> float:
    if not face_lms or not detected_hands or len(face_lms) < 264:
        return 1.0
    mx = 0.5 * (face_lms[13].x + face_lms[14].x)
    my = 0.5 * (face_lms[13].y + face_lms[14].y)
    iod = max(math.hypot(face_lms[33].x - face_lms[263].x, face_lms[33].y - face_lms[263].y), 0.04)
    min_dist = 999.0
    for _, (hlm, _, _) in detected_hands.items():
        for i in (0, 4, 8, 9, 12, 16, 20):
            d = math.hypot(hlm[i].x - mx, hlm[i].y - my) / iod
            if d < min_dist:
                min_dist = d
    return smoothstep(min_dist, 0.38, 0.82)


def main() -> None:
    face_path = find_asset("face_landmarker.task", "WAYTUBER_FACE_MODEL")
    if not face_path:
        raise FileNotFoundError("face_landmarker.task not found")

    face_lm = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=face_path),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
    )

    pose_path = find_asset("pose_landmarker_lite.task", "WAYTUBER_POSE_MODEL")
    pose_lm = (
        vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=pose_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        if pose_path
        else None
    )

    hand_path = find_asset("hand_landmarker.task", "WAYTUBER_HAND_MODEL")
    hand_lm = (
        vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=hand_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.42,
                min_hand_presence_confidence=0.42,
                min_tracking_confidence=0.42,
            )
        )
        if hand_path
        else None
    )

    kin = BodyKinematicsTracker()
    pool = ThreadPoolExecutor(max_workers=2)
    stdin = sys.stdin.buffer
    stdout = sys.stdout
    start_t = time.monotonic()
    last_ts = 0
    prev_t = start_t
    fps_ema = 30.0

    try:
        while True:
            hdr = read_exact(stdin, 12)
            if hdr is None:
                break
            w, h, flags = struct.unpack("<III", hdr)
            if w == 0 or h == 0 or w > 4096 or h > 4096:
                break
            raw = read_exact(stdin, w * h * 3)
            if raw is None:
                break
            debug_on = bool(flags & 1)

            rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            now = time.monotonic()
            dt = max(now - prev_t, 1e-3)
            prev_t = now
            fps_ema = fps_ema * 0.85 + (1.0 / dt) * 0.15
            t_sec = now - start_t
            ts = max(last_ts + 1, int(t_sec * 1000))
            last_ts = ts

            pose_fut = pool.submit(pose_lm.detect_for_video, mp_image, ts) if pose_lm is not None else None
            hand_fut = pool.submit(hand_lm.detect_for_video, mp_image, ts) if hand_lm is not None else None
            res = face_lm.detect_for_video(mp_image, ts)
            pose_res = pose_fut.result() if pose_fut is not None else None
            hand_res = hand_fut.result() if hand_fut is not None else None

            face_lms = res.face_landmarks[0] if res.face_landmarks else None
            face_span = 0.22
            if face_lms and len(face_lms) > 263:
                face_span = max(
                    0.06,
                    math.hypot(face_lms[33].x - face_lms[263].x, face_lms[33].y - face_lms[263].y) * 2.2,
                )

            bone_rotations, detected_hands = kin.solve_body_and_hands(
                pose_res, hand_res, t_sec, face_span
            )

            if not res.face_blendshapes or not res.facial_transformation_matrixes:
                out = {"detected": bool(bone_rotations), "bone_rotations": bone_rotations}
                if debug_on:
                    out["debug"] = build_debug_payload(face_lms, pose_res, detected_hands, 1.0, fps_ema)
                stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
                stdout.flush()
                continue

            b = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            raw_yaw, raw_pitch, raw_roll, tx, ty = matrix_to_euler(mat)

            yaw = float(np.clip(-raw_yaw * 1.15, -0.90, 0.90))
            pitch = float(np.clip(raw_pitch * 1.10, -0.70, 0.70))
            roll = float(np.clip(-raw_roll * 1.08, -0.68, 0.68))
            head_x = float(-tx)
            head_y = float(ty)

            mouth_shown = compute_mouth_shown(face_lms, detected_hands)

            bl_raw = remap(b.get("eyeBlinkRight", 0.0), 0.14, 0.58)
            br_raw = remap(b.get("eyeBlinkLeft", 0.0), 0.14, 0.58)
            yaw_deg = abs(math.degrees(yaw))
            side_on = smoothstep(yaw_deg, 24.0, 38.0)
            if side_on > 0.0:
                near = bl_raw if yaw < 0.0 else br_raw
                bl_raw = bl_raw * (1.0 - side_on) + near * side_on
                br_raw = br_raw * (1.0 - side_on) + near * side_on
            alone = smoothstep(abs(bl_raw - br_raw), 0.20, 0.38)
            mid_blink = 0.5 * (bl_raw + br_raw)
            blink_left = bl_raw * alone + mid_blink * (1.0 - alone)
            blink_right = br_raw * alone + mid_blink * (1.0 - alone)

            lip_gap_norm = 0.08
            if face_lms and len(face_lms) > 263:
                iod = max(math.hypot(face_lms[33].x - face_lms[263].x, face_lms[33].y - face_lms[263].y), 0.04)
                lip_gap_norm = math.hypot(face_lms[13].x - face_lms[14].x, face_lms[13].y - face_lms[14].y) / iod

            jaw = b.get("jawOpen", 0.0) * mouth_shown
            if lip_gap_norm < 0.022 and jaw < 0.32:
                jaw *= 0.25
            funnel = b.get("mouthFunnel", 0.0) * mouth_shown
            pucker = b.get("mouthPucker", 0.0) * mouth_shown
            smile = 0.5 * (b.get("mouthSmileLeft", 0.0) + b.get("mouthSmileRight", 0.0)) * mouth_shown
            frown = 0.5 * (b.get("mouthFrownLeft", 0.0) + b.get("mouthFrownRight", 0.0)) * mouth_shown
            stretch = 0.5 * (b.get("mouthStretchLeft", 0.0) + b.get("mouthStretchRight", 0.0)) * mouth_shown
            brow_down = 0.5 * (b.get("browDownLeft", 0.0) + b.get("browDownRight", 0.0))
            brow_up = b.get("browInnerUp", 0.0)
            eye_wide = 0.5 * (b.get("eyeWideLeft", 0.0) + b.get("eyeWideRight", 0.0))

            gaze_x_raw = (
                (b.get("eyeLookOutRight", 0.0) - b.get("eyeLookInRight", 0.0))
                + (b.get("eyeLookInLeft", 0.0) - b.get("eyeLookOutLeft", 0.0))
            ) * 0.72
            gaze_y_raw = (
                (b.get("eyeLookUpLeft", 0.0) + b.get("eyeLookUpRight", 0.0))
                - (b.get("eyeLookDownLeft", 0.0) + b.get("eyeLookDownRight", 0.0))
            ) * 0.72
            gaze_x = float(np.clip(-gaze_x_raw, -1.0, 1.0))
            gaze_y = float(np.clip(gaze_y_raw, -1.0, 1.0))

            mouth_aa = remap(jaw, 0.03, 0.46)
            mouth_oh = clamp01(remap(funnel, 0.05, 0.42) * 0.9 + mouth_aa * 0.15)
            mouth_ou = remap(pucker, 0.07, 0.50)
            mouth_ee = clamp01(remap(stretch, 0.07, 0.46) * 0.85 + remap(smile, 0.22, 0.70) * 0.35)
            mouth_ih = remap(
                0.25
                * (
                    b.get("mouthUpperUpLeft", 0.0)
                    + b.get("mouthUpperUpRight", 0.0)
                    + b.get("mouthLowerDownLeft", 0.0)
                    + b.get("mouthLowerDownRight", 0.0)
                )
                * mouth_shown,
                0.06,
                0.44,
            )

            arkit = {}
            for k, v in b.items():
                if k == "_neutral" or v <= 0.002:
                    continue
                mk = mirror_arkit_name(k)
                if mk == "eyeBlinkLeft":
                    val = blink_left
                elif mk == "eyeBlinkRight":
                    val = blink_right
                else:
                    gain = ARKIT_GAINS.get(mk, 1.12)
                    val = clamp01(v * gain)
                    if mk in MOUTH_ARKIT_KEYS:
                        val *= mouth_shown
                if val > 0.003:
                    arkit[mk] = round(val, 4)
            if lip_gap_norm < 0.022 and arkit.get("jawOpen", 0.0) < 0.35:
                arkit["mouthClose"] = max(arkit.get("mouthClose", 0.0), 0.55)
                arkit["jawOpen"] = round(arkit.get("jawOpen", 0.0) * 0.25, 4)

            crops = None
            if face_lms and len(face_lms) > 386:
                le_cx = 0.5 * (face_lms[33].x + face_lms[133].x)
                le_cy = 0.5 * (face_lms[159].y + face_lms[145].y)
                le_w = max(0.03, math.hypot(face_lms[133].x - face_lms[33].x, face_lms[133].y - face_lms[33].y) * 1.95)
                re_cx = 0.5 * (face_lms[362].x + face_lms[263].x)
                re_cy = 0.5 * (face_lms[386].y + face_lms[374].y)
                re_w = max(0.03, math.hypot(face_lms[263].x - face_lms[362].x, face_lms[263].y - face_lms[362].y) * 1.95)
                eye_dx = re_cx - le_cx
                eye_dy = re_cy - le_cy
                face_roll = math.atan2(eye_dy, max(abs(eye_dx), 1e-4))
                m_cx = 0.5 * (face_lms[61].x + face_lms[291].x)
                m_cy = 0.5 * (face_lms[13].y + face_lms[14].y)
                m_size = max(0.05, math.hypot(face_lms[291].x - face_lms[61].x, face_lms[291].y - face_lms[61].y) * 1.85)
                crops = {
                    "left_eye": [round(float(re_cx), 4), round(float(re_cy), 4), round(float(re_w), 4), round(float(re_w * 0.68), 4)],
                    "right_eye": [round(float(le_cx), 4), round(float(le_cy), 4), round(float(le_w), 4), round(float(le_w * 0.68), 4)],
                    "mouth": [round(float(m_cx), 4), round(float(m_cy), 4), round(float(m_size), 4), round(float(m_size), 4)],
                    "roll": round(float(face_roll), 4),
                }

            out = {
                "detected": True,
                "head_yaw": round(yaw, 4),
                "head_pitch": round(pitch, 4),
                "head_roll": round(roll, 4),
                "head_x": round(head_x, 4),
                "head_y": round(head_y, 4),
                "eye_gaze_x": round(gaze_x, 4),
                "eye_gaze_y": round(gaze_y, 4),
                "blink_left": round(blink_left, 4),
                "blink_right": round(blink_right, 4),
                "mouth_aa": round(mouth_aa, 4),
                "mouth_ih": round(mouth_ih, 4),
                "mouth_ou": round(mouth_ou, 4),
                "mouth_ee": round(mouth_ee, 4),
                "mouth_oh": round(mouth_oh, 4),
                "happy": round(remap(smile, 0.22, 0.72), 4),
                "angry": round(remap(brow_down, 0.18, 0.62), 4),
                "sad": round(remap(frown * 0.7 + brow_up * 0.35, 0.18, 0.62), 4),
                "surprised": round(remap(brow_up * 0.55 + eye_wide * 0.45, 0.20, 0.66), 4),
                "arkit": arkit,
                "bone_rotations": bone_rotations,
            }
            if crops is not None:
                out["crops"] = crops
            if debug_on:
                out["debug"] = build_debug_payload(face_lms, pose_res, detected_hands, mouth_shown, fps_ema)
            stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
            stdout.flush()
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
