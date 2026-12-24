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
    return clamp01(angle / 1.55)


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
        self.spine_roll_filter = OneEuroScalar(1.2, 0.6)
        self.head_filters = {
            "yaw": OneEuroScalar(1.6, 1.0),
            "pitch": OneEuroScalar(1.6, 1.0),
            "roll": OneEuroScalar(1.6, 1.0),
            "x": OneEuroScalar(1.2, 0.6),
            "y": OneEuroScalar(1.2, 0.6),
            "gx": OneEuroScalar(2.4, 1.4),
            "gy": OneEuroScalar(2.4, 1.4),
        }

    def solve_body_and_hands(self, pose_res, hand_res, t_sec: float) -> dict[str, list[float]]:
        bones: dict[str, list[float]] = {}
        has_pose = bool(pose_res and pose_res.pose_world_landmarks and pose_res.pose_landmarks)
        wlm = pose_res.pose_world_landmarks[0] if has_pose else None
        ilm = pose_res.pose_landmarks[0] if has_pose else None

        detected_hands: dict[str, tuple[object, object, object]] = {}
        if hand_res and hand_res.hand_landmarks and hand_res.hand_world_landmarks:
            for idx, (hlm, hwlm) in enumerate(zip(hand_res.hand_landmarks, hand_res.hand_world_landmarks)):
                wrist_2d = hlm[0]
                if not in_frame(wrist_2d, 0.015):
                    continue
                prefix = None
                if ilm is not None:
                    d_left_avatar = math.hypot(wrist_2d.x - ilm[16].x, wrist_2d.y - ilm[16].y)
                    d_right_avatar = math.hypot(wrist_2d.x - ilm[15].x, wrist_2d.y - ilm[15].y)
                    vis16 = getattr(ilm[16], "visibility", 0.0)
                    vis15 = getattr(ilm[15], "visibility", 0.0)
                    if min(d_left_avatar, d_right_avatar) < 0.22 and max(vis15, vis16) > 0.35:
                        prefix = "left" if d_left_avatar <= d_right_avatar else "right"
                if prefix is None:
                    if hand_res.handedness and idx < len(hand_res.handedness) and hand_res.handedness[idx]:
                        label = hand_res.handedness[idx][0].category_name
                        prefix = "left" if label == "Left" else "right"
                    else:
                        prefix = "left" if wrist_2d.x < 0.5 else "right"
                if prefix not in detected_hands:
                    detected_hands[prefix] = (hlm, hwlm, wrist_2d)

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
                el_ok = vis_sh >= 0.55 and vis_el >= 0.55 and in_frame(ilm[el_idx], 0.025)
                wr_ok = vis_wr >= 0.55 and in_frame(ilm[wr_idx], 0.025)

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
                bones[f"{prefix}{fname}Proximal"] = quat_from_axis_angle(curl_axis, c1 * 1.25)
                bones[f"{prefix}{fname}Intermediate"] = quat_from_axis_angle(curl_axis, c2 * 1.35)
                bones[f"{prefix}{fname}Distal"] = quat_from_axis_angle(curl_axis, c3 * 1.15)

            tc1 = finger_curl(hlm, 1, 2, 3)
            tc2 = finger_curl(hlm, 2, 3, 4)
            thumb_axis = np.array([0.0, -side, -0.35 * side], dtype=np.float64)
            bones[f"{prefix}ThumbProximal"] = quat_from_axis_angle(thumb_axis, tc1 * 0.9)
            bones[f"{prefix}ThumbDistal"] = quat_from_axis_angle(thumb_axis, tc2 * 1.0)

        return bones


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
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.55,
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

    try:
        while True:
            hdr = read_exact(stdin, 8)
            if hdr is None:
                break
            w, h = struct.unpack("<II", hdr)
            if w == 0 or h == 0 or w > 4096 or h > 4096:
                break
            raw = read_exact(stdin, w * h * 3)
            if raw is None:
                break

            rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            now = time.monotonic()
            t_sec = now - start_t
            ts = max(last_ts + 1, int(t_sec * 1000))
            last_ts = ts

            pose_fut = pool.submit(pose_lm.detect_for_video, mp_image, ts) if pose_lm is not None else None
            hand_fut = pool.submit(hand_lm.detect_for_video, mp_image, ts) if hand_lm is not None else None
            res = face_lm.detect_for_video(mp_image, ts)
            pose_res = pose_fut.result() if pose_fut is not None else None
            hand_res = hand_fut.result() if hand_fut is not None else None

            bone_rotations = kin.solve_body_and_hands(pose_res, hand_res, t_sec)

            if not res.face_blendshapes or not res.facial_transformation_matrixes:
                out = {"detected": bool(bone_rotations), "bone_rotations": bone_rotations}
                stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
                stdout.flush()
                continue

            b = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            yaw, pitch, roll, tx, ty = matrix_to_euler(mat)

            yaw = kin.head_filters["yaw"].filter(float(np.clip(-yaw * 1.12, -0.85, 0.85)), t_sec)
            pitch = kin.head_filters["pitch"].filter(float(np.clip(pitch * 1.08, -0.65, 0.65)), t_sec)
            roll = kin.head_filters["roll"].filter(float(np.clip(-roll * 1.08, -0.65, 0.65)), t_sec)
            head_x = kin.head_filters["x"].filter(float(-tx), t_sec)
            head_y = kin.head_filters["y"].filter(float(ty), t_sec)

            jaw = b.get("jawOpen", 0.0)
            funnel = b.get("mouthFunnel", 0.0)
            pucker = b.get("mouthPucker", 0.0)
            smile = 0.5 * (b.get("mouthSmileLeft", 0.0) + b.get("mouthSmileRight", 0.0))
            frown = 0.5 * (b.get("mouthFrownLeft", 0.0) + b.get("mouthFrownRight", 0.0))
            stretch = 0.5 * (b.get("mouthStretchLeft", 0.0) + b.get("mouthStretchRight", 0.0))
            brow_down = 0.5 * (b.get("browDownLeft", 0.0) + b.get("browDownRight", 0.0))
            brow_up = b.get("browInnerUp", 0.0)
            eye_wide = 0.5 * (b.get("eyeWideLeft", 0.0) + b.get("eyeWideRight", 0.0))

            gaze_x_raw = (
                (b.get("eyeLookOutRight", 0.0) - b.get("eyeLookInRight", 0.0))
                + (b.get("eyeLookInLeft", 0.0) - b.get("eyeLookOutLeft", 0.0))
            ) * 0.65
            gaze_y_raw = (
                (b.get("eyeLookUpLeft", 0.0) + b.get("eyeLookUpRight", 0.0))
                - (b.get("eyeLookDownLeft", 0.0) + b.get("eyeLookDownRight", 0.0))
            ) * 0.65
            gaze_x = kin.head_filters["gx"].filter(float(np.clip(-gaze_x_raw, -1.0, 1.0)), t_sec)
            gaze_y = kin.head_filters["gy"].filter(float(np.clip(gaze_y_raw, -1.0, 1.0)), t_sec)

            mouth_aa = remap(jaw, 0.04, 0.50)
            mouth_oh = clamp01(remap(funnel, 0.06, 0.45) * 0.9 + mouth_aa * 0.15)
            mouth_ou = remap(pucker, 0.08, 0.55)
            mouth_ee = clamp01(remap(stretch, 0.08, 0.5) * 0.8 + remap(smile, 0.25, 0.75) * 0.35)
            mouth_ih = remap(
                0.25
                * (
                    b.get("mouthUpperUpLeft", 0.0)
                    + b.get("mouthUpperUpRight", 0.0)
                    + b.get("mouthLowerDownLeft", 0.0)
                    + b.get("mouthLowerDownRight", 0.0)
                ),
                0.08,
                0.48,
            )

            arkit = {}
            for k, v in b.items():
                if k == "_neutral" or v <= 0.002:
                    continue
                mk = mirror_arkit_name(k)
                if mk.startswith("eyeBlink"):
                    arkit[mk] = remap(v, 0.16, 0.62)
                else:
                    arkit[mk] = clamp01(v)

            out = {
                "detected": True,
                "head_yaw": yaw,
                "head_pitch": pitch,
                "head_roll": roll,
                "head_x": head_x,
                "head_y": head_y,
                "eye_gaze_x": gaze_x,
                "eye_gaze_y": gaze_y,
                "blink_left": remap(b.get("eyeBlinkRight", 0.0), 0.16, 0.62),
                "blink_right": remap(b.get("eyeBlinkLeft", 0.0), 0.16, 0.62),
                "mouth_aa": mouth_aa,
                "mouth_ih": mouth_ih,
                "mouth_ou": mouth_ou,
                "mouth_ee": mouth_ee,
                "mouth_oh": mouth_oh,
                "happy": remap(smile, 0.28, 0.78),
                "angry": remap(brow_down, 0.22, 0.68),
                "sad": remap(frown * 0.7 + brow_up * 0.35, 0.22, 0.68),
                "surprised": remap(brow_up * 0.55 + eye_wide * 0.45, 0.24, 0.72),
                "arkit": arkit,
                "bone_rotations": bone_rotations,
            }
            stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
            stdout.flush()
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
