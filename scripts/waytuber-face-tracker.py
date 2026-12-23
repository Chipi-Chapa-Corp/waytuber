#!/usr/bin/env python3
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import json
import math
import struct
import sys
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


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


def quat_from_two_vectors(u: np.ndarray, v: np.ndarray) -> list[float]:
    u = normalize(u)
    v = normalize(v)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.9999:
        return [0.0, 0.0, 0.0, 1.0]
    if dot < -0.9999:
        ortho = np.cross(np.array([0.0, 1.0, 0.0]), u)
        if np.linalg.norm(ortho) < 1e-4:
            ortho = np.cross(np.array([1.0, 0.0, 0.0]), u)
        axis = normalize(ortho)
        return [float(axis[0]), float(axis[1]), float(axis[2]), 0.0]
    c = np.cross(u, v)
    w = 1.0 + dot
    q = np.array([c[0], c[1], c[2], w], dtype=np.float64)
    q /= np.linalg.norm(q)
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def quat_mul(a: list[float], b: list[float]) -> list[float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    q = np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-8:
        q /= n
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def quat_conj(q: list[float]) -> list[float]:
    return [-q[0], -q[1], -q[2], q[3]]


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> list[float]:
    axis = normalize(axis)
    half = angle * 0.5
    s = math.sin(half)
    return [float(axis[0] * s), float(axis[1] * s), float(axis[2] * s), float(math.cos(half))]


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
    dz = -(lm_b.z - lm_a.z) * 0.65
    return normalize(np.array([dx, dy, dz], dtype=np.float64))


def extract_pose_bones(pose_res) -> dict[str, list[float]]:
    bones: dict[str, list[float]] = {}
    if not pose_res.pose_world_landmarks or not pose_res.pose_landmarks:
        return bones

    wlm = pose_res.pose_world_landmarks[0]
    ilm = pose_res.pose_landmarks[0]

    # Mirror webcam so user's right arm moves avatar's left arm (mirror view)
    # MediaPipe indices: 11=left_shoulder, 12=right_shoulder, 13=left_elbow, 14=right_elbow, 15=left_wrist, 16=right_wrist
    arm_pairs = [
        ("rightUpperArm", "rightLowerArm", 11, 13, 15, np.array([-1.0, 0.0, 0.0])),
        ("leftUpperArm", "leftLowerArm", 12, 14, 16, np.array([1.0, 0.0, 0.0])),
    ]

    for upper_name, lower_name, sh_idx, el_idx, wr_idx, rest_dir in arm_pairs:
        vis_sh = getattr(ilm[sh_idx], "visibility", 1.0)
        vis_el = getattr(ilm[el_idx], "visibility", 1.0)
        vis_wr = getattr(ilm[wr_idx], "visibility", 1.0)
        if vis_sh > 0.35 and vis_el > 0.35:
            upper_vec = pose_to_vrm_vec(wlm[sh_idx], wlm[el_idx])
            q_upper = quat_from_two_vectors(rest_dir, upper_vec)
            bones[upper_name] = q_upper
            if vis_wr > 0.3:
                lower_vec = pose_to_vrm_vec(wlm[el_idx], wlm[wr_idx])
                q_lower_world = quat_from_two_vectors(rest_dir, lower_vec)
                bones[lower_name] = quat_mul(quat_conj(q_upper), q_lower_world)

    if getattr(ilm[11], "visibility", 0.0) > 0.4 and getattr(ilm[12], "visibility", 0.0) > 0.4:
        sh_vec = pose_to_vrm_vec(wlm[11], wlm[12])
        roll = float(np.clip(math.atan2(sh_vec[1], abs(sh_vec[0]) + 1e-4) * 0.55, -0.35, 0.35))
        bones["spine"] = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), roll)

    return bones


def finger_curl(lm, base_i: int, mid_i: int, tip_i: int) -> float:
    v1 = normalize(np.array([lm[mid_i].x - lm[base_i].x, lm[mid_i].y - lm[base_i].y, lm[mid_i].z - lm[base_i].z]))
    v2 = normalize(np.array([lm[tip_i].x - lm[mid_i].x, lm[tip_i].y - lm[mid_i].y, lm[tip_i].z - lm[mid_i].z]))
    dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    angle = math.acos(dot)
    return clamp01(angle / 1.55)


def extract_hand_bones(hand_res) -> dict[str, list[float]]:
    bones: dict[str, list[float]] = {}
    if not hand_res.hand_landmarks or not hand_res.handedness:
        return bones

    finger_defs = [
        ("Index", 5, 6, 7, 8),
        ("Middle", 9, 10, 11, 12),
        ("Ring", 13, 14, 15, 16),
        ("Little", 17, 18, 19, 20),
    ]

    for landmarks, handedness in zip(hand_res.hand_landmarks, hand_res.handedness):
        label = handedness[0].category_name if handedness else "Right"
        # Mirror mode: camera "Left" corresponds to avatar's "left" side
        prefix = "left" if label == "Left" else "right"
        curl_sign = -1.0 if prefix == "left" else 1.0
        curl_axis = np.array([0.0, 0.0, curl_sign])

        for fname, mcp, pip, dip, tip in finger_defs:
            c1 = finger_curl(landmarks, 0, mcp, pip)
            c2 = finger_curl(landmarks, mcp, pip, dip)
            c3 = finger_curl(landmarks, pip, dip, tip)
            bones[f"{prefix}{fname}Proximal"] = quat_from_axis_angle(curl_axis, c1 * 1.25)
            bones[f"{prefix}{fname}Intermediate"] = quat_from_axis_angle(curl_axis, c2 * 1.35)
            bones[f"{prefix}{fname}Distal"] = quat_from_axis_angle(curl_axis, c3 * 1.15)

        tc1 = finger_curl(landmarks, 1, 2, 3)
        tc2 = finger_curl(landmarks, 2, 3, 4)
        thumb_axis = np.array([0.0, curl_sign, 0.35 * curl_sign])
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
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
    )

    pose_path = find_asset("pose_landmarker_lite.task", "WAYTUBER_POSE_MODEL")
    pose_lm = (
        vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=pose_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.4,
                min_pose_presence_confidence=0.4,
                min_tracking_confidence=0.4,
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
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
        )
        if hand_path
        else None
    )

    stdin = sys.stdin.buffer
    stdout = sys.stdout
    start_ms = int(time.monotonic() * 1000)
    last_ts = 0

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
        ts = max(last_ts + 1, int(time.monotonic() * 1000) - start_ms)
        last_ts = ts

        bone_rotations: dict[str, list[float]] = {}
        if pose_lm is not None:
            pose_res = pose_lm.detect_for_video(mp_image, ts)
            bone_rotations.update(extract_pose_bones(pose_res))
        if hand_lm is not None:
            hand_res = hand_lm.detect_for_video(mp_image, ts)
            bone_rotations.update(extract_hand_bones(hand_res))

        res = face_lm.detect_for_video(mp_image, ts)
        if not res.face_blendshapes or not res.facial_transformation_matrixes:
            out = {"detected": bool(bone_rotations), "bone_rotations": bone_rotations}
            stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
            stdout.flush()
            continue

        b = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
        mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
        yaw, pitch, roll, tx, ty = matrix_to_euler(mat)

        jaw = b.get("jawOpen", 0.0)
        funnel = b.get("mouthFunnel", 0.0)
        pucker = b.get("mouthPucker", 0.0)
        smile = 0.5 * (b.get("mouthSmileLeft", 0.0) + b.get("mouthSmileRight", 0.0))
        frown = 0.5 * (b.get("mouthFrownLeft", 0.0) + b.get("mouthFrownRight", 0.0))
        stretch = 0.5 * (b.get("mouthStretchLeft", 0.0) + b.get("mouthStretchRight", 0.0))
        brow_down = 0.5 * (b.get("browDownLeft", 0.0) + b.get("browDownRight", 0.0))
        brow_up = b.get("browInnerUp", 0.0)
        eye_wide = 0.5 * (b.get("eyeWideLeft", 0.0) + b.get("eyeWideRight", 0.0))

        gaze_x = (
            (b.get("eyeLookOutRight", 0.0) - b.get("eyeLookInRight", 0.0))
            + (b.get("eyeLookInLeft", 0.0) - b.get("eyeLookOutLeft", 0.0))
        ) * 0.65
        gaze_y = (
            (b.get("eyeLookUpLeft", 0.0) + b.get("eyeLookUpRight", 0.0))
            - (b.get("eyeLookDownLeft", 0.0) + b.get("eyeLookDownRight", 0.0))
        ) * 0.65

        mouth_aa = remap(jaw, 0.04, 0.50)
        mouth_oh = clamp01(remap(funnel, 0.06, 0.45) * 0.9 + mouth_aa * 0.15)
        mouth_ou = remap(pucker, 0.08, 0.55)
        mouth_ee = clamp01(remap(stretch, 0.08, 0.5) * 0.8 + remap(smile, 0.25, 0.75) * 0.35)
        mouth_ih = remap(
            0.25 * (
                b.get("mouthUpperUpLeft", 0.0)
                + b.get("mouthUpperUpRight", 0.0)
                + b.get("mouthLowerDownLeft", 0.0)
                + b.get("mouthLowerDownRight", 0.0)
            ),
            0.08,
            0.48,
        )

        out = {
            "detected": True,
            "head_yaw": float(np.clip(-yaw * 1.15, -0.85, 0.85)),
            "head_pitch": float(np.clip(pitch * 1.1, -0.65, 0.65)),
            "head_roll": float(np.clip(-roll * 1.1, -0.65, 0.65)),
            "head_x": float(-tx),
            "head_y": float(ty),
            "eye_gaze_x": float(np.clip(-gaze_x, -1.0, 1.0)),
            "eye_gaze_y": float(np.clip(gaze_y, -1.0, 1.0)),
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
            "bone_rotations": bone_rotations,
        }
        stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
        stdout.flush()


if __name__ == "__main__":
    main()
