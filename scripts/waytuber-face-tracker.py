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

MOUTH_ARKIT_KEYS = {
    "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "cheekPuff", "tongueOut",
}


def find_asset(filenames: tuple[str, ...], env_var: str = "") -> str | None:
    if env_var:
        p = os.environ.get(env_var, "")
        if p and os.path.isfile(p):
            return p
    for filename in filenames:
        for p in (
            f"/usr/local/share/waytuber/{filename}",
            os.path.join(os.path.dirname(__file__), "..", "assets", filename),
        ):
            if os.path.isfile(p):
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


def lm2d(lm) -> list[float]:
    return [
        round(float(lm.x), 4),
        round(float(lm.y), 4),
        round(float(getattr(lm, "visibility", 0.0)), 3),
    ]


def lm3d(lm) -> list[float]:
    return [
        round(float(lm.x), 4),
        round(float(lm.y), 4),
        round(float(lm.z), 4),
    ]


def extract_body_observation(pose_res, hand_res, face_span: float) -> tuple[dict, list]:
    pose_out = None
    if pose_res and pose_res.pose_landmarks and pose_res.pose_world_landmarks:
        ilm = pose_res.pose_landmarks[0]
        wlm = pose_res.pose_world_landmarks[0]
        pose_out = {
            "shoulders_2d": [lm2d(ilm[11]), lm2d(ilm[12])],
            "elbows_2d": [lm2d(ilm[13]), lm2d(ilm[14])],
            "wrists_2d": [lm2d(ilm[15]), lm2d(ilm[16])],
            "shoulders_3d": [lm3d(wlm[11]), lm3d(wlm[12])],
            "elbows_3d": [lm3d(wlm[13]), lm3d(wlm[14])],
            "wrists_3d": [lm3d(wlm[15]), lm3d(wlm[16])],
        }

    hands_out = []
    raw_hand_lms = []
    if hand_res and hand_res.hand_landmarks and hand_res.hand_world_landmarks:
        for idx, (hlm, hwlm) in enumerate(zip(hand_res.hand_landmarks, hand_res.hand_world_landmarks)):
            score = 1.0
            label = "Left" if hlm[0].x < 0.5 else "Right"
            if hand_res.handedness and idx < len(hand_res.handedness) and hand_res.handedness[idx]:
                cat = hand_res.handedness[idx][0]
                score = float(getattr(cat, "score", 1.0))
                label = str(getattr(cat, "category_name", label))
            if score < 0.22:
                continue
            hands_out.append({
                "handedness": label,
                "score": round(score, 3),
                "flat": [lm3d(p) for p in hlm],
                "world": [lm3d(p) for p in hwlm],
            })
            raw_hand_lms.append(hlm)

    body = {
        "face_span": round(float(face_span), 4),
        "pose": pose_out,
        "hands": hands_out,
    }
    return body, raw_hand_lms


def compute_mouth_shown(face_lms, raw_hand_lms) -> float:
    if not face_lms or not raw_hand_lms or len(face_lms) < 264:
        return 1.0
    mx = 0.5 * (face_lms[13].x + face_lms[14].x)
    my = 0.5 * (face_lms[13].y + face_lms[14].y)
    iod = max(math.hypot(face_lms[33].x - face_lms[263].x, face_lms[33].y - face_lms[263].y), 0.04)
    min_dist = 999.0
    for hlm in raw_hand_lms:
        for i in (0, 4, 8, 9, 12, 16, 20):
            d = math.hypot(hlm[i].x - mx, hlm[i].y - my) / iod
            if d < min_dist:
                min_dist = d
    return smoothstep(min_dist, 0.38, 0.82)


def estimate_tongue_direction(rgb: np.ndarray, face_lms, tongue_out: float) -> tuple[float, float]:
    if tongue_out < 0.16 or not face_lms or len(face_lms) < 300:
        return 0.0, 0.0
    h, w, _ = rgb.shape
    cx = 0.5 * (face_lms[61].x + face_lms[291].x) * w
    cy = 0.5 * (face_lms[13].y + face_lms[14].y) * h
    hw = max(6.0, 0.5 * math.hypot((face_lms[291].x - face_lms[61].x) * w, (face_lms[291].y - face_lms[61].y) * h))

    x0 = max(0, int(cx - hw * 0.90))
    x1 = min(w, int(cx + hw * 0.90))
    y0 = max(0, int(face_lms[13].y * h - hw * 0.15))
    y1 = min(h, int(face_lms[14].y * h + hw * 0.72))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0, 0.0

    cheek_rg = 26.0
    cheek_vals = []
    for idx in (50, 280):
        px = int(np.clip(face_lms[idx].x * w, 2, w - 3))
        py = int(np.clip(face_lms[idx].y * h, 2, h - 3))
        patch = rgb[py - 2 : py + 3, px - 2 : px + 3].astype(np.float32)
        cheek_vals.append(float(np.mean(patch[:, :, 0] - patch[:, :, 1])))
    if cheek_vals:
        cheek_rg = max(16.0, sum(cheek_vals) / len(cheek_vals))

    roi = rgb[y0:y1, x0:x1].astype(np.float32)
    r = roi[:, :, 0]
    g = roi[:, :, 1]
    b = roi[:, :, 2]
    red_excess = (r - g) - (cheek_rg + 12.0)
    pink_score = np.maximum(0.0, red_excess) * np.maximum(0.0, r - 75.0) * np.maximum(0.0, r - b - 6.0)
    total = float(np.sum(pink_score))
    if total < 1e-3:
        return 0.0, 0.0

    active_frac = float(np.mean(pink_score > 0.0))
    conf = smoothstep(active_frac, 0.03, 0.16)
    if conf <= 0.01:
        return 0.0, 0.0

    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    mean_x = float(np.sum(pink_score * xs) / total)
    mean_y = float(np.sum(pink_score * ys) / total)

    raw_side = float(np.clip(-((mean_x - cx) / (hw * 0.44)), -1.0, 1.0)) * conf
    raw_up = float(np.clip(-((mean_y - cy) / (hw * 0.44)), -1.0, 1.0)) * conf
    return raw_side, raw_up


def build_debug_payload(
    face_lms, pose_res, raw_hand_lms, mouth_shown: float, tracker_fps: float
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
    for hlm in raw_hand_lms:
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
        "hands_detected": len(raw_hand_lms),
    }


def main() -> None:
    face_path = find_asset(("face_landmarker.task",), "WAYTUBER_FACE_MODEL")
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

    pose_path = find_asset(
        ("pose_landmarker_full.task", "pose_landmarker_lite.task"),
        "WAYTUBER_POSE_MODEL",
    )
    pose_lm = (
        vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=pose_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
        )
        if pose_path
        else None
    )

    hand_path = find_asset(("hand_landmarker.task",), "WAYTUBER_HAND_MODEL")
    hand_lm = (
        vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=hand_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.38,
                min_hand_presence_confidence=0.38,
                min_tracking_confidence=0.38,
            )
        )
        if hand_path
        else None
    )

    sys.stderr.write(
        f"waytuber-face-tracker ready face={os.path.basename(face_path)} "
        f"pose={os.path.basename(pose_path) if pose_path else 'none'} "
        f"hand={os.path.basename(hand_path) if hand_path else 'none'}\n"
    )
    sys.stderr.flush()

    pool = ThreadPoolExecutor(max_workers=2)
    stdin = sys.stdin.buffer
    stdout = sys.stdout
    start_t = time.monotonic()
    last_ts = 0
    prev_t = start_t
    fps_ema = 30.0
    frame_idx = 0
    last_pose_res = None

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

            run_pose = pose_lm is not None and (frame_idx % 2 == 0 or last_pose_res is None)
            frame_idx += 1

            pose_fut = pool.submit(pose_lm.detect_for_video, mp_image, ts) if run_pose else None
            hand_fut = pool.submit(hand_lm.detect_for_video, mp_image, ts) if hand_lm is not None else None
            res = face_lm.detect_for_video(mp_image, ts)
            if pose_fut is not None:
                last_pose_res = pose_fut.result()
            pose_res = last_pose_res
            hand_res = hand_fut.result() if hand_fut is not None else None

            face_lms = res.face_landmarks[0] if res.face_landmarks else None
            face_span = 0.22
            if face_lms and len(face_lms) > 263:
                face_span = max(
                    0.06,
                    math.hypot(face_lms[33].x - face_lms[263].x, face_lms[33].y - face_lms[263].y) * 2.2,
                )

            body_obs, raw_hand_lms = extract_body_observation(pose_res, hand_res, face_span)

            if not res.face_blendshapes or not res.facial_transformation_matrixes:
                out = {
                    "detected": bool(body_obs["hands"] or body_obs["pose"] is not None),
                    "body": body_obs,
                }
                if debug_on:
                    out["debug"] = build_debug_payload(face_lms, pose_res, raw_hand_lms, 1.0, fps_ema)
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

            mouth_shown = compute_mouth_shown(face_lms, raw_hand_lms)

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
                    val = clamp01(v)
                    if mk in MOUTH_ARKIT_KEYS:
                        val *= mouth_shown
                if val > 0.002:
                    arkit[mk] = round(val, 4)

            tongue_side, tongue_up = estimate_tongue_direction(
                rgb, face_lms, arkit.get("tongueOut", 0.0)
            )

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
                "lip_gap_norm": round(float(lip_gap_norm), 4),
                "mouth_shown": round(float(mouth_shown), 3),
                "tongue_side": round(float(tongue_side), 4),
                "tongue_up": round(float(tongue_up), 4),
                "arkit": arkit,
                "body": body_obs,
            }
            if crops is not None:
                out["crops"] = crops
            if debug_on:
                out["debug"] = build_debug_payload(face_lms, pose_res, raw_hand_lms, mouth_shown, fps_ema)
            stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
            stdout.flush()
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
