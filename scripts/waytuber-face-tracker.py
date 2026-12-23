#!/usr/bin/env python3
import json
import math
import os
import struct
import sys
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


def find_model_path() -> str:
    candidates = [
        os.environ.get("WAYTUBER_FACE_MODEL", ""),
        "/usr/local/share/waytuber/face_landmarker.task",
        os.path.join(os.path.dirname(__file__), "..", "assets", "face_landmarker.task"),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"face_landmarker.task not found in {candidates}")


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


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


def main() -> None:
    model_path = find_model_path()
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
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

        res = landmarker.detect_for_video(mp_image, ts)
        if not res.face_blendshapes or not res.facial_transformation_matrixes:
            stdout.write('{"detected":false}\n')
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

        mouth_aa = remap(jaw, 0.04, 0.52)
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
        }
        stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
        stdout.flush()


if __name__ == "__main__":
    main()
