#!/usr/bin/env python3
import json
import math
import os
import struct
import sys

MORPHTARGETS = [
    "blinkL", "blinkR",
    "squintL", "squintR",
    "smileL", "smileR",
    "cheekL", "cheekR",
    "browInnerL", "browInnerR",
    "browOuterL", "browOuterR",
    "browDownL", "browDownR",
    "sneerL", "sneerR",
    "jaw",
    "pressL", "pressR",
    "puckerL", "puckerR",
    "funnelL", "funnelR",
    "stretchL", "stretchR",
    "frownL", "frownR",
    "dimpleL", "dimpleR",
    "upperUpL", "upperUpR",
    "lowerDownL", "lowerDownR",
    "rollL", "rollR",
    "rollUpL", "rollUpR",
    "shrugL", "shrugR",
    "chinL", "chinR",
    "shift",
    "puffL", "puffR",
    "close",
    "tongue",
    "tongueLift",
    "tongueFall",
    "tongueSide",
]

MORPH_IDX = {name: i for i, name in enumerate(MORPHTARGETS)}


def srgb(r, g, b, a=1.0):
    return (r ** 2.2, g ** 2.2, b ** 2.2, a)


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(edge0, edge1, x):
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a):
    l = math.sqrt(v_dot(a, a))
    if l < 1e-8:
        return (0.0, 1.0, 0.0)
    return (a[0] / l, a[1] / l, a[2] / l)


def ortho_frame(axis):
    w = v_norm(axis)
    ref = (0.0, 1.0, 0.0) if abs(w[1]) < 0.9 else (1.0, 0.0, 0.0)
    u = v_norm(v_cross(ref, w))
    v = v_cross(w, u)
    return u, v, w


class MeshBuilder:
    def __init__(self, with_morphs=False):
        self.positions = []
        self.normals = []
        self.colors = []
        self.joints = []
        self.weights = []
        self.indices = []
        self.with_morphs = with_morphs
        self.morph_deltas = [{} for _ in MORPHTARGETS] if with_morphs else None

    def add_vertex(self, pos, nrm, col, joint=0):
        idx = len(self.positions)
        self.positions.append((float(pos[0]), float(pos[1]), float(pos[2])))
        self.normals.append(v_norm(nrm))
        self.colors.append((float(col[0]), float(col[1]), float(col[2]), float(col[3])))
        self.joints.append((joint, 0, 0, 0))
        self.weights.append((1.0, 0.0, 0.0, 0.0))
        return idx

    def add_morph(self, vidx, name, delta):
        if not self.with_morphs:
            return
        dx, dy, dz = delta
        if dx * dx + dy * dy + dz * dz < 1e-12:
            return
        m = self.morph_deltas[MORPH_IDX[name]]
        if vidx in m:
            px, py, pz = m[vidx]
            m[vidx] = (px + dx, py + dy, pz + dz)
        else:
            m[vidx] = (float(dx), float(dy), float(dz))

    def add_tri(self, a, b, c):
        self.indices.extend((a, b, c))

    def add_quad(self, a, b, c, d):
        self.indices.extend((a, b, c, a, c, d))

    def add_box(self, center, half_size, color, joint=0, color_fn=None, morph_fn=None):
        cx, cy, cz = center
        hx, hy, hz = half_size
        faces = [
            ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
            ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
            ((1, 0, 0), [(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)]),
            ((-1, 0, 0), [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)]),
            ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)]),
            ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
        ]
        for nrm, corners in faces:
            vs = []
            for sx, sy, sz in corners:
                p = (cx + sx * hx, cy + sy * hy, cz + sz * hz)
                c = color_fn(p, nrm) if color_fn is not None else color
                vi = self.add_vertex(p, nrm, c, joint)
                if morph_fn is not None:
                    morph_fn(vi, p, nrm)
                vs.append(vi)
            self.add_quad(vs[0], vs[1], vs[2], vs[3])

    def add_tapered_box(self, y0, y1, half0, half1, z_off, color, joint=0, color_fn=None):
        hx0, hz0 = half0
        hx1, hz1 = half1
        pts = [
            (-hx0, y0, z_off - hz0), (hx0, y0, z_off - hz0), (hx0, y0, z_off + hz0), (-hx0, y0, z_off + hz0),
            (-hx1, y1, z_off - hz1), (hx1, y1, z_off - hz1), (hx1, y1, z_off + hz1), (-hx1, y1, z_off + hz1),
        ]
        quads = [
            (3, 2, 6, 7),  # front +Z
            (1, 0, 4, 5),  # back -Z
            (2, 1, 5, 6),  # +X
            (0, 3, 7, 4),  # -X
            (7, 6, 5, 4),  # top +Y
            (0, 1, 2, 3),  # bottom -Y
        ]
        for q in quads:
            p0, p1, p2, p3 = [pts[k] for k in q]
            n = v_norm(v_cross(v_sub(p1, p0), v_sub(p2, p0)))
            vs = []
            for p in (p0, p1, p2, p3):
                c = color_fn(p, n) if color_fn is not None else color
                vs.append(self.add_vertex(p, n, c, joint))
            self.add_quad(vs[0], vs[1], vs[2], vs[3])

    def add_prism(self, p0, p1, r0, r1, color, joint=0, sides=8, color_fn=None):
        axis = v_sub(p1, p0)
        length = math.sqrt(v_dot(axis, axis))
        if length < 1e-6:
            return
        u, v, w = ortho_frame(axis)
        ring0 = []
        ring1 = []
        for s in range(sides):
            a0 = 2.0 * math.pi * s / sides
            a1 = 2.0 * math.pi * (s + 1) / sides
            d0 = v_add(v_scale(u, math.cos(a0)), v_scale(v, math.sin(a0)))
            d1 = v_add(v_scale(u, math.cos(a1)), v_scale(v, math.sin(a1)))
            q0 = v_add(p0, v_scale(d0, r0))
            q1 = v_add(p0, v_scale(d1, r0))
            q2 = v_add(p1, v_scale(d1, r1))
            q3 = v_add(p1, v_scale(d0, r1))
            n = v_norm(v_cross(v_sub(q1, q0), v_sub(q3, q0)))
            vs = [self.add_vertex(p, n, color_fn(p, n) if color_fn else color, joint) for p in (q0, q1, q2, q3)]
            self.add_quad(vs[0], vs[1], vs[2], vs[3])
            ring0.append(q0)
            ring1.append(q3)

        # Flat endcaps
        n0 = v_scale(w, -1.0)
        c0 = self.add_vertex(p0, n0, color, joint)
        r0_idx = [self.add_vertex(p, n0, color, joint) for p in ring0]
        for s in range(sides):
            self.add_tri(c0, r0_idx[(s + 1) % sides], r0_idx[s])

        n1 = w
        c1 = self.add_vertex(p1, n1, color, joint)
        r1_idx = [self.add_vertex(p, n1, color, joint) for p in ring1]
        for s in range(sides):
            self.add_tri(c1, r1_idx[s], r1_idx[(s + 1) % sides])

    def add_sphere(self, center, radii, color, joint=0, rings=10, sectors=16, morph_fn=None):
        cx, cy, cz = center
        rx, ry, rz = radii
        grid = []
        for r in range(rings + 1):
            theta = math.pi * r / rings
            st = math.sin(theta)
            ct = math.cos(theta)
            row = []
            for s in range(sectors + 1):
                phi = 2.0 * math.pi * s / sectors
                nx, ny, nz = st * math.cos(phi), ct, st * math.sin(phi)
                p = (cx + rx * nx, cy + ry * ny, cz + rz * nz)
                n = v_norm((nx / max(rx, 1e-5), ny / max(ry, 1e-5), nz / max(rz, 1e-5)))
                vi = self.add_vertex(p, n, color, joint)
                if morph_fn is not None:
                    morph_fn(vi, p, n)
                row.append(vi)
            grid.append(row)
        for r in range(rings):
            for s in range(sectors):
                a, b, c, d = grid[r][s], grid[r + 1][s], grid[r + 1][s + 1], grid[r][s + 1]
                if r != 0:
                    self.add_tri(a, b, d)
                if r != rings - 1:
                    self.add_tri(d, b, c)

    def add_bar_strip(self, points, half_w, half_h, color, joint=0, color_fn=None, morph_fn=None):
        n_pts = len(points)
        cross = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        rings = []
        for i in range(n_pts):
            t = i / max(n_pts - 1, 1)
            p = points[i]
            tang = v_sub(points[1], points[0]) if i == 0 else (v_sub(points[-1], points[-2]) if i == n_pts - 1 else v_sub(points[i + 1], points[i - 1]))
            u, v, _ = ortho_frame(tang)
            hw = half_w[i] if isinstance(half_w, list) else half_w
            hh = half_h[i] if isinstance(half_h, list) else half_h
            ring = []
            for sx, sy in cross:
                vp = v_add(p, v_add(v_scale(u, sx * hw), v_scale(v, sy * hh)))
                vn = v_norm(v_add(v_scale(u, sx), v_scale(v, sy)))
                c = color_fn(vp, vn, t) if color_fn else color
                vi = self.add_vertex(vp, vn, c, joint)
                if morph_fn is not None:
                    morph_fn(vi, vp, vn, t)
                ring.append(vi)
            rings.append(ring)
        for i in range(n_pts - 1):
            for s in range(4):
                sn = (s + 1) % 4
                self.add_quad(rings[i][s], rings[i + 1][s], rings[i + 1][sn], rings[i][sn])
        # Caps
        self.add_quad(rings[0][3], rings[0][2], rings[0][1], rings[0][0])
        self.add_quad(rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3])


def build_skeleton():
    nodes = []
    human_bones = {}

    def add_bone(name, parent, translation):
        idx = len(nodes)
        nodes.append({
            "name": name,
            "parent": parent,
            "translation": [float(translation[0]), float(translation[1]), float(translation[2])],
            "children": [],
        })
        if parent is not None:
            nodes[parent]["children"].append(idx)
        human_bones[name] = idx
        return idx

    hips = add_bone("hips", None, (0.0, 0.96, 0.0))
    spine = add_bone("spine", hips, (0.0, 0.12, 0.0))
    chest = add_bone("chest", spine, (0.0, 0.16, 0.0))
    neck = add_bone("neck", chest, (0.0, 0.21, 0.0))
    head = add_bone("head", neck, (0.0, 0.08, 0.0))
    add_bone("leftEye", head, (0.036, 0.082, 0.084))
    add_bone("rightEye", head, (-0.036, 0.082, 0.084))

    for side_name, sign in (("left", 1.0), ("right", -1.0)):
        sh = add_bone(f"{side_name}Shoulder", chest, (0.055 * sign, 0.155, -0.015))
        ua = add_bone(f"{side_name}UpperArm", sh, (0.116 * sign, 0.0, 0.0))
        la = add_bone(f"{side_name}LowerArm", ua, (0.257 * sign, 0.0, 0.0))
        hand = add_bone(f"{side_name}Hand", la, (0.240 * sign, 0.0, 0.0))

        fingers = [
            ("Index", (0.085 * sign, 0.0, 0.030), (0.038, 0.028)),
            ("Middle", (0.090 * sign, 0.0, 0.010), (0.042, 0.030)),
            ("Ring", (0.086 * sign, 0.0, -0.011), (0.039, 0.028)),
            ("Little", (0.078 * sign, 0.0, -0.031), (0.031, 0.022)),
        ]
        for fname, base_t, (l1, l2) in fingers:
            p = add_bone(f"{side_name}{fname}Proximal", hand, base_t)
            m = add_bone(f"{side_name}{fname}Intermediate", p, (l1 * sign, 0.0, 0.0))
            add_bone(f"{side_name}{fname}Distal", m, (l2 * sign, 0.0, 0.0))

        td = v_norm((0.70 * sign, -0.25, 0.65))
        tm = add_bone(f"{side_name}ThumbMetacarpal", hand, (0.028 * sign, -0.012, 0.034))
        tp = add_bone(f"{side_name}ThumbProximal", tm, v_scale(td, 0.034))
        add_bone(f"{side_name}ThumbDistal", tp, v_scale(td, 0.030))

    world_pos = [(0.0, 0.0, 0.0)] * len(nodes)
    for i, node in enumerate(nodes):
        t = tuple(node["translation"])
        p = node["parent"]
        world_pos[i] = t if p is None else v_add(world_pos[p], t)

    return nodes, human_bones, world_pos


def build_body_mesh(human_bones, world_pos):
    mb = MeshBuilder(with_morphs=False)

    col_torso = srgb(0.42, 0.45, 0.50)
    col_waist = srgb(0.36, 0.39, 0.44)
    col_pelvis = srgb(0.32, 0.35, 0.40)
    col_neck = srgb(0.58, 0.61, 0.66)
    col_joint = srgb(0.26, 0.29, 0.34)
    col_arm = srgb(0.72, 0.74, 0.78)
    col_forearm = srgb(0.64, 0.67, 0.71)
    col_palm_back = srgb(0.74, 0.76, 0.80)
    col_palm_front = srgb(0.50, 0.53, 0.58)
    col_finger = srgb(0.76, 0.78, 0.82)
    col_finger_tip = srgb(0.58, 0.61, 0.66)

    hips_i = human_bones["hips"]
    mb.add_box((0.0, 0.895, -0.01), (0.115, 0.095, 0.068), col_pelvis, joint=hips_i)

    spine_i = human_bones["spine"]
    mb.add_tapered_box(1.00, 1.21, (0.105, 0.062), (0.125, 0.070), -0.01, col_waist, joint=spine_i)

    chest_i = human_bones["chest"]
    mb.add_tapered_box(1.22, 1.43, (0.128, 0.072), (0.155, 0.078), -0.012, col_torso, joint=chest_i)

    neck_i = human_bones["neck"]
    mb.add_prism((0.0, 1.435, -0.005), (0.0, 1.540, -0.005), 0.036, 0.034, col_neck, joint=neck_i, sides=8)

    for side_name, sign in (("left", 1.0), ("right", -1.0)):
        ua_i = human_bones[f"{side_name}UpperArm"]
        la_i = human_bones[f"{side_name}LowerArm"]
        ha_i = human_bones[f"{side_name}Hand"]
        sh_p = world_pos[ua_i]
        el_p = world_pos[la_i]
        wr_p = world_pos[ha_i]

        mb.add_box(sh_p, (0.040, 0.040, 0.040), col_joint, joint=ua_i)
        mb.add_prism(sh_p, el_p, 0.033, 0.028, col_arm, joint=ua_i, sides=8)

        mb.add_box(el_p, (0.031, 0.031, 0.031), col_joint, joint=la_i)
        mb.add_prism(el_p, wr_p, 0.028, 0.022, col_forearm, joint=la_i, sides=8)

        mb.add_box(wr_p, (0.018, 0.023, 0.026), col_joint, joint=ha_i)

        palm_center = v_add(wr_p, (0.044 * sign, 0.0, 0.0))
        def palm_color(p, n):
            if n[1] < -0.5:
                return col_palm_front
            return col_palm_back
        mb.add_box(palm_center, (0.042, 0.012, 0.038), col_palm_back, joint=ha_i, color_fn=palm_color)

        tip_lens = {"Index": 0.024, "Middle": 0.025, "Ring": 0.024, "Little": 0.020}
        finger_rads = {"Index": 0.0085, "Middle": 0.0088, "Ring": 0.0082, "Little": 0.0072}
        for fname in ("Index", "Middle", "Ring", "Little"):
            pi = human_bones[f"{side_name}{fname}Proximal"]
            mi = human_bones[f"{side_name}{fname}Intermediate"]
            di = human_bones[f"{side_name}{fname}Distal"]
            pp, mp, dp = world_pos[pi], world_pos[mi], world_pos[di]
            tip = v_add(dp, (tip_lens[fname] * sign, 0.0, 0.0))
            rad = finger_rads[fname]

            mb.add_box(pp, (rad, rad, rad), col_joint, joint=pi)
            mb.add_prism(pp, mp, rad, rad * 0.92, col_finger, joint=pi, sides=6)
            mb.add_box(mp, (rad * 0.92, rad * 0.92, rad * 0.92), col_joint, joint=mi)
            mb.add_prism(mp, dp, rad * 0.88, rad * 0.82, col_forearm, joint=mi, sides=6)
            mb.add_prism(dp, tip, rad * 0.82, rad * 0.72, col_finger_tip, joint=di, sides=6)

        td = v_norm((0.70 * sign, -0.25, 0.65))
        tmi = human_bones[f"{side_name}ThumbMetacarpal"]
        tpi = human_bones[f"{side_name}ThumbProximal"]
        tdi = human_bones[f"{side_name}ThumbDistal"]
        tmp, tpp, tdp = world_pos[tmi], world_pos[tpi], world_pos[tdi]
        ttip = v_add(tdp, v_scale(td, 0.026))

        mb.add_box(tmp, (0.011, 0.011, 0.011), col_joint, joint=tmi)
        mb.add_prism(tmp, tpp, 0.011, 0.010, col_finger, joint=tmi, sides=6)
        mb.add_box(tpp, (0.010, 0.010, 0.010), col_joint, joint=tpi)
        mb.add_prism(tpp, tdp, 0.010, 0.0092, col_forearm, joint=tpi, sides=6)
        mb.add_prism(tdp, ttip, 0.0092, 0.0082, col_finger_tip, joint=tdi, sides=6)

    return mb


def build_eyes_mesh(human_bones, world_pos):
    mb = MeshBuilder(with_morphs=False)
    col_sclera = srgb(0.92, 0.93, 0.95)
    col_iris = srgb(0.32, 0.38, 0.46)
    col_pupil = srgb(0.04, 0.05, 0.07)

    def add_front_disk(center, radius, z_off, color, joint, segs=20):
        cx, cy, cz = center
        ci = mb.add_vertex((cx, cy, cz + z_off), (0.0, 0.0, 1.0), color, joint)
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            px = cx + radius * math.cos(ang)
            py = cy + radius * math.sin(ang)
            dz = math.sqrt(max(0.0, z_off * z_off - radius * radius * 0.55))
            ring.append(mb.add_vertex((px, py, cz + dz), (math.cos(ang) * 0.2, math.sin(ang) * 0.2, 0.98), color, joint))
        for s in range(segs):
            mb.add_tri(ci, ring[s], ring[(s + 1) % segs])

    for side_name in ("left", "right"):
        ei = human_bones[f"{side_name}Eye"]
        ep = world_pos[ei]
        mb.add_sphere(ep, (0.0185, 0.0185, 0.0185), col_sclera, joint=ei, rings=12, sectors=18)
        add_front_disk(ep, 0.0092, 0.0192, col_iris, ei)
        add_front_disk(ep, 0.0048, 0.0196, col_pupil, ei)
    return mb


def build_face_mesh(human_bones, world_pos):
    mb = MeshBuilder(with_morphs=True)
    head_i = human_bones["head"]
    eye_l = world_pos[human_bones["leftEye"]]
    eye_r = world_pos[human_bones["rightEye"]]

    col_head = srgb(0.76, 0.78, 0.82)
    col_socket = srgb(0.14, 0.16, 0.20)
    col_cavity = srgb(0.12, 0.12, 0.15)
    col_nose = srgb(0.64, 0.67, 0.72)
    col_nostril = srgb(0.48, 0.51, 0.56)
    col_brow = srgb(0.18, 0.20, 0.25)
    col_lid = srgb(0.56, 0.59, 0.64)
    col_lash = srgb(0.14, 0.16, 0.20)
    col_cheek = srgb(0.66, 0.69, 0.74)
    col_lip = srgb(0.46, 0.49, 0.54)
    col_lip_low = srgb(0.40, 0.43, 0.48)
    col_teeth = srgb(0.92, 0.93, 0.95)
    col_chin = srgb(0.64, 0.67, 0.72)
    col_tongue = srgb(0.78, 0.36, 0.44)
    col_tongue_tip = srgb(0.62, 0.24, 0.32)

    # Plain head cube + eye/mouth backplates (zero decorative trims)
    mb.add_box((0.0, 1.615, 0.002), (0.086, 0.100, 0.078), col_head, joint=head_i)
    for ex, ey, _ in (eye_l, eye_r):
        mb.add_box((ex, ey, 0.080), (0.024, 0.021, 0.003), col_socket, joint=head_i)
    mb.add_box((0.0, 1.544, 0.080), (0.036, 0.018, 0.003), col_cavity, joint=head_i)

    # Nose wedge + movable nostril wings (sneerL/R)
    mb.add_prism((0.0, 1.618, 0.082), (0.0, 1.582, 0.106), 0.008, 0.012, col_nose, joint=head_i, sides=4)
    for sign, sneer_name in ((1.0, "sneerL"), (-1.0, "sneerR")):
        def make_sneer_fn(s, sn):
            def fn(vi, p, n):
                mb.add_morph(vi, sn, (0.005 * s, 0.012, 0.006))
            return fn
        mb.add_box((0.016 * sign, 1.578, 0.094), (0.008, 0.007, 0.009), col_nostril, joint=head_i, morph_fn=make_sneer_fn(sign, sneer_name))

    # 4. Crisp Geometric Eyelid Shutters (Upper + Lower curved plates, signed blinkL/R + squintL/R)
    for side_label, sign, eye_c in (("L", 1.0, eye_l), ("R", -1.0, eye_r)):
        blink_name = f"blink{side_label}"
        squint_name = f"squint{side_label}"
        ex, ey, ez = eye_c
        lid_r = 0.0212
        for is_upper in (True, False):
            n_u = 10
            n_v = 5
            rows = []
            for iv in range(n_v + 1):
                fv = iv / n_v
                elev = (1.08 * (1.0 - fv) + 0.68 * fv) if is_upper else (-1.04 * (1.0 - fv) - 0.64 * fv)
                row = []
                for iu in range(n_u + 1):
                    fu = iu / n_u
                    azim = -0.95 + 1.90 * fu
                    ce, se = math.cos(elev), math.sin(elev)
                    ca, sa = math.cos(azim), math.sin(azim)
                    nx, ny, nz = ce * sa, se, ce * ca
                    rad = lid_r + (0.0012 if fv > 0.8 else 0.0)
                    p = (ex + rad * nx, ey + rad * ny, ez + rad * nz)
                    c = col_lash if fv >= 0.80 else col_lid
                    vi = mb.add_vertex(p, (nx, ny, nz), c, head_i)

                    edge_w = fv ** 0.85
                    mid_w = max(0.32, math.cos(azim * 0.85))
                    w = edge_w * mid_w
                    bulge = math.sin(fv * math.pi * 0.75) * mid_w
                    if is_upper:
                        mb.add_morph(vi, blink_name, (0.0, -0.0235 * w, 0.0115 * bulge))
                        mb.add_morph(vi, squint_name, (0.0, -0.0055 * w, 0.0025 * bulge))
                    else:
                        mb.add_morph(vi, blink_name, (0.0, 0.0115 * w, 0.0065 * bulge))
                        mb.add_morph(vi, squint_name, (0.0, 0.0105 * w, 0.0040 * bulge))
                    row.append(vi)
                rows.append(row)
            for iv in range(n_v):
                for iu in range(n_u):
                    if is_upper:
                        mb.add_quad(rows[iv][iu], rows[iv + 1][iu], rows[iv + 1][iu + 1], rows[iv][iu + 1])
                    else:
                        mb.add_quad(rows[iv][iu], rows[iv][iu + 1], rows[iv + 1][iu + 1], rows[iv + 1][iu])

    # 5. Articulated Rectangular Eyebrow Bars (browInnerL/R, browOuterL/R, browDownL/R)
    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        n_seg = 9
        pts = [((0.010 + 0.052 * (i / (n_seg - 1))) * sign, 1.646, 0.090) for i in range(n_seg)]

        def make_brow_morph(sl, s):
            b_in, b_out, b_dn = f"browInner{sl}", f"browOuter{sl}", f"browDown{sl}"
            def fn(vi, vp, vn, t):
                w_in = (1.0 - t) ** 1.25
                w_out = t ** 1.15
                w_dn = 1.0 - 0.30 * t
                mb.add_morph(vi, b_in, (-0.003 * s * w_in, 0.018 * w_in, 0.002 * w_in))
                mb.add_morph(vi, b_out, (0.002 * s * w_out, 0.018 * w_out, 0.001 * w_out))
                mb.add_morph(vi, b_dn, (-0.005 * s * w_in, -0.015 * w_dn, 0.002))
            return fn

        mb.add_bar_strip(pts, 0.0045, 0.0045, col_brow, joint=head_i, morph_fn=make_brow_morph(side_label, sign))

    # 6. Geometric Cheek Piston Blocks on the sides of face (slate-blue, NO pink blush!)
    for side_label, sign in (("L", 1.0), ("R", -1.0)):
        def make_cheek_morph(sl, s):
            ck, pf, sm = f"cheek{sl}", f"puff{sl}", f"smile{sl}"
            def fn(vi, vp, vn):
                mb.add_morph(vi, ck, (0.003 * s, 0.012, 0.006))
                mb.add_morph(vi, pf, (0.022 * s, 0.0, 0.016))
                mb.add_morph(vi, sm, (0.004 * s, 0.006, 0.004))
            return fn
        mb.add_box((0.068 * sign, 1.572, 0.078), (0.016, 0.013, 0.008), col_cheek, joint=head_i, morph_fn=make_cheek_morph(side_label, sign))

    # 7. Crisp Upper & Lower Teeth Bars (aligned inside mouth behind lip bars)
    def upper_teeth_morph(vi, p, n):
        mb.add_morph(vi, "shift", (-0.018, 0.0, 0.0))

    def lower_teeth_morph(vi, p, n):
        mb.add_morph(vi, "jaw", (0.0, -0.026, -0.004))
        mb.add_morph(vi, "shift", (-0.018, 0.0, 0.0))

    mb.add_box((0.0, 1.547, 0.084), (0.018, 0.0032, 0.003), col_teeth, joint=head_i, morph_fn=upper_teeth_morph)
    mb.add_box((0.0, 1.539, 0.083), (0.017, 0.0032, 0.003), col_teeth, joint=head_i, morph_fn=lower_teeth_morph)

    # 8. Articulated Geometric Chin Block (moves with jaw + shift + chinL/R)
    def chin_morph(vi, p, n):
        w_l = smoothstep(-0.01, 0.015, p[0])
        w_r = smoothstep(0.01, -0.015, p[0])
        mb.add_morph(vi, "jaw", (0.0, -0.030, -0.006))
        mb.add_morph(vi, "shift", (-0.012, 0.0, 0.0))
        mb.add_morph(vi, "chinL", (0.0, 0.010 * w_l, 0.006 * w_l))
        mb.add_morph(vi, "chinR", (0.0, 0.010 * w_r, 0.006 * w_r))
    mb.add_box((0.0, 1.508, 0.072), (0.032, 0.011, 0.012), col_chin, joint=head_i, morph_fn=chin_morph)

    # 9. Articulated Geometric Upper & Lower Lip Bars (high-contrast studio amber, ALL mouth morphs!)
    mouth_half_w = 0.032
    mouth_y = 1.544
    mouth_z = 0.091
    n_lip = 19
    for is_upper in (True, False):
        pts = []
        for i in range(n_lip):
            s = -1.0 + 2.0 * (i / (n_lip - 1))
            x = mouth_half_w * s
            y = mouth_y + (0.0045 if is_upper else -0.0045)
            z = mouth_z - 0.004 * (s * s)
            pts.append((x, y, z))

        def make_lip_morph(upper):
            def fn(vi, vp, vn, t):
                s = -1.0 + 2.0 * t
                x = vp[0]
                center_w = max(0.0, 1.0 - s * s)
                corner_w = abs(s) ** 1.35
                w_l = smoothstep(-0.35, 0.45, s)
                w_r = smoothstep(0.35, -0.45, s)
                c_l = corner_w * smoothstep(0.0, 0.6, s)
                c_r = corner_w * smoothstep(0.0, -0.6, s)

                mb.add_morph(vi, "shift", (-0.018, 0.0, 0.0))

                if upper:
                    mb.add_morph(vi, "jaw", (0.0, -0.004 * corner_w, -0.002 * corner_w))
                    mb.add_morph(vi, "close", (0.0, -0.005 * (0.4 + 0.6 * center_w), 0.001))
                    for side, w, cw, sgn in (("L", w_l, c_l, 1.0), ("R", w_r, c_r, -1.0)):
                        mb.add_morph(vi, f"smile{side}", (0.012 * sgn * cw, 0.015 * cw + 0.003 * center_w * w, -0.004 * cw))
                        mb.add_morph(vi, f"frown{side}", (0.003 * sgn * cw, -0.015 * cw, -0.002 * cw))
                        mb.add_morph(vi, f"dimple{side}", (0.011 * sgn * cw, 0.002 * cw, -0.006 * cw))
                        mb.add_morph(vi, f"stretch{side}", (0.016 * sgn * cw, -0.003 * cw, -0.003 * cw))
                        mb.add_morph(vi, f"pucker{side}", (-0.42 * x * w, -0.001 * w, 0.018 * (0.4 + 0.6 * center_w) * w))
                        mb.add_morph(vi, f"funnel{side}", (-0.24 * x * w, 0.010 * (0.3 + 0.7 * center_w) * w, 0.016 * w))
                        mb.add_morph(vi, f"press{side}", (0.0, -0.004 * center_w * w, -0.004 * w))
                        mb.add_morph(vi, f"upperUp{side}", (0.0, 0.013 * (0.35 + 0.65 * center_w) * w, 0.004 * w))
                        mb.add_morph(vi, f"rollUp{side}", (0.0, -0.006 * center_w * w, -0.009 * center_w * w))
                        mb.add_morph(vi, f"shrug{side}", (0.0, 0.008 * center_w * w, 0.006 * center_w * w))
                else:
                    mb.add_morph(vi, "jaw", (0.0, -0.030 * (0.38 + 0.62 * center_w), -0.005 * (0.4 + 0.6 * center_w)))
                    mb.add_morph(vi, "close", (0.0, 0.018 * (0.35 + 0.65 * center_w), 0.002))
                    for side, w, cw, sgn in (("L", w_l, c_l, 1.0), ("R", w_r, c_r, -1.0)):
                        mb.add_morph(vi, f"smile{side}", (0.012 * sgn * cw, 0.015 * cw + 0.002 * center_w * w, -0.004 * cw))
                        mb.add_morph(vi, f"frown{side}", (0.003 * sgn * cw, -0.016 * cw, -0.002 * cw))
                        mb.add_morph(vi, f"dimple{side}", (0.011 * sgn * cw, 0.001 * cw, -0.006 * cw))
                        mb.add_morph(vi, f"stretch{side}", (0.016 * sgn * cw, -0.004 * cw, -0.003 * cw))
                        mb.add_morph(vi, f"pucker{side}", (-0.42 * x * w, 0.001 * w, 0.018 * (0.4 + 0.6 * center_w) * w))
                        mb.add_morph(vi, f"funnel{side}", (-0.24 * x * w, -0.011 * (0.3 + 0.7 * center_w) * w, 0.016 * w))
                        mb.add_morph(vi, f"press{side}", (0.0, 0.004 * center_w * w, -0.004 * w))
                        mb.add_morph(vi, f"lowerDown{side}", (0.0, -0.014 * (0.35 + 0.65 * center_w) * w, 0.004 * w))
                        mb.add_morph(vi, f"roll{side}", (0.0, 0.006 * center_w * w, -0.009 * center_w * w))
                        mb.add_morph(vi, f"chin{side}", (0.0, 0.011 * (0.3 + 0.7 * center_w) * w, 0.005 * w))
            return fn

        mb.add_bar_strip(pts, 0.0038, 0.0038, col_lip if is_upper else col_lip_low, joint=head_i, morph_fn=make_lip_morph(is_upper))

    # 10. Articulated 4-Way Geometric Tongue Blade (tucked behind mouth backplate at rest!)
    n_t = 10
    t_pts = [(0.0, 1.542, 0.050 + 0.025 * (i / (n_t - 1))) for i in range(n_t)]
    t_hw = [0.013 * (1.0 - 0.45 * ((i / (n_t - 1)) ** 1.8)) for i in range(n_t)]
    t_hh = [0.0045 * (1.0 - 0.35 * (i / (n_t - 1))) for i in range(n_t)]

    def tongue_color(vp, vn, t):
        if t > 0.75:
            return col_tongue_tip
        return col_tongue

    def tongue_morph(vi, vp, vn, t):
        mb.add_morph(vi, "tongue", (0.0, -0.004 * t, 0.016 + 0.044 * t))
        mb.add_morph(vi, "tongueSide", (0.028 * (t ** 1.35), 0.0, -0.004 * (t ** 1.5)))
        mb.add_morph(vi, "tongueLift", (0.0, 0.022 * (t ** 1.4), -0.005 * (t ** 1.8)))
        mb.add_morph(vi, "tongueFall", (0.0, -0.024 * (t ** 1.4), 0.006 * t))

    mb.add_bar_strip(t_pts, t_hw, t_hh, col_tongue, joint=head_i, color_fn=tongue_color, morph_fn=tongue_morph)

    return mb


def pack_glb(nodes, human_bones, world_pos, body_mb, eyes_mb, face_mb, out_path):
    bin_chunks = bytearray()
    buffer_views = []
    accessors = []

    def append_bytes(data, target=None):
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(data)
        bv = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        }
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        return bv_idx

    def add_accessor(bv_idx, comp_type, count, acc_type, min_v=None, max_v=None):
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": count,
            "type": acc_type,
        }
        if min_v is not None:
            acc["min"] = min_v
        if max_v is not None:
            acc["max"] = max_v
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def pack_vec3_list(vecs, target=34962, with_bounds=True):
        buf = bytearray(len(vecs) * 12)
        mn = [1e9, 1e9, 1e9]
        mx = [-1e9, -1e9, -1e9]
        for i, (x, y, z) in enumerate(vecs):
            struct.pack_into("<3f", buf, i * 12, x, y, z)
            if with_bounds:
                if x < mn[0]: mn[0] = x
                if y < mn[1]: mn[1] = y
                if z < mn[2]: mn[2] = z
                if x > mx[0]: mx[0] = x
                if y > mx[1]: mx[1] = y
                if z > mx[2]: mx[2] = z
        bv = append_bytes(buf, target=target)
        return add_accessor(bv, 5126, len(vecs), "VEC3", mn if with_bounds else None, mx if with_bounds else None)

    def pack_vec4_list(vecs, target=34962):
        buf = bytearray(len(vecs) * 16)
        for i, (x, y, z, w) in enumerate(vecs):
            struct.pack_into("<4f", buf, i * 16, x, y, z, w)
        bv = append_bytes(buf, target=target)
        return add_accessor(bv, 5126, len(vecs), "VEC4")

    def pack_u16x4_list(vecs, target=34962):
        buf = bytearray(len(vecs) * 8)
        for i, (a, b, c, d) in enumerate(vecs):
            struct.pack_into("<4H", buf, i * 8, a, b, c, d)
        bv = append_bytes(buf, target=target)
        return add_accessor(bv, 5123, len(vecs), "VEC4")

    def pack_indices(idxs):
        buf = bytearray(len(idxs) * 4)
        for i, v in enumerate(idxs):
            struct.pack_into("<I", buf, i * 4, v)
        bv = append_bytes(buf, target=34963)
        return add_accessor(bv, 5125, len(idxs), "SCALAR")

    def pack_sparse_morph(vcount, delta_map):
        keys = sorted(delta_map.keys())
        mn = [0.0, 0.0, 0.0]
        mx = [0.0, 0.0, 0.0]
        if not keys:
            acc = {
                "componentType": 5126,
                "count": vcount,
                "type": "VEC3",
                "min": mn,
                "max": mx,
            }
            idx = len(accessors)
            accessors.append(acc)
            return idx

        ibuf = bytearray(len(keys) * 4)
        vbuf = bytearray(len(keys) * 12)
        for j, vi in enumerate(keys):
            dx, dy, dz = delta_map[vi]
            struct.pack_into("<I", ibuf, j * 4, vi)
            struct.pack_into("<3f", vbuf, j * 12, dx, dy, dz)
            if dx < mn[0]: mn[0] = dx
            if dy < mn[1]: mn[1] = dy
            if dz < mn[2]: mn[2] = dz
            if dx > mx[0]: mx[0] = dx
            if dy > mx[1]: mx[1] = dy
            if dz > mx[2]: mx[2] = dz

        ibv = append_bytes(ibuf)
        vbv = append_bytes(vbuf)
        acc = {
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3",
            "min": mn,
            "max": mx,
            "sparse": {
                "count": len(keys),
                "indices": {"bufferView": ibv, "componentType": 5125},
                "values": {"bufferView": vbv},
            },
        }
        idx = len(accessors)
        accessors.append(acc)
        return idx

    ibm_buf = bytearray(len(nodes) * 64)
    for i, (wx, wy, wz) in enumerate(world_pos):
        mat = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            -wx, -wy, -wz, 1.0,
        ]
        struct.pack_into("<16f", ibm_buf, i * 64, *mat)
    ibm_bv = append_bytes(ibm_buf)
    ibm_acc = add_accessor(ibm_bv, 5126, len(nodes), "MAT4")

    def build_prim(mb, material_idx):
        prim = {
            "attributes": {
                "POSITION": pack_vec3_list(mb.positions),
                "NORMAL": pack_vec3_list(mb.normals, with_bounds=False),
                "COLOR_0": pack_vec4_list(mb.colors),
                "JOINTS_0": pack_u16x4_list(mb.joints),
                "WEIGHTS_0": pack_vec4_list(mb.weights),
            },
            "indices": pack_indices(mb.indices),
            "material": material_idx,
        }
        if mb.with_morphs:
            vcount = len(mb.positions)
            prim["targets"] = [
                {"POSITION": pack_sparse_morph(vcount, dmap)}
                for dmap in mb.morph_deltas
            ]
        return prim

    body_prim = build_prim(body_mb, 0)
    eyes_prim = build_prim(eyes_mb, 1)
    face_prim = build_prim(face_mb, 0)

    gltf_nodes = []
    for n in nodes:
        entry = {
            "name": n["name"],
            "translation": n["translation"],
        }
        if n["children"]:
            entry["children"] = n["children"]
        gltf_nodes.append(entry)

    body_node_idx = len(gltf_nodes)
    gltf_nodes.append({"name": "PrimitivesBody", "mesh": 0, "skin": 0})
    face_node_idx = len(gltf_nodes)
    gltf_nodes.append({"name": "PrimitivesFace", "mesh": 1, "skin": 0})

    def expr_binds(*pairs):
        return {
            "morphTargetBinds": [
                {"node": face_node_idx, "index": MORPH_IDX[name], "weight": w}
                for name, w in pairs
            ]
        }

    vrm_presets = {
        "happy": expr_binds(("smileL", 1.0), ("smileR", 1.0), ("cheekL", 0.7), ("cheekR", 0.7)),
        "angry": expr_binds(("browDownL", 1.2), ("browDownR", 1.2), ("frownL", 0.9), ("frownR", 0.9), ("sneerL", 0.7), ("sneerR", 0.7)),
        "sad": expr_binds(("browInnerL", 1.0), ("browInnerR", 1.0), ("frownL", 0.9), ("frownR", 0.9)),
        "relaxed": expr_binds(("blinkL", 0.45), ("blinkR", 0.45), ("smileL", 0.55), ("smileR", 0.55)),
        "surprised": expr_binds(("browInnerL", 1.0), ("browInnerR", 1.0), ("browOuterL", 1.0), ("browOuterR", 1.0), ("jaw", 0.85)),
        "aa": expr_binds(("jaw", 0.9)),
        "ih": expr_binds(("stretchL", 0.8), ("stretchR", 0.8), ("jaw", 0.3)),
        "ou": expr_binds(("funnelL", 0.9), ("funnelR", 0.9), ("puckerL", 0.5), ("puckerR", 0.5), ("jaw", 0.45)),
        "ee": expr_binds(("smileL", 0.65), ("smileR", 0.65), ("jaw", 0.4)),
        "oh": expr_binds(("funnelL", 0.8), ("funnelR", 0.8), ("jaw", 0.75)),
        "blinkLeft": expr_binds(("blinkL", 1.0)),
        "blinkRight": expr_binds(("blinkR", 1.0)),
    }

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "waytuber-primitives-vrm",
        },
        "extensionsUsed": ["VRMC_vrm"],
        "scene": 0,
        "scenes": [{"nodes": [human_bones["hips"], body_node_idx, face_node_idx]}],
        "nodes": gltf_nodes,
        "materials": [
            {
                "name": "StudioMatte",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.08,
                    "roughnessFactor": 0.62,
                },
                "doubleSided": True,
            },
            {
                "name": "StudioEyeMatte",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.45,
                },
            },
        ],
        "meshes": [
            {
                "name": "BodyAndEyes",
                "primitives": [body_prim, eyes_prim],
            },
            {
                "name": "FaceRig",
                "primitives": [face_prim],
                "weights": [0.0] * len(MORPHTARGETS),
                "extras": {"targetNames": MORPHTARGETS},
            },
        ],
        "skins": [
            {
                "name": "HumanoidRig",
                "joints": list(range(len(nodes))),
                "inverseBindMatrices": ibm_acc,
                "skeleton": human_bones["hips"],
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
        "extensions": {
            "VRMC_vrm": {
                "specVersion": "1.0",
                "meta": {
                    "name": "Primitives",
                    "version": "1.0",
                    "authors": ["Waytuber"],
                    "licenseUrl": "https://vrm.dev/licenses/1.0/",
                },
                "humanoid": {
                    "humanBones": {
                        name: {"node": idx} for name, idx in human_bones.items()
                    }
                },
                "expressions": {
                    "preset": vrm_presets,
                },
            }
        },
    }

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)
    gltf["buffers"][0]["byteLength"] = len(bin_chunks)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)

    print(
        f"Generated {out_path} ({total_len/1024:.1f} KiB) | "
        f"bones={len(human_bones)} morphs={len(MORPHTARGETS)} "
        f"body_verts={len(body_mb.positions)} eyes_verts={len(eyes_mb.positions)} face_verts={len(face_mb.positions)}"
    )


def main():
    out_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.expanduser("~/.local/share/waytuber/models/Primitives.vrm")
    )
    nodes, human_bones, world_pos = build_skeleton()
    body_mb = build_body_mesh(human_bones, world_pos)
    eyes_mb = build_eyes_mesh(human_bones, world_pos)
    face_mb = build_face_mesh(human_bones, world_pos)
    pack_glb(nodes, human_bones, world_pos, body_mb, eyes_mb, face_mb, out_path)


if __name__ == "__main__":
    main()
