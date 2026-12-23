use crate::{AvatarBackend, FrameBuffer, RenderContext};
use anyhow::Result;
use waytuber_core::{
    ModelEntry, ModelKind, PoseOverride, TrackingFrame,
    manifest::{BUILTIN_NEON_FOX, BUILTIN_WAYTUBER_CHAN},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProceduralStyle {
    WaytuberChan,
    NeonFox,
}

pub struct ProceduralAvatar {
    style: ProceduralStyle,
}

impl ProceduralAvatar {
    pub fn new(style: ProceduralStyle) -> Self {
        Self { style }
    }
}

impl AvatarBackend for ProceduralAvatar {
    fn model_info(&self) -> ModelEntry {
        let expressions = vec![
            "neutral".into(),
            "happy".into(),
            "sad".into(),
            "angry".into(),
            "surprised".into(),
            "relaxed".into(),
            "wink".into(),
        ];
        match self.style {
            ProceduralStyle::WaytuberChan => ModelEntry {
                id: "waytuber-chan".into(),
                name: "Waytuber-chan (Built-in)".into(),
                kind: ModelKind::Builtin,
                source: BUILTIN_WAYTUBER_CHAN.into(),
                expressions,
                bones: vec!["head".into(), "neck".into(), "leftEye".into(), "rightEye".into()],
            },
            ProceduralStyle::NeonFox => ModelEntry {
                id: "neon-fox".into(),
                name: "Neon Fox (Built-in)".into(),
                kind: ModelKind::Builtin,
                source: BUILTIN_NEON_FOX.into(),
                expressions,
                bones: vec![
                    "head".into(),
                    "leftEar".into(),
                    "rightEar".into(),
                    "leftEye".into(),
                    "rightEye".into(),
                ],
            },
        }
    }

    fn backend_label(&self) -> String {
        "procedural-sdf-2d".to_string()
    }

    fn render(
        &mut self,
        ctx: &RenderContext,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
        out: &mut FrameBuffer,
    ) -> Result<()> {
        let w = ctx.width as usize;
        let h = ctx.height as usize;
        let wf = ctx.width as f32;
        let hf = ctx.height as f32;
        let scale = (hf.min(wf) * 0.44 * pose.zoom.clamp(0.35, 3.0)).max(32.0);
        let inv_scale = 1.0 / scale;

        let happy = tracking.expressions.get("happy").copied().unwrap_or(0.0);
        let sad = tracking.expressions.get("sad").copied().unwrap_or(0.0);
        let angry = tracking.expressions.get("angry").copied().unwrap_or(0.0);
        let surprised = tracking.expressions.get("surprised").copied().unwrap_or(0.0);
        let relaxed = tracking.expressions.get("relaxed").copied().unwrap_or(0.0);
        let wink = tracking.expressions.get("wink").copied().unwrap_or(0.0);

        let yaw = tracking.head_yaw + pose.yaw_deg.to_radians();
        let pitch = tracking.head_pitch + pose.pitch_deg.to_radians();
        let roll = tracking.head_roll + pose.roll_deg.to_radians();

        let cos_r = roll.cos();
        let sin_r = roll.sin();

        let talk_bounce = if tracking.talking {
            (ctx.time_sec * 16.0).sin().abs() * 0.045 * tracking.audio_level.clamp(0.2, 1.0)
        } else {
            0.0
        };
        let breath_y = tracking.breath * 0.025;
        let sway_x = tracking.body_sway * 0.035;

        let origin_x = wf * 0.5 + pose.offset_x * wf * 0.4 + sway_x * scale;
        let origin_y = hf * 0.52 - pose.offset_y * hf * 0.4 - (breath_y + talk_bounce) * scale;

        let gaze_x = (tracking.eye_gaze_x + pose.look_x).clamp(-1.0, 1.0);
        let gaze_y = (tracking.eye_gaze_y + pose.look_y).clamp(-1.0, 1.0);
        let parallax_x = (yaw * 0.28).clamp(-0.22, 0.22);
        let parallax_y = (pitch * 0.22).clamp(-0.18, 0.18);

        let blink_l = (tracking.blink_left + relaxed * 0.55).clamp(0.0, 1.0);
        let blink_r = (tracking.blink_right + relaxed * 0.55 + wink).clamp(0.0, 1.0);
        let mouth_open = (tracking.mouth_open + surprised * 0.65).clamp(0.0, 1.0);

        let bg = ctx.background;
        let is_transparent = bg.a == 0;
        let is_chroma = bg.r == 0 && bg.g == 255 && bg.b == 0 && bg.a == 255;

        let (hair_main, hair_dark, hoodie_col, iris_top, iris_bot, skin, blush_col, is_fox) =
            match self.style {
                ProceduralStyle::WaytuberChan => (
                    [62.0f32, 74.0, 148.0],
                    [38.0f32, 46.0, 96.0],
                    [
                        ctx.accent_rgb[0] as f32 * 0.65 + 40.0,
                        ctx.accent_rgb[1] as f32 * 0.65 + 40.0,
                        ctx.accent_rgb[2] as f32 * 0.65 + 40.0,
                    ],
                    [78.0f32, 178.0, 255.0],
                    [170.0f32, 118.0, 255.0],
                    [252.0f32, 229.0, 214.0],
                    [255.0f32, 142.0, 158.0],
                    false,
                ),
                ProceduralStyle::NeonFox => (
                    [34.0f32, 30.0, 56.0],
                    [18.0f32, 16.0, 34.0],
                    [44.0f32, 206.0, 235.0],
                    [255.0f32, 74.0, 180.0],
                    [72.0f32, 245.0, 255.0],
                    [246.0f32, 236.0, 248.0],
                    [255.0f32, 92.0, 198.0],
                    true,
                ),
            };

        let ear_twitch = (ctx.time_sec * 3.1).sin() * 0.04 + tracking.audio_level * 0.14;
        let aa = inv_scale * 1.4;

        for py in 0..h {
            let dy_screen = py as f32 - origin_y;
            let vy = py as f32 / hf;
            let row_start = py * w * 4;

            for px in 0..w {
                let dx_screen = px as f32 - origin_x;
                let ux = dx_screen * inv_scale;
                let uy = dy_screen * inv_scale;

                let mut col = if is_transparent {
                    [0.0f32, 0.0, 0.0, 0.0]
                } else if is_chroma {
                    [0.0, 255.0, 0.0, 255.0]
                } else {
                    let radial = (ux * ux + uy * uy).sqrt();
                    let halo = (1.0 - (radial / 1.45)).clamp(0.0, 1.0).powi(2) * 0.28;
                    let grad = 1.0 - vy * 0.25;
                    [
                        (bg.r as f32 * grad + hoodie_col[0] * halo).min(255.0),
                        (bg.g as f32 * grad + hoodie_col[1] * halo).min(255.0),
                        (bg.b as f32 * grad + hoodie_col[2] * halo).min(255.0),
                        bg.a as f32,
                    ]
                };

                if ux.abs() < 1.35 && uy > -1.35 && uy < 1.55 {
                    let hx = ux * cos_r + uy * sin_r;
                    let hy = -ux * sin_r + uy * cos_r;

                    let back_hair_d = sd_ellipse(hx, hy - 0.12, 0.78, 0.92);
                    if back_hair_d < aa {
                        let a = smoothstep(aa, -aa, back_hair_d);
                        let shade = (1.0 - (hy + 0.5).clamp(0.0, 1.4) * 0.18).clamp(0.65, 1.0);
                        blend(
                            &mut col,
                            [hair_dark[0] * shade, hair_dark[1] * shade, hair_dark[2] * shade],
                            a,
                        );
                    }

                    let torso_d = sd_ellipse(ux, uy - 1.15, 0.76, 0.62);
                    if torso_d < aa {
                        let a = smoothstep(aa, -aa, torso_d);
                        let stripe = if (ux.abs() - 0.16).abs() < 0.035 && uy > 0.66 {
                            1.22
                        } else {
                            1.0 - (uy - 0.6).clamp(0.0, 0.8) * 0.25
                        };
                        blend(
                            &mut col,
                            [
                                (hoodie_col[0] * stripe).min(255.0),
                                (hoodie_col[1] * stripe).min(255.0),
                                (hoodie_col[2] * stripe).min(255.0),
                            ],
                            a,
                        );
                    }

                    let neck_d = sd_rounded_box(ux, uy - 0.55, 0.15, 0.24, 0.08);
                    if neck_d < aa {
                        let a = smoothstep(aa, -aa, neck_d);
                        blend(&mut col, [skin[0] * 0.88, skin[1] * 0.85, skin[2] * 0.86], a);
                    }

                    if is_fox {
                        for side in [-1.0f32, 1.0f32] {
                            let ex = (hx - side * 0.44) * side;
                            let ey = hy + 0.66 - ear_twitch * side.max(0.0);
                            let ear_d = sd_triangle(
                                ex,
                                ey,
                                [-0.18, 0.28],
                                [0.24, 0.16],
                                [0.16, -0.34],
                            );
                            if ear_d < aa {
                                let a = smoothstep(aa, -aa, ear_d);
                                blend(&mut col, hair_main, a);
                            }
                            let inner_d = sd_triangle(
                                ex,
                                ey,
                                [-0.08, 0.20],
                                [0.16, 0.12],
                                [0.11, -0.22],
                            );
                            if inner_d < aa {
                                let a = smoothstep(aa, -aa, inner_d);
                                blend(&mut col, iris_top, a * 0.9);
                            }
                        }
                    }

                    let head_d = sd_ellipse(hx, hy + 0.02, 0.60, 0.64);
                    if head_d < aa {
                        let a = smoothstep(aa, -aa, head_d);
                        let rim = smoothstep(-0.08, 0.0, head_d);
                        let light = (1.0 - rim * 0.12 - (hy * 0.08)).clamp(0.84, 1.03);
                        blend(
                            &mut col,
                            [
                                (skin[0] * light).min(255.0),
                                (skin[1] * light).min(255.0),
                                (skin[2] * light).min(255.0),
                            ],
                            a,
                        );

                        let fx = hx - parallax_x;
                        let fy = hy - parallax_y;

                        let blush_strength = (0.28 + happy * 0.45 + surprised * 0.2).clamp(0.0, 0.85);
                        for side in [-1.0f32, 1.0f32] {
                            let bd = sd_ellipse(fx - side * 0.28, fy - 0.14, 0.13, 0.065);
                            if bd < 0.05 {
                                let ba = smoothstep(0.05, -0.06, bd) * blush_strength;
                                blend(&mut col, blush_col, ba * a);
                            }
                        }

                        for (side, blink) in [(-1.0f32, blink_l), (1.0f32, blink_r)] {
                            let ex = fx - side * 0.22;
                            let ey = fy + 0.02;

                            if happy > 0.55 || blink > 0.82 {
                                let curve = if happy > 0.55 {
                                    ey + 0.02 - ex * ex * 2.6
                                } else {
                                    ey - 0.01 + ex * ex * 1.4
                                };
                                if ex.abs() < 0.13 && curve.abs() < 0.024 {
                                    let ea = smoothstep(0.024, 0.008, curve.abs());
                                    blend(&mut col, [36.0, 32.0, 52.0], ea * a);
                                }
                            } else {
                                let open_h = (0.145 * (1.0 - blink * 0.85) * (1.0 + surprised * 0.18))
                                    .max(0.025);
                                let sclera_d = sd_ellipse(ex, ey, 0.125, open_h);
                                if sclera_d < aa {
                                    let sa = smoothstep(aa, -aa, sclera_d);
                                    blend(&mut col, [252.0, 252.0, 255.0], sa * a);

                                    let ix = ex - gaze_x * 0.045;
                                    let iy = ey - gaze_y * 0.035;
                                    let iris_r = 0.088 * (1.0 - surprised * 0.12);
                                    let iris_d = sd_ellipse(ix, iy, iris_r, iris_r * 1.08);
                                    if iris_d < aa {
                                        let ia = smoothstep(aa, -aa, iris_d) * sa;
                                        let t = ((iy / iris_r) * 0.5 + 0.5).clamp(0.0, 1.0);
                                        let iris = [
                                            iris_top[0] * (1.0 - t) + iris_bot[0] * t,
                                            iris_top[1] * (1.0 - t) + iris_bot[1] * t,
                                            iris_top[2] * (1.0 - t) + iris_bot[2] * t,
                                        ];
                                        blend(&mut col, iris, ia * a);

                                        let pupil_d = sd_ellipse(ix, iy, iris_r * 0.44, iris_r * 0.48);
                                        if pupil_d < aa {
                                            blend(
                                                &mut col,
                                                [24.0, 22.0, 42.0],
                                                smoothstep(aa, -aa, pupil_d) * ia * a,
                                            );
                                        }
                                        let hi1 = sd_ellipse(ix + 0.032, iy + 0.036, 0.026, 0.026);
                                        if hi1 < aa {
                                            blend(
                                                &mut col,
                                                [255.0, 255.0, 255.0],
                                                smoothstep(aa, -aa, hi1) * ia * a,
                                            );
                                        }
                                        let hi2 = sd_ellipse(ix - 0.026, iy - 0.032, 0.013, 0.013);
                                        if hi2 < aa {
                                            blend(
                                                &mut col,
                                                [255.0, 255.0, 255.0],
                                                smoothstep(aa, -aa, hi2) * 0.85 * ia * a,
                                            );
                                        }
                                    }
                                    let lash_y = ey + open_h * 0.82;
                                    if ex.abs() < 0.135 && lash_y.abs() < 0.024 {
                                        blend(
                                            &mut col,
                                            [30.0, 26.0, 48.0],
                                            smoothstep(0.024, 0.008, lash_y.abs()) * a,
                                        );
                                    }
                                }
                            }

                            let brow_tilt = (angry * 0.35 - sad * 0.32) * side;
                            let brow_lift = surprised * 0.055 - angry * 0.025 + happy * 0.02;
                            let by = fy + 0.21 + brow_lift + ex * brow_tilt;
                            if ex.abs() < 0.125 && by.abs() < 0.017 {
                                blend(
                                    &mut col,
                                    hair_dark,
                                    smoothstep(0.017, 0.006, by.abs()) * a,
                                );
                            }
                        }

                        let mx = fx;
                        let my = fy - 0.255;
                        let smile = (happy * 0.85 + relaxed * 0.35 - sad * 0.7 - angry * 0.55)
                            .clamp(-1.0, 1.0);
                        if mouth_open > 0.08 {
                            let mw = 0.095 + tracking.mouth_ee * 0.04 + happy * 0.03
                                - tracking.mouth_ou * 0.035;
                            let mh = 0.032 + mouth_open * 0.095;
                            let md = sd_ellipse(mx, my, mw, mh);
                            if md < aa {
                                let ma = smoothstep(aa, -aa, md) * a;
                                blend(&mut col, [148.0, 46.0, 68.0], ma);
                                let tongue_d = sd_ellipse(mx, my - mh * 0.45, mw * 0.72, mh * 0.55);
                                if tongue_d < aa {
                                    blend(
                                        &mut col,
                                        [238.0, 118.0, 136.0],
                                        smoothstep(aa, -aa, tongue_d) * ma,
                                    );
                                }
                            }
                        } else {
                            let curve_y = my + (mx * mx) * (3.2 * smile);
                            if mx.abs() < 0.105 && curve_y.abs() < 0.016 {
                                blend(
                                    &mut col,
                                    [156.0, 68.0, 82.0],
                                    smoothstep(0.016, 0.005, curve_y.abs()) * a,
                                );
                            }
                        }
                    }

                    let bang_wave = (hx * 11.0 + sway_x * 6.0).sin() * 0.045;
                    let hair_top_d = sd_ellipse(hx, hy + 0.18, 0.66, 0.62);
                    if hair_top_d < aa && hy < -0.18 + bang_wave + hx.abs() * 0.22 {
                        let a = smoothstep(aa, -aa, hair_top_d);
                        let highlight = (-((hy + 0.42) * 7.5).powi(2)).exp() * 0.22;
                        blend(
                            &mut col,
                            [
                                (hair_main[0] + 255.0 * highlight).min(255.0),
                                (hair_main[1] + 255.0 * highlight).min(255.0),
                                (hair_main[2] + 255.0 * highlight).min(255.0),
                            ],
                            a,
                        );
                    }

                    for side in [-1.0f32, 1.0f32] {
                        let lock_d = sd_ellipse(
                            hx - side * 0.58 - sway_x * 0.3,
                            hy - 0.14,
                            0.14,
                            0.52,
                        );
                        if lock_d < aa {
                            let a = smoothstep(aa, -aa, lock_d);
                            blend(&mut col, hair_main, a);
                        }
                    }

                    if happy > 0.4 {
                        let sp1 = sd_star(hx - 0.68, hy + 0.48, 0.075 * happy);
                        let sp2 = sd_star(hx + 0.72, hy + 0.32, 0.058 * happy);
                        let sp = sp1.min(sp2);
                        if sp < aa {
                            blend(&mut col, [255.0, 232.0, 128.0], smoothstep(aa, -aa, sp));
                        }
                    }
                }

                let idx = row_start + px * 4;
                out.rgba[idx] = col[0].clamp(0.0, 255.0) as u8;
                out.rgba[idx + 1] = col[1].clamp(0.0, 255.0) as u8;
                out.rgba[idx + 2] = col[2].clamp(0.0, 255.0) as u8;
                out.rgba[idx + 3] = col[3].clamp(0.0, 255.0) as u8;
            }
        }

        Ok(())
    }
}

#[inline]
fn blend(dst: &mut [f32; 4], src: [f32; 3], alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    dst[0] = dst[0] * inv + src[0] * a;
    dst[1] = dst[1] * inv + src[1] * a;
    dst[2] = dst[2] * inv + src[2] * a;
    dst[3] = (dst[3] + a * 255.0 * (1.0 - dst[3] / 255.0)).min(255.0);
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sd_ellipse(x: f32, y: f32, rx: f32, ry: f32) -> f32 {
    let nx = x / rx;
    let ny = y / ry;
    let len = (nx * nx + ny * ny).sqrt();
    (len - 1.0) * rx.min(ry)
}

#[inline]
fn sd_rounded_box(x: f32, y: f32, bx: f32, by: f32, r: f32) -> f32 {
    let qx = x.abs() - bx + r;
    let qy = y.abs() - by + r;
    (qx.max(0.0).hypot(qy.max(0.0))) + qx.max(qy).min(0.0) - r
}

#[inline]
fn sd_star(x: f32, y: f32, r: f32) -> f32 {
    let d1 = x.abs() * 0.25 + y.abs();
    let d2 = x.abs() + y.abs() * 0.25;
    d1.min(d2) - r
}

#[inline]
fn sd_triangle(px: f32, py: f32, p0: [f32; 2], p1: [f32; 2], p2: [f32; 2]) -> f32 {
    let e0 = [p1[0] - p0[0], p1[1] - p0[1]];
    let e1 = [p2[0] - p1[0], p2[1] - p1[1]];
    let e2 = [p0[0] - p2[0], p0[1] - p2[1]];
    let v0 = [px - p0[0], py - p0[1]];
    let v1 = [px - p1[0], py - p1[1]];
    let v2 = [px - p2[0], py - p2[1]];

    let clamp0 = ((v0[0] * e0[0] + v0[1] * e0[1]) / (e0[0] * e0[0] + e0[1] * e0[1])).clamp(0.0, 1.0);
    let clamp1 = ((v1[0] * e1[0] + v1[1] * e1[1]) / (e1[0] * e1[0] + e1[1] * e1[1])).clamp(0.0, 1.0);
    let clamp2 = ((v2[0] * e2[0] + v2[1] * e2[1]) / (e2[0] * e2[0] + e2[1] * e2[1])).clamp(0.0, 1.0);

    let pq0 = [v0[0] - e0[0] * clamp0, v0[1] - e0[1] * clamp0];
    let pq1 = [v1[0] - e1[0] * clamp1, v1[1] - e1[1] * clamp1];
    let pq2 = [v2[0] - e2[0] * clamp2, v2[1] - e2[1] * clamp2];

    let s = (e0[0] * e2[1] - e0[1] * e2[0]).signum();
    let d0 = (pq0[0] * pq0[0] + pq0[1] * pq0[1], s * (v0[0] * e0[1] - v0[1] * e0[0]));
    let d1 = (pq1[0] * pq1[0] + pq1[1] * pq1[1], s * (v1[0] * e1[1] - v1[1] * e1[0]));
    let d2 = (pq2[0] * pq2[0] + pq2[1] * pq2[1], s * (v2[0] * e2[1] - v2[1] * e2[0]));

    let min_dist = d0.0.min(d1.0).min(d2.0);
    let min_sign = d0.1.min(d1.1).min(d2.1);
    -min_dist.sqrt() * min_sign.signum()
}
