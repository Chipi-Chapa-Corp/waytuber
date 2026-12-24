use crate::FrameBuffer;
use waytuber_core::{FaceTrackingSample, TrackingFrame};

pub fn draw_debug_overlay(
    fb: &mut FrameBuffer,
    webcam_rgb: Option<&(u32, u32, Vec<u8>)>,
    face: &FaceTrackingSample,
    tracking: &TrackingFrame,
) {
    let fw = fb.width as usize;
    let fh = fb.height as usize;
    if fw < 320 || fh < 200 {
        return;
    }

    let pad = (fw / 80).max(12);
    let pip_w = ((fw * 28) / 100).clamp(220, 384);
    let pip_h = (pip_w * 3) / 4;
    let hud_h = 84usize;
    let box_x = pad;
    let box_y = pad;
    let total_h = (pip_h + hud_h).min(fh.saturating_sub(pad * 2));

    fill_rect_alpha(fb, box_x, box_y, pip_w, total_h, [10, 14, 22, 215]);
    draw_rect_border(fb, box_x, box_y, pip_w, total_h, [80, 190, 255, 160]);

    if let Some((cw, ch, rgb)) = webcam_rgb {
        let cw = *cw as usize;
        let ch = *ch as usize;
        if cw > 0 && ch > 0 && rgb.len() >= cw * ch * 3 {
            for dy in 0..pip_h {
                let sy = (dy * ch) / pip_h;
                let dst_y = box_y + dy;
                if dst_y >= fh {
                    break;
                }
                for dx in 0..pip_w {
                    let sx = cw - 1 - ((dx * cw) / pip_w);
                    let s_idx = (sy * cw + sx) * 3;
                    let d_idx = (dst_y * fw + (box_x + dx)) * 4;
                    fb.rgba[d_idx] = ((rgb[s_idx] as u16 * 210) >> 8) as u8;
                    fb.rgba[d_idx + 1] = ((rgb[s_idx + 1] as u16 * 210) >> 8) as u8;
                    fb.rgba[d_idx + 2] = ((rgb[s_idx + 2] as u16 * 210) >> 8) as u8;
                    fb.rgba[d_idx + 3] = 255;
                }
            }
        }
    }

    let to_px = |nx: f32, ny: f32| -> (i32, i32) {
        let mx = (1.0 - nx).clamp(0.0, 1.0);
        let my = ny.clamp(0.0, 1.0);
        (
            box_x as i32 + (mx * (pip_w - 1) as f32) as i32,
            box_y as i32 + (my * (pip_h - 1) as f32) as i32,
        )
    };

    if let Some(dbg) = &face.debug {
        for &[x0, y0, x1, y1] in &dbg.pose_lines {
            let (ax, ay) = to_px(x0, y0);
            let (bx, by) = to_px(x1, y1);
            draw_line_clipped(fb, ax, ay, bx, by, box_x, box_y, pip_w, pip_h, [255, 92, 214, 240]);
        }
        for &[x0, y0, x1, y1] in &dbg.hand_lines {
            let (ax, ay) = to_px(x0, y0);
            let (bx, by) = to_px(x1, y1);
            draw_line_clipped(fb, ax, ay, bx, by, box_x, box_y, pip_w, pip_h, [255, 110, 230, 255]);
            draw_dot_clipped(fb, ax, ay, 2, box_x, box_y, pip_w, pip_h, [255, 220, 255, 255]);
            draw_dot_clipped(fb, bx, by, 2, box_x, box_y, pip_w, pip_h, [255, 220, 255, 255]);
        }
        for &[x, y] in &dbg.face_pts {
            let (px, py) = to_px(x, y);
            draw_dot_clipped(fb, px, py, 2, box_x, box_y, pip_w, pip_h, [56, 232, 255, 245]);
        }
        for &[x, y] in &dbg.eye_pts {
            let (px, py) = to_px(x, y);
            draw_dot_clipped(fb, px, py, 2, box_x, box_y, pip_w, pip_h, [77, 255, 136, 255]);
        }
        for &[x, y] in &dbg.lip_pts {
            let (px, py) = to_px(x, y);
            draw_dot_clipped(fb, px, py, 2, box_x, box_y, pip_w, pip_h, [255, 190, 59, 255]);
        }
    }

    let status_color = if face.detected {
        [77, 255, 136, 255]
    } else {
        [255, 90, 90, 255]
    };
    draw_dot_clipped(
        fb,
        (box_x + 12) as i32,
        (box_y + 12) as i32,
        4,
        box_x,
        box_y,
        pip_w,
        pip_h,
        status_color,
    );

    let hud_y = box_y + pip_h + 8;
    if hud_y + 68 >= fh {
        return;
    }

    let jaw = tracking
        .arkit
        .get("jawOpen")
        .copied()
        .unwrap_or(tracking.mouth_open);
    let smile = tracking
        .arkit
        .get("mouthSmileLeft")
        .copied()
        .zip(tracking.arkit.get("mouthSmileRight").copied())
        .map(|(l, r)| 0.5 * (l + r))
        .unwrap_or_else(|| tracking.expressions.get("happy").copied().unwrap_or(0.0));
    let brow = tracking
        .arkit
        .get("browInnerUp")
        .copied()
        .unwrap_or(0.0)
        .max(
            tracking
                .arkit
                .get("browDownLeft")
                .copied()
                .unwrap_or(0.0)
                .max(tracking.arkit.get("browDownRight").copied().unwrap_or(0.0)),
        );
    let mouth_shown = face.debug.as_ref().map(|d| d.mouth_shown).unwrap_or(1.0);
    let fps = face.debug.as_ref().map(|d| d.tracker_fps).unwrap_or(0.0);
    let hands = face.debug.as_ref().map(|d| d.hands_detected).unwrap_or(0);

    let bar_w = pip_w.saturating_sub(24);
    let bars: [([u8; 4], f32); 5] = [
        ([255, 190, 59, 255], jaw),
        ([77, 255, 136, 255], tracking.blink_left.max(tracking.blink_right)),
        ([56, 232, 255, 255], smile),
        ([180, 140, 255, 255], brow),
        (
            if mouth_shown < 0.7 {
                [255, 95, 95, 255]
            } else {
                [255, 110, 230, 255]
            },
            if hands > 0 {
                (hands as f32 * 0.5).min(1.0)
            } else {
                (fps / 30.0).clamp(0.0, 1.0)
            },
        ),
    ];

    for (i, (col, val)) in bars.iter().enumerate() {
        let y = hud_y + i * 13;
        fill_rect_alpha(fb, box_x + 12, y, bar_w, 7, [255, 255, 255, 34]);
        let fill = ((bar_w as f32) * val.clamp(0.0, 1.0)).round() as usize;
        if fill > 0 {
            fill_rect_alpha(fb, box_x + 12, y, fill, 7, *col);
        }
    }
}

fn blend_px(fb: &mut FrameBuffer, x: usize, y: usize, col: [u8; 4]) {
    let fw = fb.width as usize;
    let fh = fb.height as usize;
    if x >= fw || y >= fh {
        return;
    }
    let idx = (y * fw + x) * 4;
    let a = col[3] as u16;
    let inv = 255 - a;
    fb.rgba[idx] = ((fb.rgba[idx] as u16 * inv + col[0] as u16 * a) / 255) as u8;
    fb.rgba[idx + 1] = ((fb.rgba[idx + 1] as u16 * inv + col[1] as u16 * a) / 255) as u8;
    fb.rgba[idx + 2] = ((fb.rgba[idx + 2] as u16 * inv + col[2] as u16 * a) / 255) as u8;
    fb.rgba[idx + 3] = 255;
}

fn fill_rect_alpha(fb: &mut FrameBuffer, x: usize, y: usize, w: usize, h: usize, col: [u8; 4]) {
    let max_x = (x + w).min(fb.width as usize);
    let max_y = (y + h).min(fb.height as usize);
    for py in y..max_y {
        for px in x..max_x {
            blend_px(fb, px, py, col);
        }
    }
}

fn draw_rect_border(fb: &mut FrameBuffer, x: usize, y: usize, w: usize, h: usize, col: [u8; 4]) {
    if w < 2 || h < 2 {
        return;
    }
    for px in x..(x + w) {
        blend_px(fb, px, y, col);
        blend_px(fb, px, y + h - 1, col);
    }
    for py in y..(y + h) {
        blend_px(fb, x, py, col);
        blend_px(fb, x + w - 1, py, col);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_dot_clipped(
    fb: &mut FrameBuffer,
    cx: i32,
    cy: i32,
    r: i32,
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    col: [u8; 4],
) {
    let min_x = bx as i32;
    let min_y = by as i32;
    let max_x = (bx + bw) as i32;
    let max_y = (by + bh) as i32;
    let r2 = r * r;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                let px = cx + dx;
                let py = cy + dy;
                if px >= min_x && px < max_x && py >= min_y && py < max_y {
                    blend_px(fb, px as usize, py as usize, col);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_line_clipped(
    fb: &mut FrameBuffer,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    col: [u8; 4],
) {
    let min_x = bx as i32;
    let min_y = by as i32;
    let max_x = (bx + bw) as i32;
    let max_y = (by + bh) as i32;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut steps = 0;
    while steps < 2048 {
        if x0 >= min_x && x0 < max_x && y0 >= min_y && y0 < max_y {
            blend_px(fb, x0 as usize, y0 as usize, col);
            if x0 + 1 < max_x {
                blend_px(fb, (x0 + 1) as usize, y0 as usize, col);
            }
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
        steps += 1;
    }
}
