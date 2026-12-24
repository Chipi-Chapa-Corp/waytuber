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

    let split_x = fw / 2;
    let right_w = fw - split_x;
    let src_x0 = fw.saturating_sub(right_w) / 2;

    // Shift the centered 3D avatar into the right half so the full webcam view
    // and the 3D avatar sit cleanly side-by-side without overlapping.
    for y in 0..fh {
        let row_base = y * fw * 4;
        for dx in (0..right_w).rev() {
            let src = row_base + (src_x0 + dx) * 4;
            let dst = row_base + (split_x + dx) * 4;
            fb.rgba[dst] = fb.rgba[src];
            fb.rgba[dst + 1] = fb.rgba[src + 1];
            fb.rgba[dst + 2] = fb.rgba[src + 2];
            fb.rgba[dst + 3] = fb.rgba[src + 3];
        }
    }

    // Left panel background
    fill_rect_solid(fb, 0, 0, split_x, fh, [14, 16, 22, 255]);
    fill_rect_solid(fb, split_x.saturating_sub(1), 0, 2, fh, [48, 54, 68, 255]);

    let pad = 18usize;
    let hud_h = 98usize;
    let max_cam_w = split_x.saturating_sub(pad * 2);
    let max_cam_h = fh.saturating_sub(pad * 3 + hud_h);
    let (src_w, src_h) = webcam_rgb
        .map(|(cw, ch, _)| ((*cw).max(1) as usize, (*ch).max(1) as usize))
        .unwrap_or((16, 9));

    let (cam_w, cam_h) = if max_cam_w * src_h <= max_cam_h * src_w {
        (max_cam_w, (max_cam_w * src_h) / src_w)
    } else {
        ((max_cam_h * src_w) / src_h, max_cam_h)
    };
    let cam_w = cam_w.max(64);
    let cam_h = cam_h.max(48);

    let total_block_h = cam_h + pad + hud_h;
    let box_x = (split_x.saturating_sub(cam_w)) / 2;
    let box_y = (fh.saturating_sub(total_block_h)) / 2;

    fill_rect_solid(fb, box_x, box_y, cam_w, cam_h, [20, 23, 30, 255]);

    if let Some((cw, ch, rgb)) = webcam_rgb {
        let cw = *cw as usize;
        let ch = *ch as usize;
        if cw > 0 && ch > 0 && rgb.len() >= cw * ch * 3 {
            for dy in 0..cam_h {
                let sy = (dy * ch) / cam_h;
                let dst_y = box_y + dy;
                if dst_y >= fh {
                    break;
                }
                for dx in 0..cam_w {
                    let sx = cw - 1 - ((dx * cw) / cam_w);
                    let s_idx = (sy * cw + sx) * 3;
                    let d_idx = (dst_y * fw + (box_x + dx)) * 4;
                    fb.rgba[d_idx] = rgb[s_idx];
                    fb.rgba[d_idx + 1] = rgb[s_idx + 1];
                    fb.rgba[d_idx + 2] = rgb[s_idx + 2];
                    fb.rgba[d_idx + 3] = 255;
                }
            }
        }
    }

    let border_col = if face.detected {
        [77, 255, 136, 210]
    } else {
        [255, 190, 59, 210]
    };
    draw_rect_border(fb, box_x, box_y, cam_w, cam_h, border_col);

    let to_px = |nx: f32, ny: f32| -> (i32, i32) {
        let mx = 1.0 - nx;
        (
            box_x as i32 + (mx * (cam_w - 1) as f32) as i32,
            box_y as i32 + (ny * (cam_h - 1) as f32) as i32,
        )
    };

    if let Some(dbg) = &face.debug {
        for &[x0, y0, x1, y1] in &dbg.pose_lines {
            let (ax, ay) = to_px(x0, y0);
            let (bx, by) = to_px(x1, y1);
            draw_line_clipped(fb, ax, ay, bx, by, box_x, box_y, cam_w, cam_h, [255, 92, 214, 245]);
        }
        for &[x0, y0, x1, y1] in &dbg.hand_lines {
            let (ax, ay) = to_px(x0, y0);
            let (bx, by) = to_px(x1, y1);
            draw_line_clipped(fb, ax, ay, bx, by, box_x, box_y, cam_w, cam_h, [255, 120, 235, 255]);
            draw_dot_clipped(fb, ax, ay, 3, box_x, box_y, cam_w, cam_h, [255, 235, 255, 255]);
            draw_dot_clipped(fb, bx, by, 3, box_x, box_y, cam_w, cam_h, [255, 235, 255, 255]);
        }
        for &[x, y] in &dbg.face_pts {
            let (px, py) = to_px(x, y);
            draw_dot_clipped(fb, px, py, 2, box_x, box_y, cam_w, cam_h, [56, 232, 255, 245]);
        }
        for &[x, y] in &dbg.eye_pts {
            let (px, py) = to_px(x, y);
            draw_dot_clipped(fb, px, py, 3, box_x, box_y, cam_w, cam_h, [77, 255, 136, 255]);
        }
        for &[x, y] in &dbg.lip_pts {
            let (px, py) = to_px(x, y);
            draw_dot_clipped(fb, px, py, 2, box_x, box_y, cam_w, cam_h, [255, 190, 59, 255]);
        }
    }

    let status_color = if face.detected {
        [77, 255, 136, 255]
    } else {
        [255, 90, 90, 255]
    };
    draw_dot_clipped(
        fb,
        (box_x + 14) as i32,
        (box_y + 14) as i32,
        5,
        box_x,
        box_y,
        cam_w,
        cam_h,
        status_color,
    );

    let hud_y = box_y + cam_h + pad;
    if hud_y + 84 >= fh {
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
        let y = hud_y + i * 16;
        fill_rect_alpha(fb, box_x, y, cam_w, 9, [255, 255, 255, 28]);
        let fill = ((cam_w as f32) * val.clamp(0.0, 1.0)).round() as usize;
        if fill > 0 {
            fill_rect_alpha(fb, box_x, y, fill, 9, *col);
        }
    }
}

fn fill_rect_solid(fb: &mut FrameBuffer, x: usize, y: usize, w: usize, h: usize, col: [u8; 4]) {
    let fw = fb.width as usize;
    let max_x = (x + w).min(fw);
    let max_y = (y + h).min(fb.height as usize);
    for py in y..max_y {
        let row = py * fw * 4;
        for px in x..max_x {
            let idx = row + px * 4;
            fb.rgba[idx] = col[0];
            fb.rgba[idx + 1] = col[1];
            fb.rgba[idx + 2] = col[2];
            fb.rgba[idx + 3] = col[3];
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
