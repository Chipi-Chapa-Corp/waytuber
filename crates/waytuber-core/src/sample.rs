use crate::manifest::PngTuberManifest;
use anyhow::{Context, Result};
use image::{Rgba, RgbaImage};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub struct CreatedSamples {
    pub pngtuber_manifest: PathBuf,
    pub vrm_glb_path: PathBuf,
}

pub fn create_sample_models(target_dir: &Path) -> Result<CreatedSamples> {
    fs::create_dir_all(target_dir)
        .with_context(|| format!("creating sample directory {}", target_dir.display()))?;

    let png_dir = target_dir.join("sample-pngtuber");
    fs::create_dir_all(&png_dir)?;
    write_png_sprite(&png_dir.join("idle.png"), false, false, [112, 198, 255])?;
    write_png_sprite(&png_dir.join("blink.png"), true, false, [112, 198, 255])?;
    write_png_sprite(&png_dir.join("talk.png"), false, true, [112, 198, 255])?;
    write_png_sprite(&png_dir.join("talk_blink.png"), true, true, [112, 198, 255])?;
    write_png_sprite(&png_dir.join("happy.png"), true, true, [255, 190, 118])?;
    write_png_sprite(&png_dir.join("surprised.png"), false, true, [255, 128, 176])?;

    let mut expressions = BTreeMap::new();
    expressions.insert("happy".to_string(), PathBuf::from("happy.png"));
    expressions.insert("surprised".to_string(), PathBuf::from("surprised.png"));

    let manifest = PngTuberManifest {
        name: "Sample PNGTuber".to_string(),
        idle: PathBuf::from("idle.png"),
        blink: Some(PathBuf::from("blink.png")),
        talk: Some(PathBuf::from("talk.png")),
        talk_blink: Some(PathBuf::from("talk_blink.png")),
        expressions,
        bounce_strength: 22.0,
        scale: 0.85,
        offset_y: 0.0,
    };
    let manifest_path = png_dir.join("avatar.toml");
    fs::write(&manifest_path, toml::to_string_pretty(&manifest)?)?;

    let glb_path = target_dir.join("sample-avatar.vrm");
    write_sample_vrm_glb(&glb_path)?;

    Ok(CreatedSamples {
        pngtuber_manifest: manifest_path,
        vrm_glb_path: glb_path,
    })
}

fn write_png_sprite(path: &Path, blink: bool, talk: bool, accent: [u8; 3]) -> Result<()> {
    let size = 512u32;
    let mut img = RgbaImage::from_pixel(size, size, Rgba([0, 0, 0, 0]));
    let cx = size as f32 * 0.5;
    let cy = size as f32 * 0.5;

    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 - cx;
            let fy = y as f32 - cy;
            let dist_head = ((fx / 165.0).powi(2) + (fy / 175.0).powi(2)).sqrt();
            let dist_body = (((fx) / 140.0).powi(2) + ((fy - 205.0) / 110.0).powi(2)).sqrt();

            let mut pixel = Rgba([0, 0, 0, 0]);
            if dist_body < 1.0 {
                let shade = (1.0 - dist_body * 0.25).clamp(0.6, 1.0);
                pixel = Rgba([
                    (accent[0] as f32 * shade) as u8,
                    (accent[1] as f32 * shade) as u8,
                    (accent[2] as f32 * shade) as u8,
                    255,
                ]);
            }
            if dist_head < 1.0 {
                let rim = if dist_head > 0.93 { 0.72 } else { 1.0 };
                pixel = Rgba([
                    (250.0 * rim) as u8,
                    (230.0 * rim) as u8,
                    (218.0 * rim) as u8,
                    255,
                ]);
            }
            let dist_hair = ((fx / 182.0).powi(2) + ((fy + 62.0) / 138.0).powi(2)).sqrt();
            if dist_hair < 1.0 && fy < -18.0 {
                pixel = Rgba([accent[0] / 2, accent[1] / 2, (accent[2] / 2).saturating_add(45), 255]);
            }

            for ex in [-58.0f32, 58.0f32] {
                let dx = fx - ex;
                let dy = fy + 10.0;
                if blink {
                    if dx.abs() < 26.0 && (dy - (dx * dx * 0.008)).abs() < 5.0 {
                        pixel = Rgba([38, 34, 52, 255]);
                    }
                } else {
                    let eye = ((dx / 24.0).powi(2) + (dy / 30.0).powi(2)).sqrt();
                    if eye < 1.0 {
                        pixel = Rgba([34, 42, 68, 255]);
                    }
                    let shine = (((dx + 7.0) / 7.5).powi(2) + ((dy + 9.0) / 7.5).powi(2)).sqrt();
                    if shine < 1.0 {
                        pixel = Rgba([255, 255, 255, 255]);
                    }
                }
            }

            let mx = fx;
            let my = fy - 62.0;
            let mouth_r = if talk { 22.0 } else { 8.0 };
            let mouth = ((mx / 28.0).powi(2) + (my / mouth_r).powi(2)).sqrt();
            if mouth < 1.0 && (talk || my > -2.0) {
                pixel = Rgba([218, 92, 114, 255]);
            }

            img.put_pixel(x, y, pixel);
        }
    }

    img.save(path)
        .with_context(|| format!("saving sample sprite {}", path.display()))?;
    Ok(())
}

pub fn write_sample_vrm_glb(path: &Path) -> Result<()> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut morph_aa: Vec<[f32; 3]> = Vec::new();
    let mut morph_happy: Vec<[f32; 3]> = Vec::new();
    let mut morph_blink: Vec<[f32; 3]> = Vec::new();

    let rings = 20u32;
    let sectors = 28u32;
    let head_center_y = 1.48f32;
    let radius = 0.22f32;

    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * std::f32::consts::PI;
        for s in 0..=sectors {
            let u = s as f32 / sectors as f32;
            let theta = u * std::f32::consts::TAU;

            let nx = phi.sin() * theta.cos();
            let ny = phi.cos();
            let nz = phi.sin() * theta.sin();

            let px = nx * radius * 0.94;
            let py = head_center_y + ny * radius * 1.05;
            let pz = nz * radius;

            positions.push([px, py, pz]);
            normals.push([nx, ny, nz]);
            uvs.push([u, v]);

            let is_lower_front = ny < -0.15 && ny > -0.65 && nz > 0.55 && nx.abs() < 0.4;
            let d_aa = if is_lower_front {
                [0.0, -0.045, 0.025]
            } else {
                [0.0, 0.0, 0.0]
            };
            let is_cheek = ny < 0.05 && ny > -0.35 && nz > 0.45 && nx.abs() > 0.25 && nx.abs() < 0.72;
            let d_happy = if is_cheek {
                [nx.signum() * 0.015, 0.028, 0.018]
            } else {
                [0.0, 0.0, 0.0]
            };
            let is_eye_band = ny > 0.05 && ny < 0.32 && nz > 0.65 && nx.abs() > 0.14 && nx.abs() < 0.55;
            let d_blink = if is_eye_band {
                [0.0, -0.024, 0.01]
            } else {
                [0.0, 0.0, 0.0]
            };

            morph_aa.push(d_aa);
            morph_happy.push(d_happy);
            morph_blink.push(d_blink);
        }
    }

    let stride = sectors + 1;
    for r in 0..rings {
        for s in 0..sectors {
            let i0 = r * stride + s;
            let i1 = i0 + 1;
            let i2 = (r + 1) * stride + s;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    let mut min_pos = [f32::MAX; 3];
    let mut max_pos = [f32::MIN; 3];
    for p in &positions {
        for i in 0..3 {
            min_pos[i] = min_pos[i].min(p[i]);
            max_pos[i] = max_pos[i].max(p[i]);
        }
    }

    let mut bin: Vec<u8> = Vec::new();
    let push_vec3 = |buf: &mut Vec<u8>, data: &[[f32; 3]]| -> (usize, usize) {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let offset = buf.len();
        for v in data {
            for c in v {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        (offset, buf.len() - offset)
    };
    let push_vec2 = |buf: &mut Vec<u8>, data: &[[f32; 2]]| -> (usize, usize) {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let offset = buf.len();
        for v in data {
            for c in v {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        (offset, buf.len() - offset)
    };
    let push_u32 = |buf: &mut Vec<u8>, data: &[u32]| -> (usize, usize) {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let offset = buf.len();
        for v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        (offset, buf.len() - offset)
    };

    let mut tex_png = Vec::new();
    {
        let mut tex = RgbaImage::from_pixel(256, 256, Rgba([248, 222, 206, 255]));
        for y in 0..256u32 {
            for x in 0..256u32 {
                let u = x as f32 / 256.0;
                let v = y as f32 / 256.0;
                if v < 0.34 {
                    tex.put_pixel(x, y, Rgba([66, 84, 168, 255]));
                }
                for eye_u in [0.19f32, 0.31f32] {
                    let dx = (u - eye_u) / 0.032;
                    let dy = (v - 0.46) / 0.055;
                    if dx * dx + dy * dy < 1.0 {
                        tex.put_pixel(x, y, Rgba([38, 52, 98, 255]));
                    }
                    let sx = (u - (eye_u - 0.008)) / 0.01;
                    let sy = (v - 0.435) / 0.016;
                    if sx * sx + sy * sy < 1.0 {
                        tex.put_pixel(x, y, Rgba([255, 255, 255, 255]));
                    }
                }
                let mdx = (u - 0.25) / 0.036;
                let mdy = (v - 0.62) / 0.018;
                if mdx * mdx + mdy * mdy < 1.0 {
                    tex.put_pixel(x, y, Rgba([218, 92, 114, 255]));
                }
            }
        }
        let mut cur = std::io::Cursor::new(&mut tex_png);
        image::DynamicImage::ImageRgba8(tex).write_to(&mut cur, image::ImageFormat::Png)?;
    }

    let (pos_off, pos_len) = push_vec3(&mut bin, &positions);
    let (norm_off, norm_len) = push_vec3(&mut bin, &normals);
    let (uv_off, uv_len) = push_vec2(&mut bin, &uvs);
    let (idx_off, idx_len) = push_u32(&mut bin, &indices);
    let (aa_off, aa_len) = push_vec3(&mut bin, &morph_aa);
    let (happy_off, happy_len) = push_vec3(&mut bin, &morph_happy);
    let (blink_off, blink_len) = push_vec3(&mut bin, &morph_blink);
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let tex_off = bin.len();
    bin.extend_from_slice(&tex_png);
    let tex_len = tex_png.len();
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let vcount = positions.len();
    let gltf_json = json!({
        "asset": { "version": "2.0", "generator": "waytuber-sample-vrm" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "name": "Head", "mesh": 0 }
        ],
        "images": [
            { "bufferView": 7, "mimeType": "image/png" }
        ],
        "textures": [
            { "source": 0 }
        ],
        "materials": [
            {
                "name": "AvatarSkin",
                "pbrMetallicRoughness": {
                    "baseColorTexture": { "index": 0 },
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.65
                }
            }
        ],
        "meshes": [
            {
                "name": "HeadMesh",
                "primitives": [
                    {
                        "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                        "indices": 3,
                        "material": 0,
                        "targets": [
                            { "POSITION": 4 },
                            { "POSITION": 5 },
                            { "POSITION": 6 }
                        ]
                    }
                ],
                "weights": [0.0, 0.0, 0.0],
                "extras": { "targetNames": ["aa", "happy", "blink"] }
            }
        ],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len, "target": 34962 },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 },
            { "buffer": 0, "byteOffset": aa_off, "byteLength": aa_len, "target": 34962 },
            { "buffer": 0, "byteOffset": happy_off, "byteLength": happy_len, "target": 34962 },
            { "buffer": 0, "byteOffset": blink_off, "byteLength": blink_len, "target": 34962 },
            { "buffer": 0, "byteOffset": tex_off, "byteLength": tex_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": vcount, "type": "VEC3", "min": min_pos, "max": max_pos },
            { "bufferView": 1, "componentType": 5126, "count": vcount, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": vcount, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5125, "count": indices.len(), "type": "SCALAR" },
            { "bufferView": 4, "componentType": 5126, "count": vcount, "type": "VEC3", "min": [0.0, -0.05, 0.0], "max": [0.0, 0.0, 0.03] },
            { "bufferView": 5, "componentType": 5126, "count": vcount, "type": "VEC3", "min": [-0.02, 0.0, 0.0], "max": [0.02, 0.03, 0.02] },
            { "bufferView": 6, "componentType": 5126, "count": vcount, "type": "VEC3", "min": [0.0, -0.03, 0.0], "max": [0.0, 0.0, 0.02] }
        ],
        "extensionsUsed": ["VRMC_vrm"],
        "extensions": {
            "VRMC_vrm": {
                "specVersion": "1.0",
                "meta": {
                    "name": "Waytuber Sample 3D Avatar",
                    "version": "0.1.0",
                    "authors": ["waytuber"]
                },
                "humanoid": {
                    "humanBones": {
                        "head": { "node": 0 }
                    }
                },
                "expressions": {
                    "preset": {
                        "aa": { "morphTargetBinds": [{ "node": 0, "index": 0, "weight": 1.0 }] },
                        "happy": { "morphTargetBinds": [{ "node": 0, "index": 1, "weight": 1.0 }] },
                        "blink": { "morphTargetBinds": [{ "node": 0, "index": 2, "weight": 1.0 }] }
                    }
                }
            }
        }
    });

    let mut json_bytes = serde_json::to_vec(&gltf_json)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());

    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);

    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    fs::write(path, glb).with_context(|| format!("writing sample VRM {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_valid_sample_models() {
        let dir = std::env::temp_dir().join(format!("waytuber-sample-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let created = create_sample_models(&dir).unwrap();
        assert!(created.pngtuber_manifest.is_file());
        assert!(created.vrm_glb_path.is_file());
        let bytes = fs::read(&created.vrm_glb_path).unwrap();
        assert_eq!(&bytes[0..4], b"glTF");
        let _ = fs::remove_dir_all(&dir);
    }
}
