use crate::onnx_export::{OnnxCnnSpec, OnnxConvLayer, OnnxLinearLayer, export_cnn_onnx};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use waytuber_core::{
    FaceTrackingSample, TrainedModelSummary, TrainingEmoteProgress, TrainingState,
};

pub const EYE_H: usize = 32;
pub const EYE_W: usize = 48;
pub const MOUTH_SIDE: usize = 48;

pub struct EmoteSpec {
    pub id: &'static str,
    pub title: &'static str,
    pub instruction: &'static str,
    pub target: u32,
}

pub const EMOTES: [EmoteSpec; 7] = [
    EmoteSpec {
        id: "neutral",
        title: "Neutral face",
        instruction: "Look naturally at the screen with relaxed eyes and closed mouth",
        target: 36,
    },
    EmoteSpec {
        id: "blink",
        title: "Blink both eyes",
        instruction: "Close both eyes gently and blink slowly several times",
        target: 36,
    },
    EmoteSpec {
        id: "wink_left",
        title: "Wink left eye",
        instruction: "Hold your left eye closed while keeping your right eye open",
        target: 36,
    },
    EmoteSpec {
        id: "wink_right",
        title: "Wink right eye",
        instruction: "Hold your right eye closed while keeping your left eye open",
        target: 36,
    },
    EmoteSpec {
        id: "mouth_clean",
        title: "Open mouth & smile",
        instruction: "Open your mouth wide and smile — keep your tongue inside",
        target: 36,
    },
    EmoteSpec {
        id: "tongue",
        title: "Stick tongue out",
        instruction: "Stick your tongue out straight, then move it left and right",
        target: 44,
    },
    EmoteSpec {
        id: "expressions",
        title: "Brows & expressions",
        instruction: "Raise eyebrows wide, furrow them angry, and pucker your lips",
        target: 40,
    },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conv2d {
    pub in_c: usize,
    pub out_c: usize,
    pub stride: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Linear {
    pub in_f: usize,
    pub out_f: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactCnn {
    pub in_c: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub convs: Vec<Conv2d>,
    pub pool_kernel: usize,
    pub fc1: Linear,
    pub fc2: Linear,
    pub val_loss: f32,
    pub val_score: f32,
    pub samples: u32,
}

impl Conv2d {
    fn new(in_c: usize, out_c: usize, stride: usize, rng: &mut Rng) -> Self {
        let fan_in = (in_c * 9) as f32;
        let std = (2.0 / fan_in).sqrt();
        let weight = (0..out_c * in_c * 9)
            .map(|_| rng.normal() * std)
            .collect();
        Self {
            in_c,
            out_c,
            stride,
            weight,
            bias: vec![0.0; out_c],
        }
    }

    fn forward(&self, x: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let oh = (h + self.stride - 1) / self.stride;
        let ow = (w + self.stride - 1) / self.stride;
        let mut out = vec![0.0f32; self.out_c * oh * ow];
        let in_plane = h * w;
        let out_plane = oh * ow;
        for oc in 0..self.out_c {
            let b = self.bias[oc];
            let out_c_off = oc * out_plane;
            for oy in 0..oh {
                let iy0 = (oy * self.stride) as isize - 1;
                for ox in 0..ow {
                    let ix0 = (ox * self.stride) as isize - 1;
                    let mut sum = b;
                    for ic in 0..self.in_c {
                        let w_base = (oc * self.in_c + ic) * 9;
                        let x_base = ic * in_plane;
                        for ky in 0..3isize {
                            let iy = iy0 + ky;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row = x_base + (iy as usize) * w;
                            for kx in 0..3isize {
                                let ix = ix0 + kx;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                sum += x[row + ix as usize]
                                    * self.weight[w_base + (ky as usize) * 3 + kx as usize];
                            }
                        }
                    }
                    out[out_c_off + oy * ow + ox] = sum.max(0.0);
                }
            }
        }
        (out, oh, ow)
    }

    #[allow(clippy::too_many_arguments)]
    fn backward(
        &self,
        x: &[f32],
        h: usize,
        w: usize,
        y: &[f32],
        oh: usize,
        ow: usize,
        dy: &[f32],
        gw: &mut [f32],
        gb: &mut [f32],
    ) -> Vec<f32> {
        let mut dx = vec![0.0f32; x.len()];
        let in_plane = h * w;
        let out_plane = oh * ow;
        for oc in 0..self.out_c {
            let out_c_off = oc * out_plane;
            for oy in 0..oh {
                let iy0 = (oy * self.stride) as isize - 1;
                for ox in 0..ow {
                    let idx = out_c_off + oy * ow + ox;
                    if y[idx] <= 0.0 {
                        continue;
                    }
                    let g = dy[idx];
                    if g == 0.0 {
                        continue;
                    }
                    gb[oc] += g;
                    let ix0 = (ox * self.stride) as isize - 1;
                    for ic in 0..self.in_c {
                        let w_base = (oc * self.in_c + ic) * 9;
                        let x_base = ic * in_plane;
                        for ky in 0..3isize {
                            let iy = iy0 + ky;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row = x_base + (iy as usize) * w;
                            for kx in 0..3isize {
                                let ix = ix0 + kx;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                let xi = row + ix as usize;
                                let wi = w_base + (ky as usize) * 3 + kx as usize;
                                gw[wi] += g * x[xi];
                                dx[xi] += g * self.weight[wi];
                            }
                        }
                    }
                }
            }
        }
        dx
    }
}

impl Linear {
    fn new(in_f: usize, out_f: usize, rng: &mut Rng) -> Self {
        let std = (2.0 / in_f as f32).sqrt();
        let weight = (0..out_f * in_f).map(|_| rng.normal() * std).collect();
        Self {
            in_f,
            out_f,
            weight,
            bias: vec![0.0; out_f],
        }
    }

    fn forward(&self, x: &[f32], relu: bool) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_f];
        for o in 0..self.out_f {
            let mut sum = self.bias[o];
            let base = o * self.in_f;
            for i in 0..self.in_f {
                sum += self.weight[base + i] * x[i];
            }
            out[o] = if relu { sum.max(0.0) } else { sum };
        }
        out
    }

    fn backward(
        &self,
        x: &[f32],
        y: &[f32],
        dy: &[f32],
        relu: bool,
        gw: &mut [f32],
        gb: &mut [f32],
    ) -> Vec<f32> {
        let mut dx = vec![0.0f32; self.in_f];
        for o in 0..self.out_f {
            let g = if relu && y[o] <= 0.0 { 0.0 } else { dy[o] };
            if g == 0.0 {
                continue;
            }
            gb[o] += g;
            let base = o * self.in_f;
            for i in 0..self.in_f {
                gw[base + i] += g * x[i];
                dx[i] += g * self.weight[base + i];
            }
        }
        dx
    }
}

fn avg_pool2d(x: &[f32], c: usize, h: usize, w: usize, k: usize) -> (Vec<f32>, usize, usize) {
    let oh = h / k;
    let ow = w / k;
    let inv = 1.0 / (k * k) as f32;
    let mut out = vec![0.0f32; c * oh * ow];
    for ch in 0..c {
        let in_off = ch * h * w;
        let out_off = ch * oh * ow;
        for oy in 0..oh {
            for ox in 0..ow {
                let mut sum = 0.0;
                for ky in 0..k {
                    let row = in_off + (oy * k + ky) * w + ox * k;
                    for kx in 0..k {
                        sum += x[row + kx];
                    }
                }
                out[out_off + oy * ow + ox] = sum * inv;
            }
        }
    }
    (out, oh, ow)
}

fn avg_pool2d_backward(dy: &[f32], c: usize, h: usize, w: usize, k: usize) -> Vec<f32> {
    let oh = h / k;
    let ow = w / k;
    let inv = 1.0 / (k * k) as f32;
    let mut dx = vec![0.0f32; c * h * w];
    for ch in 0..c {
        let in_off = ch * h * w;
        let out_off = ch * oh * ow;
        for oy in 0..oh {
            for ox in 0..ow {
                let g = dy[out_off + oy * ow + ox] * inv;
                for ky in 0..k {
                    let row = in_off + (oy * k + ky) * w + ox * k;
                    for kx in 0..k {
                        dx[row + kx] += g;
                    }
                }
            }
        }
    }
    dx
}

impl CompactCnn {
    pub fn new_eye(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let convs = vec![
            Conv2d::new(1, 10, 2, &mut rng),
            Conv2d::new(10, 18, 2, &mut rng),
            Conv2d::new(18, 28, 2, &mut rng),
        ];
        // 32x48 -> 16x24 -> 8x12 -> 4x6 -> avgpool2 -> 2x3 -> 28*6 = 168
        let fc1 = Linear::new(28 * 2 * 3, 28, &mut rng);
        let fc2 = Linear::new(28, 1, &mut rng);
        Self {
            in_c: 1,
            in_h: EYE_H,
            in_w: EYE_W,
            convs,
            pool_kernel: 2,
            fc1,
            fc2,
            val_loss: 0.0,
            val_score: 0.0,
            samples: 0,
        }
    }

    pub fn new_tongue(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let convs = vec![
            Conv2d::new(3, 12, 2, &mut rng),
            Conv2d::new(12, 20, 2, &mut rng),
            Conv2d::new(20, 28, 2, &mut rng),
        ];
        // 48x48 -> 24x24 -> 12x12 -> 6x6 -> avgpool2 -> 3x3 -> 28*9 = 252
        let fc1 = Linear::new(28 * 3 * 3, 32, &mut rng);
        let fc2 = Linear::new(32, 2, &mut rng);
        Self {
            in_c: 3,
            in_h: MOUTH_SIDE,
            in_w: MOUTH_SIDE,
            convs,
            pool_kernel: 2,
            fc1,
            fc2,
            val_loss: 0.0,
            val_score: 0.0,
            samples: 0,
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut cur = x.to_vec();
        let mut h = self.in_h;
        let mut w = self.in_w;
        for c in &self.convs {
            let (next, nh, nw) = c.forward(&cur, h, w);
            cur = next;
            h = nh;
            w = nw;
        }
        let last_c = self.convs.last().map(|c| c.out_c).unwrap_or(self.in_c);
        let (pooled, _, _) = avg_pool2d(&cur, last_c, h, w, self.pool_kernel);
        let h1 = self.fc1.forward(&pooled, true);
        self.fc2.forward(&h1, false)
    }

    pub fn predict_eye_openness(&self, eye_gray: &[u8]) -> f32 {
        let x = normalize_patch_u8(eye_gray, 1);
        self.forward(&x)[0].clamp(0.0, 1.6)
    }

    pub fn predict_tongue(&self, mouth_rgb: &[u8]) -> (f32, f32) {
        let x = normalize_patch_rgb_chw(mouth_rgb, MOUTH_SIDE, MOUTH_SIDE);
        let raw = self.forward(&x);
        let out_prob = sigmoid(raw[0]);
        let side = raw[1].tanh();
        (out_prob, side)
    }

    pub fn export_onnx(&self, model_name: &str, input_name: &str, output_name: &str, path: &Path) -> Result<()> {
        let conv_specs: Vec<OnnxConvLayer<'_>> = self
            .convs
            .iter()
            .map(|c| OnnxConvLayer {
                in_c: c.in_c,
                out_c: c.out_c,
                kernel: 3,
                stride: c.stride,
                pad: 1,
                weight: &c.weight,
                bias: &c.bias,
            })
            .collect();
        let spec = OnnxCnnSpec {
            model_name,
            input_name,
            output_name,
            input_shape: [1, self.in_c as i64, self.in_h as i64, self.in_w as i64],
            output_shape: [1, self.fc2.out_f as i64],
            convs: &conv_specs,
            pool_kernel: self.pool_kernel,
            fc1: OnnxLinearLayer {
                in_f: self.fc1.in_f,
                out_f: self.fc1.out_f,
                weight: &self.fc1.weight,
                bias: &self.fc1.bias,
            },
            fc2: OnnxLinearLayer {
                in_f: self.fc2.in_f,
                out_f: self.fc2.out_f,
                weight: &self.fc2.weight,
                bias: &self.fc2.bias,
            },
        };
        export_cnn_onnx(&spec, path)
    }

    fn zero_grads(&self) -> CnnGrads {
        CnnGrads {
            conv_w: self.convs.iter().map(|c| vec![0.0; c.weight.len()]).collect(),
            conv_b: self.convs.iter().map(|c| vec![0.0; c.bias.len()]).collect(),
            fc1_w: vec![0.0; self.fc1.weight.len()],
            fc1_b: vec![0.0; self.fc1.bias.len()],
            fc2_w: vec![0.0; self.fc2.weight.len()],
            fc2_b: vec![0.0; self.fc2.bias.len()],
        }
    }

    fn accum_sample_grad(
        &self,
        x: &[f32],
        target: &[f32],
        is_tongue: bool,
        grads: &mut CnnGrads,
    ) -> f32 {
        let mut acts = Vec::with_capacity(self.convs.len() + 1);
        let mut shapes = Vec::with_capacity(self.convs.len() + 1);
        acts.push(x.to_vec());
        shapes.push((self.in_h, self.in_w));
        for c in &self.convs {
            let (h, w) = *shapes.last().unwrap();
            let (next, nh, nw) = c.forward(acts.last().unwrap(), h, w);
            acts.push(next);
            shapes.push((nh, nw));
        }
        let (lh, lw) = *shapes.last().unwrap();
        let last_c = self.convs.last().unwrap().out_c;
        let (pooled, _, _) = avg_pool2d(acts.last().unwrap(), last_c, lh, lw, self.pool_kernel);
        let h1 = self.fc1.forward(&pooled, true);
        let out = self.fc2.forward(&h1, false);

        let (loss, d_out) = if is_tongue {
            let p = sigmoid(out[0]);
            let y = target[0];
            let eps = 1e-6;
            let bce = -(y * (p + eps).ln() + (1.0 - y) * (1.0 - p + eps).ln());
            let side = out[1].tanh();
            let side_err = side - target[1];
            let side_loss = y * 0.5 * side_err * side_err;
            let d0 = p - y;
            let d1 = y * side_err * (1.0 - side * side);
            (bce + side_loss, vec![d0, d1])
        } else {
            let err = out[0] - target[0];
            let beta = 0.2f32;
            let abs_e = err.abs();
            let loss = if abs_e < beta {
                0.5 * err * err / beta
            } else {
                abs_e - 0.5 * beta
            };
            let d0 = if abs_e < beta {
                err / beta
            } else {
                err.signum()
            };
            (loss, vec![d0])
        };

        let d_h1 = self.fc2.backward(&h1, &out, &d_out, false, &mut grads.fc2_w, &mut grads.fc2_b);
        let d_pool = self.fc1.backward(&pooled, &h1, &d_h1, true, &mut grads.fc1_w, &mut grads.fc1_b);
        let mut d_cur = avg_pool2d_backward(&d_pool, last_c, lh, lw, self.pool_kernel);
        for i in (0..self.convs.len()).rev() {
            let (ih, iw) = shapes[i];
            let (oh, ow) = shapes[i + 1];
            d_cur = self.convs[i].backward(
                &acts[i],
                ih,
                iw,
                &acts[i + 1],
                oh,
                ow,
                &d_cur,
                &mut grads.conv_w[i],
                &mut grads.conv_b[i],
            );
        }
        loss
    }
}

struct CnnGrads {
    conv_w: Vec<Vec<f32>>,
    conv_b: Vec<Vec<f32>>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl CnnGrads {
    fn add_from(&mut self, other: &Self) {
        for (a, b) in self.conv_w.iter_mut().zip(&other.conv_w) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += *y;
            }
        }
        for (a, b) in self.conv_b.iter_mut().zip(&other.conv_b) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += *y;
            }
        }
        for (x, y) in self.fc1_w.iter_mut().zip(&other.fc1_w) {
            *x += *y;
        }
        for (x, y) in self.fc1_b.iter_mut().zip(&other.fc1_b) {
            *x += *y;
        }
        for (x, y) in self.fc2_w.iter_mut().zip(&other.fc2_w) {
            *x += *y;
        }
        for (x, y) in self.fc2_b.iter_mut().zip(&other.fc2_b) {
            *x += *y;
        }
    }
}

struct AdamW {
    step: u32,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamW {
    fn new(cnn: &CompactCnn) -> Self {
        let total = count_params(cnn);
        Self {
            step: 0,
            m: vec![0.0; total],
            v: vec![0.0; total],
        }
    }

    fn update(&mut self, cnn: &mut CompactCnn, grads: &CnnGrads, scale: f32, lr: f32, wd: f32) {
        self.step += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);

        let mut offset = 0usize;
        let apply = |params: &mut [f32],
                     g: &[f32],
                     decay: f32,
                     m: &mut [f32],
                     v: &mut [f32],
                     off: &mut usize| {
            for i in 0..params.len() {
                let idx = *off + i;
                let gi = (g[i] * scale).clamp(-5.0, 5.0);
                m[idx] = b1 * m[idx] + (1.0 - b1) * gi;
                v[idx] = b2 * v[idx] + (1.0 - b2) * gi * gi;
                let mh = m[idx] / bc1;
                let vh = v[idx] / bc2;
                params[i] -= lr * (mh / (vh.sqrt() + eps) + decay * params[i]);
            }
            *off += params.len();
        };

        for (i, c) in cnn.convs.iter_mut().enumerate() {
            apply(&mut c.weight, &grads.conv_w[i], wd, &mut self.m, &mut self.v, &mut offset);
            apply(&mut c.bias, &grads.conv_b[i], 0.0, &mut self.m, &mut self.v, &mut offset);
        }
        apply(&mut cnn.fc1.weight, &grads.fc1_w, wd, &mut self.m, &mut self.v, &mut offset);
        apply(&mut cnn.fc1.bias, &grads.fc1_b, 0.0, &mut self.m, &mut self.v, &mut offset);
        apply(&mut cnn.fc2.weight, &grads.fc2_w, wd, &mut self.m, &mut self.v, &mut offset);
        apply(&mut cnn.fc2.bias, &grads.fc2_b, 0.0, &mut self.m, &mut self.v, &mut offset);
    }
}

fn count_params(cnn: &CompactCnn) -> usize {
    let conv_n: usize = cnn
        .convs
        .iter()
        .map(|c| c.weight.len() + c.bias.len())
        .sum();
    conv_n + cnn.fc1.weight.len() + cnn.fc1.bias.len() + cnn.fc2.weight.len() + cnn.fc2.bias.len()
}

fn train_cnn<F>(
    cnn: &mut CompactCnn,
    samples: &[(Vec<f32>, Vec<f32>)],
    is_tongue: bool,
    epochs: u32,
    base_lr: f32,
    cancel: &AtomicBool,
    mut on_epoch: F,
) -> Result<(f32, f32)>
where
    F: FnMut(u32, u32, f32, f32),
{
    if samples.len() < 12 {
        return Err(anyhow!("not enough recorded samples ({}) to train", samples.len()));
    }
    let mut rng = Rng::new(if is_tongue { 0x7096_0E11 } else { 0xE7E5_0011 });
    let mut order: Vec<usize> = (0..samples.len()).collect();
    rng.shuffle(&mut order);

    let val_count = (samples.len() / 5).max(4).min(samples.len() - 8);
    let val_idx = &order[..val_count];
    let mut train_idx = order[val_count..].to_vec();

    let mut opt = AdamW::new(cnn);
    let batch_size = 24usize.min(train_idx.len()).max(4);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);

    let mut last_val_loss = 1.0f32;
    let mut last_val_score = 0.0f32;

    for ep in 1..=epochs {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("training cancelled"));
        }
        rng.shuffle(&mut train_idx);
        let t = (ep - 1) as f32 / epochs.max(1) as f32;
        let lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * t).cos()));

        let mut train_loss_sum = 0.0f32;
        let mut train_n = 0usize;

        for batch in train_idx.chunks(batch_size) {
            let aug_batch: Vec<(Vec<f32>, Vec<f32>)> = batch
                .iter()
                .map(|&idx| {
                    let (ref x, ref y) = samples[idx];
                    if is_tongue {
                        augment_mouth_chw(x, y, &mut rng)
                    } else {
                        (augment_eye_hw(x, &mut rng), y.clone())
                    }
                })
                .collect();

            let chunk_sz = (aug_batch.len() + threads - 1) / threads;
            let cnn_ref = &*cnn;
            let partials: Vec<(CnnGrads, f32)> = std::thread::scope(|s| {
                let mut handles = Vec::new();
                for slice in aug_batch.chunks(chunk_sz.max(1)) {
                    handles.push(s.spawn(move || {
                        let mut g = cnn_ref.zero_grads();
                        let mut l = 0.0f32;
                        for (ax, ay) in slice {
                            l += cnn_ref.accum_sample_grad(ax, ay, is_tongue, &mut g);
                        }
                        (g, l)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut total_g = cnn.zero_grads();
            for (g, l) in &partials {
                total_g.add_from(g);
                train_loss_sum += *l;
            }
            train_n += aug_batch.len();
            opt.update(cnn, &total_g, 1.0 / aug_batch.len() as f32, lr, 1e-3);
        }

        let mut val_loss_sum = 0.0f32;
        let mut metric_acc = 0.0f32;
        for &idx in val_idx {
            let (ref x, ref y) = samples[idx];
            let out = cnn.forward(x);
            if is_tongue {
                let p = sigmoid(out[0]);
                let eps = 1e-6;
                val_loss_sum += -(y[0] * (p + eps).ln() + (1.0 - y[0]) * (1.0 - p + eps).ln());
                let pred_pos = p >= 0.5;
                let true_pos = y[0] >= 0.5;
                if pred_pos == true_pos {
                    metric_acc += 1.0;
                }
            } else {
                let err = (out[0] - y[0]).abs();
                val_loss_sum += err;
                metric_acc += (1.0 - err).clamp(0.0, 1.0);
            }
        }
        last_val_loss = val_loss_sum / val_idx.len().max(1) as f32;
        last_val_score = (metric_acc / val_idx.len().max(1) as f32).clamp(0.0, 1.0);
        let avg_train_loss = train_loss_sum / train_n.max(1) as f32;
        on_epoch(ep, epochs, avg_train_loss, last_val_score);
    }

    cnn.val_loss = last_val_loss;
    cnn.val_score = last_val_score;
    cnn.samples = samples.len() as u32;
    Ok((last_val_loss, last_val_score))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordedSample {
    pub emote: String,
    pub left_eye: Vec<u8>,
    pub right_eye: Vec<u8>,
    pub mouth_rgb: Vec<u8>,
    pub blink_left_raw: f32,
    pub blink_right_raw: f32,
    pub jaw_open_raw: f32,
    pub arkit: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecordedDataset {
    pub samples: Vec<RecordedSample>,
}

impl RecordedDataset {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("dataset.json");
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("reading dataset {}", path.display()))?;
        serde_json::from_str(&raw).context("parsing dataset.json")
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        let path = dir.join("dataset.json");
        let tmp = dir.join("dataset.json.tmp");
        let raw = serde_json::to_string(self).context("serializing dataset")?;
        fs::write(&tmp, raw)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn count_for(&self, emote_id: &str) -> u32 {
        self.samples.iter().filter(|s| s.emote == emote_id).count() as u32
    }

    pub fn clear_emote(&mut self, emote_id: &str) {
        self.samples.retain(|s| s.emote != emote_id);
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PersonalModels {
    pub eyes: Option<CompactCnn>,
    pub tongue: Option<CompactCnn>,
    pub eyes_onnx: String,
    pub tongue_onnx: String,
}

impl PersonalModels {
    pub fn load(dir: &Path) -> Self {
        let eyes = fs::read_to_string(dir.join("eyes.wtm.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<CompactCnn>(&s).ok());
        let tongue = fs::read_to_string(dir.join("tongue.wtm.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<CompactCnn>(&s).ok());
        Self {
            eyes,
            tongue,
            eyes_onnx: dir.join("eyes.onnx").to_string_lossy().into_owned(),
            tongue_onnx: dir.join("tongue.onnx").to_string_lossy().into_owned(),
        }
    }

    pub fn has_any(&self) -> bool {
        self.eyes.is_some() || self.tongue.is_some()
    }

    pub fn summaries(&self) -> Vec<TrainedModelSummary> {
        let mut out = Vec::new();
        if let Some(ref e) = self.eyes {
            out.push(TrainedModelSummary {
                name: "eyes.onnx".to_string(),
                onnx_path: self.eyes_onnx.clone(),
                samples: e.samples,
                val_loss: e.val_loss,
                val_score: e.val_score,
                score_label: format!("{:.0}% fit (MAE {:.3})", e.val_score * 100.0, e.val_loss),
                active: true,
            });
        }
        if let Some(ref t) = self.tongue {
            out.push(TrainedModelSummary {
                name: "tongue.onnx".to_string(),
                onnx_path: self.tongue_onnx.clone(),
                samples: t.samples,
                val_loss: t.val_loss,
                val_score: t.val_score,
                score_label: format!("{:.0}% acc", t.val_score * 100.0),
                active: true,
            });
        }
        out
    }

    pub fn apply_to_sample(&self, rgb_frame: &(u32, u32, Vec<u8>), sample: &mut FaceTrackingSample) {
        if !sample.detected || !self.has_any() {
            return;
        }
        let Some(crops) = sample.crops else {
            return;
        };
        let (w, h, ref rgb) = *rgb_frame;
        if let Some(ref eye_net) = self.eyes {
            let left_patch = extract_eye_crop(rgb, w as usize, h as usize, crops.left_eye, crops.roll, false);
            let right_patch = extract_eye_crop(rgb, w as usize, h as usize, crops.right_eye, crops.roll, true);
            let open_l = eye_net.predict_eye_openness(&left_patch);
            let open_r = eye_net.predict_eye_openness(&right_patch);
            let blink_l = ((0.90 - open_l) / 0.82).clamp(0.0, 1.0);
            let blink_r = ((0.90 - open_r) / 0.82).clamp(0.0, 1.0);
            let wide_l = ((open_l - 1.08) / 0.38).clamp(0.0, 1.0);
            let wide_r = ((open_r - 1.08) / 0.38).clamp(0.0, 1.0);
            sample.blink_left = blink_l;
            sample.blink_right = blink_r;
            sample.arkit.insert("eyeBlinkLeft".into(), blink_l);
            sample.arkit.insert("eyeBlinkRight".into(), blink_r);
            if wide_l > 0.02 {
                sample.arkit.insert("eyeWideLeft".into(), wide_l);
            }
            if wide_r > 0.02 {
                sample.arkit.insert("eyeWideRight".into(), wide_r);
            }
        }
        if let Some(ref tongue_net) = self.tongue {
            let mouth_patch = extract_mouth_crop(rgb, w as usize, h as usize, crops.mouth, crops.roll);
            let (prob, _side) = tongue_net.predict_tongue(&mouth_patch);
            let out_val = ((prob - 0.35) / 0.55).clamp(0.0, 1.0);
            sample.arkit.insert("tongueOut".into(), out_val);
        }
    }
}

pub fn train_from_dataset<F>(
    dataset: &RecordedDataset,
    out_dir: &Path,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<PersonalModels>
where
    F: FnMut(&str, u32, u32, f32, f32, f32),
{
    fs::create_dir_all(out_dir)?;

    let mut eye_samples: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    let mut tongue_samples: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

    for s in &dataset.samples {
        if s.left_eye.len() == EYE_W * EYE_H && s.right_eye.len() == EYE_W * EYE_H {
            let (tl, tr) = match s.emote.as_str() {
                "neutral" => (1.0f32, 1.0f32),
                "blink" => {
                    let closed = if s.blink_left_raw.max(s.blink_right_raw) > 0.35 {
                        0.0
                    } else {
                        (1.0 - s.blink_left_raw.max(s.blink_right_raw) * 1.6).clamp(0.0, 0.45)
                    };
                    (closed, closed)
                }
                "wink_left" => (0.0, 1.0),
                "wink_right" => (1.0, 0.0),
                "expressions" => {
                    let wide = s
                        .arkit
                        .get("browInnerUp")
                        .copied()
                        .unwrap_or(0.0)
                        .max(s.arkit.get("eyeWideLeft").copied().unwrap_or(0.0));
                    let v = (1.0 + wide * 0.42).clamp(0.85, 1.45);
                    (v, v)
                }
                _ => (
                    (1.0 - s.blink_left_raw).clamp(0.15, 1.15),
                    (1.0 - s.blink_right_raw).clamp(0.15, 1.15),
                ),
            };
            eye_samples.push((normalize_patch_u8(&s.left_eye, 1), vec![tl]));
            eye_samples.push((normalize_patch_u8(&s.right_eye, 1), vec![tr]));
        }

        if s.mouth_rgb.len() == MOUTH_SIDE * MOUTH_SIDE * 3 {
            let target = match s.emote.as_str() {
                "tongue" => Some(vec![1.0f32, 0.0f32]),
                "neutral" | "mouth_clean" | "expressions" => Some(vec![0.0f32, 0.0f32]),
                _ => None,
            };
            if let Some(t) = target {
                tongue_samples.push((
                    normalize_patch_rgb_chw(&s.mouth_rgb, MOUTH_SIDE, MOUTH_SIDE),
                    t,
                ));
            }
        }
    }

    let eye_epochs = 28u32;
    let tongue_epochs = 28u32;

    let mut eye_net = CompactCnn::new_eye(0x5191_0001);
    train_cnn(
        &mut eye_net,
        &eye_samples,
        false,
        eye_epochs,
        3.5e-3,
        cancel,
        |ep, tot, loss, score| {
            let overall = 0.5 * (ep as f32 / tot.max(1) as f32);
            on_progress("Training eyes.onnx", ep, tot, overall, loss, score);
        },
    )?;

    let eyes_onnx_path = out_dir.join("eyes.onnx");
    eye_net.export_onnx("waytuber_eyes", "eye", "open", &eyes_onnx_path)?;
    fs::write(
        out_dir.join("eyes.wtm.json"),
        serde_json::to_string(&eye_net)?,
    )?;

    let mut tongue_net = CompactCnn::new_tongue(0x5191_0002);
    train_cnn(
        &mut tongue_net,
        &tongue_samples,
        true,
        tongue_epochs,
        3.0e-3,
        cancel,
        |ep, tot, loss, score| {
            let overall = 0.5 + 0.5 * (ep as f32 / tot.max(1) as f32);
            on_progress("Training tongue.onnx", ep, tot, overall, loss, score);
        },
    )?;

    let tongue_onnx_path = out_dir.join("tongue.onnx");
    tongue_net.export_onnx("waytuber_tongue", "mouth", "tongue", &tongue_onnx_path)?;
    fs::write(
        out_dir.join("tongue.wtm.json"),
        serde_json::to_string(&tongue_net)?,
    )?;

    Ok(PersonalModels {
        eyes: Some(eye_net),
        tongue: Some(tongue_net),
        eyes_onnx: eyes_onnx_path.to_string_lossy().into_owned(),
        tongue_onnx: tongue_onnx_path.to_string_lossy().into_owned(),
    })
}

pub fn extract_eye_crop(
    rgb: &[u8],
    w: usize,
    h: usize,
    box_norm: [f32; 4],
    roll: f32,
    flip_x: bool,
) -> Vec<u8> {
    let cx = box_norm[0] * w as f32;
    let cy = box_norm[1] * h as f32;
    let bw = (box_norm[2] * w as f32).max(16.0);
    let bh = (box_norm[3] * h as f32).max(12.0);
    let cos_r = roll.cos();
    let sin_r = roll.sin();
    let mut out = vec![0u8; EYE_H * EYE_W];
    for oy in 0..EYE_H {
        let ny = (oy as f32 + 0.5) / EYE_H as f32 - 0.5;
        for ox in 0..EYE_W {
            let mut nx = (ox as f32 + 0.5) / EYE_W as f32 - 0.5;
            if flip_x {
                nx = -nx;
            }
            let lx = nx * bw;
            let ly = ny * bh;
            let sx = cx + lx * cos_r - ly * sin_r;
            let sy = cy + lx * sin_r + ly * cos_r;
            let [r, g, b] = sample_rgb_bilinear(rgb, w, h, sx, sy);
            let luma = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 255.0) as u8;
            out[oy * EYE_W + ox] = luma;
        }
    }
    out
}

pub fn extract_mouth_crop(
    rgb: &[u8],
    w: usize,
    h: usize,
    box_norm: [f32; 4],
    roll: f32,
) -> Vec<u8> {
    let cx = box_norm[0] * w as f32;
    let cy = box_norm[1] * h as f32;
    let side = (box_norm[2] * w as f32).max(box_norm[3] * h as f32).max(24.0);
    let cos_r = roll.cos();
    let sin_r = roll.sin();
    let mut out = vec![0u8; MOUTH_SIDE * MOUTH_SIDE * 3];
    for oy in 0..MOUTH_SIDE {
        let ny = (oy as f32 + 0.5) / MOUTH_SIDE as f32 - 0.5;
        for ox in 0..MOUTH_SIDE {
            let nx = (ox as f32 + 0.5) / MOUTH_SIDE as f32 - 0.5;
            let lx = nx * side;
            let ly = ny * side;
            let sx = cx + lx * cos_r - ly * sin_r;
            let sy = cy + lx * sin_r + ly * cos_r;
            let [r, g, b] = sample_rgb_bilinear(rgb, w, h, sx, sy);
            let idx = (oy * MOUTH_SIDE + ox) * 3;
            out[idx] = r.clamp(0.0, 255.0) as u8;
            out[idx + 1] = g.clamp(0.0, 255.0) as u8;
            out[idx + 2] = b.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn sample_rgb_bilinear(rgb: &[u8], w: usize, h: usize, sx: f32, sy: f32) -> [f32; 3] {
    if w == 0 || h == 0 || rgb.len() < w * h * 3 {
        return [0.0; 3];
    }
    let x = sx.clamp(0.0, (w - 1) as f32);
    let y = sy.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let p00 = (y0 * w + x0) * 3;
    let p10 = (y0 * w + x1) * 3;
    let p01 = (y1 * w + x0) * 3;
    let p11 = (y1 * w + x1) * 3;

    let mut res = [0.0f32; 3];
    for c in 0..3 {
        let top = rgb[p00 + c] as f32 * (1.0 - fx) + rgb[p10 + c] as f32 * fx;
        let bot = rgb[p01 + c] as f32 * (1.0 - fx) + rgb[p11 + c] as f32 * fx;
        res[c] = top * (1.0 - fy) + bot * fy;
    }
    res
}

fn normalize_patch_u8(data: &[u8], _channels: usize) -> Vec<f32> {
    let n = data.len().max(1) as f32;
    let mean = data.iter().map(|&v| v as f32).sum::<f32>() / n;
    let var = data
        .iter()
        .map(|&v| {
            let d = v as f32 - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    let std = var.sqrt() + 4.0;
    data.iter().map(|&v| (v as f32 - mean) / std).collect()
}

fn normalize_patch_rgb_chw(rgb: &[u8], h: usize, w: usize) -> Vec<f32> {
    let n = rgb.len().max(1) as f32;
    let mean = rgb.iter().map(|&v| v as f32).sum::<f32>() / n;
    let var = rgb
        .iter()
        .map(|&v| {
            let d = v as f32 - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    let std = var.sqrt() + 6.0;
    let plane = h * w;
    let mut out = vec![0.0f32; 3 * plane];
    for i in 0..plane {
        let base = i * 3;
        out[i] = (rgb[base] as f32 - mean) / std;
        out[plane + i] = (rgb[base + 1] as f32 - mean) / std;
        out[2 * plane + i] = (rgb[base + 2] as f32 - mean) / std;
    }
    out
}

fn augment_eye_hw(x: &[f32], rng: &mut Rng) -> Vec<f32> {
    let dx = rng.range_i32(-2, 2);
    let dy = rng.range_i32(-2, 2);
    let gain = 1.0 + rng.normal() * 0.14;
    let bias = rng.normal() * 0.12;
    let mut out = vec![0.0f32; x.len()];
    for y in 0..EYE_H {
        let sy = (y as i32 + dy).clamp(0, EYE_H as i32 - 1) as usize;
        for col in 0..EYE_W {
            let sx = (col as i32 + dx).clamp(0, EYE_W as i32 - 1) as usize;
            out[y * EYE_W + col] = x[sy * EYE_W + sx] * gain + bias + rng.normal() * 0.06;
        }
    }
    out
}

fn augment_mouth_chw(x: &[f32], y: &[f32], rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
    let flip = rng.next_f32() < 0.5;
    let dx = rng.range_i32(-2, 2);
    let dy = rng.range_i32(-2, 2);
    let gain = 1.0 + rng.normal() * 0.14;
    let bias = rng.normal() * 0.12;
    let plane = MOUTH_SIDE * MOUTH_SIDE;
    let mut out = vec![0.0f32; x.len()];
    for ch in 0..3 {
        let ch_gain = gain * (1.0 + rng.normal() * 0.08);
        let off = ch * plane;
        for row in 0..MOUTH_SIDE {
            let sy = (row as i32 + dy).clamp(0, MOUTH_SIDE as i32 - 1) as usize;
            for col in 0..MOUTH_SIDE {
                let raw_x = if flip { MOUTH_SIDE - 1 - col } else { col };
                let sx = (raw_x as i32 + dx).clamp(0, MOUTH_SIDE as i32 - 1) as usize;
                out[off + row * MOUTH_SIDE + col] =
                    x[off + sy * MOUTH_SIDE + sx] * ch_gain + bias + rng.normal() * 0.05;
            }
        }
    }
    let mut ny = y.to_vec();
    if flip && ny.len() > 1 {
        ny[1] = -ny[1];
    }
    (out, ny)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (hi - lo + 1).max(1) as u64;
        lo + (self.next_u64() % span) as i32
    }

    fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-6);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

pub struct TrainingCaptureSession {
    pub active: bool,
    pub emote_index: usize,
    pub recording: bool,
    pub countdown_sec: f32,
    pub sample_cooldown: f32,
    pub dataset: RecordedDataset,
    pub face_detected: bool,
}

impl TrainingCaptureSession {
    pub fn new(dataset: RecordedDataset) -> Self {
        Self {
            active: false,
            emote_index: 0,
            recording: false,
            countdown_sec: 0.0,
            sample_cooldown: 0.0,
            dataset,
            face_detected: false,
        }
    }

    pub fn start(&mut self) {
        self.active = true;
        self.emote_index = 0;
        self.recording = false;
        self.countdown_sec = 0.0;
        self.sample_cooldown = 0.0;
    }

    pub fn set_recording(&mut self, rec: bool) {
        if !self.active {
            return;
        }
        if rec {
            if let Some(spec) = EMOTES.get(self.emote_index) {
                if self.dataset.count_for(spec.id) >= spec.target {
                    self.dataset.clear_emote(spec.id);
                }
            }
            self.recording = true;
            self.countdown_sec = 1.2;
            self.sample_cooldown = 0.0;
        } else {
            self.recording = false;
            self.countdown_sec = 0.0;
        }
    }

    pub fn redo_current(&mut self) {
        if let Some(spec) = EMOTES.get(self.emote_index) {
            self.dataset.clear_emote(spec.id);
        }
        self.recording = false;
        self.countdown_sec = 0.0;
    }

    pub fn next(&mut self) {
        self.recording = false;
        self.countdown_sec = 0.0;
        if self.emote_index + 1 < EMOTES.len() {
            self.emote_index += 1;
        }
    }

    pub fn back(&mut self) {
        self.recording = false;
        self.countdown_sec = 0.0;
        if self.emote_index > 0 {
            self.emote_index -= 1;
        }
    }

    pub fn tick(
        &mut self,
        dt: f32,
        rgb_frame: Option<&(u32, u32, Vec<u8>)>,
        face: &FaceTrackingSample,
    ) -> bool {
        self.face_detected = face.detected;
        if !self.active || !self.recording {
            return false;
        }
        if self.countdown_sec > 0.0 {
            self.countdown_sec = (self.countdown_sec - dt).max(0.0);
            return false;
        }
        self.sample_cooldown -= dt;
        if self.sample_cooldown > 0.0 {
            return false;
        }
        let Some((w, h, rgb)) = rgb_frame else {
            return false;
        };
        let Some(crops) = face.crops else {
            return false;
        };
        if !face.detected {
            return false;
        }
        let Some(spec) = EMOTES.get(self.emote_index) else {
            return false;
        };

        let left_eye = extract_eye_crop(rgb, *w as usize, *h as usize, crops.left_eye, crops.roll, false);
        let right_eye = extract_eye_crop(rgb, *w as usize, *h as usize, crops.right_eye, crops.roll, true);
        let mouth_rgb = extract_mouth_crop(rgb, *w as usize, *h as usize, crops.mouth, crops.roll);

        self.dataset.samples.push(RecordedSample {
            emote: spec.id.to_string(),
            left_eye,
            right_eye,
            mouth_rgb,
            blink_left_raw: face.blink_left,
            blink_right_raw: face.blink_right,
            jaw_open_raw: face.arkit.get("jawOpen").copied().unwrap_or(face.mouth_aa),
            arkit: face.arkit.clone(),
        });
        self.sample_cooldown = 0.075;

        if self.dataset.count_for(spec.id) >= spec.target {
            self.recording = false;
            if self.emote_index + 1 < EMOTES.len() {
                self.emote_index += 1;
            }
            return true;
        }
        false
    }

    pub fn build_state(
        &self,
        models: &PersonalModels,
        override_phase: Option<&str>,
    ) -> TrainingState {
        let emotes: Vec<TrainingEmoteProgress> = EMOTES
            .iter()
            .map(|e| TrainingEmoteProgress {
                id: e.id.to_string(),
                title: e.title.to_string(),
                instruction: e.instruction.to_string(),
                captured: self.dataset.count_for(e.id),
                target: e.target,
            })
            .collect();
        let cur = EMOTES.get(self.emote_index).unwrap_or(&EMOTES[0]);
        let current_captured = self.dataset.count_for(cur.id);
        let all_ready = emotes.iter().all(|e| e.captured >= 10);
        let phase = override_phase.unwrap_or_else(|| {
            if !self.active {
                "idle"
            } else if all_ready && !self.recording && self.emote_index + 1 >= EMOTES.len() && current_captured >= cur.target {
                "ready"
            } else {
                "capture"
            }
        });
        TrainingState {
            phase: phase.to_string(),
            emote_index: self.emote_index as u32,
            total_emotes: EMOTES.len() as u32,
            emote_id: cur.id.to_string(),
            emote_title: cur.title.to_string(),
            instruction: cur.instruction.to_string(),
            recording: self.recording,
            countdown_sec: self.countdown_sec,
            current_captured,
            current_target: cur.target,
            total_captured: self.dataset.samples.len() as u32,
            has_saved_dataset: self.dataset.samples.len() >= 40,
            emotes,
            active_model_stage: String::new(),
            epoch: 0,
            total_epochs: 0,
            progress: 0.0,
            train_loss: 0.0,
            val_metric: 0.0,
            elapsed_sec: 0.0,
            face_detected: self.face_detected,
            error: None,
            trained_models: models.summaries(),
        }
    }
}

pub fn spawn_training_job(
    dataset: RecordedDataset,
    tracking_dir: PathBuf,
    state_out: Arc<Mutex<TrainingState>>,
    cancel: Arc<AtomicBool>,
    on_done: impl FnOnce(Result<PersonalModels>) + Send + 'static,
) {
    std::thread::Builder::new()
        .name("waytuber-trainer".to_string())
        .spawn(move || {
            let started = Instant::now();
            let res = train_from_dataset(&dataset, &tracking_dir, &cancel, |stage, ep, tot, prog, loss, val| {
                if let Ok(mut st) = state_out.lock() {
                    st.phase = "training".to_string();
                    st.active_model_stage = stage.to_string();
                    st.epoch = ep;
                    st.total_epochs = tot;
                    st.progress = prog;
                    st.train_loss = loss;
                    st.val_metric = val;
                    st.elapsed_sec = started.elapsed().as_secs_f32();
                }
            });
            match &res {
                Ok(models) => {
                    if let Ok(mut st) = state_out.lock() {
                        st.phase = "done".to_string();
                        st.progress = 1.0;
                        st.elapsed_sec = started.elapsed().as_secs_f32();
                        st.trained_models = models.summaries();
                        st.error = None;
                    }
                }
                Err(err) => {
                    if let Ok(mut st) = state_out.lock() {
                        st.phase = "error".to_string();
                        st.elapsed_sec = started.elapsed().as_secs_f32();
                        st.error = Some(format!("{err:#}"));
                    }
                }
            }
            on_done(res);
        })
        .expect("spawning training thread");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trains_eye_and_tongue_cnns_and_exports_valid_onnx() {
        let mut dataset = RecordedDataset::default();

        let make_eye = |open: bool, bright: i16| -> Vec<u8> {
            let mut img = vec![140u8; EYE_H * EYE_W];
            for y in 0..EYE_H {
                for x in 0..EYE_W {
                    let dy = (y as f32 - 16.0) / 8.0;
                    let dx = (x as f32 - 24.0) / 14.0;
                    let inside = dx * dx + dy * dy < 1.0;
                    let val = if open && inside {
                        let pupil = (x as f32 - 24.0).hypot(y as f32 - 16.0) < 5.0;
                        if pupil { 30 } else { 225 }
                    } else if !open && (y as i32 - 16).abs() <= 1 {
                        35
                    } else {
                        145
                    };
                    img[y * EYE_W + x] = (val + bright).clamp(0, 255) as u8;
                }
            }
            img
        };

        let make_mouth = |tongue: bool, bright: i16| -> Vec<u8> {
            let mut img = vec![0u8; MOUTH_SIDE * MOUTH_SIDE * 3];
            for y in 0..MOUTH_SIDE {
                for x in 0..MOUTH_SIDE {
                    let dy = (y as f32 - 26.0) / 12.0;
                    let dx = (x as f32 - 24.0) / 15.0;
                    let in_mouth = dx * dx + dy * dy < 1.0;
                    let (r, g, b) = if in_mouth && tongue {
                        (230i16, 105, 115)
                    } else if in_mouth {
                        (35, 22, 24)
                    } else {
                        (185, 145, 125)
                    };
                    let idx = (y * MOUTH_SIDE + x) * 3;
                    img[idx] = (r + bright).clamp(0, 255) as u8;
                    img[idx + 1] = (g + bright).clamp(0, 255) as u8;
                    img[idx + 2] = (b + bright).clamp(0, 255) as u8;
                }
            }
            img
        };

        for i in 0..24 {
            let b = ((i % 5) as i16 - 2) * 8;
            dataset.samples.push(RecordedSample {
                emote: "neutral".into(),
                left_eye: make_eye(true, b),
                right_eye: make_eye(true, b),
                mouth_rgb: make_mouth(false, b),
                blink_left_raw: 0.05,
                blink_right_raw: 0.05,
                jaw_open_raw: 0.05,
                arkit: BTreeMap::new(),
            });
            dataset.samples.push(RecordedSample {
                emote: "blink".into(),
                left_eye: make_eye(false, b),
                right_eye: make_eye(false, b),
                mouth_rgb: make_mouth(false, b),
                blink_left_raw: 0.9,
                blink_right_raw: 0.9,
                jaw_open_raw: 0.05,
                arkit: BTreeMap::new(),
            });
            dataset.samples.push(RecordedSample {
                emote: "tongue".into(),
                left_eye: make_eye(true, b),
                right_eye: make_eye(true, b),
                mouth_rgb: make_mouth(true, b),
                blink_left_raw: 0.05,
                blink_right_raw: 0.05,
                jaw_open_raw: 0.5,
                arkit: BTreeMap::new(),
            });
        }

        let dir = std::env::temp_dir().join("waytuber_test_personal_models");
        let _ = fs::remove_dir_all(&dir);
        let cancel = AtomicBool::new(false);
        let models = train_from_dataset(&dataset, &dir, &cancel, |_, _, _, _, _, _| {})
            .expect("training should succeed");

        let eye_net = models.eyes.as_ref().expect("eye net");
        let open_pred = eye_net.predict_eye_openness(&make_eye(true, 0));
        let shut_pred = eye_net.predict_eye_openness(&make_eye(false, 0));
        assert!(open_pred > 0.75, "open eye should predict >0.75, got {open_pred}");
        assert!(shut_pred < 0.30, "closed eye should predict <0.30, got {shut_pred}");

        let tongue_net = models.tongue.as_ref().expect("tongue net");
        let (t_yes, _) = tongue_net.predict_tongue(&make_mouth(true, 0));
        let (t_no, _) = tongue_net.predict_tongue(&make_mouth(false, 0));
        assert!(t_yes > 0.75, "tongue out should predict >0.75, got {t_yes}");
        assert!(t_no < 0.25, "no tongue should predict <0.25, got {t_no}");

        let eyes_onnx = fs::read(dir.join("eyes.onnx")).expect("eyes.onnx saved");
        let tongue_onnx = fs::read(dir.join("tongue.onnx")).expect("tongue.onnx saved");
        assert!(eyes_onnx.len() > 20_000, "eyes.onnx should contain weights");
        assert!(tongue_onnx.len() > 25_000, "tongue.onnx should contain weights");
        assert!(eyes_onnx.windows(8).any(|w| w == b"waytuber"));
        let _ = fs::remove_dir_all(&dir);
    }
}
