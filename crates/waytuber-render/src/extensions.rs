use crate::vrm::{NodeRest, SpringCollider, SpringColliderShape, Vertex, closest_point_on_segment, extract_mat_rotation};
use glam::{Mat4, Quat, Vec3};
use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;
use wgpu::util::DeviceExt;

const MSAA_SAMPLES: u32 = 4;

const STRAND_SHADER_WGSL: &str = r#"
struct StrandUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    offset_scale: vec4<f32>,
    root_color: vec4<f32>,
    mid_color: vec4<f32>,
    tip_color: vec4<f32>,
    params: vec4<f32>,
    light_dir: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: StrandUniforms;

@group(1) @binding(0)
var<storage, read> strand_positions: array<vec2<u32>>;

@group(1) @binding(1)
var<storage, read> strand_bindings: array<u32>;

@group(1) @binding(2)
var<storage, read> strand_info: array<u32>;

@group(2) @binding(0)
var<storage, read> joints: array<mat4x4<f32>>;

struct StrandOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) tangent: vec3<f32>,
    @location(2) side: vec3<f32>,
    @location(3) data: vec4<f32>,
    @location(4) along_across: vec2<f32>,
    @location(5) sparkle: f32,
};

fn hash1(n: f32) -> f32 {
    return fract(sin(n) * 43758.5453123);
}

fn hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453123);
}

fn vnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);
    let n000 = hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

fn decode_strand(raw: u32) -> vec4<f32> {
    let seed = f32(raw & 255u) / 255.0;
    let width_factor = f32((raw >> 8u) & 255u) / 127.0;
    let taper = f32((raw >> 16u) & 255u) / 255.0;
    let tint = (f32((raw >> 24u) & 255u) / 255.0 - 0.5) * 4.0;
    return vec4<f32>(seed, width_factor, taper, tint);
}

fn decode_pos(strand_id: u32, k: u32, pts: u32) -> vec3<f32> {
    let packed = strand_positions[strand_id * pts + k];
    let xy = unpack2x16unorm(packed.x);
    let zw = unpack2x16unorm(packed.y);
    return u.offset_scale.xyz + u.offset_scale.w * vec3<f32>(xy.x, xy.y, zw.x);
}

@vertex
fn vs_strand(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) strand_id: u32,
) -> StrandOut {
    let pts = u32(u.params.y + 0.5);
    let k = min(vid >> 1u, pts - 1u);
    let side_sign = select(-1.0, 1.0, (vid & 1u) != 0u);

    let s = decode_strand(strand_info[strand_id]);
    let seed = s.x;
    let width_factor = s.y;
    let taper = s.z;
    let tint = s.w;

    let idx = strand_id * pts + k;
    let p_local = decode_pos(strand_id, k, pts);
    let k_prev = select(k - 1u, 0u, k == 0u);
    let k_next = min(k + 1u, pts - 1u);
    let t_local = decode_pos(strand_id, k_next, pts) - decode_pos(strand_id, k_prev, pts);

    let b = strand_bindings[idx];
    let j0 = b & 255u;
    let j1 = (b >> 8u) & 255u;
    let share_b = f32((b >> 16u) & 255u) / 255.0;
    let openness = f32((b >> 24u) & 255u) / 255.0;

    let m0 = joints[j0];
    var p = (m0 * vec4<f32>(p_local, 1.0)).xyz;
    var tang = (m0 * vec4<f32>(t_local, 0.0)).xyz;
    if (share_b > 0.0) {
        let m1 = joints[j1];
        let w0 = 1.0 - share_b;
        p = p * w0 + (m1 * vec4<f32>(p_local, 1.0)).xyz * share_b;
        tang = tang * w0 + (m1 * vec4<f32>(t_local, 0.0)).xyz * share_b;
    }

    let along = f32(k) / f32(max(pts - 1u, 1u));
    let sway = u.tip_color.w;
    if (sway > 0.0 && along > 0.0) {
        let t_sec = u.params.x;
        let phase = t_sec * 1.9 + dot(p, vec3<f32>(7.0, 5.0, -6.0)) + seed * 6.2831;
        let flutter = sin(phase) * 0.55 + sin(phase * 1.73 + 1.1) * 0.30;
        let wind_dir = vec3<f32>(0.82, 0.12, 0.56);
        p = p + wind_dir * flutter * sway * along * along * (0.35 + seed * 0.65);
    }

    tang = normalize(tang + vec3<f32>(1e-7));
    let to_eye = normalize(u.camera_pos.xyz - p);
    var side = cross(tang, to_eye);
    let side_len = length(side);
    if (side_len < 1e-5) {
        side = vec3<f32>(1.0, 0.0, 0.0);
    } else {
        side = side / side_len;
    }

    let thickness = u.root_color.w;
    let density = u.params.w;
    let tip_taper = mix(1.0, pow(max(1.0 - along, 0.0001), 0.65), taper);
    let root_taper = mix(0.30, 1.0, smoothstep(0.0, 0.16, along));
    var width = thickness * width_factor * density * (0.75 + 0.5 * seed) * tip_taper * root_taper;

    let dist = distance(u.camera_pos.xyz, p);
    let pixel = 2.0 * dist / max(u.camera_pos.w, 1.0);
    width = max(width, pixel * 0.42);

    let world_p = p + side * side_sign * width;
    let color_var = 0.80 + 0.40 * hash1(seed * 91.7);
    let sparkle = 0.55 + 0.9 * hash1(seed * 57.0);

    var out: StrandOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_p, 1.0);
    out.world_pos = world_p;
    out.tangent = tang;
    out.side = side;
    out.data = vec4<f32>(seed, openness, color_var, tint);
    out.along_across = vec2<f32>(along, side_sign);
    out.sparkle = sparkle;
    return out;
}

fn lobe(t: vec3<f32>, h: vec3<f32>, e: f32) -> f32 {
    let d = dot(t, h);
    return pow(max(1.0 - d * d, 0.0), e * 0.5);
}

fn hemisphere_env(dir: vec3<f32>) -> vec3<f32> {
    let up = vec3<f32>(0.55, 0.62, 0.74);
    let mid = vec3<f32>(0.34, 0.35, 0.40);
    let down = vec3<f32>(0.15, 0.14, 0.16);
    if (dir.y >= 0.0) {
        return mix(mid, up, pow(dir.y, 0.7));
    }
    return mix(mid, down, pow(-dir.y, 0.7));
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_strand(in: StrandOut) -> @location(0) vec4<f32> {
    let v = normalize(u.camera_pos.xyz - in.world_pos);
    let t = normalize(in.tangent);
    var n = normalize(cross(in.side, t));
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let along = in.along_across.x;
    let across = in.along_across.y;
    n = normalize(n + in.side * across * 0.85);

    let seed = in.data.x;
    let open = in.data.y;
    let color_var = in.data.z;
    let tint = in.data.w;
    let is_fur = u.params.z > 0.5;

    var color: vec3<f32>;
    var occluded: f32;
    var transmit: f32;
    if (is_fur) {
        let pale = smoothstep(0.25, 0.95, along + (seed - 0.5) * 0.5);
        color = mix(u.root_color.rgb, u.mid_color.rgb, smoothstep(0.0, 0.45, along));
        color = mix(color, u.tip_color.rgb, pale);
        color = color * (0.72 + 0.5 * seed);
        if (seed > 0.86) {
            color = mix(color, u.tip_color.rgb * 1.1, 0.6);
        }
        occluded = mix(0.26, 1.0, smoothstep(0.0, 0.75, along)) * mix(0.52, 1.0, open);
        transmit = 0.08;
    } else {
        let melt = clamp(along * 0.85 + (seed - 0.5) * 0.30, 0.0, 1.0);
        color = mix(u.root_color.rgb, u.mid_color.rgb, smoothstep(0.0, 0.32, melt));
        color = mix(color, u.tip_color.rgb, smoothstep(0.50, 1.15, melt) * 0.55);
        color = color * (1.0 + 0.14 * clamp(tint, -1.5, 1.5)) * color_var;
        if (seed > 0.972) {
            color = mix(color, u.tip_color.rgb * 1.25, 0.45);
        }
        occluded = mix(0.42, 1.0, smoothstep(0.0, 0.62, open));
        transmit = 0.28;
    }

    let shine = u.mid_color.w;
    let z_sign = select(-1.0, 1.0, u.light_dir.w >= 0.0);
    let key_l = normalize(vec3<f32>(0.40, 0.52, 0.75 * z_sign));
    let fill_l = normalize(vec3<f32>(-0.68, 0.24, 0.68 * z_sign));
    let rim_l = normalize(vec3<f32>(-0.32, 0.62, -0.72 * z_sign));

    let shifted1 = normalize(t + n * (0.10 + 0.08 * (seed - 0.5)));
    let shifted2 = normalize(t - n * (0.12 + 0.10 * (seed - 0.5)));
    let sparkle = in.sparkle;

    var result = vec3<f32>(0.0);
    {
        let h = normalize(key_l + v);
        let tl = dot(t, key_l);
        let wrap = sqrt(max(1.0 - tl * tl, 0.0));
        let ndl = dot(n, key_l);
        let diffuse = wrap * mix(1.0, clamp(ndl * 0.6 + 0.4, 0.0, 1.0), 0.55) * 0.34;
        let facing = clamp(ndl * 0.8 + 0.35, 0.0, 1.0);
        let primary = lobe(shifted1, h, 150.0) * facing;
        let secondary = lobe(shifted2, h, 34.0) * facing;
        let lit = color * diffuse + shine * (vec3<f32>(0.115) * primary + color * 0.85 * secondary * sparkle);
        result = result + lit * vec3<f32>(1.45, 1.35, 1.25) * mix(occluded, 1.0, 0.25);
    }
    {
        let h = normalize(fill_l + v);
        let tl = dot(t, fill_l);
        let wrap = sqrt(max(1.0 - tl * tl, 0.0));
        let ndl = dot(n, fill_l);
        let diffuse = wrap * mix(1.0, clamp(ndl * 0.6 + 0.4, 0.0, 1.0), 0.55) * 0.34;
        let facing = clamp(ndl * 0.8 + 0.35, 0.0, 1.0);
        let secondary = lobe(shifted2, h, 34.0) * facing;
        let lit = color * diffuse + shine * color * 0.65 * secondary * sparkle;
        result = result + lit * vec3<f32>(0.45, 0.50, 0.62) * occluded;
    }
    {
        let tl = dot(t, rim_l);
        let wrap = sqrt(max(1.0 - tl * tl, 0.0));
        let back = pow(clamp(dot(-v, rim_l), 0.0, 1.0), 5.0) * wrap;
        result = result + color * (wrap * 0.24 + back * transmit) * vec3<f32>(0.55, 0.60, 0.72) * occluded;
    }

    let around = mix(hemisphere_env(n), hemisphere_env(vec3<f32>(0.0, 0.4, 0.0)), 0.35);
    result = result + color * around * occluded * 0.44;
    let bounce = reflect(-v, normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), 0.15)));
    result = result + shine * color * hemisphere_env(bounce) * 0.14 * occluded * pow(max(1.0 - abs(dot(t, bounce)), 0.0), 1.5);

    return vec4<f32>(aces_filmic(result), 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StrandUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    offset_scale: [f32; 4],
    root_color: [f32; 4],
    mid_color: [f32; 4],
    tip_color: [f32; 4],
    params: [f32; 4],
    light_dir: [f32; 4],
}

pub struct StrandPipeline {
    pub pipeline: wgpu::RenderPipeline,
    pub uniform_layout: wgpu::BindGroupLayout,
    pub data_layout: wgpu::BindGroupLayout,
}

impl StrandPipeline {
    pub fn new(device: &wgpu::Device, skin_layout: &wgpu::BindGroupLayout) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("waytuber-strand-shader"),
            source: wgpu::ShaderSource::Wgsl(STRAND_SHADER_WGSL.into()),
        });

        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("waytuber-strand-uniform-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let data_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("waytuber-strand-data-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("waytuber-strand-pipeline-layout"),
            bind_group_layouts: &[
                Some(&uniform_layout),
                Some(&data_layout),
                Some(skin_layout),
            ],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("waytuber-strand-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_strand"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_strand"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_layout,
            data_layout,
        }
    }
}

pub struct GpuStrandGroup {
    pub name: String,
    pub skin_index: usize,
    pub strand_count: u32,
    pub points_per_strand: u32,
    pub replaces: Vec<usize>,
    pub offset: [f32; 3],
    pub scale: f32,
    pub thickness: f32,
    pub gloss: f32,
    pub wind_sway: f32,
    pub root_color: [f32; 3],
    pub mid_color: [f32; 3],
    pub tip_color: [f32; 3],
    pub is_fur: bool,
    pub uniform_buffer: wgpu::Buffer,
    pub uniform_bg: wgpu::BindGroup,
    pub data_bg: wgpu::BindGroup,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
}

impl GpuStrandGroup {
    pub fn update_uniforms(
        &self,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        cam_pos: Vec3,
        proj_y_pixels: f32,
        time_sec: f32,
        density: f32,
        facing_z_sign: f32,
    ) {
        let u = StrandUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, proj_y_pixels],
            offset_scale: [self.offset[0], self.offset[1], self.offset[2], self.scale],
            root_color: [
                self.root_color[0],
                self.root_color[1],
                self.root_color[2],
                self.thickness,
            ],
            mid_color: [
                self.mid_color[0],
                self.mid_color[1],
                self.mid_color[2],
                self.gloss,
            ],
            tip_color: [
                self.tip_color[0],
                self.tip_color[1],
                self.tip_color[2],
                self.wind_sway,
            ],
            params: [
                time_sec,
                self.points_per_strand as f32,
                if self.is_fur { 1.0 } else { 0.0 },
                density,
            ],
            light_dir: [0.35, 0.55, 0.78 * facing_z_sign, facing_z_sign],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&u));
    }
}

pub struct JiggleBone {
    pub node: usize,
    pub parent: usize,
    pub length: f32,
    pub frequency: f32,
    pub damping: f32,
    pub inertia: f32,
    pub limit_rad: f32,
    pub translate: f32,
    pub bone_axis: Vec3,
    pub prev_target_world: Vec3,
    pub offset: Vec3,
    pub velocity: Vec3,
    pub initialized: bool,
}

pub struct ClothTie {
    a: u32,
    b: u32,
    rest_len: f32,
    compliance: f32,
}

#[derive(Clone, Copy)]
pub struct ClothMeshBind {
    quad: [u32; 4],
    weights: [f32; 4],
    normal_offset: f32,
}

pub struct ClothSim {
    pub name: String,
    pub node_index: usize,
    pub primitive_index: Option<usize>,
    pub replaces: Vec<String>,
    pub skin_index: usize,
    pub rows: usize,
    pub columns: usize,
    pub closed: bool,
    pub pinned_rows: usize,
    pub thickness: f32,
    pub damping: f32,
    pub wind_drag: f32,
    pub collider_ids: Vec<usize>,
    pub rest_pos: Vec<Vec3>,
    pub joints: Vec<[u8; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub points: Vec<Vec3>,
    pub prev_points: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub grid_normals: Vec<Vec3>,
    targets_scratch: Vec<Vec3>,
    collider_scratch: Vec<(Vec3, Option<Vec3>, f32)>,
    pinned_ties: Vec<ClothTie>,
    free_ties: Vec<ClothTie>,
    pub leash: Vec<f32>,
    pub mesh_binds: Vec<ClothMeshBind>,
    pub(crate) mesh_vertices: Vec<Vertex>,
    pub initialized: bool,
}

fn read_accessor_slice<'a>(
    raw: &serde_json::Value,
    buffers: &'a [gltf::buffer::Data],
    acc_idx: usize,
) -> Option<(&'a [u8], usize, usize)> {
    let acc = raw.get("accessors")?.get(acc_idx)?;
    let bv_idx = acc.get("bufferView")?.as_u64()? as usize;
    let bv = raw.get("bufferViews")?.get(bv_idx)?;
    let buf_idx = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let count = acc.get("count")?.as_u64()? as usize;
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let buf = &buffers.get(buf_idx)?.0;
    let start = bv_off + acc_off;
    if start > buf.len() {
        return None;
    }
    Some((&buf[start..], count, stride))
}

fn read_accessor_u32_pairs(
    raw: &serde_json::Value,
    buffers: &[gltf::buffer::Data],
    acc_idx: usize,
) -> Option<Vec<[u32; 2]>> {
    let (bytes, count, stride) = read_accessor_slice(raw, buffers, acc_idx)?;
    let step = if stride == 0 { 8 } else { stride };
    if count.checked_mul(step)? > bytes.len() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        let lo = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let hi = u32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]);
        out.push([lo, hi]);
    }
    Some(out)
}

fn read_accessor_u32_packed4(
    raw: &serde_json::Value,
    buffers: &[gltf::buffer::Data],
    acc_idx: usize,
) -> Option<Vec<u32>> {
    let (bytes, count, stride) = read_accessor_slice(raw, buffers, acc_idx)?;
    let step = if stride == 0 { 4 } else { stride };
    if count.checked_mul(step)? > bytes.len() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        out.push(u32::from_le_bytes([
            bytes[o],
            bytes[o + 1],
            bytes[o + 2],
            bytes[o + 3],
        ]));
    }
    Some(out)
}

fn read_accessor_u8x4(
    raw: &serde_json::Value,
    buffers: &[gltf::buffer::Data],
    acc_idx: usize,
) -> Option<Vec<[u8; 4]>> {
    let (bytes, count, stride) = read_accessor_slice(raw, buffers, acc_idx)?;
    let step = if stride == 0 { 4 } else { stride };
    if count.checked_mul(step)? > bytes.len() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        out.push([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    }
    Some(out)
}

fn read_accessor_vec3(
    raw: &serde_json::Value,
    buffers: &[gltf::buffer::Data],
    acc_idx: usize,
) -> Option<Vec<Vec3>> {
    let (bytes, count, stride) = read_accessor_slice(raw, buffers, acc_idx)?;
    let step = if stride == 0 { 12 } else { stride };
    if count.checked_mul(step)? > bytes.len() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        let x = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let y = f32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]);
        let z = f32::from_le_bytes([bytes[o + 8], bytes[o + 9], bytes[o + 10], bytes[o + 11]]);
        out.push(Vec3::new(x, y, z));
    }
    Some(out)
}

fn read_accessor_f32x4(
    raw: &serde_json::Value,
    buffers: &[gltf::buffer::Data],
    acc_idx: usize,
) -> Option<Vec<[f32; 4]>> {
    let (bytes, count, stride) = read_accessor_slice(raw, buffers, acc_idx)?;
    let step = if stride == 0 { 16 } else { stride };
    if count.checked_mul(step)? > bytes.len() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        let a = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let b = f32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]);
        let c = f32::from_le_bytes([bytes[o + 8], bytes[o + 9], bytes[o + 10], bytes[o + 11]]);
        let d = f32::from_le_bytes([bytes[o + 12], bytes[o + 13], bytes[o + 14], bytes[o + 15]]);
        out.push([a, b, c, d]);
    }
    Some(out)
}

fn parse_rgb(val: Option<&serde_json::Value>, default: [f32; 3]) -> [f32; 3] {
    val.and_then(|v| v.as_array())
        .filter(|a| a.len() >= 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(default[0] as f64) as f32,
                a[1].as_f64().unwrap_or(default[1] as f64) as f32,
                a[2].as_f64().unwrap_or(default[2] as f64) as f32,
            ]
        })
        .unwrap_or(default)
}

pub fn parse_waytuber_strands(
    raw: &serde_json::Value,
    buffers: &[gltf::buffer::Data],
    device: &wgpu::Device,
    strand_pipeline: &StrandPipeline,
) -> (Vec<GpuStrandGroup>, HashSet<usize>) {
    let mut groups = Vec::new();
    let mut replaced_nodes = HashSet::new();

    let Some(arr) = raw
        .pointer("/extensions/WAYTUBER_strands/groups")
        .and_then(|v| v.as_array())
    else {
        return (groups, replaced_nodes);
    };

    for g in arr {
        let name = g
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("strands")
            .to_string();
        let skin_index = g.get("skin").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let strand_count = g.get("strands").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let points_per_strand = g
            .get("pointsPerStrand")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        if strand_count == 0 || points_per_strand < 2 {
            continue;
        }
        let Some(pos_acc) = g.get("POSITION").and_then(|v| v.as_u64()).map(|x| x as usize) else {
            continue;
        };
        let Some(bind_acc) = g.get("BINDING").and_then(|v| v.as_u64()).map(|x| x as usize) else {
            continue;
        };
        let Some(info_acc) = g.get("STRAND").and_then(|v| v.as_u64()).map(|x| x as usize) else {
            continue;
        };

        let Some(positions) = read_accessor_u32_pairs(raw, buffers, pos_acc) else {
            continue;
        };
        let Some(bindings) = read_accessor_u32_packed4(raw, buffers, bind_acc) else {
            continue;
        };
        let Some(info) = read_accessor_u32_packed4(raw, buffers, info_acc) else {
            continue;
        };
        let expected_pts = (strand_count as usize) * (points_per_strand as usize);
        if positions.len() < expected_pts
            || bindings.len() < expected_pts
            || info.len() < strand_count as usize
        {
            continue;
        }

        let offset = parse_rgb(g.get("offset"), [0.0, 0.0, 0.0]);
        let scale = g.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let thickness = g
            .get("thickness")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.00025) as f32;
        let gloss = g.get("gloss").and_then(|v| v.as_f64()).unwrap_or(0.6) as f32;
        let wind_sway = g
            .get("windSway")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.006) as f32;
        let root_color = parse_rgb(g.get("rootColor"), [0.15, 0.08, 0.05]);
        let mid_color = parse_rgb(g.get("middleColor"), [0.30, 0.16, 0.09]);
        let tip_color = parse_rgb(g.get("tipColor"), [0.45, 0.25, 0.14]);
        let replaces: Vec<usize> = g
            .get("replaces")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().map(|x| x as usize))
                    .collect()
            })
            .unwrap_or_default();

        let pos_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-strand-pos"),
            contents: bytemuck::cast_slice(&positions[..expected_pts]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bind_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-strand-bind"),
            contents: bytemuck::cast_slice(&bindings[..expected_pts]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let info_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-strand-info"),
            contents: bytemuck::cast_slice(&info[..strand_count as usize]),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let init_u = StrandUniforms {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 1.35, 0.9, 1000.0],
            offset_scale: [offset[0], offset[1], offset[2], scale],
            root_color: [root_color[0], root_color[1], root_color[2], thickness],
            mid_color: [mid_color[0], mid_color[1], mid_color[2], gloss],
            tip_color: [tip_color[0], tip_color[1], tip_color[2], wind_sway],
            params: [0.0, points_per_strand as f32, 0.0, 1.0],
            light_dir: [0.35, 0.55, 0.78, 1.0],
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-strand-ubuf"),
            contents: bytemuck::bytes_of(&init_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waytuber-strand-ubg"),
            layout: &strand_pipeline.uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let data_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waytuber-strand-dbg"),
            layout: &strand_pipeline.data_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bind_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: info_buf.as_entire_binding(),
                },
            ],
        });

        let mut strip_indices: Vec<u16> = Vec::with_capacity(((points_per_strand - 1) * 6) as usize);
        for k in 0..(points_per_strand - 1) as u16 {
            let a = k * 2;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            strip_indices.extend_from_slice(&[a, b, c, c, b, d]);
        }
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-strand-ibuf"),
            contents: bytemuck::cast_slice(&strip_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        for &r in &replaces {
            replaced_nodes.insert(r);
        }
        let is_fur = name.to_ascii_lowercase().contains("fur");
        groups.push(GpuStrandGroup {
            name,
            skin_index,
            strand_count,
            points_per_strand,
            replaces,
            offset,
            scale,
            thickness,
            gloss,
            wind_sway,
            root_color,
            mid_color,
            tip_color,
            is_fur,
            uniform_buffer,
            uniform_bg,
            data_bg,
            index_buffer,
            index_count: strip_indices.len() as u32,
        });
    }

    (groups, replaced_nodes)
}

pub(crate) fn parse_waytuber_jiggle(
    raw: &serde_json::Value,
    nodes: &[NodeRest],
    world_mats: &[Mat4],
) -> Vec<JiggleBone> {
    let mut out = Vec::new();
    let Some(arr) = raw
        .pointer("/extensions/WAYTUBER_jiggle/bones")
        .and_then(|v| v.as_array())
    else {
        return out;
    };

    for item in arr {
        let Some(node) = item.get("node").and_then(|v| v.as_u64()).map(|n| n as usize) else {
            continue;
        };
        if node >= nodes.len() {
            continue;
        }
        let Some(parent) = nodes[node].parent else {
            continue;
        };
        let length = item.get("length").and_then(|v| v.as_f64()).unwrap_or(0.06) as f32;
        let frequency = item.get("frequency").and_then(|v| v.as_f64()).unwrap_or(3.5) as f32;
        let damping = item.get("damping").and_then(|v| v.as_f64()).unwrap_or(0.3) as f32;
        let inertia = item.get("inertia").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let limit_deg = item
            .get("limitDegrees")
            .and_then(|v| v.as_f64())
            .unwrap_or(15.0) as f32;
        let translate = item.get("translate").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;

        let bone_axis = if let Some(&child) = nodes[node].children.first() {
            let d = nodes[child].translation;
            if d.length_squared() > 1e-6 {
                d.normalize()
            } else {
                Vec3::Y
            }
        } else {
            let head = world_mats[node].transform_point3(Vec3::ZERO);
            let p_head = world_mats[parent].transform_point3(Vec3::ZERO);
            let w_rot = extract_mat_rotation(world_mats[node]);
            let d = w_rot.inverse() * (head - p_head);
            if d.length_squared() > 1e-6 {
                d.normalize()
            } else {
                Vec3::Y
            }
        };

        out.push(JiggleBone {
            node,
            parent,
            length: length.max(0.01),
            frequency: frequency.clamp(0.5, 18.0),
            damping: damping.clamp(0.08, 1.5),
            inertia: inertia.clamp(0.0, 2.5),
            limit_rad: limit_deg.clamp(1.0, 45.0).to_radians(),
            translate: translate.clamp(0.0, 1.0),
            bone_axis,
            prev_target_world: Vec3::ZERO,
            offset: Vec3::ZERO,
            velocity: Vec3::ZERO,
            initialized: false,
        });
    }

    out
}

pub(crate) fn step_jiggle_bones(
    dt: f32,
    jiggle_bones: &mut [JiggleBone],
    nodes: &[NodeRest],
    local_mats: &mut [Mat4],
    world_mats: &mut [Mat4],
) {
    if jiggle_bones.is_empty() {
        return;
    }
    let total_dt = dt.clamp(0.001, 0.05);
    let substeps = 4;
    let h = total_dt / substeps as f32;

    for jb in jiggle_bones.iter_mut() {
        let rest = &nodes[jb.node];
        let parent_world = world_mats[jb.parent];
        let rest_local =
            Mat4::from_scale_rotation_translation(rest.scale, rest.rotation, rest.translation);
        let rest_world = parent_world * rest_local;
        let head_w = rest_world.transform_point3(Vec3::ZERO);
        let target_tip = rest_world.transform_point3(jb.bone_axis * jb.length);

        if !jb.initialized {
            jb.prev_target_world = target_tip;
            jb.offset = Vec3::ZERO;
            jb.velocity = Vec3::ZERO;
            jb.initialized = true;
            continue;
        }

        let delta = target_tip - jb.prev_target_world;
        jb.prev_target_world = target_tip;
        jb.offset -= delta * jb.inertia;

        let omega = TAU * jb.frequency;
        let k = omega * omega;
        let c = 2.0 * jb.damping * omega;
        let denom = 1.0 + h * (c + k * h);
        for _ in 0..substeps {
            jb.velocity = (jb.velocity - jb.offset * (k * h)) / denom;
            jb.offset += jb.velocity * h;
        }

        let max_off = jb.length * jb.limit_rad.sin() * 1.4;
        if jb.offset.length() > max_off {
            jb.offset = jb.offset.normalize_or_zero() * max_off;
        }

        let rest_dir = (target_tip - head_w).normalize_or_zero();
        let sim_dir = ((target_tip + jb.offset) - head_w).normalize_or_zero();
        if rest_dir.length_squared() < 1e-6 || sim_dir.length_squared() < 1e-6 {
            continue;
        }

        let mut delta_q = Quat::from_rotation_arc(rest_dir, sim_dir);
        let angle = rest_dir.dot(sim_dir).clamp(-1.0, 1.0).acos();
        if angle > jb.limit_rad && angle > 1e-5 {
            delta_q = Quat::IDENTITY.slerp(delta_q, jb.limit_rad / angle);
        }

        let parent_rot = extract_mat_rotation(parent_world);
        let init_world_rot = (parent_rot * rest.rotation).normalize();
        let new_world_rot = (delta_q * init_world_rot).normalize();
        let new_local_rot = (parent_rot.inverse() * new_world_rot).normalize();

        let trans_local = if jb.translate > 1e-4 {
            let inv_parent = parent_world.inverse();
            let shift_local = inv_parent.transform_vector3(jb.offset) * jb.translate;
            let max_t = jb.length * 0.25;
            rest.translation + shift_local.clamp_length_max(max_t)
        } else {
            rest.translation
        };

        local_mats[jb.node] =
            Mat4::from_scale_rotation_translation(rest.scale, new_local_rot, trans_local);
        world_mats[jb.node] = parent_world * local_mats[jb.node];
        let mut stack = nodes[jb.node].children.clone();
        while let Some(child) = stack.pop() {
            let pm = nodes[child]
                .parent
                .map(|p| world_mats[p])
                .unwrap_or(Mat4::IDENTITY);
            world_mats[child] = pm * local_mats[child];
            stack.extend_from_slice(&nodes[child].children);
        }
    }
}

pub fn parse_waytuber_cloth(
    raw: &serde_json::Value,
    buffers: &[gltf::buffer::Data],
    collider_groups: &[Vec<usize>],
) -> (Vec<ClothSim>, HashSet<String>) {
    let mut cloths = Vec::new();
    let mut replaced_springs = HashSet::new();

    let Some(arr) = raw
        .pointer("/extensions/WAYTUBER_cloth/cloths")
        .and_then(|v| v.as_array())
    else {
        return (cloths, replaced_springs);
    };

    for item in arr {
        let name = item
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("cloth")
            .to_string();
        let Some(node_index) = item.get("node").and_then(|v| v.as_u64()).map(|n| n as usize) else {
            continue;
        };
        let skin_index = item.get("skin").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let rows = item.get("rows").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let columns = item.get("columns").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        if rows < 3 || columns < 3 {
            continue;
        }
        let closed = item
            .get("closed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let Some(pos_acc) = item.get("POSITION").and_then(|v| v.as_u64()).map(|x| x as usize)
        else {
            continue;
        };
        let Some(jnt_acc) = item.get("JOINTS_0").and_then(|v| v.as_u64()).map(|x| x as usize)
        else {
            continue;
        };
        let Some(wgt_acc) = item.get("WEIGHTS_0").and_then(|v| v.as_u64()).map(|x| x as usize)
        else {
            continue;
        };

        let Some(rest_pos) = read_accessor_vec3(raw, buffers, pos_acc) else {
            continue;
        };
        let Some(joints) = read_accessor_u8x4(raw, buffers, jnt_acc) else {
            continue;
        };
        let Some(weights) = read_accessor_f32x4(raw, buffers, wgt_acc) else {
            continue;
        };
        let count = rows * columns;
        if rest_pos.len() < count || joints.len() < count || weights.len() < count {
            continue;
        }

        let thickness = item
            .get("thickness")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.004) as f32;
        let stretch_comp = item
            .get("stretchCompliance")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let bend_comp = item
            .get("bendCompliance")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32;
        let damping = item.get("damping").and_then(|v| v.as_f64()).unwrap_or(1.5) as f32;
        let pinned_rows = item
            .get("pinnedRows")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as usize;
        let wind_drag = item
            .get("windDrag")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.8) as f32;

        let replaces: Vec<String> = item
            .get("replaces")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        for r in &replaces {
            replaced_springs.insert(r.clone());
        }

        let mut collider_ids = Vec::new();
        if let Some(cgs) = item.get("colliderGroups").and_then(|v| v.as_array()) {
            for cg in cgs {
                if let Some(gi) = cg.as_u64().map(|x| x as usize) {
                    if let Some(list) = collider_groups.get(gi) {
                        collider_ids.extend_from_slice(list);
                    }
                }
            }
        }

        let id = |r: usize, c: usize| -> usize { r * columns + (c % columns) };
        let mut ties = Vec::new();
        let mut add_tie = |a: usize, b: usize, compliance: f32| {
            let rest_len = rest_pos[a].distance(rest_pos[b]);
            if rest_len > 1e-5 {
                ties.push(ClothTie {
                    a: a as u32,
                    b: b as u32,
                    rest_len,
                    compliance,
                });
            }
        };

        let shear_comp = stretch_comp + 2e-5;
        for r in 0..rows {
            for c in 0..columns {
                let a = id(r, c);
                if r + 1 < rows {
                    add_tie(a, id(r + 1, c), stretch_comp);
                }
                if c + 1 < columns || closed {
                    add_tie(a, id(r, c + 1), stretch_comp);
                }
                if r + 1 < rows && (c + 1 < columns || closed) {
                    add_tie(a, id(r + 1, c + 1), shear_comp);
                    add_tie(id(r, c + 1), id(r + 1, c), shear_comp);
                }
                if r + 2 < rows {
                    add_tie(a, id(r + 2, c), bend_comp.max(5e-5));
                }
                if c + 2 < columns || closed {
                    add_tie(a, id(r, c + 2), bend_comp.max(5e-5));
                }
            }
        }

        let pin_row = pinned_rows.clamp(1, rows - 1) - 1;
        let mut leash = vec![0.0f32; count];
        for c in 0..columns {
            let mut acc = 0.0f32;
            for r in (pin_row + 1)..rows {
                acc += rest_pos[id(r, c)].distance(rest_pos[id(r - 1, c)]);
                leash[id(r, c)] = acc * 1.03;
            }
        }

        let eff_pinned_rows = pinned_rows.clamp(1, rows - 1);
        let pinned_count = eff_pinned_rows * columns;
        let mut pinned_ties = Vec::new();
        let mut free_ties = Vec::new();
        for tie in ties {
            let a_pin = (tie.a as usize) < pinned_count;
            let b_pin = (tie.b as usize) < pinned_count;
            if a_pin && b_pin {
                continue;
            }
            if a_pin || b_pin {
                pinned_ties.push(tie);
            } else {
                free_ties.push(tie);
            }
        }

        let rest_slice = rest_pos[..count].to_vec();
        cloths.push(ClothSim {
            name,
            node_index,
            primitive_index: None,
            replaces,
            skin_index,
            rows,
            columns,
            closed,
            pinned_rows: eff_pinned_rows,
            thickness,
            damping,
            wind_drag,
            collider_ids,
            points: rest_slice.clone(),
            prev_points: rest_slice.clone(),
            velocities: vec![Vec3::ZERO; count],
            grid_normals: vec![Vec3::Z; count],
            targets_scratch: vec![Vec3::ZERO; count],
            collider_scratch: Vec::with_capacity(16),
            rest_pos: rest_slice,
            joints: joints[..count].to_vec(),
            weights: weights[..count].to_vec(),
            pinned_ties,
            free_ties,
            leash,
            mesh_binds: Vec::new(),
            mesh_vertices: Vec::new(),
            initialized: false,
        });
    }

    (cloths, replaced_springs)
}

impl ClothSim {
    pub(crate) fn bind_mesh(&mut self, prim_idx: usize, vertices: Vec<Vertex>) {
        self.primitive_index = Some(prim_idx);
        compute_grid_normals(
            &self.rest_pos,
            self.rows,
            self.columns,
            self.closed,
            &mut self.grid_normals,
        );

        let mut cell_sum = 0.0f32;
        let mut cell_n = 0u32;
        for r in 0..self.rows - 1 {
            for c in 0..self.columns - 1 {
                cell_sum += self.rest_pos[r * self.columns + c]
                    .distance(self.rest_pos[(r + 1) * self.columns + c]);
                cell_n += 1;
            }
        }
        let cell_size = ((cell_sum / cell_n.max(1) as f32) * 2.2).max(0.015);
        let inv_cell = 1.0 / cell_size;

        let mut grid_hash: HashMap<(i32, i32, i32), Vec<(usize, usize)>> = HashMap::new();
        for r in 0..self.rows {
            for c in 0..self.columns {
                let p = self.rest_pos[r * self.columns + c];
                let key = (
                    (p.x * inv_cell).floor() as i32,
                    (p.y * inv_cell).floor() as i32,
                    (p.z * inv_cell).floor() as i32,
                );
                grid_hash.entry(key).or_default().push((r, c));
            }
        }

        let id = |r: usize, c: usize| -> usize { r * self.columns + (c % self.columns) };
        let max_c_quad = if self.closed {
            self.columns
        } else {
            self.columns - 1
        };

        let mut binds = Vec::with_capacity(vertices.len());
        for v in &vertices {
            let p = Vec3::from_array(v.position);
            let gx = (p.x * inv_cell).floor() as i32;
            let gy = (p.y * inv_cell).floor() as i32;
            let gz = (p.z * inv_cell).floor() as i32;

            let mut best_rc = (0usize, 0usize);
            let mut best_d2 = f32::MAX;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid_hash.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &(r, c) in bucket {
                                let d2 = p.distance_squared(self.rest_pos[r * self.columns + c]);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_rc = (r, c);
                                }
                            }
                        }
                    }
                }
            }
            if best_d2 == f32::MAX {
                for r in 0..self.rows {
                    for c in 0..self.columns {
                        let d2 = p.distance_squared(self.rest_pos[r * self.columns + c]);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_rc = (r, c);
                        }
                    }
                }
            }

            let (br, bc) = best_rc;
            let r_lo = br.saturating_sub(1);
            let r_hi = br.min(self.rows - 2);
            let mut best_bind = ClothMeshBind {
                quad: [id(r_lo, bc) as u32; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                normal_offset: 0.0,
            };
            let mut best_quad_d2 = f32::MAX;

            for qr in r_lo..=r_hi {
                for dc in [-1isize, 0] {
                    let qc = if self.closed {
                        (bc as isize + dc).rem_euclid(self.columns as isize) as usize
                    } else {
                        let c_try = bc as isize + dc;
                        if c_try < 0 || c_try as usize >= max_c_quad {
                            continue;
                        }
                        c_try as usize
                    };
                    let i00 = id(qr, qc);
                    let i01 = id(qr, qc + 1);
                    let i10 = id(qr + 1, qc);
                    let i11 = id(qr + 1, qc + 1);
                    let p00 = self.rest_pos[i00];
                    let p01 = self.rest_pos[i01];
                    let p10 = self.rest_pos[i10];
                    let p11 = self.rest_pos[i11];

                    let (b0, d0) = project_triangle(p, p00, p01, p10);
                    if d0 < best_quad_d2 {
                        best_quad_d2 = d0;
                        let surf = p00 * b0[0] + p01 * b0[1] + p10 * b0[2];
                        let n = (self.grid_normals[i00] * b0[0]
                            + self.grid_normals[i01] * b0[1]
                            + self.grid_normals[i10] * b0[2])
                            .normalize_or_zero();
                        best_bind = ClothMeshBind {
                            quad: [i00 as u32, i01 as u32, i10 as u32, i11 as u32],
                            weights: [b0[0], b0[1], b0[2], 0.0],
                            normal_offset: (p - surf).dot(n).clamp(-0.02, 0.02),
                        };
                    }
                    let (b1, d1) = project_triangle(p, p01, p11, p10);
                    if d1 < best_quad_d2 {
                        best_quad_d2 = d1;
                        let surf = p01 * b1[0] + p11 * b1[1] + p10 * b1[2];
                        let n = (self.grid_normals[i01] * b1[0]
                            + self.grid_normals[i11] * b1[1]
                            + self.grid_normals[i10] * b1[2])
                            .normalize_or_zero();
                        best_bind = ClothMeshBind {
                            quad: [i00 as u32, i01 as u32, i10 as u32, i11 as u32],
                            weights: [0.0, b1[0], b1[2], b1[1]],
                            normal_offset: (p - surf).dot(n).clamp(-0.02, 0.02),
                        };
                    }
                }
            }
            binds.push(best_bind);
        }

        self.mesh_binds = binds;
        self.mesh_vertices = vertices;
    }

    pub(crate) fn step(
        &mut self,
        dt: f32,
        time_sec: f32,
        skin_mats: &[Mat4],
        colliders: &[SpringCollider],
        world_mats: &[Mat4],
    ) {
        let count = self.rows * self.columns;
        let pinned_count = self.pinned_rows * self.columns;

        let skin_pt = |i: usize| -> Vec3 {
            let j = self.joints[i];
            let w = self.weights[i];
            let p = self.rest_pos[i];
            let mut out = Vec3::ZERO;
            let mut w_sum = 0.0f32;
            for k in 0..4 {
                if w[k] > 0.0 {
                    if let Some(&m) = skin_mats.get(j[k] as usize) {
                        out += m.transform_point3(p) * w[k];
                        w_sum += w[k];
                    }
                }
            }
            if w_sum > 1e-5 { out / w_sum } else { p }
        };

        if !self.initialized {
            for i in 0..count {
                let p = skin_pt(i);
                self.points[i] = p;
                self.prev_points[i] = p;
                self.velocities[i] = Vec3::ZERO;
            }
            self.initialized = true;
        }

        let target_limit = if self.closed { count } else { pinned_count };
        for i in 0..target_limit {
            self.targets_scratch[i] = skin_pt(i);
        }

        self.collider_scratch.clear();
        for &cid in &self.collider_ids {
            if let Some(c) = colliders.get(cid) {
                let m = world_mats[c.node];
                let entry = match c.shape {
                    SpringColliderShape::Sphere { offset, radius } => {
                        (m.transform_point3(offset), None, radius)
                    }
                    SpringColliderShape::Capsule {
                        offset,
                        tail,
                        radius,
                    } => (
                        m.transform_point3(offset),
                        Some(m.transform_point3(tail)),
                        radius,
                    ),
                };
                self.collider_scratch.push(entry);
            }
        }

        let total_dt = dt.clamp(0.001, 0.04);
        let substeps = 2usize;
        let h = total_dt / substeps as f32;
        let inv_h2 = 1.0 / (h * h);
        let drag = (-self.damping * h).exp();
        let margin = self.thickness;
        let gravity = Vec3::new(0.0, -9.81, 0.0);
        let pin_row_base = (self.pinned_rows - 1) * self.columns;
        let inv_rows_m1 = 1.0 / (self.rows - 1) as f32;

        for s in 1..=substeps {
            let frac = s as f32 / substeps as f32;
            for i in 0..pinned_count {
                self.prev_points[i] = self.points[i];
                self.points[i] = self.points[i].lerp(self.targets_scratch[i], frac);
            }

            for i in pinned_count..count {
                let p = self.points[i];
                let row_frac = (i / self.columns) as f32 * inv_rows_m1;
                let wind = Vec3::new(
                    0.28 * (time_sec * 1.4 + p.y * 3.0 + p.z * 2.0).sin(),
                    0.05 * (time_sec * 1.9 + p.x * 4.0).cos(),
                    0.20 * (time_sec * 1.1 + p.x * 2.5).cos(),
                ) * (self.wind_drag * row_frac);
                let accel = if self.closed {
                    let aim_force = (self.targets_scratch[i] - p) * (28.0 * (1.2 - 0.7 * row_frac));
                    gravity * 0.35 + aim_force + wind
                } else {
                    gravity * 0.85 + wind
                };
                self.velocities[i] = (self.velocities[i] + accel * h) * drag;
                self.prev_points[i] = p;
                self.points[i] = p + self.velocities[i] * h;
            }

            for tie in &self.pinned_ties {
                let a = tie.a as usize;
                let b = tie.b as usize;
                let diff = self.points[b] - self.points[a];
                let len = diff.length();
                if len < 1e-6 {
                    continue;
                }
                let corr = diff * ((len - tie.rest_len) / len / (1.0 + tie.compliance * inv_h2));
                if a < pinned_count {
                    self.points[b] -= corr;
                } else {
                    self.points[a] += corr;
                }
            }

            for tie in &self.free_ties {
                let a = tie.a as usize;
                let b = tie.b as usize;
                let diff = self.points[b] - self.points[a];
                let len = diff.length();
                if len < 1e-6 {
                    continue;
                }
                let corr = diff * ((len - tie.rest_len) / len / (2.0 + tie.compliance * inv_h2));
                self.points[a] += corr;
                self.points[b] -= corr;
            }

            for i in pinned_count..count {
                let anchor = self.points[pin_row_base + (i % self.columns)];
                let diff = self.points[i] - anchor;
                let dist = diff.length();
                if dist > self.leash[i] && dist > 1e-6 {
                    self.points[i] = anchor + diff * (self.leash[i] / dist);
                }

                for &(a, maybe_b, radius) in &self.collider_scratch {
                    let min_d = radius + margin;
                    let closest = match maybe_b {
                        Some(b) => closest_point_on_segment(self.points[i], a, b),
                        None => a,
                    };
                    let d = self.points[i] - closest;
                    let d2 = d.length_squared();
                    if d2 < min_d * min_d {
                        let n = if d2 > 1e-10 {
                            d / d2.sqrt()
                        } else {
                            Vec3::Z
                        };
                        self.points[i] = closest + n * min_d;
                    }
                }

                let v = (self.points[i] - self.prev_points[i]) / h;
                self.velocities[i] = v.clamp_length_max(6.0);
            }
        }

        compute_grid_normals(
            &self.points,
            self.rows,
            self.columns,
            self.closed,
            &mut self.grid_normals,
        );

        for (vtx, bind) in self.mesh_vertices.iter_mut().zip(self.mesh_binds.iter()) {
            let q = bind.quad;
            let w = bind.weights;
            let p = self.points[q[0] as usize] * w[0]
                + self.points[q[1] as usize] * w[1]
                + self.points[q[2] as usize] * w[2]
                + self.points[q[3] as usize] * w[3];
            let n = (self.grid_normals[q[0] as usize] * w[0]
                + self.grid_normals[q[1] as usize] * w[1]
                + self.grid_normals[q[2] as usize] * w[2]
                + self.grid_normals[q[3] as usize] * w[3])
                .normalize_or_zero();
            let final_p = p + n * bind.normal_offset;
            vtx.position = final_p.to_array();
            if n.length_squared() > 1e-6 {
                vtx.normal = n.to_array();
            }
        }
    }
}

fn compute_grid_normals(
    pts: &[Vec3],
    rows: usize,
    cols: usize,
    closed: bool,
    out: &mut [Vec3],
) {
    out.fill(Vec3::ZERO);
    let id = |r: usize, c: usize| -> usize { r * cols + (c % cols) };
    let c_max = if closed { cols } else { cols - 1 };
    for r in 0..rows - 1 {
        for c in 0..c_max {
            let a = id(r, c);
            let b = id(r + 1, c);
            let d = id(r, c + 1);
            let e = id(r + 1, c + 1);
            let n1 = (pts[b] - pts[a]).cross(pts[d] - pts[a]);
            out[a] += n1;
            out[b] += n1;
            out[d] += n1;
            let n2 = (pts[b] - pts[d]).cross(pts[e] - pts[d]);
            out[d] += n2;
            out[b] += n2;
            out[e] += n2;
        }
    }
    for n in out.iter_mut() {
        let len = n.length();
        if len > 1e-10 {
            *n /= len;
        } else {
            *n = Vec3::Z;
        }
    }
}

fn project_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> ([f32; 3], f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d00 = ab.dot(ab);
    let d01 = ab.dot(ac);
    let d11 = ac.dot(ac);
    let d20 = ap.dot(ab);
    let d21 = ap.dot(ac);
    let denom = d00 * d11 - d01 * d01;
    let (mut v, mut w) = if denom.abs() > 1e-12 {
        (
            (d11 * d20 - d01 * d21) / denom,
            (d00 * d21 - d01 * d20) / denom,
        )
    } else {
        (0.0, 0.0)
    };
    let mut u = 1.0 - v - w;
    u = u.clamp(0.0, 1.0);
    v = v.clamp(0.0, 1.0);
    w = w.clamp(0.0, 1.0);
    let sum = u + v + w;
    if sum > 1e-6 {
        u /= sum;
        v /= sum;
        w /= sum;
    } else {
        u = 1.0;
        v = 0.0;
        w = 0.0;
    }
    let q = a * u + b * v + c * w;
    ([u, v, w], p.distance_squared(q))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jiggle_bone_responds_to_parent_acceleration_and_settles() {
        let nodes = vec![
            NodeRest {
                parent: None,
                children: vec![1],
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
            NodeRest {
                parent: Some(0),
                children: Vec::new(),
                translation: Vec3::new(0.0, 0.1, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        ];
        let mut local_mats = vec![
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(0.0, 0.1, 0.0)),
        ];
        let mut world_mats = local_mats.clone();
        let raw = serde_json::json!({
            "extensions": {
                "WAYTUBER_jiggle": {
                    "specVersion": "0.1",
                    "bones": [{
                        "node": 1,
                        "length": 0.08,
                        "frequency": 4.0,
                        "damping": 0.45,
                        "inertia": 1.0,
                        "limitDegrees": 18.0,
                        "translate": 0.0
                    }]
                }
            }
        });
        let mut jiggles = parse_waytuber_jiggle(&raw, &nodes, &world_mats);
        assert_eq!(jiggles.len(), 1);
        step_jiggle_bones(1.0 / 30.0, &mut jiggles, &nodes, &mut local_mats, &mut world_mats);

        world_mats[0] = Mat4::from_translation(Vec3::new(0.05, 0.0, 0.0));
        step_jiggle_bones(1.0 / 30.0, &mut jiggles, &nodes, &mut local_mats, &mut world_mats);
        assert!(jiggles[0].offset.length() > 0.005);

        for _ in 0..90 {
            step_jiggle_bones(1.0 / 30.0, &mut jiggles, &nodes, &mut local_mats, &mut world_mats);
        }
        assert!(jiggles[0].offset.length() < 0.002);
    }
}
