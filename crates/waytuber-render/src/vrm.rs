use crate::arms::{ArmRig, Eyes, Rod, STILL, Swing, View};
use crate::constraints::{Constraint, parse_constraints};
use crate::darkroom::Darkroom;
use crate::extensions::{
    ClothSim, GpuStrandGroup, JiggleBone, StrandPipeline, parse_waytuber_cloth,
    parse_waytuber_jiggle, parse_waytuber_strands, step_jiggle_bones,
};
use crate::figure::{Figure, Gauge, Triangle};
use crate::framing::{Build, FOV_Y_DEG, Framing, Reached, Shot};
use crate::props::{Wearer, wrapped};
use crate::skull::Skull;
use crate::tongue::{CURLS, Flip, Tongue, bend};
use crate::wardrobe::{self, Wardrobe};
use crate::{AvatarBackend, FrameBuffer, HandsFromLens, RenderContext, RenderTimings};
use anyhow::{Context, Result, anyhow, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec2, Vec3};
use half::f16;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use waytuber_core::{GAZE_REACH, HandPose, Hold, Likeness, Look, ModelEntry, ModelKind, PoseOverride, Prop, Spot, TrackingFrame};
use wgpu::util::DeviceExt;

const PULLS: usize = 4;
const SETTLED: f32 = 1.0;
const MSAA_SAMPLES: u32 = 4;
pub(crate) const HOLDS: usize = 8;
const LINING: Vec3 = Vec3::new(0.16, 0.030, 0.028);
const LINING_ROOM: f32 = 1.7;
const LINING_FADE: f32 = 0.03;
const STIRRING_SPEED: f32 = 0.2;
const TRUNK_LAG: f32 = 0.09;
const LIMBS: [&str; 4] = ["leftUpperArm", "rightUpperArm", "leftUpperLeg", "rightUpperLeg"];
const LIPS: &[&str] = &["ou", "oh", "puckerl", "puckerr", "funnell", "funnelr", "mouthpucker", "mouthfunnel"];
const JAW: &[&str] = &["aa", "jaw", "jawopen"];
const OPENING: [&str; 4] = ["jaw", "close", "jawopen", "mouthclose"];
const HUMAN_JAW_DROP: f32 = 0.64;
const MOST_JAW_GAIN: f32 = 2.0;
const BROWS_UP: &[&str] = &["browinnerl", "browinnerr", "browouterl", "browouterr", "browinnerup", "browouterupleft", "browouterupright"];
const BROWS_DOWN: &[&str] = &["browdownl", "browdownr", "browdownleft", "browdownright"];
const LIVELY_BROWS: f32 = 0.26;
const FARTHEST_BROWS: f32 = 0.24;
const MOST_BROW_GAIN: f32 = 3.0;
const SMILES: &[&str] = &["smilel", "smiler", "mouthsmileleft", "mouthsmileright"];
const HUMAN_SMILE: f32 = 0.27;
const MOST_SMILE_GAIN: f32 = 2.4;
const CORNER_SHARE: f32 = 0.8;
const CHIN_SHARE: f32 = 0.5;
const PHILTRUM: f32 = 0.06;
const TONGUE: &[&str] = &["tongue", "tongueout"];
const TONGUE_SIDE: &[&str] = &["tongueside"];
const TONGUE_REST: &[&str] = &["tonguelift", "tonguefall"];
const AJAR: f32 = 0.35;
const LID_EDGE: f32 = 2.0;
const LIDS: &[&str] = &["blink", "blinkleft", "blinkright", "blinkl", "blinkr", "eyeblinkleft", "eyeblinkright"];

struct Cavity {
    middle: Vec3,
    half: Vec3,
}

impl Cavity {
    fn within(low: Vec3, high: Vec3) -> Self {
        Self {
            middle: (low + high) / 2.0,
            half: (high - low) / 2.0,
        }
    }

    fn tint(&self, at: Vec3, normal: Vec3) -> Vec3 {
        let inward = self.middle - at;
        if inward.dot(normal) <= 0.0 || inward.abs().cmpgt(self.half * LINING_ROOM).any() {
            return Vec3::ONE;
        }
        let deep = (self.half.z + inward.z) / LINING_FADE;
        Vec3::ONE.lerp(LINING, deep.clamp(0.0, 1.0))
    }
}

fn is_mouth(primitive: &gltf::Primitive) -> bool {
    primitive.material().name() == Some("Mouth") && primitive.material().double_sided()
}

const SHADER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    base_color: vec4<f32>,
    shade_color: vec4<f32>,
    light_dir: vec4<f32>,
    camera_pos: vec4<f32>,
    uv_transform: vec4<f32>,
    params: vec4<f32>,
    pbr_factors: vec4<f32>,
    emissive: vec4<f32>,
};

struct MorphEntry {
    pos_xy: u32,
    pos_z_target_tame: u32,
    nrm: u32,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(1) @binding(0)
var base_tex: texture_2d<f32>;

@group(1) @binding(1)
var normal_tex: texture_2d<f32>;

@group(1) @binding(2)
var mr_ao_tex: texture_2d<f32>;

@group(1) @binding(3)
var base_sampler: sampler;

@group(2) @binding(0)
var<storage, read> joints: array<mat4x4<f32>>;

@group(3) @binding(0)
var<storage, read> morph_offsets: array<u32>;

@group(3) @binding(1)
var<storage, read> morph_entries: array<MorphEntry>;

@group(3) @binding(2)
var<storage, read> morph_weights: array<f32>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joint_indices: vec4<u32>,
    @location(5) more_joint_indices: vec4<u32>,
    @location(6) joint_weights: vec4<f32>,
    @location(7) more_joint_weights: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) daylight: f32,
};

const MORPH_NORMAL_STEP: f32 = 1.0 / 511.0;
const MORPH_TARGET_BITS: u32 = 11u;
const MORPH_TAME_STEP: f32 = 1.0 / 31.0;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, in: VertexIn) -> VertexOut {
    var out: VertexOut;
    var pos = in.position;
    var nrm = in.normal;

    if (uniforms.params.y > 0.5) {
        let start = morph_offsets[vid];
        let end = morph_offsets[vid + 1u];
        for (var i = start; i < end; i = i + 1u) {
            let e = morph_entries[i];
            let full = morph_weights[extractBits(e.pos_z_target_tame, 16u, MORPH_TARGET_BITS)];
            let tame = f32(e.pos_z_target_tame >> (16u + MORPH_TARGET_BITS)) * MORPH_TAME_STEP;
            let w = full / (1.0 + tame * max(abs(full) - 1.0, 0.0));
            if (w != 0.0) {
                pos = pos + vec3<f32>(unpack2x16float(e.pos_xy), unpack2x16float(e.pos_z_target_tame).x) * w;
                let turned = bitcast<i32>(e.nrm);
                let packed = vec3<i32>(extractBits(turned, 0u, 11u), extractBits(turned, 11u, 11u), extractBits(turned, 22u, 10u));
                nrm = nrm + vec3<f32>(packed) * vec3<f32>(MORPH_NORMAL_STEP, MORPH_NORMAL_STEP, 2.0 * MORPH_NORMAL_STEP) * w * (1.0 - tame);
            }
        }
    }

    let skin_mat =
        in.joint_weights.x * joints[in.joint_indices.x] +
        in.joint_weights.y * joints[in.joint_indices.y] +
        in.joint_weights.z * joints[in.joint_indices.z] +
        in.joint_weights.w * joints[in.joint_indices.w] +
        in.more_joint_weights.x * joints[in.more_joint_indices.x] +
        in.more_joint_weights.y * joints[in.more_joint_indices.y] +
        in.more_joint_weights.z * joints[in.more_joint_indices.z] +
        in.more_joint_weights.w * joints[in.more_joint_indices.w];

    let skinned_pos = skin_mat * vec4<f32>(pos, 1.0);
    let skinned_nrm = (skin_mat * vec4<f32>(nrm, 0.0)).xyz;

    let world = uniforms.model * skinned_pos;
    out.clip_pos = uniforms.view_proj * world;
    out.world_pos = world.xyz;
    let n_world = (uniforms.model * vec4<f32>(skinned_nrm, 0.0)).xyz;
    out.world_normal = normalize(n_world + vec3<f32>(0.0, 0.0, 0.0001));
    out.uv = in.uv * uniforms.uv_transform.xy + uniforms.uv_transform.zw;
    out.color = in.color;
    let outward = (pos.z - uniforms.emissive.w) / 0.03 + 0.5;
    out.daylight = select(1.0, mix(0.5, 1.0, smoothstep(0.0, 1.0, outward)), uniforms.emissive.w > 0.0);
    return out;
}

const PI: f32 = 3.14159265359;
const FLESH_GLOW: vec3<f32> = vec3<f32>(0.11, 0.020, 0.018);

fn perturb_normal(n: vec3<f32>, p: vec3<f32>, uv: vec2<f32>, map_n: vec3<f32>, scale: f32) -> vec3<f32> {
    let dp1 = dpdx(p);
    let dp2 = dpdy(p);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let max_len = max(dot(t, t), dot(b, b));
    if (max_len < 1e-10) {
        return n;
    }
    let invmax = inverseSqrt(max_len);
    let tbn = mat3x3<f32>(t * invmax, b * invmax, n);
    let ts = normalize(vec3<f32>(map_n.xy * scale, max(map_n.z, 0.001)));
    return normalize(tbn * ts);
}

fn distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom + 1e-6);
}

fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k) + k + 1e-6);
    let gl = ndotl / (ndotl * (1.0 - k) + k + 1e-6);
    return gv * gl;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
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

fn eval_pbr_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
    skin_wrap: f32,
) -> vec3<f32> {
    let h = normalize(v + l);
    let raw_ndotl = dot(n, l);
    let ndotl = max(raw_ndotl, 0.0);
    let ndotv = max(dot(n, v), 0.001);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let d = distribution_ggx(ndoth, roughness);
    let g = geometry_smith(ndotv, max(ndotl, 0.001), roughness);
    let f = fresnel_schlick(vdoth, f0);

    let spec = (d * g * f) / (4.0 * ndotv * max(ndotl, 0.001) + 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);

    var diff_term = (kd * albedo / PI) * ndotl;
    if (skin_wrap > 0.0) {
        let wrap = clamp((raw_ndotl + 0.32) / 1.32, 0.0, 1.0);
        let scatter = max(wrap - ndotl, 0.0) * skin_wrap;
        diff_term = diff_term + (kd * albedo / PI) * scatter * vec3<f32>(1.0, 0.52, 0.38);
    }
    return (diff_term + spec * ndotl) * radiance;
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
fn fs_main(@builtin(front_facing) front_facing: bool, in: VertexOut) -> @location(0) vec4<f32> {
    let texel = textureSample(base_tex, base_sampler, in.uv);
    let albedo = texel * uniforms.base_color * in.color;
    let alpha_cutoff = uniforms.params.x;
    if (alpha_cutoff > 0.0 && albedo.a < alpha_cutoff) {
        discard;
    }

    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    let l = normalize(uniforms.light_dir.xyz);
    let v = normalize(uniforms.camera_pos.xyz - in.world_pos);
    n = n - 2.0 * min(dot(n, v), 0.0) * v;

    if (uniforms.pbr_factors.w >= 0.5) {
        let ndotl = dot(n, l);
        let toon = smoothstep(-0.12, 0.14, ndotl);
        let lit_col = albedo.rgb;
        let shadow_col = albedo.rgb * uniforms.shade_color.rgb;
        var shaded = mix(shadow_col, lit_col, toon);

        let fill = max(dot(n, normalize(vec3<f32>(-0.55, 0.25, 0.75 * sign(uniforms.light_dir.z)))), 0.0) * 0.12;
        let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.2) * 0.16;
        shaded = shaded + lit_col * fill + vec3<f32>(0.85, 0.90, 1.0) * fresnel + uniforms.emissive.rgb;
        return vec4<f32>(clamp(shaded, vec3<f32>(0.0), vec3<f32>(1.0)), albedo.a);
    }

    let normal_scale = uniforms.pbr_factors.z;
    if (normal_scale > 0.0) {
        let map_n = textureSample(normal_tex, base_sampler, in.uv).xyz * 2.0 - 1.0;
        n = perturb_normal(n, in.world_pos, in.uv, map_n, normal_scale);
    }

    let mr_ao = textureSample(mr_ao_tex, base_sampler, in.uv);
    let ao = mix(1.0, mr_ao.r, uniforms.params.z);
    let roughness = clamp(mr_ao.g * uniforms.pbr_factors.y, 0.045, 1.0);
    let metallic = clamp(mr_ao.b * uniforms.pbr_factors.x, 0.0, 1.0);

    let f0 = mix(vec3<f32>(0.04), albedo.rgb, metallic);
    let skin_wrap = (1.0 - metallic) * smoothstep(0.18, 0.45, roughness) * (1.0 - smoothstep(0.70, 0.95, roughness)) * 0.55;

    let z_sign = select(-1.0, 1.0, uniforms.light_dir.z >= 0.0);
    let key_l = normalize(vec3<f32>(0.40, 0.52, 0.75 * z_sign));
    let fill_l = normalize(vec3<f32>(-0.68, 0.24, 0.68 * z_sign));
    let rim_l = normalize(vec3<f32>(-0.32, 0.62, -0.72 * z_sign));

    var color = vec3<f32>(0.0);
    color = color + eval_pbr_light(n, v, key_l, vec3<f32>(2.05, 1.92, 1.78), albedo.rgb, metallic, roughness, f0, skin_wrap);
    color = color + eval_pbr_light(n, v, fill_l, vec3<f32>(0.68, 0.76, 0.92), albedo.rgb, metallic, roughness, f0, skin_wrap * 0.5);
    color = color + eval_pbr_light(n, v, rim_l, vec3<f32>(0.85, 0.90, 1.04), albedo.rgb, metallic, roughness, f0, 0.0);

    let ndotv = max(dot(n, v), 0.0);
    let k_s = fresnel_schlick(ndotv, f0) * (1.0 - roughness * 0.65);
    let k_d = (vec3<f32>(1.0) - k_s) * (1.0 - metallic);
    let diffuse_ibl = hemisphere_env(n) * albedo.rgb * k_d * 0.80;
    let r = reflect(-v, n);
    let spec_ibl = hemisphere_env(r) * k_s * mix(1.35, 0.25, roughness);
    color = (color + (diffuse_ibl + spec_ibl) * ao) * in.daylight + uniforms.emissive.rgb + FLESH_GLOW * (1.0 - in.daylight);

    return vec4<f32>(aces_filmic(color), albedo.a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub joint_indices: [u16; HOLDS],
    pub joint_weights: [u16; HOLDS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMorphEntry {
    pos: [f32; 3],
    target_idx: u32,
    nrm: [f32; 3],
    tame: f32,
}

const MORPH_NORMAL_STEP: f32 = 1.0 / 511.0;
const MORPH_TARGET_BITS: u32 = 11;
const MORPH_TAME_STEP: f32 = 1.0 / 31.0;

impl GpuMorphEntry {
    fn packed(&self) -> [u32; 3] {
        let [x, y, z] = self.pos.map(|by| u32::from(f16::from_f32(by).to_bits()));
        let fitted = |by: f32, step: f32, most: f32| (by / step).round().clamp(-most, most) as i32 as u32;
        let [right, up] = [0, 1].map(|axis| fitted(self.nrm[axis], MORPH_NORMAL_STEP, 1023.0) & 0x7ff);
        let ahead = fitted(self.nrm[2], 2.0 * MORPH_NORMAL_STEP, 511.0);
        let tame = (self.tame / MORPH_TAME_STEP).round() as u32;
        [x | y << 16, z | (self.target_idx | tame << MORPH_TARGET_BITS) << 16, right | up << 11 | ahead << 22]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Uniforms {
    pub view_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub base_color: [f32; 4],
    pub shade_color: [f32; 4],
    pub light_dir: [f32; 4],
    pub camera_pos: [f32; 4],
    pub uv_transform: [f32; 4],
    pub params: [f32; 4],
    pub pbr_factors: [f32; 4],
    pub emissive: [f32; 4],
}

#[derive(Clone)]
pub struct SharedGpu {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub opaque_pipeline: Arc<wgpu::RenderPipeline>,
    pub blend_pipeline: Arc<wgpu::RenderPipeline>,
    pub strand_pipeline: Arc<StrandPipeline>,
    pub uniform_layout: Arc<wgpu::BindGroupLayout>,
    pub texture_layout: Arc<wgpu::BindGroupLayout>,
    pub skin_layout: Arc<wgpu::BindGroupLayout>,
    pub morph_layout: Arc<wgpu::BindGroupLayout>,
    pub empty_morph_bg: Arc<wgpu::BindGroup>,
    pub sampler: Arc<wgpu::Sampler>,
    pub adapter_name: String,
}

impl SharedGpu {
    pub fn init() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            }))
        })
        .map_err(|e| anyhow!("no headless wgpu adapter found: {e}"))?;

        let info = adapter.get_info();
        let adapter_name = format!("wgpu ({} / {:?})", info.name, info.backend);

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("waytuber-device"),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            }))
            .map_err(|e| anyhow!("requesting wgpu device failed: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("waytuber-vrm-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("waytuber-uniform-layout"),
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

        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("waytuber-texture-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let skin_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("waytuber-skin-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let morph_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("waytuber-morph-layout"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("waytuber-pipeline-layout"),
            bind_group_layouts: &[
                Some(&uniform_layout),
                Some(&texture_layout),
                Some(&skin_layout),
                Some(&morph_layout),
            ],
            immediate_size: 0,
        });

        let build_pipeline = |label: &str, blend: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 0,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 12,
                                shader_location: 1,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 24,
                                shader_location: 2,
                                format: wgpu::VertexFormat::Float32x2,
                            },
                            wgpu::VertexAttribute {
                                offset: 32,
                                shader_location: 3,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 48,
                                shader_location: 4,
                                format: wgpu::VertexFormat::Uint16x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 56,
                                shader_location: 5,
                                format: wgpu::VertexFormat::Uint16x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 64,
                                shader_location: 6,
                                format: wgpu::VertexFormat::Unorm16x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 72,
                                shader_location: 7,
                                format: wgpu::VertexFormat::Unorm16x4,
                            },
                        ],
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        blend: if blend {
                            Some(wgpu::BlendState::ALPHA_BLENDING)
                        } else {
                            None
                        },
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
                    depth_write_enabled: Some(!blend),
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
            })
        };

        let opaque_pipeline = build_pipeline("waytuber-vrm-opaque", false);
        let blend_pipeline = build_pipeline("waytuber-vrm-blend", true);
        let strand_pipeline = StrandPipeline::new(&device, &skin_layout);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("waytuber-linear-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let dummy_offsets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-empty-morph-offsets"),
            contents: bytemuck::cast_slice(&[0u32, 0u32]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_entries = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-empty-morph-entries"),
            contents: bytemuck::bytes_of(&GpuMorphEntry::zeroed().packed()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-empty-morph-weights"),
            contents: bytemuck::cast_slice(&[0.0f32]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let empty_morph_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waytuber-empty-morph-bg"),
            layout: &morph_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dummy_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy_entries.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dummy_weights.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            opaque_pipeline: Arc::new(opaque_pipeline),
            blend_pipeline: Arc::new(blend_pipeline),
            strand_pipeline: Arc::new(strand_pipeline),
            uniform_layout: Arc::new(uniform_layout),
            texture_layout: Arc::new(texture_layout),
            skin_layout: Arc::new(skin_layout),
            morph_layout: Arc::new(morph_layout),
            empty_morph_bg: Arc::new(empty_morph_bg),
            sampler: Arc::new(sampler),
            adapter_name,
        })
    }

    pub(crate) fn uniform_bind_group(&self, uniforms: &Uniforms) -> wgpu::BindGroup {
        let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("waytuber-prop-ubuf"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waytuber-prop-ubg"),
            layout: &self.uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        })
    }

    pub(crate) fn upload_texture_view(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> wgpu::TextureView {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("waytuber-material-tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    pub(crate) fn create_material_bind_group(
        &self,
        base_view: &wgpu::TextureView,
        normal_view: &wgpu::TextureView,
        mr_ao_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waytuber-material-bg"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(mr_ao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    fn create_morph_buffers(
        &self,
        offsets: &[u32],
        entries: &[GpuMorphEntry],
        target_count: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let offsets_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("waytuber-morph-offsets"),
                contents: bytemuck::cast_slice(offsets),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let entries_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("waytuber-morph-entries"),
                contents: bytemuck::cast_slice(&entries.iter().map(GpuMorphEntry::packed).collect::<Vec<_>>()),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let init_weights = vec![0.0f32; target_count.max(1)];
        let weights_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("waytuber-morph-weights"),
                contents: bytemuck::cast_slice(&init_weights),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waytuber-morph-bg"),
            layout: &self.morph_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: offsets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: entries_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weights_buf.as_entire_binding(),
                },
            ],
        });
        (weights_buf, bg)
    }

    fn create_skin_buffer(&self, count: usize) -> (wgpu::Buffer, wgpu::BindGroup) {
        let mats = vec![Mat4::IDENTITY.to_cols_array_2d(); count.max(1)];
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("waytuber-skin-joints"),
                contents: bytemuck::cast_slice(&mats),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waytuber-skin-bg"),
            layout: &self.skin_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        (buffer, bg)
    }
}

struct OffscreenTarget {
    width: u32,
    height: u32,
    msaa_color_view: wgpu::TextureView,
    resolve_view: wgpu::TextureView,
    resolve_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    darkroom: Darkroom,
}

impl OffscreenTarget {
    fn new(gpu: &SharedGpu, width: u32, height: u32) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let msaa_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("waytuber-msaa-color"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let msaa_color_view = msaa_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let resolve_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("waytuber-resolve-color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let resolve_view = resolve_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("waytuber-offscreen-depth"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            width,
            height,
            msaa_color_view,
            resolve_view,
            resolve_texture,
            depth_view,
            darkroom: Darkroom::new(&gpu.device, width, height),
        }
    }
}

#[derive(Clone)]
struct MorphBinding {
    node_index: usize,
    mesh_index: usize,
    target_index: usize,
    weight_scale: f32,
}

#[derive(Clone)]
struct TexTransformBinding {
    material_index: usize,
    offset: [f32; 2],
    scale: [f32; 2],
}

pub(crate) struct NodeRest {
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

#[derive(Clone)]
pub(crate) enum SpringColliderShape {
    Sphere { offset: Vec3, radius: f32 },
    Capsule { offset: Vec3, tail: Vec3, radius: f32 },
}

#[derive(Clone)]
pub(crate) struct SpringCollider {
    pub node: usize,
    pub shape: SpringColliderShape,
}

struct SpringJointState {
    node: usize,
    hit_radius: f32,
    stiffness: f32,
    gravity_power: f32,
    gravity_dir: Vec3,
    drag_force: f32,
    bone_axis: Vec3,
    bone_length: f32,
    current_tail: Vec3,
    prev_tail: Vec3,
}

struct SpringChain {
    center_node: Option<usize>,
    colliders: Vec<usize>,
    joints: Vec<SpringJointState>,
    root_at: Option<Vec3>,
}

impl SpringChain {
    fn carry(&mut self, world_mats: &[Mat4], most: f32) {
        let Some(root) = self.joints.first().filter(|_| self.center_node.is_none()) else { return };
        let at = world_mats[root.node].w_axis.truncate();
        let travel = self.root_at.replace(at).map_or(Vec3::ZERO, |before| at - before);
        let carried = travel - travel.clamp_length_max(most);
        for joint in &mut self.joints {
            joint.current_tail += carried;
            joint.prev_tail += carried;
        }
    }
}

struct GpuSkin {
    joints: Vec<usize>,
    inverse_bind_matrices: Vec<Mat4>,
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    scratch: Vec<[[f32; 4]; 4]>,
    mats: Vec<Mat4>,
}

struct GpuMorph {
    target_count: usize,
    last_weights: Vec<f32>,
    weights_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GpuMorph {
    fn of(gpu: &SharedGpu, moved: &[Vec<GpuMorphEntry>], target_count: usize) -> Option<Self> {
        let entries = moved.concat();
        if entries.is_empty() {
            return None;
        }
        let mut offsets = vec![0u32];
        offsets.extend(moved.iter().scan(0, |end, list| {
            *end += list.len() as u32;
            Some(*end)
        }));
        let (weights_buffer, bind_group) = gpu.create_morph_buffers(&offsets, &entries, target_count);
        Some(Self { target_count, last_weights: vec![0.0; target_count], weights_buffer, bind_group })
    }
}

struct Mouth {
    primitive: usize,
    points: Vec<(Vec3, Vec3)>,
    faces: Vec<[usize; 3]>,
    pushed: Vec<Vec3>,
    aside: f32,
    places: Vec<Mat4>,
    entries: Vec<Vec<GpuMorphEntry>>,
    targets: usize,
    out: usize,
    side: Option<usize>,
    rest: Vec<usize>,
}

struct Brows {
    gain: f32,
    most: f32,
}

impl Brows {
    const AS_MODELLED: Self = Self { gain: 1.0, most: f32::INFINITY };

    fn moved(&self, weight: f32) -> f32 {
        if self.most.is_finite() { self.most * (1.0 - (-self.gain * weight / self.most).exp()) } else { weight }
    }
}

struct Smile {
    gain: f32,
    eager: f32,
}

impl Smile {
    fn moved(&self, weight: f32) -> f32 {
        let eased = if weight < 1.0 { 1.0 - (1.0 - weight).powf(self.eager) } else { weight };
        self.gain * eased
    }
}

fn hanging_corners(smiled: &[(Vec3, f32)], jaw: &[(Vec3, f32)], facing: f32) -> f32 {
    let most = |moved: &[(Vec3, f32)]| moved.iter().map(|&(_, by)| by).fold(0.0, f32::max);
    let (widest, lowest) = (most(smiled) * CORNER_SHARE, most(jaw) * CHIN_SHARE);
    let corners = || smiled.iter().filter(|&&(_, by)| by > widest).map(|&(at, _)| at);
    let [left, right] = corners().fold([f32::MAX, f32::MIN], |[left, right], at| [left.min(at.x), right.max(at.x)]);
    let corner = corners().sum::<Vec3>() / corners().count() as f32;
    let central = |at: Vec3| (at.x - left.midpoint(right)).abs() < (right - left) * PHILTRUM;
    let lip = jaw
        .iter()
        .filter(|&&(at, by)| by > lowest && central(at) && (at.z - corner.z) * facing > 0.0)
        .map(|&(at, _)| at.y - corner.y);
    lip.fold(0.0, f32::max)
}

struct Lick {
    node: usize,
    mesh: usize,
    out: usize,
    side: Option<usize>,
    rest: Vec<usize>,
    curls: usize,
}

struct GpuPrimitive {
    node_index: usize,
    mesh_index: usize,
    material_index: Option<usize>,
    skin_index: Option<usize>,
    morph: Option<GpuMorph>,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    uniform_buffer: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    texture_bg_idx: usize,
    base_color: [f32; 4],
    shade_color: [f32; 4],
    emissive: [f32; 4],
    pbr_factors: [f32; 4],
    ao_strength: f32,
    alpha_cutoff: f32,
    is_blend: bool,
    hidden: bool,
    cloth_driven: bool,
}

pub struct VrmAvatar {
    info: ModelEntry,
    gpu: SharedGpu,
    target: Option<OffscreenTarget>,
    nodes: Vec<NodeRest>,
    topo_order: Vec<usize>,
    rest_world_rot: Vec<Quat>,
    local_mats: Vec<Mat4>,
    world_mats: Vec<Mat4>,
    bone_rot_state: HashMap<usize, Quat>,
    spring_colliders: Vec<SpringCollider>,
    spring_chains: Vec<SpringChain>,
    constraints: Vec<Constraint>,
    jiggle_bones: Vec<JiggleBone>,
    cloth_sims: Vec<ClothSim>,
    strand_groups: Vec<GpuStrandGroup>,
    strand_density: f32,
    skins: Vec<GpuSkin>,
    identity_skin_bg: wgpu::BindGroup,
    primitives: Vec<GpuPrimitive>,
    textures: Vec<wgpu::BindGroup>,
    human_bones: HashMap<String, usize>,
    expression_bindings: BTreeMap<String, Vec<MorphBinding>>,
    licks: Vec<Lick>,
    flip: Flip,
    tex_transform_bindings: BTreeMap<String, Vec<TexTransformBinding>>,
    framing: Framing,
    head_at_rest: Vec3,
    eyes: Option<Eyes>,
    figure: Figure,
    wardrobe: Wardrobe,
    toon: bool,
    eye_turn: f32,
    trunk: [Vec3; 2],
    arms: [Option<ArmRig>; 2],
    swings: [Swing; 2],
    hung: [Quat; 2],
    jaw_gain: f32,
    smile: Smile,
    brows: Brows,
    facing_z_sign: f32,
    is_vrm1: bool,
    last_timings: RenderTimings,
}

impl VrmAvatar {
    pub fn load(path: &Path, kind: ModelKind, gpu: SharedGpu) -> Result<Self> {
        let (document, buffers, images) = gltf::import(path)
            .with_context(|| format!("importing glTF/VRM model {}", path.display()))?;

        let default_base_view =
            gpu.upload_texture_view(&[255, 255, 255, 255], 1, 1, wgpu::TextureFormat::Rgba8UnormSrgb);
        let default_normal_view =
            gpu.upload_texture_view(&[128, 128, 255, 255], 1, 1, wgpu::TextureFormat::Rgba8Unorm);
        let default_mr_ao_view =
            gpu.upload_texture_view(&[255, 255, 255, 255], 1, 1, wgpu::TextureFormat::Rgba8Unorm);

        let mut srgb_views: HashMap<usize, wgpu::TextureView> = HashMap::new();
        let mut linear_views: HashMap<usize, wgpu::TextureView> = HashMap::new();
        let mut packed_mr_ao_views: HashMap<(Option<usize>, Option<usize>), wgpu::TextureView> =
            HashMap::new();
        let mut material_bg_cache: HashMap<(Option<usize>, Option<usize>, Option<usize>, Option<usize>), usize> =
            HashMap::new();
        let mut textures: Vec<wgpu::BindGroup> = Vec::new();

        let raw_json: serde_json::Value = read_raw_gltf_json(path)?;
        let (
            human_bones,
            mut expression_bindings,
            tex_transform_bindings,
            vrm_name,
            is_vrm1,
            material_shades,
            mtoon_materials,
        ) = parse_vrm_metadata(&raw_json, &document);

        let node_count = document.nodes().len();
        let mut nodes: Vec<NodeRest> = (0..node_count)
            .map(|_| NodeRest {
                parent: None,
                children: Vec::new(),
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            })
            .collect();

        for node in document.nodes() {
            let (t, r, s) = node.transform().decomposed();
            nodes[node.index()].translation = Vec3::from_array(t);
            nodes[node.index()].rotation = Quat::from_xyzw(r[0], r[1], r[2], r[3]);
            nodes[node.index()].scale = Vec3::from_array(s);
            for child in node.children() {
                nodes[node.index()].children.push(child.index());
                nodes[child.index()].parent = Some(node.index());
            }
        }

        let topo_order = compute_topo_order(&nodes);
        let mut local_mats = vec![Mat4::IDENTITY; node_count];
        let mut world_mats = vec![Mat4::IDENTITY; node_count];
        let mut rest_world_rot = vec![Quat::IDENTITY; node_count];
        for &idx in &topo_order {
            let local = Mat4::from_scale_rotation_translation(
                nodes[idx].scale,
                nodes[idx].rotation,
                nodes[idx].translation,
            );
            local_mats[idx] = local;
            world_mats[idx] = match nodes[idx].parent {
                Some(p) => world_mats[p] * local,
                None => local,
            };
            rest_world_rot[idx] = match nodes[idx].parent {
                Some(p) => (rest_world_rot[p] * nodes[idx].rotation).normalize(),
                None => nodes[idx].rotation.normalize(),
            };
        }

        let extensions_enabled = std::env::var("WAYTUBER_EXTENSIONS")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(true);
        let strand_density = std::env::var("WAYTUBER_STRAND_DENSITY")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.1, 1.0);

        let (spring_colliders, spring_collider_groups) =
            parse_spring_colliders(&raw_json, &world_mats);
        let (mut cloth_sims, replaced_springs) = if extensions_enabled {
            parse_waytuber_cloth(&raw_json, &buffers, &spring_collider_groups)
        } else {
            (Vec::new(), HashSet::new())
        };
        let spring_chains = parse_spring_chains(
            &raw_json,
            &nodes,
            &world_mats,
            &spring_collider_groups,
            &replaced_springs,
        );
        let constraints = parse_constraints(&raw_json, &nodes);
        let jiggle_bones = if extensions_enabled {
            parse_waytuber_jiggle(&raw_json, &nodes, &world_mats)
        } else {
            Vec::new()
        };
        let (strand_groups, replaced_strand_nodes) = if extensions_enabled {
            parse_waytuber_strands(&raw_json, &buffers, &gpu.device, &gpu.strand_pipeline)
        } else {
            (Vec::new(), HashSet::new())
        };
        let cloth_node_set: HashSet<usize> = cloth_sims.iter().map(|c| c.node_index).collect();

        let (_, identity_skin_bg) = gpu.create_skin_buffer(1);
        let mut skins = Vec::new();
        for skin in document.skins() {
            let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
            let reader = skin.reader(|b| Some(&buffers[b.index()]));
            let ibms: Vec<Mat4> = reader
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
            let (buffer, bind_group) = gpu.create_skin_buffer(joints.len());
            let scratch = vec![Mat4::IDENTITY.to_cols_array_2d(); joints.len().max(1)];
            let mats = vec![Mat4::IDENTITY; joints.len().max(1)];
            skins.push(GpuSkin {
                joints,
                inverse_bind_matrices: ibms,
                buffer,
                bind_group,
                scratch,
                mats,
            });
        }

        let facing_z_sign = if kind == ModelKind::Vrm && !is_vrm1 {
            -1.0
        } else {
            1.0
        };
        let eye_nodes = ["leftEye", "rightEye"].map(|bone| human_bones.get(bone).copied());
        let eye_above = |node: usize| {
            std::iter::successors(Some(node), |&node| nodes[node].parent)
                .find(|&node| eye_nodes.contains(&Some(node)))
        };
        let mut eye_depth = 0.0f32;
        let at_rest = View {
            world: &world_mats,
            rest: &rest_world_rot,
            camera: Vec3::ZERO,
            facing: facing(facing_z_sign),
        };
        let shoulders_at = ["leftUpperArm", "rightUpperArm"].map(|bone| human_bones.get(bone).copied());
        let on_arm = |node: usize| std::iter::successors(nodes[node].parent, |&node| nodes[node].parent).any(|node| shoulders_at.contains(&Some(node)));
        let apart = |a: usize, b: usize| at_rest.at(a).distance(at_rest.at(b));
        let (leaders, mimics): (Vec<_>, Vec<_>) = constraints
            .iter()
            .filter_map(|constraint| Some((constraint.node, constraint.leader(&nodes)?)))
            .filter(|&(node, _)| !on_arm(node))
            .partition(|&(node, leader)| nodes[leader].parent.is_none_or(|above| apart(node, leader) < apart(leader, above)));
        let leaders: HashMap<usize, usize> = leaders.into_iter().collect();
        let carried_by = |node: usize| leaders.get(&node).copied().or(nodes[node].parent);
        let loose: HashSet<usize> = spring_chains
            .iter()
            .flat_map(|chain| chain.joints.iter().map(|joint| joint.node))
            .chain(LIMBS.iter().filter_map(|limb| human_bones.get(*limb).copied()))
            .chain(mimics.into_iter().map(|(node, _)| node))
            .collect();
        let hind = ["leftUpperLeg", "rightUpperLeg"].map(|bone| human_bones.get(bone).copied());
        let head = human_bones.get("head").copied();
        let mut gauge = Gauge::default();
        let mut brow_travel = 0.0f32;
        let mut smiled: Vec<(Vec3, f32)> = Vec::new();
        let mut mouths: Vec<Mouth> = Vec::new();
        let mut lickable: Vec<(Triangle, usize, usize)> = Vec::new();
        let mut lids = Vec::new();
        let mut tips: HashMap<usize, Vec<Vec3>> = HashMap::new();

        let mut primitives = Vec::new();
        let mut cloth_initial_vertices: HashMap<usize, Vec<Vertex>> = HashMap::new();
        let mut min_bound = Vec3::splat(f32::MAX);
        let mut max_bound = Vec3::splat(f32::MIN);

        for node in document.nodes() {
            let Some(mesh) = node.mesh() else {
                continue;
            };
            let world = world_mats[node.index()];
            let skin_index = node.skin().map(|s| s.index());

            let target_names = extract_target_names(&mesh);
            for (t_idx, t_name) in target_names.iter().enumerate() {
                let norm = normalize_expression_name(t_name);
                expression_bindings
                    .entry(norm)
                    .or_default()
                    .push(MorphBinding {
                        node_index: node.index(),
                        mesh_index: mesh.index(),
                        target_index: t_idx,
                        weight_scale: 1.0,
                    });
            }

            for primitive in mesh.primitives() {
                let reader = primitive.reader(|b| Some(&buffers[b.index()]));
                let Some(pos_iter) = reader.read_positions() else {
                    continue;
                };
                let base_positions: Vec<[f32; 3]> = pos_iter.collect();
                if base_positions.is_empty() {
                    continue;
                }

                let base_normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|it| it.collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0, 1.0]; base_positions.len()]);

                let uvs: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|c| c.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; base_positions.len()]);

                let mut colors: Vec<[f32; 4]> = reader
                    .read_colors(0)
                    .map(|c| c.into_rgba_f32().collect())
                    .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; base_positions.len()]);

                let sets = (0..HOLDS as u32 / 4)
                    .map_while(|set| Some(reader.read_joints(set)?.into_u16().zip(reader.read_weights(set)?.into_f32())));
                let (joint_indices, joint_weights) = skinned_by(sets, base_positions.len());

                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|it| it.into_u32().collect())
                    .unwrap_or_else(|| (0..base_positions.len() as u32).collect());

                let mut per_vert_morphs: Vec<Vec<GpuMorphEntry>> =
                    vec![Vec::new(); base_positions.len()];
                let mut morph_target_count = 0usize;
                for (t_idx, (pos_delta, nrm_delta, _)) in reader.read_morph_targets().enumerate() {
                    morph_target_count = t_idx + 1;
                    let nrm_vec: Option<Vec<[f32; 3]>> = nrm_delta.map(|it| it.collect());
                    if let Some(pos_iter) = pos_delta {
                        for (v_idx, dp) in pos_iter.enumerate() {
                            let dn = nrm_vec
                                .as_ref()
                                .and_then(|nv| nv.get(v_idx).copied())
                                .unwrap_or([0.0, 0.0, 0.0]);
                            let p2 = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
                            let n2 = dn[0] * dn[0] + dn[1] * dn[1] + dn[2] * dn[2];
                            if p2 > 1e-12 || n2 > 1e-12 {
                                per_vert_morphs[v_idx].push(GpuMorphEntry {
                                    pos: dp,
                                    target_idx: t_idx as u32,
                                    nrm: dn,
                                    tame: 0.0,
                                });
                            }
                        }
                    } else if let Some(nv) = nrm_vec {
                        for (v_idx, dn) in nv.into_iter().enumerate() {
                            let n2 = dn[0] * dn[0] + dn[1] * dn[1] + dn[2] * dn[2];
                            if n2 > 1e-12 {
                                per_vert_morphs[v_idx].push(GpuMorphEntry {
                                    pos: [0.0, 0.0, 0.0],
                                    target_idx: t_idx as u32,
                                    nrm: dn,
                                    tame: 0.0,
                                });
                            }
                        }
                    }
                }
                ensure!(morph_target_count <= 1 << MORPH_TARGET_BITS, "a mesh has {morph_target_count} blend shapes");
                let [brows, targets @ ..] = [BROWS_DOWN, LIPS, JAW, LIDS, BROWS_UP, SMILES].map(|names| -> HashSet<usize> {
                    let bound = names.iter().filter_map(|name| expression_bindings.get(*name)).flatten();
                    bound
                        .filter(|binding| binding.mesh_index == mesh.index())
                        .map(|binding| binding.target_index)
                        .collect()
                });
                let moved_most: Vec<[Vec3; 5]> = per_vert_morphs
                    .iter()
                    .map(|entries| {
                        targets.each_ref().map(|targets| {
                            entries
                                .iter()
                                .filter(|entry| targets.contains(&(entry.target_idx as usize)))
                                .map(|entry| Vec3::from_array(entry.pos))
                                .fold(Vec3::ZERO, |most, by| if by.length() > most.length() { by } else { most })
                        })
                    })
                    .collect();
                let lids_drop = moved_most.iter().map(|most| most[2].length()).fold(0.0, f32::max);
                for (entries, most) in per_vert_morphs.iter_mut().zip(&moved_most).filter(|_| lids_drop > 0.0) {
                    let lid = (LID_EDGE * most[2].length() / lids_drop).min(1.0);
                    entries.iter_mut().filter(|entry| brows.contains(&(entry.target_idx as usize))).for_each(|entry| entry.tame = lid);
                }
                let own_target = |names: &[&str]| {
                    names.iter().find_map(|name| target_names.iter().position(|own| normalize_expression_name(own) == *name))
                };
                let tongue = own_target(TONGUE);
                let moved_by = |target: Option<usize>, k: usize| {
                    let entry = per_vert_morphs[k].iter().find(|entry| Some(entry.target_idx as usize) == target);
                    entry.map_or([Vec3::ZERO; 2], |entry| [entry.pos, entry.nrm].map(Vec3::from_array))
                };
                let morph = GpuMorph::of(&gpu, &per_vert_morphs, morph_target_count);

                for p in &base_positions {
                    let wp = world.transform_point3(Vec3::from_array(*p));
                    min_bound = min_bound.min(wp);
                    max_bound = max_bound.max(wp);
                }

                let mut placed = Vec::with_capacity(base_positions.len());
                let mut places = Vec::with_capacity(base_positions.len());
                for (k, position) in base_positions.iter().enumerate() {
                    let (carrier, place, firm) = match skin_index {
                        Some(skin) => {
                            let (joint, firm) = holder(&joint_indices[k], &joint_weights[k]);
                            let bone = skins[skin].joints[joint];
                            (bone, world_mats[bone] * skins[skin].inverse_bind_matrices[joint], firm)
                        }
                        None => (node.index(), world, true),
                    };
                    if let Some(eye) = eye_above(carrier) {
                        let gap = place.transform_point3(Vec3::from_array(*position)) - world_mats[eye].w_axis.truncate();
                        eye_depth = eye_depth.max(gap.z * facing_z_sign);
                    }
                    let at = place.transform_point3(Vec3::from_array(*position));
                    if firm {
                        tips.entry(carrier).or_default().push(at);
                    }
                    placed.push((carrier, at));
                    places.push(place);
                }
                for (&(_, at), &[lips, jaw, lid, brow, smile]) in placed.iter().zip(&moved_most) {
                    brow_travel = brow_travel.max(world.transform_vector3(brow).length());
                    smiled.extend((smile != Vec3::ZERO).then_some((at, world.transform_vector3(smile).length())));
                    gauge.lips.extend((lips != Vec3::ZERO).then_some((at, lips.length())));
                    gauge.jaw.extend((jaw != Vec3::ZERO).then_some((at, jaw.length())));
                    lids.extend((lid != Vec3::ZERO).then_some((at + world.transform_vector3(lid) / 2.0, lid.length())));
                }
                let moved = |target: Option<usize>| -> Vec<Vec3> {
                    places.iter().enumerate().map(|(k, place)| place.transform_vector3(moved_by(target, k)[0])).collect()
                };
                let pushed = moved(tongue);
                let licked: Vec<Vec3> = (0..placed.len())
                    .map(|k| placed[k].1 + pushed[k] + places[k].transform_vector3(moved_most[k][1] * AJAR))
                    .collect();
                if let Some(out) = tongue {
                    let normals = places.iter().zip(&base_normals).enumerate().map(|(k, (place, &normal))| {
                        place.transform_vector3(Vec3::from_array(normal) + moved_by(tongue, k)[1])
                    });
                    let side = own_target(TONGUE_SIDE);
                    mouths.push(Mouth {
                        primitive: primitives.len(),
                        points: licked.iter().copied().zip(normals).collect(),
                        faces: indices.chunks_exact(3).map(|face| [0, 1, 2].map(|k| face[k] as usize)).collect(),
                        pushed,
                        aside: moved(side).iter().map(|by| by.x).sum(),
                        places,
                        entries: per_vert_morphs.clone(),
                        targets: morph_target_count,
                        out,
                        side,
                        rest: TONGUE_REST.iter().filter_map(|name| own_target(&[*name])).collect(),
                    });
                }
                for triangle in indices.chunks_exact(3) {
                    let corners = [0, 1, 2].map(|k| placed[triangle[k] as usize]);
                    let mut above = std::iter::successors(Some(corners[0].0), |&node| carried_by(node));
                    let flesh = match above.find(|node| loose.contains(node) || Some(*node) == head) {
                        Some(node) if Some(node) == head => &mut gauge.head,
                        Some(_) if above.any(|node| Some(node) == head) => &mut gauge.hair,
                        Some(node) => {
                            let flesh = if hind.contains(&Some(node)) { &mut gauge.legs } else { &mut gauge.rest };
                            flesh.push(corners.map(|(_, at)| at));
                            continue;
                        }
                        None => &mut gauge.trunk,
                    };
                    lickable.push(([0, 1, 2].map(|k| licked[triangle[k] as usize]), triangle[0] as usize, primitives.len()));
                    flesh.push(corners.map(|(_, at)| at));
                }

                let mat = primitive.material();
                if let Some(mouth) = mesh.primitives().find(is_mouth)
                    && !is_mouth(&primitive)
                {
                    let bounds = mouth.bounding_box();
                    let cavity = Cavity::within(Vec3::from(bounds.min), Vec3::from(bounds.max));
                    for ((color, position), normal) in colors.iter_mut().zip(&base_positions).zip(&base_normals) {
                        let tint = cavity.tint(Vec3::from(*position), Vec3::from(*normal));
                        color[..3].iter_mut().zip(tint.to_array()).for_each(|(c, tint)| *c *= tint);
                    }
                }

                let vertices: Vec<Vertex> = (0..base_positions.len())
                    .map(|i| Vertex {
                        position: base_positions[i],
                        normal: base_normals[i],
                        uv: uvs[i],
                        color: colors[i],
                        joint_indices: joint_indices[i],
                        joint_weights: joint_weights[i],
                    })
                    .collect();

                let vertex_buffer =
                    gpu.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("waytuber-vbuf"),
                            contents: bytemuck::cast_slice(&vertices),
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        });
                let index_buffer =
                    gpu.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("waytuber-ibuf"),
                            contents: bytemuck::cast_slice(&indices),
                            usage: wgpu::BufferUsages::INDEX,
                        });

                let material_index = mat.index();
                let pbr = mat.pbr_metallic_roughness();
                let base_color = pbr.base_color_factor();
                let shade_color = material_index
                    .and_then(|mi| material_shades.get(&mi).copied())
                    .unwrap_or([0.78, 0.74, 0.80, 1.0]);
                let is_mtoon = material_index
                    .map(|mi| mtoon_materials.contains(&mi))
                    .unwrap_or(false);
                let em = mat.emissive_factor();
                let cavity = if is_mouth(&primitive) {
                    primitive.bounding_box().max[2]
                } else {
                    0.0
                };
                let emissive = [em[0], em[1], em[2], cavity];
                let (alpha_cutoff, is_blend) = match mat.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => (0.0, false),
                    gltf::material::AlphaMode::Mask => (mat.alpha_cutoff().unwrap_or(0.5), false),
                    gltf::material::AlphaMode::Blend => (0.0, true),
                };

                let base_img_idx = pbr.base_color_texture().map(|info| info.texture().source().index());
                let normal_tex_info = mat.normal_texture();
                let normal_img_idx = normal_tex_info.as_ref().map(|info| info.texture().source().index());
                let normal_scale = normal_tex_info.as_ref().map(|info| info.scale()).unwrap_or(0.0);
                let mr_img_idx = pbr
                    .metallic_roughness_texture()
                    .map(|info| info.texture().source().index());
                let ao_tex_info = mat.occlusion_texture();
                let ao_img_idx = ao_tex_info.as_ref().map(|info| info.texture().source().index());
                let ao_strength = ao_tex_info.as_ref().map(|info| info.strength()).unwrap_or(1.0);

                let tex_key = (base_img_idx, normal_img_idx, mr_img_idx, ao_img_idx);
                let texture_bg_idx = if let Some(&cached) = material_bg_cache.get(&tex_key) {
                    cached
                } else {
                    if let Some(bi) = base_img_idx {
                        srgb_views.entry(bi).or_insert_with(|| {
                            let rgba = gltf_image_to_rgba(&images[bi]);
                            gpu.upload_texture_view(
                                &rgba,
                                images[bi].width,
                                images[bi].height,
                                wgpu::TextureFormat::Rgba8UnormSrgb,
                            )
                        });
                    }
                    if let Some(ni) = normal_img_idx {
                        linear_views.entry(ni).or_insert_with(|| {
                            let rgba = gltf_image_to_rgba(&images[ni]);
                            gpu.upload_texture_view(
                                &rgba,
                                images[ni].width,
                                images[ni].height,
                                wgpu::TextureFormat::Rgba8Unorm,
                            )
                        });
                    }
                    match (mr_img_idx, ao_img_idx) {
                        (None, None) => {}
                        (Some(m), Some(a)) if m == a => {
                            linear_views.entry(m).or_insert_with(|| {
                                let rgba = gltf_image_to_rgba(&images[m]);
                                gpu.upload_texture_view(
                                    &rgba,
                                    images[m].width,
                                    images[m].height,
                                    wgpu::TextureFormat::Rgba8Unorm,
                                )
                            });
                        }
                        (m, a) => {
                            packed_mr_ao_views.entry((m, a)).or_insert_with(|| {
                                let (rgba, w, h) = pack_mr_ao_textures(&images, m, a);
                                gpu.upload_texture_view(&rgba, w, h, wgpu::TextureFormat::Rgba8Unorm)
                            });
                        }
                    }
                    let base_view_ref = base_img_idx
                        .and_then(|bi| srgb_views.get(&bi))
                        .unwrap_or(&default_base_view);
                    let normal_view_ref = normal_img_idx
                        .and_then(|ni| linear_views.get(&ni))
                        .unwrap_or(&default_normal_view);
                    let mr_ao_view_ref = match (mr_img_idx, ao_img_idx) {
                        (None, None) => &default_mr_ao_view,
                        (Some(m), Some(a)) if m == a => {
                            linear_views.get(&m).unwrap_or(&default_mr_ao_view)
                        }
                        (m, a) => packed_mr_ao_views.get(&(m, a)).unwrap_or(&default_mr_ao_view),
                    };
                    let idx = textures.len();
                    textures.push(gpu.create_material_bind_group(
                        base_view_ref,
                        normal_view_ref,
                        mr_ao_view_ref,
                    ));
                    material_bg_cache.insert(tex_key, idx);
                    idx
                };

                let pbr_factors = [
                    pbr.metallic_factor(),
                    pbr.roughness_factor(),
                    normal_scale,
                    if is_mtoon { 1.0 } else { 0.0 },
                ];

                let init_uniform = Uniforms {
                    view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                    model: world.to_cols_array_2d(),
                    base_color,
                    shade_color,
                    light_dir: [0.35, 0.55, 0.75, 0.0],
                    camera_pos: [0.0, 1.35, 0.9, 1.0],
                    uv_transform: [1.0, 1.0, 0.0, 0.0],
                    params: [alpha_cutoff, if morph.is_some() { 1.0 } else { 0.0 }, ao_strength, 0.0],
                    pbr_factors,
                    emissive,
                };
                let uniform_buffer =
                    gpu.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("waytuber-ubuf"),
                            contents: bytemuck::bytes_of(&init_uniform),
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        });
                let uniform_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("waytuber-ubg"),
                    layout: &gpu.uniform_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    }],
                });

                let cloth_driven = cloth_node_set.contains(&node.index())
                    && !cloth_initial_vertices.contains_key(&node.index());
                if cloth_driven {
                    cloth_initial_vertices.insert(node.index(), vertices);
                }

                let hidden = replaced_strand_nodes.contains(&node.index());
                primitives.push(GpuPrimitive {
                    node_index: node.index(),
                    mesh_index: mesh.index(),
                    material_index,
                    skin_index: if cloth_driven { None } else { skin_index },
                    morph,
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                    uniform_buffer,
                    uniform_bg,
                    texture_bg_idx,
                    base_color,
                    shade_color,
                    emissive,
                    pbr_factors,
                    ao_strength,
                    alpha_cutoff,
                    is_blend,
                    hidden,
                    cloth_driven,
                });
            }
        }

        if primitives.is_empty() {
            return Err(anyhow!("glTF/VRM file contains no renderable meshes"));
        }

        let ahead = Vec3::Z * facing_z_sign;
        let mut licks = Vec::new();
        let furthest = mouths.iter().flat_map(|mouth| &mouth.pushed).map(|by| by.dot(ahead)).fold(0.0, f32::max);
        for mouth in mouths {
            let to_side = if mouth.aside == 0.0 { facing_z_sign } else { mouth.aside.signum() };
            let Some(tongue) = Tongue::find(mouth.points, mouth.faces, &mouth.pushed, furthest, ahead) else { continue };
            let flesh: Vec<Triangle> = lickable
                .iter()
                .filter(|&&(_, corner, primitive)| primitive != mouth.primitive || !tongue.owns(corner))
                .map(|&(triangle, ..)| triangle)
                .collect();
            let Some(solid) = tongue.surroundings(&flesh) else { continue };
            let mut entries = mouth.entries;
            for (curl, moved) in tongue.curls(&solid, to_side).into_iter().enumerate() {
                for (k, by, turned) in moved {
                    let back = mouth.places[k].inverse();
                    entries[k].push(GpuMorphEntry {
                        pos: back.transform_vector3(by).to_array(),
                        target_idx: (mouth.targets + curl) as u32,
                        nrm: back.transform_vector3(turned).to_array(),
                        tame: 0.0,
                    });
                }
            }
            let primitive = &mut primitives[mouth.primitive];
            primitive.morph = GpuMorph::of(&gpu, &entries, mouth.targets + CURLS);
            licks.push(Lick {
                node: primitive.node_index,
                mesh: primitive.mesh_index,
                out: mouth.out,
                side: mouth.side,
                rest: mouth.rest,
                curls: mouth.targets,
            });
        }

        primitives.sort_by_key(|p| p.is_blend);

        for cloth in &mut cloth_sims {
            if let Some(verts) = cloth_initial_vertices.remove(&cloth.node_index) {
                if let Some((prim_idx, _)) = primitives
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.node_index == cloth.node_index && p.cloth_driven)
                {
                    cloth.bind_mesh(prim_idx, verts);
                }
            }
        }

        let size = (max_bound - min_bound).max(Vec3::splat(0.1));
        let center = (min_bound + max_bound) * 0.5;
        let head_at_rest = human_bones
            .get("head")
            .map_or(center, |&head| world_mats[head].w_axis.truncate());
        let crown = [&gauge.head, &gauge.hair]
            .into_iter()
            .flatten()
            .flatten()
            .map(|at| at.y)
            .fold(head_at_rest.y + size.y * 0.05, f32::max);
        let framing = Framing::of(Build {
            head: Vec2::new(head_at_rest.x * facing_z_sign, head_at_rest.y),
            crown,
            sole: min_bound.y,
        });

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("vrm-avatar")
            .to_string();

        let visible_presets = ["neutral", "happy", "angry", "sad", "relaxed", "surprised"];
        let mut expr_list = vec!["neutral".to_string()];
        for preset in visible_presets {
            if preset != "neutral" && expression_bindings.contains_key(preset) {
                expr_list.push(preset.to_string());
            }
        }

        let mut bone_names: Vec<String> = human_bones.keys().cloned().collect();
        bone_names.sort();

        let eyes = Eyes::find(&human_bones, &world_mats, at_rest.facing, &lids);
        let from_eyes = |at: Vec3| eyes.as_ref().map_or(at, |eyes| eyes.from_between(&at_rest, at));
        let eye_turn = eyes.as_ref().map_or(1.0, |eyes| eyes.turn(eye_depth));
        let held_by = |node: usize| carried_by(node).filter(|_| !loose.contains(&node) || shoulders_at.contains(&Some(node)));
        let arms = [0, 1].map(|side| ArmRig::find(&human_bones, &at_rest, &tips, eyes.as_ref()?, side, held_by));
        let shoulders = match &arms {
            [Some(left), Some(right)] => Some(
                [left, right].map(|arm| from_eyes(world_mats[arm.bones()[0]].w_axis.truncate())),
            ),
            _ => None,
        };
        let jaw_drop = gauge.jaw.iter().map(|&(_, by)| by).fold(0.0, f32::max);
        let gain = |human: f32, uphill: f32, travel: f32, most: f32| {
            let eyes = eyes.as_ref().filter(|_| travel > 0.0);
            eyes.map_or(1.0, |eyes| ((human * eyes.span + uphill) / travel).clamp(1.0, most))
        };
        let jaw_gain = gain(HUMAN_JAW_DROP, 0.0, jaw_drop, MOST_JAW_GAIN);
        let smile_travel = smiled.iter().map(|&(_, by)| by).fold(0.0, f32::max);
        let hanging = hanging_corners(&smiled, &gauge.jaw, facing_z_sign);
        let smile_gain = gain(HUMAN_SMILE, hanging / 2.0, smile_travel, MOST_SMILE_GAIN);
        let smile = Smile {
            gain: smile_gain,
            eager: 1.0 + hanging / (smile_travel * smile_gain).max(f32::EPSILON),
        };
        let brows = eyes.as_ref().filter(|_| brow_travel > 0.0).map_or(Brows::AS_MODELLED, |eyes| {
            let stiff = eyes.span / brow_travel;
            Brows {
                gain: (LIVELY_BROWS * stiff).clamp(1.0, MOST_BROW_GAIN),
                most: (FARTHEST_BROWS * stiff).clamp(1.0, MOST_BROW_GAIN),
            }
        });
        let gauge = gauge.seen(from_eyes);
        let wardrobe = Wardrobe::new(&gpu, Skull::of(&gauge));
        let reach = arms.iter().flatten().map(ArmRig::span).fold(0.0, f32::max);
        let figure = gauge.measure(shoulders, reach);
        let toon = primitives.iter().filter(|prim| prim.pbr_factors[3] > 0.5).count() * 2 > primitives.len();

        let modelled = world_mats.clone();
        let mut avatar = Self {
            info: ModelEntry {
                id: stem.clone(),
                name: vrm_name.unwrap_or(stem),
                kind,
                source: path.to_string_lossy().into_owned(),
                expressions: expr_list,
                bones: bone_names,
            },
            gpu,
            target: None,
            nodes,
            topo_order,
            rest_world_rot,
            local_mats,
            world_mats,
            bone_rot_state: HashMap::new(),
            spring_colliders,
            spring_chains,
            constraints,
            jiggle_bones,
            cloth_sims,
            strand_groups,
            strand_density,
            skins,
            identity_skin_bg,
            primitives,
            textures,
            human_bones,
            expression_bindings,
            licks,
            flip: Flip::default(),
            tex_transform_bindings,
            framing,
            head_at_rest,
            eyes,
            jaw_gain,
            smile,
            brows,
            figure,
            wardrobe,
            toon,
            eye_turn,
            trunk: [Vec3::ZERO; 2],
            arms,
            swings: [Swing::default(); 2],
            hung: [Quat::IDENTITY; 2],
            facing_z_sign,
            is_vrm1,
            last_timings: RenderTimings::default(),
        };
        avatar.settle(&modelled);
        Ok(avatar)
    }

    fn settle(&mut self, modelled: &[Mat4]) {
        let hanging = |avatar: &mut Self| {
            avatar.update_skeleton(SETTLE_SEC, 0.0, &TrackingFrame::default(), &PoseOverride::default())
        };
        hanging(self);
        if let Some(eyes) = &self.eyes {
            let idle = self.view(&PoseOverride::default());
            let hung = |arm: &ArmRig| arm.hung_beside(eyes, &self.figure, &idle);
            self.hung = self.arms.each_ref().map(|arm| arm.as_ref().map_or(Quat::IDENTITY, hung));
        }
        hanging(self);
        let mut arms = std::mem::take(&mut self.arms);
        if let Some(eyes) = &self.eyes {
            let idle = self.view(&PoseOverride::default());
            let modelled = View { world: modelled, ..idle };
            arms.iter_mut().flatten().for_each(|arm| arm.spare_where_it_rests(eyes, &self.figure, [&modelled, &idle]));
        }
        self.arms = arms;
    }

    fn update_skeleton(&mut self, dt: f32, time_sec: f32, tracking: &TrackingFrame, pose: &PoseOverride) {
        let sign = self.facing_z_sign;
        let yaw = tracking.head_yaw + pose.yaw_deg.to_radians();
        let pitch = -(tracking.head_pitch + pose.pitch_deg.to_radians());
        let roll = -(tracking.head_roll + pose.roll_deg.to_radians());

        let gaze_x = (tracking.eye_gaze_x + pose.look_x).clamp(-1.0, 1.0);
        let gaze_y = (tracking.eye_gaze_y + pose.look_y).clamp(-1.0, 1.0);

        let breath = tracking.breath;
        let sway = tracking.body_sway;

        let to_model_norm = |q: Quat| -> Quat {
            if self.is_vrm1 {
                q
            } else {
                Quat::from_xyzw(-q.x, q.y, -q.z, q.w)
            }
        };
        let told = |bone: &str, rest: Quat| {
            let told = tracking.bone_rotations.get(bone).map(|&turn| Quat::from_array(turn));
            told.filter(|turn| turn.length() > f32::EPSILON)
                .map_or(rest, |turn| rest.slerp(to_model_norm(turn.normalize()), turn.length()))
        };
        let turned = |yaw: f32, pitch: f32, roll: f32| -> Quat {
            to_model_norm(Quat::from_euler(glam::EulerRot::YXZ, yaw, pitch, roll))
        };

        let head_at = tracking.native_direct.then(|| {
            let moved = Vec3::new(tracking.head_x * sign, tracking.head_y, tracking.head_z * sign);
            self.head_at_rest + moved * self.eyes.as_ref().map_or(1.0, Eyes::scale)
        });
        let mut target_norm_rot: HashMap<usize, Quat> = HashMap::new();
        let mut bone_pos: HashMap<usize, Vec3> = HashMap::new();

        if let Some(&idx) = self.human_bones.get("hips").filter(|_| head_at.is_none()) {
            bone_pos.insert(
                idx,
                Vec3::new(
                    tracking.head_x * 0.06 * sign + sway * 0.008,
                    tracking.head_y * 0.03 + (breath - 0.5) * 0.006,
                    tracking.head_z * 0.18 * sign,
                ),
            );
        }

        let lean_pitch = if tracking.native_direct {
            tracking.head_z * 0.30
        } else {
            0.0
        };
        let lean_roll = if tracking.native_direct {
            -tracking.head_x * 0.24
        } else {
            0.0
        };

        let part = 1.0 - (-dt / TRUNK_LAG).exp();
        self.trunk[0] = self.trunk[0].lerp(Vec3::new(yaw, pitch, roll), part);
        self.trunk[1] = self.trunk[1].lerp(self.trunk[0], part);
        let [trunk_yaw, trunk_pitch, trunk_roll] = self.trunk[1].to_array();
        let spine_base = turned(
            trunk_yaw * 0.10,
            trunk_pitch * 0.08 + lean_pitch * 0.45 + (breath - 0.5) * 0.018,
            trunk_roll * 0.10 + lean_roll * 0.45 + sway * 0.015,
        );
        if let Some(&idx) = self.human_bones.get("spine") {
            target_norm_rot.insert(idx, (spine_base * told("spine", Quat::IDENTITY)).normalize());
        }
        if let Some(&idx) = self.human_bones.get("chest") {
            let chest_base = turned(
                trunk_yaw * 0.15,
                trunk_pitch * 0.10 + lean_pitch * 0.55 + (breath - 0.5) * 0.022,
                trunk_roll * 0.12 + lean_roll * 0.55,
            );
            target_norm_rot.insert(idx, (chest_base * told("chest", Quat::IDENTITY)).normalize());
        }
        if let Some(&idx) = self.human_bones.get("neck") {
            target_norm_rot.insert(
                idx,
                turned(
                    yaw * 0.38,
                    pitch * 0.38 - lean_pitch * 0.35,
                    roll * 0.38 - lean_roll * 0.25,
                ),
            );
        }
        if let Some(&idx) = self.human_bones.get("head") {
            let below = ["spine", "chest", "neck"]
                .iter()
                .filter_map(|bone| target_norm_rot.get(self.human_bones.get(*bone)?))
                .fold(Quat::IDENTITY, |chain, &turn| chain * turn);
            let faced = told("spine", Quat::IDENTITY) * told("chest", Quat::IDENTITY) * turned(yaw, pitch, roll);
            let aim = head_at.map_or(Quat::IDENTITY, |at| self.sight_turn(at, pose));
            target_norm_rot.insert(idx, (below.conjugate() * aim * faced).normalize());
        }

        let arm_down = 1.24f32;
        let default_arms: [(&str, Quat); 4] = [
            (
                "leftUpperArm",
                to_model_norm(self.hung[0] * Quat::from_euler(
                    glam::EulerRot::ZXY,
                    -arm_down + (breath - 0.5) * 0.025,
                    -0.05,
                    0.06,
                )),
            ),
            (
                "rightUpperArm",
                to_model_norm(self.hung[1] * Quat::from_euler(
                    glam::EulerRot::ZXY,
                    arm_down - (breath - 0.5) * 0.025,
                    -0.05,
                    -0.06,
                )),
            ),
            (
                "leftLowerArm",
                to_model_norm(Quat::from_euler(glam::EulerRot::YXZ, -0.18, 0.0, -0.06)),
            ),
            (
                "rightLowerArm",
                to_model_norm(Quat::from_euler(glam::EulerRot::YXZ, 0.18, 0.0, 0.06)),
            ),
        ];

        for (name, rest_pose) in default_arms {
            if let Some(&idx) = self.human_bones.get(name) {
                target_norm_rot.insert(idx, told(name, rest_pose));
            }
        }

        for bone_name in tracking.bone_rotations.keys() {
            if matches!(
                bone_name.as_str(),
                "head"
                    | "neck"
                    | "spine"
                    | "chest"
                    | "leftEye"
                    | "rightEye"
                    | "leftUpperArm"
                    | "rightUpperArm"
                    | "leftLowerArm"
                    | "rightLowerArm"
            ) {
                continue;
            }
            if let Some(&idx) = self.human_bones.get(bone_name) {
                target_norm_rot.insert(idx, told(bone_name, Quat::IDENTITY));
            }
        }

        let ahead = facing(sign);
        for arm in self.arms.iter().flatten() {
            let bones = arm.bones();
            let turns = arm.from_t_pose(bones.map(|bone| ahead.conjugate() * target_norm_rot.get(&bone).copied().unwrap_or_default() * ahead));
            target_norm_rot.extend(bones.into_iter().zip(turns.map(|turn| ahead * turn * ahead.conjugate())));
        }

        for eye_name in ["leftEye", "rightEye"] {
            if let Some(&idx) = self.human_bones.get(eye_name) {
                target_norm_rot.insert(
                    idx,
                    turned(
                        gaze_x * GAZE_REACH[0] * self.eye_turn,
                        -gaze_y * GAZE_REACH[1] * self.eye_turn,
                        0.0,
                    ),
                );
            }
        }

        let alpha = if tracking.native_direct {
            1.0
        } else {
            1.0 - (-16.0 * dt.clamp(0.001, 0.1)).exp()
        };
        let mut active_indices: Vec<usize> = self.bone_rot_state.keys().copied().collect();
        for &idx in target_norm_rot.keys() {
            if !self.bone_rot_state.contains_key(&idx) {
                active_indices.push(idx);
            }
        }
        for idx in active_indices {
            let desired = target_norm_rot.get(&idx).copied().unwrap_or(Quat::IDENTITY);
            let next = match self.bone_rot_state.get(&idx).copied() {
                Some(prev) => prev.slerp(desired, alpha),
                None => desired,
            };
            if target_norm_rot.contains_key(&idx) || next.angle_between(Quat::IDENTITY) > 0.003 {
                self.bone_rot_state.insert(idx, next);
            } else {
                self.bone_rot_state.remove(&idx);
            }
        }

        for &idx in &self.topo_order {
            let rest = &self.nodes[idx];
            let t = rest.translation + bone_pos.get(&idx).copied().unwrap_or(Vec3::ZERO);
            let r = if let Some(&q_norm) = self.bone_rot_state.get(&idx) {
                let parent_rest_rot = rest
                    .parent
                    .map(|p| self.rest_world_rot[p])
                    .unwrap_or(Quat::IDENTITY);
                (parent_rest_rot.inverse() * q_norm * self.rest_world_rot[idx]).normalize()
            } else {
                rest.rotation
            };
            let local = Mat4::from_scale_rotation_translation(rest.scale, r, t);
            self.local_mats[idx] = local;
            self.world_mats[idx] = match rest.parent {
                Some(p) => self.world_mats[p] * local,
                None => local,
            };
        }

        if let (Some(at), Some(&head), Some(&hips)) =
            (head_at, self.human_bones.get("head"), self.human_bones.get("hips"))
        {
            let above = self.nodes[hips].parent.map_or(Mat4::IDENTITY, |parent| self.world_mats[parent]);
            let shift = at - self.world_mats[head].w_axis.truncate();
            self.local_mats[hips].w_axis += above.inverse() * shift.extend(0.0);
            self.propagate_subtree_world(hips);
        }
        self.place_hands(tracking, pose, dt);
        self.constrain();
        self.step_spring_bones(dt);
        step_jiggle_bones(
            dt,
            &mut self.jiggle_bones,
            &self.nodes,
            &mut self.local_mats,
            &mut self.world_mats,
        );

        for skin in &mut self.skins {
            for (i, (&joint_node, &ibm)) in skin
                .joints
                .iter()
                .zip(skin.inverse_bind_matrices.iter())
                .enumerate()
            {
                let mat = self.world_mats[joint_node] * ibm;
                skin.mats[i] = mat;
                skin.scratch[i] = mat.to_cols_array_2d();
            }
            self.gpu
                .queue
                .write_buffer(&skin.buffer, 0, bytemuck::cast_slice(&skin.scratch));
        }

        if self.cloth_sims.len() > 1 {
            let skins = &self.skins;
            let colliders = &self.spring_colliders;
            let world_mats = &self.world_mats;
            std::thread::scope(|s| {
                for cloth in &mut self.cloth_sims {
                    s.spawn(move || {
                        if let Some(skin) = skins.get(cloth.skin_index) {
                            cloth.step(dt, time_sec, &skin.mats, colliders, world_mats);
                        }
                    });
                }
            });
            for cloth in &self.cloth_sims {
                if let Some(prim_idx) = cloth.primitive_index {
                    self.gpu.queue.write_buffer(
                        &self.primitives[prim_idx].vertex_buffer,
                        0,
                        bytemuck::cast_slice(&cloth.mesh_vertices),
                    );
                }
            }
        } else {
            for cloth in &mut self.cloth_sims {
                if let Some(skin) = self.skins.get(cloth.skin_index) {
                    cloth.step(
                        dt,
                        time_sec,
                        &skin.mats,
                        &self.spring_colliders,
                        &self.world_mats,
                    );
                    if let Some(prim_idx) = cloth.primitive_index {
                        self.gpu.queue.write_buffer(
                            &self.primitives[prim_idx].vertex_buffer,
                            0,
                            bytemuck::cast_slice(&cloth.mesh_vertices),
                        );
                    }
                }
            }
        }
    }

    fn for_viewer(&self, at: Vec3) -> Vec3 {
        Vec3::new(at.x * self.facing_z_sign, at.y, at.z * self.facing_z_sign)
    }

    fn lens_of(&self, shot: Shot, pose: &PoseOverride) -> [Vec3; 2] {
        let shift = Vec2::new(pose.offset_x * self.facing_z_sign, pose.offset_y) * self.framing.rest.distance() * 0.5;
        let shot = Shot {
            centre: shot.centre - shift,
            half_height: shot.half_height / pose.zoom.clamp(0.35, 3.5),
        };
        let plane = self.for_viewer(self.head_at_rest).z;
        [shot.lens_over(plane), shot.centre.extend(plane)].map(|at| self.for_viewer(at))
    }

    fn lens(&self, pose: &PoseOverride) -> Vec3 {
        self.lens_of(self.framing.now, pose)[0]
    }

    fn sight_turn(&self, head: Vec3, pose: &PoseOverride) -> Quat {
        let at_rest = self.lens_of(self.framing.rest, pose)[0] - self.head_at_rest;
        Quat::from_rotation_arc(at_rest.normalize(), (self.lens(pose) - head).normalize())
    }

    fn frame(&mut self, tracking: &TrackingFrame, pose: &PoseOverride, aspect: f32, dt: f32) {
        let at = |bone: &str| self.human_bones.get(bone).map(|&node| self.world_mats[node].w_axis.truncate());
        let from_rest = |at: Vec3| self.for_viewer(at) - self.for_viewer(self.head_at_rest) * Vec3::Z;
        let raised = |side: usize| tracking.hands[side].map_or(0.0, |hand| hand.share);
        let hands = [["leftLowerArm", "leftHand"], ["rightLowerArm", "rightHand"]].iter().enumerate();
        let hands = hands.filter_map(|(side, bones)| {
            let [elbow, wrist] = bones.map(at);
            let room = elbow?.distance(wrist?) * HAND_PER_FOREARM;
            Some(Reached { at: from_rest(wrist?), room, share: raised(side) })
        });
        let wearer = self.eyes.as_ref().map(|eyes| self.wearer(eyes, pose));
        let carried = tracking.things.iter().filter_map(|thing| match (&thing.look, thing.spot) {
            (Look::Prop(prop), Spot::Hand { side, .. }) => {
                let place = wearer.as_ref()?.place(*prop, thing.spot, thing.share)?;
                Some(self.wardrobe.outlines[prop].iter().map(move |&at| Reached { at: from_rest(place.transform_point3(at)), room: 0.0, share: raised(side) }))
            }
            _ => None,
        });
        let reached: Vec<_> = hands.chain(carried.flatten()).collect();
        let moved = self.for_viewer(at("head").unwrap_or(self.head_at_rest) - self.head_at_rest);
        let upright = self.human_bones.get("head").map_or(1.0, |&head| {
            (self.world_mats[head].to_scale_rotation_translation().1 * self.rest_world_rot[head].inverse() * Vec3::Y).y
        });
        self.framing.follow(moved, upright, &reached, aspect, dt);
    }

    fn view(&self, pose: &PoseOverride) -> View<'_> {
        View {
            world: &self.world_mats,
            rest: &self.rest_world_rot,
            camera: self.lens(pose),
            facing: facing(self.facing_z_sign),
        }
    }

    fn wearer<'a>(&'a self, eyes: &'a Eyes, pose: &PoseOverride) -> Wearer<'a> {
        Wearer { eyes, arms: &self.arms, view: self.view(pose), skull: &self.wardrobe.skull, figure: &self.figure, outlines: &self.wardrobe.outlines }
    }

    fn place_hands(&mut self, tracking: &TrackingFrame, pose: &PoseOverride, dt: f32) {
        let mut hands = tracking.hands;
        let mut carried = [None; 2];
        for thing in &tracking.things {
            if let (Look::Prop(prop), Spot::Hand { side, hold }) = (&thing.look, thing.spot) {
                let helper = Hold { slide: hold.helper_slide, ..hold };
                for (hand, hold, share) in [(side, hold, thing.share), (1 - side, helper, thing.share * hold.helped)] {
                    hands[hand] = hands[hand].map(|pose| wrapped(&pose, hand, *prop, &hold, share));
                }
                carried[side] = Some((*prop, hold));
            }
        }
        let order = if let [None, Some(_)] = carried { [1, 0] } else { [0, 1] };
        for (turn, side) in order.into_iter().enumerate() {
            let holding = carried[side].map(|(prop, hold)| (prop, hold, side));
            let helping = carried[1 - side].filter(|(_, hold)| hold.helped > STILL);
            let mut swing = self.swings[side];
            if let Some(hand) = &hands[side] {
                let pulled = if holding.is_some() || helping.is_some() { self.pulled(hand, side, holding, helping, pose) } else { Vec3::ZERO };
                self.turn_arm(side, pose, |arm, eyes, figure, view| arm.solve(hand, pulled, &mut swing, dt, eyes, figure, view));
            }
            let other = order[..turn].iter().filter_map(|&other| self.arms[other].as_ref()).zip(self.eyes.as_ref());
            let other: Vec<Rod> = other.flat_map(|(arm, eyes)| arm.rods(eyes, &self.view(pose))).collect();
            let grip = if holding.is_some() { 1.0 } else { helping.map_or(0.0, |(_, hold)| hold.helped) };
            let outline = carried[side].zip(self.eyes.as_ref()).and_then(|((prop, hold), eyes)| {
                self.wearer(eyes, pose).outline(prop, &hold, side)
            });
            self.turn_arm(side, pose, |arm, eyes, figure, view| {
                arm.keep_out(hands[side].as_ref(), grip, &outline.unwrap_or_default(), &other, &mut swing, dt, eyes, figure, view)
            });
            self.swings[side] = swing;
        }
    }

    fn pulled(
        &mut self,
        hand: &HandPose,
        side: usize,
        holding: Option<(Prop, Hold, usize)>,
        helping: Option<(Prop, Hold)>,
        pose: &PoseOverride,
    ) -> Vec3 {
        let idle = [self.local_mats.clone(), self.world_mats.clone()];
        let mut pulled = Vec3::ZERO;
        let mut left = None;
        for _ in 0..PULLS {
            let mut settled = self.swings[side];
            self.turn_arm(side, pose, |arm, eyes, figure, view| arm.solve(hand, pulled, &mut settled, SETTLED, eyes, figure, view));
            let missing = self.eyes.as_ref().and_then(|eyes| {
                let wearer = self.wearer(eyes, pose);
                let held = holding.and_then(|(prop, hold, side)| Some((wearer.missing(prop, &hold, side)?, hold.near)));
                held.or_else(|| helping.and_then(|(prop, hold)| Some((wearer.beside(prop, &hold, 1 - side)?, hold.helped))))
            });
            [self.local_mats, self.world_mats] = idle.clone();
            let Some((missing, share)) = missing else { break };
            let short = missing - *left.get_or_insert(missing * (1.0 - share));
            if short.length() < STILL {
                break;
            }
            pulled += short;
        }
        pulled
    }

    fn turn_arm<Turns: IntoIterator<Item = (usize, Quat)>>(
        &mut self,
        side: usize,
        pose: &PoseOverride,
        pose_arm: impl FnOnce(&ArmRig, &Eyes, &Figure, &View) -> Turns,
    ) {
        let (Some(arm), Some(eyes)) = (&self.arms[side], &self.eyes) else {
            return;
        };
        for (node, turn) in pose_arm(arm, eyes, &self.figure, &self.view(pose)) {
            let above = self.nodes[node].parent.map_or(Quat::IDENTITY, |parent| {
                self.world_mats[parent].to_scale_rotation_translation().1
            });
            self.turn_node(node, (above.conjugate() * turn * self.rest_world_rot[node]).normalize());
        }
    }

    fn constrain(&mut self) {
        for k in 0..self.constraints.len() {
            let constraint = &self.constraints[k];
            let turn = constraint.turn(&self.nodes, &self.local_mats, &self.world_mats);
            self.turn_node(constraint.node, turn);
        }
    }

    fn turn_node(&mut self, node: usize, turn: Quat) {
        let rest = &self.nodes[node];
        self.local_mats[node] = Mat4::from_scale_rotation_translation(rest.scale, turn, rest.translation);
        self.propagate_subtree_world(node);
    }

    fn propagate_subtree_world(&mut self, root: usize) {
        let mut stack = vec![root];
        while let Some(idx) = stack.pop() {
            let parent_mat = self.nodes[idx]
                .parent
                .map(|p| self.world_mats[p])
                .unwrap_or(Mat4::IDENTITY);
            self.world_mats[idx] = parent_mat * self.local_mats[idx];
            for &child in &self.nodes[idx].children {
                stack.push(child);
            }
        }
    }

    fn step_spring_bones(&mut self, dt: f32) {
        if self.spring_chains.is_empty() {
            return;
        }
        let total_dt = dt.clamp(0.001, 0.05);
        let substeps: usize = 4;
        let sub_dt = total_dt / substeps as f32;
        let most = STIRRING_SPEED * total_dt * self.eyes.as_ref().map_or(1.0, Eyes::scale);
        for chain in &mut self.spring_chains {
            chain.carry(&self.world_mats, most);
        }

        let collider_world: Vec<(Vec3, Option<Vec3>, f32)> = self
            .spring_colliders
            .iter()
            .map(|c| {
                let m = self.world_mats[c.node];
                match c.shape {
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
                }
            })
            .collect();

        for _ in 0..substeps {
            for chain_idx in 0..self.spring_chains.len() {
                let center_mat = self.spring_chains[chain_idx]
                    .center_node
                    .map(|c| self.world_mats[c])
                    .unwrap_or(Mat4::IDENTITY);
                let center_inv = center_mat.inverse();
                let collider_ids = self.spring_chains[chain_idx].colliders.clone();
                let joint_count = self.spring_chains[chain_idx].joints.len();

                for j_idx in 0..joint_count {
                    let (
                        node,
                        hit_radius,
                        stiffness,
                        gravity_power,
                        gravity_dir,
                        drag_force,
                        bone_axis,
                        bone_length,
                        curr_center,
                        prev_center,
                    ) = {
                        let j = &self.spring_chains[chain_idx].joints[j_idx];
                        (
                            j.node,
                            j.hit_radius,
                            j.stiffness,
                            j.gravity_power,
                            j.gravity_dir,
                            j.drag_force,
                            j.bone_axis,
                            j.bone_length,
                            j.current_tail,
                            j.prev_tail,
                        )
                    };

                    let head_pos = self.world_mats[node].transform_point3(Vec3::ZERO);
                    let parent_rot = self.nodes[node]
                        .parent
                        .map(|p| extract_mat_rotation(self.world_mats[p]))
                        .unwrap_or(Quat::IDENTITY);
                    let initial_world_rot = (parent_rot * self.nodes[node].rotation).normalize();
                    let rest_dir = (initial_world_rot * bone_axis).normalize_or_zero();
                    if rest_dir.length_squared() < 1e-6 {
                        continue;
                    }

                    let curr_w = center_mat.transform_point3(curr_center);
                    let prev_w = center_mat.transform_point3(prev_center);

                    let effective_drag = drag_force.clamp(0.08, 0.72);
                    let damping = (1.0 - effective_drag).powf(sub_dt * 60.0);
                    let inertia = (curr_w - prev_w) * damping;
                    let scaled_stiffness = stiffness.min(3.0) * (bone_length.clamp(0.025, 0.12) * 8.0);
                    let stiffness_force = rest_dir * (scaled_stiffness * sub_dt);
                    let eff_gravity = if gravity_power > 0.001 {
                        gravity_dir * gravity_power
                    } else {
                        Vec3::new(0.0, -0.08, 0.0)
                    };
                    let external_force = eff_gravity * (bone_length * sub_dt * 4.0);

                    let mut next_tail = curr_w + inertia + stiffness_force + external_force;
                    let dir = (next_tail - head_pos).normalize_or_zero();
                    next_tail = if dir.length_squared() > 1e-6 {
                        head_pos + dir * bone_length
                    } else {
                        head_pos + rest_dir * bone_length
                    };

                    for &cid in &collider_ids {
                        if let Some(&(a, maybe_b, radius)) = collider_world.get(cid) {
                            let min_dist = radius + hit_radius;
                            let closest = match maybe_b {
                                Some(b) => closest_point_on_segment(next_tail, a, b),
                                None => a,
                            };
                            let diff = next_tail - closest;
                            let dist_sq = diff.length_squared();
                            if dist_sq < min_dist * min_dist {
                                let push = if dist_sq > 1e-10 {
                                    diff / dist_sq.sqrt()
                                } else {
                                    rest_dir
                                };
                                next_tail = closest + push * min_dist;
                                let re_dir = (next_tail - head_pos).normalize_or_zero();
                                if re_dir.length_squared() > 1e-6 {
                                    next_tail = head_pos + re_dir * bone_length;
                                }
                            }
                        }
                    }

                    let mut actual_dir = (next_tail - head_pos).normalize_or_zero();
                    if actual_dir.length_squared() > 1e-6 {
                        let max_angle = 55.0f32.to_radians();
                        let dot = rest_dir.dot(actual_dir).clamp(-1.0, 1.0);
                        let angle = dot.acos();
                        if angle > max_angle {
                            let clamped = Quat::from_rotation_arc(rest_dir, actual_dir)
                                .slerp(Quat::IDENTITY, 1.0 - max_angle / angle);
                            actual_dir = (clamped * rest_dir).normalize_or_zero();
                            next_tail = head_pos + actual_dir * bone_length;
                        }

                        let next_center = center_inv.transform_point3(next_tail);
                        {
                            let j = &mut self.spring_chains[chain_idx].joints[j_idx];
                            j.prev_tail = curr_center;
                            j.current_tail = next_center;
                        }

                        let delta_world = Quat::from_rotation_arc(rest_dir, actual_dir);
                        let new_world_rot = (delta_world * initial_world_rot).normalize();
                        let new_local_rot = (parent_rot.inverse() * new_world_rot).normalize();
                        self.turn_node(node, new_local_rot);
                    }
                }
            }
        }
    }

    fn moved(&self, shape: &str, weight: f32) -> f32 {
        if OPENING.contains(&shape) && (0.0..1.0).contains(&weight) {
            1.0 - (1.0 - weight).powf(self.jaw_gain)
        } else if weight > 0.0 && (BROWS_UP.contains(&shape) || BROWS_DOWN.contains(&shape)) {
            self.brows.moved(weight)
        } else if SMILES.contains(&shape) {
            self.smile.moved(weight)
        } else {
            weight
        }
    }

    fn lick(&self, weights: &mut HashMap<(usize, usize, usize), f32>, side: f32, up: f32) {
        for lick in &self.licks {
            let key = |target: usize| (lick.node, lick.mesh, target);
            let out = weights.get(&key(lick.out)).copied().unwrap_or(0.0);
            let [side, up] = [side, up].map(|way| way * bend(out));
            if let Some(side) = lick.side {
                weights.remove(&key(side));
            }
            for &rest in &lick.rest {
                weights.entry(key(rest)).and_modify(|weight| *weight *= 1.0 - side.hypot(up).min(1.0));
            }
            for (curl, share) in self.flip.shares(side, up) {
                weights.insert(key(lick.curls + curl), share * out);
            }
        }
    }

    fn evaluate_expressions(
        &self,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
    ) -> (HashMap<(usize, usize, usize), f32>, HashMap<usize, [f32; 4]>) {
        let mut weights: HashMap<(usize, usize, usize), f32> = HashMap::new();
        let mut tex_transforms: HashMap<usize, [f32; 4]> = HashMap::new();

        let use_raw_morphs = !tracking.raw_morphs.is_empty()
            && self.expression_bindings.contains_key("blinkl")
            && self.expression_bindings.contains_key("tongue")
            && self.expression_bindings.contains_key("shift");

        if use_raw_morphs {
            for (shape, &w) in &tracking.raw_morphs {
                if w.abs() <= 0.002 {
                    continue;
                }
                let norm = normalize_expression_name(shape);
                let w = self.moved(&norm, w);
                if let Some(bindings) = self.expression_bindings.get(&norm) {
                    for b in bindings {
                        let entry = weights
                            .entry((b.node_index, b.mesh_index, b.target_index))
                            .or_insert(0.0);
                        let scaled = (w * b.weight_scale).clamp(-1.5, 2.8);
                        if scaled.abs() > entry.abs() {
                            *entry = scaled;
                        }
                    }
                }
            }
            for (expr, &w) in &tracking.expressions {
                if w >= 0.98 {
                    let norm = normalize_expression_name(expr);
                    if let Some(bindings) = self.expression_bindings.get(&norm) {
                        for b in bindings {
                            let entry = weights
                                .entry((b.node_index, b.mesh_index, b.target_index))
                                .or_insert(0.0);
                            *entry = entry.max((w.clamp(0.0, 1.0) * b.weight_scale).clamp(0.0, 1.0));
                        }
                    }
                }
            }
            return (weights, tex_transforms);
        }

        let mut apply_capped = |name: &str, w: f32, max_w: f32| {
            let clamped = w.clamp(0.0, max_w);
            if clamped <= 0.002 {
                return;
            }
            if let Some(bindings) = self.expression_bindings.get(name) {
                for b in bindings {
                    let entry = weights
                        .entry((b.node_index, b.mesh_index, b.target_index))
                        .or_insert(0.0);
                    *entry = entry.max((clamped * b.weight_scale).clamp(0.0, max_w));
                }
            }
            if clamped >= 0.45 {
                if let Some(tbinds) = self.tex_transform_bindings.get(name) {
                    for tb in tbinds {
                        tex_transforms.insert(
                            tb.material_index,
                            [tb.scale[0], tb.scale[1], tb.offset[0], tb.offset[1]],
                        );
                    }
                }
            }
        };

        let curve = |v: f32, gain: f32, gamma: f32, max_w: f32| -> f32 {
            if v <= 0.002 {
                0.0
            } else {
                (v.clamp(0.0, 1.0).powf(gamma) * gain).clamp(0.0, max_w)
            }
        };

        let model_has_arkit = self.expression_bindings.contains_key("jawopen")
            || self.expression_bindings.contains_key("mouthsmileleft")
            || self.expression_bindings.contains_key("browdownleft");
        let use_arkit = model_has_arkit && !tracking.arkit.is_empty();
        let model_has_fine_face = !use_arkit
            && !tracking.arkit.is_empty()
            && (self.expression_bindings.contains_key("eye_brow_up_l")
                || self.expression_bindings.contains_key("eye_brow_down_l")
                || self.expression_bindings.contains_key("mouth_wide")
                || self.expression_bindings.contains_key("eye_open"));

        let mut signed_overrides: Vec<(&'static str, f32, f32, f32)> = Vec::new();
        let gy_raw = (tracking.eye_gaze_y + pose.look_y).clamp(-1.0, 1.0);
        if use_arkit {
            let bidirectional_shift = self.expression_bindings.contains_key("mouthleft")
                && !self.expression_bindings.contains_key("mouthright");
            if bidirectional_shift {
                let ml = tracking.arkit.get("mouthLeft").copied().unwrap_or(0.0);
                let mr = tracking.arkit.get("mouthRight").copied().unwrap_or(0.0);
                let shift = (ml - mr).clamp(-1.05, 1.05);
                if shift.abs() > 0.002 {
                    signed_overrides.push(("mouthleft", shift, -1.05, 1.05));
                }
            }

            let signed_eye_wide = !self.expression_bindings.contains_key("eyewideleft")
                && !self.expression_bindings.contains_key("eyewideright")
                && self.expression_bindings.contains_key("eyeblinkleft")
                && self.expression_bindings.contains_key("eyeblinkright");
            if signed_eye_wide {
                let bl = tracking
                    .arkit
                    .get("eyeBlinkLeft")
                    .copied()
                    .unwrap_or(tracking.blink_left)
                    .clamp(0.0, 1.05);
                let br = tracking
                    .arkit
                    .get("eyeBlinkRight")
                    .copied()
                    .unwrap_or(tracking.blink_right)
                    .clamp(0.0, 1.05);
                let wl = tracking.arkit.get("eyeWideLeft").copied().unwrap_or(0.0).clamp(0.0, 1.2);
                let wr = tracking.arkit.get("eyeWideRight").copied().unwrap_or(0.0).clamp(0.0, 1.2);
                let gaze_lid = (-gy_raw).max(0.0) * 0.42;
                let lid_l = bl.max((gaze_lid - 0.36 * wl) * (1.0 - bl)).clamp(-0.38, 1.05);
                let lid_r = br.max((gaze_lid - 0.36 * wr) * (1.0 - br)).clamp(-0.38, 1.05);
                if lid_l.abs() > 0.002 {
                    signed_overrides.push(("eyeblinkleft", lid_l, -0.38, 1.05));
                }
                if lid_r.abs() > 0.002 {
                    signed_overrides.push(("eyeblinkright", lid_r, -0.38, 1.05));
                }
            }

            let has_4way_tongue = self.expression_bindings.contains_key("tongue")
                && self.expression_bindings.contains_key("tonguelift")
                && self.expression_bindings.contains_key("tonguefall")
                && self.expression_bindings.contains_key("tongueside");
            if has_4way_tongue {
                let out = tracking.arkit.get("tongueOut").copied().unwrap_or(0.0).clamp(0.0, 1.2);
                if out > 0.008 {
                    let clear = ((out / 0.15).clamp(0.0, 1.0)).powi(2)
                        * (3.0 - 2.0 * (out / 0.15).clamp(0.0, 1.0));
                    let far = (((out - 0.58) / 0.42).clamp(0.0, 1.0)).powi(2)
                        * (3.0 - 2.0 * ((out - 0.58) / 0.42).clamp(0.0, 1.0));
                    let side_gate = (((out - 0.20) / 0.50).clamp(0.0, 1.0)).powi(2)
                        * (3.0 - 2.0 * ((out - 0.20) / 0.50).clamp(0.0, 1.0));
                    let up = tracking.tongue_up.clamp(-1.0, 1.0);
                    let lift = (clear * (0.72 - 0.42 * far + up * 0.90)).clamp(-0.35, 1.40);
                    let fall = (far * (1.0 - up.max(0.0) * 0.85) + (-up).max(0.0) * clear * 0.65)
                        .clamp(0.0, 1.35);
                    let side = (tracking.tongue_side * 1.05 * side_gate).clamp(-1.20, 1.20);
                    signed_overrides.push(("tongue", out, 0.0, 1.20));
                    if lift.abs() > 0.002 {
                        signed_overrides.push(("tonguelift", lift, -0.35, 1.40));
                    }
                    if fall > 0.002 {
                        signed_overrides.push(("tonguefall", fall, 0.0, 1.35));
                    }
                    if side.abs() > 0.002 {
                        signed_overrides.push(("tongueside", side, -1.20, 1.20));
                    }
                    apply_capped("jawopen", clear * 0.44, 2.4);
                }
            }

            for (shape, &w) in &tracking.arkit {
                let norm = normalize_expression_name(shape);
                if bidirectional_shift && (norm == "mouthleft" || norm == "mouthright") {
                    continue;
                }
                if signed_eye_wide && (norm == "eyeblinkleft" || norm == "eyeblinkright") {
                    continue;
                }
                if has_4way_tongue && norm == "tongueout" {
                    continue;
                }
                apply_capped(&norm, self.moved(&norm, w), 2.4);
            }
            if !signed_eye_wide
                && !tracking.arkit.contains_key("eyeBlinkLeft")
                && !tracking.arkit.contains_key("eyeBlinkRight")
            {
                if self.expression_bindings.contains_key("blinkleft")
                    && self.expression_bindings.contains_key("blinkright")
                {
                    apply_capped("blinkleft", tracking.blink_left, 1.0);
                    apply_capped("blinkright", tracking.blink_right, 1.0);
                } else {
                    apply_capped("blink", tracking.blink_left.max(tracking.blink_right), 1.0);
                }
            }
        } else if model_has_fine_face {
            let ak = |k: &str| tracking.arkit.get(k).copied().unwrap_or(0.0);

            let bl = ak("eyeBlinkLeft").max(tracking.blink_left).clamp(0.0, 1.0);
            let br = ak("eyeBlinkRight").max(tracking.blink_right).clamp(0.0, 1.0);
            if self.expression_bindings.contains_key("blinkleft")
                && self.expression_bindings.contains_key("blinkright")
            {
                apply_capped("blinkleft", bl, 1.0);
                apply_capped("blinkright", br, 1.0);
            } else {
                apply_capped("blink", bl.max(br), 1.0);
            }

            let eye_free = (1.0 - bl.max(br)).clamp(0.0, 1.0);
            let brow_inner = ak("browInnerUp");
            let brow_down_l = ak("browDownLeft");
            let brow_down_r = ak("browDownRight");
            let brow_up_l = (ak("browOuterUpLeft").max(brow_inner * 0.92) - brow_down_l * 0.6).max(0.0);
            let brow_up_r = (ak("browOuterUpRight").max(brow_inner * 0.92) - brow_down_r * 0.6).max(0.0);

            if self.expression_bindings.contains_key("eye_brow_up_l")
                && self.expression_bindings.contains_key("eye_brow_up_r")
            {
                apply_capped("eye_brow_up_l", curve(brow_up_l, 1.45, 0.70, 1.45), 1.45);
                apply_capped("eye_brow_up_r", curve(brow_up_r, 1.45, 0.70, 1.45), 1.45);
            } else {
                apply_capped("eye_brow_up", curve(brow_up_l.max(brow_up_r), 1.45, 0.70, 1.45), 1.45);
            }

            if self.expression_bindings.contains_key("eye_brow_down_l")
                && self.expression_bindings.contains_key("eye_brow_down_r")
            {
                apply_capped("eye_brow_down_l", curve(brow_down_l, 1.25, 0.74, 1.25), 1.25);
                apply_capped("eye_brow_down_r", curve(brow_down_r, 1.25, 0.74, 1.25), 1.25);
            } else {
                apply_capped("eye_brow_down", curve(brow_down_l.max(brow_down_r), 1.25, 0.74, 1.25), 1.25);
            }

            let eye_wide = ak("eyeWideLeft").max(ak("eyeWideRight")).max(brow_inner * 0.45);
            apply_capped("eye_open", curve(eye_wide, 1.35, 0.74, 1.25) * eye_free, 1.25);

            let smile = 0.5 * (ak("mouthSmileLeft") + ak("mouthSmileRight"));
            let frown = 0.5 * (ak("mouthFrownLeft") + ak("mouthFrownRight"));
            let stretch = 0.5 * (ak("mouthStretchLeft") + ak("mouthStretchRight"));
            let squint = 0.5 * (ak("eyeSquintLeft") + ak("eyeSquintRight"));
            let pucker = ak("mouthPucker");
            let funnel = ak("mouthFunnel");
            let jaw = ak("jawOpen");

            let squint_only = (squint - smile * 0.55).max(0.0);
            apply_capped("eye_zitome", curve(squint_only, 1.25, 0.78, 1.0) * eye_free, 1.0);
            apply_capped("eye_angry", curve(brow_down_l.max(brow_down_r), 1.25, 0.76, 1.0) * eye_free, 1.0);
            let happy_eye = ((smile - 0.30) / 0.55).clamp(0.0, 1.0) * eye_free;
            apply_capped("eye_smile", happy_eye * 0.85, 1.0);

            apply_capped("cheek_pop", curve(ak("cheekPuff"), 1.35, 0.74, 1.35), 1.35);

            let mouth_aa = curve(tracking.mouth_aa.max(tracking.mouth_open * 0.90).max(jaw), 1.20, 0.78, 1.0);
            let mouth_oh = curve(tracking.mouth_oh.max(funnel * 0.95), 1.20, 0.80, 1.0);
            let mouth_ou = curve(tracking.mouth_ou.max(pucker * 0.95), 1.20, 0.80, 1.0);
            let mouth_ee = curve(tracking.mouth_ee.max(stretch * 0.85), 1.15, 0.82, 1.0);
            let mouth_ih = curve(tracking.mouth_ih, 1.15, 0.82, 1.0);

            apply_capped("aa", mouth_aa, 1.0);
            apply_capped("ih", mouth_ih, 1.0);
            apply_capped("ou", mouth_ou, 1.0);
            apply_capped("ee", mouth_ee, 1.0);
            apply_capped("oh", mouth_oh, 1.0);

            let closed_factor = (1.0 - mouth_aa * 0.55).clamp(0.35, 1.0);
            apply_capped("mouth_wide", curve(smile.max(stretch * 0.9), 1.35, 0.74, 1.15) * (1.0 - pucker * 0.7), 1.15);
            apply_capped("lip_up", curve(smile, 1.45, 0.70, 1.45) * closed_factor, 1.45);
            apply_capped("lip_down", curve(frown, 1.45, 0.70, 1.40) * closed_factor, 1.40);
            apply_capped("mouth_short", curve(pucker.max(funnel * 0.55), 1.25, 0.78, 1.10) * (1.0 - smile * 0.6), 1.10);
        } else {
            let happy_w = tracking.expressions.get("happy").copied().unwrap_or(0.0);
            let relaxed_w = tracking.expressions.get("relaxed").copied().unwrap_or(0.0);
            let blink_suppress =
                (1.0 - relaxed_w).clamp(0.0, 1.0) * (1.0 - happy_w * 0.7).clamp(0.0, 1.0);

            let bl = (tracking.blink_left * blink_suppress).clamp(0.0, 1.0);
            let br = (tracking.blink_right * blink_suppress).clamp(0.0, 1.0);
            if self.expression_bindings.contains_key("blinkleft")
                && self.expression_bindings.contains_key("blinkright")
            {
                apply_capped("blinkleft", bl, 1.0);
                apply_capped("blinkright", br, 1.0);
            } else {
                apply_capped("blink", bl.max(br), 1.0);
            }

            apply_capped("aa", tracking.mouth_aa.max(tracking.mouth_open * 0.85), 1.0);
            apply_capped("ih", tracking.mouth_ih, 1.0);
            apply_capped("ou", tracking.mouth_ou, 1.0);
            apply_capped("ee", tracking.mouth_ee, 1.0);
            apply_capped("oh", tracking.mouth_oh, 1.0);
        }

        let has_eye_bones =
            self.human_bones.contains_key("leftEye") || self.human_bones.contains_key("rightEye");
        let gaze_gain = if has_eye_bones { 1.0 } else { 1.40 };
        let gx = ((tracking.eye_gaze_x + pose.look_x) * gaze_gain).clamp(-1.15, 1.15);
        let gy = ((tracking.eye_gaze_y + pose.look_y) * gaze_gain).clamp(-1.15, 1.15);
        if gx > 0.02 {
            apply_capped("lookleft", gx, 1.15);
        } else if gx < -0.02 {
            apply_capped("lookright", -gx, 1.15);
        }
        if gy > 0.02 {
            apply_capped("lookup", gy, 1.15);
        } else if gy < -0.02 {
            apply_capped("lookdown", -gy, 1.15);
        }

        for (expr, &w) in &tracking.expressions {
            let norm = normalize_expression_name(expr);
            if (use_arkit || model_has_fine_face)
                && matches!(norm.as_str(), "happy" | "angry" | "sad" | "surprised")
                && w < 0.98
            {
                continue;
            }
            apply_capped(&norm, w, 1.0);
        }

        drop(apply_capped);
        for (name, val, min_w, max_w) in signed_overrides {
            if let Some(bindings) = self.expression_bindings.get(name) {
                for b in bindings {
                    let entry = weights
                        .entry((b.node_index, b.mesh_index, b.target_index))
                        .or_insert(0.0);
                    let scaled = (val * b.weight_scale).clamp(min_w, max_w);
                    if scaled.abs() > entry.abs() {
                        *entry = scaled;
                    }
                }
            }
        }

        (weights, tex_transforms)
    }
}

impl AvatarBackend for VrmAvatar {
    fn model_info(&self) -> ModelEntry {
        self.info.clone()
    }

    fn backend_label(&self) -> String {
        self.gpu.adapter_name.clone()
    }

    fn set_likeness(&mut self, likeness: Likeness) {
        self.arms.iter_mut().flatten().for_each(|arm| arm.clothe(&likeness));
    }

    fn hands_from_lens(&self, pose: &PoseOverride) -> Option<HandsFromLens> {
        let ([Some(left), Some(right)], Some(eyes)) = (&self.arms, &self.eyes) else {
            return None;
        };
        let view = self.view(pose);
        Some(HandsFromLens {
            lens: eyes.lens(&view),
            marks: [left, right].map(|arm| arm.marks_from_lens(eyes, &view)),
        })
    }

    fn last_timings(&self) -> RenderTimings {
        self.last_timings
    }

    fn render(
        &mut self,
        ctx: &RenderContext,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
        out: &mut FrameBuffer,
    ) -> Result<bool> {
        let t_start = std::time::Instant::now();
        let needs_resize = self
            .target
            .as_ref()
            .is_none_or(|t| t.width != ctx.width || t.height != ctx.height);
        if needs_resize {
            self.target = Some(OffscreenTarget::new(&self.gpu, ctx.width, ctx.height));
        }

        self.update_skeleton(ctx.dt, ctx.time_sec, tracking, pose);
        let (mut morph_weights, tex_transforms) = self.evaluate_expressions(tracking, pose);
        self.flip.follow(tracking.tongue_side, tracking.tongue_up, ctx.dt);
        self.lick(&mut morph_weights, tracking.tongue_side, tracking.tongue_up);
        let t_after_phys = std::time::Instant::now();

        let aspect = ctx.width as f32 / ctx.height.max(1) as f32;
        self.frame(tracking, pose, aspect, ctx.dt);
        let [cam_pos, focus] = self.lens_of(self.framing.now, pose);
        let view = look_at_rh(cam_pos, focus, Vec3::Y);
        let proj = perspective_rh(FOV_Y_DEG.to_radians(), aspect, 0.05, 50.0);
        let view_proj = proj * view;

        for prim in &mut self.primitives {
            if prim.hidden {
                continue;
            }
            if let Some(morph) = &mut prim.morph {
                let mut changed = false;
                for t_idx in 0..morph.target_count {
                    let w = morph_weights
                        .get(&(prim.node_index, prim.mesh_index, t_idx))
                        .copied()
                        .unwrap_or(0.0);
                    if (morph.last_weights[t_idx] - w).abs() > 0.001 {
                        morph.last_weights[t_idx] = w;
                        changed = true;
                    }
                }
                if changed {
                    self.gpu.queue.write_buffer(
                        &morph.weights_buffer,
                        0,
                        bytemuck::cast_slice(&morph.last_weights),
                    );
                }
            }

            let model_mat = if prim.skin_index.is_some() || prim.cloth_driven {
                Mat4::IDENTITY
            } else {
                self.world_mats[prim.node_index]
            };

            let uv_transform = prim
                .material_index
                .and_then(|mi| tex_transforms.get(&mi).copied())
                .unwrap_or([1.0, 1.0, 0.0, 0.0]);

            let uniforms = Uniforms {
                view_proj: view_proj.to_cols_array_2d(),
                model: model_mat.to_cols_array_2d(),
                base_color: prim.base_color,
                shade_color: prim.shade_color,
                light_dir: [0.35, 0.55, 0.78 * self.facing_z_sign, 0.0],
                camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
                uv_transform,
                params: [
                    prim.alpha_cutoff,
                    if prim.morph.is_some() { 1.0 } else { 0.0 },
                    prim.ao_strength,
                    0.0,
                ],
                pbr_factors: prim.pbr_factors,
                emissive: prim.emissive,
            };
            self.gpu
                .queue
                .write_buffer(&prim.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        }

        let proj_y_pixels = proj.y_axis.y * ctx.height.max(1) as f32;
        let width_scale = self.strand_density.powf(-0.6);
        for group in &self.strand_groups {
            group.update_uniforms(
                &self.gpu.queue,
                view_proj,
                cam_pos,
                proj_y_pixels,
                ctx.time_sec,
                width_scale,
                self.facing_z_sign,
            );
        }

        self.wardrobe.carry(&self.gpu, &tracking.things);
        let shot = wardrobe::Shot {
            view_proj,
            camera: cam_pos,
            light: [0.35, 0.55, 0.78 * self.facing_z_sign, 0.0],
            toon: self.toon,
        };
        let [props, pictures] = self.eyes.as_ref().map_or_else(Default::default, |eyes| {
            let wearer = self.wearer(eyes, pose);
            self.wardrobe.draws(&self.gpu, &tracking.things, &wearer, &shot, &self.identity_skin_bg)
        });

        let target = self.target.as_ref().expect("offscreen target initialized");
        let bg = ctx.background.to_f64_array();
        let srgb_to_linear = |c: f64| {
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("waytuber-render-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("waytuber-main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.msaa_color_view,
                    depth_slice: None,
                    resolve_target: Some(&target.resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: srgb_to_linear(bg[0]),
                            g: srgb_to_linear(bg[1]),
                            b: srgb_to_linear(bg[2]),
                            a: bg[3],
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&self.gpu.opaque_pipeline);
            props.iter().for_each(|draw| draw.record(&mut pass));
            let mut current_blend = None;
            let mut strands_drawn = false;
            for prim in &self.primitives {
                if prim.hidden {
                    continue;
                }
                if prim.is_blend && !strands_drawn && !self.strand_groups.is_empty() {
                    pass.set_pipeline(&self.gpu.strand_pipeline.pipeline);
                    for group in &self.strand_groups {
                        let skin_bg = self
                            .skins
                            .get(group.skin_index)
                            .map(|s| &s.bind_group)
                            .unwrap_or(&self.identity_skin_bg);
                        pass.set_bind_group(0, &group.uniform_bg, &[]);
                        pass.set_bind_group(1, &group.data_bg, &[]);
                        pass.set_bind_group(2, skin_bg, &[]);
                        pass.set_index_buffer(group.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                        let active_strands =
                        ((group.strand_count as f32 * self.strand_density).round() as u32)
                            .clamp(1, group.strand_count);
                    pass.draw_indexed(0..group.index_count, 0, 0..active_strands);
                    }
                    strands_drawn = true;
                    current_blend = None;
                }
                if current_blend != Some(prim.is_blend) {
                    pass.set_pipeline(if prim.is_blend {
                        &self.gpu.blend_pipeline
                    } else {
                        &self.gpu.opaque_pipeline
                    });
                    current_blend = Some(prim.is_blend);
                }
                let skin_bg = prim
                    .skin_index
                    .and_then(|si| self.skins.get(si))
                    .map(|s| &s.bind_group)
                    .unwrap_or(&self.identity_skin_bg);
                let morph_bg = prim
                    .morph
                    .as_ref()
                    .map(|m| &m.bind_group)
                    .unwrap_or(&self.gpu.empty_morph_bg);
                pass.set_bind_group(0, &prim.uniform_bg, &[]);
                pass.set_bind_group(1, &self.textures[prim.texture_bg_idx], &[]);
                pass.set_bind_group(2, skin_bg, &[]);
                pass.set_bind_group(3, morph_bg, &[]);
                pass.set_vertex_buffer(0, prim.vertex_buffer.slice(..));
                pass.set_index_buffer(prim.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..prim.index_count, 0, 0..1);
            }
            if !strands_drawn && !self.strand_groups.is_empty() {
                pass.set_pipeline(&self.gpu.strand_pipeline.pipeline);
                for group in &self.strand_groups {
                    let skin_bg = self
                        .skins
                        .get(group.skin_index)
                        .map(|s| &s.bind_group)
                        .unwrap_or(&self.identity_skin_bg);
                    pass.set_bind_group(0, &group.uniform_bg, &[]);
                    pass.set_bind_group(1, &group.data_bg, &[]);
                    pass.set_bind_group(2, skin_bg, &[]);
                    pass.set_index_buffer(group.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                    let active_strands =
                        ((group.strand_count as f32 * self.strand_density).round() as u32)
                            .clamp(1, group.strand_count);
                    pass.draw_indexed(0..group.index_count, 0, 0..active_strands);
                }
            }
            pass.set_pipeline(&self.gpu.blend_pipeline);
            pictures.iter().for_each(|draw| draw.record(&mut pass));
        }

        let t_before_submit = std::time::Instant::now();
        let target = self.target.as_mut().expect("offscreen target initialized");
        target.darkroom.shoot(&self.gpu.queue, encoder, &target.resolve_texture, ctx.filmed)?;
        let developed = match ctx.until.filter(|_| !needs_resize) {
            Some(until) => target.darkroom.develop(&self.gpu.device, until, out)?,
            None => target.darkroom.develop_newest(&self.gpu.device, out)?,
        };
        let t_end = std::time::Instant::now();
        self.last_timings = RenderTimings {
            physics_ms: t_after_phys.duration_since(t_start).as_secs_f32() * 1e3,
            encode_ms: t_before_submit.duration_since(t_after_phys).as_secs_f32() * 1e3,
            gpu_readback_ms: t_end.duration_since(t_before_submit).as_secs_f32() * 1e3,
        };

        Ok(developed)
    }

    fn catch_up(&mut self, until: Instant, out: &mut FrameBuffer) -> Result<bool> {
        let target = self.target.as_mut().context("nothing was rendered yet")?;
        target.darkroom.catch_up(&self.gpu.device, until, out)
    }
}

fn gltf_image_to_rgba(img: &gltf::image::Data) -> Vec<u8> {
    match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
            for c in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
            for c in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
            for &c in &img.pixels {
                out.extend_from_slice(&[c, c, c, 255]);
            }
            out
        }
        _ => vec![255; (img.width * img.height * 4) as usize],
    }
}

fn sample_channel_nearest(rgba: &[u8], w: u32, h: u32, x: u32, y: u32, tw: u32, th: u32, ch: usize) -> u8 {
    let sx = ((x as u64 * w as u64) / tw.max(1) as u64).min(w.saturating_sub(1) as u64) as usize;
    let sy = ((y as u64 * h as u64) / th.max(1) as u64).min(h.saturating_sub(1) as u64) as usize;
    rgba[(sy * w as usize + sx) * 4 + ch]
}

fn pack_mr_ao_textures(
    images: &[gltf::image::Data],
    mr_idx: Option<usize>,
    ao_idx: Option<usize>,
) -> (Vec<u8>, u32, u32) {
    let mr = mr_idx.map(|i| (gltf_image_to_rgba(&images[i]), images[i].width, images[i].height));
    let ao = ao_idx.map(|i| (gltf_image_to_rgba(&images[i]), images[i].width, images[i].height));
    let (w, h) = match (&mr, &ao) {
        (Some((_, mw, mh)), Some((_, aw, ah))) => ((*mw).max(*aw), (*mh).max(*ah)),
        (Some((_, mw, mh)), None) => (*mw, *mh),
        (None, Some((_, aw, ah))) => (*aw, *ah),
        (None, None) => return (vec![255, 255, 255, 255], 1, 1),
    };
    let mut out = vec![255u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            out[off] = match &ao {
                Some((buf, aw, ah)) => sample_channel_nearest(buf, *aw, *ah, x, y, w, h, 0),
                None => 255,
            };
            if let Some((buf, mw, mh)) = &mr {
                out[off + 1] = sample_channel_nearest(buf, *mw, *mh, x, y, w, h, 1);
                out[off + 2] = sample_channel_nearest(buf, *mw, *mh, x, y, w, h, 2);
            }
        }
    }
    (out, w, h)
}

fn read_raw_gltf_json(path: &Path) -> Result<serde_json::Value> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("reading raw glTF/VRM bytes {}", path.display()))?;
    if bytes.len() >= 20 && &bytes[0..4] == b"glTF" {
        let json_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let chunk_type = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        if chunk_type == 0x4E4F534A && 20 + json_len <= bytes.len() {
            return serde_json::from_slice(&bytes[20..20 + json_len])
                .context("parsing raw GLB JSON chunk");
        }
    }
    serde_json::from_slice(&bytes).context("parsing raw glTF JSON")
}

fn compute_topo_order(nodes: &[NodeRest]) -> Vec<usize> {
    let mut visited = vec![false; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    fn visit(idx: usize, nodes: &[NodeRest], visited: &mut [bool], order: &mut Vec<usize>) {
        if visited[idx] {
            return;
        }
        if let Some(p) = nodes[idx].parent {
            visit(p, nodes, visited, order);
        }
        visited[idx] = true;
        order.push(idx);
    }
    for i in 0..nodes.len() {
        visit(i, nodes, &mut visited, &mut order);
    }
    order
}

fn facing(z_sign: f32) -> Quat {
    if z_sign < 0.0 { Quat::from_xyzw(0.0, 1.0, 0.0, 0.0) } else { Quat::IDENTITY }
}

const HAND_PER_FOREARM: f32 = 0.75;
const SETTLE_SEC: f32 = 1.0 / 60.0;

pub fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let f = (center - eye).normalize();
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    Mat4::from_cols_array(&[
        s.x,
        u.x,
        -f.x,
        0.0,
        s.y,
        u.y,
        -f.y,
        0.0,
        s.z,
        u.z,
        -f.z,
        0.0,
        -s.dot(eye),
        -u.dot(eye),
        f.dot(eye),
        1.0,
    ])
}

pub fn perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y_rad).tan();
    let r = z_far / (z_near - z_far);
    Mat4::from_cols_array(&[
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        r,
        -1.0,
        0.0,
        0.0,
        r * z_near,
        0.0,
    ])
}

fn skinned_by(
    sets: impl Iterator<Item = impl Iterator<Item = ([u16; 4], [f32; 4])>>,
    vertices: usize,
) -> (Vec<[u16; HOLDS]>, Vec<[u16; HOLDS]>) {
    let mut joints = vec![[0; HOLDS]; vertices];
    let mut shares = vec![[0.0; HOLDS]; vertices];
    for (set, own) in sets.enumerate() {
        for (k, (own_joints, own_shares)) in own.enumerate() {
            joints[k][set * 4..][..4].copy_from_slice(&own_joints);
            shares[k][set * 4..][..4].copy_from_slice(&own_shares);
        }
    }
    let whole = |shares: [f32; HOLDS]| {
        let sum: f32 = shares.iter().sum();
        let shares = if sum > 1e-5 { shares.map(|share| share / sum) } else { std::array::from_fn(|slot| f32::from(slot == 0)) };
        shares.map(|share| (share * f32::from(u16::MAX)).round() as u16)
    };
    (joints, shares.into_iter().map(whole).collect())
}

fn holder(joints: &[u16; HOLDS], shares: &[u16; HOLDS]) -> (usize, bool) {
    let most = |most: (u16, u16), (&joint, &share): (&u16, &u16)| if share >= most.1 { (joint, share) } else { most };
    let (joint, share) = joints.iter().zip(shares).fold((0, 0), most);
    (joint as usize, share > u16::MAX / 2)
}

fn normalize_expression_name(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "joy" | "happy" | "smile" => "happy".into(),
        "sorrow" | "sad" => "sad".into(),
        "angry" => "angry".into(),
        "fun" | "relaxed" => "relaxed".into(),
        "surprised" | "surprise" => "surprised".into(),
        "a" | "aa" => "aa".into(),
        "i" | "ih" => "ih".into(),
        "u" | "ou" => "ou".into(),
        "e" | "ee" => "ee".into(),
        "o" | "oh" => "oh".into(),
        "blink_l" | "blinkleft" => "blinkleft".into(),
        "blink_r" | "blinkright" => "blinkright".into(),
        "lookup" => "lookup".into(),
        "lookdown" => "lookdown".into(),
        "lookleft" => "lookleft".into(),
        "lookright" => "lookright".into(),
        other => other.to_string(),
    }
}

fn extract_target_names(mesh: &gltf::Mesh) -> Vec<String> {
    let Some(extras) = mesh.extras().as_ref() else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(extras.get()) else {
        return Vec::new();
    };
    val.get("targetNames")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

#[allow(clippy::type_complexity)]
fn parse_vrm_metadata(
    raw: &serde_json::Value,
    doc: &gltf::Document,
) -> (
    HashMap<String, usize>,
    BTreeMap<String, Vec<MorphBinding>>,
    BTreeMap<String, Vec<TexTransformBinding>>,
    Option<String>,
    bool,
    HashMap<usize, [f32; 4]>,
    HashSet<usize>,
) {
    let mut human_bones = HashMap::new();
    let mut bindings: BTreeMap<String, Vec<MorphBinding>> = BTreeMap::new();
    let mut tex_transforms: BTreeMap<String, Vec<TexTransformBinding>> = BTreeMap::new();
    let mut name = None;
    let mut is_vrm1 = false;
    let mut material_shades = HashMap::new();
    let mut mtoon_materials = HashSet::new();

    if let Some(mats) = raw.get("materials").and_then(|v| v.as_array()) {
        for (idx, m) in mats.iter().enumerate() {
            if let Some(mtoon) = m.pointer("/extensions/VRMC_materials_mtoon") {
                mtoon_materials.insert(idx);
                if let Some(shade) = mtoon.get("shadeColorFactor").and_then(|v| v.as_array()) {
                    if shade.len() >= 3 {
                        material_shades.insert(
                            idx,
                            [
                                shade[0].as_f64().unwrap_or(0.8) as f32,
                                shade[1].as_f64().unwrap_or(0.8) as f32,
                                shade[2].as_f64().unwrap_or(0.8) as f32,
                                1.0,
                            ],
                        );
                    }
                }
            }
        }
    }
    if let Some(mprops) = raw.pointer("/extensions/VRM/materialProperties").and_then(|v| v.as_array()) {
        for (idx, mp) in mprops.iter().enumerate() {
            let shader = mp.get("shader").and_then(|v| v.as_str()).unwrap_or("");
            if shader.to_ascii_lowercase().contains("mtoon") {
                mtoon_materials.insert(idx);
                if let Some(shade) = mp.pointer("/vectorProperties/_ShadeColor").and_then(|v| v.as_array()) {
                    if shade.len() >= 3 {
                        material_shades.insert(
                            idx,
                            [
                                shade[0].as_f64().unwrap_or(0.8) as f32,
                                shade[1].as_f64().unwrap_or(0.8) as f32,
                                shade[2].as_f64().unwrap_or(0.8) as f32,
                                1.0,
                            ],
                        );
                    }
                }
            }
        }
    }

    let node_to_mesh: HashMap<usize, usize> = doc
        .nodes()
        .filter_map(|n| n.mesh().map(|m| (n.index(), m.index())))
        .collect();

    if let Some(vrm1) = raw.pointer("/extensions/VRMC_vrm") {
        is_vrm1 = true;
        name = vrm1
            .pointer("/meta/name")
            .and_then(|v| v.as_str())
            .map(String::from);
        if let Some(map) = vrm1
            .pointer("/humanoid/humanBones")
            .and_then(|v| v.as_object())
        {
            for (bone_name, bone_val) in map {
                if let Some(n) = bone_val.get("node").and_then(|v| v.as_u64()) {
                    human_bones.insert(bone_name.clone(), n as usize);
                }
            }
        }
        for section in ["/expressions/preset", "/expressions/custom"] {
            if let Some(presets) = vrm1.pointer(section).and_then(|v| v.as_object()) {
                for (expr_name, expr_val) in presets {
                    let key = normalize_expression_name(expr_name);
                    if let Some(binds) = expr_val.get("morphTargetBinds").and_then(|v| v.as_array())
                    {
                        for b in binds {
                            let node_index =
                                b.get("node").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            let target_index =
                                b.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            let weight_scale =
                                b.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                            let mesh_index = node_to_mesh.get(&node_index).copied().unwrap_or(0);
                            bindings.entry(key.clone()).or_default().push(MorphBinding {
                                node_index,
                                mesh_index,
                                target_index,
                                weight_scale,
                            });
                        }
                    }
                    if let Some(tbinds) = expr_val
                        .get("textureTransformBinds")
                        .and_then(|v| v.as_array())
                    {
                        for tb in tbinds {
                            let material_index =
                                tb.get("material").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            let offset = tb
                                .get("offset")
                                .and_then(|v| v.as_array())
                                .map(|a| {
                                    [
                                        a.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                                        a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                                    ]
                                })
                                .unwrap_or([0.0, 0.0]);
                            let scale = tb
                                .get("scale")
                                .and_then(|v| v.as_array())
                                .map(|a| {
                                    [
                                        a.first().and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                                        a.get(1).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                                    ]
                                })
                                .unwrap_or([1.0, 1.0]);
                            tex_transforms
                                .entry(key.clone())
                                .or_default()
                                .push(TexTransformBinding {
                                    material_index,
                                    offset,
                                    scale,
                                });
                        }
                    }
                }
            }
        }
    } else if let Some(vrm0) = raw.pointer("/extensions/VRM") {
        name = vrm0
            .pointer("/meta/title")
            .and_then(|v| v.as_str())
            .map(String::from);
        if let Some(arr) = vrm0
            .pointer("/humanoid/humanBones")
            .and_then(|v| v.as_array())
        {
            for item in arr {
                if let (Some(bn), Some(n)) = (
                    item.get("bone").and_then(|v| v.as_str()),
                    item.get("node").and_then(|v| v.as_u64()),
                ) {
                    human_bones.insert(bn.to_string(), n as usize);
                }
            }
        }
        let mesh_to_node: HashMap<usize, usize> = node_to_mesh
            .iter()
            .map(|(&n, &m)| (m, n))
            .collect();
        if let Some(groups) = vrm0
            .pointer("/blendShapeMaster/blendShapeGroups")
            .and_then(|v| v.as_array())
        {
            for g in groups {
                let raw_name = g
                    .get("presetName")
                    .or_else(|| g.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                let key = normalize_expression_name(raw_name);
                if let Some(binds) = g.get("binds").and_then(|v| v.as_array()) {
                    for b in binds {
                        let mesh_index =
                            b.get("mesh").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let target_index =
                            b.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let weight_scale =
                            (b.get("weight").and_then(|v| v.as_f64()).unwrap_or(100.0) / 100.0)
                                as f32;
                        let node_index = mesh_to_node.get(&mesh_index).copied().unwrap_or(0);
                        bindings.entry(key.clone()).or_default().push(MorphBinding {
                            node_index,
                            mesh_index,
                            target_index,
                            weight_scale,
                        });
                    }
                }
            }
        }
    }

    if !human_bones.contains_key("head") {
        for n in doc.nodes() {
            if let Some(nm) = n.name() {
                if nm.to_ascii_lowercase().contains("head") {
                    human_bones.insert("head".to_string(), n.index());
                    break;
                }
            }
        }
    }

    (
        human_bones,
        bindings,
        tex_transforms,
        name,
        is_vrm1,
        material_shades,
        mtoon_materials,
    )
}

pub(crate) fn extract_mat_rotation(m: Mat4) -> Quat {
    let (_, rot, _) = m.to_scale_rotation_translation();
    rot.normalize()
}

pub(crate) fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-10 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

fn parse_vec3(val: Option<&serde_json::Value>, default: Vec3) -> Vec3 {
    val.and_then(|v| v.as_array())
        .filter(|a| a.len() >= 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(default.x as f64) as f32,
                a[1].as_f64().unwrap_or(default.y as f64) as f32,
                a[2].as_f64().unwrap_or(default.z as f64) as f32,
            )
        })
        .unwrap_or(default)
}

fn build_spring_joint(
    node: usize,
    tail_world: Vec3,
    center_inv: Mat4,
    world_mats: &[Mat4],
    hit_radius: f32,
    stiffness: f32,
    gravity_power: f32,
    gravity_dir: Vec3,
    drag_force: f32,
) -> Option<SpringJointState> {
    if node >= world_mats.len() {
        return None;
    }
    let head_world = world_mats[node].transform_point3(Vec3::ZERO);
    let diff = tail_world - head_world;
    let bone_length = diff.length();
    if bone_length < 1e-4 {
        return None;
    }
    let world_rot = extract_mat_rotation(world_mats[node]);
    let bone_axis = (world_rot.inverse() * (diff / bone_length)).normalize_or_zero();
    if bone_axis.length_squared() < 1e-6 {
        return None;
    }
    let tail_center = center_inv.transform_point3(tail_world);
    Some(SpringJointState {
        node,
        hit_radius,
        stiffness,
        gravity_power,
        gravity_dir: gravity_dir.normalize_or_zero(),
        drag_force,
        bone_axis,
        bone_length,
        current_tail: tail_center,
        prev_tail: tail_center,
    })
}

fn parse_spring_colliders(
    raw: &serde_json::Value,
    world_mats: &[Mat4],
) -> (Vec<SpringCollider>, Vec<Vec<usize>>) {
    let mut colliders = Vec::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();

    if let Some(sb) = raw.pointer("/extensions/VRMC_springBone") {
        if let Some(arr) = sb.get("colliders").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(node) = item.get("node").and_then(|v| v.as_u64()).map(|n| n as usize) else {
                    continue;
                };
                if node >= world_mats.len() {
                    continue;
                }
                let shape = if let Some(s) = item.pointer("/shape/sphere") {
                    SpringColliderShape::Sphere {
                        offset: parse_vec3(s.get("offset"), Vec3::ZERO),
                        radius: s.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.05) as f32,
                    }
                } else if let Some(c) = item.pointer("/shape/capsule") {
                    SpringColliderShape::Capsule {
                        offset: parse_vec3(c.get("offset"), Vec3::ZERO),
                        tail: parse_vec3(c.get("tail"), Vec3::ZERO),
                        radius: c.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.05) as f32,
                    }
                } else {
                    continue;
                };
                colliders.push(SpringCollider { node, shape });
            }
        }

        groups = sb
            .get("colliderGroups")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|g| {
                        g.get("colliders")
                            .and_then(|v| v.as_array())
                            .map(|cs| {
                                cs.iter()
                                    .filter_map(|v| v.as_u64().map(|x| x as usize))
                                    .collect()
                            })
                            .unwrap_or_default()
                    })
                    .collect()
            })
            .unwrap_or_default();
    } else if let Some(sec) = raw.pointer("/extensions/VRM/secondaryAnimation") {
        if let Some(cgs) = sec.get("colliderGroups").and_then(|v| v.as_array()) {
            for cg in cgs {
                let mut ids = Vec::new();
                if let Some(node) = cg.get("node").and_then(|v| v.as_u64()).map(|n| n as usize) {
                    if node < world_mats.len() {
                        if let Some(cs) = cg.get("colliders").and_then(|v| v.as_array()) {
                            for c in cs {
                                let off = c.get("offset");
                                let offset = Vec3::new(
                                    off.and_then(|o| o.get("x")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                                    off.and_then(|o| o.get("y")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                                    off.and_then(|o| o.get("z")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                                );
                                let radius = c.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.05) as f32;
                                let cid = colliders.len();
                                colliders.push(SpringCollider {
                                    node,
                                    shape: SpringColliderShape::Sphere { offset, radius },
                                });
                                ids.push(cid);
                            }
                        }
                    }
                }
                groups.push(ids);
            }
        }
    }

    (colliders, groups)
}

fn parse_spring_chains(
    raw: &serde_json::Value,
    nodes: &[NodeRest],
    world_mats: &[Mat4],
    groups: &[Vec<usize>],
    replaced_springs: &HashSet<String>,
) -> Vec<SpringChain> {
    let mut chains = Vec::new();

    if let Some(sb) = raw.pointer("/extensions/VRMC_springBone") {
        if let Some(springs) = sb.get("springs").and_then(|v| v.as_array()) {
            for sp in springs {
                if let Some(sp_name) = sp.get("name").and_then(|v| v.as_str()) {
                    if replaced_springs.contains(sp_name) {
                        continue;
                    }
                }
                let center_node = sp
                    .get("center")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
                    .filter(|&n| n < world_mats.len());
                let center_inv = center_node
                    .map(|c| world_mats[c].inverse())
                    .unwrap_or(Mat4::IDENTITY);
                let mut chain_colliders = Vec::new();
                if let Some(cgs) = sp.get("colliderGroups").and_then(|v| v.as_array()) {
                    for cg in cgs {
                        if let Some(gi) = cg.as_u64().map(|x| x as usize) {
                            if let Some(list) = groups.get(gi) {
                                chain_colliders.extend_from_slice(list);
                            }
                        }
                    }
                }
                let Some(j_arr) = sp.get("joints").and_then(|v| v.as_array()) else {
                    continue;
                };
                let mut joints = Vec::new();
                for pair in j_arr.windows(2) {
                    let Some(node) = pair[0].get("node").and_then(|v| v.as_u64()).map(|n| n as usize) else {
                        continue;
                    };
                    let Some(next_node) = pair[1].get("node").and_then(|v| v.as_u64()).map(|n| n as usize) else {
                        continue;
                    };
                    if next_node >= world_mats.len() {
                        continue;
                    }
                    let tail_world = world_mats[next_node].transform_point3(Vec3::ZERO);
                    let hit_radius =
                        pair[0].get("hitRadius").and_then(|v| v.as_f64()).unwrap_or(0.01) as f32;
                    let stiffness =
                        pair[0].get("stiffness").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                    let gravity_power =
                        pair[0].get("gravityPower").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                    let gravity_dir =
                        parse_vec3(pair[0].get("gravityDir"), Vec3::new(0.0, -1.0, 0.0));
                    let drag_force =
                        pair[0].get("dragForce").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;

                    if let Some(st) = build_spring_joint(
                        node,
                        tail_world,
                        center_inv,
                        world_mats,
                        hit_radius,
                        stiffness,
                        gravity_power,
                        gravity_dir,
                        drag_force,
                    ) {
                        joints.push(st);
                    }
                }
                if !joints.is_empty() {
                    chains.push(SpringChain {
                        center_node,
                        colliders: chain_colliders,
                        joints,
                        root_at: None,
                    });
                }
            }
        }
    } else if let Some(sec) = raw.pointer("/extensions/VRM/secondaryAnimation") {
        if let Some(bgs) = sec.get("boneGroups").and_then(|v| v.as_array()) {
            for bg in bgs {
                let hit_radius = bg.get("hitRadius").and_then(|v| v.as_f64()).unwrap_or(0.02) as f32;
                let stiffness = bg.get("stiffiness").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let gravity_power = bg.get("gravityPower").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let gdir = bg.get("gravityDir");
                let gravity_dir = Vec3::new(
                    gdir.and_then(|o| o.get("x")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    gdir.and_then(|o| o.get("y")).and_then(|v| v.as_f64()).unwrap_or(-1.0) as f32,
                    gdir.and_then(|o| o.get("z")).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                );
                let drag_force = bg.get("dragForce").and_then(|v| v.as_f64()).unwrap_or(0.4) as f32;
                let center_node = bg
                    .get("center")
                    .and_then(|v| v.as_i64())
                    .filter(|&n| n >= 0 && (n as usize) < world_mats.len())
                    .map(|n| n as usize);
                let center_inv = center_node
                    .map(|c| world_mats[c].inverse())
                    .unwrap_or(Mat4::IDENTITY);
                let mut chain_colliders = Vec::new();
                if let Some(cgs) = bg.get("colliderGroups").and_then(|v| v.as_array()) {
                    for cg in cgs {
                        if let Some(gi) = cg.as_u64().map(|x| x as usize) {
                            if let Some(list) = groups.get(gi) {
                                chain_colliders.extend_from_slice(list);
                            }
                        }
                    }
                }
                if let Some(bones) = bg.get("bones").and_then(|v| v.as_array()) {
                    for b in bones {
                        let Some(root) = b.as_u64().map(|n| n as usize) else {
                            continue;
                        };
                        let mut joints = Vec::new();
                        let mut stack = vec![root];
                        while let Some(curr) = stack.pop() {
                            if curr >= nodes.len() {
                                continue;
                            }
                            if let Some(&child) = nodes[curr].children.first() {
                                let tail_world = world_mats[child].transform_point3(Vec3::ZERO);
                                if let Some(st) = build_spring_joint(
                                    curr,
                                    tail_world,
                                    center_inv,
                                    world_mats,
                                    hit_radius,
                                    stiffness,
                                    gravity_power,
                                    gravity_dir,
                                    drag_force,
                                ) {
                                    joints.push(st);
                                }
                                for &c in &nodes[curr].children {
                                    stack.push(c);
                                }
                            }
                        }
                        if !joints.is_empty() {
                            chains.push(SpringChain {
                                center_node,
                                colliders: chain_colliders.clone(),
                                joints,
                                root_at: None,
                            });
                        }
                    }
                }
            }
        }
    }

    chains
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arms::SUNK;
    use crate::solid::{COARSE, Solid};
    use waytuber_core::{FaceTrackingSample, HandPose, Prop, Thing};
    use std::f32::consts::TAU;

    fn seed_san() -> VrmAvatar {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/Seed-san.vrm");
        VrmAvatar::load(&path, ModelKind::Vrm, SharedGpu::init().unwrap()).unwrap()
    }

    fn posed(avatar: &mut VrmAvatar, tracking: &TrackingFrame) -> (Vec3, Quat) {
        let pose = PoseOverride::default();
        (0..60).for_each(|_| avatar.update_skeleton(1.0 / 30.0, 0.0, tracking, &pose));
        let head = avatar.human_bones["head"];
        let turn = avatar.world_mats[head].to_scale_rotation_translation().1 * avatar.rest_world_rot[head].conjugate();
        (avatar.world_mats[head].w_axis.truncate(), turn)
    }

    #[test]
    fn a_packed_morph_is_told_apart_from_the_modelled_one_by_nobody() {
        for (pos, nrm) in [([0.031, -0.0007, 2e-5], [1.9, -0.003, -1.4]), ([-1.2, 0.4, 0.0], [-2.0, 2.0, 2.0])] {
            let [xy, z, turned] = GpuMorphEntry { pos, target_idx: 65, nrm, tame: 0.4 }.packed();
            let short = |bits: u32| f16::from_bits(bits as u16).to_f32();
            for (kept, by) in [short(xy), short(xy >> 16), short(z)].into_iter().zip(pos) {
                assert!((kept - by).abs() <= by.abs() / 2048.0 + f16::MIN_POSITIVE_SUBNORMAL.to_f32(), "{kept} instead of {by}");
            }
            let turned = [(turned << 21) as i32 >> 21, (turned << 10) as i32 >> 21, (turned as i32 >> 22) * 2];
            for (kept, by) in turned.into_iter().zip(nrm) {
                assert!((kept as f32 * MORPH_NORMAL_STEP - by).abs() <= MORPH_NORMAL_STEP * 1.01, "{kept} instead of {by}");
            }
            let (target, tame) = (z >> 16 & ((1 << MORPH_TARGET_BITS) - 1), (z >> 16 >> MORPH_TARGET_BITS) as f32 * MORPH_TAME_STEP);
            assert!(target == 65 && (tame - 0.4).abs() <= MORPH_TAME_STEP / 2.0, "{target} {tame}");
        }
    }

    #[test]
    fn skin_follows_all_the_bones_that_hold_it() {
        let sets = [vec![([3, 1, 4, 2], [0.3, 0.2, 0.2, 0.2]), ([7, 0, 0, 0], [0.0; 4])], vec![([9, 5, 0, 0], [0.06, 0.04, 0.0, 0.0]), ([0; 4], [0.0; 4])]];
        let (joints, shares) = skinned_by(sets.into_iter().map(Vec::into_iter), 2);
        assert_eq!((joints[0], joints[1][0]), ([3, 1, 4, 2, 9, 5, 0, 0], 7));
        assert_eq!(shares, [[0.3, 0.2, 0.2, 0.2, 0.06, 0.04, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]].map(|all| all.map(|share: f32| (share * 65535.0).round() as u16)));
    }

    #[test]
    fn a_fold_that_bones_share_belongs_to_one_of_them_but_is_not_firm() {
        let shared = |shares: [f32; 3]| {
            let set = [([4, 2, 9, 0], [shares[0], shares[1], shares[2], 0.0])];
            let (joints, shares) = skinned_by([set.into_iter()].into_iter(), 1);
            holder(&joints[0], &shares[0])
        };
        assert_eq!(shared([0.1, 0.8, 0.1]), (2, true));
        assert_eq!(shared([0.4, 0.3, 0.3]), (4, false));
    }

    #[test]
    fn a_face_looking_into_the_lens_keeps_looking_there_wherever_it_moves() {
        let mut avatar = seed_san();
        let (at_rest, _) = posed(&mut avatar, &TrackingFrame { native_direct: true, ..Default::default() });
        for (x, y, z) in [(0.25, 0.0, 0.0), (-0.2, 0.1, 0.3), (0.0, -0.15, -0.4)] {
            let moved = TrackingFrame { native_direct: true, head_x: x, head_y: y, head_z: z, ..Default::default() };
            let (at, turn) = posed(&mut avatar, &moved);
            let lens = avatar.lens(&PoseOverride::default());
            let [before, now] = [at_rest, at].map(|head| (lens - head).normalize());
            assert!((turn * before).distance(now) < 1e-3, "at {x} {y} {z} the face looks past the lens");
        }
    }

    #[test]
    fn turning_the_head_does_not_carry_it_away() {
        let mut avatar = seed_san();
        let still = TrackingFrame { native_direct: true, head_x: 0.1, ..Default::default() };
        let (at, _) = posed(&mut avatar, &still);
        for (yaw, pitch, roll) in [(0.0, 0.0, 0.7), (0.0, 0.0, -0.7), (0.6, 0.3, 0.0)] {
            let turned = TrackingFrame { head_yaw: yaw, head_pitch: pitch, head_roll: roll, ..still.clone() };
            assert!(posed(&mut avatar, &turned).0.distance(at) < 1e-4);
        }
    }

    #[test]
    fn a_model_that_faces_backwards_turns_the_same_way_for_the_viewer() {
        let mut avatar = seed_san();
        let turned = TrackingFrame { native_direct: true, head_yaw: 0.4, head_pitch: 0.2, head_roll: 0.3, ..Default::default() };
        let (_, forwards) = posed(&mut avatar, &turned);
        (avatar.facing_z_sign, avatar.is_vrm1) = (-1.0, false);
        let (_, backwards) = posed(&mut avatar, &turned);
        let round = facing(avatar.facing_z_sign);
        assert!(forwards.angle_between(round.conjugate() * backwards * round) < 1e-3);
    }

    fn depth_of_arms(avatar: &VrmAvatar) -> f32 {
        let (eyes, view) = (avatar.eyes.as_ref().unwrap(), avatar.view(&PoseOverride::default()));
        avatar.arms.iter().flatten().map(|arm| arm.deepest(&[], eyes, &avatar.figure, &view)).fold(0.0, f32::max)
    }

    #[test]
    fn arms_rise_from_where_they_hang_and_not_from_a_t_pose() {
        let mut avatar = seed_san();
        let wrists = |avatar: &VrmAvatar| ["leftHand", "rightHand"].map(|hand| avatar.world_mats[avatar.human_bones[hand]].w_axis.truncate());
        let nobody = FaceTrackingSample { detected: true, ..Default::default() };
        let turns = [("leftUpperArm", 0.4), ("rightUpperArm", -0.4)];
        let raised = turns.map(|(bone, angle)| (bone.to_owned(), Quat::from_rotation_z(angle).to_array()));
        let somebody = FaceTrackingSample { bone_rotations: raised.into(), ..nobody.clone() };
        posed(&mut avatar, &TrackingFrame { native_direct: true, ..Default::default() });
        let mut before = wrists(&avatar);
        for k in 1..=30 {
            let FaceTrackingSample { bone_rotations, .. } = FaceTrackingSample::between(&nobody, &somebody, k as f32 / 30.0);
            posed(&mut avatar, &TrackingFrame { native_direct: true, bone_rotations, ..Default::default() });
            let now = wrists(&avatar);
            assert!(before.iter().zip(now).all(|(before, now)| before.distance(now) < 0.05), "step {k}: {before:?} {now:?}");
            before = now;
        }
    }

    #[test]
    fn a_body_that_crosses_the_picture_does_not_throw_its_hair() {
        const HALF_A_SECOND: usize = 15;
        let mut avatar = seed_san();
        let at = |x: f32| TrackingFrame { native_direct: true, head_x: x, ..Default::default() };
        let hair = |avatar: &VrmAvatar| -> Vec<Vec3> {
            let joints = avatar.spring_chains.iter().filter(|chain| chain.center_node.is_none()).flat_map(|chain| &chain.joints);
            joints.map(|joint| (joint.current_tail - avatar.world_mats[joint.node].w_axis.truncate()).normalize()).collect()
        };
        posed(&mut avatar, &at(0.0));
        let calm = hair(&avatar);
        let mut swing = 0.0f32;
        for k in 0..HALF_A_SECOND * 3 {
            let x = 0.5 * (k as f32 / HALF_A_SECOND as f32).min(1.0);
            avatar.update_skeleton(1.0 / 30.0, 0.0, &at(x), &PoseOverride::default());
            swing = hair(&avatar).iter().zip(&calm).map(|(now, calm)| now.angle_between(*calm)).fold(swing, f32::max);
        }
        assert!(swing > 0.1 && swing < 0.6, "{swing}");
    }

    #[test]
    fn arms_seen_without_hands_never_sink_into_the_body() {
        let mut avatar = seed_san();
        for k in 0..8 * 8 {
            let turn = |angle: usize| Quat::from_axis_angle(Vec3::new(0.0, 0.6, -0.8), angle as f32 * TAU / 8.0).to_array();
            let bone_rotations = [("leftUpperArm", turn(k % 8)), ("leftLowerArm", turn(k / 8))]
                .map(|(bone, turn)| (bone.to_owned(), turn))
                .into();
            posed(&mut avatar, &TrackingFrame { native_direct: true, bone_rotations, ..Default::default() });
            let deep = depth_of_arms(&avatar);
            assert!(deep < SUNK, "pose {k} is {deep} eye spans deep");
        }
    }

    #[test]
    fn hanging_arms_rest_on_a_wide_body_instead_of_in_it() {
        let mut avatar = seed_san();
        let (belly, stout) = (Vec3::new(0.0, -7.0, -1.0), Vec3::new(5.0, 3.0, 2.0));
        let corner = |up: f32, round: f32| belly + stout * Vec3::new((1.0 - up * up).sqrt() * round.cos(), up, (1.0 - up * up).sqrt() * round.sin());
        let flesh: Vec<_> = (0..16 * 16)
            .map(|k| {
                let (up, round) = ((k % 16) as f32 / 8.0 - 1.0, (k / 16) as f32 / 16.0 * TAU);
                [corner(up, round), corner(up + 0.125, round), corner(up, round + TAU / 16.0)]
            })
            .collect();
        avatar.figure.body = Solid::of(&flesh, COARSE);
        let mut modelled = vec![Mat4::IDENTITY; avatar.nodes.len()];
        for &node in &avatar.topo_order {
            let rest = &avatar.nodes[node];
            let above = rest.parent.map_or(Mat4::IDENTITY, |parent| modelled[parent]);
            modelled[node] = above * Mat4::from_scale_rotation_translation(rest.scale, rest.rotation, rest.translation);
        }
        avatar.arms.iter_mut().flatten().for_each(ArmRig::unsettled);
        avatar.settle(&modelled);
        posed(&mut avatar, &TrackingFrame { native_direct: true, ..Default::default() });
        let (eyes, view) = (avatar.eyes.as_ref().unwrap(), avatar.view(&PoseOverride::default()));
        for bone in ["leftHand", "rightHand"] {
            let at = eyes.from_between(&view, avatar.world_mats[avatar.human_bones[bone]].w_axis.truncate());
            let deep = avatar.figure.body.as_ref().unwrap().depth(at);
            assert!(deep < 0.0, "{bone} is {deep} eye spans inside the belly");
        }
    }

    #[test]
    fn a_hand_reaching_through_or_behind_a_turning_head_never_enters_it() {
        let mut avatar = seed_san();
        for k in 0..1200 {
            let part = k as f32 / 240.0 * 1.0137 * TAU;
            let palm_at = [2.4 * (part * 3.0).sin(), 0.4 + 1.6 * (part * 2.0).cos(), -1.2 + 2.2 * (part * 5.0).cos()];
            let joints = std::array::from_fn(|joint| [0.0, joint as f32 * 0.06 - 0.6, 0.0]);
            let hand = HandPose { share: 1.0, palm_at, joints, elbow: [0.4, -0.9, 0.0], touch: 0.0 };
            let tracking = TrackingFrame { native_direct: true, head_yaw: 0.8 * part.sin(), hands: [Some(hand), None], ..Default::default() };
            avatar.update_skeleton(1.0 / 30.0, 0.0, &tracking, &PoseOverride::default());
            let deep = depth_of_arms(&avatar);
            assert!(deep < SUNK, "frame {k} is {deep} eye spans deep");
        }
    }

    fn clasping(gap: f32) -> TrackingFrame {
        let hand = |side: usize| {
            let palm_at = [gap * [1.0, -1.0][side], -3.5, 3.0];
            let joints = std::array::from_fn(|joint| [0.0, joint as f32 * 0.06 - 0.6, 0.0]);
            HandPose { share: 1.0, palm_at, joints, elbow: [0.4 * [1.0, -1.0][side], -0.9, 0.0], touch: 0.0 }
        };
        TrackingFrame { native_direct: true, hands: [Some(hand(0)), Some(hand(1))], ..Default::default() }
    }

    #[test]
    fn a_thing_in_the_hand_is_framed_where_it_is_drawn() {
        let mut avatar = seed_san();
        let mut framed = |things: Vec<Thing>| {
            let tracking = TrackingFrame { things, ..clasping(1.0) };
            posed(&mut avatar, &tracking);
            (0..90).for_each(|_| avatar.frame(&tracking, &PoseOverride::default(), 16.0 / 9.0, 1.0 / 30.0));
            avatar.framing.now
        };
        let empty = framed(Vec::new());
        let bottle = Thing { look: Look::Prop(Prop::Bottle), spot: Spot::Hand { side: 0, hold: Hold::default() }, share: 1.0, tint: None };
        let moved = framed(vec![bottle]).centre.distance(empty.centre);
        assert!(moved < 0.1, "a bottle in front of the chest moves the picture by {moved} m");
    }

    #[test]
    fn hands_brought_together_never_enter_each_other() {
        let mut avatar = seed_san();
        let entered = |avatar: &VrmAvatar| {
            let (eyes, view) = (avatar.eyes.as_ref().unwrap(), avatar.view(&PoseOverride::default()));
            let [Some(left), Some(right)] = &avatar.arms else { panic!("an arm is missing") };
            right.deepest(&left.rods(eyes, &view), eyes, &avatar.figure, &view)
        };
        for k in 0..90 {
            avatar.update_skeleton(1.0 / 30.0, 0.0, &clasping(3.0 - k as f32 * 0.05), &PoseOverride::default());
            let deep = entered(&avatar);
            assert!(deep < SUNK, "frame {k}: one hand is {deep} eye spans inside the other");
        }
    }

    #[test]
    fn hands_come_and_go_without_a_snap() {
        let mut avatar = seed_san();
        let held = clasping(1.0);
        posed(&mut avatar, &TrackingFrame { native_direct: true, ..Default::default() });
        let mut path = Vec::new();
        for k in 0..90 {
            let share = (k as f32 / 10.0).min((90 - k) as f32 / 10.0).clamp(0.0, 1.0);
            let share = share * share * (3.0 - 2.0 * share);
            let hands = held.hands.map(|hand| hand.map(|hand| HandPose { share, ..hand }));
            avatar.update_skeleton(1.0 / 30.0, 0.0, &TrackingFrame { hands, ..held.clone() }, &PoseOverride::default());
            let (eyes, view) = (avatar.eyes.as_ref().unwrap(), avatar.view(&PoseOverride::default()));
            path.push(eyes.from_between(&view, view.at(avatar.human_bones["leftHand"])));
        }
        let kick = path.windows(3).map(|at| (at[2] - 2.0 * at[1] + at[0]).length()).fold(0.0, f32::max);
        assert!(kick < 0.6, "the hand is kicked by {kick} eye spans within a frame");
    }

    #[test]
    fn every_fingertip_feels_what_it_touches() {
        let avatar = seed_san();
        for (arm, side) in avatar.arms.iter().flatten().zip(["left", "right"]) {
            for finger in ["Thumb", "Index", "Middle", "Ring", "Little"] {
                let tip = format!("{side}{finger}Distal");
                assert!(arm.feels(avatar.human_bones[&tip]), "{tip} is never kept out of anything");
            }
        }
    }

    #[test]
    fn an_arm_the_body_raises_while_its_hand_fades_never_snaps() {
        let mut avatar = seed_san();
        let turn = |up: f32| Quat::from_rotation_z(up - 1.2).to_array();
        let mut path = Vec::new();
        for k in -30..60 {
            let share = (1.0 - k as f32 / 30.0).clamp(0.0, 1.0).powi(2);
            let hands = clasping(3.0).hands.map(|hand| hand.map(|hand| HandPose { share, ..hand }).filter(|_| share > 0.0));
            let bone_rotations = [("leftUpperArm".to_owned(), turn((k as f32 * 0.1 - 1.5).clamp(0.0, 2.4)))].into();
            let tracking = TrackingFrame { native_direct: true, hands, bone_rotations, ..Default::default() };
            avatar.update_skeleton(1.0 / 30.0, 0.0, &tracking, &PoseOverride::default());
            let (eyes, view) = (avatar.eyes.as_ref().unwrap(), avatar.view(&PoseOverride::default()));
            path.push(eyes.from_between(&view, view.at(avatar.human_bones["leftHand"])));
        }
        let kick = path[30..].windows(3).map(|at| (at[2] - 2.0 * at[1] + at[0]).length()).fold(0.0, f32::max);
        assert!(kick < 0.8, "the hand is kicked by {kick} eye spans within a frame");
    }

    #[test]
    fn a_hand_that_turns_over_never_flips_its_elbow() {
        let mut avatar = seed_san();
        let mut path = Vec::new();
        for k in 0..90 {
            let way = if k / 15 % 2 == 0 { 0.06 } else { -0.06 };
            let joints = std::array::from_fn(|joint| [0.0, (joint as f32 - 10.0) * way, 0.0]);
            let hands = clasping(3.0).hands.map(|hand| hand.map(|hand| HandPose { joints, ..hand }));
            avatar.update_skeleton(1.0 / 30.0, 0.0, &TrackingFrame { native_direct: true, hands, ..Default::default() }, &PoseOverride::default());
            let (eyes, view) = (avatar.eyes.as_ref().unwrap(), avatar.view(&PoseOverride::default()));
            path.push(eyes.from_between(&view, view.at(avatar.human_bones["leftLowerArm"])));
        }
        let step = path[30..].windows(2).map(|at| at[1].distance(at[0])).fold(0.0, f32::max);
        assert!(step < 0.7, "the elbow swings {step} eye spans within a frame");
    }

    #[test]
    fn arms_let_go_return_to_the_pose_they_rest_in() {
        let mut avatar = seed_san();
        let still = TrackingFrame { native_direct: true, ..Default::default() };
        let wrists = |avatar: &VrmAvatar| ["leftHand", "rightHand"].map(|bone| avatar.world_mats[avatar.human_bones[bone]].w_axis.truncate());
        posed(&mut avatar, &still);
        let resting = wrists(&avatar);
        posed(&mut avatar, &clasping(0.0));
        posed(&mut avatar, &still);
        for (was, now) in resting.into_iter().zip(wrists(&avatar)) {
            assert!(was.distance(now) < 0.01, "a hand rests {} m away from its place", was.distance(now));
        }
    }

    #[test]
    fn a_stiff_jaw_opens_as_far_as_a_human_one_without_overshooting() {
        let mut avatar = seed_san();
        avatar.jaw_gain = 1.8;
        assert!((avatar.moved("jaw", 0.05) / 0.05 - 1.8).abs() < 0.05);
        let steps: Vec<f32> = (0..=20).map(|k| avatar.moved("jaw", k as f32 * 0.05)).collect();
        assert!(steps.windows(2).all(|pair| pair[1] > pair[0]) && steps[20] == 1.0);
        assert_eq!(avatar.moved("smile", 0.3), 0.3);
        assert_eq!(avatar.moved("close", -0.1), -0.1);
    }

    #[test]
    fn the_lining_of_the_mouth_is_dark_flesh_and_the_face_around_it_keeps_its_skin() {
        let cavity = Cavity::within(Vec3::new(-0.03, 1.51, 0.015), Vec3::new(0.03, 1.56, 0.107));
        let [throat, palate, cheek, lip] = [
            (Vec3::new(0.0, 1.54, 0.01), Vec3::Z),
            (Vec3::new(0.0, 1.575, 0.05), Vec3::NEG_Y),
            (Vec3::new(0.04, 1.53, 0.06), Vec3::X),
            (Vec3::new(0.0, 1.55, 0.115), Vec3::NEG_Y),
        ]
        .map(|(at, normal)| cavity.tint(at, normal));
        assert_eq!([throat, palate], [LINING; 2]);
        assert_eq!([cheek, lip], [Vec3::ONE; 2]);
    }

    #[test]
    fn a_faint_smile_shape_smiles_as_wide_as_a_human_one() {
        let mut avatar = seed_san();
        avatar.smile = Smile { gain: 1.8, eager: 1.0 };
        for smile in ["smilel", "smiler", "mouthsmileleft"] {
            assert!((avatar.moved(smile, 0.5) - 0.9).abs() < 1e-6);
        }
        assert_eq!(avatar.moved("frownl", 0.5), 0.5);
    }

    #[test]
    fn corners_that_hang_like_jowls_rise_early_in_a_smile() {
        let smiled = [-0.08, 0.08].map(|x| (Vec3::new(x, -0.05, 0.0), 0.026));
        let jaw = [Vec3::Z * 0.01, Vec3::new(0.07, 0.04, 0.01), Vec3::new(0.0, 0.03, -0.01)].map(|at| (at, 0.02));
        assert!((hanging_corners(&smiled, &jaw, 1.0) - 0.05).abs() < 1e-6);
        let level = smiled.map(|(at, by)| (at.with_y(0.0), by));
        assert_eq!(hanging_corners(&level, &jaw, 1.0), 0.0);
        let [stiff, jowls] = [1.0, 2.0].map(|eager| Smile { gain: 1.0, eager });
        assert!(jowls.moved(0.5) > stiff.moved(0.5) + 0.2);
        assert_eq!([jowls.moved(0.0), jowls.moved(1.0)], [0.0, 1.0]);
    }

    #[test]
    fn a_stiff_brow_moves_visibly_from_a_small_raise_and_never_flies_off() {
        let brows = Brows { gain: 3.0, most: 2.5 };
        assert!(brows.moved(0.3) > 0.7);
        let steps: Vec<f32> = (0..=30).map(|k| brows.moved(k as f32 * 0.1)).collect();
        assert!(steps[0] == 0.0 && steps.windows(2).all(|pair| pair[1] > pair[0]) && steps[30] < 2.5);
        assert_eq!(Brows::AS_MODELLED.moved(0.3), 0.3);
    }
}
