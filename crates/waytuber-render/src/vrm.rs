use crate::extensions::{
    ClothSim, GpuStrandGroup, JiggleBone, StrandPipeline, parse_waytuber_cloth,
    parse_waytuber_jiggle, parse_waytuber_strands, step_jiggle_bones,
};
use crate::{AvatarBackend, FrameBuffer, RenderContext, RenderTimings};
use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use waytuber_core::{ModelEntry, ModelKind, PoseOverride, TrackingFrame};
use wgpu::util::DeviceExt;

const MSAA_SAMPLES: u32 = 4;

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
    pos: vec3<f32>,
    target_idx: u32,
    nrm: vec3<f32>,
    _pad: u32,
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
    @location(5) joint_weights: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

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
            let w = morph_weights[e.target_idx];
            if (w != 0.0) {
                pos = pos + e.pos * w;
                nrm = nrm + e.nrm * w;
            }
        }
    }

    let skin_mat =
        in.joint_weights.x * joints[in.joint_indices.x] +
        in.joint_weights.y * joints[in.joint_indices.y] +
        in.joint_weights.z * joints[in.joint_indices.z] +
        in.joint_weights.w * joints[in.joint_indices.w];

    let skinned_pos = skin_mat * vec4<f32>(pos, 1.0);
    let skinned_nrm = (skin_mat * vec4<f32>(nrm, 0.0)).xyz;

    let world = uniforms.model * skinned_pos;
    out.clip_pos = uniforms.view_proj * world;
    out.world_pos = world.xyz;
    let n_world = (uniforms.model * vec4<f32>(skinned_nrm, 0.0)).xyz;
    out.world_normal = normalize(n_world + vec3<f32>(0.0, 0.0, 0.0001));
    out.uv = in.uv * uniforms.uv_transform.xy + uniforms.uv_transform.zw;
    out.color = in.color;
    return out;
}

const PI: f32 = 3.14159265359;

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
    color = color + (diffuse_ibl + spec_ibl) * ao + uniforms.emissive.rgb;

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
    pub joint_indices: [u32; 4],
    pub joint_weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMorphEntry {
    pos: [f32; 3],
    target_idx: u32,
    nrm: [f32; 3],
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    base_color: [f32; 4],
    shade_color: [f32; 4],
    light_dir: [f32; 4],
    camera_pos: [f32; 4],
    uv_transform: [f32; 4],
    params: [f32; 4],
    pbr_factors: [f32; 4],
    emissive: [f32; 4],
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
                                format: wgpu::VertexFormat::Uint32x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 64,
                                shader_location: 5,
                                format: wgpu::VertexFormat::Float32x4,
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
            contents: bytemuck::bytes_of(&GpuMorphEntry::zeroed()),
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

    fn upload_texture_view(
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

    fn create_material_bind_group(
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
                contents: bytemuck::cast_slice(entries),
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

struct PendingReadback {
    submission: Option<wgpu::SubmissionIndex>,
    rx: std::sync::mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
}

struct OffscreenTarget {
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    msaa_color_view: wgpu::TextureView,
    resolve_view: wgpu::TextureView,
    resolve_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    readback: [wgpu::Buffer; 2],
    pending: [Option<PendingReadback>; 2],
    write_slot: usize,
    primed: bool,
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

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let buf_size = (padded_bytes_per_row * height) as u64;

        let make_readback = |label| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: buf_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };

        Self {
            width,
            height,
            padded_bytes_per_row,
            msaa_color_view,
            resolve_view,
            resolve_texture,
            depth_view,
            readback: [
                make_readback("waytuber-readback-0"),
                make_readback("waytuber-readback-1"),
            ],
            pending: [None, None],
            write_slot: 0,
            primed: false,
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
    tex_transform_bindings: BTreeMap<String, Vec<TexTransformBinding>>,
    camera_focus: Vec3,
    camera_distance: f32,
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

                let colors: Vec<[f32; 4]> = reader
                    .read_colors(0)
                    .map(|c| c.into_rgba_f32().collect())
                    .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; base_positions.len()]);

                let joint_indices: Vec<[u32; 4]> = reader
                    .read_joints(0)
                    .map(|j| {
                        j.into_u16()
                            .map(|v| [v[0] as u32, v[1] as u32, v[2] as u32, v[3] as u32])
                            .collect()
                    })
                    .unwrap_or_else(|| vec![[0, 0, 0, 0]; base_positions.len()]);

                let joint_weights: Vec<[f32; 4]> = reader
                    .read_weights(0)
                    .map(|w| {
                        w.into_f32()
                            .map(|v| {
                                let sum = v[0] + v[1] + v[2] + v[3];
                                if sum > 1e-5 {
                                    [v[0] / sum, v[1] / sum, v[2] / sum, v[3] / sum]
                                } else {
                                    [1.0, 0.0, 0.0, 0.0]
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; base_positions.len()]);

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
                                    _pad: 0,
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
                                    _pad: 0,
                                });
                            }
                        }
                    }
                }
                let morph = if morph_target_count > 0 {
                    let mut offsets = Vec::with_capacity(base_positions.len() + 1);
                    let mut entries = Vec::new();
                    offsets.push(0u32);
                    for list in per_vert_morphs {
                        entries.extend(list);
                        offsets.push(entries.len() as u32);
                    }
                    if entries.is_empty() {
                        None
                    } else {
                        let (weights_buffer, bind_group) =
                            gpu.create_morph_buffers(&offsets, &entries, morph_target_count);
                        Some(GpuMorph {
                            target_count: morph_target_count,
                            last_weights: vec![0.0; morph_target_count],
                            weights_buffer,
                            bind_group,
                        })
                    }
                } else {
                    None
                };

                for p in &base_positions {
                    let wp = world.transform_point3(Vec3::from_array(*p));
                    min_bound = min_bound.min(wp);
                    max_bound = max_bound.max(wp);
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

                let mat = primitive.material();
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
                let emissive = [em[0], em[1], em[2], 0.0];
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
        let (camera_focus, camera_distance) = if let Some(&h_idx) = human_bones.get("head") {
            let head_pos = world_mats[h_idx].transform_point3(Vec3::ZERO);
            let focus = Vec3::new(head_pos.x, head_pos.y - 0.04, head_pos.z);
            let dist = if size.y > 0.9 {
                1.22
            } else {
                (size.length() * 1.6).max(0.55)
            };
            (focus, dist)
        } else {
            let focus = if size.y > 0.9 {
                Vec3::new(center.x, max_bound.y - size.y * 0.25, center.z)
            } else {
                center
            };
            let dist = if size.y > 0.9 {
                1.22
            } else {
                (size.length() * 1.5).max(0.55)
            };
            (focus, dist)
        };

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

        let facing_z_sign = if kind == ModelKind::Vrm && !is_vrm1 {
            -1.0
        } else {
            1.0
        };

        Ok(Self {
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
            tex_transform_bindings,
            camera_focus,
            camera_distance,
            facing_z_sign,
            is_vrm1,
            last_timings: RenderTimings::default(),
        })
    }

    fn update_skeleton(&mut self, dt: f32, time_sec: f32, tracking: &TrackingFrame, pose: &PoseOverride) {
        let sign = self.facing_z_sign;
        let yaw = (tracking.head_yaw + pose.yaw_deg.to_radians()) * sign;
        let pitch = -(tracking.head_pitch + pose.pitch_deg.to_radians());
        let roll = -(tracking.head_roll + pose.roll_deg.to_radians()) * sign;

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

        let mut target_norm_rot: HashMap<usize, Quat> = HashMap::new();
        let mut bone_pos: HashMap<usize, Vec3> = HashMap::new();

        if let Some(&idx) = self.human_bones.get("hips") {
            bone_pos.insert(
                idx,
                Vec3::new(
                    tracking.head_x * 0.06 * sign + sway * 0.008,
                    tracking.head_y * 0.03 + (breath - 0.5) * 0.006,
                    0.0,
                ),
            );
        }

        let spine_base = Quat::from_euler(
            glam::EulerRot::YXZ,
            yaw * 0.12,
            pitch * 0.12 + (breath - 0.5) * 0.018,
            roll * 0.12 + sway * 0.015,
        );
        if let Some(&idx) = self.human_bones.get("spine") {
            let tracked = tracking
                .bone_rotations
                .get("spine")
                .map(|q| to_model_norm(Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize()))
                .unwrap_or(Quat::IDENTITY);
            target_norm_rot.insert(idx, (spine_base * tracked).normalize());
        }
        if let Some(&idx) = self.human_bones.get("chest") {
            let chest_base = Quat::from_euler(
                glam::EulerRot::YXZ,
                yaw * 0.16,
                pitch * 0.16 + (breath - 0.5) * 0.022,
                roll * 0.16,
            );
            let tracked = tracking
                .bone_rotations
                .get("chest")
                .map(|q| to_model_norm(Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize()))
                .unwrap_or(Quat::IDENTITY);
            target_norm_rot.insert(idx, (chest_base * tracked).normalize());
        }
        if let Some(&idx) = self.human_bones.get("neck") {
            target_norm_rot.insert(
                idx,
                Quat::from_euler(glam::EulerRot::YXZ, yaw * 0.28, pitch * 0.28, roll * 0.28),
            );
        }
        if let Some(&idx) = self.human_bones.get("head") {
            target_norm_rot.insert(
                idx,
                Quat::from_euler(glam::EulerRot::YXZ, yaw * 0.52, pitch * 0.52, roll * 0.52),
            );
        }

        let arm_down = 1.24f32;
        let default_arms: [(&str, Quat); 4] = [
            (
                "leftUpperArm",
                to_model_norm(Quat::from_euler(
                    glam::EulerRot::ZXY,
                    -arm_down + (breath - 0.5) * 0.025,
                    -0.05,
                    0.06,
                )),
            ),
            (
                "rightUpperArm",
                to_model_norm(Quat::from_euler(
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
                let q = tracking
                    .bone_rotations
                    .get(name)
                    .map(|raw| {
                        let q = Quat::from_xyzw(raw[0], raw[1], raw[2], raw[3]);
                        if q.length_squared() > 1e-8 {
                            to_model_norm(q.normalize())
                        } else {
                            rest_pose
                        }
                    })
                    .unwrap_or(rest_pose);
                target_norm_rot.insert(idx, q);
            }
        }

        for (bone_name, raw) in &tracking.bone_rotations {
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
                let q = Quat::from_xyzw(raw[0], raw[1], raw[2], raw[3]);
                if q.length_squared() > 1e-8 {
                    target_norm_rot.insert(idx, to_model_norm(q.normalize()));
                }
            }
        }

        for eye_name in ["leftEye", "rightEye"] {
            if let Some(&idx) = self.human_bones.get(eye_name) {
                target_norm_rot.insert(
                    idx,
                    Quat::from_euler(
                        glam::EulerRot::YXZ,
                        gaze_x * 0.22 * sign,
                        -gaze_y * 0.16,
                        0.0,
                    ),
                );
            }
        }

        let alpha = 1.0 - (-16.0 * dt.clamp(0.001, 0.1)).exp();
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
                        let rest = &self.nodes[node];
                        self.local_mats[node] = Mat4::from_scale_rotation_translation(
                            rest.scale,
                            new_local_rot,
                            rest.translation,
                        );
                        self.propagate_subtree_world(node);
                    }
                }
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

        let mut apply = |name: &str, w: f32| {
            let clamped = w.clamp(0.0, 1.0);
            if clamped <= 0.002 {
                return;
            }
            if let Some(bindings) = self.expression_bindings.get(name) {
                for b in bindings {
                    let entry = weights
                        .entry((b.node_index, b.mesh_index, b.target_index))
                        .or_insert(0.0);
                    *entry = entry.max((clamped * b.weight_scale).clamp(0.0, 1.0));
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

        let model_has_arkit = self.expression_bindings.contains_key("jawopen")
            || self.expression_bindings.contains_key("mouthsmileleft")
            || self.expression_bindings.contains_key("browdownleft");
        let use_arkit = model_has_arkit && !tracking.arkit.is_empty();

        if use_arkit {
            for (shape, &w) in &tracking.arkit {
                apply(&normalize_expression_name(shape), w);
            }
            if !tracking.arkit.contains_key("eyeBlinkLeft") && !tracking.arkit.contains_key("eyeBlinkRight") {
                if self.expression_bindings.contains_key("blinkleft")
                    && self.expression_bindings.contains_key("blinkright")
                {
                    apply("blinkleft", tracking.blink_left);
                    apply("blinkright", tracking.blink_right);
                } else {
                    apply("blink", tracking.blink_left.max(tracking.blink_right));
                }
            }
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
                apply("blinkleft", bl);
                apply("blinkright", br);
            } else {
                apply("blink", bl.max(br));
            }

            apply("aa", tracking.mouth_aa.max(tracking.mouth_open * 0.85));
            apply("ih", tracking.mouth_ih);
            apply("ou", tracking.mouth_ou);
            apply("ee", tracking.mouth_ee);
            apply("oh", tracking.mouth_oh);
        }

        let gx = (tracking.eye_gaze_x + pose.look_x).clamp(-1.0, 1.0);
        let gy = (tracking.eye_gaze_y + pose.look_y).clamp(-1.0, 1.0);
        if gx > 0.02 {
            apply("lookright", gx);
        } else if gx < -0.02 {
            apply("lookleft", -gx);
        }
        if gy > 0.02 {
            apply("lookup", gy);
        } else if gy < -0.02 {
            apply("lookdown", -gy);
        }

        for (expr, &w) in &tracking.expressions {
            apply(&normalize_expression_name(expr), w);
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

    fn last_timings(&self) -> RenderTimings {
        self.last_timings
    }

    fn render(
        &mut self,
        ctx: &RenderContext,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
        out: &mut FrameBuffer,
    ) -> Result<()> {
        let t_start = std::time::Instant::now();
        let needs_resize = self
            .target
            .as_ref()
            .is_none_or(|t| t.width != ctx.width || t.height != ctx.height);
        if needs_resize {
            self.target = Some(OffscreenTarget::new(&self.gpu, ctx.width, ctx.height));
        }

        self.update_skeleton(ctx.dt, ctx.time_sec, tracking, pose);
        let (morph_weights, tex_transforms) = self.evaluate_expressions(tracking, pose);
        let t_after_phys = std::time::Instant::now();

        let aspect = ctx.width as f32 / ctx.height.max(1) as f32;
        let zoom = pose.zoom.clamp(0.35, 3.5);
        let cam_dist = self.camera_distance / zoom;
        let focus = self.camera_focus
            + Vec3::new(
                -pose.offset_x * self.camera_distance * 0.5,
                -pose.offset_y * self.camera_distance * 0.5,
                0.0,
            );
        let cam_pos = focus + Vec3::new(0.0, 0.02, cam_dist * self.facing_z_sign);
        let view = look_at_rh(cam_pos, focus, Vec3::Y);
        let proj = perspective_rh(28.0f32.to_radians(), aspect, 0.05, 50.0);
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

        let target = self.target.as_mut().expect("offscreen target initialized");
        let cur_slot = target.write_slot;
        let prev_slot = 1 - cur_slot;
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
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.resolve_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &target.readback[cur_slot],
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(target.padded_bytes_per_row),
                    rows_per_image: Some(target.height),
                },
            },
            wgpu::Extent3d {
                width: target.width,
                height: target.height,
                depth_or_array_layers: 1,
            },
        );

        let t_before_submit = std::time::Instant::now();
        let submission = self.gpu.queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        target.readback[cur_slot]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        target.pending[cur_slot] = Some(PendingReadback { submission, rx });
        target.write_slot = prev_slot;

        let read_slot = if !target.primed {
            target.primed = true;
            Some(cur_slot)
        } else if target.pending[prev_slot].is_some() {
            Some(prev_slot)
        } else {
            None
        };

        if let Some(slot) = read_slot {
            let pending = target.pending[slot].take().expect("pending readback");
            let _ = self.gpu.device.poll(wgpu::PollType::Wait {
                submission_index: pending.submission,
                timeout: None,
            });
            pending
                .rx
                .recv()
                .context("waiting for GPU readback")?
                .map_err(|e| anyhow!("GPU buffer map failed: {e}"))?;

            let slice = target.readback[slot].slice(..);
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| anyhow!("GPU map range failed: {e}"))?;
            let row_bytes = (target.width * 4) as usize;
            let stride = target.padded_bytes_per_row as usize;
            if stride == row_bytes {
                out.rgba[..row_bytes * target.height as usize]
                    .copy_from_slice(&mapped[..row_bytes * target.height as usize]);
            } else {
                for y in 0..target.height as usize {
                    let src = &mapped[y * stride..y * stride + row_bytes];
                    let dst = &mut out.rgba[y * row_bytes..(y + 1) * row_bytes];
                    dst.copy_from_slice(src);
                }
            }
            drop(mapped);
            target.readback[slot].unmap();
        } else {
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        }
        let t_end = std::time::Instant::now();
        self.last_timings = RenderTimings {
            physics_ms: t_after_phys.duration_since(t_start).as_secs_f32() * 1e3,
            encode_ms: t_before_submit.duration_since(t_after_phys).as_secs_f32() * 1e3,
            gpu_readback_ms: t_end.duration_since(t_before_submit).as_secs_f32() * 1e3,
        };

        Ok(())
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

fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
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

fn perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Mat4 {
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
                            });
                        }
                    }
                }
            }
        }
    }

    chains
}
