use crate::{AvatarBackend, FrameBuffer, RenderContext};
use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use waytuber_core::{ModelEntry, ModelKind, PoseOverride, TrackingFrame};
use wgpu::util::DeviceExt;

const SHADER_WGSL: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    base_color: vec4<f32>,
    light_dir: vec4<f32>,
    camera_pos: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(1) @binding(0)
var base_tex: texture_2d<f32>;

@group(1) @binding(1)
var base_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let world = uniforms.model * vec4<f32>(in.position, 1.0);
    out.clip_pos = uniforms.view_proj * world;
    out.world_pos = world.xyz;
    out.world_normal = normalize((uniforms.model * vec4<f32>(in.normal, 0.0)).xyz);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let texel = textureSample(base_tex, base_sampler, in.uv);
    let albedo = texel * uniforms.base_color;
    if (albedo.a < 0.08) {
        discard;
    }

    let n = normalize(in.world_normal);
    let l = normalize(uniforms.light_dir.xyz);
    let v = normalize(uniforms.camera_pos.xyz - in.world_pos);

    let ndotl = dot(n, l);
    let toon = smoothstep(-0.08, 0.16, ndotl) * 0.42 + 0.58;
    let fill = max(dot(n, normalize(vec3<f32>(-0.5, 0.3, 0.6))), 0.0) * 0.18;
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.24;

    let shaded = albedo.rgb * (toon + fill) + vec3<f32>(0.92, 0.96, 1.0) * fresnel;
    return vec4<f32>(clamp(shaded, vec3<f32>(0.0), vec3<f32>(1.0)), albedo.a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    base_color: [f32; 4],
    light_dir: [f32; 4],
    camera_pos: [f32; 4],
}

#[derive(Clone)]
pub struct SharedGpu {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub pipeline: Arc<wgpu::RenderPipeline>,
    pub uniform_layout: Arc<wgpu::BindGroupLayout>,
    pub texture_layout: Arc<wgpu::BindGroupLayout>,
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
            label: Some("waytuber-mtoon-shader"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("waytuber-pipeline-layout"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&texture_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("waytuber-mtoon-pipeline"),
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
                    ],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("waytuber-linear-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            pipeline: Arc::new(pipeline),
            uniform_layout: Arc::new(uniform_layout),
            texture_layout: Arc::new(texture_layout),
            sampler: Arc::new(sampler),
            adapter_name,
        })
    }

    fn create_texture_bind_group(&self, rgba: &[u8], width: u32, height: u32) -> wgpu::BindGroup {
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
            format: wgpu::TextureFormat::Rgba8Unorm,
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
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waytuber-material-bg"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }
}

struct OffscreenTarget {
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    color_view: wgpu::TextureView,
    color_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    readback: wgpu::Buffer,
}

impl OffscreenTarget {
    fn new(gpu: &SharedGpu, width: u32, height: u32) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let color_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("waytuber-offscreen-color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("waytuber-offscreen-depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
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

        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("waytuber-readback"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Self {
            width,
            height,
            padded_bytes_per_row,
            color_view,
            color_texture,
            depth_view,
            readback,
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

struct GpuPrimitive {
    node_index: usize,
    mesh_index: usize,
    base_positions: Vec<[f32; 3]>,
    base_normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    morph_deltas: Vec<Vec<[f32; 3]>>,
    scratch_vertices: Vec<Vertex>,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    uniform_buffer: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    texture_bg_idx: usize,
    base_color: [f32; 4],
    local_transform: Mat4,
    is_head_driven: bool,
}

pub struct VrmAvatar {
    info: ModelEntry,
    gpu: SharedGpu,
    target: Option<OffscreenTarget>,
    primitives: Vec<GpuPrimitive>,
    textures: Vec<wgpu::BindGroup>,
    expression_bindings: BTreeMap<String, Vec<MorphBinding>>,
    head_pivot: Vec3,
    camera_focus: Vec3,
    camera_distance: f32,
    facing_z_sign: f32,
}

impl VrmAvatar {
    pub fn load(path: &Path, kind: ModelKind, gpu: SharedGpu) -> Result<Self> {
        let (document, buffers, images) = gltf::import(path)
            .with_context(|| format!("importing glTF/VRM model {}", path.display()))?;

        let mut textures = Vec::new();
        let default_tex_idx = 0;
        textures.push(gpu.create_texture_bind_group(&[255, 255, 255, 255], 1, 1));

        let mut image_to_bg: HashMap<usize, usize> = HashMap::new();
        for (idx, img) in images.iter().enumerate() {
            let rgba = match img.format {
                gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
                gltf::image::Format::R8G8B8 => {
                    let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
                    for c in img.pixels.chunks_exact(3) {
                        out.extend_from_slice(&[c[0], c[1], c[2], 255]);
                    }
                    out
                }
                _ => {
                    let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
                    for _ in 0..(img.width * img.height) {
                        out.extend_from_slice(&[255, 255, 255, 255]);
                    }
                    out
                }
            };
            let bg_idx = textures.len();
            textures.push(gpu.create_texture_bind_group(&rgba, img.width, img.height));
            image_to_bg.insert(idx, bg_idx);
        }

        let raw_json: serde_json::Value = serde_json::to_value(document.as_json())?;
        let (bones, head_node, mut expression_bindings, vrm_name, is_vrm1) =
            parse_vrm_metadata(&raw_json, &document);

        let mut parent_map: HashMap<usize, usize> = HashMap::new();
        let mut node_locals: HashMap<usize, Mat4> = HashMap::new();
        for node in document.nodes() {
            node_locals.insert(
                node.index(),
                Mat4::from_cols_array_2d(&node.transform().matrix()),
            );
            for child in node.children() {
                parent_map.insert(child.index(), node.index());
            }
        }

        let world_matrix = |mut idx: usize| -> Mat4 {
            let mut chain = vec![idx];
            while let Some(&p) = parent_map.get(&idx) {
                chain.push(p);
                idx = p;
            }
            let mut m = Mat4::IDENTITY;
            for n in chain.into_iter().rev() {
                if let Some(&loc) = node_locals.get(&n) {
                    m *= loc;
                }
            }
            m
        };

        let is_descendant_of = |mut idx: usize, ancestor: usize| -> bool {
            if idx == ancestor {
                return true;
            }
            while let Some(&p) = parent_map.get(&idx) {
                if p == ancestor {
                    return true;
                }
                idx = p;
            }
            false
        };

        let mut primitives = Vec::new();
        let mut min_bound = Vec3::splat(f32::MAX);
        let mut max_bound = Vec3::splat(f32::MIN);

        for node in document.nodes() {
            let Some(mesh) = node.mesh() else {
                continue;
            };
            let world = world_matrix(node.index());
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

            let is_head_driven = head_node.is_none_or(|h| is_descendant_of(node.index(), h));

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

                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|it| it.into_u32().collect())
                    .unwrap_or_else(|| (0..base_positions.len() as u32).collect());

                let mut morph_deltas = Vec::new();
                for (pos_delta, _, _) in reader.read_morph_targets() {
                    if let Some(iter) = pos_delta {
                        morph_deltas.push(iter.collect());
                    } else {
                        morph_deltas.push(vec![[0.0, 0.0, 0.0]; base_positions.len()]);
                    }
                }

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

                let pbr = primitive.material().pbr_metallic_roughness();
                let base_color = pbr.base_color_factor();
                let texture_bg_idx = pbr
                    .base_color_texture()
                    .and_then(|info| image_to_bg.get(&info.texture().source().index()).copied())
                    .unwrap_or(default_tex_idx);

                let init_uniform = Uniforms {
                    view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                    model: world.to_cols_array_2d(),
                    base_color,
                    light_dir: [0.35, 0.55, 0.75, 0.0],
                    camera_pos: [0.0, 1.4, 1.2, 1.0],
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

                primitives.push(GpuPrimitive {
                    node_index: node.index(),
                    mesh_index: mesh.index(),
                    base_positions,
                    base_normals,
                    uvs,
                    morph_deltas,
                    scratch_vertices: vertices,
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                    uniform_buffer,
                    uniform_bg,
                    texture_bg_idx,
                    base_color,
                    local_transform: world,
                    is_head_driven,
                });
            }
        }

        if primitives.is_empty() {
            return Err(anyhow!("glTF/VRM file contains no renderable meshes"));
        }

        let size = (max_bound - min_bound).max(Vec3::splat(0.1));
        let center = (min_bound + max_bound) * 0.5;
        let (camera_focus, head_pivot, camera_distance) = if let Some(h_idx) = head_node {
            let h_pos = world_matrix(h_idx).transform_point3(Vec3::ZERO);
            let focus = if size.y > 1.0 {
                Vec3::new(center.x, (h_pos.y + max_bound.y) * 0.5 - size.y * 0.04, center.z)
            } else {
                center
            };
            let dist = if size.y > 1.0 {
                (size.y * 0.42).max(0.65)
            } else {
                (size.length() * 1.45).max(0.55)
            };
            (focus, focus, dist)
        } else {
            let focus = if size.y > 1.0 {
                Vec3::new(center.x, max_bound.y - size.y * 0.22, center.z)
            } else {
                center
            };
            let dist = if size.y > 1.0 {
                size.y * 0.48
            } else {
                (size.length() * 1.45).max(0.55)
            };
            (focus, focus, dist)
        };

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("vrm-avatar")
            .to_string();

        let mut expr_list = vec!["neutral".to_string()];
        for k in expression_bindings.keys() {
            if k != "neutral" {
                expr_list.push(k.clone());
            }
        }

        let facing_z_sign = if kind == ModelKind::Vrm && !is_vrm1 {
            1.0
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
                bones,
            },
            gpu,
            target: None,
            primitives,
            textures,
            expression_bindings,
            head_pivot,
            camera_focus,
            camera_distance,
            facing_z_sign,
        })
    }

    fn evaluate_weights(&self, tracking: &TrackingFrame) -> HashMap<(usize, usize, usize), f32> {
        let mut weights: HashMap<(usize, usize, usize), f32> = HashMap::new();
        let mut apply = |name: &str, w: f32| {
            if w <= 0.001 {
                return;
            }
            if let Some(bindings) = self.expression_bindings.get(name) {
                for b in bindings {
                    let entry = weights
                        .entry((b.node_index, b.mesh_index, b.target_index))
                        .or_insert(0.0);
                    *entry = (*entry + w * b.weight_scale).clamp(0.0, 1.0);
                }
            }
        };

        apply("blink", tracking.blink_left.max(tracking.blink_right));
        apply("blinkleft", tracking.blink_left);
        apply("blinkright", tracking.blink_right);
        apply("aa", tracking.mouth_aa.max(tracking.mouth_open));
        apply("ih", tracking.mouth_ih);
        apply("ou", tracking.mouth_ou);
        apply("ee", tracking.mouth_ee);
        apply("oh", tracking.mouth_oh);

        for (expr, &w) in &tracking.expressions {
            apply(&normalize_expression_name(expr), w);
        }

        weights
    }
}

impl AvatarBackend for VrmAvatar {
    fn model_info(&self) -> ModelEntry {
        self.info.clone()
    }

    fn backend_label(&self) -> String {
        self.gpu.adapter_name.clone()
    }

    fn render(
        &mut self,
        ctx: &RenderContext,
        tracking: &TrackingFrame,
        pose: &PoseOverride,
        out: &mut FrameBuffer,
    ) -> Result<()> {
        let needs_resize = self
            .target
            .as_ref()
            .is_none_or(|t| t.width != ctx.width || t.height != ctx.height);
        if needs_resize {
            self.target = Some(OffscreenTarget::new(&self.gpu, ctx.width, ctx.height));
        }

        let morph_weights = self.evaluate_weights(tracking);
        let aspect = ctx.width as f32 / ctx.height.max(1) as f32;
        let zoom = pose.zoom.clamp(0.25, 4.0);
        let cam_dist = self.camera_distance / zoom;
        let focus = self.camera_focus
            + Vec3::new(
                -pose.offset_x * self.camera_distance * 0.5,
                -pose.offset_y * self.camera_distance * 0.5,
                0.0,
            );
        let cam_pos = focus + Vec3::new(0.0, 0.0, cam_dist * self.facing_z_sign);
        let view = look_at_rh(cam_pos, focus, Vec3::Y);
        let proj = perspective_rh(34.0f32.to_radians(), aspect, 0.05, 50.0);
        let view_proj = proj * view;

        let yaw = tracking.head_yaw + pose.yaw_deg.to_radians();
        let pitch = tracking.head_pitch + pose.pitch_deg.to_radians();
        let roll = tracking.head_roll + pose.roll_deg.to_radians();
        let head_rot = Quat::from_euler(glam::EulerRot::YXZ, yaw, pitch, roll);
        let breath_offset = Vec3::new(
            tracking.body_sway * 0.015,
            tracking.breath * 0.012,
            0.0,
        );
        let pivot_mat = Mat4::from_translation(self.head_pivot + breath_offset)
            * Mat4::from_quat(head_rot)
            * Mat4::from_translation(-self.head_pivot);

        for prim in &mut self.primitives {
            if !prim.morph_deltas.is_empty() {
                for i in 0..prim.base_positions.len() {
                    let mut p = prim.base_positions[i];
                    for (t_idx, delta) in prim.morph_deltas.iter().enumerate() {
                        let w = morph_weights
                            .get(&(prim.node_index, prim.mesh_index, t_idx))
                            .copied()
                            .unwrap_or(0.0);
                        if w > 0.001 {
                            let d = delta[i];
                            p[0] += d[0] * w;
                            p[1] += d[1] * w;
                            p[2] += d[2] * w;
                        }
                    }
                    prim.scratch_vertices[i] = Vertex {
                        position: p,
                        normal: prim.base_normals[i],
                        uv: prim.uvs[i],
                    };
                }
                self.gpu.queue.write_buffer(
                    &prim.vertex_buffer,
                    0,
                    bytemuck::cast_slice(&prim.scratch_vertices),
                );
            }

            let model_mat = if prim.is_head_driven {
                pivot_mat * prim.local_transform
            } else {
                Mat4::from_translation(breath_offset) * prim.local_transform
            };

            let uniforms = Uniforms {
                view_proj: view_proj.to_cols_array_2d(),
                model: model_mat.to_cols_array_2d(),
                base_color: prim.base_color,
                light_dir: [0.35, 0.55, 0.75 * self.facing_z_sign, 0.0],
                camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
            };
            self.gpu
                .queue
                .write_buffer(&prim.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        }

        let target = self.target.as_ref().expect("offscreen target initialized");
        let bg = ctx.background.to_f64_array();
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
                    view: &target.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg[0],
                            g: bg[1],
                            b: bg[2],
                            a: bg[3],
                        }),
                        store: wgpu::StoreOp::Store,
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
            pass.set_pipeline(&self.gpu.pipeline);
            for prim in &self.primitives {
                pass.set_bind_group(0, &prim.uniform_bg, &[]);
                pass.set_bind_group(1, &self.textures[prim.texture_bg_idx], &[]);
                pass.set_vertex_buffer(0, prim.vertex_buffer.slice(..));
                pass.set_index_buffer(prim.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..prim.index_count, 0, 0..1);
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &target.readback,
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

        let submission = self.gpu.queue.submit(Some(encoder.finish()));
        let slice = target.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.gpu.device.poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: None,
        });
        rx.recv()
            .context("waiting for GPU readback")?
            .map_err(|e| anyhow!("GPU buffer map failed: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("GPU map range failed: {e}"))?;
        let row_bytes = (target.width * 4) as usize;
        let stride = target.padded_bytes_per_row as usize;
        for y in 0..target.height as usize {
            let src = &mapped[y * stride..y * stride + row_bytes];
            let dst = &mut out.rgba[y * row_bytes..(y + 1) * row_bytes];
            dst.copy_from_slice(src);
        }
        drop(mapped);
        target.readback.unmap();

        Ok(())
    }
}

fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    let f = (center - eye).normalize();
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    Mat4::from_cols_array(&[
        s.x, u.x, -f.x, 0.0,
        s.y, u.y, -f.y, 0.0,
        s.z, u.z, -f.z, 0.0,
        -s.dot(eye), -u.dot(eye), f.dot(eye), 1.0,
    ])
}

fn perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y_rad).tan();
    let r = z_far / (z_near - z_far);
    Mat4::from_cols_array(&[
        f / aspect, 0.0, 0.0, 0.0,
        0.0, f, 0.0, 0.0,
        0.0, 0.0, r, -1.0,
        0.0, 0.0, r * z_near, 0.0,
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

fn parse_vrm_metadata(
    raw: &serde_json::Value,
    doc: &gltf::Document,
) -> (
    Vec<String>,
    Option<usize>,
    BTreeMap<String, Vec<MorphBinding>>,
    Option<String>,
    bool,
) {
    let mut bones = Vec::new();
    let mut head_node = None;
    let mut bindings: BTreeMap<String, Vec<MorphBinding>> = BTreeMap::new();
    let mut name = None;
    let mut is_vrm1 = false;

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
                bones.push(bone_name.clone());
                if bone_name == "head" {
                    head_node = bone_val
                        .get("node")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize);
                }
            }
        }
        if let Some(presets) = vrm1
            .pointer("/expressions/preset")
            .and_then(|v| v.as_object())
        {
            for (expr_name, expr_val) in presets {
                let key = normalize_expression_name(expr_name);
                if let Some(binds) = expr_val.get("morphTargetBinds").and_then(|v| v.as_array()) {
                    for b in binds {
                        let node_index = b.get("node").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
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
                if let Some(bn) = item.get("bone").and_then(|v| v.as_str()) {
                    bones.push(bn.to_string());
                    if bn == "head" {
                        head_node = item
                            .get("node")
                            .and_then(|v| v.as_u64())
                            .map(|n| n as usize);
                    }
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

    if head_node.is_none() {
        for n in doc.nodes() {
            if let Some(nm) = n.name() {
                if nm.to_ascii_lowercase().contains("head") {
                    head_node = Some(n.index());
                    if bones.is_empty() {
                        bones.push(nm.to_string());
                    }
                    break;
                }
            }
        }
    }

    (bones, head_node, bindings, name, is_vrm1)
}
