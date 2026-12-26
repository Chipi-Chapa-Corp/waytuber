use crate::arms::scattered;
use crate::props::{Part, Wearer, billboard, build, linear};
use crate::skull::Skull;
use crate::vrm::{SharedGpu, Uniforms};
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::sync::Arc;
use waytuber_core::{Look, Picture, Prop, Spot, Thing};
use wgpu::util::DeviceExt;

const OUTLINE: usize = 20;
const TUCKED: f32 = 0.15;
const SHADE: [f32; 4] = [0.66, 0.62, 0.74, 1.0];

struct Mesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
    pbr: [f32; 3],
    colour: [f32; 3],
    dye: Option<f32>,
}

impl Mesh {
    fn base(&self, tint: Option<[f32; 3]>) -> [f32; 4] {
        let dyed = tint.zip(self.dye).map(|(tint, shade)| {
            std::array::from_fn(|k| if k < 3 { linear(tint[k] * shade).min(1.0) / self.colour[k] } else { 1.0 })
        });
        dyed.unwrap_or([1.0; 4])
    }

    fn new(gpu: &SharedGpu, part: &Part) -> Self {
        let buffer = |contents: &[u8], usage: wgpu::BufferUsages| {
            gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("waytuber-prop"),
                contents,
                usage,
            })
        };
        Self {
            vertices: buffer(bytemuck::cast_slice(&part.vertices), wgpu::BufferUsages::VERTEX),
            indices: buffer(bytemuck::cast_slice(&part.indices), wgpu::BufferUsages::INDEX),
            count: part.indices.len() as u32,
            pbr: part.pbr,
            colour: part.colour,
            dye: part.dye,
        }
    }
}

pub struct Shot {
    pub view_proj: Mat4,
    pub camera: Vec3,
    pub light: [f32; 4],
    pub toon: bool,
}

impl Shot {
    fn stood_on_the_edge(&self, place: Mat4, prop: Prop) -> Mat4 {
        let base = self.view_proj * place * Vec3::new(0.0, prop.metres()[1] * (TUCKED - 0.5), 0.0).extend(1.0);
        let up = self.view_proj.y_axis;
        let above = (base.y + base.w) / (up.y + up.w);
        Mat4::from_translation(Vec3::NEG_Y * above.max(0.0)) * place
    }
}

pub struct Draw<'a> {
    mesh: &'a Mesh,
    uniforms: wgpu::BindGroup,
    texture: &'a wgpu::BindGroup,
    skin: &'a wgpu::BindGroup,
    morph: &'a wgpu::BindGroup,
}

impl Draw<'_> {
    pub fn record(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(0, &self.uniforms, &[]);
        pass.set_bind_group(1, self.texture, &[]);
        pass.set_bind_group(2, self.skin, &[]);
        pass.set_bind_group(3, self.morph, &[]);
        pass.set_vertex_buffer(0, self.mesh.vertices.slice(..));
        pass.set_index_buffer(self.mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.mesh.count, 0, 0..1);
    }
}

pub struct Wardrobe {
    pub skull: Skull,
    props: HashMap<Prop, Vec<Mesh>>,
    pub outlines: HashMap<Prop, Vec<Vec3>>,
    billboard: Mesh,
    plain: wgpu::BindGroup,
    pictures: [Option<(Arc<Picture>, wgpu::BindGroup)>; 2],
}

fn textured(gpu: &SharedGpu, rgba: &[u8], side: u32) -> wgpu::BindGroup {
    let picture = gpu.upload_texture_view(rgba, side, side, wgpu::TextureFormat::Rgba8UnormSrgb);
    let plain = gpu.upload_texture_view(&[255; 4], 1, 1, wgpu::TextureFormat::Rgba8Unorm);
    gpu.create_material_bind_group(&picture, &plain, &plain)
}

impl Wardrobe {
    pub fn new(gpu: &SharedGpu, skull: Skull) -> Self {
        let parts = Prop::ALL.map(|prop| (prop, build(prop, &skull)));
        let outline = |parts: &[Part]| {
            let corners = parts.iter().flat_map(|part| &part.vertices).map(|v| (0, Vec3::from_array(v.position)));
            scattered(&corners.collect::<Vec<_>>(), OUTLINE).into_iter().map(|(_, at)| at).collect()
        };
        Self {
            outlines: parts.iter().map(|(prop, parts)| (*prop, outline(parts))).collect(),
            props: parts.iter().map(|(prop, parts)| (*prop, parts.iter().map(|part| Mesh::new(gpu, part)).collect())).collect(),
            billboard: Mesh::new(gpu, &billboard()),
            plain: textured(gpu, &[255; 4], 1),
            pictures: [None, None],
            skull,
        }
    }

    pub fn carry(&mut self, gpu: &SharedGpu, things: &[Thing]) {
        for thing in things {
            let (Look::Picture(picture), Spot::Hand { side, .. }) = (&thing.look, thing.spot) else {
                continue;
            };
            if !self.pictures[side].as_ref().is_some_and(|(own, _)| Arc::ptr_eq(own, picture)) {
                self.pictures[side] = Some((picture.clone(), textured(gpu, &picture.rgba, picture.side)));
            }
        }
    }

    pub fn draws<'a>(
        &'a self,
        gpu: &'a SharedGpu,
        things: &[Thing],
        wearer: &Wearer,
        shot: &Shot,
        skin: &'a wgpu::BindGroup,
    ) -> [Vec<Draw<'a>>; 2] {
        let mut draws = [Vec::new(), Vec::new()];
        for thing in things {
            let (place, meshes, texture, picture) = match (&thing.look, thing.spot) {
                (Look::Prop(prop), spot) => {
                    let place = wearer.place(*prop, spot, thing.share).map(|place| match spot {
                        Spot::Space { .. } => shot.stood_on_the_edge(place, *prop),
                        _ => place,
                    });
                    (place, &self.props[prop][..], &self.plain, false)
                }
                (Look::Picture(picture), Spot::Hand { side, .. }) => {
                    let Some((_, texture)) = &self.pictures[side] else { continue };
                    let place = wearer.place_picture(picture, side, thing.share);
                    (place, std::slice::from_ref(&self.billboard), texture, true)
                }
                (Look::Picture(_), _) => continue,
            };
            let Some(place) = place else { continue };
            for mesh in meshes {
                let [metal, rough, bumps] = mesh.pbr;
                let uniforms = Uniforms {
                    view_proj: shot.view_proj.to_cols_array_2d(),
                    model: place.to_cols_array_2d(),
                    base_color: mesh.base(thing.tint),
                    shade_color: SHADE,
                    light_dir: shot.light,
                    camera_pos: shot.camera.extend(1.0).to_array(),
                    uv_transform: [1.0, 1.0, 0.0, 0.0],
                    params: [0.0; 4],
                    pbr_factors: [metal, rough, bumps, f32::from(u8::from(shot.toon || picture))],
                    emissive: [0.0; 4],
                };
                draws[usize::from(picture)].push(Draw {
                    mesh,
                    uniforms: gpu.uniform_bind_group(&uniforms),
                    texture,
                    skin,
                    morph: &gpu.empty_morph_bg,
                });
            }
        }
        draws
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vrm::{look_at_rh, perspective_rh};

    #[test]
    fn a_thing_put_down_stands_on_the_lower_edge_of_the_picture_and_never_hangs_in_the_air() {
        let camera = Vec3::new(0.0, 1.4, 1.0);
        let view_proj = perspective_rh(0.5, 16.0 / 9.0, 0.1, 10.0) * look_at_rh(camera, camera - Vec3::Z, Vec3::Y);
        let shot = Shot { view_proj, camera, light: [0.0; 4], toon: true };
        let base = |place: Mat4| view_proj.project_point3(place.transform_point3(Vec3::NEG_Y * Prop::Mug.metres()[1] / 2.0)).y;
        for up in [1.5, 1.3, 0.6] {
            let place = Mat4::from_translation(Vec3::new(0.2, up, 0.1));
            let stood = shot.stood_on_the_edge(place, Prop::Mug);
            assert!((-1.2..-1.0).contains(&base(stood)) || stood == place && base(place) < -1.0, "{up}: {}", base(stood));
            assert_eq!(stood.w_axis.with_y(0.0), place.w_axis.with_y(0.0));
        }
    }
}
