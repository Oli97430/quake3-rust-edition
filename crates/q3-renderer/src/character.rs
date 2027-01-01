//! Rendu des **personnages** et des armes qu'ils tiennent.
//!
//! Les MD3 d'origine sont gardés (modèles, animations, `.skin`), mais :
//!
//! * leurs sommets passent par des *storage buffers*, et le vertex shader
//!   subdivise chaque triangle en surface courbe selon la distance — aucune
//!   géométrie supplémentaire n'est stockée ;
//! * les normales sont recalculées et soudées entre sommets confondus (les
//!   coutures de texture ne se voient plus), et l'occlusion des creux est
//!   estimée une fois au chargement ;
//! * l'éclairage est celui du lieu (cf. `shaders/character.wgsl`).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use hashbrown::HashMap;
use q3_model::{Md3, MD3_XYZ_SCALE};
use wgpu::util::DeviceExt;

use crate::frustum::Frustum;
use crate::material::MaterialCache;
use crate::md3::EntityLight;
use crate::terrain::TerrainParams;
use crate::{DEPTH_FORMAT, SCENE_HDR_FORMAT, SCENERY_SHADOW_HALF};

/// Écart entre deux instances dans le buffer d'uniforms (alignement exigé
/// pour les décalages dynamiques).
const INSTANCE_STRIDE: u64 = 256;
/// Rayon englobant d'une pièce de personnage, large (armes comprises).
const BOUND: f32 = 80.0;

/// Les modèles rendus avec cette qualité.
pub fn is_character_path(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    (p.starts_with("models/players/") || p.starts_with("models/weapons2/")) && !p.contains("..")
}

/// Subdivisions par arête selon la distance à la caméra.
fn subdivisions(distance: f32) -> u32 {
    match distance {
        d if d < 220.0 => 5,
        d if d < 500.0 => 3,
        d if d < 1100.0 => 2,
        _ => 1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct InstanceUniform {
    model: [[f32; 4]; 4],
    color: [f32; 4],
    ambient: [f32; 4],
    directed: [f32; 4],
    light_dir: [f32; 4],
    anim: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EnvUniform {
    params: TerrainParams,
    mode: [f32; 4],
}

/// Données CPU d'une surface, prêtes à envoyer au GPU.
struct Baked {
    frames: Vec<[u32; 4]>,
    verts: Vec<[f32; 4]>,
    tris: Vec<u32>,
}

struct CharacterSurface {
    bind_group: wgpu::BindGroup,
    triangles: u32,
}

/// Surfaces d'un MD3, dans le même ordre que `Md3Gpu::surfaces` (`None` =
/// surface vide).
pub struct CharacterMesh {
    surfaces: Vec<Option<CharacterSurface>>,
}

struct Queued {
    mesh: std::sync::Arc<crate::md3::Md3Gpu>,
    uniform: InstanceUniform,
    visible: bool,
    casts: bool,
}

pub struct CharacterRenderer {
    pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    mesh_bgl: wgpu::BindGroupLayout,
    instance_bgl: wgpu::BindGroupLayout,
    env_buffer: wgpu::Buffer,
    env_bind_group: wgpu::BindGroup,
    instance_buffer: wgpu::Buffer,
    instance_bind_group: wgpu::BindGroup,
    capacity: usize,
    queued: Vec<Queued>,
}

fn pack_normal(n: Vec3) -> u32 {
    let s = n.x.abs() + n.y.abs() + n.z.abs();
    let (mut x, mut y) = (n.x / s, n.y / s);
    if n.z < 0.0 {
        let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
        (x, y) = ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y));
    }
    let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    q(x) | (q(y) << 16)
}

/// Normales soudées, rondeur et occlusion de toutes les surfaces d'un MD3.
/// `organic` : corps, dont on arrondit franchement les membres ; une arme
/// garde ses arêtes.
fn bake(md3: &Md3, organic: bool) -> Vec<Option<Baked>> {
    // ── Soudure : même position sur trois images = même point du corps,
    // même si la texture y fait une couture ou si la surface change.
    let mut groups: HashMap<[[i16; 3]; 3], u32> = HashMap::new();
    let usable = |s: &q3_model::Surface| {
        s.num_frames > 0
            && s.num_verts > 0
            && !s.triangles.is_empty()
            && s.xyz_normals.len() >= s.num_frames * s.num_verts
            && s.uvs.len() >= s.num_verts
            && s.triangles.iter().flatten().all(|&i| (i as usize) < s.num_verts)
    };
    let welded: Vec<Vec<u32>> = md3
        .surfaces
        .iter()
        .map(|s| {
            if !usable(s) {
                return Vec::new();
            }
            let at = |f: usize, v: usize| s.xyz_normals[f * s.num_verts + v].xyz;
            (0..s.num_verts)
                .map(|v| {
                    let key = [at(0, v), at(s.num_frames / 2, v), at(s.num_frames - 1, v)];
                    let next = groups.len() as u32;
                    *groups.entry(key).or_insert(next)
                })
                .collect()
        })
        .collect();
    let count = groups.len();
    let position = |s: &q3_model::Surface, f: usize, v: usize| {
        let p = s.xyz_normals[f * s.num_verts + v].xyz;
        Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) * MD3_XYZ_SCALE
    };
    // (Les faces MD3 tournent dans le sens horaire vues de l'extérieur.)
    // Somme des normales de faces (pondérées par l'aire) autour de chaque point.
    let sums_at = |frame: usize| {
        let mut sums = vec![Vec3::ZERO; count];
        for (s, w) in md3.surfaces.iter().zip(&welded).filter(|(_, w)| !w.is_empty()) {
            let f = frame.min(s.num_frames - 1);
            for t in &s.triangles {
                let p = t.map(|i| position(s, f, i as usize));
                let n = (p[2] - p[0]).cross(p[1] - p[0]);
                for &i in t {
                    sums[w[i as usize] as usize] += n;
                }
            }
        }
        sums
    };

    // ── Rondeur : 1 sur une peau lisse, 0 sur une arête vive (bord de
    // plaque, tôle à double face), qui doit rester vive.
    let sums = sums_at(0);
    let mut flattest = vec![1.0_f32; count];
    // Disques équivalents aux faces, pour l'occlusion.
    let mut discs: Vec<(Vec3, f32)> = Vec::new();
    for (s, w) in md3.surfaces.iter().zip(&welded).filter(|(_, w)| !w.is_empty()) {
        for t in &s.triangles {
            let p = t.map(|i| position(s, 0, i as usize));
            let n = (p[2] - p[0]).cross(p[1] - p[0]);
            discs.push(((p[0] + p[1] + p[2]) / 3.0, n.length() * 0.5));
            let n = n.normalize_or_zero();
            for &i in t {
                let g = w[i as usize] as usize;
                flattest[g] = flattest[g].min(sums[g].normalize_or_zero().dot(n));
            }
        }
    }
    let sharp = if organic { 0.0 } else { 0.35 };
    let round: Vec<f32> = flattest
        .iter()
        .map(|&d| {
            let t = ((d - sharp) / 0.45).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })
        .collect();

    // ── Mise en forme, image par image.
    let mut out: Vec<Option<Baked>> = md3
        .surfaces
        .iter()
        .zip(&welded)
        .map(|(s, w)| {
            (!w.is_empty()).then(|| {
                let mut verts = vec![[s.num_verts as f32, s.num_frames as f32, 0.0, 0.0]];
                for v in 0..s.num_verts {
                    let g = w[v] as usize;
                    let p = position(s, 0, v);
                    let file = crate::md3::decode_normal(s.xyz_normals[v].normal);
                    // Occlusion : chaque face vue devant le point lui cache
                    // une part du ciel (disques de Bunnell).
                    let mut hidden = 0.0;
                    for &(c, area) in &discs {
                        let to = c - p;
                        let d2 = to.length_squared();
                        if d2 > 0.25 {
                            hidden += area * (to.dot(file) / d2.sqrt() - 0.10).max(0.0) / (std::f32::consts::PI * d2 + area);
                        }
                    }
                    let occl = 0.30 + 0.70 / (1.0 + hidden * 0.9);
                    verts.push([s.uvs[v][0], s.uvs[v][1], occl, round[g]]);
                }
                Baked {
                    frames: Vec::with_capacity(s.num_frames * s.num_verts),
                    verts,
                    tris: s.triangles.iter().flatten().copied().collect(),
                }
            })
        })
        .collect();
    let num_frames = md3.surfaces.iter().zip(&welded).filter(|(_, w)| !w.is_empty()).map(|(s, _)| s.num_frames).max();
    for frame in 0..num_frames.unwrap_or(0) {
        let sums = sums_at(frame);
        for ((s, w), b) in md3.surfaces.iter().zip(&welded).zip(&mut out) {
            let Some(b) = b.as_mut().filter(|_| frame < s.num_frames) else { continue };
            for v in 0..s.num_verts {
                let raw = &s.xyz_normals[frame * s.num_verts + v];
                let file = crate::md3::decode_normal(raw.normal);
                let g = w[v] as usize;
                let mut n = sums[g].normalize_or_zero();
                if n == Vec3::ZERO {
                    n = file;
                } else if n.dot(file) < 0.0 {
                    n = -n;
                }
                let light = (file * (1.0 - round[g]) + n * round[g]).normalize_or_zero();
                let light = if light == Vec3::ZERO { file } else { light };
                let u = raw.xyz.map(|c| c as u16 as u32);
                b.frames.push([u[0] | (u[1] << 16), u[2], pack_normal(n), pack_normal(light)]);
            }
        }
    }
    out
}

impl CharacterRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_bgl: &wgpu::BindGroupLayout,
        material_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        shadow_pass_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let both = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let uniform = |dynamic| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        };
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let env_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("character-env-bgl"),
            entries: &[
                entry(0, both, uniform(false)),
                entry(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(2, wgpu::ShaderStages::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let instance_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("character-instance-bgl"),
            entries: &[entry(0, both, uniform(true))],
        });
        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("character-mesh-bgl"),
            entries: &[
                entry(0, wgpu::ShaderStages::VERTEX, storage),
                entry(1, wgpu::ShaderStages::VERTEX, storage),
                entry(2, wgpu::ShaderStages::VERTEX, storage),
            ],
        });

        let (noise_view, noise_sampler) = crate::scenery::noise_texture(device, queue);
        let env_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("character-env"),
            size: std::mem::size_of::<EnvUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let env_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("character-env-bg"),
            layout: &env_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: env_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&noise_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&noise_sampler) },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("character-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("character-layout"),
            bind_group_layouts: &[camera_bgl, &env_bgl, shadow_bgl, &instance_bgl, &mesh_bgl, material_bgl],
            push_constant_ranges: &[],
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("character-shadow-layout"),
            bind_group_layouts: &[camera_bgl, &env_bgl, shadow_pass_bgl, &instance_bgl, &mesh_bgl],
            push_constant_ranges: &[],
        });
        let targets = [Some(wgpu::ColorTargetState {
            format: SCENE_HDR_FORMAT,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let make = |label, layout, vs, fragment, cull_mode| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: vs,
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState { cull_mode, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment,
                multiview: None,
                cache: None,
            })
        };
        let fragment = wgpu::FragmentState {
            module: &shader,
            entry_point: "fs_main",
            compilation_options: Default::default(),
            targets: &targets,
        };
        let pipeline = make("character-pipeline", &layout, "vs_main", Some(fragment), Some(wgpu::Face::Front));
        let shadow_pipeline = make("character-shadow-pipeline", &shadow_layout, "vs_shadow", None, None);

        let capacity = 64;
        let (instance_buffer, instance_bind_group) = Self::instances(device, &instance_bgl, capacity);
        Self {
            pipeline,
            shadow_pipeline,
            mesh_bgl,
            instance_bgl,
            env_buffer,
            env_bind_group,
            instance_buffer,
            instance_bind_group,
            capacity,
            queued: Vec::new(),
        }
    }

    fn instances(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout, capacity: usize) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("character-instances"),
            size: capacity as u64 * INSTANCE_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("character-instance-bg"),
            layout: bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<InstanceUniform>() as u64),
                }),
            }],
        });
        (buffer, bind_group)
    }

    /// Prépare la version « personnage » d'un MD3.
    pub fn build_mesh(&self, device: &wgpu::Device, md3: &Md3, organic: bool) -> CharacterMesh {
        let limit = device.limits().max_storage_buffer_binding_size as usize;
        let surfaces = bake(md3, organic)
            .into_iter()
            .map(|b| {
                let b = b.filter(|b| std::mem::size_of_val(b.frames.as_slice()) <= limit)?;
                let buffer = |label, contents: &[u8]| {
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents,
                        usage: wgpu::BufferUsages::STORAGE,
                    })
                };
                let frames = buffer("character-frames", bytemuck::cast_slice(&b.frames));
                let verts = buffer("character-verts", bytemuck::cast_slice(&b.verts));
                let tris = buffer("character-tris", bytemuck::cast_slice(&b.tris));
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("character-mesh-bg"),
                    layout: &self.mesh_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: frames.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: verts.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: tris.as_entire_binding() },
                    ],
                });
                Some(CharacterSurface { bind_group, triangles: (b.tris.len() / 3) as u32 })
            })
            .collect();
        CharacterMesh { surfaces }
    }

    pub fn clear(&mut self) {
        self.queued.clear();
    }

    pub fn len(&self) -> usize {
        self.queued.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queued.is_empty()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn queue(
        &mut self,
        mesh: std::sync::Arc<crate::md3::Md3Gpu>,
        transform: Mat4,
        color: [f32; 4],
        frame_a: usize,
        frame_b: usize,
        lerp: f32,
        light: Option<EntityLight>,
    ) {
        let rgb = |c: [f32; 3], w: f32| [c[0], c[1], c[2], w];
        self.queued.push(Queued {
            mesh,
            uniform: InstanceUniform {
                model: transform.to_cols_array_2d(),
                color,
                ambient: light.map_or([0.0; 4], |l| rgb(l.ambient, 1.0)),
                directed: light.map_or([0.0; 4], |l| rgb(l.directed, 0.0)),
                light_dir: light.map_or([0.0, 0.0, 1.0, 0.0], |l| rgb(l.dir, 0.0)),
                anim: [lerp.clamp(0.0, 1.0), frame_a as f32, frame_b as f32, 1.0],
            },
            visible: true,
            casts: true,
        });
    }

    /// Choisit la finesse de chaque personnage et envoie la frame au GPU.
    /// À appeler avant les passes de rendu. `terrain` : lumière et brume de
    /// la carte terrain, `None` dans une arène.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: Vec3,
        frustum: &Frustum,
        terrain: Option<TerrainParams>,
    ) {
        if self.queued.is_empty() {
            return;
        }
        let env = EnvUniform {
            mode: [if terrain.is_some() { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            params: terrain.unwrap_or_default(),
        };
        queue.write_buffer(&self.env_buffer, 0, bytemuck::bytes_of(&env));
        if self.queued.len() > self.capacity {
            self.capacity = self.queued.len().next_power_of_two();
            (self.instance_buffer, self.instance_bind_group) = Self::instances(device, &self.instance_bgl, self.capacity);
        }
        let mut bytes = vec![0u8; self.queued.len() * INSTANCE_STRIDE as usize];
        for (q, slot) in self.queued.iter_mut().zip(bytes.chunks_exact_mut(INSTANCE_STRIDE as usize)) {
            let m = q.uniform.model[3];
            let at = Vec3::new(m[0], m[1], m[2]);
            let distance = at.distance(camera);
            q.uniform.anim[3] = subdivisions(distance) as f32;
            q.visible = frustum.aabb_visible((at - BOUND).to_array(), (at + BOUND).to_array());
            q.casts = terrain.is_some() && distance < SCENERY_SHADOW_HALF;
            let u = bytemuck::bytes_of(&q.uniform);
            slot[..u.len()].copy_from_slice(u);
        }
        queue.write_buffer(&self.instance_buffer, 0, &bytes);
    }

    /// Ombres portées. L'appelant a posé les groupes 0 (caméra) et 2 (soleil).
    pub fn draw_shadow<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if !self.queued.iter().any(|q| q.casts) {
            return;
        }
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(1, &self.env_bind_group, &[]);
        for (i, q) in self.queued.iter().enumerate().filter(|(_, q)| q.casts) {
            let Some(mesh) = q.mesh.character.as_ref() else { continue };
            pass.set_bind_group(3, &self.instance_bind_group, &[i as u32 * INSTANCE_STRIDE as u32]);
            let n = q.uniform.anim[3] as u32;
            for s in mesh.surfaces.iter().flatten() {
                pass.set_bind_group(4, &s.bind_group, &[]);
                pass.draw(0..3 * n * n, 0..s.triangles);
            }
        }
    }

    /// Dessine les personnages. L'appelant a posé le groupe 0 (caméra).
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, shadow: &'a wgpu::BindGroup, mats: &mut MaterialCache) {
        if self.queued.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &self.env_bind_group, &[]);
        pass.set_bind_group(2, shadow, &[]);
        for (i, q) in self.queued.iter().enumerate().filter(|(_, q)| q.visible) {
            let Some(mesh) = q.mesh.character.as_ref() else { continue };
            pass.set_bind_group(3, &self.instance_bind_group, &[i as u32 * INSTANCE_STRIDE as u32]);
            let n = q.uniform.anim[3] as u32;
            for (s, info) in mesh.surfaces.iter().zip(&q.mesh.surfaces) {
                let Some(s) = s else { continue };
                let mat = mats.resolve(&info.shader_name);
                pass.set_bind_group(4, &s.bind_group, &[]);
                pass.set_bind_group(5, &mat.bind_group, &[]);
                pass.draw(0..3 * n * n, 0..s.triangles);
            }
        }
    }
}

const SHADER: &str = concat!(include_str!("shaders/atmo.wgsl"), include_str!("shaders/lights.wgsl"), include_str!("shaders/character.wgsl"));

#[cfg(test)]
mod tests {
    use super::*;
    use q3_model::{raw::Md3XyzNormal, Surface};
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    #[test]
    fn shader_is_valid() {
        let module = wgpu::naga::front::wgsl::parse_str(SHADER).unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn finer_when_closer() {
        let steps: Vec<u32> = [50.0, 300.0, 900.0, 5_000.0].map(subdivisions).to_vec();
        assert!(steps.windows(2).all(|w| w[0] > w[1]), "{steps:?}");
        assert_eq!(steps[3], 1);
    }

    /// Octaèdre dont chaque face a ses propres sommets, comme aux coutures
    /// de texture, sur deux images.
    fn octahedron(size: i16) -> Md3 {
        let mut xyz = Vec::new();
        for s in 0..8i16 {
            let sign = |b: i16| if s >> b & 1 == 0 { size } else { -size };
            let (a, b, c) = ([sign(0), 0, 0], [0, sign(1), 0], [0, 0, sign(2)]);
            // Sens horaire vu de l'extérieur, comme dans les MD3.
            let flip = (s.count_ones() % 2) == 0;
            xyz.extend(if flip { [a, c, b] } else { [a, b, c] });
        }
        let frame: Vec<Md3XyzNormal> = xyz.iter().map(|&xyz| Md3XyzNormal { xyz, normal: 0 }).collect();
        Md3 {
            name: String::new(),
            flags: 0,
            frames: Vec::new(),
            tags: Vec::new(),
            num_tags: 0,
            surfaces: vec![Surface {
                name: String::new(),
                shaders: Vec::new(),
                triangles: (0..8).map(|t| [t * 3, t * 3 + 1, t * 3 + 2]).collect(),
                uvs: vec![[0.0; 2]; 24],
                xyz_normals: [frame.clone(), frame].concat(),
                num_verts: 24,
                num_frames: 2,
            }],
        }
    }

    /// Les sommets confondus partagent normale de forme et rondeur : sans
    /// cela les surfaces courbes voisines se décolleraient.
    #[test]
    fn seams_stay_closed() {
        let baked = bake(&octahedron(640), true).remove(0).unwrap();
        assert_eq!(baked.frames.len(), 48);
        let mut by_pos: HashMap<[u32; 2], (u32, u32)> = HashMap::new();
        for (v, f) in baked.frames[..24].iter().enumerate() {
            let got = (f[2], baked.verts[v + 1][3].to_bits());
            assert_eq!(*by_pos.entry([f[0], f[1]]).or_insert(got), got);
        }
        assert_eq!(by_pos.len(), 6);
        // Forme convexe : rien ne se cache le ciel.
        assert!(baked.verts[1..].iter().all(|v| v[2] > 0.5 && v[2] <= 1.0));
    }

    /// Octet bas = angle depuis le zénith (64 = un quart de tour), octet
    /// haut = azimut : les lire à l'envers éclairait les modèles de travers.
    #[test]
    fn md3_normals_read_the_zenith_first() {
        let up = crate::md3::decode_normal(0x4000);
        assert!(up.distance(Vec3::Z) < 0.01, "{up:?}");
        let side = crate::md3::decode_normal(0x4040);
        assert!(side.distance(Vec3::Y) < 0.03, "{side:?}");
    }

    #[test]
    fn broken_surfaces_are_skipped() {
        let mut m = octahedron(640);
        m.surfaces[0].triangles[3] = [0, 1, 99];
        assert!(bake(&m, true)[0].is_none());
        m.surfaces[0].xyz_normals.truncate(5);
        m.surfaces[0].triangles.truncate(1);
        assert!(bake(&m, true)[0].is_none());
    }
}
