//! Décor statique instancié à grande échelle — végétation, rochers,
//! petites constructions d'une carte terrain (Battle Royale).
//!
//! Conçu pour afficher des **centaines de milliers** d'instances sans
//! coût CPU par instance :
//!
//! * toutes les instances sont écrites **une seule fois** dans un vertex
//!   buffer GPU, triées par *lot* (type de décor × cellule de grille) ;
//! * chaque frame, seuls les lots sont testés (distance + frustum), et
//!   chaque lot visible coûte un unique `draw_indexed` instancié ;
//! * aucun buffer n'est réécrit par frame, aucune allocation ;
//! * le vent et le fondu de distance sont faits dans le vertex shader ;
//! * un type peut fournir un mesh simplifié utilisé au-delà d'une
//!   distance donnée (LOD choisi par lot).
//!
//! Les instances sont rangées par **secteurs** indépendants (un buffer
//! GPU chacun), que l'on peut ajouter et retirer en cours de partie :
//! c'est ce qui permet de ne garder en mémoire que le décor qui entoure
//! le joueur sur une carte à l'échelle réelle.

use bytemuck::{cast_slice, Pod, Zeroable};
use q3_math::Vec3;
use tracing::info;
use wgpu::util::DeviceExt;

use crate::frustum::Frustum;
use crate::terrain::TerrainParams;
use crate::{DEPTH_FORMAT, SCENE_HDR_FORMAT};

/// Sommet de décor (32 octets). Repère local : Z vers le haut, origine
/// au pied de l'objet.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SceneryVertex {
    pub pos: [f32; 3],
    /// Amplitude du balancement au vent (unités locales) ; 0 = rigide.
    pub sway: f32,
    pub normal: [f32; 3],
    pub color: [u8; 4],
}

/// Instance de décor (36 octets).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SceneryInstance {
    pub pos: [f32; 3],
    pub scale: f32,
    /// `[cos(yaw), sin(yaw)]`.
    pub rot: [f32; 2],
    /// Déphasage du vent (radians).
    pub phase: f32,
    /// Distance max d'affichage — remplie par [`SceneryGpu::new`].
    pub max_dist: f32,
    /// Teinte ; 128 = neutre (le shader multiplie par 2).
    pub tint: [u8; 4],
}

#[derive(Debug, Clone, Default)]
pub struct SceneryMesh {
    pub vertices: Vec<SceneryVertex>,
    pub indices: Vec<u32>,
}

/// Un type de décor (palmier, rocher…).
#[derive(Debug, Clone)]
pub struct SceneryKind {
    pub name: &'static str,
    pub mesh: SceneryMesh,
    /// Mesh simplifié + distance à partir de laquelle il remplace `mesh`.
    pub far: Option<(SceneryMesh, f32)>,
    /// Distance au-delà de laquelle le type n'est plus dessiné.
    pub max_dist: f32,
    /// Rayon englobant du mesh à l'échelle 1 (marge des boîtes de lot).
    pub radius: f32,
}

#[derive(Clone, Copy)]
struct MeshRange {
    index_start: u32,
    index_count: u32,
    base_vertex: i32,
}

struct KindGpu {
    /// Le type porte des matières (feuillage, écorce, roche, palme) :
    /// faux pour l'herbe et les fleurs, dessinées au niveau léger.
    detailed: bool,
    near: MeshRange,
    far: Option<(MeshRange, f32)>,
    max_dist: f32,
    radius: f32,
}

/// Secteur de décor : ses instances (triées par lot) et ses lots.
struct Sector {
    instance_buffer: wgpu::Buffer,
    batches: Vec<Batch>,
    instances: u32,
}

/// Lot = instances contiguës d'un même type dans une même cellule.
struct Batch {
    kind: u32,
    first: u32,
    count: u32,
    min: [f32; 3],
    max: [f32; 3],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SceneryStats {
    pub batches_total: u32,
    pub batches_drawn: u32,
    pub instances_total: u32,
    pub instances_drawn: u32,
    pub triangles_drawn: u32,
}

/// Côté de la texture de bruit des matières (texels).
const NOISE_SIZE: u32 = 256;

/// Texture de bruit **raccordable** des matières, avec sa chaîne de mips :
/// quatre canaux indépendants de bruit de valeur à trois octaves (16, 32
/// et 64 cellules par côté). Lue par `scenery.wgsl::mat_tex`.
fn noise_mips() -> Vec<Vec<u8>> {
    let n = NOISE_SIZE as usize;
    let hash = |x: u32, y: u32, seed: u32| -> f32 {
        let mut h = x.wrapping_mul(0x27d4_eb2d) ^ y.wrapping_mul(0x1656_67b1) ^ seed.wrapping_mul(0x9e37_79b9);
        h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
        h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
        ((h ^ (h >> 16)) >> 8) as f32 / 16_777_216.0
    };
    let octave = |u: f32, v: f32, period: u32, seed: u32| -> f32 {
        let (x, y) = (u * period as f32, v * period as f32);
        let (ix, iy) = (x.floor() as u32, y.floor() as u32);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
        let at = |dx: u32, dy: u32| hash((ix + dx) % period, (iy + dy) % period, seed);
        let top = at(0, 0) + (at(1, 0) - at(0, 0)) * sx;
        let bottom = at(0, 1) + (at(1, 1) - at(0, 1)) * sx;
        top + (bottom - top) * sy
    };
    let mut base = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            for c in 0..4u32 {
                let f = octave(u, v, 16, c * 3 + 1) * 0.55
                    + octave(u, v, 32, c * 3 + 2) * 0.30
                    + octave(u, v, 64, c * 3 + 3) * 0.15;
                // Étale l'histogramme : le bruit sommé se tasse autour de 0,5.
                let f = ((f - 0.5) * 1.9 + 0.5).clamp(0.0, 1.0);
                base[(y * n + x) * 4 + c as usize] = (f * 255.0) as u8;
            }
        }
    }
    let mut mips = vec![base];
    let mut size = n;
    while size > 1 {
        let prev = &mips[mips.len() - 1];
        let half = size / 2;
        let mut next = vec![0u8; half * half * 4];
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |dx: usize, dy: usize| prev[((y * 2 + dy) * size + x * 2 + dx) * 4 + c] as u32;
                    next[(y * half + x) * 4 + c] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8;
                }
            }
        }
        mips.push(next);
        size = half;
    }
    mips
}

/// Texture de bruit raccordable et son échantillonneur (décor, personnages).
pub(crate) fn noise_texture(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::TextureView, wgpu::Sampler) {
    let mips = noise_mips();
    let noise = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("scenery-noise"),
            size: wgpu::Extent3d { width: NOISE_SIZE, height: NOISE_SIZE, depth_or_array_layers: 1 },
            mip_level_count: mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::MipMajor,
        &mips.concat(),
    );
    let noise_view = noise.create_view(&wgpu::TextureViewDescriptor::default());
    let noise_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("scenery-noise-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (noise_view, noise_sampler)
}

/// Niveaux de rendu d'un lot (cf. `scenery.wgsl`) : léger (herbe,
/// fleurs), lointain (matières grossières, sans découpe) et complet.
const LEVEL_PLAIN: u8 = 0;
const LEVEL_FAR: u8 = 1;
const LEVEL_FULL: u8 = 2;
/// Distance au-delà de laquelle le détail fin des matières est éteint —
/// identique à la borne de `fine` dans `scenery.wgsl`.
const FINE_DETAIL_RANGE: f32 = 2200.0;

pub struct SceneryGpu {
    pipeline: wgpu::RenderPipeline,
    /// Niveau lointain et niveau léger (mêmes données, shaders allégés).
    far_pipeline: wgpu::RenderPipeline,
    plain_pipeline: wgpu::RenderPipeline,
    /// Pipeline profondeur seule de la passe d'ombre.
    shadow_pipeline: wgpu::RenderPipeline,
    params_bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    kinds: Vec<KindGpu>,
    /// Secteurs chargés (cases libres = `None`, réutilisées).
    sectors: Vec<Option<Sector>>,
    /// Clé de secteur → case dans `sectors`.
    slots: hashbrown::HashMap<u64, u32>,
    /// Lots à dessiner cette frame : `(secteur, lot, mesh)`, groupés par
    /// secteur. Réutilisé (pas d'alloc).
    /// Lots visibles : (secteur, lot, mesh, niveau, distance²), triés du
    /// plus proche au plus lointain.
    visible: Vec<(u32, u32, MeshRange, u8, f32)>,
    stats: SceneryStats,
}

/// Portée d'affichage en dessous de laquelle un type ne projette pas
/// d'ombre dynamique (herbe, canne).
const SHADOW_CASTER_MIN_RANGE: f32 = 4000.0;

/// Clé du secteur qui reçoit les instances passées à [`SceneryGpu::new`].
pub const STATIC_SECTOR: u64 = u64::MAX;

/// Côté de cellule d'un type : assez petit pour que le culling soit
/// efficace, assez grand pour limiter le nombre de draw calls.
fn cell_size(max_dist: f32) -> f32 {
    (max_dist / 3.0).clamp(384.0, 2048.0)
}

impl SceneryGpu {
    /// `instances` : paires `(index du type, instance)` dans un ordre
    /// quelconque. `params` : soleil + fog (les mêmes que le terrain).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_bgl: &wgpu::BindGroupLayout,
        kinds: &[SceneryKind],
        instances: Vec<(u16, SceneryInstance)>,
        params: TerrainParams,
        // Groupe 2 du rendu (lecture de la carte d'ombre) et de la passe
        // d'ombre (matrice du soleil seule).
        shadow_bgl: &wgpu::BindGroupLayout,
        shadow_pass_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        // ── Meshes : un seul vertex buffer + un seul index buffer ──
        let mut vertices: Vec<SceneryVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut push_mesh = |m: &SceneryMesh| {
            let range = MeshRange {
                index_start: indices.len() as u32,
                index_count: m.indices.len() as u32,
                base_vertex: vertices.len() as i32,
            };
            vertices.extend_from_slice(&m.vertices);
            indices.extend_from_slice(&m.indices);
            range
        };
        let kinds_gpu: Vec<KindGpu> = kinds
            .iter()
            .map(|k| KindGpu {
                detailed: k.mesh.vertices.iter().any(|v| v.color[3] != 255),
                near: push_mesh(&k.mesh),
                far: k.far.as_ref().map(|(m, d)| (push_mesh(m), *d)),
                max_dist: k.max_dist,
                radius: k.radius,
            })
            .collect();

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scenery-vb"),
            contents: cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scenery-ib"),
            contents: cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scenery-shader"),
            source: wgpu::ShaderSource::Wgsl(concat!(include_str!("shaders/atmo.wgsl"), include_str!("shaders/lights.wgsl"), include_str!("shaders/scenery.wgsl")).into()),
        });
        let params_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scenery-params-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Texture de bruit des matières (feuillage, écorce, roche).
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let (noise_view, noise_sampler) = noise_texture(device, queue);
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scenery-params-ubo"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let params_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scenery-params-bg"),
            layout: &params_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&noise_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&noise_sampler) },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scenery-pipeline-layout"),
            bind_group_layouts: &[camera_bgl, &params_bgl, shadow_bgl],
            push_constant_ranges: &[],
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scenery-shadow-pipeline-layout"),
            bind_group_layouts: &[camera_bgl, &params_bgl, shadow_pass_bgl],
            push_constant_ranges: &[],
        });
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SceneryVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3, 2 => Unorm8x4],
        };
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SceneryInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Unorm8x4],
        };
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scenery-shadow-pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_shadow",
                compilation_options: Default::default(),
                buffers: &[vertex_layout.clone(), instance_layout.clone()],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview: None,
            cache: None,
        });
        let make_pipeline = |label: &str, vs: &str, fs: &str| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: vs,
                compilation_options: Default::default(),
                buffers: &[vertex_layout.clone(), instance_layout.clone()],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                // Feuilles et brins d'herbe : double face.
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: fs,
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SCENE_HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let pipeline = make_pipeline("scenery-pipeline", "vs_main", "fs_main");
        let far_pipeline = make_pipeline("scenery-far-pipeline", "vs_main", "fs_far");
        let plain_pipeline = make_pipeline("scenery-plain-pipeline", "vs_plain", "fs_plain");

        info!("scenery: {} types, {} sommets de mesh", kinds.len(), vertices.len());

        let mut gpu = Self {
            pipeline,
            far_pipeline,
            plain_pipeline,
            shadow_pipeline,
            params_bind_group,
            vertex_buffer,
            index_buffer,
            kinds: kinds_gpu,
            sectors: Vec::new(),
            slots: hashbrown::HashMap::new(),
            visible: Vec::with_capacity(1024),
            stats: SceneryStats::default(),
        };
        if !instances.is_empty() {
            gpu.set_sector(device, STATIC_SECTOR, instances);
        }
        gpu
    }

    /// Installe (ou remplace) le secteur `key` : `instances` = paires
    /// `(index du type, instance)` dans un ordre quelconque. Un secteur
    /// vide est simplement retiré.
    pub fn set_sector(&mut self, device: &wgpu::Device, key: u64, mut instances: Vec<(u16, SceneryInstance)>) {
        self.remove_sector(key);
        instances.retain(|(k, _)| (*k as usize) < self.kinds.len());
        if instances.is_empty() {
            return;
        }
        // Tri par (type, cellule) puis découpe en lots.
        let kinds = &self.kinds;
        let cell = |k: u16, inst: &SceneryInstance| {
            let cs = cell_size(kinds[k as usize].max_dist);
            (k, (inst.pos[0] / cs).floor() as i32, (inst.pos[1] / cs).floor() as i32)
        };
        instances.sort_by_cached_key(|(k, inst)| cell(*k, inst));
        let mut batches: Vec<Batch> = Vec::new();
        let mut data: Vec<SceneryInstance> = Vec::with_capacity(instances.len());
        let mut current = None;
        for (k, mut inst) in instances {
            let kind = &kinds[k as usize];
            inst.max_dist = kind.max_dist;
            let c = cell(k, &inst);
            if current != Some(c) {
                current = Some(c);
                batches.push(Batch {
                    kind: k as u32,
                    first: data.len() as u32,
                    count: 0,
                    min: [f32::MAX; 3],
                    max: [f32::MIN; 3],
                });
            }
            if let Some(b) = batches.last_mut() {
                let r = kind.radius * inst.scale;
                for a in 0..3 {
                    b.min[a] = b.min[a].min(inst.pos[a] - r);
                    b.max[a] = b.max[a].max(inst.pos[a] + r);
                }
                b.count += 1;
            }
            data.push(inst);
        }
        let sector = Sector {
            instance_buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scenery-instances"),
                contents: cast_slice(&data),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            batches,
            instances: data.len() as u32,
        };
        let slot = match self.sectors.iter().position(Option::is_none) {
            Some(free) => {
                self.sectors[free] = Some(sector);
                free
            }
            None => {
                self.sectors.push(Some(sector));
                self.sectors.len() - 1
            }
        };
        self.slots.insert(key, slot as u32);
    }

    /// Retire le secteur `key` (sans effet s'il n'existe pas).
    pub fn remove_sector(&mut self, key: u64) {
        if let Some(slot) = self.slots.remove(&key) {
            self.sectors[slot as usize] = None;
            // Les lots visibles mémorisés pointent peut-être dessus.
            self.visible.clear();
        }
    }

    /// Sélectionne les lots visibles depuis `camera_pos`. À appeler une
    /// fois par frame avant [`Self::draw`].
    pub fn update(&mut self, camera_pos: Vec3, frustum: &Frustum) {
        self.visible.clear();
        let mut stats = SceneryStats::default();
        let cam = [camera_pos.x, camera_pos.y, camera_pos.z];
        for (slot, sector) in self.sectors.iter().enumerate() {
            let Some(sector) = sector else { continue };
            stats.batches_total += sector.batches.len() as u32;
            stats.instances_total += sector.instances;
            for (i, b) in sector.batches.iter().enumerate() {
                let kind = &self.kinds[b.kind as usize];
                // Distance caméra → boîte du lot.
                let mut d2 = 0.0_f32;
                for (axis, c) in cam.iter().enumerate() {
                    let d = (b.min[axis] - c).max(c - b.max[axis]).max(0.0);
                    d2 += d * d;
                }
                if d2 > kind.max_dist * kind.max_dist || !frustum.aabb_visible(b.min, b.max) {
                    continue;
                }
                let (mesh, distant) = match kind.far {
                    Some((far, switch)) if d2 > switch * switch => (far, true),
                    // Un type qui a une version lointaine garde le rendu complet
                    // tant que la proche est affichée (ses touffes de feuilles
                    // doivent rester découpées).
                    _ => (kind.near, kind.far.is_none() && d2 > FINE_DETAIL_RANGE * FINE_DETAIL_RANGE),
                };
                let level = match (kind.detailed, distant) {
                    (false, _) => LEVEL_PLAIN,
                    (true, true) => LEVEL_FAR,
                    (true, false) => LEVEL_FULL,
                };
                self.visible.push((slot as u32, i as u32, mesh, level, d2));
                stats.batches_drawn += 1;
                stats.instances_drawn += b.count;
                stats.triangles_drawn += b.count * mesh.index_count / 3;
            }
        }
        // Du plus proche au plus lointain : ce qui est caché derrière un
        // tronc ou un houppier déjà dessiné est écarté par le test de
        // profondeur avant tout calcul de matière.
        self.visible.sort_unstable_by(|a, b| a.4.total_cmp(&b.4));
        self.stats = stats;
    }

    /// Dessine les lots retenus par [`Self::update`]. Le bind group
    /// caméra doit être lié sur le groupe 0.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.visible.is_empty() {
            return;
        }
        pass.set_bind_group(1, &self.params_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        let mut bound = u32::MAX;
        let mut level = u8::MAX;
        for (slot, i, mesh, lvl, _) in &self.visible {
            let Some(sector) = self.sectors.get(*slot as usize).and_then(Option::as_ref) else {
                continue;
            };
            if level != *lvl {
                level = *lvl;
                pass.set_pipeline(match level {
                    LEVEL_FULL => &self.pipeline,
                    LEVEL_FAR => &self.far_pipeline,
                    _ => &self.plain_pipeline,
                });
            }
            if bound != *slot {
                bound = *slot;
                pass.set_vertex_buffer(1, sector.instance_buffer.slice(..));
            }
            let b = &sector.batches[*i as usize];
            pass.draw_indexed(
                mesh.index_start..mesh.index_start + mesh.index_count,
                mesh.base_vertex,
                b.first..b.first + b.count,
            );
        }
    }

    /// Dessine dans la carte d'ombre les lots qui touchent le carré de
    /// demi-côté `half` centré en `center` (ombres à jour du soleil et du
    /// vent). Herbe et canne n'en projettent pas. Le bind group caméra
    /// doit être lié sur le groupe 0 et la matrice du soleil sur le 2.
    pub fn draw_shadow<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, center: Vec3, half: f32) {
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(1, &self.params_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        for sector in self.sectors.iter().flatten() {
            let mut bound = false;
            for b in &sector.batches {
                let kind = &self.kinds[b.kind as usize];
                // Portée courte = herbe, canne : pas d'ombre portée.
                if kind.max_dist < SHADOW_CASTER_MIN_RANGE
                    || b.min[0] > center.x + half
                    || b.max[0] < center.x - half
                    || b.min[1] > center.y + half
                    || b.max[1] < center.y - half
                {
                    continue;
                }
                if !bound {
                    bound = true;
                    pass.set_vertex_buffer(1, sector.instance_buffer.slice(..));
                }
                // La silhouette simplifiée suffit pour une ombre, sauf pour
                // un bâtiment : le soleil entre par ses portes et fenêtres.
                let mesh = kind.far.filter(|_| kind.max_dist < 15_000.0).map_or(kind.near, |(far, _)| far);
                pass.draw_indexed(
                    mesh.index_start..mesh.index_start + mesh.index_count,
                    mesh.base_vertex,
                    b.first..b.first + b.count,
                );
            }
        }
    }

    pub fn stats(&self) -> SceneryStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_structs_have_expected_sizes() {
        assert_eq!(std::mem::size_of::<SceneryVertex>(), 32);
        assert_eq!(std::mem::size_of::<SceneryInstance>(), 36);
    }

    #[test]
    fn cell_size_is_bounded() {
        assert_eq!(cell_size(100.0), 384.0);
        assert_eq!(cell_size(3000.0), 1000.0);
        assert_eq!(cell_size(50_000.0), 2048.0);
    }
}
