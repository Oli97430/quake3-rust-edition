//! Pipeline rendu terrain — consomme un `q3_terrain::Terrain` et le
//! dessine en chunks LOD-adaptatifs.
//!
//! # Stratégie
//!
//! * **À l'upload** (`TerrainGpu::new`) on stocke juste le `Arc<Terrain>` ;
//!   les buffers GPU sont générés à la volée par chunk.
//! * **Chaque frame** (`update_chunks`) on parcourt les chunks visibles
//!   selon la position caméra, on calcule le LOD optimal pour chacun,
//!   et on (re)génère le `ChunkGpu` correspondant si le LOD a changé
//!   depuis la frame précédente.
//! * **Render** (`draw`) on issue un drawcall par chunk visible.
//!
//! # Relief procédural (échelle réelle)
//!
//! Quand le terrain porte une [`q3_terrain::synth::Island`], les chunks
//! fixes sont remplacés par un **clipmap** ([`q3_terrain::clipmap`]) : dix
//! anneaux emboîtés centrés sur la caméra, recalculés par un thread de
//! fond quand elle se déplace. Le thread de rendu ne fait que recevoir
//! les maillages prêts et les envoyer au GPU.
//!
//! # Cache
//!
//! Le cache `chunks: HashMap<(coord, lod), ChunkGpu>` garde les buffers
//! par paire (coord, LOD).  Quand un chunk change de LOD, l'ancien
//! buffer reste en cache (il sera ré-utilisable si le joueur revient
//! au même LOD), mais on cap le total à un budget mémoire pour éviter
//! la croissance indéfinie sur une carte 1330 chunks × 4 LOD.
//!
//! # Limitations connues (v0.9.5 — premier pass jouable)
//!
//! * **Pas de frustum culling** : tous les chunks sont mis à jour, le
//!   GPU les rejette via depth.  Sur 1330 chunks LOD3 (16k tris) ça
//!   tient encore largement, on pourra optimiser plus tard.
//! * **Pas de stitching** : entre deux chunks de LOD différent on a
//!   des fissures sub-pixel.  Acceptable au visuel — on les masquera
//!   par des skirts verticaux dans une release ultérieure.
//! * **Splat colors uniforms** : le shader applique 4 couleurs fixes
//!   (cf. `terrain.wgsl`) au lieu de 4 textures PBR.  Solution
//!   contemporaine, mais beaucoup plus simple à shipper que
//!   l'authoring textures.

use bytemuck::{cast_slice, Pod, Zeroable};
use hashbrown::HashMap;
use q3_terrain::clipmap::{self, ClipMesh, Overlays, CLIP_LEVELS};
use q3_terrain::mesh::{ChunkCoord, ChunkMesh, LodLevel, TerrainVertex};
use q3_terrain::Terrain;
use std::sync::mpsc;
use std::sync::Arc;
use tracing::{debug, info};
use wgpu::util::DeviceExt;

use crate::{DEPTH_FORMAT, SCENE_HDR_FORMAT};

/// Uniforme passé au pipeline terrain (group 1) — paramètres d'éclairage
/// + fog. La caméra reste sur group 0 (partagée avec le pipeline world).
///
/// std140-aligned : 6 × vec4 = 96 octets.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TerrainParams {
    pub sun_dir: [f32; 4],    // .xyz = direction (vers soleil), .w = intensité
    pub fog_color: [f32; 4],  // .rgb couleur fog, .a = échelle des altitudes
    pub fog_params: [f32; 4], // .x near, .y far, .z density, .w water_level
    /// Cuvettes où la brume s'accumule : `.xy` centre, `.z` rayon
    /// (0 = inutilisé), `.w` altitude du plafond de brume.
    pub mist: [[f32; 4]; 3],
}

impl Default for TerrainParams {
    fn default() -> Self {
        Self {
            // Soleil tropical haut sud-ouest (Réunion).  Z+ = haut, X+ = est.
            sun_dir: [-0.4, -0.3, 0.86, 1.0],
            // Fog bleu pâle océan-ciel pour fondre l'horizon en mer.
            fog_color: [0.56, 0.72, 0.86, 1.0],
            // Le fog atteint 100 % avant le plan lointain de la caméra :
            // l'océan se fond dans le ciel sans ligne de coupe.
            fog_params: [2_500.0, 15_500.0, 1.0, 0.0],
            mist: [[0.0; 4]; 3],
        }
    }
}

impl TerrainParams {
    /// Paramètres adaptés à `terrain` : niveau de l'eau, et à l'échelle
    /// réelle un brouillard de perspective aérienne (les sommets restent
    /// visibles à 30 km) au lieu du voile à 15 000u de la carte 1/10.
    pub fn for_terrain(terrain: &Terrain) -> Self {
        let mut p = Self::default();
        p.fog_params[3] = terrain.meta.water_level;
        let scale = terrain.meta.world_scale;
        if scale > 1.0 {
            p.fog_params[0] = 6_000.0;
            p.fog_params[1] = 42_000.0 * scale;
            // Seuils d'altitude des shaders (landes, brume) donnés au 1/10.
            p.fog_color[3] = scale;
            // Brume dans les trois cirques (rayons de `synth`, au 1/10).
            let bowls = [("Mafate", 1800.0), ("Cilaos", 1300.0), ("Salazie", 1900.0)];
            for (slot, (name, radius)) in p.mist.iter_mut().zip(bowls) {
                if let Some(poi) = terrain.pois().iter().find(|poi| poi.name == name) {
                    let floor = terrain.height_at(poi.x, poi.y);
                    *slot = [poi.x, poi.y, radius * scale * 0.9, floor + 190.0 * scale];
                }
            }
        }
        p
    }

    /// Plan lointain de la caméra requis pour voir jusqu'au bout du fog.
    pub fn z_far(&self) -> f32 {
        (self.fog_params[1] * 1.08).max(16_384.0)
    }
}

/// Buffers GPU d'un chunk au LOD donné.
struct ChunkGpu {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

impl ChunkGpu {
    fn from_mesh(device: &wgpu::Device, mesh: &ChunkMesh) -> Self {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain-chunk-vb"),
            contents: cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain-chunk-ib"),
            contents: cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vertex_buffer,
            index_buffer,
            index_count: mesh.indices.len() as u32,
        }
    }

    fn from_clip(device: &wgpu::Device, mesh: &ClipMesh) -> Self {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain-clip-vb"),
            contents: cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain-clip-ib"),
            contents: cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self { vertex_buffer, index_buffer, index_count: mesh.indices.len() as u32 }
    }
}

/// Clipmap du relief procédural : maillages calculés par un thread de
/// fond, un par niveau.
struct Clipmap {
    /// Position caméra `(x, y)` à suivre. Fermer ce canal arrête le thread.
    requests: mpsc::Sender<[f32; 2]>,
    /// Lots de niveaux recalculés, à appliquer d'un bloc (un niveau et
    /// le trou du niveau suivant changent ensemble).
    results: mpsc::Receiver<Vec<(usize, ClipMesh)>>,
    levels: [Option<ChunkGpu>; CLIP_LEVELS],
    /// Dernières origines demandées : on ne réveille le thread que
    /// lorsqu'un niveau doit bouger.
    requested: Option<[(i64, i64); CLIP_LEVELS]>,
}

impl Clipmap {
    fn spawn(island: Arc<q3_terrain::synth::Island>, overlays: Overlays) -> Self {
        let (requests, req_rx) = mpsc::channel::<[f32; 2]>();
        let (res_tx, results) = mpsc::channel();
        let worker = move || {
            let mut built: [Option<(i64, i64)>; CLIP_LEVELS] = [None; CLIP_LEVELS];
            while let Ok(mut cam) = req_rx.recv() {
                // Seule la dernière position compte.
                while let Ok(newer) = req_rx.try_recv() {
                    cam = newer;
                }
                let want = clipmap::all_origins(cam[0], cam[1]);
                // Un niveau est refait s'il bouge, ou si le niveau plus
                // fin bouge (son trou se déplace).
                let dirty: Vec<usize> = (0..CLIP_LEVELS)
                    .filter(|&k| {
                        built[k] != Some(want[k]) || (k > 0 && built[k - 1] != Some(want[k - 1]))
                    })
                    .collect();
                if dirty.is_empty() {
                    continue;
                }
                let (island, overlays) = (&island, &overlays);
                let batch: Vec<(usize, ClipMesh)> = std::thread::scope(|scope| {
                    let jobs: Vec<_> = dirty
                        .iter()
                        .map(|&k| {
                            scope.spawn(move || {
                                let finer = (k > 0).then(|| want[k - 1]);
                                (k, clipmap::build_level(island, k, want[k], finer, overlays))
                            })
                        })
                        .collect();
                    jobs.into_iter().filter_map(|j| j.join().ok()).collect()
                });
                for k in 0..CLIP_LEVELS {
                    built[k] = Some(want[k]);
                }
                if res_tx.send(batch).is_err() {
                    break;
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name("terrain-clipmap".into()).spawn(worker) {
            tracing::warn!("terrain-gpu: thread clipmap impossible à lancer ({e}) — terrain invisible");
        }
        Self { requests, results, levels: std::array::from_fn(|_| None), requested: None }
    }

    fn update(&mut self, device: &wgpu::Device, camera_pos: q3_math::Vec3) {
        let want = clipmap::all_origins(camera_pos.x, camera_pos.y);
        if self.requested != Some(want) {
            self.requested = Some(want);
            // Thread mort : on garde les derniers maillages.
            let _ = self.requests.send([camera_pos.x, camera_pos.y]);
        }
        while let Ok(batch) = self.results.try_recv() {
            for (k, mesh) in batch {
                self.levels[k] = Some(ChunkGpu::from_clip(device, &mesh));
            }
        }
    }
}

/// Layout vertex pour `TerrainVertex`.
fn terrain_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: TerrainVertex::STRIDE_BYTES as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            // pos.xyz + ombre du décor (w)
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x4,
            },
            // normal.xyz + tracé route/rivière (w)
            wgpu::VertexAttribute {
                offset: 16,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x4,
            },
            // splat (offset 32 = 16 + 12 + 4)
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x4,
            },
        ],
    }
}

/// Renderer terrain — détient le pipeline + le cache chunks + le terrain.
pub struct TerrainGpu {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::RenderPipeline,
    /// Bind group layout pour les paramètres terrain (group 1).
    #[allow(dead_code)]
    params_bgl: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    params_bind_group: wgpu::BindGroup,
    params: TerrainParams,
    /// Données CPU — référence partagée avec l'engine pour les traces
    /// de collision (pas dupliqué côté GPU).
    terrain: Arc<Terrain>,
    /// Cache chunks générés.  La clé combine coord + LOD pour pouvoir
    /// garder plusieurs LODs en mémoire (le joueur peut revenir
    /// rapidement à un LOD précédent).  Capé via `MAX_CACHE_CHUNKS`.
    chunks: HashMap<(ChunkCoord, LodLevel), ChunkGpu>,
    /// LOD actuellement sélectionné par chunk.  Le `update_chunks`
    /// pose ici le LOD à utiliser pour la frame ; `draw` lit cette
    /// table pour issuer ses drawcalls.
    current_lod: Vec<(ChunkCoord, LodLevel)>,
    /// Altitudes `(min, max)` de chaque chunk (`cy * n_chunks_x + cx`),
    /// calculées une fois : boîtes englobantes du culling par frustum.
    chunk_z: Vec<(f32, f32)>,
    /// Océan au-delà des bords de la carte, jusqu'à l'horizon (absent en
    /// mode clipmap, dont le dernier anneau va jusqu'à l'horizon).
    ocean_skirt: Option<ChunkGpu>,
    /// Rendu par clipmap, pour les terrains à relief procédural.
    clipmap: Option<Clipmap>,
}

/// Demi-étendue de la jupe d'océan autour de la carte (unités monde).
const OCEAN_EXTENT: f32 = 80_000.0;

/// Anneau de 8 quads plats entourant la carte, sous le niveau de l'eau :
/// le vertex shader les remonte à la surface et les rend comme de la mer.
fn build_ocean_skirt(device: &wgpu::Device, terrain: &Terrain) -> ChunkGpu {
    let m = &terrain.meta;
    let x1 = m.origin_x + (terrain.width - 1) as f32 * m.units_per_sample;
    let y1 = m.origin_y + (terrain.height - 1) as f32 * m.units_per_sample;
    let xs = [-OCEAN_EXTENT, m.origin_x, x1, OCEAN_EXTENT];
    let ys = [-OCEAN_EXTENT, m.origin_y, y1, OCEAN_EXTENT];
    let z = m.water_level - 150.0;
    let mut vertices = Vec::with_capacity(16);
    for y in ys {
        for x in xs {
            vertices.push(TerrainVertex {
                pos: [x, y, z],
                shade: 0.0,
                normal: [0.0, 0.0, 1.0],
                feature: 0.0,
                splat: [0.2, 0.8, 0.0, 0.0],
            });
        }
    }
    let mut indices: Vec<u32> = Vec::with_capacity(8 * 6);
    for j in 0..3u32 {
        for i in 0..3u32 {
            if i == 1 && j == 1 {
                continue; // la carte elle-même
            }
            let tl = j * 4 + i;
            let (tr, bl) = (tl + 1, tl + 4);
            let br = bl + 1;
            // Même sens que `build_chunk_mesh`.
            indices.extend_from_slice(&[tl, bl, br, tl, br, tr]);
        }
    }
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-ocean-vb"),
        contents: cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-ocean-ib"),
        contents: cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    ChunkGpu { vertex_buffer, index_buffer, index_count: indices.len() as u32 }
}

/// Altitudes min/max de chaque chunk de la carte.
fn chunk_z_ranges(terrain: &Terrain) -> Vec<(f32, f32)> {
    use q3_terrain::mesh::CHUNK_QUADS;
    let (nx, ny) = (terrain.n_chunks_x() as usize, terrain.n_chunks_y() as usize);
    let mut out = Vec::with_capacity(nx * ny);
    for cy in 0..ny {
        for cx in 0..nx {
            let (mut lo, mut hi) = (u16::MAX, 0u16);
            let y_end = ((cy + 1) * CHUNK_QUADS).min(terrain.height - 1);
            let x_end = ((cx + 1) * CHUNK_QUADS).min(terrain.width - 1);
            for gy in (cy * CHUNK_QUADS).min(terrain.height - 1)..=y_end {
                let row = gy * terrain.width;
                for s in &terrain.samples[row + (cx * CHUNK_QUADS).min(terrain.width - 1)..=row + x_end] {
                    lo = lo.min(*s);
                    hi = hi.max(*s);
                }
            }
            let to_z = |s: u16| {
                terrain.meta.z_min
                    + s as f32 / 65535.0 * (terrain.meta.z_max - terrain.meta.z_min)
            };
            // La mer est remontée à `water_level` par le shader.
            out.push((to_z(lo), to_z(hi).max(terrain.meta.water_level)));
        }
    }
    out
}

/// Cap dur sur le nombre d'entrées du cache chunks.  Au-delà, on évince
/// les plus anciens via une politique simple (clear total).  Suffisant
/// au MVP — quand on aura des stats d'usage on passera sur LRU.
const MAX_CACHE_CHUNKS: usize = 4096;

impl TerrainGpu {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        camera_bgl: &wgpu::BindGroupLayout,
        terrain: Arc<Terrain>,
        overlays: Overlays,
        // Groupe 2 : carte d'ombre du soleil (cf. `Renderer::shadow_bgl`).
        shadow_bgl: &wgpu::BindGroupLayout,
        // Groupe 3 : image et profondeur de la frame précédente, pour les
        // reflets de l'eau (cf. `Renderer::ssr_bgl`).
        mirror_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain-shader"),
            source: wgpu::ShaderSource::Wgsl(concat!(include_str!("shaders/atmo.wgsl"), include_str!("shaders/lights.wgsl"), include_str!("shaders/terrain.wgsl")).into()),
        });

        // group 1 = TerrainParams uniform
        let params_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain-params-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let params = TerrainParams::for_terrain(&terrain);
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain-params-ubo"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let params_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain-params-bg"),
            layout: &params_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buffer.as_entire_binding(),
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain-pipeline-layout"),
            bind_group_layouts: &[camera_bgl, &params_bgl, shadow_bgl, mirror_bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                compilation_options: Default::default(),
                buffers: &[terrain_vertex_layout()],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                // Triangulation chunk : `tl → bl → br, tl → br → tr` avec
                // tl=(i=0,j=0), bl=(i=0,j=1), br=(i=1,j=1), tr=(i=1,j=0)
                // → winding CW vu d'au-dessus (Z+).  On veut que la face
                // UP soit la face avant, donc `FrontFace::Cw` + cull Back
                // pour que les surfaces vues d'en haut s'affichent et
                // celles vues d'en dessous (sous-sol) soient cullées.
                front_face: wgpu::FrontFace::Cw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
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
                entry_point: "fs_main",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SCENE_HDR_FORMAT,
                    blend: None, // terrain est opaque
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        info!(
            "terrain-gpu: pipeline créé, terrain {}×{} = {} chunks max",
            terrain.width,
            terrain.height,
            terrain.n_chunks_x() * terrain.n_chunks_y()
        );

        let clipmap = terrain.source.clone().map(|island| Clipmap::spawn(island, overlays));
        let (chunk_z, ocean_skirt) = if clipmap.is_some() {
            (Vec::new(), None)
        } else {
            (chunk_z_ranges(&terrain), Some(build_ocean_skirt(&device, &terrain)))
        };
        Self {
            queue,
            pipeline,
            params_bgl,
            params_buffer,
            params_bind_group,
            params,
            chunks: HashMap::new(),
            current_lod: Vec::new(),
            chunk_z,
            ocean_skirt,
            clipmap,
            device,
            terrain,
        }
    }

    /// Met à jour les `TerrainParams` (sun, fog, water_level).  La copie
    /// CPU→GPU se fait via `queue.write_buffer` — légère.
    pub fn set_params(&mut self, params: TerrainParams) {
        self.params = params;
        self.queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));
    }

    /// Renvoie le terrain CPU partagé (pour les traces de collision
    /// côté gameplay sans devoir cloner le `Arc` ailleurs).
    pub fn terrain(&self) -> &Arc<Terrain> {
        &self.terrain
    }

    /// Paramètres d'éclairage et de brouillard courants.
    pub fn params(&self) -> TerrainParams {
        self.params
    }

    /// Distance max au-delà de laquelle un chunk est culled (pas
    /// rendu).  Calé sur le `fog_params.y` par défaut + marge pour
    /// éviter le pop visible quand un chunk apparaît juste à la
    /// limite du fog.
    pub const RENDER_DISTANCE: f32 = 22_000.0;

    /// Sélectionne le LOD optimal pour chaque chunk visible selon la
    /// caméra, et génère/met en cache les buffers GPU nécessaires.
    ///
    /// **Culling** : on rejette les chunks plus loin que
    /// `RENDER_DISTANCE` du joueur — sur 1330 chunks Réunion, à 1500u
    /// du centre on en garde typiquement 200-400, économise ~70 % des
    /// drawcalls par rapport au "tout draw".
    ///
    /// À appeler une fois par frame avant `draw`.
    ///
    /// `frustum` : si fourni, les chunks hors champ sont rejetés (et
    /// jamais générés) — environ les 2/3 des chunks à portée.
    pub fn update_chunks(
        &mut self,
        camera_pos: q3_math::Vec3,
        frustum: Option<&crate::frustum::Frustum>,
    ) {
        if let Some(clip) = self.clipmap.as_mut() {
            clip.update(&self.device, camera_pos);
            return;
        }
        if self.chunks.len() > MAX_CACHE_CHUNKS {
            debug!(
                "terrain-gpu: cache plein ({}), reset",
                self.chunks.len()
            );
            self.chunks.clear();
        }

        self.current_lod.clear();
        let cd_sq = Self::RENDER_DISTANCE * Self::RENDER_DISTANCE;
        let n_chunks_x = self.terrain.n_chunks_x() as usize;
        let half = q3_terrain::mesh::CHUNK_QUADS as f32 * self.terrain.meta.units_per_sample * 0.5;
        for coord in self.terrain.iter_chunks() {
            let center = self.terrain.chunk_center(coord);
            let dx = center.x - camera_pos.x;
            let dy = center.y - camera_pos.y;
            let dist_sq = dx * dx + dy * dy;
            if dist_sq > cd_sq {
                continue; // distance culling
            }
            if let Some(f) = frustum {
                let (z_lo, z_hi) = self.chunk_z[coord.cy as usize * n_chunks_x + coord.cx as usize];
                if !f.aabb_visible(
                    [center.x - half, center.y - half, z_lo],
                    [center.x + half, center.y + half, z_hi],
                ) {
                    continue;
                }
            }
            let lod = self.terrain.select_lod(coord, camera_pos);
            self.current_lod.push((coord, lod));
            if !self.chunks.contains_key(&(coord, lod)) {
                let mesh = self.terrain.build_chunk_mesh(coord, lod);
                let gpu = ChunkGpu::from_mesh(&self.device, &mesh);
                self.chunks.insert((coord, lod), gpu);
            }
        }
    }

    /// Dessine tous les chunks de la carte (selon leur LOD courant) dans
    /// le `RenderPass` fourni.  Le caller doit avoir bind le `camera_bg`
    /// sur group 0.  On bind ici le `params_bg` sur group 1.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &self.params_bind_group, &[]);
        // Clipmap : du plus fin au plus grossier (rejet précoce en Z).
        let rings = self.clipmap.iter().flat_map(|c| c.levels.iter().flatten());
        let visible = self.current_lod.iter().filter_map(|key| self.chunks.get(key));
        for g in rings.chain(visible).chain(self.ocean_skirt.iter()) {
            pass.set_vertex_buffer(0, g.vertex_buffer.slice(..));
            pass.set_index_buffer(g.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..g.index_count, 0, 0..1);
        }
    }

    /// Stats simples pour debug HUD : chunks affichés à chaque LOD.
    pub fn stats(&self) -> TerrainStats {
        let mut by_lod = [0u32; 4];
        for (_, lod) in &self.current_lod {
            by_lod[*lod as usize] += 1;
        }
        TerrainStats {
            visible_chunks: self.current_lod.len() as u32,
            cached_chunks: self.chunks.len() as u32,
            chunks_by_lod: by_lod,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TerrainStats {
    pub visible_chunks: u32,
    pub cached_chunks: u32,
    pub chunks_by_lod: [u32; 4],
}
