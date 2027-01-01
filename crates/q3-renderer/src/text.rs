//! Dessin 2D de l'interface : texte, icônes, panneaux, traits et arcs.
//!
//! Tout est vectoriel : les signes viennent de `glyphs`, les formes sont
//! calculées dans le shader à partir de leurs dimensions.

use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use wgpu::util::DeviceExt;

use crate::glyphs::{Glyph, Icon};

const ATLAS_COLS: u32 = 16;
const ATLAS_ROWS: u32 = 8;
/// Texels par unité de dessin, marge autour de la case, portée du champ.
const TEXELS: u32 = 8;
const PAD: f32 = 1.25;
const RANGE: f32 = 1.0;
const CELL: u32 = 84; // (8 + 2 × PAD) × TEXELS
const ATLAS_W: u32 = ATLAS_COLS * CELL;
const ATLAS_H: u32 = ATLAS_ROWS * CELL;
/// Blanc entre deux lettres du texte à chasse variable, et espace.
const TRACKING: f32 = 0.95;
const SPACE: f32 = 3.4;

const MAX_VERTICES: u32 = 64 * 1024;

/// Nature d'un sommet (mêmes valeurs que dans `text.wgsl`).
mod kind {
    pub const SOLID: u32 = 0;
    pub const GLYPH: u32 = 1;
    pub const BOX: u32 = 2;
    pub const BEVEL: u32 = 3;
    pub const ARC: u32 = 4;
    pub const SOFT: u32 = 5;
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TextVertex {
    position: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
    params: [f32; 4],
    kind: u32,
}

impl TextVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x2,
        1 => Float32x2,
        2 => Float32x4,
        3 => Float32x4,
        4 => Uint32,
    ];
    const fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Panneau : coins arrondis ou biseautés, dégradé vertical, bordure.
#[derive(Debug, Clone, Copy)]
pub struct Panel {
    pub radius: f32,
    /// Coins haut-gauche et bas-droit coupés à 45° au lieu d'arrondis.
    pub bevel: bool,
    pub top: [f32; 4],
    pub bottom: [f32; 4],
    pub border: [f32; 4],
    pub border_width: f32,
}

impl Panel {
    pub fn flat(radius: f32, color: [f32; 4]) -> Self {
        Self { radius, bevel: false, top: color, bottom: color, border: [0.0; 4], border_width: 0.0 }
    }
}

pub struct TextRenderer {
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    cpu: Vec<TextVertex>,
    /// Bords de l'encre de chaque signe (texte à chasse variable).
    extents: [Option<(f32, f32)>; 128],
    fb_w: f32,
    fb_h: f32,
    /// Pixels par unité : tout ce qui est émis est agrandi d'autant.
    zoom: f32,
}

/// Atlas des champs de distance (0,5 = bord du trait) et encombrements.
fn build_atlas() -> (Vec<u8>, [Option<(f32, f32)>; 128]) {
    let mut atlas = vec![0u8; (ATLAS_W * ATLAS_H) as usize];
    let mut extents = [None; 128];
    for code in 0..128u32 {
        let Some(glyph) = Glyph::new(code as u8) else { continue };
        extents[code as usize] = Some(glyph.extent());
        let (ox, oy) = (code % ATLAS_COLS * CELL, code / ATLAS_COLS * CELL);
        for y in 0..CELL {
            for x in 0..CELL {
                let at = |v: u32| (v as f32 + 0.5) / TEXELS as f32 - PAD;
                let d = glyph.distance(at(x), at(y)) / RANGE;
                atlas[((oy + y) * ATLAS_W + ox + x) as usize] = ((d * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    (atlas, extents)
}

impl TextRenderer {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        let (atlas, extents) = build_atlas();
        let atlas_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("text-atlas"),
                size: wgpu::Extent3d {
                    width: ATLAS_W,
                    height: ATLAS_H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &atlas,
        );
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        // Filtrage LINÉAIRE sur le SDF — c'est ce qui permet au fragment
        // shader d'interpoler la distance entre pixels voisins et d'avoir
        // une transition douce sur 1-2 texels au lieu d'un saut binaire.
        // Sans ça, le smoothstep ne donne rien de plus qu'un threshold
        // dur.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("text-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("text-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        // `filterable: true` maintenant que le sampler est Linear.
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
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("text-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("text-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/text.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("text-pipeline-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("text-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                compilation_options: Default::default(),
                buffers: &[TextVertex::layout()],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("text-vbuf"),
            size: (MAX_VERTICES as u64) * (std::mem::size_of::<TextVertex>() as u64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            queue,
            pipeline,
            bind_group,
            vertex_buffer,
            cpu: Vec::with_capacity(4096),
            extents,
            fb_w: 1.0,
            fb_h: 1.0,
            zoom: 1.0,
        }
    }

    pub fn begin_frame(&mut self, fb_w: u32, fb_h: u32) {
        self.fb_w = fb_w.max(1) as f32;
        self.fb_h = fb_h.max(1) as f32;
        self.cpu.clear();
    }

    pub fn zoom(&self) -> f32 {
        self.zoom
    }

    pub fn set_zoom(&mut self, zoom: f32) {
        self.zoom = zoom.max(0.05);
    }

    /// Rectangle plein, coin haut-gauche, en pixels.
    pub fn push_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
        let corners = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
        self.quad(corners, [[0.0; 2]; 4], [color; 4], [0.0; 4], kind::SOLID);
    }

    /// Quadrilatère plein, une couleur par sommet (haut-gauche puis sens
    /// horaire) : dégradés libres, triangles si deux sommets coïncident.
    pub fn push_quad(&mut self, corners: [[f32; 2]; 4], colors: [[f32; 4]; 4]) {
        self.quad(corners, [[0.0; 2]; 4], colors, [0.0; 4], kind::SOLID);
    }

    /// Panneau vectoriel (cf. `Panel`).
    pub fn push_panel(&mut self, x: f32, y: f32, w: f32, h: f32, p: &Panel) {
        let k = if p.bevel { kind::BEVEL } else { kind::BOX };
        let r = p.radius.min(w * 0.5).min(h * 0.5);
        self.shape([x, y, w, h], 1.0, [p.top, p.bottom], [w * 0.5, h * 0.5, r, 0.0], k);
        if p.border_width > 0.0 {
            self.shape([x, y, w, h], 1.0, [p.border; 2], [w * 0.5, h * 0.5, r, p.border_width], k);
        }
    }

    /// Halo diffus autour d'un rectangle, qui s'éteint en `spread` pixels.
    pub fn push_glow(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, spread: f32, color: [f32; 4]) {
        self.shape([x, y, w, h], spread, [color; 2], [w * 0.5, h * 0.5, radius, spread], kind::SOFT);
    }

    /// Arc de cercle aux bouts ronds ; angles en radians, y vers le bas.
    pub fn push_arc(&mut self, cx: f32, cy: f32, radius: f32, thickness: f32, from: f32, to: f32, color: [f32; 4]) {
        let params = [radius, thickness * 0.5, (from + to) * 0.5, (to - from).abs() * 0.5];
        self.shape([cx, cy, 0.0, 0.0], radius + thickness, [color; 2], params, kind::ARC);
    }

    /// Trait aux bouts ronds.
    pub fn push_line(&mut self, a: [f32; 2], b: [f32; 2], thickness: f32, color: [f32; 4]) {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = dx.hypot(dy).max(1e-3);
        let (ux, uy) = (dx / len, dy / len);
        let half = [len * 0.5 + thickness * 0.5, thickness * 0.5];
        let (cx, cy) = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5);
        let local = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|s: [f32; 2]| [s[0] * (half[0] + 1.0), s[1] * (half[1] + 1.0)]);
        let corners = local.map(|l| [cx + l[0] * ux - l[1] * uy, cy + l[0] * uy + l[1] * ux]);
        self.quad(corners, local, [color; 4], [half[0], half[1], half[1], 0.0], kind::BOX);
    }

    /// Texte à chasse fixe : chaque signe occupe `8 × scale` pixels.
    pub fn push_text(&mut self, x: f32, y: f32, scale: f32, color: [f32; 4], text: &str) {
        for (i, ch) in text.chars().enumerate() {
            self.glyph(code_of(ch), x + i as f32 * 8.0 * scale, y, scale, color, 0.0, 0.55);
        }
    }

    /// Texte à chasse variable ; `weight` de 0 (normal) à 0,2 (gras).
    pub fn push_label(&mut self, x: f32, y: f32, scale: f32, color: [f32; 4], weight: f32, text: &str) {
        let mut at = x;
        for ch in text.chars() {
            let code = code_of(ch);
            if let Some((left, right)) = self.extents[code as usize] {
                self.glyph(code, at - left * scale, y, scale, color, weight, 0.35);
                at += (right - left + TRACKING) * scale;
            } else {
                at += SPACE * scale;
            }
        }
    }

    /// Largeur en pixels de `text` dessiné par `push_label`.
    pub fn label_width(&self, scale: f32, text: &str) -> f32 {
        let advance = |ch| self.extents[code_of(ch) as usize].map_or(SPACE, |(l, r)| r - l + TRACKING);
        (text.chars().map(advance).sum::<f32>() - TRACKING).max(0.0) * scale
    }

    /// Icône centrée en `(cx, cy)`, tournée de `angle` radians (sens horaire).
    pub fn push_icon(&mut self, icon: Icon, cx: f32, cy: f32, size: f32, angle: f32, color: [f32; 4]) {
        let (s, c) = angle.sin_cos();
        let half = (4.0 + PAD) * size / 8.0;
        let corners = [[-half, -half], [half, -half], [half, half], [-half, half]]
            .map(|p: [f32; 2]| [cx + p[0] * c - p[1] * s, cy + p[0] * s + p[1] * c]);
        self.quad(corners, cell_uv(icon as u8), [color; 4], [0.0, 0.35, 0.0, 0.0], kind::GLYPH);
    }

    /// Efface les primitives déjà émises pour cette frame.
    pub fn clear(&mut self) {
        self.cpu.clear();
    }

    pub fn flush<'a>(&'a mut self, pass: &mut wgpu::RenderPass<'a>) {
        if self.cpu.is_empty() {
            return;
        }
        self.cpu.truncate(MAX_VERTICES as usize);
        self.queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&self.cpu));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..self.cpu.len() as u32, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    fn glyph(&mut self, code: u8, x: f32, y: f32, scale: f32, color: [f32; 4], weight: f32, halo: f32) {
        if self.extents[code as usize].is_none() {
            return;
        }
        let (a, b) = (-PAD * scale, (8.0 + PAD) * scale);
        let corners = [[x + a, y + a], [x + b, y + a], [x + b, y + b], [x + a, y + b]];
        self.quad(corners, cell_uv(code), [color; 4], [weight, halo, 0.0, 0.0], kind::GLYPH);
    }

    /// Forme calculée, dans un rectangle élargi de `margin` pixels.
    fn shape(&mut self, [x, y, w, h]: [f32; 4], margin: f32, [top, bottom]: [[f32; 4]; 2], params: [f32; 4], k: u32) {
        let (hw, hh) = (w * 0.5 + margin, h * 0.5 + margin);
        let (cx, cy) = (x + w * 0.5, y + h * 0.5);
        let local = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
        self.quad(local.map(|l| [cx + l[0], cy + l[1]]), local, [top, top, bottom, bottom], params, k);
    }

    fn quad(&mut self, corners: [[f32; 2]; 4], uv: [[f32; 2]; 4], colors: [[f32; 4]; 4], params: [f32; 4], kind: u32) {
        let z = self.zoom;
        // Dimensions des formes en pixels (les deux derniers paramètres
        // d'un arc sont des angles).
        let (uz, params) = match kind {
            kind::SOLID | kind::GLYPH => (1.0, params),
            kind::ARC => (z, [params[0] * z, params[1] * z, params[2], params[3]]),
            _ => (z, params.map(|p| p * z)),
        };
        let v: [TextVertex; 4] = std::array::from_fn(|i| TextVertex {
            position: [corners[i][0] * z / self.fb_w * 2.0 - 1.0, 1.0 - corners[i][1] * z / self.fb_h * 2.0],
            uv: uv[i].map(|u| u * uz),
            color: colors[i],
            params,
            kind,
        });
        self.cpu.extend([v[0], v[1], v[2], v[0], v[2], v[3]]);
    }
}

fn code_of(ch: char) -> u8 {
    if ch.is_ascii() { ch as u8 } else { b'?' }
}

fn cell_uv(code: u8) -> [[f32; 2]; 4] {
    let (col, row) = (u32::from(code) % ATLAS_COLS, u32::from(code) / ATLAS_COLS);
    let u = |c: u32| c as f32 / ATLAS_COLS as f32;
    let v = |r: u32| r as f32 / ATLAS_ROWS as f32;
    [[u(col), v(row)], [u(col + 1), v(row)], [u(col + 1), v(row + 1)], [u(col), v(row + 1)]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_cells_do_not_bleed_into_each_other() {
        let (atlas, extents) = build_atlas();
        assert!(extents[b'A' as usize].is_some() && extents[b' ' as usize].is_none());
        for code in 0..128u32 {
            let (ox, oy) = (code % ATLAS_COLS * CELL, code / ATLAS_COLS * CELL);
            for k in 0..CELL {
                for (x, y) in [(k, 0), (k, CELL - 1), (0, k), (CELL - 1, k)] {
                    assert!(atlas[((oy + y) * ATLAS_W + ox + x) as usize] < 128, "signe {code}");
                }
            }
        }
    }
}
