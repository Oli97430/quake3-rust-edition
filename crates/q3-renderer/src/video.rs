//! Plan vidéo : une image RGBA (trame de cinématique) dessinée en 2D sous
//! le HUD — fond animé du menu ou cinématique plein écran.
//!
//! Le moteur pousse les trames décodées avec [`VideoLayer::set_frame`],
//! puis demande l'affichage à chaque frame avec [`VideoLayer::show`].
//! Sans demande, rien n'est dessiné.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

/// Cadrage de l'image dans l'écran.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VideoFit {
    /// Rectangle donné en pixels écran (carte plein écran).
    Rect { x: f32, y: f32, w: f32, h: f32 },
    /// Remplit tout l'écran, quitte à rogner l'image (fond de menu).
    Cover,
    /// Image entière, bandes noires autour (cinématique).
    Contain,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QuadUniform {
    /// Rectangle en NDC : x0, y0 (haut-gauche), x1, y1 (bas-droite).
    rect: [f32; 4],
    /// Fenêtre d'UV : u0, v0, u1, v1.
    uv: [f32; 4],
    /// Teinte RGB multipliée à l'image, alpha de sortie.
    tint: [f32; 4],
}

const SHADER: &str = r#"
struct Quad { rect: vec4<f32>, uv: vec4<f32>, tint: vec4<f32> };
@group(0) @binding(0) var<uniform> quad: Quad;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    // Deux triangles : (0,0) (1,0) (0,1) / (0,1) (1,0) (1,1).
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let c = corners[i];
    var out: VsOut;
    out.pos = vec4<f32>(mix(quad.rect.x, quad.rect.z, c.x), mix(quad.rect.y, quad.rect.w, c.y), 0.0, 1.0);
    out.uv = vec2<f32>(mix(quad.uv.x, quad.uv.z, c.x), mix(quad.uv.y, quad.uv.w, c.y));
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(tex, samp, in.uv);
    return vec4<f32>(c.rgb * quad.tint.rgb, quad.tint.a);
}
"#;

pub struct VideoLayer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Fond noir (bandes) puis image : un uniforme chacun.
    uniforms: [wgpu::Buffer; 2],
    texture: Option<wgpu::Texture>,
    bind_groups: Option<[wgpu::BindGroup; 2]>,
    size: (u32, u32),
    /// Affichage demandé pour la frame courante : cadrage, luminosité,
    /// opacité du fond noir plein écran dessiné dessous.
    shown: Option<(VideoFit, f32, f32)>,
}

impl VideoLayer {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("video-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("video-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("video-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("video-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("video-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<QuadUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniforms = [uniform("video-backdrop"), uniform("video-image")];
        Self {
            device,
            queue,
            pipeline,
            layout,
            sampler,
            uniforms,
            texture: None,
            bind_groups: None,
            size: (0, 0),
            shown: None,
        }
    }

    /// Remplace l'image par une trame RGBA de `w × h` pixels.
    pub fn set_frame(&mut self, w: u32, h: u32, rgba: &[u8]) {
        if w == 0 || h == 0 || rgba.len() != (w as usize) * (h as usize) * 4 {
            return;
        }
        if self.size != (w, h) || self.texture.is_none() {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("video-frame"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let group = |buffer: &wgpu::Buffer| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("video-bg"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                })
            };
            self.bind_groups = Some([group(&self.uniforms[0]), group(&self.uniforms[1])]);
            self.texture = Some(texture);
            self.size = (w, h);
        }
        if let Some(texture) = self.texture.as_ref() {
            self.queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                rgba,
                wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
    }

    /// Une image a-t-elle déjà été fournie ?
    pub fn has_frame(&self) -> bool {
        self.texture.is_some()
    }

    /// Demande l'affichage pour la frame courante (`brightness` 0..1).
    pub fn show(&mut self, fit: VideoFit, brightness: f32) {
        self.show_over(fit, brightness, 1.0);
    }

    /// Comme [`Self::show`], avec un fond noir d'opacité `backdrop`.
    pub fn show_over(&mut self, fit: VideoFit, brightness: f32, backdrop: f32) {
        self.shown = Some((fit, brightness.clamp(0.0, 1.0), backdrop.clamp(0.0, 1.0)));
    }

    /// Oublie la demande d'affichage (début de frame).
    pub fn begin_frame(&mut self) {
        self.shown = None;
    }

    /// Rectangle NDC et fenêtre d'UV de l'image `image` cadrée dans un
    /// écran `screen` (largeur, hauteur).
    fn placement(fit: VideoFit, image: (f32, f32), screen: (f32, f32)) -> ([f32; 4], [f32; 4]) {
        let (ia, sa) = (image.0 / image.1, screen.0 / screen.1);
        match fit {
            VideoFit::Rect { x, y, w, h } => {
                let ndc = |px: f32, py: f32| (px / screen.0 * 2.0 - 1.0, 1.0 - py / screen.1 * 2.0);
                let ((x0, y0), (x1, y1)) = (ndc(x, y), ndc(x + w, y + h));
                ([x0, y0, x1, y1], [0.0, 0.0, 1.0, 1.0])
            }
            VideoFit::Cover => {
                // Rogne l'axe qui dépasse.
                let (u, v) = if sa > ia { (1.0, ia / sa) } else { (sa / ia, 1.0) };
                ([-1.0, 1.0, 1.0, -1.0], [0.5 - u * 0.5, 0.5 - v * 0.5, 0.5 + u * 0.5, 0.5 + v * 0.5])
            }
            VideoFit::Contain => {
                let (w, h) = if sa > ia { (ia / sa, 1.0) } else { (1.0, sa / ia) };
                ([-w, h, w, -h], [0.0, 0.0, 1.0, 1.0])
            }
        }
    }

    /// Dessine le plan vidéo s'il a été demandé pour cette frame.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, fb_w: u32, fb_h: u32) {
        let (Some((fit, brightness, veil)), Some(groups)) = (self.shown, self.bind_groups.as_ref()) else {
            return;
        };
        let (rect, uv) = Self::placement(
            fit,
            (self.size.0 as f32, self.size.1 as f32),
            (fb_w.max(1) as f32, fb_h.max(1) as f32),
        );
        let backdrop = QuadUniform { rect: [-1.0, 1.0, 1.0, -1.0], uv: [0.0; 4], tint: [0.0, 0.0, 0.0, veil] };
        let image = QuadUniform { rect, uv, tint: [brightness, brightness, brightness, 1.0] };
        self.queue.write_buffer(&self.uniforms[0], 0, bytemuck::bytes_of(&backdrop));
        self.queue.write_buffer(&self.uniforms[1], 0, bytemuck::bytes_of(&image));
        pass.set_pipeline(&self.pipeline);
        for group in groups {
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..6, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_crops_and_contain_letterboxes() {
        // Image 16:9 sur un écran 32:9.
        let (rect, uv) = VideoLayer::placement(VideoFit::Cover, (1280.0, 720.0), (3840.0, 1080.0));
        assert_eq!(rect, [-1.0, 1.0, 1.0, -1.0]);
        assert!((uv[0], uv[2]) == (0.0, 1.0) && (uv[3] - uv[1] - 0.5).abs() < 1e-5);
        let (rect, uv) = VideoLayer::placement(VideoFit::Contain, (1280.0, 720.0), (3840.0, 1080.0));
        assert!((rect[2] - 0.5).abs() < 1e-5 && rect[1] == 1.0);
        assert_eq!(uv, [0.0, 0.0, 1.0, 1.0]);
        // Rectangle en pixels : coin haut-gauche de l'écran → NDC (-1, 1).
        let fit = VideoFit::Rect { x: 0.0, y: 0.0, w: 500.0, h: 250.0 };
        let (rect, _) = VideoLayer::placement(fit, (64.0, 64.0), (1000.0, 1000.0));
        assert_eq!(rect, [-1.0, 1.0, 0.0, 0.5]);
        // Écran plus haut que l'image : bandes en haut et en bas.
        let (rect, _) = VideoLayer::placement(VideoFit::Contain, (1280.0, 720.0), (1000.0, 1000.0));
        assert!(rect[2] == 1.0 && (rect[1] - 0.5625).abs() < 1e-5);
    }
}
