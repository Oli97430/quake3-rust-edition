//! Pluie des cartes terrain : traits procéduraux dessinés autour de la
//! caméra (cf. `shaders/rain.wgsl`). Aucun tampon ni état : la densité
//! est le nombre d'instances dessinées.

use crate::DEPTH_FORMAT;

/// Traits dessinés sous une pluie battante.
const MAX_STREAKS: u32 = 9000;

pub struct RainRenderer {
    pipeline: wgpu::RenderPipeline,
}

impl RainRenderer {
    pub fn new(
        device: &wgpu::Device,
        camera_bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rain-shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/atmo.wgsl"), include_str!("shaders/rain.wgsl")).into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rain-pipeline-layout"),
            bind_group_layouts: &[camera_bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rain-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                // Cachée par le relief et le décor, sans écrire la profondeur.
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        Self { pipeline }
    }

    /// Nombre de traits pour une intensité `[0, 1]`.
    pub fn streaks(intensity: f32) -> u32 {
        (intensity.clamp(0.0, 1.0) * MAX_STREAKS as f32) as u32
    }

    /// Dessine la pluie. L'appelant a lié la caméra au groupe 0.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, intensity: f32) {
        let n = Self::streaks(intensity);
        if n == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.draw(0..6, 0..n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streak_count_follows_intensity() {
        assert_eq!(RainRenderer::streaks(0.0), 0);
        assert_eq!(RainRenderer::streaks(-1.0), 0);
        assert_eq!(RainRenderer::streaks(1.0), MAX_STREAKS);
        assert_eq!(RainRenderer::streaks(7.0), MAX_STREAKS);
        assert!(RainRenderer::streaks(0.5) > 0 && RainRenderer::streaks(0.5) < MAX_STREAKS);
    }
}
