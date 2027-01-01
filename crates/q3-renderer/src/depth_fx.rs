//! Occlusion ambiante et halos des lumières, calculés d'après la profondeur
//! du monde (cf. `depth_fx.wgsl`).

use bytemuck::{Pod, Zeroable};

use crate::{camera::Camera, SCENE_HDR_FORMAT};

const SHADER: &str = concat!(include_str!("shaders/lights.wgsl"), include_str!("shaders/depth_fx.wgsl"));

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ViewUniform {
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    lens: [f32; 4],
    misc: [f32; 4],
}

pub struct DepthFx {
    gather: wgpu::RenderPipeline,
    apply: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    view_bgl: wgpu::BindGroupLayout,
    gathered_bgl: wgpu::BindGroupLayout,
    view_bg: wgpu::BindGroup,
    gathered_bg: wgpu::BindGroup,
    gathered: wgpu::TextureView,
}

impl DepthFx {
    /// `depth` : copie de la profondeur du monde, à la taille `(w, h)`.
    pub fn new(device: &wgpu::Device, camera_bgl: &wgpu::BindGroupLayout, depth: &wgpu::TextureView, w: u32, h: u32) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("depth-fx-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let view_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("depth-fx-view-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture(1, wgpu::TextureSampleType::Depth),
            ],
        });
        let gathered_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("depth-fx-gathered-bgl"),
            entries: &[texture(0, wgpu::TextureSampleType::Float { filterable: false })],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth-fx-view"),
            size: std::mem::size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pipeline = |label, entry, layouts: &[&wgpu::BindGroupLayout], blend| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: "vs_main",
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: entry,
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: SCENE_HDR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            })
        };
        // image × occlusion + halos
        let over = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::SrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let gather = pipeline("depth-fx-gather", "fs_gather", &[camera_bgl, &view_bgl], None);
        let apply = pipeline("depth-fx-apply", "fs_apply", &[camera_bgl, &view_bgl, &gathered_bgl], Some(over));
        let (view_bg, gathered, gathered_bg) = targets(device, &view_bgl, &gathered_bgl, &uniform, depth, w, h);
        Self { gather, apply, uniform, view_bgl, gathered_bgl, view_bg, gathered_bg, gathered }
    }

    pub fn resize(&mut self, device: &wgpu::Device, depth: &wgpu::TextureView, w: u32, h: u32) {
        (self.view_bg, self.gathered, self.gathered_bg) =
            targets(device, &self.view_bgl, &self.gathered_bgl, &self.uniform, depth, w, h);
    }

    /// Assombrit les creux de `scene` et y ajoute les halos.
    pub fn run(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        camera_bg: &wgpu::BindGroup,
        scene: &wgpu::TextureView,
        frame: u32,
    ) {
        let axes = camera.angles.to_vectors();
        let tan_y = (camera.fov_y_deg().to_radians() * 0.5).tan();
        let (eye, r, u, f) = (camera.position, axes.right, axes.up, axes.forward);
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&ViewUniform {
                eye: [eye.x, eye.y, eye.z, 0.0],
                right: [r.x, r.y, r.z, tan_y * camera.aspect.max(0.0001)],
                up: [u.x, u.y, u.z, tan_y],
                forward: [f.x, f.y, f.z, 0.0],
                lens: [camera.taa_jitter[0], camera.taa_jitter[1], camera.z_near, camera.z_far],
                misc: [frame as f32, 0.85, 1.0, 0.0],
            }),
        );
        for (label, pipeline, target, load) in [
            ("depth-fx-gather", &self.gather, &self.gathered, wgpu::LoadOp::Clear(wgpu::Color::BLACK)),
            ("depth-fx-apply", &self.apply, scene, wgpu::LoadOp::Load),
        ] {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, camera_bg, &[]);
            pass.set_bind_group(1, &self.view_bg, &[]);
            if label == "depth-fx-apply" {
                pass.set_bind_group(2, &self.gathered_bg, &[]);
            }
            pass.draw(0..3, 0..1);
        }
    }
}

fn targets(
    device: &wgpu::Device,
    view_bgl: &wgpu::BindGroupLayout,
    gathered_bgl: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    depth: &wgpu::TextureView,
    w: u32,
    h: u32,
) -> (wgpu::BindGroup, wgpu::TextureView, wgpu::BindGroup) {
    let view_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("depth-fx-view-bg"),
        layout: view_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
        ],
    });
    let gathered = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("depth-fx-gathered"),
            size: wgpu::Extent3d { width: w.div_ceil(2).max(1), height: h.div_ceil(2).max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let gathered_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("depth-fx-gathered-bg"),
        layout: gathered_bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&gathered) }],
    });
    (view_bg, gathered, gathered_bg)
}
