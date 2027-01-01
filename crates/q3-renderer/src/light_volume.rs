//! Grille de lumière de la map (`lightgrid`) en textures 3D : d'où vient la
//! lumière en chaque point, pour le relief et les reflets des murs.

use bytemuck::{Pod, Zeroable};
use q3_bsp::{lightgrid::LightGrid, Bsp};
use wgpu::util::DeviceExt;

/// Taille maximale d'une texture 3D sur le matériel visé.
const MAX_SIDE: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct VolumeUniform {
    /// xyz = position du premier échantillon, w = 1 si la grille existe.
    origin: [f32; 4],
    /// xyz = 1 / (taille de cellule × nombre de cellules), w inutilisé.
    scale: [f32; 4],
    /// xyz = demi-texel.
    half: [f32; 4],
}

pub struct LightVolume {
    pub color: wgpu::TextureView,
    pub dir: wgpu::TextureView,
    pub uniform: wgpu::Buffer,
}

impl LightVolume {
    /// Une map sans grille donne un volume neutre (aucun effet au rendu).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, bsp: &Bsp) -> Self {
        let grid = LightGrid::from_bsp(bsp).filter(|g| g.bounds().iter().all(|n| *n <= MAX_SIDE));
        let (size, (color, dir), uniform) = match &grid {
            Some(g) => {
                let (o, c, n) = (g.origin(), g.cell(), g.bounds().map(|v| v as f32));
                let uniform = VolumeUniform {
                    origin: [o[0], o[1], o[2], 1.0],
                    scale: [1.0 / (c[0] * n[0]), 1.0 / (c[1] * n[1]), 1.0 / (c[2] * n[2]), 0.0],
                    half: [0.5 / n[0], 0.5 / n[1], 0.5 / n[2], 0.0],
                };
                (g.bounds(), g.texels(), uniform)
            }
            None => ([1; 3], (vec![0; 4], vec![128, 128, 128, 0]), VolumeUniform::zeroed()),
        };
        let texture = |label, data: &[u8]| {
            device
                .create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width: size[0] as u32,
                            height: size[1] as u32,
                            depth_or_array_layers: size[2] as u32,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D3,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    data,
                )
                .create_view(&Default::default())
        };
        Self {
            color: texture("light-volume-color", &color),
            dir: texture("light-volume-dir", &dir),
            uniform: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("light-volume-uniform"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
        }
    }
}
