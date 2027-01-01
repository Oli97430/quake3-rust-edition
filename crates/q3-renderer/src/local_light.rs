//! Lumières locales des scènes : lampadaires, phares, explosions, tirs.
//!
//! Le tampon est lié dans le groupe de la caméra (binding 1) : tous les
//! pipelines peuvent le lire, il suffit de préfixer `lights.wgsl`.

use bytemuck::{Pod, Zeroable};
use q3_math::Vec3;

/// Nombre de lumières envoyées au GPU (identique à `lights.wgsl`).
pub const MAX_LOCAL_LIGHTS: usize = 48;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct LocalLight {
    /// xyz = centre monde, w = portée.
    pos_radius: [f32; 4],
    /// rgb = couleur × intensité, a = part de halo dans l'air.
    color: [f32; 4],
    /// xyz = axe, w = cosinus du bord du cône (-2 = tous azimuts).
    cone: [f32; 4],
}

impl LocalLight {
    /// Lumière qui rayonne partout. `glow` : halo visible dans l'air.
    pub fn point(pos: Vec3, radius: f32, color: [f32; 3], glow: f32) -> Self {
        Self {
            pos_radius: [pos.x, pos.y, pos.z, radius.max(1.0)],
            color: [color[0], color[1], color[2], glow],
            cone: [0.0, 0.0, 0.0, -2.0],
        }
    }

    /// Projecteur : cône d'axe `dir`, éteint au-delà de l'angle dont le
    /// cosinus est `edge`.
    pub fn spot(pos: Vec3, radius: f32, color: [f32; 3], glow: f32, dir: Vec3, edge: f32) -> Self {
        let d = dir.normalize_or_zero();
        Self { cone: [d.x, d.y, d.z, edge.clamp(-1.0, 0.99)], ..Self::point(pos, radius, color, glow) }
    }

    /// La même, atténuée.
    pub fn dimmed(mut self, k: f32) -> Self {
        for c in &mut self.color[..3] {
            *c *= k;
        }
        self
    }

    pub fn pos(&self) -> Vec3 {
        Vec3::new(self.pos_radius[0], self.pos_radius[1], self.pos_radius[2])
    }
}

/// Tampon uniforme complet.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LocalLightBuffer {
    count: [u32; 4],
    lights: [LocalLight; MAX_LOCAL_LIGHTS],
}

impl LocalLightBuffer {
    /// Retient les premières lumières de `lights`, dans l'ordre donné.
    pub fn new(lights: impl Iterator<Item = LocalLight>) -> Self {
        let mut out = Self::zeroed();
        for (slot, light) in out.lights.iter_mut().zip(lights) {
            *slot = light;
            out.count[0] += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_keeps_the_first_lights_and_counts_them() {
        let light = |k: usize| LocalLight::point(Vec3::new(k as f32, 0.0, 0.0), 100.0, [1.0; 3], 0.0);
        assert_eq!(LocalLightBuffer::new(std::iter::empty()).count[0], 0);
        let full = LocalLightBuffer::new((0..MAX_LOCAL_LIGHTS + 9).map(light));
        assert_eq!(full.count[0] as usize, MAX_LOCAL_LIGHTS);
        assert_eq!(full.lights[3].pos().x, 3.0);
    }
}

#[cfg(test)]
mod shader_tests {
    use wgpu::naga::{front::wgsl, valid::{Capabilities, ValidationFlags, Validator}};

    /// Tous les shaders qui lisent les lumières locales restent valides, et
    /// leur tableau a la taille attendue par Rust.
    #[test]
    fn shaders_reading_local_lights_are_valid() {
        const ATMO: &str = include_str!("shaders/atmo.wgsl");
        const LIGHTS: &str = include_str!("shaders/lights.wgsl");
        assert!(LIGHTS.contains(&format!("array<LocalLight, {}>", super::MAX_LOCAL_LIGHTS)));
        for (name, parts) in [
            ("terrain", vec![ATMO, LIGHTS, include_str!("shaders/terrain.wgsl")]),
            ("scenery", vec![ATMO, LIGHTS, include_str!("shaders/scenery.wgsl")]),
            ("drone", vec![ATMO, LIGHTS, include_str!("shaders/drone.wgsl")]),
            ("model", vec![LIGHTS, include_str!("shaders/model.wgsl")]),
            ("depth_fx", vec![LIGHTS, include_str!("shaders/depth_fx.wgsl")]),
            ("particle", vec![LIGHTS, include_str!("shaders/particle.wgsl")]),
            ("material", vec![include_str!("shaders/material.wgsl")]),
        ] {
            let source = parts.concat();
            let module = wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{name} : {}", e.emit_to_string(&source)));
            Validator::new(ValidationFlags::all(), Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name} : {e:?}"));
        }
    }
}
