//! Lumières de la nuit sur l'île : lampadaires, boutiques, phares.

use q3_math::Vec3;
use q3_renderer::local_light::LocalLight;
use q3_renderer::scenery::SceneryInstance;

use crate::vehicle::{Kind, Vehicle};

/// Au-delà, seule la lanterne reste visible, pas la lumière au sol.
const RANGE: f32 = 5200.0;
/// Lumières fixes envoyées au plus (le reste va aux phares et aux tirs).
const MAX_FIXED: usize = 30;

/// Part de nuit `[0, 1]` pour un soleil de hauteur `sun_z` : même courbe
/// que les fenêtres et lanternes dans `scenery.wgsl`.
pub fn night(sun_z: f32) -> f32 {
    let t = ((sun_z + 0.04) / 0.20).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// Lumières fixes des secteurs de ville chargés.
#[derive(Default)]
pub struct TownLights {
    sectors: hashbrown::HashMap<u64, Vec<LocalLight>>,
}

impl TownLights {
    pub fn add_sector(&mut self, key: u64, instances: &[(u16, SceneryInstance)]) {
        let lights: Vec<LocalLight> = instances.iter().flat_map(|(kind, inst)| fixture(*kind, inst)).collect();
        if !lights.is_empty() {
            self.sectors.insert(key, lights);
        }
    }

    pub fn remove_sector(&mut self, key: u64) {
        self.sectors.remove(&key);
    }

    /// Les plus proches de `eye`, allumées selon `night`. Les dernières
    /// s'éteignent en fondu : aucune ne surgit quand on avance.
    pub fn nearest(&self, eye: Vec3, night: f32) -> Vec<LocalLight> {
        if night < 0.01 {
            return Vec::new();
        }
        let mut near: Vec<(f32, LocalLight)> = self
            .sectors
            .values()
            .flatten()
            .map(|l| ((l.pos() - eye).length(), *l))
            .filter(|(d, _)| *d < RANGE)
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let edge = near.get(MAX_FIXED).map_or(RANGE, |(d, _)| *d);
        near.truncate(MAX_FIXED);
        near.into_iter()
            .map(|(d, l)| l.dimmed(night * ((edge - d) / (edge * 0.25)).clamp(0.0, 1.0)))
            .collect()
    }
}

/// Lumières portées par un objet du décor.
fn fixture(kind: u16, inst: &SceneryInstance) -> Vec<LocalLight> {
    let [c, s] = inst.rot;
    let at = |x: f32, y: f32, z: f32| {
        Vec3::from(inst.pos) + Vec3::new(x * c - y * s, x * s + y * c, z) * inst.scale
    };
    if kind == crate::scenery::K_LAMP {
        // Lanterne au bout de la crosse (cf. `buildings::lamp_post`).
        return vec![LocalLight::spot(at(39.0, 0.0, 166.0), 640.0, [4.6, 3.0, 1.35], 0.55, -Vec3::Z, 0.05)];
    }
    if kind == crate::scenery::K_SHOP {
        // Enseigne, et plafonnier de la boutique ouverte sur la rue.
        return vec![
            LocalLight::point(at(128.0, 0.0, 150.0), 420.0, [2.4, 1.7, 0.95], 0.12),
            LocalLight::point(at(0.0, 0.0, 118.0), 330.0, [2.0, 1.75, 1.35], 0.0),
        ];
    }
    Vec::new()
}

/// Phares d'un véhicule conduit.
pub fn headlights(v: &Vehicle, night: f32) -> Option<LocalLight> {
    if night < 0.01 || v.wrecked() {
        return None;
    }
    let (nose, height) = match v.kind {
        Kind::Buggy => (92.0, 40.0),
        Kind::Pickup => (122.0, 46.0),
        Kind::Boat => (150.0, 60.0),
    };
    let body = v.chassis();
    let pos = body.transform_point3(Vec3::new(nose, 0.0, height));
    let dir = body.transform_vector3(Vec3::new(1.0, 0.0, -0.10));
    Some(LocalLight::spot(pos, 2600.0, [5.2, 4.9, 4.2], 0.04, dir, 0.78).dimmed(night))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lamp(x: f32) -> (u16, SceneryInstance) {
        let inst = SceneryInstance {
            pos: [x, 0.0, 0.0],
            scale: 1.0,
            rot: [1.0, 0.0],
            phase: 0.0,
            max_dist: 0.0,
            tint: [128; 4],
        };
        (crate::scenery::K_LAMP, inst)
    }

    #[test]
    fn lamps_light_up_at_night_only_and_follow_their_sector() {
        assert_eq!(night(0.5), 0.0);
        assert_eq!(night(-0.3), 1.0);
        let mut town = TownLights::default();
        town.add_sector(7, &[lamp(100.0), lamp(400.0), lamp(90_000.0)]);
        assert!(town.nearest(Vec3::ZERO, 0.0).is_empty());
        let lit = town.nearest(Vec3::ZERO, 1.0);
        assert_eq!(lit.len(), 2);
        assert_eq!(lit[0].pos().x, 139.0);
        town.remove_sector(7);
        assert!(town.nearest(Vec3::ZERO, 1.0).is_empty());
    }

    #[test]
    fn a_dense_town_keeps_room_for_headlights() {
        let mut town = TownLights::default();
        let many: Vec<_> = (0..200).map(|k| lamp(k as f32 * 20.0)).collect();
        town.add_sector(1, &many);
        assert_eq!(town.nearest(Vec3::ZERO, 1.0).len(), MAX_FIXED);
    }

    #[test]
    fn headlights_point_ahead() {
        let v = Vehicle::new(Vec3::ZERO, std::f32::consts::FRAC_PI_2);
        let l = headlights(&v, 1.0).expect("phares");
        assert!(l.pos().y > 80.0 && l.pos().x.abs() < 1.0);
        assert!(headlights(&v, 0.0).is_none());
    }
}
