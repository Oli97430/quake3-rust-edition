//! Ambiance des îles à l'échelle réelle : météo (averses), petites
//! particules de vie (papillons, lucioles, feuilles mortes, embruns des
//! cascades) et mesure de ce qui entoure le joueur (mer, rivière, forêt)
//! pour les sons d'ambiance.
//!
//! Rien ici n'est simulé dans la durée : les particules sont lancées avec
//! une vitesse constante et vivent quelques secondes, et la météo est une
//! fonction pure de l'heure — deux joueurs voient la même averse.

use crate::scenery::Generator;
use q3_math::Vec3;

/// Particule à lancer : `(position, vitesse, couleur, taille début,
/// taille fin, durée de vie)`.
pub type Puff = (Vec3, Vec3, [f32; 4], f32, f32, f32);

/// Ce qui entoure le joueur, chaque terme dans `[0, 1]`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Surroundings {
    /// Proximité de la mer (1 = les pieds dans l'eau).
    pub sea: f32,
    /// Proximité d'une rivière.
    pub river: f32,
    /// Densité du couvert forestier.
    pub forest: f32,
    /// Exposition au vent : altitude et absence d'arbres.
    pub wind: f32,
}

/// Bruit de valeur 1D lissé, `[0, 1]`.
fn noise1(x: f32, seed: u32) -> f32 {
    let i = x.floor();
    let f = x - i;
    let h = |n: f32| {
        let mut v = (n as i64 as u32).wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
        v ^= v >> 15;
        v = v.wrapping_mul(0x2C1B_3C6D);
        v ^= v >> 12;
        (v & 0xFFFF) as f32 / 65535.0
    };
    let u = f * f * (3.0 - 2.0 * f);
    h(i) + (h(i + 1.0) - h(i)) * u
}

/// Intensité de la pluie à l'instant `time` (secondes) : averses d'une
/// à deux minutes, séparées par de longues éclaircies.
pub fn rain_at(time: f32) -> f32 {
    let n = noise1(time / 100.0, 77) * 0.75 + noise1(time / 37.0, 91) * 0.25;
    let x = ((n - 0.60) / 0.14).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Volume de chaque ambiance sonore (ordre de `q3_sound::ambient::Ambient::ALL` :
/// ressac, vent, pluie, rivière, oiseaux, grillons) selon les alentours,
/// la pluie et la hauteur du soleil.
pub fn sound_mix(around: Surroundings, rain: f32, sun_z: f32) -> [f32; 6] {
    let day = ((sun_z + 0.05) / 0.25).clamp(0.0, 1.0);
    let dry = 1.0 - rain;
    let land = 1.0 - around.sea;
    [
        around.sea * 0.60,
        (around.wind * 0.40 + rain * 0.12).min(0.6),
        rain * 0.65,
        around.river * 0.45,
        day * dry * land * (0.06 + 0.30 * around.forest),
        (1.0 - day) * dry * land * 0.22,
    ]
}

pub struct Ambience {
    rng: u32,
    last_now: f32,
    /// Particules dues, en fraction (accumulateurs par famille).
    due_fly: f32,
    due_leaf: f32,
    due_probe: f32,
    due_survey: f32,
    around: Surroundings,
}

impl Default for Ambience {
    fn default() -> Self {
        Self { rng: 0x2545_F491, last_now: 0.0, due_fly: 0.0, due_leaf: 0.0, due_probe: 0.0, due_survey: 1.0, around: Surroundings::default() }
    }
}

impl Ambience {
    fn f(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng >> 8) as f32 / 16_777_216.0
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }

    /// Point au hasard dans la couronne `[r0, r1]` autour de `c`.
    fn ring(&mut self, c: Vec3, r0: f32, r1: f32) -> (f32, f32) {
        let a = self.range(0.0, std::f32::consts::TAU);
        let r = self.range(r0, r1);
        (c.x + a.cos() * r, c.y + a.sin() * r)
    }

    /// Dernière mesure des alentours.
    pub fn around(&self) -> Surroundings {
        self.around
    }

    /// Mesure ce qui entoure `cam` : sonde le terrain sur deux cercles.
    fn survey(g: &Generator, cam: Vec3, sea_level: f32, scale: f32) -> Surroundings {
        let mut sea = 0.0_f32;
        let mut river = 0.0_f32;
        for (radius, weight) in [(0.0, 1.0), (350.0, 0.8), (900.0, 0.5), (2000.0, 0.25)] {
            let steps = if radius == 0.0 { 1 } else { 8 };
            for k in 0..steps {
                let a = k as f32 / steps as f32 * std::f32::consts::TAU;
                let ground = g.ground(cam.x + a.cos() * radius, cam.y + a.sin() * radius);
                if ground.z <= sea_level + 0.6 {
                    sea = sea.max(weight);
                }
                if ground.feature < 0 && radius <= 900.0 {
                    river = river.max(weight);
                }
            }
        }
        let here = g.ground(cam.x, cam.y);
        let forest = g.canopy(cam.x, cam.y, &here).clamp(0.0, 1.0);
        let alt = ((cam.z - sea_level) / scale / 1200.0).clamp(0.0, 1.0);
        Surroundings { sea, river, forest, wind: (0.25 + 0.75 * alt) * (1.0 - 0.6 * forest) }
    }

    /// Avance l'ambiance jusqu'à `now` et lance les particules dues via
    /// `spawn`. `sun_z` = hauteur du soleil, `rain` = intensité de la pluie.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        now: f32,
        cam: Vec3,
        sun_z: f32,
        rain: f32,
        g: &Generator,
        sea_level: f32,
        scale: f32,
        mut spawn: impl FnMut(Puff),
    ) {
        let dt = (now - self.last_now).clamp(0.0, 0.1);
        self.last_now = now;
        self.due_survey += dt * 4.0;
        if self.due_survey >= 1.0 {
            self.due_survey = 0.0;
            self.around = Self::survey(g, cam, sea_level, scale);
        }
        let dry = 1.0 - rain;

        // Papillons le jour, lucioles la nuit : au ras de la végétation.
        self.due_fly += dt * 7.0 * dry;
        while self.due_fly >= 1.0 {
            self.due_fly -= 1.0;
            let (x, y) = self.ring(cam, 120.0, 750.0);
            let ground = g.ground(x, y);
            let sum = ground.splat.iter().map(|v| *v as f32).sum::<f32>().max(1.0);
            if ground.z <= sea_level + 2.0 || (ground.splat[2] as f32) / sum < 0.5 {
                continue;
            }
            let pos = Vec3::new(x, y, ground.z + self.range(12.0, 70.0));
            let heading = self.range(0.0, std::f32::consts::TAU);
            if sun_z > 0.05 {
                let palette = [[1.0, 0.85, 0.20], [1.0, 1.0, 0.95], [1.0, 0.55, 0.15], [0.55, 0.75, 1.0]];
                let c = palette[(self.f() * 4.0) as usize % 4];
                let vel = Vec3::new(heading.cos() * 26.0, heading.sin() * 26.0, self.range(-5.0, 7.0));
                spawn((pos, vel, [c[0], c[1], c[2], 0.95], 1.7, 1.7, self.range(3.0, 6.0)));
            } else {
                // Lucioles : point très lumineux (le bloom fait le halo).
                let vel = Vec3::new(heading.cos() * 9.0, heading.sin() * 9.0, self.range(-3.0, 5.0));
                spawn((pos, vel, [2.6, 3.4, 0.7, 0.9], 1.3, 0.4, self.range(1.5, 3.5)));
            }
        }

        // Feuilles mortes : elles tombent du couvert, poussées par le vent.
        self.due_leaf += dt * 9.0 * self.around.forest;
        while self.due_leaf >= 1.0 {
            self.due_leaf -= 1.0;
            let (x, y) = self.ring(cam, 60.0, 600.0);
            let ground = g.ground(x, y);
            if g.canopy(x, y, &ground) < 0.35 {
                continue;
            }
            let palette = [[0.62, 0.36, 0.08], [0.40, 0.42, 0.10], [0.70, 0.52, 0.12]];
            let c = palette[(self.f() * 3.0) as usize % 3];
            let pos = Vec3::new(x, y, ground.z + self.range(130.0, 230.0));
            let vel = Vec3::new(self.range(10.0, 34.0), self.range(4.0, 22.0), -self.range(34.0, 52.0));
            spawn((pos, vel, [c[0], c[1], c[2], 0.95], 2.0, 2.0, 4.5));
        }

        // Embruns : là où une rivière dévale une pente (rapide, cascade).
        self.due_probe += dt * 40.0;
        while self.due_probe >= 1.0 {
            self.due_probe -= 1.0;
            let (x, y) = self.ring(cam, 40.0, 1800.0);
            let here = g.ground(x, y);
            if here.feature >= 0 {
                continue;
            }
            let e = 24.0;
            let dzx = (g.ground(x + e, y).z - here.z) / e;
            let dzy = (g.ground(x, y + e).z - here.z) / e;
            let steep = (dzx * dzx + dzy * dzy).sqrt();
            if steep < 0.16 {
                continue;
            }
            for _ in 0..3 {
                let pos = Vec3::new(x + self.range(-18.0, 18.0), y + self.range(-18.0, 18.0), here.z + 6.0);
                // L'embrun file vers l'aval en s'élevant.
                let vel = Vec3::new(-dzx * 60.0 + self.range(-8.0, 8.0), -dzy * 60.0 + self.range(-8.0, 8.0), self.range(18.0, 46.0));
                spawn((pos, vel, [0.92, 0.96, 1.0, 0.30], 12.0, 50.0, self.range(1.6, 2.8)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn sound_mix_follows_place_and_weather() {
        let beach = Surroundings { sea: 1.0, river: 0.0, forest: 0.0, wind: 0.3 };
        let wood = Surroundings { sea: 0.0, river: 0.5, forest: 1.0, wind: 0.1 };
        let [surf, _, rain, river, birds, crickets] = sound_mix(beach, 0.0, 0.8);
        assert!(surf > 0.5 && rain == 0.0 && river == 0.0 && birds == 0.0 && crickets == 0.0);
        let [surf, _, _, river, birds, crickets] = sound_mix(wood, 0.0, 0.8);
        assert!(surf == 0.0 && river > 0.1 && birds > 0.2 && crickets == 0.0);
        // La nuit : grillons, plus d'oiseaux. Sous l'averse : ni l'un ni l'autre.
        let [_, _, _, _, birds, crickets] = sound_mix(wood, 0.0, -0.5);
        assert!(birds == 0.0 && crickets > 0.1);
        let [_, wind, rain, _, birds, crickets] = sound_mix(wood, 1.0, 0.8);
        assert!(rain > 0.5 && wind > 0.1 && birds == 0.0 && crickets == 0.0);
        for v in sound_mix(beach, 1.0, 0.0) {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn rain_comes_in_showers() {
        // Sur une journée : il pleut parfois, mais le plus souvent non.
        let samples: Vec<f32> = (0..8640).map(|k| rain_at(k as f32 * 10.0)).collect();
        assert!(samples.iter().all(|r| (0.0..=1.0).contains(r)));
        let wet = samples.iter().filter(|r| **r > 0.5).count() as f32 / samples.len() as f32;
        assert!(wet > 0.03 && wet < 0.35, "part du temps sous la pluie : {wet}");
        // Continu : pas de saut d'une seconde à l'autre.
        for k in 0..2000 {
            let (a, b) = (rain_at(k as f32), rain_at(k as f32 + 1.0));
            assert!((a - b).abs() < 0.12, "saut de pluie à {k} s : {a} → {b}");
        }
    }

    fn generator() -> Generator {
        let mut meta = q3_terrain::TerrainMeta::reunion_default();
        meta.width /= 8;
        meta.height /= 8;
        meta.units_per_sample *= 8.0;
        Generator::new(Arc::new(q3_terrain::synth::synthesize(meta)))
    }

    #[test]
    fn life_appears_on_land_and_surroundings_are_measured() {
        let g = generator();
        let terrain = q3_terrain::synth::synthesize({
            let mut m = q3_terrain::TerrainMeta::reunion_default();
            m.width /= 8;
            m.height /= 8;
            m.units_per_sample *= 8.0;
            m
        });
        let sea = terrain.meta.water_level;
        let scale = terrain.meta.world_scale;
        let poi = |name: &str| {
            let p = terrain.pois().iter().find(|p| p.name == name).unwrap();
            Vec3::new(p.x, p.y, terrain.height_at(p.x, p.y) + 40.0)
        };
        // En forêt, de jour : papillons et feuilles, tous au-dessus du sol.
        let cam = poi("Le Tampon");
        let mut amb = Ambience::default();
        let mut puffs = Vec::new();
        for k in 1..=300 {
            amb.update(k as f32 * 0.016, cam, 0.8, 0.0, &g, sea, scale, |p| puffs.push(p));
        }
        assert!(puffs.len() > 10, "aucune vie : {}", puffs.len());
        for (pos, _, color, s0, _, life) in &puffs {
            assert!(pos.z > sea, "particule sous la mer");
            assert!(*life > 0.5 && *s0 > 0.0 && color[3] > 0.0);
        }
        // Sous la pluie battante : plus de papillons.
        let mut amb = Ambience::default();
        let mut flies = 0;
        for k in 1..=300 {
            amb.update(k as f32 * 0.016, cam, 0.8, 1.0, &g, sea, scale, |p| flies += (p.3 < 1.8 && p.4 < 1.8) as usize);
        }
        assert_eq!(flies, 0);
        // Au large : la mer est là, pas la forêt.
        let mut amb = Ambience::default();
        amb.update(1.0, Vec3::new(143_000.0, 0.0, sea + 40.0), 0.8, 0.0, &g, sea, scale, |_| {});
        assert_eq!(amb.around().sea, 1.0);
        assert_eq!(amb.around().forest, 0.0);
    }
}
