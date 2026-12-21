//! Lightgrid — éclairage volumique des entités (lump 15).
//!
//! `q3map` échantillonne la lumière de la map sur une grille 3D régulière
//! (64×64×128 unités par défaut, clé `gridsize` du worldspawn). Chaque
//! cellule stocke une couleur ambiante, une couleur dirigée et la
//! direction de la lumière dominante. C'est ce qui permet à un modèle de
//! joueur d'être sombre dans un couloir et éclairé de côté près d'une
//! torche — cf. `R_SetupEntityLightingGrid` (tr_light.c).

use crate::Bsp;

/// Éclairage interpolé en un point. Couleurs linéaires 0..1 (octets / 255,
/// sans facteur overbright — au moteur de l'appliquer).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightSample {
    pub ambient: [f32; 3],
    pub directed: [f32; 3],
    /// Direction normalisée VERS la lumière.
    pub dir: [f32; 3],
}

/// Grille d'éclairage prête à être échantillonnée.
#[derive(Debug, Clone)]
pub struct LightGrid {
    origin: [f32; 3],
    cell: [f32; 3],
    bounds: [usize; 3],
    data: Vec<u8>,
}

impl LightGrid {
    /// Extrait la grille d'un BSP. `None` si la map n'en contient pas
    /// (compilée sans `-light`) ou si le lump est incohérent.
    pub fn from_bsp(bsp: &Bsp) -> Option<Self> {
        let world = bsp.models.first()?;
        let mut cell = [64.0_f32, 64.0, 128.0];
        if let Some(ws) = bsp.parse_entities().first() {
            if let Some(gs) = ws.get("gridsize") {
                let v: Vec<f32> = gs.split_whitespace().filter_map(|t| t.parse().ok()).collect();
                if v.len() == 3 && v.iter().all(|c| *c >= 1.0) {
                    cell = [v[0], v[1], v[2]];
                }
            }
        }
        Self::new(world.mins, world.maxs, cell, bsp.lightgrid_bytes.clone())
    }

    /// Construit la grille depuis les bornes du modèle 0 et les samples
    /// bruts (8 octets par cellule).
    pub fn new(mins: [f32; 3], maxs: [f32; 3], cell: [f32; 3], data: Vec<u8>) -> Option<Self> {
        let mut origin = [0.0; 3];
        let mut bounds = [0usize; 3];
        for i in 0..3 {
            origin[i] = cell[i] * (mins[i] / cell[i]).ceil();
            let max = cell[i] * (maxs[i] / cell[i]).floor();
            let n = ((max - origin[i]) / cell[i]) + 1.0;
            if !n.is_finite() || n < 1.0 {
                return None;
            }
            bounds[i] = n as usize;
        }
        let count = bounds[0].checked_mul(bounds[1])?.checked_mul(bounds[2])?;
        if count == 0 || data.len() < count.checked_mul(8)? {
            return None;
        }
        Some(Self { origin, cell, bounds, data })
    }

    /// Éclairage interpolé (trilinéaire) en `pos`. Les cellules noires —
    /// noyées dans un mur — sont ignorées, comme dans Q3. `None` si
    /// aucune des 8 cellules voisines n'est éclairée.
    pub fn sample(&self, pos: [f32; 3]) -> Option<LightSample> {
        let mut base = [0usize; 3];
        let mut frac = [0.0_f32; 3];
        for i in 0..3 {
            let v = ((pos[i] - self.origin[i]) / self.cell[i]).max(0.0);
            let max_idx = self.bounds[i] - 1;
            let b = (v.floor() as usize).min(max_idx);
            base[i] = b;
            frac[i] = if b >= max_idx { 0.0 } else { v - b as f32 };
        }

        let mut ambient = [0.0_f32; 3];
        let mut directed = [0.0_f32; 3];
        let mut dir = [0.0_f32; 3];
        let mut total = 0.0_f32;
        for corner in 0..8usize {
            let mut weight = 1.0_f32;
            let mut idx = [0usize; 3];
            for i in 0..3 {
                if corner & (1 << i) != 0 {
                    weight *= frac[i];
                    idx[i] = (base[i] + 1).min(self.bounds[i] - 1);
                } else {
                    weight *= 1.0 - frac[i];
                    idx[i] = base[i];
                }
            }
            if weight <= 0.0 {
                continue;
            }
            let off = (idx[0] + idx[1] * self.bounds[0] + idx[2] * self.bounds[0] * self.bounds[1]) * 8;
            let s = &self.data[off..off + 8];
            if s[0] == 0 && s[1] == 0 && s[2] == 0 {
                continue; // dans un mur
            }
            total += weight;
            for c in 0..3 {
                ambient[c] += weight * s[c] as f32 / 255.0;
                directed[c] += weight * s[3 + c] as f32 / 255.0;
            }
            // Direction encodée en longitude (octet 6) / latitude (octet 7).
            let lng = s[6] as f32 * std::f32::consts::TAU / 256.0;
            let lat = s[7] as f32 * std::f32::consts::TAU / 256.0;
            let n = [lat.cos() * lng.sin(), lat.sin() * lng.sin(), lng.cos()];
            for c in 0..3 {
                dir[c] += weight * n[c];
            }
        }
        if total <= 0.0 {
            return None;
        }
        for c in 0..3 {
            ambient[c] /= total;
            directed[c] /= total;
        }
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let dir = if len > 1e-4 {
            [dir[0] / len, dir[1] / len, dir[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };
        Some(LightSample { ambient, directed, dir })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Grille 2×1×1 : cellule 0 rouge éclairée d'en haut, cellule 1 bleue.
    fn two_cells() -> LightGrid {
        let mut data = vec![0u8; 16];
        data[0..8].copy_from_slice(&[255, 0, 0, 100, 100, 100, 0, 0]);
        data[8..16].copy_from_slice(&[0, 0, 255, 50, 50, 50, 0, 0]);
        LightGrid::new([0.0, 0.0, 0.0], [64.0, 0.0, 0.0], [64.0, 64.0, 128.0], data).unwrap()
    }

    #[test]
    fn exact_cell_is_returned() {
        let g = two_cells();
        let s = g.sample([0.0, 0.0, 0.0]).unwrap();
        assert!((s.ambient[0] - 1.0).abs() < 1e-5 && s.ambient[2] == 0.0);
        // lng = 0 → direction +Z.
        assert!((s.dir[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn midpoint_is_interpolated() {
        let g = two_cells();
        let s = g.sample([32.0, 0.0, 0.0]).unwrap();
        assert!((s.ambient[0] - 0.5).abs() < 1e-5);
        assert!((s.ambient[2] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn out_of_bounds_is_clamped() {
        let g = two_cells();
        let s = g.sample([9999.0, -500.0, 300.0]).unwrap();
        assert!((s.ambient[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn black_cells_are_skipped() {
        let mut data = vec![0u8; 16];
        data[8..16].copy_from_slice(&[0, 200, 0, 0, 0, 0, 0, 0]);
        let g = LightGrid::new([0.0; 3], [64.0, 0.0, 0.0], [64.0, 64.0, 128.0], data).unwrap();
        // À 25 % du chemin, seule la cellule verte compte → pas assombri.
        let s = g.sample([16.0, 0.0, 0.0]).unwrap();
        assert!((s.ambient[1] - 200.0 / 255.0).abs() < 1e-5);
        // Pile sur la cellule noire : aucune voisine éclairée pondérée.
        assert!(g.sample([0.0, 0.0, 0.0]).is_none());
    }

    #[test]
    fn truncated_lump_is_rejected() {
        assert!(LightGrid::new([0.0; 3], [640.0; 3], [64.0, 64.0, 128.0], vec![0; 8]).is_none());
    }
}
