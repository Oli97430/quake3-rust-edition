//! Maillage du terrain en **anneaux emboîtés** (geometry clipmap) pour les
//! cartes à relief procédural ([`crate::synth::Island`]).
//!
//! À l'échelle réelle l'île fait 288 000 unités de large : impossible de
//! la découper en chunks fixes à 12u (6,5 M de chunks). On ne maille donc
//! que ce qui entoure la caméra :
//!
//! * [`CLIP_LEVELS`] niveaux, chacun une grille de [`CLIP_QUADS`]² quads ;
//! * le niveau `k` a un pas de `12 × 2^k` unités : 12u sous les pieds,
//!   6 144u à l'horizon (±393 000u couverts) ;
//! * chaque niveau est **troué** là où le niveau plus fin le recouvre.
//!
//! Le tout pèse ~250 000 triangles quelle que soit la taille du monde.
//!
//! # Raccords
//!
//! L'origine d'un niveau est alignée sur [`CLIP_SNAP`] quads : le bord
//! d'un niveau tombe donc toujours sur une ligne de la grille du niveau
//! plus grossier. Sur ce bord, un sommet fin sur deux n'a pas de
//! vis-à-vis grossier ; on lui donne la moyenne de ses deux voisins, ce
//! qui le pose exactement sur l'arête grossière — aucune fissure, sans
//! jupe.

use crate::mesh::TerrainVertex;
use crate::synth::{Ground, Island};
use std::sync::Arc;

/// Quads par côté d'un niveau.
pub const CLIP_QUADS: i64 = 128;
/// Alignement de l'origine d'un niveau, en quads de ce niveau. Un niveau
/// n'est recalculé que lorsque la caméra a parcouru cette distance.
pub const CLIP_SNAP: i64 = 16;
/// Nombre de niveaux.
pub const CLIP_LEVELS: usize = 10;
/// Pas du niveau le plus fin (unités monde).
pub const CLIP_BASE_SPACING: f32 = 12.0;
/// Pas au-delà duquel on ne cuit plus les ombres du décor (trop grossier
/// pour dessiner l'ombre d'un arbre).
const SHADE_MAX_SPACING: f32 = 48.0;

/// Fournisseur d'ombres portées : pour un rectangle monde `(min, max)`,
/// renvoie des disques d'ombre `[x, y, rayon, densité]`.
pub type ShadeStamps = dyn Fn([f32; 2], [f32; 2]) -> Vec<[f32; 4]> + Send + Sync;

/// Couvert forestier `[0, 1]` en `(x, y)`, connaissant le sol à cet
/// endroit. Cuit dans le 4e canal du splat de chaque sommet : le shader
/// s'en sert pour peindre les forêts au-delà de la portée des arbres.
pub type Canopy = dyn Fn(f32, f32, &Ground) -> f32 + Send + Sync;

/// Ce que le décor apporte au maillage du terrain.
#[derive(Clone, Default)]
pub struct Overlays {
    /// Ombres portées, cuites dans les niveaux fins.
    pub stamps: Option<Arc<ShadeStamps>>,
    /// Couvert forestier, cuit dans tous les niveaux.
    pub canopy: Option<Arc<Canopy>>,
}

/// Pas de grille du niveau `level`.
pub fn spacing(level: usize) -> f32 {
    CLIP_BASE_SPACING * (1u32 << level) as f32
}

/// Origine (coin min, en indices de grille du niveau) du niveau `level`
/// pour une caméra en `(x, y)`.
pub fn level_origin(x: f32, y: f32, level: usize) -> (i64, i64) {
    let s = spacing(level) * CLIP_SNAP as f32;
    let snap = |v: f32| (v / s).round() as i64 * CLIP_SNAP - CLIP_QUADS / 2;
    (snap(x), snap(y))
}

/// Origines de tous les niveaux pour une caméra en `(x, y)`.
pub fn all_origins(x: f32, y: f32) -> [(i64, i64); CLIP_LEVELS] {
    std::array::from_fn(|k| level_origin(x, y, k))
}

/// Maillage d'un niveau, prêt pour le GPU.
pub struct ClipMesh {
    pub vertices: Vec<TerrainVertex>,
    pub indices: Vec<u32>,
}

/// Construit le niveau `level` à l'origine `origin`.
///
/// * `finer` : origine du niveau plus fin (en indices de CE niveau-là),
///   dont l'emprise est laissée vide ; `None` pour le niveau 0.
/// * `overlays` : ombres et couvert forestier apportés par le décor.
pub fn build_level(
    island: &Island,
    level: usize,
    origin: (i64, i64),
    finer: Option<(i64, i64)>,
    overlays: &Overlays,
) -> ClipMesh {
    let stamps = overlays.stamps.as_deref();
    let s = spacing(level);
    let n = CLIP_QUADS as usize + 1; // sommets par côté
    let m = n + 2; // + une couronne pour les normales
    let world = |o: i64, i: usize| (o + i as i64 - 1) as f32 * s;

    // Sol échantillonné sur la grille élargie.
    let mut ground = Vec::with_capacity(m * m);
    for j in 0..m {
        let y = world(origin.1, j);
        for i in 0..m {
            ground.push(island.ground_lod(world(origin.0, i), y, s));
        }
    }
    let z = |i: usize, j: usize| ground[(j + 1) * m + i + 1].z;

    // Ombres du décor, pour les niveaux assez fins.
    let mut shade = vec![0.0_f32; n * n];
    if let (Some(stamps), true) = (stamps, s <= SHADE_MAX_SPACING) {
        let (x0, y0) = (origin.0 as f32 * s, origin.1 as f32 * s);
        let extent = CLIP_QUADS as f32 * s;
        for [cx, cy, r, density] in stamps([x0, y0], [x0 + extent, y0 + extent]) {
            let lo = |c: f32, o: f32| (((c - r - o) / s).floor().max(0.0) as usize).min(n - 1);
            let hi = |c: f32, o: f32| (((c + r - o) / s).ceil().max(0.0) as usize).min(n - 1);
            for j in lo(cy, y0)..=hi(cy, y0) {
                let dy = y0 + j as f32 * s - cy;
                for i in lo(cx, x0)..=hi(cx, x0) {
                    let dx = x0 + i as f32 * s - cx;
                    let d = (dx * dx + dy * dy).sqrt() / r.max(1.0);
                    let v = density * (1.0 - crate::synth::smoothstep(0.62, 1.0, d));
                    let cell = &mut shade[j * n + i];
                    *cell = cell.max(v);
                }
            }
        }
    }

    let last = n - 1;
    let stitch = level + 1 < CLIP_LEVELS;
    let mut vertices = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            let g = ground[(j + 1) * m + i + 1];
            // Raccord au niveau plus grossier : sur le bord, un sommet
            // impair se pose sur l'arête qui relie ses deux voisins.
            let mut wz = g.z;
            if stitch {
                if (j == 0 || j == last) && i % 2 == 1 {
                    wz = 0.5 * (z(i - 1, j) + z(i + 1, j));
                } else if (i == 0 || i == last) && j % 2 == 1 {
                    wz = 0.5 * (z(i, j - 1) + z(i, j + 1));
                }
            }
            let at = |di: isize, dj: isize| {
                ground[((j + 1) as isize + dj) as usize * m + ((i + 1) as isize + di) as usize].z
            };
            let nx = -(at(1, 0) - at(-1, 0)) / (2.0 * s);
            let ny = -(at(0, 1) - at(0, -1)) / (2.0 * s);
            let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
            let sum = g.splat.iter().map(|v| *v as f32).sum::<f32>();
            let mut splat = if sum > 0.5 {
                g.splat.map(|v| v as f32 / sum)
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };
            let (wx, wy) = (world(origin.0, i + 1), world(origin.1, j + 1));
            if let Some(canopy) = overlays.canopy.as_deref() {
                // Le canal « urbain » est libre sur l'île procédurale.
                splat[3] = canopy(wx, wy, &g).clamp(0.0, 1.0);
            }
            vertices.push(TerrainVertex {
                pos: [wx, wy, wz],
                shade: shade[j * n + i],
                normal: [nx * inv, ny * inv, inv],
                feature: g.feature as f32 / 127.0,
                splat,
            });
        }
    }

    // Emprise du niveau plus fin, en indices locaux de ce niveau.
    let hole = finer.map(|(fx, fy)| {
        let (hx, hy) = (fx / 2 - origin.0, fy / 2 - origin.1);
        (hx, hy, hx + CLIP_QUADS / 2, hy + CLIP_QUADS / 2)
    });
    let mut indices = Vec::with_capacity((n - 1) * (n - 1) * 6);
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            if let Some((x0, y0, x1, y1)) = hole {
                let (qi, qj) = (i as i64, j as i64);
                if qi >= x0 && qi < x1 && qj >= y0 && qj < y1 {
                    continue;
                }
            }
            let tl = (j * n + i) as u32;
            let (tr, bl) = (tl + 1, tl + n as u32);
            let br = bl + 1;
            // Même sens que `Terrain::build_chunk_mesh`.
            indices.extend_from_slice(&[tl, bl, br, tl, br, tr]);
        }
    }
    ClipMesh { vertices, indices }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TerrainMeta;

    fn island() -> Island {
        Island::new(&TerrainMeta::reunion_default())
    }

    #[test]
    fn levels_are_nested_and_aligned() {
        for (x, y) in [(0.0, 0.0), (-91_234.5, 47_811.0), (130_000.0, -120_500.0)] {
            let o = all_origins(x, y);
            for k in 0..CLIP_LEVELS {
                assert_eq!(o[k].0.rem_euclid(CLIP_SNAP), 0);
                assert_eq!(o[k].1.rem_euclid(CLIP_SNAP), 0);
                // La caméra est bien à l'intérieur, loin du bord.
                let s = spacing(k);
                let (lx, ly) = (x / s - o[k].0 as f32, y / s - o[k].1 as f32);
                assert!(lx > 48.0 && lx < 80.0 && ly > 48.0 && ly < 80.0, "niveau {k} : {lx} {ly}");
            }
            for k in 1..CLIP_LEVELS {
                // Le niveau fin tient entièrement dans le niveau grossier.
                let (fx, fy) = (o[k - 1].0 / 2, o[k - 1].1 / 2);
                assert!(fx >= o[k].0 && fx + CLIP_QUADS / 2 <= o[k].0 + CLIP_QUADS);
                assert!(fy >= o[k].1 && fy + CLIP_QUADS / 2 <= o[k].1 + CLIP_QUADS);
            }
        }
    }

    #[test]
    fn hole_removes_exactly_the_finer_footprint() {
        let isl = island();
        let o = all_origins(-40_000.0, 20_000.0);
        let full = build_level(&isl, 0, o[0], None, &Overlays::default());
        assert_eq!(full.indices.len(), (CLIP_QUADS * CLIP_QUADS * 6) as usize);
        let ring = build_level(&isl, 1, o[1], Some(o[0]), &Overlays::default());
        let quads = CLIP_QUADS * CLIP_QUADS - (CLIP_QUADS / 2) * (CLIP_QUADS / 2);
        assert_eq!(ring.indices.len(), (quads * 6) as usize);
    }

    #[test]
    fn fine_border_lies_on_coarse_edges() {
        // Zone accidentée (rempart de Mafate) : le bord du niveau 0 doit
        // coïncider avec le niveau 1 — pas de fissure.
        let isl = island();
        let o = all_origins(-47_350.0, 19_590.0);
        let fine = build_level(&isl, 0, o[0], None, &Overlays::default());
        let n = CLIP_QUADS as usize + 1;
        for i in 0..n {
            let v = fine.vertices[i]; // bord j = 0
            if i % 2 == 0 {
                // Sommet partagé : exactement le relief.
                assert!((v.pos[2] - isl.height(v.pos[0], v.pos[1])).abs() < 1e-3);
            } else {
                let (a, b) = (fine.vertices[i - 1], fine.vertices[i + 1]);
                assert!((v.pos[2] - 0.5 * (a.pos[2] + b.pos[2])).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn stamps_shade_only_fine_levels() {
        let isl = island();
        let o = all_origins(-40_000.0, 20_000.0);
        let stamps: Arc<ShadeStamps> = Arc::new(|min: [f32; 2], max: [f32; 2]| {
            vec![[(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, 100.0, 0.8]]
        });
        let canopy: Arc<Canopy> = Arc::new(|_, _, g: &Ground| if g.z > 500.0 { 0.75 } else { 0.0 });
        let ov = Overlays { stamps: Some(stamps), canopy: Some(canopy) };
        let fine = build_level(&isl, 0, o[0], None, &ov);
        let peak = fine.vertices.iter().map(|v| v.shade).fold(0.0, f32::max);
        assert!((peak - 0.8).abs() < 1e-3, "ombre max {peak}");
        let coarse = build_level(&isl, 4, o[4], Some(o[3]), &ov);
        assert!(coarse.vertices.iter().all(|v| v.shade == 0.0));
        // Le couvert forestier, lui, est cuit à tous les niveaux.
        for mesh in [&fine, &coarse] {
            assert!(mesh.vertices.iter().all(|v| v.splat[3] == if v.pos[2] > 500.0 { 0.75 } else { 0.0 }));
        }
        assert!(coarse.vertices.iter().any(|v| v.splat[3] > 0.0));
    }
}
