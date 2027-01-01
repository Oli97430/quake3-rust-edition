//! Habillage de la carte Réunion : meshes procéduraux (aucun asset
//! disque) + règles de dissémination par biome.
//!
//! Tout est généré une fois au chargement puis confié à
//! [`q3_renderer::scenery::SceneryGpu`], qui affiche l'ensemble en
//! instancing GPU sans coût CPU par instance. Les meshes sont
//! volontairement très légers (≤ ~330 triangles, versions lointaines
//! ≤ ~50) : c'est la densité et la variété (échelle, teinte, rotation)
//! qui font le décor, pas le détail de chaque objet.
//!
//! Répartition (altitudes relatives au niveau de la mer) :
//!
//! | zone                         | décor                                   |
//! |------------------------------|-----------------------------------------|
//! | plages de sable              | cocotiers, filaos                       |
//! | plaines basses               | champs de canne, flamboyants, cases     |
//! | pentes boisées               | forêt de feuillus, herbes, buissons     |
//! | forêt d'altitude             | fougères arborescentes (fanjans)        |
//! | landes des hauts, remparts   | buissons, blocs de basalte              |
//! | coulées de la Fournaise      | blocs de lave, quasi aucune végétation  |
//! | villes (POI)                 | rues, bâtiments ([`crate::buildings`])  |

use q3_math::Vec3;
use q3_renderer::scenery::{SceneryInstance, SceneryKind, SceneryMesh, SceneryVertex};
use q3_terrain::poi::PoiKind;
use q3_terrain::synth::{fbm, hash, smoothstep, Ground};
use q3_terrain::town::{Build, Lot, LOT};
use q3_terrain::Terrain;
use std::sync::{mpsc, Arc};

// Index des types dans `Scenery::kinds` (ordre de `build_kinds`).
const K_GRASS: u16 = 0;
const K_CANE: u16 = 1;
const K_BUSH: u16 = 2;
const K_ROCK: u16 = 3;
const K_FERN: u16 = 4;
const K_PALM: u16 = 5;
const K_FILAO: u16 = 6;
const K_TREE: u16 = 7;
const K_FLAMBOYANT: u16 = 8;
const K_TALL: u16 = 9;
const K_TAMARIN: u16 = 10;
const K_MANGO: u16 = 11;
const K_FLOWER_GOLD: u16 = 12;
const K_FLOWER_PINK: u16 = 13;
const K_UNDERFERN: u16 = 14;
const K_BAMBOO: u16 = 15;
const K_VACOA: u16 = 16;
pub const K_LAMP: u16 = 17;
/// Premier des bâtiments, rangés dans l'ordre de [`Build::ALL`].
const K_BUILD: u16 = 18;
/// Boutique : ses lumières s'allument la nuit (cf. `lamps`).
pub const K_SHOP: u16 = K_BUILD + Build::Shop as u16;

/// Au-delà, un bâtiment passe à sa version simplifiée.
const BUILD_DETAIL: f32 = 2_800.0;

/// Décalage horizontal d'une ombre par unité de hauteur : opposé au
/// soleil du shader terrain (`sun_dir = (-0.4, -0.3, 0.86)`).
const SHADOW_SLANT: (f32, f32) = (0.4 / 0.86, 0.3 / 0.86);

/// Obstacle cylindrique vertical (tronc, case, gros rocher).
#[derive(Debug, Clone, Copy)]
pub struct Collider {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    /// Altitude du sommet : au-dessus, on passe.
    pub top: f32,
}

/// Mur, plancher ou toit d'un bâtiment, dans l'axe des rues donc de la grille.
#[derive(Debug, Clone, Copy)]
pub struct SolidBox {
    pub min: Vec3,
    pub max: Vec3,
}

// ─── Construction de meshes ────────────────────────────────────────────

type Rgb = [f32; 3];

fn mix_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Aléa déterministe `[0, 1[` pour les meshes (suite indexée).
fn rnd(seed: u32, i: u32) -> f32 {
    hash(i as i32, (i >> 3) as i32 ^ 0x51, seed)
}

/// Matière d'un sommet, portée par l'alpha de sa couleur et lue par
/// `scenery.wgsl` : brin ou palme (défaut), masse de feuillage, écorce,
/// roche.
const MAT_BLADE: u8 = 255;
/// Palme ou fronde : le shader y découpe des folioles.
const MAT_FROND: u8 = 230;
/// Touffe de feuilles : carré que le shader découpe en bouquet.
const MAT_TUFT: u8 = 215;
const MAT_CANOPY: u8 = 200;
const MAT_BARK: u8 = 150;
const MAT_ROCK: u8 = 100;

struct MeshBuilder {
    mesh: SceneryMesh,
    mat: u8,
}

impl Default for MeshBuilder {
    fn default() -> Self {
        Self { mesh: SceneryMesh::default(), mat: MAT_BLADE }
    }
}

impl MeshBuilder {
    fn vert(&mut self, p: Vec3, n: Vec3, c: Rgb, sway: f32) -> u32 {
        let n = n.normalize_or_zero();
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
        self.mesh.vertices.push(SceneryVertex {
            pos: [p.x, p.y, p.z],
            sway,
            normal: [n.x, n.y, n.z],
            color: [q(c[0]), q(c[1]), q(c[2]), self.mat],
        });
        (self.mesh.vertices.len() - 1) as u32
    }

    /// Triangle à normale de face (ombrage plat).
    fn tri(&mut self, p: [Vec3; 3], c: [Rgb; 3], sway: [f32; 3]) {
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        let base = self.mesh.vertices.len() as u32;
        for k in 0..3 {
            self.vert(p[k], n, c[k], sway[k]);
        }
        self.mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    /// Tube le long de `rings` = `(centre, rayon, couleur, vent)`,
    /// sections horizontales à `sides` côtés, normales lissées.
    fn tube(&mut self, rings: &[(Vec3, f32, Rgb, f32)], sides: u32) {
        let base = self.mesh.vertices.len() as u32;
        let before = std::mem::replace(&mut self.mat, MAT_BARK);
        for &(center, radius, color, sway) in rings {
            for s in 0..sides {
                let a = s as f32 / sides as f32 * std::f32::consts::TAU;
                let dir = Vec3::new(a.cos(), a.sin(), 0.0);
                // Léger ombrage d'un côté : donne du volume sans lumière.
                let shade = 0.82 + 0.18 * a.cos();
                self.vert(center + dir * radius, dir, color.map(|v| v * shade), sway);
            }
        }
        for r in 0..rings.len() as u32 - 1 {
            for s in 0..sides {
                let a = base + r * sides + s;
                let b = base + r * sides + (s + 1) % sides;
                let (c, d) = (a + sides, b + sides);
                self.mesh.indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        self.mat = before;
    }

    /// Cône ouvert (houppier de filao) : `sides` triangles plats.
    #[allow(clippy::too_many_arguments)]
    fn cone(&mut self, base_z: f32, top_z: f32, radius: f32, sides: u32, lo: Rgb, hi: Rgb, sway: f32) {
        let tip = Vec3::new(0.0, 0.0, top_z);
        let before = std::mem::replace(&mut self.mat, MAT_CANOPY);
        for s in 0..sides {
            let a0 = s as f32 / sides as f32 * std::f32::consts::TAU;
            let a1 = (s + 1) as f32 / sides as f32 * std::f32::consts::TAU;
            let p0 = Vec3::new(a0.cos() * radius, a0.sin() * radius, base_z);
            let p1 = Vec3::new(a1.cos() * radius, a1.sin() * radius, base_z);
            let shade = 0.8 + 0.2 * ((a0 + a1) * 0.5).cos();
            let lo_s = lo.map(|v| v * shade);
            self.tri([p0, p1, tip], [lo_s, lo_s, hi], [sway * 0.4, sway * 0.4, sway]);
        }
        self.mat = before;
    }

    /// Masse arrondie (icosphère déformée) : houppier, buisson, rocher.
    ///
    /// * `level` : 0 = 20 faces, 1 = 80 faces.
    /// * `jitter` : amplitude de la déformation radiale.
    /// * `flat` : ombrage plat (rocher) plutôt que lissé (feuillage).
    #[allow(clippy::too_many_arguments)]
    fn blob(
        &mut self,
        center: Vec3,
        radii: Vec3,
        level: u32,
        jitter: f32,
        seed: u32,
        lo: Rgb,
        hi: Rgb,
        sway: f32,
        flat: bool,
    ) {
        let (dirs, faces) = icosphere(level);
        let points: Vec<(Vec3, Vec3, Rgb, f32)> = dirs
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let k = 1.0 + (rnd(seed, i as u32) - 0.5) * 2.0 * jitter;
                let p = center + *d * radii * k;
                // Normale tirée vers le haut : feuillage éclairé plus doux.
                let n = (*d / radii.max(Vec3::splat(1e-3))).normalize_or_zero() + Vec3::Z * 0.3;
                let h = d.z * 0.5 + 0.5;
                let tone = 0.9 + 0.2 * rnd(seed ^ 0x9E37, i as u32);
                (p, n, mix_rgb(lo, hi, h).map(|v| v * tone), sway * (0.4 + 0.6 * h))
            })
            .collect();
        // Roche : normales lissées, sans le biais vers le haut du
        // feuillage — le grain et les arêtes viennent du shader.
        let before = std::mem::replace(&mut self.mat, if flat { MAT_ROCK } else { MAT_CANOPY });
        let base = self.mesh.vertices.len() as u32;
        for (i, (p, n, c, s)) in points.iter().enumerate() {
            let n = if flat { (dirs[i] / radii.max(Vec3::splat(1e-3))).normalize_or_zero() } else { *n };
            self.vert(*p, n, *c, *s);
        }
        for f in &faces {
            self.mesh.indices.extend_from_slice(&[base + f[0], base + f[1], base + f[2]]);
        }
        self.mat = before;
    }

    /// Houppier en **bouquets** : un cœur sombre (boule réduite, qui bouche
    /// la vue à travers l'arbre) entouré de `tufts` touffes de feuilles.
    ///
    /// Une touffe est un simple carré, orienté au hasard pour que la
    /// silhouette soit faite de feuilles et non d'une sphère. Sa normale
    /// ne suit pas le carré : elle porte l'éclairage de la **masse**
    /// (vers l'extérieur du houppier), écartée vers chaque coin. Le shader
    /// en tire deux choses : un modelé bombé, et — par la seule longueur
    /// de la normale interpolée — la distance au centre de la touffe, qui
    /// sert à la découper en rond déchiqueté sans coordonnées de texture.
    #[allow(clippy::too_many_arguments)]
    fn crown(&mut self, center: Vec3, radii: Vec3, tufts: u32, seed: u32, lo: Rgb, hi: Rgb, sway: f32) {
        let dark = lo.map(|v| v * 0.55);
        self.blob(center, radii * 0.70, 0, 0.12, seed, dark, mix_rgb(lo, hi, 0.25), sway * 0.6, false);
        let before = std::mem::replace(&mut self.mat, MAT_TUFT);
        let size = 0.42 * (radii.x + radii.y) * 0.5;
        for i in 0..tufts {
            let r = |k: u32| rnd(seed ^ 0x51ED, i * 8 + k);
            // Spirale de Fibonacci, du dessous du houppier (z = -0,45) au sommet.
            let z = -0.45 + 1.45 * (i as f32 + 0.5) / tufts as f32;
            let ang = i as f32 * 2.399_963 + r(0) * 0.9;
            let ring = (1.0 - z * z).max(0.0).sqrt();
            let d = Vec3::new(ring * ang.cos(), ring * ang.sin(), z);
            let pos = center + d * radii * (0.86 + 0.22 * r(1));
            // Plan du carré : entre « face à l'extérieur » et le hasard.
            let wild = Vec3::new(r(2) - 0.5, r(3) - 0.5, r(4) - 0.5) * 1.9;
            let g = (d + wild).normalize_or(Vec3::Z);
            let t = g.cross(if g.z.abs() < 0.9 { Vec3::Z } else { Vec3::X }).normalize_or(Vec3::X);
            let bt = g.cross(t);
            // Repère d'éclairage : celui de la masse, tiré vers le haut.
            let l = ((d / radii.max(Vec3::splat(1e-3))).normalize_or(Vec3::Z) + Vec3::Z * 0.3).normalize_or(Vec3::Z);
            let lt = l.cross(if l.z.abs() < 0.9 { Vec3::Z } else { Vec3::X }).normalize_or(Vec3::X);
            let lb = l.cross(lt);
            let h = d.z * 0.5 + 0.5;
            let tone = 0.85 + 0.30 * r(5);
            let color = mix_rgb(lo, hi, h).map(|v| v * tone);
            let half = size * (0.80 + 0.45 * r(6));
            let first = self.mesh.vertices.len() as u32;
            for (u, v) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                self.vert(
                    pos + (t * u + bt * v) * half,
                    l + (lt * u + lb * v) * 0.5,
                    color,
                    sway * (0.5 + 0.6 * h) + 0.6,
                );
            }
            self.mesh.indices.extend_from_slice(&[first, first + 1, first + 2, first, first + 2, first + 3]);
        }
        self.mat = before;
    }

    /// Palme / fronde : ruban en V qui part de `base` vers `dir`, monte
    /// de `rise` puis retombe de `droop` (fractions de `length`).
    #[allow(clippy::too_many_arguments)]
    fn frond(
        &mut self,
        base: Vec3,
        dir: Vec3,
        length: f32,
        rise: f32,
        droop: f32,
        width: f32,
        segs: u32,
        lo: Rgb,
        hi: Rgb,
        sway: f32,
    ) {
        let side = Vec3::new(-dir.y, dir.x, 0.0);
        let first = self.mesh.vertices.len() as u32;
        // Folioles sur les grandes palmes seulement : une feuille étroite
        // (bambou, vacoa) serait réduite à sa nervure.
        let before = std::mem::replace(&mut self.mat, if width >= 12.0 { MAT_FROND } else { MAT_BLADE });
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            let spine = base + dir * (length * t) + Vec3::Z * (length * (rise * t - droop * t * t));
            // Large au milieu, pointue au bout.
            let w = width * (std::f32::consts::PI * (0.12 + 0.88 * t)).sin().max(0.04);
            let sag = Vec3::Z * (w * 0.45);
            let col = mix_rgb(lo, hi, t);
            let sw = sway * t * t;
            self.vert(spine - side * w - sag, Vec3::Z - side * 0.6, col.map(|v| v * 0.85), sw);
            self.vert(spine, Vec3::Z, col, sw);
            self.vert(spine + side * w - sag, Vec3::Z + side * 0.6, col.map(|v| v * 0.85), sw);
        }
        for k in 0..segs {
            let a = first + k * 3;
            let b = a + 3;
            self.mesh.indices.extend_from_slice(&[
                a, a + 1, b + 1, a, b + 1, b, // moitié gauche
                a + 1, a + 2, b + 2, a + 1, b + 2, b + 1, // moitié droite
            ]);
        }
        self.mat = before;
    }

    fn finish(self) -> SceneryMesh {
        self.mesh
    }
}

/// Icosphère unité : directions des sommets + faces.
fn icosphere(level: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let t = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let mut verts: Vec<Vec3> = [
        (-1.0, t, 0.0), (1.0, t, 0.0), (-1.0, -t, 0.0), (1.0, -t, 0.0),
        (0.0, -1.0, t), (0.0, 1.0, t), (0.0, -1.0, -t), (0.0, 1.0, -t),
        (t, 0.0, -1.0), (t, 0.0, 1.0), (-t, 0.0, -1.0), (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
    .collect();
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for _ in 0..level {
        let mut cache: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
        let mut mid = |a: u32, b: u32, verts: &mut Vec<Vec3>| {
            *cache.entry((a.min(b), a.max(b))).or_insert_with(|| {
                verts.push(((verts[a as usize] + verts[b as usize]) * 0.5).normalize());
                (verts.len() - 1) as u32
            })
        };
        let mut next = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let (ab, bc, ca) = (mid(a, b, &mut verts), mid(b, c, &mut verts), mid(c, a, &mut verts));
            next.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }
    (verts, faces)
}

// ─── Les meshes du décor ───────────────────────────────────────────────

const LEAF_DARK: Rgb = [0.05, 0.17, 0.05];
const LEAF_LIGHT: Rgb = [0.31, 0.46, 0.17];
const BARK: Rgb = [0.34, 0.26, 0.18];

/// Touffe d'herbe : brins triangulaires en éventail.
fn mesh_tuft(blades: u32, height: f32, spread: f32, width: f32, lo: Rgb, hi: Rgb, seed: u32) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    for k in 0..blades {
        let a = (k as f32 + rnd(seed, k)) / blades as f32 * std::f32::consts::TAU;
        let out = Vec3::new(a.cos(), a.sin(), 0.0);
        let side = Vec3::new(-out.y, out.x, 0.0);
        let root = out * (spread * rnd(seed + 1, k));
        let h = height * (0.65 + 0.5 * rnd(seed + 2, k));
        let lean = out * (h * (0.25 + 0.35 * rnd(seed + 3, k)));
        let mid = root + lean * 0.4 + Vec3::Z * (h * 0.55);
        let tip = root + lean + Vec3::Z * h;
        let cm = mix_rgb(lo, hi, 0.55);
        let sw = h * 0.10;
        b.tri(
            [root - side * width, root + side * width, mid + side * (width * 0.7)],
            [lo, lo, cm],
            [0.0, 0.0, sw * 0.4],
        );
        b.tri(
            [root - side * width, mid + side * (width * 0.7), mid - side * (width * 0.7)],
            [lo, cm, cm],
            [0.0, sw * 0.4, sw * 0.4],
        );
        b.tri(
            [mid - side * (width * 0.7), mid + side * (width * 0.7), tip],
            [cm, cm, hi],
            [sw * 0.4, sw * 0.4, sw],
        );
    }
    b.finish()
}

fn mesh_bush(level: u32) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    b.blob(Vec3::new(0.0, 0.0, 16.0), Vec3::new(30.0, 28.0, 22.0), level, 0.22, 11, LEAF_DARK, [0.26, 0.48, 0.16], 1.2, false);
    if level > 0 {
        b.blob(Vec3::new(17.0, 9.0, 12.0), Vec3::new(18.0, 17.0, 15.0), 0, 0.2, 12, LEAF_DARK, [0.30, 0.52, 0.18], 1.0, false);
    }
    b.finish()
}

fn mesh_rock(level: u32) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    b.blob(Vec3::new(0.0, 0.0, 9.0), Vec3::new(24.0, 19.0, 15.0), level, 0.26, 21, [0.10, 0.09, 0.09], [0.36, 0.33, 0.31], 0.0, true);
    b.finish()
}

/// Cocotier (`fronds` palmes) ou fanjan — même gabarit, proportions
/// différentes.
#[allow(clippy::too_many_arguments)]
fn mesh_palm(
    height: f32,
    lean: f32,
    trunk_r: f32,
    trunk_rings: u32,
    trunk_sides: u32,
    fronds: u32,
    frond_len: f32,
    frond_segs: u32,
    trunk_col: Rgb,
    seed: u32,
) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    let rings: Vec<(Vec3, f32, Rgb, f32)> = (0..=trunk_rings)
        .map(|k| {
            let t = k as f32 / trunk_rings as f32;
            // Tronc courbé : penche puis se redresse.
            let c = Vec3::new(lean * t * t, lean * 0.3 * t, height * t);
            let stripe = if k % 2 == 0 { 1.0 } else { 0.82 };
            (c, trunk_r * (1.0 - 0.38 * t), trunk_col.map(|v| v * stripe), 2.2 * t * t)
        })
        .collect();
    let top = rings[rings.len() - 1].0;
    b.tube(&rings, trunk_sides);
    for k in 0..fronds {
        let a = (k as f32 + 0.5 * rnd(seed, k)) / fronds as f32 * std::f32::consts::TAU;
        let dir = Vec3::new(a.cos(), a.sin(), 0.0);
        // Une palme sur deux est dressée, l'autre retombante.
        let (rise, droop) = if k % 2 == 0 { (0.55, 0.75) } else { (0.20, 0.85) };
        let len = frond_len * (0.85 + 0.3 * rnd(seed + 7, k));
        b.frond(top, dir, len, rise, droop, len * 0.16, frond_segs, [0.10, 0.34, 0.08], [0.40, 0.62, 0.16], 4.0);
    }
    b.finish()
}

fn mesh_filao() -> SceneryMesh {
    let mut b = MeshBuilder::default();
    let trunk = [
        (Vec3::ZERO, 7.0, BARK, 0.0),
        (Vec3::new(2.0, 0.0, 120.0), 4.0, BARK, 1.5),
    ];
    b.tube(&trunk, 4);
    let (lo, hi) = ([0.10, 0.22, 0.12], [0.30, 0.44, 0.24]);
    b.cone(60.0, 150.0, 52.0, 6, lo, hi, 2.5);
    b.cone(110.0, 200.0, 40.0, 6, lo, hi, 3.5);
    b.cone(165.0, 250.0, 26.0, 5, lo, hi, 5.0);
    b.finish()
}

/// Feuillu à houppier étalé. `detail = false` → version lointaine.
fn mesh_tree(canopy_lo: Rgb, canopy_hi: Rgb, detail: bool) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    if !detail {
        b.tube(&[(Vec3::ZERO, 9.0, BARK, 0.0), (Vec3::new(0.0, 0.0, 120.0), 6.0, BARK, 0.0)], 3);
        // Deux masses décalées : même silhouette que la version détaillée.
        b.blob(Vec3::new(30.0, 15.0, 160.0), Vec3::new(88.0, 80.0, 50.0), 0, 0.14, 31, canopy_lo, canopy_hi, 2.0, false);
        b.blob(Vec3::new(-35.0, -15.0, 178.0), Vec3::new(78.0, 74.0, 50.0), 0, 0.14, 32, canopy_lo, canopy_hi, 2.0, false);
        return b.finish();
    }
    let trunk = [
        (Vec3::ZERO, 10.0, BARK, 0.0),
        (Vec3::new(3.0, 1.0, 45.0), 7.5, BARK, 0.3),
        (Vec3::new(-2.0, 3.0, 95.0), 6.5, BARK, 0.8),
        (Vec3::new(0.0, 0.0, 130.0), 5.0, BARK, 1.2),
    ];
    b.tube(&trunk, 6);
    // Trois charpentières vers les masses de feuillage.
    let crowns = [
        (Vec3::new(55.0, 10.0, 160.0), Vec3::new(72.0, 66.0, 44.0), 24),
        (Vec3::new(-45.0, 40.0, 170.0), Vec3::new(68.0, 62.0, 42.0), 22),
        (Vec3::new(-20.0, -55.0, 150.0), Vec3::new(60.0, 58.0, 38.0), 18),
        (Vec3::new(5.0, 5.0, 200.0), Vec3::new(58.0, 56.0, 36.0), 18),
    ];
    for (i, (c, radii, tufts)) in crowns.iter().enumerate() {
        if i < 3 {
            let limb = [
                (Vec3::new(0.0, 0.0, 100.0), 4.5, BARK, 0.8),
                (*c - Vec3::Z * 12.0, 2.5, BARK, 1.6),
            ];
            b.tube(&limb, 4);
        }
        b.crown(*c, *radii, *tufts, 40 + i as u32, canopy_lo, canopy_hi, 2.4);
    }
    b.finish()
}

/// Grand bois de forêt : fût droit et élancé, houppier étroit perché.
fn mesh_tall_tree(detail: bool) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    let (lo, hi) = ([0.04, 0.14, 0.07], [0.24, 0.42, 0.18]);
    let bark = [0.40, 0.34, 0.27];
    if !detail {
        b.tube(&[(Vec3::ZERO, 8.0, bark, 0.0), (Vec3::new(0.0, 0.0, 190.0), 5.0, bark, 0.0)], 3);
        b.blob(Vec3::new(0.0, 0.0, 218.0), Vec3::new(50.0, 48.0, 62.0), 0, 0.14, 71, lo, hi, 2.5, false);
        return b.finish();
    }
    let trunk = [
        (Vec3::ZERO, 9.0, bark, 0.0),
        (Vec3::new(2.0, -1.0, 100.0), 6.5, bark, 0.6),
        (Vec3::new(-1.0, 2.0, 205.0), 4.0, bark, 1.6),
    ];
    b.tube(&trunk, 5);
    b.crown(Vec3::new(6.0, 4.0, 205.0), Vec3::new(50.0, 47.0, 40.0), 26, 72, lo, hi, 2.6);
    b.crown(Vec3::new(-8.0, -6.0, 252.0), Vec3::new(38.0, 36.0, 32.0), 18, 73, lo, hi, 3.2);
    b.crown(Vec3::new(30.0, -22.0, 168.0), Vec3::new(34.0, 32.0, 24.0), 14, 74, lo, hi, 2.0);
    b.finish()
}

/// Tamarin des Hauts : tronc couché et tordu, feuillage en plateaux.
fn mesh_tamarin(detail: bool) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    let (lo, hi) = ([0.08, 0.17, 0.08], [0.40, 0.47, 0.20]);
    let bark = [0.30, 0.27, 0.24];
    if !detail {
        b.tube(&[(Vec3::ZERO, 8.0, bark, 0.0), (Vec3::new(24.0, -14.0, 100.0), 5.0, bark, 0.0)], 3);
        b.blob(Vec3::new(20.0, -20.0, 128.0), Vec3::new(104.0, 92.0, 24.0), 0, 0.14, 81, lo, hi, 2.0, false);
        return b.finish();
    }
    let trunk = [
        (Vec3::ZERO, 9.5, bark, 0.0),
        (Vec3::new(16.0, 5.0, 34.0), 8.0, bark, 0.3),
        (Vec3::new(32.0, -8.0, 66.0), 6.5, bark, 0.7),
        (Vec3::new(22.0, -20.0, 100.0), 5.0, bark, 1.1),
    ];
    b.tube(&trunk, 5);
    let plates = [
        (Vec3::new(66.0, -24.0, 126.0), Vec3::new(74.0, 62.0, 17.0), 24),
        (Vec3::new(-34.0, -58.0, 138.0), Vec3::new(64.0, 56.0, 15.0), 20),
        (Vec3::new(4.0, 44.0, 116.0), Vec3::new(60.0, 52.0, 14.0), 18),
        (Vec3::new(18.0, -16.0, 156.0), Vec3::new(50.0, 46.0, 13.0), 16),
    ];
    for (i, (c, radii, tufts)) in plates.iter().enumerate() {
        if i < 3 {
            let limb = [
                (Vec3::new(30.0, -10.0, 72.0), 4.0, bark, 0.7),
                (*c - Vec3::Z * 6.0, 2.2, bark, 1.4),
            ];
            b.tube(&limb, 4);
        }
        b.crown(*c, *radii, *tufts, 82 + i as u32, lo, hi, 2.2);
    }
    b.finish()
}

/// Manguier / letchi des jardins : tronc court et trapu, dôme dense.
fn mesh_mango(detail: bool) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    let (lo, hi) = ([0.03, 0.11, 0.04], [0.19, 0.36, 0.12]);
    if !detail {
        b.tube(&[(Vec3::ZERO, 13.0, BARK, 0.0), (Vec3::new(0.0, 0.0, 70.0), 10.0, BARK, 0.0)], 3);
        b.blob(Vec3::new(0.0, 0.0, 122.0), Vec3::new(108.0, 102.0, 72.0), 0, 0.12, 91, lo, hi, 1.6, false);
        return b.finish();
    }
    let trunk = [
        (Vec3::ZERO, 14.0, BARK, 0.0),
        (Vec3::new(2.0, 1.0, 40.0), 11.0, BARK, 0.2),
        (Vec3::new(0.0, 0.0, 78.0), 9.0, BARK, 0.5),
    ];
    b.tube(&trunk, 6);
    b.crown(Vec3::new(0.0, 0.0, 128.0), Vec3::new(104.0, 98.0, 70.0), 44, 92, lo, hi, 1.8);
    b.crown(Vec3::new(52.0, 30.0, 96.0), Vec3::new(66.0, 60.0, 40.0), 22, 93, lo, hi, 1.4);
    b.crown(Vec3::new(-56.0, -24.0, 100.0), Vec3::new(62.0, 58.0, 40.0), 22, 94, lo, hi, 1.4);
    b.finish()
}

/// Touffe de fleurs : tiges fines coiffées d'une corolle en coupe.
fn mesh_flowers(petal: Rgb, heart: Rgb, seed: u32) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    let stem = [0.16, 0.36, 0.10];
    let foot = stem.map(|v| v * 0.6);
    for k in 0..7u32 {
        let a = (k as f32 + rnd(seed, k)) / 7.0 * std::f32::consts::TAU;
        let out = Vec3::new(a.cos(), a.sin(), 0.0);
        let side = Vec3::new(-out.y, out.x, 0.0);
        let root = out * (9.0 * rnd(seed + 1, k));
        let h = 13.0 + 9.0 * rnd(seed + 2, k);
        let top = root + out * (h * 0.25) + Vec3::Z * h;
        let sw = h * 0.10;
        b.tri([root - side * 0.7, root + side * 0.7, top], [foot, foot, stem], [0.0, 0.0, sw]);
        // Corolle : quatre pétales relevés autour du cœur.
        let r = 2.6 + 1.2 * rnd(seed + 3, k);
        let rim: Vec<Vec3> = (0..4)
            .map(|i| {
                let pa = a + i as f32 * std::f32::consts::FRAC_PI_2;
                top + Vec3::new(pa.cos() * r, pa.sin() * r, r * 0.55)
            })
            .collect();
        for i in 0..4 {
            b.tri([top, rim[i], rim[(i + 1) % 4]], [heart, petal, petal], [sw; 3]);
        }
    }
    b.finish()
}

/// Fougère de sous-bois : rosette de frondes au ras du sol.
fn mesh_underfern() -> SceneryMesh {
    let mut b = MeshBuilder::default();
    for k in 0..7u32 {
        let a = (k as f32 + 0.6 * rnd(131, k)) / 7.0 * std::f32::consts::TAU;
        let dir = Vec3::new(a.cos(), a.sin(), 0.0);
        let len = 30.0 * (0.8 + 0.4 * rnd(132, k));
        b.frond(Vec3::new(0.0, 0.0, 2.0), dir, len, 0.75, 0.70, len * 0.17, 2, [0.05, 0.20, 0.06], [0.30, 0.52, 0.16], 1.6);
    }
    b.finish()
}

/// Bosquet de bambous : chaumes arqués vers l'extérieur, plumets de
/// feuilles en tête.
fn mesh_bamboo(detail: bool) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    let (cane_lo, cane_hi) = ([0.30, 0.40, 0.12], [0.58, 0.66, 0.24]);
    let (culms, segs, fronds, frond_segs) = if detail { (7u32, 3u32, 2u32, 2u32) } else { (4, 1, 1, 1) };
    for k in 0..culms {
        let a = (k as f32 + 0.7 * rnd(141, k)) / culms as f32 * std::f32::consts::TAU;
        let out = Vec3::new(a.cos(), a.sin(), 0.0);
        let root = out * (6.0 + 12.0 * rnd(142, k));
        let h = 170.0 + 70.0 * rnd(143, k);
        let lean = 22.0 + 30.0 * rnd(144, k);
        // Point du chaume à la fraction `t` de sa hauteur.
        let at = |t: f32| root + out * (lean * t * t) + Vec3::Z * (h * t);
        let rings: Vec<(Vec3, f32, Rgb, f32)> = (0..=segs)
            .map(|i| {
                let t = i as f32 / segs as f32;
                (at(t), 2.6 * (1.0 - 0.6 * t), mix_rgb(cane_lo, cane_hi, t), 3.0 * t * t)
            })
            .collect();
        b.tube(&rings, 3);
        for f in 0..fronds {
            let fa = a + (f as f32 - 0.5) * 1.3 + rnd(145, k * 3 + f);
            let dir = Vec3::new(fa.cos(), fa.sin(), 0.0);
            b.frond(at(1.0 - 0.22 * f as f32), dir, 62.0, 0.35, 0.80, 11.0, frond_segs, [0.10, 0.30, 0.07], [0.42, 0.60, 0.20], 3.5);
        }
    }
    b.finish()
}

/// Vacoa (pandanus) : racines échasses, tronc court, trois têtes en
/// rosette de longues feuilles.
fn mesh_vacoa(detail: bool) -> SceneryMesh {
    let mut b = MeshBuilder::default();
    let bark = [0.44, 0.38, 0.30];
    let (lo, hi) = ([0.08, 0.28, 0.10], [0.46, 0.60, 0.22]);
    let base = Vec3::new(0.0, 0.0, -4.0);
    let fork = Vec3::new(0.0, 0.0, 70.0);
    if detail {
        for k in 0..5u32 {
            let a = (k as f32 + 0.5 * rnd(151, k)) / 5.0 * std::f32::consts::TAU;
            let foot = Vec3::new(a.cos() * 20.0, a.sin() * 20.0, -4.0);
            b.tube(&[(foot, 1.8, bark, 0.0), (Vec3::new(0.0, 0.0, 30.0), 1.6, bark, 0.0)], 3);
        }
        b.tube(&[(base, 5.0, bark, 0.0), (Vec3::new(1.0, 0.0, 34.0), 4.5, bark, 0.1), (fork, 4.0, bark, 0.4)], 5);
    } else {
        b.tube(&[(base, 5.0, bark, 0.0), (fork, 4.0, bark, 0.0)], 3);
    }
    let (fronds, segs) = if detail { (7u32, 2u32) } else { (4, 1) };
    for h in 0..3u32 {
        let a = (h as f32 + 0.3) / 3.0 * std::f32::consts::TAU;
        let head = fork + Vec3::new(a.cos() * 28.0, a.sin() * 28.0, 34.0 + 10.0 * h as f32);
        if detail {
            b.tube(&[(fork, 3.0, bark, 0.4), (head, 2.4, bark, 0.9)], 3);
        }
        for k in 0..fronds {
            let fa = (k as f32 + rnd(152 + h, k)) / fronds as f32 * std::f32::consts::TAU;
            b.frond(head, Vec3::new(fa.cos(), fa.sin(), 0.0), 46.0, 0.55, 0.85, 5.5, segs, lo, hi, 2.4);
        }
    }
    b.finish()
}

/// Agrandissement général des arbres (1 = taille des modèles).
const TREE_SIZE: f32 = 2.5;
/// Part des emplacements d'arbre conservés : les arbres étant plus
/// grands, on en garde moins pour que les bois restent aérés. L'île se
/// joue beaucoup au fusil de précision : les lignes de vue priment (cf. le
/// test `sniper_sightlines_stay_open`).
const TREE_KEEP: f32 = 0.22;
/// Part des emplacements gardés pour ce qui pousse entre le sol et les
/// yeux du joueur : buissons, fougères, fanjans, bambous, vacoas.
const UNDERGROWTH_KEEP: f32 = 0.25;

fn build_kinds() -> Vec<SceneryKind> {
    let kind = |name, mesh, far, max_dist, radius| SceneryKind { name, mesh, far, max_dist, radius };
    let tree_lo = [0.05, 0.15, 0.06];
    let (flam_lo, flam_hi) = ([0.36, 0.07, 0.04], [0.80, 0.24, 0.09]);
    let fern_trunk = [0.20, 0.14, 0.10];
    let palm_trunk = [0.46, 0.40, 0.32];
    let mut kinds = vec![
        kind("herbe", mesh_tuft(13, 17.0, 15.0, 1.1, [0.10, 0.24, 0.07], [0.40, 0.60, 0.22], 3), None, 1150.0, 32.0),
        kind("canne", mesh_tuft(10, 46.0, 15.0, 2.0, [0.22, 0.34, 0.08], [0.62, 0.72, 0.28], 5), None, 2600.0, 130.0),
        kind("buisson", mesh_bush(1), Some((mesh_bush(0), 1300.0)), 3600.0, 60.0),
        kind("rocher", mesh_rock(1), Some((mesh_rock(0), 1500.0)), 4500.0, 40.0),
        kind(
            "fanjan",
            mesh_palm(95.0, 6.0, 5.5, 3, 5, 10, 78.0, 3, fern_trunk, 51),
            Some((mesh_palm(95.0, 6.0, 5.5, 1, 3, 5, 78.0, 2, fern_trunk, 51), 1800.0)),
            6000.0,
            170.0,
        ),
        kind(
            "cocotier",
            mesh_palm(250.0, 46.0, 9.5, 6, 6, 9, 118.0, 4, palm_trunk, 61),
            Some((mesh_palm(250.0, 46.0, 9.5, 2, 3, 6, 118.0, 2, palm_trunk, 61), 2600.0)),
            9500.0,
            400.0,
        ),
        kind("filao", mesh_filao(), None, 9000.0, 270.0),
        kind(
            "feuillu",
            mesh_tree(tree_lo, LEAF_LIGHT, true),
            Some((mesh_tree(tree_lo, LEAF_LIGHT, false), 2800.0)),
            11_000.0,
            290.0,
        ),
        kind(
            "flamboyant",
            mesh_tree(flam_lo, flam_hi, true),
            Some((mesh_tree(flam_lo, flam_hi, false), 2800.0)),
            11_000.0,
            290.0,
        ),
        kind("grand bois", mesh_tall_tree(true), Some((mesh_tall_tree(false), 2800.0)), 11_000.0, 320.0),
        kind("tamarin", mesh_tamarin(true), Some((mesh_tamarin(false), 2800.0)), 11_000.0, 250.0),
        kind("manguier", mesh_mango(true), Some((mesh_mango(false), 2800.0)), 11_000.0, 270.0),
        kind("fleurs d'or", mesh_flowers([0.98, 0.80, 0.14], [0.90, 0.42, 0.08], 111), None, 1400.0, 40.0),
        kind("fleurs roses", mesh_flowers([0.96, 0.52, 0.70], [0.98, 0.90, 0.55], 117), None, 1400.0, 40.0),
        kind("fougère", mesh_underfern(), None, 1500.0, 48.0),
        kind("bambou", mesh_bamboo(true), Some((mesh_bamboo(false), 2000.0)), 7000.0, 300.0),
        kind("vacoa", mesh_vacoa(true), Some((mesh_vacoa(false), 1800.0)), 6000.0, 175.0),
        kind("lampadaire", crate::buildings::lamp_post(), None, 5000.0, 190.0),
    ];
    kinds.extend(Build::ALL.iter().map(|&b| {
        let (near, far) = (crate::buildings::mesh(b, true), crate::buildings::mesh(b, false));
        let radius = near.vertices.iter().map(|v| Vec3::from(v.pos).length()).fold(0.0, f32::max) + 1.0;
        kind("bâtiment", near, Some((far, BUILD_DETAIL)), 19_000.0, radius)
    }));
    kinds
}

// ─── Dissémination ─────────────────────────────────────────────────────

/// Générateur xorshift local à un site (déterministe).
struct Rng(u32);

impl Rng {
    fn new(i: i32, j: i32, seed: u32) -> Self {
        Self((hash(i, j, seed) * 4_294_967_040.0) as u32 | 1)
    }
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 16_777_216.0
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
}

/// Un emplacement candidat sur la terre ferme.
struct Site {
    x: f32,
    y: f32,
    z: f32,
    /// Altitude au-dessus de la mer, **ramenée au 1/10** : les règles de
    /// biome (étagement de la végétation) sont écrites à cette échelle.
    alt: f32,
    /// 0 = plat, 1 = vertical.
    slope: f32,
    rock: f32,
    sand: f32,
    veg: f32,
    urban: f32,
    /// Tracé au sol sous le site : 0 = rien, 1 = axe d'une route ou
    /// milieu d'une rivière.
    track: f32,
}

/// Strate de décor. Chaque strate a sa propre grille de sites, découpée
/// en secteurs carrés générés indépendamment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier {
    /// Herbe et canne.
    Ground,
    /// Buissons, rochers, fanjans.
    Shrub,
    /// Arbres et palmiers.
    Tree,
    /// Bâtiments et lampadaires : un site par parcelle de ville.
    Building,
}

impl Tier {
    pub const ALL: [Tier; 4] = [Tier::Ground, Tier::Shrub, Tier::Tree, Tier::Building];

    /// Pas de la grille de sites.
    fn step(self) -> f32 {
        match self {
            Tier::Ground => 26.0,
            Tier::Shrub => 64.0,
            Tier::Tree => 92.0,
            Tier::Building => LOT,
        }
    }

    /// Sites par côté de secteur.
    fn sites(self) -> i32 {
        match self {
            Tier::Ground => 20,
            Tier::Shrub => 32,
            Tier::Tree => 44,
            Tier::Building => 4,
        }
    }

    /// Côté d'un secteur (unités monde).
    pub fn sector_size(self) -> f32 {
        self.step() * self.sites() as f32
    }

    /// Distance jusqu'à laquelle les secteurs sont chargés : la portée
    /// d'affichage du type le plus lointain de la strate, plus une marge.
    pub fn range(self) -> f32 {
        match self {
            Tier::Ground => 2_700.0,
            Tier::Shrub => 6_200.0,
            Tier::Tree => 12_500.0,
            Tier::Building => 16_000.0,
        }
    }

    fn seed(self) -> u32 {
        self as u32 + 1
    }

    fn jitter(self) -> f32 {
        1.0
    }
}

/// Clé GPU d'un secteur (cf. `SceneryGpu::set_sector`).
pub fn sector_key(tier: Tier, cx: i32, cy: i32) -> u64 {
    ((tier as u64) << 56) | ((cx as u32 as u64 & 0x0FFF_FFFF) << 28) | (cy as u32 as u64 & 0x0FFF_FFFF)
}

/// Contenu d'un secteur.
#[derive(Default)]
pub struct SectorContent {
    pub instances: Vec<(u16, SceneryInstance)>,
    pub colliders: Vec<Collider>,
    /// Murs et planchers des bâtiments.
    pub boxes: Vec<SolidBox>,
}

/// Un objet posé sur un site.
struct Placed {
    kind: u16,
    inst: SceneryInstance,
    /// `(rayon, hauteur)` de l'obstacle, s'il y en a un.
    solid: Option<(f32, f32)>,
}

fn instance(site: &Site, rng: &mut Rng, scale: f32, sink: f32, tint: [f32; 3]) -> SceneryInstance {
    let yaw = rng.range(0.0, std::f32::consts::TAU);
    let q = |v: f32| (v.clamp(0.0, 1.99) * 128.0) as u8;
    SceneryInstance {
        pos: [site.x, site.y, site.z - sink],
        scale,
        rot: [yaw.cos(), yaw.sin()],
        phase: rng.range(0.0, std::f32::consts::TAU),
        max_dist: 0.0,
        tint: [q(tint[0]), q(tint[1]), q(tint[2]), 255],
    }
}

/// Teinte proche du neutre, variée en luminosité et en chaleur.
fn vary(rng: &mut Rng, amount: f32) -> [f32; 3] {
    let l = 1.0 + (rng.f() - 0.5) * 2.0 * amount;
    let warm = (rng.f() - 0.5) * amount * 2.2;
    [l + warm, l, l - warm * 0.6]
}

/// Ombres portées d'un type de décor : masses `(hauteur, rayon, densité)`
/// à l'échelle 1. Rien pour l'herbe et la canne.
fn shadow_masses(kind: u16) -> &'static [(f32, f32, f32)] {
    match kind {
        K_BUSH => &[(14.0, 38.0, 0.45)],
        K_ROCK => &[(9.0, 24.0, 0.50)],
        K_FERN => &[(95.0, 66.0, 0.50)],
        K_PALM => &[(240.0, 96.0, 0.45)],
        K_FILAO => &[(110.0, 50.0, 0.55), (190.0, 34.0, 0.50)],
        K_TREE | K_FLAMBOYANT => &[(40.0, 26.0, 0.45), (165.0, 108.0, 0.72)],
        K_TALL => &[(60.0, 22.0, 0.45), (210.0, 62.0, 0.65)],
        K_TAMARIN => &[(40.0, 24.0, 0.40), (128.0, 112.0, 0.60)],
        K_MANGO => &[(30.0, 30.0, 0.50), (112.0, 116.0, 0.82)],
        K_BAMBOO => &[(170.0, 70.0, 0.50)],
        K_VACOA => &[(105.0, 66.0, 0.55)],
        // Bâtiments : murs puis toiture.
        k if k >= K_BUILD => match Build::ALL[(k - K_BUILD) as usize] {
            Build::Hut => &[(50.0, 95.0, 0.60)],
            Build::Shop => &[(40.0, 135.0, 0.60), (120.0, 110.0, 0.55)],
            Build::Block => &[(60.0, 200.0, 0.62), (230.0, 180.0, 0.60), (420.0, 150.0, 0.55)],
            Build::Tower => &[(60.0, 90.0, 0.60), (230.0, 55.0, 0.50), (410.0, 90.0, 0.55)],
            Build::Hangar => &[(50.0, 240.0, 0.62), (170.0, 210.0, 0.60)],
            _ => &[(50.0, 165.0, 0.60), (150.0, 130.0, 0.55)],
        },
        _ => &[],
    }
}

/// Marge autour d'un rectangle pour ne manquer aucune ombre qui y tombe
/// (plus grand rayon + plus grand décalage, à l'échelle max).
const SHADOW_REACH: f32 = 340.0 * TREE_SIZE;

/// Générateur du décor de l'île. **Fonction pure du lieu** : ce qui
/// pousse sur un site ne dépend que de ses coordonnées, donc un secteur
/// peut être produit, jeté puis reproduit à l'identique, et les ombres
/// d'un arbre calculées sans que son secteur soit chargé.
pub struct Generator {
    terrain: Arc<Terrain>,
    /// Échelle du monde (cf. `TerrainMeta::world_scale`).
    scale: f32,
    sea: f32,
    /// POI « forêt » `(x, y, rayon)`, au 1/10.
    forests: Vec<(f32, f32, f32)>,
}

impl Generator {
    pub fn new(terrain: Arc<Terrain>) -> Self {
        let scale = terrain.meta.world_scale.max(1.0);
        let forests = terrain
            .pois()
            .iter()
            .filter(|p| p.kind == PoiKind::Forest)
            .map(|p| (p.x / scale, p.y / scale, p.radius / scale * 4.0))
            .collect();
        Self { sea: terrain.meta.water_level, scale, forests, terrain }
    }

    /// Types de décor, dans l'ordre des index `K_*`.
    pub fn kinds() -> Vec<SceneryKind> {
        build_kinds()
    }

    /// Sol exact en `(x, y)` (relief procédural quand il existe).
    pub fn ground(&self, x: f32, y: f32) -> Ground {
        match &self.terrain.source {
            Some(island) => island.ground(x, y),
            None => {
                let w = |c: usize| (self.terrain.biome_weight(x, y, c) * 255.0) as u8;
                Ground {
                    z: self.terrain.height_at(x, y),
                    splat: [w(0), w(1), w(2), w(3)],
                    feature: (self.terrain.feature_at(x, y) * 127.0) as i8,
                }
            }
        }
    }

    /// Site `(i, j)` de la grille de `tier`, s'il est émergé.
    fn site(&self, tier: Tier, i: i32, j: i32) -> Option<(Site, Rng)> {
        let step = tier.step();
        let mut rng = Rng::new(i, j, tier.seed());
        let x = (i as f32 + 0.5 + (rng.f() - 0.5) * tier.jitter()) * step;
        let y = (j as f32 + 0.5 + (rng.f() - 0.5) * tier.jitter()) * step;
        let g = self.ground(x, y);
        if g.z < self.sea + 1.5 {
            return None;
        }
        let e = 12.0;
        let dzx = (self.ground(x + e, y).z - g.z) / e;
        let dzy = (self.ground(x, y + e).z - g.z) / e;
        let nz = 1.0 / (1.0 + dzx * dzx + dzy * dzy).sqrt();
        let sum = g.splat.iter().map(|v| *v as f32).sum::<f32>().max(1.0);
        let site = Site {
            x,
            y,
            z: g.z,
            alt: (g.z - self.sea) / self.scale,
            slope: 1.0 - nz,
            rock: g.splat[0] as f32 / sum,
            sand: g.splat[1] as f32 / sum,
            veg: g.splat[2] as f32 / sum,
            urban: g.splat[3] as f32 / sum,
            track: (g.feature as f32 / 127.0).abs(),
        };
        Some((site, rng))
    }

    /// Masque de forêt : grands massifs boisés séparés par des
    /// clairières, renforcé autour des POI « forêt ».
    fn forest_at(&self, x: f32, y: f32) -> f32 {
        let (x, y) = (x / self.scale, y / self.scale);
        let mut f = fbm(x * 0.00075, y * 0.00075, 211, 3);
        for &(fx, fy, r) in &self.forests {
            let d = ((x - fx).powi(2) + (y - fy).powi(2)).sqrt();
            f = f.max(0.55 * (1.0 - smoothstep(r * 0.5, r, d)));
        }
        smoothstep(0.46, 0.64, f) * (1.0 - self.clearing(x * self.scale, y * self.scale))
    }

    /// Part de la végétation haute défrichée par les villes.
    fn clearing(&self, x: f32, y: f32) -> f32 {
        self.terrain.source.as_ref().map_or(0.0, |island| island.towns().clearing(x, y))
    }

    /// Parcelles de canne : damier de champs dans les Bas.
    fn in_cane_field(&self, s: &Site) -> bool {
        let (fx, fy) = (s.x / self.scale / 520.0, s.y / self.scale / 520.0);
        s.alt > 18.0
            && s.alt < 270.0
            && s.slope < 0.07
            && s.veg > 0.6
            && hash(fx.floor() as i32, fy.floor() as i32, 223) > 0.58
            && self.forest_at(s.x, s.y) < 0.5
    }

    /// Chaussées et lits de rivière restent dégagés : vrai si un tracé
    /// passe à moins de `margin` du point.
    fn on_track(&self, x: f32, y: f32, margin: f32) -> bool {
        [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
            .iter()
            .any(|&(ox, oy)| self.ground(x + ox * margin, y + oy * margin).feature.unsigned_abs() > 10)
    }

    /// Parcelle `(i, j)` : son bâtiment, et le lampadaire de la rue.
    fn lot(&self, i: i32, j: i32, mut f: impl FnMut(Placed, Option<&Lot>)) {
        let Some(lot) = self.terrain.source.as_ref().and_then(|island| island.lot(i, j)) else { return };
        let object = |x: f32, y: f32, z: f32, rot: [f32; 2], rgb: [u8; 3]| SceneryInstance {
            pos: [x, y, z],
            scale: 1.0,
            rot,
            phase: 0.0,
            max_dist: 0.0,
            tint: [rgb[0], rgb[1], rgb[2], 255],
        };
        // Enduits de l'île : blancs, ocres et pastels (128 = neutre).
        const WALLS: [[u8; 3]; 10] = [
            [128, 128, 128], [134, 117, 88], [134, 104, 78], [108, 126, 130], [132, 128, 108],
            [113, 128, 108], [134, 112, 108], [124, 124, 130], [135, 122, 76], [104, 118, 128],
        ];
        let wall = match lot.build {
            Build::Church | Build::Tower => WALLS[0],
            _ => WALLS[(lot.tone * WALLS.len() as f32) as usize % WALLS.len()],
        };
        let kind = K_BUILD + lot.build as u16;
        f(Placed { kind, inst: object(lot.x, lot.y, lot.z, lot.rot, wall), solid: None }, Some(&lot));
        if let Some([x, y]) = lot.lamp {
            // La crosse se penche vers la chaussée, derrière la façade.
            let inst = object(x, y, self.ground(x, y).z, lot.rot, [128; 3]);
            f(Placed { kind: K_LAMP, inst, solid: Some((5.0, 170.0)) }, None);
        }
    }

    /// Ce qui pousse sur le site, s'il y a quelque chose, hors des parcelles
    /// bâties.
    fn place(&self, tier: Tier, s: &Site, rng: &mut Rng) -> Option<Placed> {
        if s.track > 0.08 {
            return None;
        }
        let (placed, margin) = match tier {
            Tier::Ground => (self.place_ground(s, rng)?, 10.0),
            Tier::Shrub => (self.place_shrub(s, rng)?, 50.0),
            // (Assez loin pour que le houppier ne traverse pas le toit.)
            Tier::Tree => (self.place_tree(s, rng)?, 150.0),
            Tier::Building => return None,
        };
        if tier != Tier::Ground && rng.f() < self.clearing(s.x, s.y) {
            return None;
        }
        self.terrain.building_over(s.x, s.y, margin).is_none().then_some(placed)
    }

    fn place_ground(&self, s: &Site, rng: &mut Rng) -> Option<Placed> {
        if s.urban > 0.5 || s.slope > 0.5 {
            return None;
        }
        if self.in_cane_field(s) {
            if rng.f() >= 0.6 {
                return None;
            }
            // (Jeune canne, à hauteur de genou : on voit par-dessus.)
            let scale = rng.range(0.4, 0.62);
            let tint = vary(rng, 0.12);
            return Some(Placed { kind: K_CANE, inst: instance(s, rng, scale, 2.0, tint), solid: None });
        }
        if s.alt >= 1000.0 || rng.f() >= s.veg * 0.7 {
            return None;
        }
        // Sous-bois : tapis de fougères à l'ombre des massifs.
        let pick = rng.f();
        if pick < 0.16 && s.alt > 120.0 && s.alt < 900.0 && pick < 0.16 * self.forest_at(s.x, s.y) {
            let scale = rng.range(0.5, 0.9);
            let tint = vary(rng, 0.15);
            return Some(Placed { kind: K_UNDERFERN, inst: instance(s, rng, scale, 1.0, tint), solid: None });
        }
        // Fleurs : par taches d'une même espèce, dans les prairies des Bas.
        if pick > 0.55 && s.alt < 750.0 {
            let (px, py) = (s.x / self.scale, s.y / self.scale);
            let patch = smoothstep(0.57, 0.66, fbm(px * 0.035, py * 0.035, 229, 2));
            if rng.f() < patch * 0.9 {
                let kind = if fbm(px * 0.011, py * 0.011, 233, 1) > 0.5 { K_FLOWER_GOLD } else { K_FLOWER_PINK };
                let scale = rng.range(0.8, 1.4);
                let tint = vary(rng, 0.10);
                return Some(Placed { kind, inst: instance(s, rng, scale, 0.5, tint), solid: None });
            }
        }
        // Herbe plus rase et plus jaune en altitude.
        let high = smoothstep(550.0, 950.0, s.alt);
        let scale = rng.range(0.8, 1.5) * (1.0 - 0.35 * high);
        let v = vary(rng, 0.16);
        let tint = [v[0] + 0.30 * high, v[1] + 0.05 * high, v[2] - 0.10 * high];
        Some(Placed { kind: K_GRASS, inst: instance(s, rng, scale, 1.0, tint), solid: None })
    }

    fn place_shrub(&self, s: &Site, rng: &mut Rng) -> Option<Placed> {
        if s.urban > 0.4 {
            return None;
        }
        let roll = rng.f();
        // Basalte : coulées, hauts sommets, pentes raides, côtes sauvages.
        // Pas de bloc sur les parois : il flotterait devant la falaise.
        let p_rock = if s.slope > 0.45 {
            0.0
        } else {
            0.03 + 0.42 * s.rock + 0.35 * smoothstep(0.2, 0.4, s.slope)
        };
        if roll < p_rock {
            let scale = rng.range(0.35, 1.0).powi(2) * 2.6 + 0.3;
            // Basalte : variation de clarté seulement, pas de teinte.
            let l = rng.range(0.75, 1.2);
            let inst = instance(s, rng, scale, 4.0 * scale, [l * 1.02, l, l * 0.98]);
            let solid = (scale > 1.5).then_some((15.0 * scale, 16.0 * scale));
            return Some(Placed { kind: K_ROCK, inst, solid });
        }
        // Vacoas : arrière-plage, les pieds dans le sable.
        if s.alt > 1.5 && s.alt < 45.0 && s.slope < 0.25 && s.rock < 0.4 && roll < p_rock + 0.07 * UNDERGROWTH_KEEP {
            let scale = rng.range(0.8, 1.5);
            let tint = vary(rng, 0.12);
            let inst = instance(s, rng, scale, 2.0, tint);
            return Some(Placed { kind: K_VACOA, inst, solid: Some((6.0 * scale, 70.0 * scale)) });
        }
        if s.veg < 0.35 || s.slope > 0.4 {
            return None;
        }
        // Bambous : bosquets serrés dans les ravines humides des Bas.
        if s.alt > 40.0 && s.alt < 480.0 && s.veg > 0.5 && s.slope < 0.3 {
            let grove = fbm(s.x / self.scale * 0.004, s.y / self.scale * 0.004, 239, 2);
            if grove > 0.68 && rng.f() < 0.5 * UNDERGROWTH_KEEP {
                let scale = rng.range(0.8, 1.35);
                let tint = vary(rng, 0.12);
                let inst = instance(s, rng, scale, 2.0, tint);
                return Some(Placed { kind: K_BAMBOO, inst, solid: Some((14.0 * scale, 180.0 * scale)) });
            }
        }
        let forest = self.forest_at(s.x, s.y);
        // Fanjans : forêt humide d'altitude (Bélouve, Bébour, cirques).
        let fern_zone = smoothstep(300.0, 420.0, s.alt) * (1.0 - smoothstep(800.0, 900.0, s.alt));
        if roll < p_rock + 0.30 * fern_zone * forest * UNDERGROWTH_KEEP {
            let scale = rng.range(0.7, 1.5);
            let tint = vary(rng, 0.14);
            let inst = instance(s, rng, scale, 2.0, tint);
            return Some(Placed { kind: K_FERN, inst, solid: Some((6.0 * scale, 90.0 * scale)) });
        }
        // Buissons : sous-bois partout, dominants dans les landes des hauts.
        let p_bush = (0.10 + 0.14 * forest + 0.30 * smoothstep(600.0, 900.0, s.alt)) * UNDERGROWTH_KEEP;
        if rng.f() >= p_bush {
            return None;
        }
        let high = smoothstep(650.0, 950.0, s.alt);
        let v = vary(rng, 0.18);
        let scale = rng.range(0.5, 1.0);
        let tint = [v[0] + 0.25 * high, v[1], v[2] - 0.08 * high];
        Some(Placed { kind: K_BUSH, inst: instance(s, rng, scale, 3.0, tint), solid: None })
    }

    fn place_tree(&self, s: &Site, rng: &mut Rng) -> Option<Placed> {
        if s.slope > 0.42 || s.rock > 0.6 {
            return None;
        }
        if rng.f() > TREE_KEEP {
            return None;
        }
        let roll = rng.f();
        // (type, échelle, rayon du tronc, hauteur) de l'arbre retenu.
        let mut pick: Option<(u16, f32, f32, f32)> = None;
        let mut amount = 0.12;
        if s.alt < 60.0 {
            // Littoral : cocotiers sur le sable, filaos en arrière-plage.
            let p_palm = if s.sand > 0.25 { 0.42 } else { 0.10 } * (1.0 - s.urban * 0.6);
            if s.alt > 0.6 && roll < p_palm {
                pick = Some((K_PALM, rng.range(0.75, 1.3), 9.0, 250.0));
            } else if s.alt > 1.5 && s.sand < 0.5 && s.urban < 0.3 && roll < p_palm + 0.09 {
                pick = Some((K_FILAO, rng.range(0.7, 1.25), 7.0, 250.0));
            }
        }
        if pick.is_none() && s.veg >= 0.45 && s.alt >= 14.0 && s.alt <= 860.0 {
            if s.urban > 0.3 {
                // Arbres d'alignement et de jardin.
                if roll < 0.05 {
                    let r = rng.f();
                    let (k, trunk_r) = if r < 0.3 {
                        (K_FLAMBOYANT, 9.0)
                    } else if r < 0.65 {
                        (K_MANGO, 13.0)
                    } else {
                        (K_TREE, 9.0)
                    };
                    pick = Some((k, rng.range(0.6, 0.9), trunk_r, 230.0));
                }
            } else if !self.in_cane_field(s) {
                let forest = self.forest_at(s.x, s.y);
                let thin = 1.0 - smoothstep(620.0, 860.0, s.alt);
                if roll < (0.04 + 0.50 * forest) * thin {
                    let r = rng.f();
                    let size = rng.range(0.6, 1.5) * (0.75 + 0.25 * thin);
                    // Étagement : tamarins dans les Hauts, grands bois au
                    // cœur des massifs, manguiers isolés et flamboyants en
                    // fleurs dans les Bas, feuillus partout ailleurs.
                    let highland = smoothstep(430.0, 580.0, s.alt);
                    pick = Some(if r < 0.80 * highland {
                        (K_TAMARIN, size, 8.0, 160.0)
                    } else if forest > 0.6 && r > 0.72 {
                        (K_TALL, size.max(0.85), 8.0, 290.0)
                    } else if s.alt < 330.0 && forest < 0.5 && r > 0.60 {
                        (K_MANGO, size, 13.0, 200.0)
                    } else if s.alt < 330.0 && r < 0.035 {
                        (K_FLAMBOYANT, size, 9.0, 230.0)
                    } else {
                        (K_TREE, size, 9.0, 230.0)
                    });
                    amount = 0.20;
                }
            }
        }
        let (kind, scale, trunk_r, height) = pick?;
        // Grands arbres : une canopée qui domine nettement le joueur.
        let scale = scale * TREE_SIZE;
        if self.on_track(s.x, s.y, 30.0) {
            return None;
        }
        let tint = vary(rng, amount);
        let inst = instance(s, rng, scale, 3.0, tint);
        Some(Placed { kind, inst, solid: Some((trunk_r * scale, height * scale)) })
    }

    /// Appelle `f` pour chaque objet de `tier` dont le site tombe dans le
    /// rectangle monde `(min, max)`.
    fn for_each_in(&self, tier: Tier, min: [f32; 2], max: [f32; 2], mut f: impl FnMut(Placed)) {
        let step = tier.step();
        if tier == Tier::Building {
            let cell = |v: f32| (v / step).floor() as i32;
            for j in cell(min[1])..=cell(max[1]) {
                for i in cell(min[0])..=cell(max[0]) {
                    self.lot(i, j, |p, _| f(p));
                }
            }
            return;
        }
        // Le jitter déplace un site d'au plus un demi-pas.
        let lo = |v: f32| (v / step - 1.0).floor() as i32;
        let hi = |v: f32| (v / step + 1.0).ceil() as i32;
        for j in lo(min[1])..hi(max[1]) {
            for i in lo(min[0])..hi(max[0]) {
                let Some((site, mut rng)) = self.site(tier, i, j) else { continue };
                if site.x < min[0] || site.x >= max[0] || site.y < min[1] || site.y >= max[1] {
                    continue;
                }
                if let Some(p) = self.place(tier, &site, &mut rng) {
                    f(p);
                }
            }
        }
    }

    /// Disques d'ombre `[x, y, rayon, densité]` projetés dans le rectangle
    /// `(min, max)` par les objets des strates `tiers` : chaque masse
    /// d'un objet projette un disque décalé à l'opposé du soleil en
    /// proportion de sa hauteur.
    fn stamps(&self, tiers: &[Tier], min: [f32; 2], max: [f32; 2]) -> Vec<[f32; 4]> {
        let lo = [min[0] - SHADOW_REACH, min[1] - SHADOW_REACH];
        let hi = [max[0] + SHADOW_REACH, max[1] + SHADOW_REACH];
        let mut out = Vec::new();
        for &tier in tiers {
            self.for_each_in(tier, lo, hi, |p| {
                for &(height, radius, density) in shadow_masses(p.kind) {
                    let r = radius * p.inst.scale;
                    // Trop petit pour être lisible sur une grille à 12u.
                    if r < 11.0 {
                        continue;
                    }
                    out.push([
                        p.inst.pos[0] + SHADOW_SLANT.0 * height * p.inst.scale,
                        p.inst.pos[1] + SHADOW_SLANT.1 * height * p.inst.scale,
                        r,
                        density,
                    ]);
                }
            });
        }
        out
    }

    /// Ombres portées de tout le décor sur le rectangle `(min, max)` —
    /// cuites dans les sommets du terrain (cf. `q3_terrain::clipmap`).
    pub fn shade_stamps(&self, min: [f32; 2], max: [f32; 2]) -> Vec<[f32; 4]> {
        self.stamps(&[Tier::Tree, Tier::Shrub, Tier::Building], min, max)
    }

    /// Couvert forestier `[0, 1]` en `(x, y)` — même loi que
    /// [`Self::place_tree`], sans tirage : le terrain s'en sert pour
    /// peindre les forêts au-delà de la portée d'affichage des arbres.
    pub fn canopy(&self, x: f32, y: f32, g: &Ground) -> f32 {
        let alt = (g.z - self.sea) / self.scale;
        let sum = g.splat.iter().map(|v| *v as f32).sum::<f32>().max(1.0);
        let (rock, veg) = (g.splat[0] as f32 / sum, g.splat[2] as f32 / sum);
        if !(14.0..=860.0).contains(&alt) || veg < 0.45 || rock > 0.6 || g.feature != 0 {
            return 0.0;
        }
        let thin = 1.0 - smoothstep(620.0, 860.0, alt);
        // 0,54 = densité de plantation au cœur d'un massif.
        ((0.04 + 0.50 * self.forest_at(x, y)) * thin / 0.54).powf(0.8)
    }

    /// Obstacles seuls du secteur `(cx, cy)` de `tier` : les mêmes que
    /// ceux de [`Self::sector`], sans préparer les objets à afficher.
    pub fn sector_colliders(&self, tier: Tier, cx: i32, cy: i32) -> SectorContent {
        if tier == Tier::Building {
            return self.town_sector(cx, cy);
        }
        let n = tier.sites();
        let mut out = SectorContent::default();
        for j in cy * n..(cy + 1) * n {
            for i in cx * n..(cx + 1) * n {
                let Some((site, mut rng)) = self.site(tier, i, j) else { continue };
                let Some(p) = self.place(tier, &site, &mut rng) else { continue };
                if let Some((radius, height)) = p.solid {
                    out.colliders.push(Collider { x: site.x, y: site.y, radius, top: site.z + height });
                }
            }
        }
        out
    }

    /// Secteur de bâtiments : modèles et murs.
    fn town_sector(&self, cx: i32, cy: i32) -> SectorContent {
        let n = Tier::Building.sites();
        let mut out = SectorContent::default();
        for j in cy * n..(cy + 1) * n {
            for i in cx * n..(cx + 1) * n {
                self.lot(i, j, |p, lot| {
                    let [x, y, z] = p.inst.pos;
                    if let Some((radius, height)) = p.solid {
                        out.colliders.push(Collider { x, y, radius, top: z + height });
                    }
                    if let Some(lot) = lot {
                        // Quart de tour exact : les murs restent dans l'axe.
                        let [c, s] = lot.rot;
                        out.boxes.extend(crate::buildings::solids(lot.build).iter().map(|w| {
                            let at = Vec3::new(x + w.center[0] * c - w.center[1] * s, y + w.center[0] * s + w.center[1] * c, z);
                            let h = Vec3::new(
                                w.half[0] * c.abs() + w.half[1] * s.abs(),
                                w.half[0] * s.abs() + w.half[1] * c.abs(),
                                0.0,
                            );
                            SolidBox { min: at - h + Vec3::Z * w.bottom, max: at + h + Vec3::Z * w.top }
                        }));
                    }
                    out.instances.push((p.kind, p.inst));
                });
            }
        }
        out
    }

    /// Génère le secteur `(cx, cy)` de `tier`.
    pub fn sector(&self, tier: Tier, cx: i32, cy: i32) -> SectorContent {
        if tier == Tier::Building {
            return self.town_sector(cx, cy);
        }
        let size = tier.sector_size();
        let min = [cx as f32 * size, cy as f32 * size];
        let max = [min[0] + size, min[1] + size];
        let mut out = SectorContent::default();
        // Les sites d'un secteur sont exactement ceux de sa tranche
        // d'indices : aucun doublon ni trou entre secteurs voisins.
        let n = tier.sites();
        for j in cy * n..(cy + 1) * n {
            for i in cx * n..(cx + 1) * n {
                let Some((site, mut rng)) = self.site(tier, i, j) else { continue };
                let Some(p) = self.place(tier, &site, &mut rng) else { continue };
                if let Some((radius, height)) = p.solid {
                    out.colliders.push(Collider { x: site.x, y: site.y, radius, top: site.z + height });
                }
                out.instances.push((p.kind, p.inst));
            }
        }
        // Le décor bas pris dans l'ombre d'un arbre est assombri : sa teinte est figée dans l'instance (coût nul au
        // rendu).
        if matches!(tier, Tier::Ground | Tier::Shrub) && !out.instances.is_empty() {
            let stamps = self.stamps(&[Tier::Tree, Tier::Building], min, max);
            for (kind, inst) in &mut out.instances {
                if *kind == K_FERN {
                    continue;
                }
                let mut shade = 0.0_f32;
                for [x, y, r, density] in &stamps {
                    let d = ((inst.pos[0] - x).powi(2) + (inst.pos[1] - y).powi(2)).sqrt() / r;
                    shade = shade.max(density * (1.0 - smoothstep(0.62, 1.0, d)));
                }
                let lit = 1.0 - 0.62 * shade;
                for c in &mut inst.tint[..3] {
                    *c = (*c as f32 * lit) as u8;
                }
            }
        }
        out
    }
}

// ─── Chargement en continu ─────────────────────────────────────────────

/// Événement du flux de décor, à appliquer côté rendu et collisions.
pub enum StreamEvent {
    Add { key: u64, content: SectorContent },
    Remove { key: u64 },
}

/// Charge et décharge les secteurs de décor autour de la caméra, dans un
/// thread de fond : le thread de jeu ne fait que relever les secteurs
/// prêts ([`SceneryStream::poll`]).
pub struct SceneryStream {
    /// Position caméra `(x, y)` à suivre. Fermer ce canal arrête le thread.
    requests: mpsc::Sender<[f32; 2]>,
    events: mpsc::Receiver<StreamEvent>,
    /// Dernière position envoyée.
    sent: Option<[f32; 2]>,
}

impl SceneryStream {
    /// Déplacement de caméra en dessous duquel on ne réveille pas le thread.
    const WAKE_DISTANCE: f32 = 96.0;
    /// Secteurs générés en parallèle par itération.
    const BATCH: usize = 8;

    pub fn spawn(generator: Arc<Generator>) -> Self {
        let (requests, req_rx) = mpsc::channel::<[f32; 2]>();
        let (ev_tx, events) = mpsc::channel();
        let worker = move || {
            let mut loaded: hashbrown::HashSet<(Tier, i32, i32)> = hashbrown::HashSet::new();
            let Ok(mut cam) = req_rx.recv() else { return };
            loop {
                while let Ok(newer) = req_rx.try_recv() {
                    cam = newer;
                }
                let dist = |t: Tier, cx: i32, cy: i32| {
                    let s = t.sector_size();
                    let (dx, dy) = ((cx as f32 + 0.5) * s - cam[0], (cy as f32 + 0.5) * s - cam[1]);
                    (dx * dx + dy * dy).sqrt()
                };
                // Déchargement, avec hystérésis (pas de va-et-vient en
                // bordure de portée).
                let mut alive = true;
                loaded.retain(|&(t, cx, cy)| {
                    let keep = dist(t, cx, cy) <= t.range() * 1.25 + t.sector_size();
                    if !keep {
                        alive &= ev_tx.send(StreamEvent::Remove { key: sector_key(t, cx, cy) }).is_ok();
                    }
                    keep
                });
                if !alive {
                    return;
                }
                // Secteurs manquants, les plus proches (relativement à
                // la portée de leur strate) d'abord.
                let mut missing: Vec<(f32, Tier, i32, i32)> = Vec::new();
                for t in Tier::ALL {
                    let (s, r) = (t.sector_size(), t.range());
                    let cell = |v: f32| (v / s).floor() as i32;
                    for cy in cell(cam[1] - r)..=cell(cam[1] + r) {
                        for cx in cell(cam[0] - r)..=cell(cam[0] + r) {
                            let d = dist(t, cx, cy);
                            if d <= r + s * 0.71 && !loaded.contains(&(t, cx, cy)) {
                                missing.push((d / r, t, cx, cy));
                            }
                        }
                    }
                }
                if missing.is_empty() {
                    match req_rx.recv() {
                        Ok(c) => cam = c,
                        Err(_) => return,
                    }
                    continue;
                }
                missing.sort_by(|a, b| a.0.total_cmp(&b.0));
                missing.truncate(Self::BATCH);
                let generator = &generator;
                let done: Vec<(Tier, i32, i32, SectorContent)> = std::thread::scope(|scope| {
                    let jobs: Vec<_> = missing
                        .iter()
                        .map(|&(_, t, cx, cy)| scope.spawn(move || (t, cx, cy, generator.sector(t, cx, cy))))
                        .collect();
                    jobs.into_iter().filter_map(|j| j.join().ok()).collect()
                });
                for (t, cx, cy, content) in done {
                    loaded.insert((t, cx, cy));
                    if ev_tx.send(StreamEvent::Add { key: sector_key(t, cx, cy), content }).is_err() {
                        return;
                    }
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name("scenery-stream".into()).spawn(worker) {
            tracing::warn!("scenery: thread de décor impossible à lancer ({e}) — carte sans décor");
        }
        Self { requests, events, sent: None }
    }

    /// Signale la position de la caméra.
    pub fn follow(&mut self, x: f32, y: f32) {
        let moved = self
            .sent
            .map_or(true, |s| (s[0] - x).abs() > Self::WAKE_DISTANCE || (s[1] - y).abs() > Self::WAKE_DISTANCE);
        if moved {
            self.sent = Some([x, y]);
            // Thread mort : le décor déjà chargé reste en place.
            let _ = self.requests.send([x, y]);
        }
    }

    /// Prochain événement prêt, s'il y en a un.
    pub fn poll(&mut self) -> Option<StreamEvent> {
        self.events.try_recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meshes_are_valid_and_light() {
        for k in build_kinds() {
            let far = k.far.as_ref().map(|(m, _)| m);
            for (label, m) in [("proche", Some(&k.mesh)), ("lointain", far)] {
                let Some(m) = m else { continue };
                assert!(!m.indices.is_empty(), "{} ({label}) est vide", k.name);
                assert_eq!(m.indices.len() % 3, 0);
                assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
                // (Les bâtiments ont leur propre budget, dans `buildings`.)
                assert!(
                    m.indices.len() / 3 <= 340 || k.name == "bâtiment",
                    "{} ({label}) : {} triangles",
                    k.name,
                    m.indices.len() / 3
                );
                // Le rayon déclaré englobe bien le mesh (boîtes de culling).
                for v in &m.vertices {
                    let r = Vec3::from(v.pos).length();
                    assert!(r <= k.radius, "{} ({label}) dépasse son rayon : {r:.0} > {}", k.name, k.radius);
                }
            }
            if let Some((far, _)) = &k.far {
                assert!(far.indices.len() < k.mesh.indices.len(), "{} : LOD pas plus léger", k.name);
            }
        }
    }

    #[test]
    fn icosphere_counts() {
        assert_eq!(icosphere(0).1.len(), 20);
        let (v, f) = icosphere(1);
        assert_eq!((v.len(), f.len()), (42, 80));
    }

    fn generator() -> Generator {
        // Grille d'ensemble réduite : le décor n'utilise que le relief exact.
        let mut meta = q3_terrain::TerrainMeta::reunion_default();
        meta.width /= 8;
        meta.height /= 8;
        meta.units_per_sample *= 8.0;
        Generator::new(Arc::new(q3_terrain::synth::synthesize(meta)))
    }

    /// Tous les secteurs de `tier` dans un carré de `radius` autour du POI.
    fn around(g: &Generator, poi: &str, tier: Tier, radius: f32) -> SectorContent {
        let p = g.terrain.pois().iter().find(|p| p.name == poi).unwrap();
        let s = tier.sector_size();
        let mut all = SectorContent::default();
        for cy in ((p.y - radius) / s).floor() as i32..=((p.y + radius) / s).floor() as i32 {
            for cx in ((p.x - radius) / s).floor() as i32..=((p.x + radius) / s).floor() as i32 {
                let c = g.sector(tier, cx, cy);
                all.instances.extend(c.instances);
                all.colliders.extend(c.colliders);
                all.boxes.extend(c.boxes);
            }
        }
        all
    }

    fn count(c: &SectorContent, kinds: &[u16]) -> usize {
        c.instances.iter().filter(|(k, _)| kinds.contains(k)).count()
    }

    #[test]
    fn scatter_respects_biomes() {
        let g = generator();
        let names: Vec<&str> = build_kinds().iter().map(|k| k.name).collect();
        let check = |c: &SectorContent| {
            for (k, inst) in &c.instances {
                let name = names[*k as usize];
                let alt = (g.terrain.height_at(inst.pos[0], inst.pos[1]) - g.sea) / g.scale;
                assert!(alt > 0.1, "{name} posé dans l'eau");
                match *k {
                    K_PALM | K_FILAO => assert!(alt < 61.0, "cocotier/filao à {alt:.0} d'altitude"),
                    K_VACOA => assert!(alt < 46.0, "vacoa loin de la côte : {alt:.0}"),
                    K_BAMBOO => assert!(alt > 39.0 && alt < 481.0, "bambou hors des Bas : {alt:.0}"),
                    K_FERN => assert!(alt > 290.0, "fanjan trop bas : {alt:.0}"),
                    K_TAMARIN => assert!(alt > 420.0, "tamarin trop bas : {alt:.0}"),
                    _ => {}
                }
                // Rien de solide sur la chaussée ni dans le lit d'une rivière.
                if ![K_GRASS, K_CANE, K_FLOWER_GOLD, K_FLOWER_PINK, K_UNDERFERN].contains(k) {
                    assert!(
                        g.terrain.feature_at(inst.pos[0], inst.pos[1]).abs() <= 0.09,
                        "{name} posé sur une route ou une rivière"
                    );
                }
            }
        };
        // Lagon : cocotiers et filaos.
        let beach = around(&g, "L'Hermitage", Tier::Tree, 9_000.0);
        check(&beach);
        assert!(count(&beach, &[K_PALM, K_FILAO]) > 20, "pas de cocotiers au lagon");
        // Forêt d'altitude : tamarins et fanjans.
        let wood = around(&g, "Forêt de Bélouve", Tier::Tree, 9_000.0);
        check(&wood);
        assert!(count(&wood, &[K_TAMARIN]) > 20, "pas de tamarins à Bélouve");
        let ferns = around(&g, "Forêt de Bélouve", Tier::Shrub, 4_000.0);
        check(&ferns);
        assert!(count(&ferns, &[K_FERN]) > 20, "pas de fanjans à Bélouve");
        // Chaque arbre est un obstacle.
        assert_eq!(wood.colliders.len(), wood.instances.len());
        // Herbe dans les Bas.
        let grass = around(&g, "Le Tampon", Tier::Ground, 1_500.0);
        check(&grass);
        assert!(count(&grass, &[K_GRASS, K_CANE]) > 500);
    }

    /// Les espèces de détail poussent bien quelque part sur l'île.
    /// Part des lignes de vue d'homme à homme, longues de `range`, que la
    /// végétation laisse libres autour d'un lieu. Seules comptent celles
    /// que le relief n'arrête pas.
    fn clear_sightlines(g: &Generator, poi: &str, range: f32) -> f32 {
        let p = g.terrain.pois().iter().find(|p| p.name == poi).unwrap();
        let kinds = build_kinds();
        // Masse opaque de chaque type entre le sol et 130 u : 70 % de
        // l'emprise du modèle (le feuillage n'est pas plein).
        let width = |k: u16, scale: f32, z: f32| {
            let m = &kinds[k as usize].mesh;
            m.vertices
                .iter()
                .filter(|v| (v.pos[2] * scale - z).abs() < 14.0)
                .map(|v| (v.pos[0].powi(2) + v.pos[1].powi(2)).sqrt() * scale * 0.7)
                .fold(0.0, f32::max)
        };
        let area = 1_500.0;
        let mut masses: Vec<([f32; 3], u16, f32)> = Vec::new();
        for (tier, tall) in [(Tier::Tree, true), (Tier::Shrub, true), (Tier::Ground, false)] {
            let r = area + range;
            g.for_each_in(tier, [p.x - r, p.y - r], [p.x + r, p.y + r], |o| {
                if tall || o.kind == K_CANE || o.kind == K_UNDERFERN {
                    masses.push((o.inst.pos, o.kind, o.inst.scale));
                }
            });
        }
        let mut rng = Rng::new(3, 5, 7);
        let (mut open, mut total) = (0, 0);
        for _ in 0..4_000 {
            let (x, y) = (p.x + rng.range(-area, area), p.y + rng.range(-area, area));
            let a = rng.range(0.0, std::f32::consts::TAU);
            let (dx, dy) = (a.cos(), a.sin());
            let h = |x: f32, y: f32| g.terrain.height_at(x, y);
            let (za, zb) = (h(x, y) + 64.0, h(x + dx * range, y + dy * range) + 48.0);
            let over = |t: f32| za + (zb - za) * t;
            if (1..40).any(|i| {
                let t = i as f32 / 40.0;
                over(t) < h(x + dx * range * t, y + dy * range * t) + 4.0
            }) {
                continue;
            }
            total += 1;
            let blocked = masses.iter().any(|&(at, k, scale)| {
                let (ox, oy) = (at[0] - x, at[1] - y);
                let d = ox * dx + oy * dy;
                let off = (ox * dy - oy * dx).abs();
                d > 30.0 && d < range - 30.0 && off < 400.0 && {
                    let z = over(d / range) - at[2];
                    z < kinds[k as usize].radius * scale && off < width(k, scale, z)
                }
            });
            open += usize::from(!blocked);
        }
        open as f32 / total.max(1) as f32
    }

    /// L'île se joue au fusil de précision : à 1 500 u, la végétation
    /// laisse libres la plupart des tirs, sauf au cœur de la grande forêt.
    #[test]
    fn sniper_sightlines_stay_open() {
        let g = generator();
        for (poi, least) in [("Cilaos", 0.70), ("Le Tampon", 0.60), ("L'Hermitage", 0.60), ("Forêt de Bélouve", 0.20)] {
            let open = clear_sightlines(&g, poi, 1_500.0);
            println!("{poi} : {:.0} % de tirs dégagés", open * 100.0);
            assert!(open >= least, "{poi} : {:.0} % de tirs dégagés seulement", open * 100.0);
        }
    }

    /// Ville bâtie : rien ne pousse dans les maisons, et l'on peut y entrer.
    #[test]
    fn towns_are_built_and_clear_of_plants() {
        let g = generator();
        for (poi, least) in [("Saint-Denis", 60), ("Hell-Bourg", 4), ("L'Hermitage", 5)] {
            let town = around(&g, poi, Tier::Building, 6_000.0);
            let n = town.instances.iter().filter(|(k, _)| *k >= K_BUILD).count();
            println!("{poi} : {n} bâtiments, {} murs", town.boxes.len());
            assert!(n >= least && town.boxes.len() > n * 20, "{poi} : {n} bâtiments");
            assert!(town.boxes.iter().all(|b| b.min.cmplt(b.max).all()));
        }
        let trees = around(&g, "Saint-Denis", Tier::Tree, 4_000.0);
        assert!(trees.colliders.iter().all(|c| g.terrain.building_over(c.x, c.y, 149.0).is_none()));
    }

    #[test]
    fn detail_species_grow_somewhere() {
        let g = generator();
        let mut seen = [0usize; 5];
        let mut tally = |c: &SectorContent| {
            for (i, k) in [K_FLOWER_GOLD, K_FLOWER_PINK, K_UNDERFERN, K_BAMBOO, K_VACOA].iter().enumerate() {
                seen[i] += count(c, &[*k]);
            }
        };
        for poi in ["Le Tampon", "Forêt de Bélouve", "L'Hermitage"] {
            tally(&around(&g, poi, Tier::Ground, 2_500.0));
            tally(&around(&g, poi, Tier::Shrub, 9_000.0));
        }
        println!("fleurs d'or {}, roses {}, fougères {}, bambous {}, vacoas {}", seen[0], seen[1], seen[2], seen[3], seen[4]);
        assert!(seen.iter().all(|&n| n > 10), "espèce absente : {seen:?}");
    }

    #[test]
    fn sectors_are_deterministic_and_tile_exactly() {
        let g = generator();
        let p = g.terrain.pois().iter().find(|p| p.name == "Le Tampon").unwrap();
        let s = Tier::Tree.sector_size();
        let (cx, cy) = ((p.x / s).floor() as i32, (p.y / s).floor() as i32);
        let (a, b) = (g.sector(Tier::Tree, cx, cy), g.sector(Tier::Tree, cx, cy));
        assert!(!a.instances.is_empty());
        assert_eq!(a.instances.len(), b.instances.len());
        assert!(a.instances.iter().zip(&b.instances).all(|(x, y)| x.0 == y.0 && x.1.pos == y.1.pos));
        // Chaque arbre est dans son secteur, à un demi-pas de jitter près.
        let half = Tier::Tree.step() * 0.5;
        for (_, inst) in &a.instances {
            assert!(inst.pos[0] >= cx as f32 * s - half && inst.pos[0] < (cx + 1) as f32 * s + half);
            assert!(inst.pos[1] >= cy as f32 * s - half && inst.pos[1] < (cy + 1) as f32 * s + half);
        }
        // Clés de secteur distinctes, y compris en coordonnées négatives.
        let keys = [
            sector_key(Tier::Tree, cx, cy),
            sector_key(Tier::Tree, -cx, cy),
            sector_key(Tier::Tree, cx, -cy),
            sector_key(Tier::Shrub, cx, cy),
            sector_key(Tier::Tree, cx + 1, cy),
        ];
        for (i, k) in keys.iter().enumerate() {
            assert!(keys[i + 1..].iter().all(|o| o != k));
        }
    }

    #[test]
    fn canopy_follows_the_forests() {
        let g = generator();
        let at = |name: &str| {
            let p = g.terrain.pois().iter().find(|p| p.name == name).unwrap();
            g.canopy(p.x, p.y, &g.ground(p.x, p.y))
        };
        // Le plateau de Bélouve est à la limite haute des arbres : le
        // couvert y est clairsemé au point même, dense sur ses flancs.
        let p = g.terrain.pois().iter().find(|p| p.name == "Forêt de Bélouve").unwrap();
        let mut densest = 0.0_f32;
        for j in -6..=6 {
            for i in -6..=6 {
                let (x, y) = (p.x + i as f32 * 1500.0, p.y + j as f32 * 1500.0);
                densest = densest.max(g.canopy(x, y, &g.ground(x, y)));
            }
        }
        assert!(densest > 0.6, "Bélouve : {densest}");
        // Ni forêt au sommet, ni en mer.
        assert_eq!(at("Piton des Neiges"), 0.0);
        assert_eq!(g.canopy(143_000.0, 0.0, &g.ground(143_000.0, 0.0)), 0.0);
    }

    #[test]
    fn shade_falls_under_trees() {
        let g = generator();
        let p = g.terrain.pois().iter().find(|p| p.name == "Le Tampon").unwrap();
        let stamps = g.shade_stamps([p.x - 1500.0, p.y - 1500.0], [p.x + 1500.0, p.y + 1500.0]);
        assert!(stamps.len() > 20, "presque aucune ombre : {}", stamps.len());
        for [_, _, r, density] in &stamps {
            assert!(*r >= 11.0 && *r < 200.0 * TREE_SIZE && *density > 0.3 && *density < 0.95);
        }
        // Rien au large.
        assert!(g.shade_stamps([140_000.0, 0.0], [141_000.0, 1000.0]).is_empty());
    }

    #[test]
    fn stream_loads_then_unloads_sectors() {
        let g = generator();
        let p = g.terrain.pois().iter().find(|p| p.name == "Le Tampon").unwrap();
        let (x, y) = (p.x, p.y);
        let mut stream = SceneryStream::spawn(Arc::new(g));
        // Attend `want` événements du type voulu (60 s au plus).
        let wait = |stream: &mut SceneryStream, removals: bool, want: usize| {
            let t0 = std::time::Instant::now();
            let mut seen = 0;
            while seen < want && t0.elapsed().as_secs() < 60 {
                match stream.poll() {
                    Some(StreamEvent::Add { .. }) if !removals => seen += 1,
                    Some(StreamEvent::Remove { .. }) if removals => seen += 1,
                    Some(_) => {}
                    None => std::thread::sleep(std::time::Duration::from_millis(5)),
                }
            }
            seen
        };
        stream.follow(x, y);
        assert_eq!(wait(&mut stream, false, 30), 30, "secteurs non chargés");
        // Téléportation au large : ce qui était chargé est retiré.
        stream.follow(x + 100_000.0, y);
        assert_eq!(wait(&mut stream, true, 30), 30, "secteurs non retirés");
    }
}
