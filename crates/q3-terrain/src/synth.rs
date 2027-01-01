//! Générateur procédural de l'île de la Réunion — utilisé quand aucun
//! DEM réel (`assets/maps/br_reunion.r16`) n'est présent sur disque.
//!
//! Le relief n'est pas un bruit quelconque : il est **calé sur les POI
//! réels** de [`crate::poi::reunion_pois`].
//!
//! * Le **trait de côte** passe par les villes et plages côtières (toutes
//!   les villes sont donc sur la terre ferme, les plages au bord de l'eau).
//! * Le **lagon** de l'ouest (Saint-Gilles → Saint-Leu, L'Étang-Salé,
//!   Saint-Pierre) est un plateau peu profond fermé par une barrière de
//!   corail ; ailleurs le fond plonge directement.
//! * Les deux **massifs** : Piton des Neiges (point culminant) et Piton de
//!   la Fournaise (cône + cratère sommital dans la caldeira de l'Enclos,
//!   ouverte vers l'est sur les Grandes Pentes).
//! * Les trois **cirques** (Mafate, Cilaos, Salazie) creusés autour du
//!   Piton des Neiges, bordés de remparts.
//! * Des **ravines** radiales qui entaillent les pentes jusqu'à la mer ;
//!   une sur deux porte une **rivière** (cf. [`Terrain::feature`]).
//! * Un réseau de **routes** : la route du littoral qui fait le tour de
//!   l'île, la route des Plaines qui la traverse, et les routes des
//!   cirques et du volcan.
//!
//! Les 5 M d'échantillons sont calculés en parallèle (`std::thread::scope`)
//! et le résultat est entièrement déterministe.

use crate::metadata::TerrainMeta;
use crate::poi::{Poi, PoiKind};
use crate::Terrain;

/// Nombre de secteurs angulaires du profil de côte.
const COAST_BINS: usize = 720;
/// Rayon des remparts de la caldeira de la Fournaise (unités monde).
const ENCLOS_RADIUS: f32 = 2300.0;
/// Nombre de ravines autour de l'île (entier : pas de couture à l'ouest).
const RAVINES: f32 = 44.0;
/// Distance de la route du littoral au trait de côte.
const COAST_ROAD_INLAND: f32 = 400.0;
/// Routes de l'intérieur : suites de POI reliés dans l'ordre.
const INLAND_ROADS: &[&[&str]] = &[
    // Route des Plaines : traverse l'île du sud-ouest au nord-est.
    &["Saint-Pierre", "Le Tampon", "Plaine des Cafres", "Plaine des Palmistes", "Saint-Benoit"],
    &["Plaine des Cafres", "Piton de la Fournaise"],
    &["Saint-Louis", "Cilaos"],
    &["Saint-André", "Salazie", "Hell-Bourg"],
    &["Saint-Paul", "Maïdo"],
];

// ─── Bruits ────────────────────────────────────────────────────────────

/// Hash entier → `[0, 1[`.
pub fn hash(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x85EB_CA6B)
        ^ (iy as u32).wrapping_mul(0xC2B2_AE35)
        ^ seed.wrapping_mul(0x27D4_EB2F);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

/// Value noise `[0, 1]` à interpolation quintique (pas de plis visibles).
pub fn vnoise(x: f32, y: f32, seed: u32) -> f32 {
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let (ix, iy) = (x0 as i32, y0 as i32);
    let a = hash(ix, iy, seed);
    let b = hash(ix + 1, iy, seed);
    let c = hash(ix, iy + 1, seed);
    let d = hash(ix + 1, iy + 1, seed);
    let l0 = a + (b - a) * ux;
    let l1 = c + (d - c) * ux;
    l0 + (l1 - l0) * uy
}

/// Bruit fractal `[0, 1]`.
pub fn fbm(x: f32, y: f32, seed: u32, octaves: u32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 0.5, 1.0, 0.0);
    for o in 0..octaves {
        sum += vnoise(x * freq, y * freq, seed.wrapping_add(o * 101)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

/// Bruit « crêtes » `[0, 1]` — arêtes vives façon relief volcanique jeune.
fn ridged(x: f32, y: f32, seed: u32, octaves: u32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 0.5, 1.0, 0.0);
    for o in 0..octaves {
        let n = vnoise(x * freq, y * freq, seed.wrapping_add(o * 59));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        sum += r * r * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.1;
    }
    sum / norm
}

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fenêtre angulaire lisse : 1 au centre, 0 au-delà de `half_width` (degrés).
fn ang_window(theta_deg: f32, center_deg: f32, half_width: f32) -> f32 {
    let mut d = (theta_deg - center_deg).abs() % 360.0;
    if d > 180.0 {
        d = 360.0 - d;
    }
    1.0 - smoothstep(half_width * 0.6, half_width, d)
}

/// Littoral de la Réunion en `n` points (unités monde), dans le sens
/// trigonométrique depuis l'est : sert aux cartes dessinées par le menu.
pub fn reunion_coast(n: usize) -> Vec<(f32, f32)> {
    let island = Ctx::new(&TerrainMeta::reunion_default());
    (0..n)
        .map(|i| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            let r = island.coast_radius(a) * island.scale;
            (a.cos() * r, a.sin() * r)
        })
        .collect()
}

// ─── Profil de côte ────────────────────────────────────────────────────

/// Un POI est-il posé sur le littoral ?
fn is_coastal(p: &Poi) -> bool {
    match p.kind {
        PoiKind::Beach | PoiKind::Industrial | PoiKind::Airport | PoiKind::City => true,
        // Villes des Hauts : loin de la mer.
        PoiKind::Town => p.name != "Le Tampon" && p.name != "Hell-Bourg",
        _ => false,
    }
}

/// Rayon de la côte par secteur angulaire (centre de carte = origine).
fn coast_profile(pois: &[Poi], max_x: f32, max_y: f32) -> Vec<f32> {
    // Ancres : (angle en bins, rayon de côte).
    let mut anchors: Vec<(f32, f32)> = pois
        .iter()
        .filter(|p| is_coastal(p))
        .map(|p| {
            let d = (p.x * p.x + p.y * p.y).sqrt();
            // Une plage est AU bord de l'eau ; une ville un peu en retrait.
            let margin = if p.kind == PoiKind::Beach { 260.0 } else { 650.0 };
            let bin = p.y.atan2(p.x).rem_euclid(std::f32::consts::TAU)
                / std::f32::consts::TAU
                * COAST_BINS as f32;
            (bin, d + margin)
        })
        .collect();
    if anchors.len() < 3 {
        // Carte sans POI côtiers : île elliptique par défaut.
        return (0..COAST_BINS)
            .map(|i| {
                let a = i as f32 / COAST_BINS as f32 * std::f32::consts::TAU;
                let (ex, ey) = (max_x * 0.8, max_y * 0.8);
                ex * ey / ((ey * a.cos()).powi(2) + (ex * a.sin()).powi(2)).sqrt()
            })
            .collect();
    }
    anchors.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Interpolation linéaire circulaire entre ancres.
    let n = anchors.len();
    let mut prof = vec![0.0_f32; COAST_BINS];
    for (i, slot) in prof.iter_mut().enumerate() {
        let b = i as f32;
        let next = anchors.iter().position(|a| a.0 > b).unwrap_or(0);
        let prev = (next + n - 1) % n;
        let (b0, r0) = anchors[prev];
        let (b1, r1) = anchors[next];
        let span = (b1 - b0).rem_euclid(COAST_BINS as f32).max(1e-3);
        let t = ((b - b0).rem_euclid(COAST_BINS as f32) / span).clamp(0.0, 1.0);
        *slot = r0 + (r1 - r0) * t;
    }
    // Lissage (±6°) pour arrondir les angles du polygone.
    for _ in 0..3 {
        let src = prof.clone();
        for (i, slot) in prof.iter_mut().enumerate() {
            let mut s = 0.0;
            for k in -12i32..=12 {
                s += src[(i as i32 + k).rem_euclid(COAST_BINS as i32) as usize];
            }
            *slot = s / 25.0;
        }
    }
    // Le lissage ne doit noyer personne : on ré-impose chaque ancre, et
    // on garde 1500u de terre autour des POI de l'intérieur.
    let bins_per_deg = COAST_BINS as f32 / 360.0;
    let mut enforce = |bin: f32, radius: f32, half_deg: f32| {
        let hw = (half_deg * bins_per_deg) as i32;
        for k in -hw..=hw {
            let w = 1.0 - (k as f32 / hw as f32).abs();
            let i = (bin as i32 + k).rem_euclid(COAST_BINS as i32) as usize;
            prof[i] = prof[i].max(radius * (0.9 + 0.1 * w));
        }
    };
    for &(bin, r) in &anchors {
        enforce(bin, r, 5.0);
    }
    for p in pois.iter().filter(|p| !is_coastal(p)) {
        let d = (p.x * p.x + p.y * p.y).sqrt();
        let bin = p.y.atan2(p.x).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU
            * COAST_BINS as f32;
        enforce(bin, d + 1500.0, 10.0);
    }
    // Rester dans la carte (350u d'eau au minimum avant le bord).
    for (i, slot) in prof.iter_mut().enumerate() {
        let a = i as f32 / COAST_BINS as f32 * std::f32::consts::TAU;
        let lim_x = (max_x - 350.0) / a.cos().abs().max(1e-3);
        let lim_y = (max_y - 350.0) / a.sin().abs().max(1e-3);
        *slot = slot.min(lim_x).min(lim_y);
    }
    prof
}

// ─── Contexte de génération ────────────────────────────────────────────

struct Bowl {
    x: f32,
    y: f32,
    radius: f32,
    floor: f32,
}

struct Urban {
    x: f32,
    y: f32,
    radius: f32,
}

struct Ctx {
    /// Échelle du monde (cf. [`TerrainMeta::world_scale`]). Le contexte
    /// travaille toujours en coordonnées 1/10 ; seules les largeurs qui
    /// ne doivent PAS grandir avec le monde (chaussée, lit de rivière,
    /// plage, pâté de maisons) en dépendent.
    scale: f32,
    coast: Vec<f32>,
    sea: f32,
    z_max: f32,
    neiges: (f32, f32),
    fournaise: (f32, f32),
    cirques: Vec<Bowl>,
    urbans: Vec<Urban>,
    /// Segments `[ax, ay, bx, by]` des routes de l'intérieur.
    roads: Vec<[f32; 4]>,
}

impl Ctx {
    fn new(meta: &TerrainMeta) -> Self {
        // Tout est ramené au 1/10 : POI, emprise et altitudes.
        let scale = meta.world_scale.max(1.0);
        let pois: Vec<Poi> = meta
            .pois
            .iter()
            .map(|p| Poi { x: p.x / scale, y: p.y / scale, radius: p.radius / scale, ..p.clone() })
            .collect();
        let find = |name: &str, def: (f32, f32)| {
            pois.iter().find(|p| p.name == name).map_or(def, |p| (p.x, p.y))
        };
        let max_x = meta.width as f32 * meta.units_per_sample * 0.5 / scale;
        let max_y = meta.height as f32 * meta.units_per_sample * 0.5 / scale;
        let cirques = pois
            .iter()
            .filter(|p| p.kind == PoiKind::Cirque)
            .map(|p| {
                let (radius, floor) = match p.name.as_str() {
                    "Mafate" => (1800.0, 400.0),
                    "Cilaos" => (1300.0, 470.0),
                    "Salazie" => (1900.0, 330.0),
                    _ => (p.radius * 2.5, 300.0),
                };
                Bowl { x: p.x, y: p.y, radius, floor }
            })
            .collect();
        let urbans = pois
            .iter()
            .filter(|p| {
                matches!(
                    p.kind,
                    PoiKind::City | PoiKind::Town | PoiKind::Industrial | PoiKind::Airport
                )
            })
            .map(|p| Urban { x: p.x, y: p.y, radius: p.radius })
            .collect();
        let mut roads = Vec::new();
        for route in INLAND_ROADS {
            let stops: Vec<(f32, f32)> = route
                .iter()
                .filter_map(|name| pois.iter().find(|p| p.name == *name))
                .map(|p| (p.x, p.y))
                .collect();
            for pair in stops.windows(2) {
                roads.push([pair[0].0, pair[0].1, pair[1].0, pair[1].1]);
            }
        }
        Self {
            roads,
            scale,
            coast: coast_profile(&pois, max_x, max_y),
            sea: meta.water_level,
            z_max: meta.water_level + (meta.z_max - meta.water_level) / scale,
            neiges: find("Piton des Neiges", (-2450.0, 710.0)),
            fournaise: find("Piton de la Fournaise", (7150.0, -5740.0)),
            cirques,
            urbans,
        }
    }

    /// Rayon de la côte dans la direction `theta` (radians).
    fn coast_radius(&self, theta: f32) -> f32 {
        let f = theta.rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU
            * COAST_BINS as f32;
        let i0 = (f as usize) % COAST_BINS;
        let i1 = (i0 + 1) % COAST_BINS;
        let t = f.fract();
        self.coast[i0] + (self.coast[i1] - self.coast[i0]) * t
    }

    /// Poids `[0, 1]` de route en `(x, y)` ; `d_coast` = distance lissée
    /// au trait de côte. `widen` > 0 épaissit le ruban (vue lointaine)
    /// et l'estompe d'autant.
    fn road_weight(&self, x: f32, y: f32, d_coast: f32, widen: f32) -> f32 {
        // Demi-largeur de chaussée : 18–36u au 1/10, 40–80u à l'échelle
        // réelle (une route ne s'élargit pas avec le monde).
        let (e0, base) = if self.scale > 1.0 { (40.0 / self.scale, 80.0 / self.scale) } else { (18.0, 36.0) };
        let (e0, e1) = (e0.max(widen * 0.6), base.max(widen * 1.2));
        let mut w = 1.0 - smoothstep(e0, e1, (d_coast - COAST_ROAD_INLAND).abs());
        // Les routes de l'intérieur serpentent : on déforme le plan.
        let wx = x + (fbm(x * 0.0011, y * 0.0011, 131, 2) - 0.5) * 420.0;
        let wy = y + (fbm(x * 0.0011, y * 0.0011, 137, 2) - 0.5) * 420.0;
        for &[ax, ay, bx, by] in &self.roads {
            let (abx, aby) = (bx - ax, by - ay);
            let t = (((wx - ax) * abx + (wy - ay) * aby) / (abx * abx + aby * aby).max(1.0))
                .clamp(0.0, 1.0);
            let dist = ((wx - ax - abx * t).powi(2) + (wy - ay - aby * t).powi(2)).sqrt();
            w = w.max(1.0 - smoothstep(e0, e1, dist));
        }
        w * (base / e1).sqrt()
    }

    /// Hauteur monde, splat `[roche, sable, végétation, urbain]` et tracé
    /// au sol (`> 0` route, `< 0` rivière) en `(x, y)`, plus le tracé
    /// **tel qu'il doit être dessiné** sur une grille de pas `widen` (0 = exact) : un ruban plus
    /// fin que la maille y serait haché en pointillés, on l'épaissit donc
    /// à la taille de la maille en l'estompant. Le relief, lui, ne
    /// dépend jamais de `widen`.
    fn sample_lod(&self, x: f32, y: f32, widen: f32) -> (f32, [u8; 4], i8, i8) {
        let r = (x * x + y * y).sqrt();
        let theta = y.atan2(x);
        let theta_deg = theta.to_degrees();
        let coast_r = self.coast_radius(theta);

        // Très au large : fond plat, aucun bruit à calculer.
        if r - coast_r > 2200.0 {
            return (self.sea - 150.0, [60, 195, 0, 0], 0, 0);
        }

        // Distance signée à la côte (> 0 = terre), festonnée par un bruit
        // qui dessine caps et criques.
        let d_smooth = coast_r - r + (fbm(x * 0.0016, y * 0.0016, 7, 3) - 0.5) * 380.0;
        let d = d_smooth + (vnoise(x * 0.008, y * 0.008, 9) - 0.5) * 60.0;

        // Lagons : côte ouest (Boucan → Saint-Leu), L'Étang-Salé, Saint-Pierre.
        let lagoon = ang_window(theta_deg, 176.0, 24.0)
            .max(ang_window(theta_deg, -140.0, 7.0))
            .max(ang_window(theta_deg, -104.0, 6.0));
        // Côtes sauvages à falaises de basalte : sud et est.
        let wild = ang_window(theta_deg, -55.0, 50.0).max(ang_window(theta_deg, 20.0, 30.0))
            * (1.0 - lagoon);

        // ── Mer ──
        if d <= 0.0 {
            let s = -d;
            let open = -(150.0 * (1.0 - (-s / 320.0).exp())) - 2.0;
            let z = if lagoon > 0.0 {
                // Plateau sableux, barrière de corail, puis tombant.
                let shelf = -3.0 - 9.0 * smoothstep(0.0, 140.0, s)
                    + (vnoise(x * 0.01, y * 0.01, 31) - 0.5) * 4.0;
                let crest = (-((s - 720.0) / 70.0).powi(2)).exp();
                let inner = shelf + (-1.5 - shelf) * crest;
                let outer = -2.0 - 150.0 * (1.0 - (-(s - 780.0).max(0.0) / 260.0).exp());
                let lag = if s < 780.0 { inner } else { outer };
                open + (lag - open) * lagoon
            } else {
                open
            };
            let sand = if lagoon > 0.3 { 235 } else { 120 };
            return (self.sea + z, [255 - sand, sand, 0, 0], 0, 0);
        }

        // ── Terre ──
        // Bouclier : la pente monte depuis le littoral.
        let mut z = 470.0 * (1.0 - (-d / 3800.0).exp());
        let fall = |dist: f32, radius: f32| {
            let u = (dist / radius).min(1.0);
            (1.0 - u * u).powi(2)
        };
        let dn = ((x - self.neiges.0).powi(2) + (y - self.neiges.1).powi(2)).sqrt();
        let df = ((x - self.fournaise.0).powi(2) + (y - self.fournaise.1).powi(2)).sqrt();
        z += 770.0 * fall(dn, 6500.0) + 640.0 * fall(df, 5600.0);

        // Emprise urbaine : terrain adouci sous les villes.
        let mut urban_w = 0.0_f32;
        for u in &self.urbans {
            let du = ((x - u.x).powi(2) + (y - u.y).powi(2)).sqrt();
            urban_w = urban_w.max(1.0 - smoothstep(u.radius * 0.55, u.radius * 1.25, du));
        }

        // Cirques : cuvettes à fond vallonné, bordées de remparts.
        let mut cirque = 0.0_f32;
        let mut cirque_floor = 0.0_f32;
        let rim_noise = (fbm(x * 0.0011, y * 0.0011, 41, 3) - 0.5) * 520.0;
        for b in &self.cirques {
            let db = ((x - b.x).powi(2) + (y - b.y).powi(2)).sqrt() + rim_noise;
            let w = 1.0 - smoothstep(b.radius * 0.80, b.radius, db);
            if w > cirque {
                cirque = w;
                cirque_floor = b.floor;
            }
        }
        // Le sommet du Piton des Neiges domine les cirques : on l'épargne.
        cirque *= smoothstep(450.0, 1100.0, dn);

        let road = self.road_weight(x, y, d_smooth, 0.0);
        // Au 1/10 la route franchit les ravines sur un remblai ; à
        // l'échelle réelle elle épouse le relief (un remblai de 80u de
        // large y serait un mur).
        let fill = if self.scale > 1.0 { 0.0 } else { road };

        // Ravines radiales (44 autour de l'île), plus marquées à mi-pente.
        // La route les franchit sur un remblai (pas d'entaille sous elle).
        let warp = fbm(x * 0.00045, y * 0.00045, 53, 2) * 1.6;
        let phase = theta * (RAVINES / std::f32::consts::TAU) + warp;
        let v = ((phase.rem_euclid(1.0)) * 2.0 - 1.0).abs();
        let ravine = (1.0 - smoothstep(0.0, 0.42, v))
            * smoothstep(250.0, 2400.0, d)
            * (1.0 - smoothstep(700.0, 1050.0, z))
            * (1.0 - urban_w * 0.85)
            * (1.0 - fill);
        z -= ravine * (40.0 + z * 0.16);

        // Relief de détail : collines + crêtes, plus rugueux en altitude.
        let calm = smoothstep(0.0, 520.0, d) * (1.0 - urban_w * 0.8) * (1.0 - fill * 0.6);
        let hills = (fbm(x * 0.0013, y * 0.0013, 61, 5) - 0.5) * 2.0;
        let crests = ridged(x * 0.0007, y * 0.0007, 67, 4);
        z += calm * (hills * (16.0 + z * 0.10) + (crests - 0.4) * z * 0.16);

        if cirque > 0.0 {
            let floor = cirque_floor
                + (fbm(x * 0.0022, y * 0.0022, 71, 4) - 0.5) * 170.0
                + ridged(x * 0.0015, y * 0.0015, 73, 3) * 60.0;
            // Un cirque ne remonte jamais le terrain existant.
            z += (floor.min(z) - z) * cirque;
        }

        // Fournaise : caldeira de l'Enclos (ouverte à l'est), cône, cratère.
        let mut lava = 0.0_f32;
        if df < ENCLOS_RADIUS * 1.6 {
            let to_east = ang_window(
                (y - self.fournaise.1).atan2(x - self.fournaise.0).to_degrees(),
                -10.0,
                55.0,
            );
            let enclos_edge = df + (vnoise(x * 0.002, y * 0.002, 81) - 0.5) * 260.0;
            let inside = 1.0 - smoothstep(ENCLOS_RADIUS * 0.93, ENCLOS_RADIUS, enclos_edge);
            // Rempart = marche de 110u, effacée côté est (Grandes Pentes).
            z -= 110.0 * inside * (1.0 - to_east * 0.9);
            let cone = (1.0 - df / 950.0).max(0.0).powf(1.25) * 240.0;
            let crater = (1.0 - smoothstep(110.0, 250.0, df)) * 135.0;
            z += cone - crater;
            lava = inside.max(to_east * smoothstep(ENCLOS_RADIUS * 1.6, ENCLOS_RADIUS, df));
        }
        // Coulées du Grand Brûlé : de la caldeira jusqu'à la mer, vers l'est.
        {
            let fx = x - self.fournaise.0;
            let fy = y - self.fournaise.1;
            if fx > 0.0 {
                let width = 900.0 + fx * 0.28;
                let flow_axis = fy + fx * 0.18 + (fbm(x * 0.0009, y * 0.0009, 87, 2) - 0.5) * 900.0;
                lava = lava.max(1.0 - smoothstep(width * 0.6, width, flow_axis.abs()));
            }
        }

        // Falaises littorales des côtes sauvages.
        z += 26.0 * wild * smoothstep(0.0, 70.0, d);

        // Rivières : une ravine sur deux porte un cours d'eau, du pied
        // des hauts jusqu'à la mer. Le lit s'élargit vers l'aval (le
        // secteur angulaire s'ouvre avec le rayon).
        let has_river = hash(phase.floor() as i32, 0, 151) > 0.45;
        let rk = (3.0 / self.scale).min(1.0);
        let river = if has_river {
            (1.0 - smoothstep(0.030 * rk, 0.075 * rk, v))
                * (1.0 - smoothstep(520.0, 680.0, z))
                * (1.0 - lava)
                * (1.0 - cirque)
        } else {
            0.0
        };
        z -= 5.0 * river * (1.0 - road);

        // Seuil du rivage : 1,5u au-dessus de l'eau dans le monde final.
        let shore = 1.0 / self.scale;
        let z_rel = (z + 1.5 * shore).max(0.6 * shore);
        let z_world = (self.sea + z_rel).min(self.z_max);
        // La route passe en pont au-dessus de la rivière.
        let pack = |road: f32, river: f32| {
            if road > 0.05 {
                (road * 127.0) as i8
            } else {
                -((river * 127.0) as i8)
            }
        };
        let feature = pack(road, river);
        let drawn = if widen > 0.0 {
            // Largeur de maille exprimée en fraction du demi-secteur de ravine.
            let wv = widen / (std::f32::consts::PI * r / RAVINES).max(1.0);
            let hi = (0.075 * rk).max(wv * 1.2);
            let far_river = if river > 0.0 || has_river {
                (1.0 - smoothstep((0.030 * rk).max(wv * 0.6), hi, v))
                    * (1.0 - smoothstep(520.0, 680.0, z))
                    * (1.0 - lava)
                    * (1.0 - cirque)
                    * (0.075 * rk / hi).sqrt()
            } else {
                0.0
            };
            pack(self.road_weight(x, y, d_smooth, widen), far_river)
        } else {
            feature
        };

        // ── Splat ──
        // Plage : bande de sable de quelques mètres de dénivelé.
        let bk = if self.scale > 1.0 { 0.3 } else { 1.0 };
        let beach = (1.0 - smoothstep(7.0 * bk, 24.0 * bk, z_rel)) * (1.0 - smoothstep(260.0, 520.0, d));
        let sand_w = beach * (1.0 - wild * 0.9);
        let high = smoothstep(800.0, 1040.0, z_rel + hills * 60.0);
        let scree = smoothstep(0.62, 0.85, fbm(x * 0.003, y * 0.003, 91, 3))
            * smoothstep(350.0, 700.0, z_rel);
        let rock_w = high.max(lava).max(scree * 0.7).max(beach * wild);
        // Pas de sol urbain : ce sont des villes-jardins, l'herbe pousse
        // entre les maisons. Rues et bâtiments viennent de `town`, et le
        // relief est aplani sous eux (`urban_w`).
        let urban = 0.0_f32;
        let veg_w = ((1.0 - rock_w) * (1.0 - sand_w)).max(0.0);
        let total = rock_w + sand_w + veg_w + 1e-4;
        let scale = (1.0 - urban) * 255.0 / total;
        (
            z_world,
            [
                (rock_w * scale) as u8,
                (sand_w * scale) as u8,
                (veg_w * scale) as u8,
                (urban * 255.0) as u8,
            ],
            feature,
            drawn,
        )
    }
}

/// Sol en un point : altitude monde, splat `[roche, sable, végétation,
/// urbain]` et tracé (`> 0` route, `< 0` rivière).
#[derive(Debug, Clone, Copy)]
pub struct Ground {
    pub z: f32,
    pub splat: [u8; 4],
    pub feature: i8,
}

/// L'île comme **fonction** : le sol est calculable en tout point du
/// monde, sans grille. C'est ce qui permet l'échelle réelle (une grille
/// à 12u ferait 528 M d'échantillons) : le rendu et le décor n'évaluent
/// que ce qui entoure le joueur.
pub struct Island {
    ctx: Ctx,
    towns: crate::town::Towns,
}

impl Island {
    pub fn new(meta: &TerrainMeta) -> Self {
        let ctx = Ctx::new(meta);
        // (Lieux en coordonnées monde, comme partout hors de `Ctx`.)
        let towns = crate::town::Towns::new(&meta.pois, ctx.scale);
        Self { ctx, towns }
    }

    /// Rues et bâtiments des villes.
    pub fn towns(&self) -> &crate::town::Towns {
        &self.towns
    }

    /// Échelle du monde (1 = carte 1/10, 10 = échelle réelle).
    pub fn scale(&self) -> f32 {
        self.ctx.scale
    }

    /// Niveau de la mer.
    pub fn sea_level(&self) -> f32 {
        self.ctx.sea
    }

    pub fn height(&self, x: f32, y: f32) -> f32 {
        self.ground(x, y).z
    }

    pub fn ground(&self, x: f32, y: f32) -> Ground {
        self.ground_lod(x, y, 0.0)
    }

    /// Sol tel qu'il doit être maillé sur une grille de pas `spacing` :
    /// même relief que [`Self::ground`], mais routes et rivières
    /// épaissies à la taille de la maille (cf. `Ctx::sample_lod`) pour
    /// rester des lignes continues vues de loin.
    pub fn ground_lod(&self, x: f32, y: f32, spacing: f32) -> Ground {
        let mut g = self.natural(x, y, spacing);
        if self.ctx.scale > 1.0 && g.z > self.ctx.sea + 0.6 && self.towns.density(x, y) > 0.0 {
            g.z = self.towns.level(x, y, g.z, &|x, y| self.natural(x, y, 0.0), self.ctx.sea);
        }
        g
    }

    /// Le bâtiment de la parcelle `(i, j)`, s'il y en a un.
    pub fn lot(&self, i: i32, j: i32) -> Option<crate::town::Lot> {
        self.towns.lot(i, j, &|x, y| self.natural(x, y, 0.0), self.ctx.sea)
    }

    /// Sol d'avant les terrassements des villes.
    pub(crate) fn natural(&self, x: f32, y: f32, spacing: f32) -> Ground {
        let s = self.ctx.scale;
        // En dessous de 24u la maille dessine le tracé exact.
        let widen = if spacing > 24.0 { spacing * 0.75 / s } else { 0.0 };
        let (z, splat, mut feature, mut drawn) = self.ctx.sample_lod(x / s, y / s, widen);
        let alt = z - self.ctx.sea;
        // Rues des villes, par-dessus les routes de l'île.
        let town = if s > 1.0 && alt > 0.3 { self.towns.density(x, y) } else { 0.0 };
        if town > 0.0 {
            let lay = |f: i8, w: f32| if w > 0.05 { f.max((w * 127.0) as i8) } else { f };
            feature = lay(feature, self.towns.street(x, y, 0.0));
            drawn = lay(drawn, self.towns.street(x, y, if widen > 0.0 { spacing } else { 0.0 }));
        }
        // La mer garde ses profondeurs (lagon à gué, tombant à -150) ;
        // seule la terre est mise à l'échelle.
        if s <= 1.0 || alt <= 0.0 {
            return Ground { z, splat, feature: drawn };
        }
        // Relief de proximité : le générateur 1/10 ne descend pas sous
        // ~450u de longueur d'onde une fois agrandi. On ajoute bosses et
        // affleurements, estompés sur le rivage, le sable, les routes
        // et les villes.
        let w = |c: usize| splat[c] as f32 / 255.0;
        let road = feature.max(0) as f32 / 127.0;
        let amp = smoothstep(0.3, 3.0, alt) * (1.0 - 0.8 * w(3)) * (1.0 - road) * (1.0 - 0.7 * w(1)) * (1.0 - 0.85 * town);
        let bumps = (fbm(x * 0.0030, y * 0.0030, 301, 4) - 0.5) * 44.0;
        let outcrops = ridged(x * 0.0045, y * 0.0045, 307, 3) * 34.0 * w(0);
        let z_real = self.ctx.sea + alt * s + amp * (bumps + outcrops);
        Ground { z: z_real.max(self.ctx.sea + 0.5), splat, feature: drawn }
    }
}

/// Génère l'île de la Réunion décrite par `meta` (POI inclus) : la
/// grille d'ensemble, et le relief exact dans [`Terrain::source`].
pub fn synthesize(meta: TerrainMeta) -> Terrain {
    let (w, h) = (meta.width, meta.height);
    let island = Island::new(&meta);
    let z_range = meta.z_max - meta.z_min;
    let mut samples = vec![0u16; w * h];
    let mut splat = vec![[0u8; 4]; w * h];
    let mut feature = vec![0i8; w * h];

    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let rows_per_band = h.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let bands = samples
            .chunks_mut(rows_per_band * w)
            .zip(splat.chunks_mut(rows_per_band * w))
            .zip(feature.chunks_mut(rows_per_band * w))
            .enumerate();
        for (band, ((zs, ss), fs)) in bands {
            let (island, meta) = (&island, &meta);
            scope.spawn(move || {
                let j0 = band * rows_per_band;
                for (k, ((zo, so), fo)) in zs.iter_mut().zip(ss.iter_mut()).zip(fs.iter_mut()).enumerate() {
                    let (i, j) = (k % w, j0 + k / w);
                    let x = meta.origin_x + i as f32 * meta.units_per_sample;
                    let y = meta.origin_y + j as f32 * meta.units_per_sample;
                    let g = island.ground(x, y);
                    *fo = g.feature;
                    let norm = ((g.z - meta.z_min) / z_range).clamp(0.0, 1.0);
                    *zo = (norm * 65535.0) as u16;
                    *so = g.splat;
                }
            });
        }
    });

    Terrain {
        width: w,
        height: h,
        samples,
        splat,
        meta,
        shade: Vec::new(),
        feature,
        source: Some(std::sync::Arc::new(island)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Version réduite (1/8) de la carte : mêmes POI, mêmes dimensions
    /// monde, 64× moins d'échantillons — les tests restent instantanés.
    fn small_island() -> Terrain {
        let mut meta = TerrainMeta::reunion_default();
        meta.width /= 8;
        meta.height /= 8;
        meta.units_per_sample *= 8.0;
        synthesize(meta)
    }

    #[test]
    fn every_poi_is_on_dry_land() {
        let t = small_island();
        for p in t.pois() {
            let z = t.height_at(p.x, p.y);
            assert!(
                z > t.meta.water_level,
                "{} est sous l'eau (z = {z:.1})",
                p.name
            );
        }
    }

    #[test]
    fn map_borders_are_open_sea() {
        let t = small_island();
        let (w, h) = (t.width, t.height);
        for i in 0..w {
            assert!(t.sample_z(i, 0) < t.meta.water_level);
            assert!(t.sample_z(i, h - 1) < t.meta.water_level);
        }
        for j in 0..h {
            assert!(t.sample_z(0, j) < t.meta.water_level);
            assert!(t.sample_z(w - 1, j) < t.meta.water_level);
        }
    }

    /// Chaque agglomération est bâtie, à sec, hors des rues, et le sol
    /// fini passe au-dessus du terrain.
    #[test]
    fn towns_are_built_on_sound_ground() {
        let t = small_island();
        let island = t.source.as_ref().unwrap();
        let mut per_kind = std::collections::BTreeMap::new();
        let mut lots = Vec::new();
        for (i, j) in island.towns().lots() {
            if let Some(l) = island.lot(i, j) {
                *per_kind.entry(format!("{:?}", l.build)).or_insert(0usize) += 1;
                lots.push(l);
            }
        }
        println!("{} bâtiments : {per_kind:?}", lots.len());
        assert!(lots.len() > 800, "seulement {} bâtiments", lots.len());
        assert_eq!(per_kind.len(), crate::town::Build::ALL.len(), "type absent : {per_kind:?}");
        for l in lots.iter().step_by(7) {
            // Plat et affleurant d'un bout à l'autre de l'emprise.
            let [hx, hy] = l.build.half();
            for (a, b) in [(0.0, 0.0), (0.99, 0.99), (-0.99, 0.99), (0.99, -0.99)] {
                let (u, v) = (a * hx, b * hy);
                let z = island.height(l.x + u * l.rot[0] - v * l.rot[1], l.y + u * l.rot[1] + v * l.rot[0]);
                assert!(z > t.meta.water_level && (l.z - z - 2.0).abs() < 0.1, "{:?} : sol à {z}, bâti à {}", l.build, l.z);
            }
            assert!(t.building_over(l.x, l.y, 0.0).is_some_and(|o| (o.x, o.y) == (l.x, l.y)));
        }
        for p in t.pois().iter().filter(|p| matches!(p.kind, PoiKind::City | PoiKind::Town)) {
            let n = lots.iter().filter(|l| (l.x - p.x).hypot(l.y - p.y) < p.radius).count();
            println!("{} : {n}", p.name);
            assert!(n >= 4, "{} : {n} bâtiments", p.name);
        }
    }

    #[test]
    fn piton_des_neiges_is_the_summit() {
        let t = small_island();
        let at = |name: &str| {
            let p = t.pois().iter().find(|p| p.name == name).unwrap();
            t.height_at(p.x, p.y)
        };
        let neiges = at("Piton des Neiges");
        assert!(neiges > 10_000.0, "Piton des Neiges trop bas : {neiges:.0}");
        assert!(neiges > at("Piton de la Fournaise"));
        // Les cirques sont nettement en contrebas du sommet.
        for c in ["Mafate", "Cilaos", "Salazie"] {
            assert!(at(c) < neiges - 4000.0, "{c} n'est pas creusé");
        }
    }

    #[test]
    fn beaches_are_low_and_sandy() {
        let t = small_island();
        let p = t.pois().iter().find(|p| p.name == "L'Hermitage").unwrap();
        assert!(t.height_at(p.x, p.y) < t.meta.water_level + 1200.0);
    }

    #[test]
    fn roads_and_rivers_exist_on_land_only() {
        let t = small_island();
        let sea = t.meta.water_level;
        // Tour de l'île à mi-pente, un point tous les 25u : on doit
        // croiser des rivières (et la route des Plaines), jamais en mer.
        let (mut roads, mut rivers) = (0usize, 0usize);
        let radius = 60_000.0_f32;
        let n = (std::f32::consts::TAU * radius / 25.0) as usize;
        for k in 0..n {
            let a = k as f32 / n as f32 * std::f32::consts::TAU;
            let (x, y) = (a.cos() * radius, a.sin() * radius);
            let f = t.feature_at(x, y);
            if f != 0.0 {
                assert!(t.height_at(x, y) > sea, "tracé peint sous la mer");
            }
            if f > 0.5 {
                roads += 1;
            } else if f < -0.5 {
                rivers += 1;
            }
        }
        assert!(roads >= 2, "aucune route croisée : {roads}");
        assert!(rivers > 20, "trop peu de rivière : {rivers} points");
        // La route des Plaines passe bien par Le Tampon.
        let p = t.pois().iter().find(|p| p.name == "Le Tampon").unwrap();
        let near = (-150..=150).any(|k| {
            t.feature_at(p.x + k as f32 * 30.0, p.y) > 0.3 || t.feature_at(p.x, p.y + k as f32 * 30.0) > 0.3
        });
        assert!(near, "aucune route près du Tampon");
    }

    #[test]
    fn far_tracks_are_wider_but_relief_is_unchanged() {
        let t = small_island();
        let island = t.source.as_ref().unwrap();
        let (mut exact, mut far) = (0usize, 0usize);
        let radius = 60_000.0_f32;
        for k in 0..20_000 {
            let a = k as f32 / 20_000.0 * std::f32::consts::TAU;
            let (x, y) = (a.cos() * radius, a.sin() * radius);
            let (g, l) = (island.ground(x, y), island.ground_lod(x, y, 1536.0));
            assert_eq!(g.z, l.z, "le relief dépend du niveau de détail");
            exact += (g.feature != 0) as usize;
            far += (l.feature != 0) as usize;
        }
        assert!(far > exact * 3, "tracés lointains pas épaissis : {exact} → {far}");
    }

    #[test]
    fn real_scale_ground_is_continuous() {
        let t = small_island();
        let island = t.source.as_ref().unwrap();
        assert_eq!(island.scale(), 10.0);
        // Aucune marche entre deux points distants de 12u : ni au rivage
        // (raccord terre/mer), ni dans les pentes.
        let p = t.pois().iter().find(|p| p.name == "L'Hermitage").unwrap();
        let mut prev = island.height(p.x + 4000.0, p.y);
        for k in 1..2000 {
            let z = island.height(p.x + 4000.0 - k as f32 * 12.0, p.y);
            assert!((z - prev).abs() < 40.0, "marche de {:.0}u à {}u du POI", z - prev, 4000 - k * 12);
            prev = z;
        }
        // La grille d'ensemble et le relief exact concordent aux nœuds.
        let (gx, gy) = (t.width / 2, t.height / 2);
        let x = t.meta.origin_x + gx as f32 * t.meta.units_per_sample;
        let y = t.meta.origin_y + gy as f32 * t.meta.units_per_sample;
        assert!((t.sample_z(gx, gy) - island.height(x, y)).abs() < 1.0);
    }

    #[test]
    fn generation_is_deterministic() {
        let (a, b) = (small_island(), small_island());
        assert_eq!(a.samples, b.samples);
        assert_eq!(a.splat, b.splat);
    }
}
