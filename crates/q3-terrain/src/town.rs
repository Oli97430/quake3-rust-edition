//! Plan des villes et villages : rues en damier, parcelles et bâtiments.
//!
//! Comme le relief, c'est une **fonction du lieu** : client et serveur
//! retrouvent les mêmes rues et les mêmes murs sans rien s'échanger.
//! Seules les cartes à l'échelle réelle sont bâties.

use crate::poi::{Poi, PoiKind};
use crate::synth::{hash, smoothstep, Ground};
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

/// Côté d'une parcelle. Une rue passe toutes les deux parcelles, donc
/// chacune en borde une sur deux de ses côtés.
pub const LOT: f32 = 640.0;
const BLOCK: f32 = LOT * 2.0;
/// Distance entre l'axe de la rue et les façades.
const SETBACK: f32 = 96.0;
/// Demi-longueur et demi-largeur d'une piste d'aéroport.
const RUNWAY: (f32, f32) = (3_400.0, 130.0);

/// Types de bâtiments. Repère local : façade vers +X, sol fini à z = 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Build {
    /// Case créole à varangue et toit de tôle.
    Creole,
    /// Petite case de bois sous tôle.
    Hut,
    /// Maison moderne à étage et toit-terrasse.
    Villa,
    /// Immeuble de quatre niveaux, escalier extérieur jusqu'au toit.
    Block,
    /// Boutique de quartier.
    Shop,
    Church,
    /// Temple tamoul.
    Temple,
    Hangar,
    Containers,
    /// Tour de contrôle.
    Tower,
}

impl Build {
    pub const ALL: [Build; 10] = [
        Build::Creole,
        Build::Hut,
        Build::Villa,
        Build::Block,
        Build::Shop,
        Build::Church,
        Build::Temple,
        Build::Hangar,
        Build::Containers,
        Build::Tower,
    ];

    /// Demi-emprise au sol (profondeur, largeur), perrons non compris.
    pub fn half(self) -> [f32; 2] {
        match self {
            Build::Creole => [180.0, 150.0],
            Build::Hut => [105.0, 90.0],
            Build::Villa => [165.0, 140.0],
            Build::Block => [165.0, 210.0],
            Build::Shop => [125.0, 140.0],
            Build::Church => [250.0, 110.0],
            Build::Temple => [155.0, 115.0],
            Build::Hangar => [210.0, 260.0],
            Build::Containers => [150.0, 135.0],
            Build::Tower => [90.0, 90.0],
        }
    }
}

/// Largeur du talus autour d'un bâtiment.
const BANK: f32 = 95.0;
/// Épaisseur du sol fini au-dessus du terrain.
const FLOOR: f32 = 2.0;

/// Un bâtiment posé sur sa parcelle.
#[derive(Debug, Clone, Copy)]
pub struct Lot {
    pub build: Build,
    pub x: f32,
    pub y: f32,
    /// Altitude du sol fini, à fleur du terrain aplani.
    pub z: f32,
    /// `[cos, sin]` de la façade (toujours dans l'axe des rues).
    pub rot: [f32; 2],
    /// Aléa `[0, 1[` de la parcelle (teinte).
    pub tone: f32,
    /// Lampadaire de la parcelle, au bord de la rue.
    pub lamp: Option<[f32; 2]>,
}

impl Lot {
    /// Le point est-il dans l'emprise, élargie de `margin` ?
    pub fn covers(&self, x: f32, y: f32, margin: f32) -> bool {
        let (dx, dy) = (x - self.x, y - self.y);
        let [c, s] = self.rot;
        let [hx, hy] = self.build.half();
        (dx * c + dy * s).abs() < hx + margin && (dy * c - dx * s).abs() < hy + margin
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
    City,
    Town,
    Resort,
    /// Îlet des cirques : quelques cases.
    Hamlet,
    Port,
    Airport,
}

#[derive(Debug, Clone, Copy)]
struct Place {
    x: f32,
    y: f32,
    radius: f32,
    style: Style,
}

/// Toutes les agglomérations de la carte.
pub struct Towns {
    places: Vec<Place>,
    /// Parcelles déjà étudiées : chacune demande une dizaine de mesures
    /// du relief, et le décor les consulte pour chaque brin d'herbe.
    known: Mutex<HashMap<(i32, i32), Option<Lot>>>,
}

/// Distance à l'axe de la rue la plus proche, le long d'un axe.
fn to_street(v: f32) -> f32 {
    (v - (v / BLOCK).round() * BLOCK).abs()
}

impl Towns {
    pub fn new(pois: &[Poi], scale: f32) -> Self {
        let places = pois
            .iter()
            .filter(|_| scale > 1.0)
            .filter_map(|p| {
                let (style, share) = match p.kind {
                    PoiKind::City => (Style::City, 0.95),
                    PoiKind::Town => (Style::Town, 0.90),
                    PoiKind::Beach => (Style::Resort, 0.75),
                    PoiKind::Cirque => (Style::Hamlet, 0.55),
                    PoiKind::Industrial => (Style::Port, 0.90),
                    PoiKind::Airport => (Style::Airport, 1.15),
                    _ => return None,
                };
                // Centre sur un carrefour : la grand-place.
                let snap = |v: f32| (v / BLOCK).round() * BLOCK;
                Some(Place { x: snap(p.x), y: snap(p.y), radius: p.radius * share, style })
            })
            .collect();
        Self { places, known: Mutex::new(HashMap::new()) }
    }

    fn place_at(&self, x: f32, y: f32) -> Option<&Place> {
        self.places.iter().find(|p| (x - p.x).powi(2) + (y - p.y).powi(2) < p.radius * p.radius)
    }

    /// Part de ville `[0, 1]` en un point : le relief y est adouci.
    pub fn density(&self, x: f32, y: f32) -> f32 {
        self.places
            .iter()
            .map(|p| {
                let d = ((x - p.x).powi(2) + (y - p.y).powi(2)).sqrt();
                1.0 - smoothstep(p.radius, p.radius * 1.25, d)
            })
            .fold(0.0, f32::max)
    }

    /// Part de la végétation haute défrichée `[0, 1]` : tout sur un aéroport,
    /// presque rien derrière une plage.
    pub fn clearing(&self, x: f32, y: f32) -> f32 {
        self.places
            .iter()
            .map(|p| {
                let most = match p.style {
                    Style::Airport => 1.0,
                    Style::Port => 0.9,
                    Style::City | Style::Town => 0.7,
                    Style::Hamlet => 0.5,
                    Style::Resort => 0.2,
                };
                let d = ((x - p.x).powi(2) + (y - p.y).powi(2)).sqrt();
                most * (1.0 - smoothstep(p.radius * 1.05, p.radius * 1.35, d))
            })
            .fold(0.0, f32::max)
    }

    /// Poids `[0, 1]` de chaussée, pour un maillage de pas `spacing`
    /// (0 = tracé exact).
    pub fn street(&self, x: f32, y: f32, spacing: f32) -> f32 {
        // Une rue plus fine que la maille disparaîtrait en pointillés :
        // on l'élargit en l'estompant, puis on y renonce au loin.
        if spacing > 400.0 {
            return 0.0;
        }
        let Some(p) = self.place_at(x, y) else { return 0.0 };
        let wide = spacing * 0.75;
        let ribbon = |d: f32, half: f32| {
            let outer = (half * 1.5).max(wide * 1.2);
            (1.0 - smoothstep(half.max(wide * 0.6), outer, d)) * (half * 1.5 / outer).sqrt()
        };
        match p.style {
            Style::Hamlet => 0.0,
            Style::Airport => {
                let (dx, dy) = ((x - p.x).abs(), (y - p.y).abs());
                // Piste, puis voie de circulation devant les hangars.
                let end = 1.0 - smoothstep(RUNWAY.0, RUNWAY.0 + 60.0, dx);
                let strip = (1.0 - smoothstep(RUNWAY.1, RUNWAY.1 + 30.0, dy)) * 0.8;
                strip.max(ribbon((dy - BLOCK).abs(), 40.0)) * end
            }
            _ => ribbon(to_street(x).min(to_street(y)), 40.0),
        }
    }

    /// Parcelle `(i, j)` : son bâtiment, s'il y en a un.
    pub fn lot(&self, i: i32, j: i32, ground: &dyn Fn(f32, f32) -> Ground, sea: f32) -> Option<Lot> {
        let (cx, cy) = ((i as f32 + 0.5) * LOT, (j as f32 + 0.5) * LOT);
        let place = *self.place_at(cx, cy)?;
        if let Some(known) = self.known.lock().unwrap_or_else(PoisonError::into_inner).get(&(i, j)) {
            return *known;
        }
        let lot = study(&place, i, j, cx, cy, ground, sea);
        self.known.lock().unwrap_or_else(PoisonError::into_inner).insert((i, j), lot);
        lot
    }

    /// Bâtiment dont l'emprise, élargie de `margin`, couvre le point.
    pub fn over(&self, x: f32, y: f32, margin: f32, ground: &dyn Fn(f32, f32) -> Ground, sea: f32) -> Option<Lot> {
        let cell = |v: f32| (v / LOT).floor() as i32;
        for j in cell(y - margin)..=cell(y + margin) {
            for i in cell(x - margin)..=cell(x + margin) {
                if let Some(lot) = self.lot(i, j, ground, sea).filter(|l| l.covers(x, y, margin)) {
                    return Some(lot);
                }
            }
        }
        None
    }

    /// Terrassement : altitude `z` ramenée au niveau des bâtiments proches,
    /// avec un talus tout autour. On y entre donc de plain-pied.
    pub fn level(&self, x: f32, y: f32, z: f32, ground: &dyn Fn(f32, f32) -> Ground, sea: f32) -> f32 {
        let cell = |v: f32| (v / LOT).floor() as i32;
        let mut out = z;
        for j in cell(y - BANK)..=cell(y + BANK) {
            for i in cell(x - BANK)..=cell(x + BANK) {
                let Some(lot) = self.lot(i, j, ground, sea) else { continue };
                let (dx, dy) = (x - lot.x, y - lot.y);
                let [hx, hy] = lot.build.half();
                let u = ((dx * lot.rot[0] + dy * lot.rot[1]).abs() - hx).max(0.0);
                let v = ((dy * lot.rot[0] - dx * lot.rot[1]).abs() - hy).max(0.0);
                let w = 1.0 - smoothstep(16.0, BANK, (u * u + v * v).sqrt());
                out += (lot.z - FLOOR - out) * w;
            }
        }
        out
    }

    /// Indices de parcelles des agglomérations, place par place.
    pub fn lots(&self) -> impl Iterator<Item = (i32, i32)> + '_ {
        self.places.iter().flat_map(|p| {
            let n = (p.radius / LOT).ceil() as i32;
            let (ci, cj) = ((p.x / LOT).round() as i32, (p.y / LOT).round() as i32);
            (-n..n).flat_map(move |j| (-n..n).map(move |i| (ci + i, cj + j)))
        })
    }
}

/// Choix du bâtiment d'après le lieu et le tirage `r`.
fn pick(place: &Place, di: i32, dj: i32, out: f32, r: f32) -> Option<Build> {
    use Build::*;
    let table = |t: &[(f32, Build)]| {
        let mut left = r;
        t.iter().find(|(share, _)| { left -= share; left < 0.0 }).map(|t| t.1)
    };
    match (place.style, di, dj) {
        (Style::City | Style::Town, 0, 0) => Some(Church),
        (Style::City, -2, 1) | (Style::Town, -1, 1) => Some(Temple),
        (Style::City, ..) if out < 0.5 => table(&[(0.42, Block), (0.28, Shop), (0.20, Villa)]),
        (Style::City, ..) => table(&[(0.12, Block), (0.14, Shop), (0.28, Villa), (0.30, Creole), (0.06, Hut)]),
        (Style::Town, ..) if out < 0.35 => table(&[(0.10, Block), (0.36, Shop), (0.18, Villa), (0.26, Creole)]),
        (Style::Town, ..) => table(&[(0.05, Shop), (0.20, Villa), (0.38, Creole), (0.14, Hut)]),
        (Style::Resort, ..) => table(&[(0.10, Shop), (0.26, Villa), (0.24, Creole), (0.06, Hut)]),
        (Style::Hamlet, ..) => table(&[(0.46, Hut), (0.18, Creole)]),
        (Style::Port, ..) => table(&[(0.34, Hangar), (0.42, Containers), (0.06, Shop)]),
        // Aérogare d'un seul côté de la piste.
        (Style::Airport, 0, 2) => Some(Tower),
        (Style::Airport, -3..=3, 2) => table(&[(0.50, Hangar), (0.30, Block), (0.15, Containers)]),
        (Style::Airport, -3..=3, 3) => table(&[(0.30, Hangar), (0.20, Shop), (0.30, Containers)]),
        (Style::Airport, ..) => None,
    }
}

fn study(place: &Place, i: i32, j: i32, cx: f32, cy: f32, ground: &dyn Fn(f32, f32) -> Ground, sea: f32) -> Option<Lot> {
    let (di, dj) = (i - (place.x / LOT).round() as i32, j - (place.y / LOT).round() as i32);
    let out = ((cx - place.x).powi(2) + (cy - place.y).powi(2)).sqrt() / place.radius;
    let build = pick(place, di, dj, out, hash(i, j, 401))?;
    // Direction de la rue, sur chaque axe : elle longe un bord sur deux.
    let side = |k: i32| if k.rem_euclid(2) == 0 { -1.0_f32 } else { 1.0 };
    let along_x = place.style != Style::Airport && hash(i, j, 409) < 0.5;
    let rot = if along_x { [side(i), 0.0] } else { [0.0, side(j)] };
    // Trop de pente pour ce bâtiment : une petite case tiendra peut-être.
    [build, Build::Hut].into_iter().find_map(|build| {
        if build == Build::Hut && matches!(place.style, Style::Port | Style::Airport) {
            return None;
        }
        let [hx, hy] = build.half();
        // La façade s'aligne sur la rue.
        let shift = LOT * 0.5 - SETBACK - hx;
        let (x, y) = (cx + rot[0] * shift, cy + rot[1] * shift);
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for a in -2..=2 {
            for b in -2..=2 {
                let (u, v) = (a as f32 * 0.5 * (hx + 16.0), b as f32 * 0.5 * (hy + 16.0));
                let g = ground(x + u * rot[0] - v * rot[1], y + u * rot[1] + v * rot[0]);
                if g.z < sea + 6.0 || g.feature.unsigned_abs() > 10 {
                    return None;
                }
                lo = lo.min(g.z);
                hi = hi.max(g.z);
            }
        }
        let lamp = (place.style != Style::Hamlet && hash(i, j, 419) < 0.6).then(|| {
            let edge = LOT * 0.5 - 62.0;
            let off = LOT * 0.5 - 90.0;
            if along_x { [cx + rot[0] * edge, cy + side(j) * off] } else { [cx + side(i) * off, cy + rot[1] * edge] }
        });
        (hi - lo <= if build == Build::Hut { 170.0 } else { 120.0 }).then_some(Lot { build, x, y, z: (hi + lo) * 0.5 + FLOOR, rot, tone: hash(i, j, 421), lamp })
    })
}
