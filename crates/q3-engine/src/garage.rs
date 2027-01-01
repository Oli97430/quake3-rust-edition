//! Modèles des véhicules : buggy tubulaire, pick-up 4×4, vedette et roues.
//!
//! Tous ont le nez vers +X et Z vers le haut. Les terrestres sont posés
//! sur leur origine, la vedette flotte à la sienne.

use crate::sculpt::{mat::*, Sculpt};
use crate::vehicle::{Kind, WHEEL_RADIUS};
use glam::Vec3;
use q3_model::glb::GlbMesh;
use std::f32::consts::{PI, TAU};

const TYRE: u32 = 0x1B1B1E;
const BLACK: u32 = 0x24262B;
const STEEL: u32 = 0xA9AEB6;
const CHROME: u32 = 0xD8DDE4;
const WARM: u32 = 0xFFF0C4;
const RED: u32 = 0xFF2A18;
const AMBER: u32 = 0xFF9A1E;

/// Nom de modèle (cf. `queue_prop`) et mesh de chaque véhicule, roue comprise.
pub fn models() -> [(&'static str, GlbMesh); 4] {
    [
        (Kind::Buggy.model(), buggy().glb()),
        (Kind::Pickup.model(), pickup().glb()),
        (Kind::Boat.model(), boat().glb()),
        ("veh_wheel", wheel().glb()),
    ]
}

/// Section en travers (plan YZ) symétrique : `half` = points (y, z) du
/// bas vers le haut, côté gauche.
fn rib(x: f32, half: &[(f32, f32)]) -> Vec<Vec3> {
    let left = half.iter().map(|&(y, z)| Vec3::new(x, y, z));
    let right = half.iter().rev().map(|&(y, z)| Vec3::new(x, -y, z));
    left.chain(right).collect()
}

/// Projecteur rond tourné vers `axis` : cuvelage, cerclage, optique.
fn lamp(s: &mut Sculpt, at: [f32; 3], axis: [f32; 3], r: f32, light: u32) {
    s.paint(BLACK, MATTE).lathe(at, axis, &[(-r * 0.9, r * 0.45), (-r * 0.4, r * 0.95), (0.0, r * 1.08)], 14);
    s.paint(CHROME, METAL).ring(at, axis, r, r * 0.14, 14);
    s.paint(light, LAMP).lathe(at, axis, &[(0.0, r * 0.94), (r * 0.16, r * 0.7), (r * 0.24, r * 0.1)], 14);
}

/// Combiné amortisseur et ressort hélicoïdal entre deux points.
fn coilover(s: &mut Sculpt, a: [f32; 3], b: [f32; 3], r: f32) {
    let (va, vb) = (Vec3::from(a), Vec3::from(b));
    let along = (vb - va).normalize_or(Vec3::Z);
    let u = along.any_orthonormal_vector();
    let v = along.cross(u);
    s.paint(CHROME, METAL).tube(&[a, b], r * 0.42, 8);
    let coil: Vec<[f32; 3]> = (0..=40)
        .map(|i| {
            let t = i as f32 / 40.0;
            let (sn, c) = (t * 5.0 * TAU).sin_cos();
            (va.lerp(vb, 0.12 + 0.76 * t) + (u * c + v * sn) * r).to_array()
        })
        .collect();
    s.paint(0xF2C318, PAINT).tube(&coil, r * 0.2, 4);
}

/// Siège baquet, dossier vers −X.
fn seat(s: &mut Sculpt, at: [f32; 3], cloth: u32) {
    let [x, y, z] = at;
    s.paint(BLACK, MATTE).soft([x, y, z], [11.0, 9.5, 3.0], 1.6);
    s.paint(cloth, MATTE).soft([x + 1.0, y, z + 2.6], [8.5, 5.6, 1.8], 1.2);
    for side in [-1.0_f32, 1.0] {
        s.paint(BLACK, MATTE).soft([x, y + side * 8.4, z + 3.6], [9.5, 1.7, 2.6], 1.2);
    }
    // Dossier incliné, oreilles et appuie-tête.
    let back = |w: f32, t: f32, z0: f32, z1: f32, push: f32| -> Vec<Vec<Vec3>> {
        (0..=3)
            .map(|k| {
                let f = k as f32 / 3.0;
                let (cz, cx) = (z + z0 + (z1 - z0) * f, x - 10.0 - 5.5 * f + push);
                let w = w * (1.0 - 0.22 * f * f);
                [(-t, -w), (t, -w), (t, w), (-t, w)].map(|(px, py)| Vec3::new(cx + px, y + py, cz)).to_vec()
            })
            .collect()
    };
    s.paint(BLACK, MATTE).loft(&back(9.5, 2.2, 0.0, 25.0, 0.0));
    s.paint(cloth, MATTE).loft(&back(5.6, 1.4, 4.0, 22.0, 2.0));
    s.paint(BLACK, MATTE).soft([x - 15.6, y, z + 29.0], [2.2, 4.8, 3.6], 1.4);
    // Sangles du harnais.
    for side in [-1.0_f32, 1.0] {
        s.paint(0xC4261C, MATTE).tube(
            &[[x - 12.0, y + side * 3.2, z + 24.0], [x - 7.6, y + side * 3.4, z + 12.0], [x - 2.0, y + side * 3.0, z + 5.0]],
            0.7,
            4,
        );
    }
}

/// Volant et sa colonne, face au conducteur.
fn steering(s: &mut Sculpt, at: [f32; 3], r: f32) {
    let axis = [-0.86, 0.0, 0.5];
    s.paint(BLACK, MATTE).ring(at, axis, r, 0.9, 20);
    let hub = Vec3::from(at);
    for k in 0..3 {
        let (sn, c) = (k as f32 * TAU / 3.0 + PI * 0.5).sin_cos();
        let out = Vec3::new(0.0, c, 0.0) + Vec3::new(0.5, 0.0, 0.86) * sn;
        s.paint(STEEL, METAL).tube(&[at, (hub + out * r).to_array()], 0.7, 5);
    }
    s.paint(BLACK, MATTE).lathe(at, axis, &[(-0.8, 2.2), (1.0, 1.8)], 10);
    s.tube(&[at, (hub + Vec3::new(12.0, 0.0, -7.0)).to_array()], 1.2, 6);
}

/// Aile en arc au-dessus d'une roue.
fn fender(s: &mut Sculpt, wheel: [f32; 3], r: f32, inner: f32, outer: f32, from: f32, to: f32) {
    let lines: Vec<Vec<Vec3>> = (0..=10)
        .map(|i| {
            let a = (from + (to - from) * i as f32 / 10.0).to_radians();
            let at = |r: f32, y: f32| Vec3::new(wheel[0] + a.cos() * r, y, wheel[2] + a.sin() * r);
            vec![at(r, inner), at(r + 1.2, (inner + outer) * 0.5), at(r, outer), at(r - 2.6, outer + 0.8)]
        })
        .collect();
    s.skin(&lines);
}

fn antenna(s: &mut Sculpt, at: [f32; 3], h: f32, flag: u32) {
    let [x, y, z] = at;
    s.paint(BLACK, MATTE).tube(&[at, [x - 3.0, y, z + h * 0.5], [x - 10.0, y, z + h]], 0.35, 4);
    let p = |dx: f32, dz: f32| Vec3::new(x - 9.0 - dx, y + (dx * 0.5).sin() * 0.8, z + h - 1.0 - dz);
    s.paint(flag, MATTE).sheet(p(0.0, 0.0), p(13.0, 2.0), p(13.0, 6.0), p(-1.0, 9.0));
}

fn buggy() -> Sculpt {
    let mut s = Sculpt::new();
    let (body, accent) = (0xE0531A, 0xF3EEE4);
    // Baquet central, capot plongeant et fond plat.
    s.paint(BLACK, MATTE).loft(&[
        rib(-70.0, &[(18.0, 15.0), (20.0, 20.0), (18.0, 27.0)]),
        rib(-40.0, &[(25.0, 11.0), (28.0, 15.0), (28.0, 31.0)]),
        rib(24.0, &[(25.0, 11.0), (28.0, 15.0), (28.0, 31.0)]),
        rib(78.0, &[(13.0, 18.0), (14.0, 22.0), (13.0, 28.0)]),
    ]);
    s.paint(body, PAINT).loft(&[
        rib(16.0, &[(24.0, 30.0), (28.5, 34.0), (27.0, 47.0), (20.0, 51.5), (8.0, 53.0)]),
        rib(36.0, &[(21.0, 28.0), (25.0, 32.0), (23.5, 44.0), (17.0, 49.0), (7.0, 50.5)]),
        rib(62.0, &[(16.0, 26.0), (18.5, 30.0), (17.5, 38.0), (13.0, 42.5), (5.5, 43.5)]),
        rib(82.0, &[(11.0, 25.0), (12.5, 28.0), (11.5, 33.0), (8.5, 35.5), (4.0, 36.0)]),
    ]);
    // Bande décorative et prise d'air du capot.
    s.paint(accent, PAINT).loft(&[
        rib(18.0, &[(4.5, 50.0), (4.5, 53.6)]),
        rib(36.0, &[(4.0, 48.0), (4.0, 51.2)]),
        rib(62.0, &[(3.2, 41.0), (3.2, 44.2)]),
        rib(81.0, &[(2.4, 34.0), (2.4, 36.7)]),
    ]);
    s.mirrored(|s| {
        s.paint(BLACK, MATTE);
        for k in 0..4 {
            s.soft([33.0 + k as f32 * 5.0, 12.5, 48.9 - k as f32 * 1.2], [1.2, 3.6, 0.8], 0.4);
        }
        // Flancs : bas de caisse, portes ajourées et renfort.
        s.paint(body, PAINT).loft(&[
            vec![Vec3::new(-36.0, 27.0, 17.0), Vec3::new(-36.0, 31.5, 20.0), Vec3::new(-36.0, 31.5, 44.0), Vec3::new(-36.0, 28.0, 48.0)],
            vec![Vec3::new(-6.0, 27.0, 15.0), Vec3::new(-6.0, 33.0, 19.0), Vec3::new(-6.0, 33.0, 38.0), Vec3::new(-6.0, 29.0, 42.0)],
            vec![Vec3::new(22.0, 26.0, 17.0), Vec3::new(22.0, 30.5, 20.0), Vec3::new(22.0, 30.0, 46.0), Vec3::new(22.0, 27.0, 50.0)],
        ]);
        s.paint(accent, PAINT).quad(
            Vec3::new(-28.0, 32.7, 24.0),
            Vec3::new(-10.0, 33.3, 24.0),
            Vec3::new(-14.0, 33.3, 34.0),
            Vec3::new(-28.0, 32.6, 37.0),
        );
        s.paint(STEEL, METAL).tube(&[[-34.0, 34.0, 15.0], [-2.0, 36.0, 13.0], [26.0, 33.0, 15.0]], 1.9, 8);
        // Arceau : un tube continu du capot à la poupe.
        s.paint(BLACK, PAINT).tube(
            &[[22.0, 25.0, 48.0], [16.0, 25.5, 58.0], [3.0, 24.5, 80.0], [-2.0, 24.0, 84.0], [-30.0, 24.0, 86.5],
              [-36.0, 24.0, 84.0], [-52.0, 23.0, 62.0], [-66.0, 21.0, 40.0], [-70.0, 18.0, 26.0]],
            1.9,
            8,
        );
        s.tube(&[[-33.0, 24.0, 85.0], [-33.0, 27.0, 48.0]], 1.7, 8);
        s.tube(&[[-33.0, 25.0, 62.0], [-6.0, 24.0, 84.0]], 1.2, 6);
        s.tube(&[[-52.0, 23.0, 62.0], [-33.0, 27.0, 44.0]], 1.3, 6);
        s.tube(&[[20.0, 26.0, 51.0], [-8.0, 29.5, 46.0], [-33.0, 27.0, 50.0]], 1.4, 6);
        // Trains roulants : triangles, fusées, combinés ressort.
        for (x, lean) in [(58.0_f32, -1.0_f32), (-58.0, 1.0)] {
            s.paint(0x3A3E46, METAL);
            for (z_in, z_out) in [(19.0, 13.0), (29.0, 22.0)] {
                s.tube(&[[x + 9.0, 15.0, z_in], [x, 32.0, z_out], [x - 9.0, 15.0, z_in]], 1.2, 6);
            }
            s.paint(STEEL, METAL).lathe([x, 29.0, 17.0], [0.0, 1.0, 0.0], &[(0.0, 4.0), (5.0, 5.0)], 12);
            coilover(s, [x + lean * 2.0, 29.0, 20.0], [x + lean * 7.0, 16.0, 44.0], 2.9);
        }
        s.paint(body, PAINT);
        fender(s, [58.0, 40.0, 17.0], 22.5, 31.0, 48.0, 28.0, 150.0);
        fender(s, [-58.0, 40.0, 17.0], 22.5, 31.0, 48.0, 30.0, 158.0);
        s.paint(BLACK, MATTE).tube(&[[58.0, 20.0, 33.0], [58.0, 32.0, 39.4]], 1.0, 5);
        s.tube(&[[-58.0, 20.0, 33.0], [-58.0, 32.0, 39.4]], 1.0, 5);
        // Phares, feux, rétroviseurs.
        lamp(s, [83.0, 15.5, 34.0], [1.0, 0.1, 0.02], 5.2, WARM);
        s.paint(RED, LAMP).soft([-75.0, 17.0, 38.0], [1.2, 4.5, 1.7], 0.6);
        s.paint(AMBER, LAMP).soft([66.0, 47.0, 37.5], [1.6, 1.2, 1.0], 0.5);
        s.paint(BLACK, MATTE).tube(&[[14.0, 26.0, 61.0], [13.0, 33.0, 63.0]], 0.7, 5);
        s.paint(BLACK, PAINT).soft([13.0, 36.0, 64.0], [1.4, 4.2, 2.6], 1.0);
        s.paint(CHROME, GLASS).quad(
            Vec3::new(11.5, 39.5, 62.0),
            Vec3::new(11.5, 32.5, 62.0),
            Vec3::new(11.5, 32.5, 66.0),
            Vec3::new(11.5, 39.5, 66.0),
        );
        // Échappements relevés.
        s.paint(CHROME, METAL).tube(&[[-50.0, 9.0, 34.0], [-62.0, 14.0, 32.0], [-74.0, 13.0, 42.0], [-84.0, 12.0, 45.0]], 2.2, 10);
        s.paint(0x111214, MATTE).lathe([-84.2, 12.0, 45.1], [-1.0, 0.0, 0.3], &[(0.0, 1.7), (0.3, 1.6)], 10);
        seat(s, [-9.0, 13.5, 34.0], 0x9C2F18);
    });
    // Traverses du toit et rampe de projecteurs.
    s.paint(BLACK, PAINT);
    for (x, z, w) in [(-1.0, 84.0, 24.0), (-31.0, 86.2, 24.0), (16.0, 58.0, 25.5), (-52.0, 62.0, 23.0), (-66.0, 40.0, 21.0)] {
        s.tube(&[[x, -w, z], [x, w, z]], 1.6, 8);
    }
    s.tube(&[[-2.0, 24.0, 84.0], [-31.0, -24.0, 86.2]], 1.1, 6).tube(&[[-2.0, -24.0, 84.0], [-31.0, 24.0, 86.2]], 1.1, 6);
    s.paint(body, PAINT).loft(&[
        rib(-4.0, &[(20.0, 86.0), (20.0, 87.2)]),
        rib(-28.0, &[(20.0, 88.2), (20.0, 89.4)]),
    ]);
    for k in 0..4 {
        lamp(&mut s, [2.5, -15.0 + k as f32 * 10.0, 89.0], [1.0, 0.0, -0.06], 3.9, WARM);
    }
    // Habitacle : planche de bord, compteurs, volant, levier.
    s.paint(BLACK, MATTE).soft([17.0, 0.0, 49.0], [5.0, 25.0, 5.0], 2.0);
    for (k, y) in [7.0_f32, 13.5, 20.0].into_iter().enumerate() {
        s.paint(CHROME, METAL).ring([11.8, y, 50.0], [-1.0, 0.0, 0.25], 2.7, 0.4, 12);
        s.paint([0x9CF2D8, 0xFFE8B0, 0x9CF2D8][k], LAMP).lathe([11.9, y, 50.0], [-1.0, 0.0, 0.25], &[(0.0, 2.4), (0.2, 2.3)], 12);
    }
    steering(&mut s, [5.0, 13.5, 51.0], 7.5);
    s.paint(STEEL, METAL).tube(&[[2.0, 0.0, 32.0], [-1.0, 0.0, 44.0]], 0.7, 6);
    s.paint(0x101114, PAINT).lathe([-1.2, 0.0, 45.0], [0.0, 0.0, 1.0], &[(-1.6, 1.0), (0.0, 1.8), (1.6, 1.0)], 8);
    // Moteur arrière : bloc, culasses, filtre, collecteurs, radiateur.
    s.paint(0x4A4E57, METAL).soft([-50.0, 0.0, 33.0], [11.0, 11.0, 8.0], 2.0);
    for y in [-7.5_f32, 7.5] {
        s.paint(0xB4231A, PAINT).soft([-50.0, y, 42.5], [10.0, 3.6, 3.0], 1.2);
        for k in 0..4 {
            s.paint(CHROME, METAL).tube(
                &[[-57.0 + k as f32 * 4.6, y * 1.4, 39.0], [-57.0 + k as f32 * 4.6, y * 1.9, 35.0], [-58.0, y * 1.5, 33.0]],
                1.0,
                6,
            );
        }
    }
    s.paint(CHROME, METAL).lathe([-50.0, 0.0, 45.0], [0.0, 0.0, 1.0], &[(0.0, 6.0), (1.0, 7.4), (5.0, 7.4), (6.4, 5.0)], 18);
    s.paint(BLACK, MATTE).soft([-36.5, 0.0, 45.0], [1.8, 20.0, 9.0], 0.8);
    // Pare-chocs tubulaires, treuil, sabot.
    s.paint(STEEL, METAL).tube(&[[78.0, -19.0, 24.0], [88.0, -14.0, 24.0], [90.0, 0.0, 24.0], [88.0, 14.0, 24.0], [78.0, 19.0, 24.0]], 2.1, 8);
    s.tube(&[[88.0, -11.0, 24.0], [87.0, -9.0, 38.0], [87.0, 9.0, 38.0], [88.0, 11.0, 24.0]], 1.6, 8);
    s.tube(&[[-72.0, -19.0, 24.0], [-82.0, -14.0, 25.0], [-82.0, 14.0, 25.0], [-72.0, 19.0, 24.0]], 2.1, 8);
    s.quad(Vec3::new(64.0, 12.0, 11.0), Vec3::new(64.0, -12.0, 11.0), Vec3::new(88.0, -10.0, 23.0), Vec3::new(88.0, 10.0, 23.0));
    s.paint(0x3A3E46, METAL).lathe([86.0, -6.0, 29.0], [0.0, 1.0, 0.0], &[(0.0, 3.4), (1.2, 3.4), (1.2, 2.2), (10.8, 2.2), (10.8, 3.4), (12.0, 3.4)], 12);
    // Roue de secours, jerrican, fanion.
    s.placed([-80.0, 0.0, 51.0], PI * 0.5, |s| wheel_into(s, 0.78));
    s.paint(0x5B6B2F, PAINT).soft([-62.0, -15.0, 51.0], [4.0, 3.2, 7.0], 1.2);
    s.paint(BLACK, MATTE).tube(&[[-65.0, -15.0, 57.5], [-62.0, -15.0, 60.0], [-59.0, -15.0, 57.5]], 0.8, 5);
    antenna(&mut s, [-66.0, 20.0, 41.0], 74.0, body);
    s
}

fn pickup() -> Sculpt {
    let mut s = Sculpt::new();
    let (body, flare) = (0x2F7F8C, 0x25282D);
    let [front, _, rear, _] = Kind::Pickup.wheels();
    let arch = |x: f32| -> f32 {
        // Dégagement au-dessus des roues.
        let r = 27.0_f32;
        let over = |w: f32| (r * r - (x - w) * (x - w)).max(0.0).sqrt();
        21.0_f32.max(front[2] + over(front[0])).max(rear[2] + over(rear[0]))
    };
    // Châssis et transmission, visibles sous la caisse.
    s.paint(0x191A1D, MATTE).soft([0.0, 0.0, 22.0], [104.0, 21.0, 4.0], 2.0);
    for x in [front[0], rear[0]] {
        s.paint(0x3A3E46, METAL).tube(&[[x, -36.0, 20.0], [x, 36.0, 20.0]], 3.0, 8);
        s.lathe([x, 4.0, 20.0], [0.0, 1.0, 0.0], &[(-7.0, 3.0), (-3.0, 7.0), (3.0, 7.0), (7.0, 3.0)], 12);
    }
    s.tube(&[[front[0], 4.0, 20.0], [rear[0], 4.0, 20.0]], 2.0, 8);
    // Caisse : sections serrées, le bas suit les passages de roue.
    let deck = |x: f32| -> (f32, f32) {
        // (hauteur du capot ou de la ceinture, retrait du dessus)
        if x > 34.0 {
            let f = (x - 34.0) / 76.0;
            (62.0 - 5.0 * f - 5.0 * f.powi(6), 5.0 + 5.0 * f * f)
        } else {
            (63.0, 3.5)
        }
    };
    let section = |x: f32, low: f32| {
        let (top, tuck) = deck(x);
        let nose = ((x - 84.0) / 26.0).clamp(0.0, 1.0).powi(2) * 7.0;
        let w = 43.0 - nose;
        rib(x, &[(w - 3.0, low), (w, low + 2.5), (w + 1.2, 48.0), (w - 0.6, top - 6.0), (w - tuck, top), (w - tuck - 9.0, top + 1.0)])
    };
    let steps = |a: f32, b: f32| -> Vec<Vec<Vec3>> {
        let n = ((b - a) / 3.0).ceil() as i32;
        (0..=n).map(|i| a + (b - a) * i as f32 / n as f32).map(|x| section(x, arch(x))).collect()
    };
    s.paint(body, PAINT).loft(&steps(-40.0, 110.0));
    // Benne : plancher et ridelles creuses.
    s.mirrored(|s| {
        let wall: Vec<Vec<Vec3>> = (0..=24)
            .map(|i| {
                let x = -112.0 + 72.0 * i as f32 / 24.0;
                let low = arch(x);
                [(37.5, low), (41.0, low), (44.2, 48.0), (42.4, 57.0), (41.0, 63.0), (37.5, 63.0)]
                    .map(|(y, z)| Vec3::new(x, y, z))
                    .to_vec()
            })
            .collect();
        s.paint(body, PAINT).loft(&wall);
        s.paint(BLACK, MATTE).soft([-76.0, 39.3, 63.8], [36.0, 2.6, 1.3], 0.8);
        s.soft([-58.0 - 14.0, 30.0, 46.0], [24.0, 8.0, 5.0], 2.0);
        // Joints de portes, poignées, marchepied.
        for x in [33.0_f32, 0.0, -36.0] {
            s.paint(0x0F1113, MATTE).soft([x, 43.9, 43.0], [0.45, 0.5, 15.0], 0.3);
        }
        for x in [6.0_f32, -30.0] {
            s.paint(CHROME, METAL).soft([x, 44.8, 51.0], [3.6, 0.8, 1.0], 0.5);
        }
        s.paint(STEEL, METAL).tube(&[[36.0, 40.0, 22.0], [30.0, 47.0, 19.0], [-34.0, 47.0, 19.0], [-38.0, 40.0, 22.0]], 2.1, 8);
        // Élargisseurs d'ailes.
        s.paint(flare, MATTE);
        fender(s, front, 27.0, 40.0, 48.5, -8.0, 188.0);
        fender(s, rear, 27.0, 40.0, 48.5, -8.0, 188.0);
        for x in [front[0], rear[0]] {
            s.paint(0x0E0F11, MATTE).soft([x, 21.0, 34.0], [25.0, 1.0, 14.0], 0.5);
            coilover(s, [x + 5.0, 30.0, 20.0], [x + 9.0, 25.0, 46.0], 3.2);
        }
        // Optiques.
        s.paint(CHROME, METAL).soft([108.0, 30.0, 51.0], [2.4, 8.6, 5.2], 1.4);
        s.paint(WARM, LAMP).soft([109.8, 30.0, 51.0], [1.2, 7.4, 4.0], 1.0);
        s.paint(AMBER, LAMP).soft([106.0, 38.8, 51.0], [3.4, 1.2, 3.4], 0.8);
        s.paint(RED, LAMP).soft([-112.4, 40.5, 52.0], [1.2, 2.6, 8.0], 0.8);
        s.paint(0xF4F6F8, LAMP).soft([-112.6, 40.5, 44.0], [1.1, 2.4, 1.8], 0.6);
        lamp(s, [113.5, 24.0, 30.0], [1.0, 0.0, 0.0], 3.4, WARM);
        // Rétroviseurs.
        s.paint(BLACK, MATTE).tube(&[[28.0, 40.0, 64.0], [27.0, 47.0, 67.0]], 1.0, 6);
        s.paint(body, PAINT).soft([27.0, 50.0, 69.0], [2.2, 4.8, 4.0], 1.6);
        s.paint(CHROME, GLASS).quad(
            Vec3::new(24.7, 53.6, 66.0),
            Vec3::new(24.7, 46.4, 66.0),
            Vec3::new(24.7, 46.4, 72.0),
            Vec3::new(24.7, 53.6, 72.0),
        );
        // Montants de la cabine, d'un seul tenant avec le toit.
        s.paint(body, PAINT).tube(&[[33.0, 38.0, 62.0], [12.0, 33.5, 88.0]], 2.3, 8);
        s.tube(&[[-37.0, 38.0, 62.0], [-31.0, 33.5, 88.0]], 2.8, 8);
        s.paint(0x0F1113, MATTE).tube(&[[-4.0, 38.2, 62.0], [-5.0, 33.8, 88.0]], 2.0, 8);
        // Vitres latérales.
        s.paint(0x22323C, GLASS);
        for (a, b, ta, tb) in [(29.0, -3.0, 12.0, -4.0), (-5.0, -35.0, -6.0, -31.0)] {
            s.sheet(Vec3::new(a, 38.0, 63.0), Vec3::new(b, 38.0, 63.0), Vec3::new(tb, 33.5, 87.0), Vec3::new(ta, 33.5, 87.0));
        }
        seat(s, [2.0, 16.0, 46.0], 0x3B4652);
    });
    s.paint(BLACK, MATTE).soft([-76.0, 0.0, 41.0], [36.0, 38.0, 1.6], 0.6);
    for k in 0..9 {
        s.paint(0x3A3D43, MATTE).soft([-76.0, -32.0 + k as f32 * 8.0, 43.0], [35.0, 1.2, 0.9], 0.5);
    }
    s.paint(body, PAINT).soft([-111.0, 0.0, 52.0], [1.8, 38.0, 11.0], 1.0);
    s.paint(CHROME, METAL).soft([-113.2, 0.0, 57.0], [0.8, 6.0, 1.4], 0.5);
    s.paint(0xF1F3F0, PAINT).soft([-113.2, 0.0, 46.0], [0.6, 9.0, 3.0], 0.3);
    // Pavillon, pare-brise, lunette.
    s.paint(body, PAINT).loft(&[
        rib(13.0, &[(31.0, 86.0), (34.5, 88.0), (30.0, 91.0), (14.0, 92.2)]),
        rib(-8.0, &[(31.5, 86.5), (35.2, 88.6), (31.0, 92.0), (15.0, 93.4)]),
        rib(-32.0, &[(31.0, 86.0), (34.5, 88.0), (30.0, 91.0), (14.0, 92.0)]),
    ]);
    s.paint(0x22323C, GLASS);
    let screen = |x0: f32, x1: f32, bow: f32| -> Vec<Vec<Vec3>> {
        [(x0, 62.5, 37.0), (x1, 88.0, 32.5)]
            .iter()
            .map(|&(x, z, w)| {
                (0..=8)
                    .map(|k| {
                        let t = k as f32 / 4.0 - 1.0;
                        Vec3::new(x + bow * (1.0 - t * t), t * w, z)
                    })
                    .collect()
            })
            .collect()
    };
    s.skin(&screen(33.0, 12.0, 3.5)).skin(&screen(-37.0, -31.0, -1.5));
    for y in [-14.0_f32, 12.0] {
        s.paint(BLACK, MATTE).tube(&[[36.5, y, 63.5], [30.5, y + 15.0, 69.5]], 0.5, 4);
    }
    // Planche de bord et volant.
    s.paint(BLACK, MATTE).soft([27.0, 0.0, 60.0], [6.0, 36.0, 5.0], 2.0);
    steering(&mut s, [17.0, 16.0, 62.0], 7.5);
    // Capot nervuré, prise d'air, calandre.
    for y in [-17.0_f32, 17.0] {
        s.paint(body, PAINT).loft(&[
            [(40.0, 0.0), (40.0, 3.0)].iter().map(|&(x, d)| Vec3::new(x, y + d - 1.5, 61.0)).chain([Vec3::new(40.0, y + 1.0, 64.4), Vec3::new(40.0, y - 1.0, 64.4)]).collect(),
            [(98.0, 0.0), (98.0, 3.0)].iter().map(|&(x, d)| Vec3::new(x, y + d - 1.5, 53.0)).chain([Vec3::new(98.0, y + 1.0, 57.6), Vec3::new(98.0, y - 1.0, 57.6)]).collect(),
        ]);
    }
    s.paint(BLACK, MATTE).soft([60.0, 0.0, 62.5], [11.0, 10.0, 3.2], 1.6);
    s.paint(0x0E0F11, MATTE).soft([109.0, 0.0, 49.0], [1.8, 20.5, 7.0], 0.8);
    for k in 0..4 {
        s.paint(CHROME, METAL).soft([110.8, 0.0, 44.6 + k as f32 * 3.0], [0.8, 19.0, 0.6], 0.3);
    }
    s.paint(CHROME, METAL).lathe([111.4, 0.0, 49.0], [1.0, 0.0, 0.0], &[(0.0, 3.6), (0.8, 3.2)], 16);
    // Pare-chocs, pare-buffle, treuil.
    s.paint(flare, MATTE).soft([109.0, 0.0, 31.0], [5.5, 41.0, 6.0], 2.4);
    s.paint(CHROME, METAL).tube(&[[114.0, -19.0, 30.0], [117.0, -17.0, 50.0], [115.0, -13.0, 57.0], [115.0, 13.0, 57.0], [117.0, 17.0, 50.0], [114.0, 19.0, 30.0]], 1.9, 8);
    s.tube(&[[117.0, -17.0, 44.0], [117.0, 17.0, 44.0]], 1.5, 8);
    s.paint(STEEL, METAL).quad(Vec3::new(92.0, 18.0, 18.0), Vec3::new(92.0, -18.0, 18.0), Vec3::new(112.0, -18.0, 26.0), Vec3::new(112.0, 18.0, 26.0));
    s.paint(flare, MATTE).soft([-112.0, 0.0, 32.0], [4.0, 40.0, 5.0], 2.0);
    s.paint(CHROME, METAL).tube(&[[-100.0, -24.0, 21.0], [-116.0, -25.0, 21.0]], 2.0, 10);
    // Arceau de benne et rampe de projecteurs.
    s.paint(BLACK, PAINT).tube(&[[-46.0, -35.0, 62.0], [-46.0, -33.0, 92.0], [-46.0, -28.0, 97.0], [-46.0, 28.0, 97.0], [-46.0, 33.0, 92.0], [-46.0, 35.0, 62.0]], 2.3, 8);
    s.mirrored(|s| {
        s.tube(&[[-46.0, 33.0, 90.0], [-82.0, 38.0, 64.0]], 1.8, 8);
    });
    for k in 0..4 {
        lamp(&mut s, [-42.0, -19.5 + k as f32 * 13.0, 101.5], [1.0, 0.0, -0.05], 4.3, WARM);
    }
    // Chargement : roue de secours couchée, caisse, jerricans.
    s.paint(0x6D5A36, MATTE).soft([-62.0, -18.0, 52.0], [12.0, 12.0, 9.0], 1.0);
    s.paint(STEEL, METAL).soft([-62.0, -18.0, 55.0], [12.4, 12.4, 0.8], 0.3);
    for y in [14.0_f32, 23.0] {
        s.paint(0x5B6B2F, PAINT).soft([-54.0, y, 53.0], [6.0, 3.6, 10.0], 1.4);
    }
    s.placed([-92.0, 4.0, 51.0], 0.0, |s| {
        s.paint(TYRE, MATTE).ring([0.0; 3], [0.0, 0.0, 1.0], 13.5, 5.0, 24);
        s.paint(STEEL, METAL).lathe([0.0; 3], [0.0, 0.0, 1.0], &[(-3.0, 9.0), (1.0, 9.0), (3.0, 4.0)], 16);
    });
    antenna(&mut s, [26.0, -42.0, 62.0], 62.0, 0xE0531A);
    s
}

fn boat() -> Sculpt {
    let mut s = Sculpt::new();
    let (hull, stripe, teak) = (0xF2F4F5, 0xC7352A, 0xA9713C);
    // (x, demi-largeur au plat-bord, z plat-bord, demi-largeur au bouchain, z bouchain, z quille)
    let frames: [(f32, f32, f32, f32, f32, f32); 8] = [
        (-90.0, 34.0, 25.0, 29.0, 3.0, -7.0),
        (-50.0, 36.5, 25.0, 31.0, 3.0, -9.0),
        (-10.0, 37.0, 26.0, 31.0, 3.5, -10.0),
        (30.0, 34.0, 28.0, 26.0, 5.0, -9.5),
        (62.0, 27.0, 31.0, 17.5, 9.0, -7.0),
        (88.0, 16.5, 34.0, 8.5, 15.0, 0.0),
        (106.0, 6.0, 36.5, 2.6, 23.0, 11.0),
        (113.0, 1.2, 37.5, 0.8, 30.0, 22.0),
    ];
    let shell = |f: &(f32, f32, f32, f32, f32, f32)| {
        let &(x, w, zt, c, zc, zk) = f;
        vec![
            Vec3::new(x, 0.0, zk),
            Vec3::new(x, c * 0.5, zk + (zc - zk) * 0.48),
            Vec3::new(x, c, zc),
            Vec3::new(x, c + 1.4, zc + 1.6),
            Vec3::new(x, (c + w) * 0.5 + 1.8, (zc + zt) * 0.5),
            Vec3::new(x, w, zt),
        ]
    };
    s.mirrored(|s| {
        s.paint(hull, PAINT).skin(&frames.iter().map(shell).collect::<Vec<_>>());
        // Bande de couleur et bourrelet.
        let band: Vec<Vec<Vec3>> = frames
            .iter()
            .map(|f| {
                let p = shell(f);
                let out = Vec3::new(0.0, 0.5, 0.0);
                vec![p[4].lerp(p[5], 0.25) + out, p[4].lerp(p[5], 0.75) + out]
            })
            .collect();
        s.paint(stripe, PAINT).skin(&band);
        let rail: Vec<[f32; 3]> = frames.iter().map(|f| [f.0, f.1 + 0.6, f.2 + 0.4]).collect();
        s.paint(BLACK, MATTE).tube(&rail, 1.7, 8);
        // Plat-bord en teck, paroi intérieure.
        let cap: Vec<Vec<Vec3>> = frames[..6]
            .iter()
            .map(|f| vec![Vec3::new(f.0, f.1, f.2 + 0.8), Vec3::new(f.0, (f.1 - 6.0).max(0.0), f.2 + 1.2)])
            .collect();
        s.paint(teak, PAINT).skin(&cap);
        let inner: Vec<Vec<Vec3>> = frames[..5]
            .iter()
            .map(|f| vec![Vec3::new(f.0, f.1 - 6.0, f.2 + 1.2), Vec3::new(f.0, f.1 - 8.0, 8.5)])
            .collect();
        s.paint(0xDDE1E4, PAINT).skin(&inner);
        // Balcon avant chromé.
        s.paint(CHROME, METAL).tube(
            &[[40.0, 30.0, 30.0], [44.0, 30.0, 42.0], [66.0, 24.0, 44.0], [90.0, 13.0, 47.0], [106.0, 3.0, 49.0], [109.0, 0.0, 49.0]],
            1.0,
            8,
        );
        for (x, y, z) in [(64.0, 24.5, 31.0), (88.0, 14.0, 34.0)] {
            s.tube(&[[x, y, z], [x, y, z + 12.0]], 0.9, 6);
        }
        // Taquets, feux, porte-cannes.
        for x in [-80.0_f32, 30.0] {
            s.soft([x, 31.5, 28.6], [3.4, 0.8, 0.7], 0.4).block([x, 31.5, 27.6], [1.0, 0.7, 0.8]);
        }
        for x in [-60.0_f32, -48.0] {
            s.tube(&[[x, 33.0, 26.0], [x - 4.0, 34.0, 38.0]], 1.5, 8);
        }
        seat(s, [-8.0, 14.0, 20.0], stripe);
        s.paint(CHROME, METAL).tube(&[[-8.0, 14.0, 8.0], [-8.0, 14.0, 18.0]], 2.0, 8);
    });
    // Planchers, pont avant, tableau arrière.
    let sole = |f: &(f32, f32, f32, f32, f32, f32)| vec![Vec3::new(f.0, 8.0 - f.1, 8.5), Vec3::new(f.0, f.1 - 8.0, 8.5)];
    s.paint(teak, PAINT).skin(&frames[..5].iter().map(sole).collect::<Vec<_>>());
    for k in 0..7 {
        s.paint(0x4B3019, MATTE).soft([-28.0, -21.0 + k as f32 * 7.0, 8.7], [60.0, 0.35, 0.3], 0.1);
    }
    let fore: Vec<Vec<Vec3>> = frames[3..]
        .iter()
        .map(|f| (0..=4).map(|k| k as f32 / 2.0 - 1.0).map(|t| Vec3::new(f.0, t * f.1, f.2 + 2.6 * (1.0 - t * t))).collect())
        .collect();
    s.paint(hull, PAINT).skin(&fore);
    s.quad(Vec3::new(30.0, 26.0, 8.5), Vec3::new(30.0, -26.0, 8.5), Vec3::new(30.0, -32.0, 28.0), Vec3::new(30.0, 32.0, 28.0));
    s.soft([-88.0, 0.0, 13.0], [3.0, 31.0, 11.5], 1.5);
    s.paint(0x22323C, GLASS).soft([66.0, 0.0, 33.8], [8.0, 9.0, 0.8], 0.6);
    // Console, instruments, pare-brise bombé.
    s.paint(hull, PAINT).loft(&[
        rib(10.0, &[(22.0, 8.0), (22.0, 30.0), (19.0, 34.0)]),
        rib(18.0, &[(23.0, 8.0), (23.0, 36.0), (20.0, 39.0)]),
        rib(31.0, &[(24.0, 8.0), (24.0, 34.0), (20.0, 37.0)]),
    ]);
    s.paint(BLACK, MATTE).soft([11.5, 0.0, 34.0], [1.6, 17.0, 3.4], 0.8);
    for k in 0..4 {
        s.paint(0x9CF2D8, LAMP).lathe([9.8, -11.0 + k as f32 * 7.3, 34.2], [-1.0, 0.0, 0.1], &[(0.0, 2.2), (0.3, 2.0)], 12);
    }
    steering(&mut s, [4.0, 14.0, 32.0], 7.0);
    let glass: Vec<Vec<Vec3>> = [(31.0, 35.0, 27.0), (20.0, 52.0, 22.0)]
        .iter()
        .map(|&(x, z, w)| {
            (0..=12)
                .map(|k| {
                    let a = (k as f32 / 12.0 - 0.5) * 2.6;
                    Vec3::new(x + 9.0 * a.cos() - 9.0, a.sin() / 1.3_f32.sin() * w, z)
                })
                .collect()
        })
        .collect();
    let rim: Vec<[f32; 3]> = glass[1].iter().map(|p| p.to_array()).collect();
    s.paint(0x3A5A68, GLASS).skin(&glass);
    s.paint(CHROME, METAL).tube(&rim, 0.9, 6);
    // Banquette arrière, arceau de ski, projecteur.
    s.paint(0xE9E4DA, MATTE).soft([-62.0, 0.0, 15.0], [11.0, 26.0, 6.5], 2.4);
    s.soft([-75.0, 0.0, 25.0], [3.6, 26.0, 9.0], 2.2);
    s.paint(stripe, MATTE).soft([-71.0, 0.0, 27.0], [0.8, 24.0, 2.2], 0.6);
    s.paint(CHROME, METAL).tube(&[[-46.0, -33.0, 26.0], [-50.0, -31.0, 62.0], [-52.0, -24.0, 69.0], [-52.0, 24.0, 69.0], [-50.0, 31.0, 62.0], [-46.0, 33.0, 26.0]], 2.1, 10);
    for y in [-12.0_f32, 12.0] {
        lamp(&mut s, [-49.0, y, 73.5], [1.0, 0.0, -0.05], 4.0, WARM);
    }
    s.paint(0x38E070, LAMP).soft([92.0, -12.0, 38.0], [2.0, 1.2, 1.2], 0.6);
    s.paint(RED, LAMP).soft([92.0, 12.0, 38.0], [2.0, 1.2, 1.2], 0.6);
    // Moteur hors-bord : capot, embase, hélice tripale.
    s.paint(0x2A2D33, PAINT).loft(&[
        rib(-112.0, &[(5.0, 26.0), (7.0, 30.0), (6.5, 44.0), (3.5, 48.0)]),
        rib(-104.0, &[(7.5, 24.0), (9.5, 28.0), (9.0, 47.0), (5.0, 52.0)]),
        rib(-93.0, &[(6.5, 25.0), (8.5, 29.0), (7.5, 45.0), (4.0, 49.0)]),
    ]);
    s.paint(stripe, PAINT).soft([-103.0, 0.0, 37.0], [7.0, 9.8, 1.6], 0.8);
    s.paint(0x3A3E46, METAL).soft([-102.0, 0.0, 12.0], [5.0, 2.8, 14.0], 1.4);
    s.soft([-91.5, 0.0, 22.0], [3.0, 7.0, 7.0], 1.2).soft([-106.0, 0.0, -3.0], [9.0, 6.0, 0.8], 0.4);
    s.lathe([-113.0, 0.0, -10.0], [1.0, 0.0, 0.0], &[(0.0, 2.0), (5.0, 3.4), (14.0, 3.0), (19.0, 0.6)], 12);
    for k in 0..3 {
        let (sn, c) = (k as f32 * TAU / 3.0).sin_cos();
        let at = |r: f32, twist: f32, x: f32| {
            Vec3::new(-114.0 + x, c * r - sn * twist, -10.0 + sn * r + c * twist)
        };
        s.paint(STEEL, METAL).sheet(at(1.5, -1.6, 1.4), at(8.0, -3.0, 2.2), at(8.4, 2.6, -1.8), at(1.5, 1.6, -1.4));
    }
    s
}

fn wheel() -> Sculpt {
    let mut s = Sculpt::new();
    wheel_into(&mut s, 1.0);
    s
}

/// Roue tout-terrain d'axe Y centrée sur l'origine : pneu à crampons,
/// jante à branches des deux côtés, disque de frein.
fn wheel_into(s: &mut Sculpt, k: f32) {
    let (r, w, y) = (WHEEL_RADIUS * k, 7.6 * k, [0.0, 1.0, 0.0]);
    s.paint(TYRE, MATTE).lathe(
        [0.0; 3],
        y,
        &[(-w * 0.74, r * 0.56), (-w, r * 0.70), (-w * 0.98, r * 0.84), (-w * 0.72, r * 0.93), (0.0, r * 0.95),
          (w * 0.72, r * 0.93), (w * 0.98, r * 0.84), (w, r * 0.70), (w * 0.74, r * 0.56)],
        28,
    );
    // Crampons en quinconce.
    const LUGS: usize = 18;
    for i in 0..LUGS * 2 {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let a = i as f32 * PI / LUGS as f32;
        let (sn, c) = a.sin_cos();
        let at = |rad: f32, y: f32, slide: f32| Vec3::new(c * rad - sn * slide, y * side, sn * rad + c * slide);
        let (hi, lo, l) = (r * 0.993, r * 0.90, r * 0.085);
        let foot = |rad: f32, grow: f32| {
            vec![at(rad, w * 0.06, -l - grow), at(rad, w * 0.94, -l * 0.5 - grow), at(rad, w * 0.94, l * 1.5 + grow), at(rad, w * 0.06, l + grow)]
        };
        s.loft(&[foot(lo, l * 0.3), foot(hi, 0.0)]);
    }
    for side in [-1.0_f32, 1.0] {
        // Bord de jante, voile en creux, branches, moyeu, écrous.
        s.paint(CHROME, METAL).ring([0.0, side * w * 0.80, 0.0], y, r * 0.55, r * 0.035, 24);
        s.paint(0x17181B, METAL).lathe([0.0, side * w * 0.45, 0.0], [0.0, side, 0.0], &[(0.0, r * 0.54), (w * 0.05, r * 0.52)], 24);
        for b in 0..6 {
            let (sn, c) = (b as f32 * TAU / 6.0).sin_cos();
            let p = |rad: f32, t: f32, d: f32| Vec3::new(c * rad - sn * t, side * w * d, sn * rad + c * t);
            let (t0, t1) = (r * 0.085, r * 0.06);
            s.paint(STEEL, METAL).loft(&[
                vec![p(r * 0.10, -t0, 0.5), p(r * 0.10, t0, 0.5), p(r * 0.10, t0 * 0.7, 0.86), p(r * 0.10, -t0 * 0.7, 0.86)],
                vec![p(r * 0.54, -t1, 0.5), p(r * 0.54, t1, 0.5), p(r * 0.54, t1 * 0.7, 0.76), p(r * 0.54, -t1 * 0.7, 0.76)],
            ]);
            let (sb, cb) = ((b as f32 + 0.5) * TAU / 6.0).sin_cos();
            s.paint(CHROME, METAL).lathe([cb * r * 0.15, side * w * 0.84, sb * r * 0.15], [0.0, side, 0.0], &[(0.0, r * 0.03), (w * 0.08, r * 0.025)], 6);
        }
        s.paint(0x2A2D33, PAINT).lathe([0.0, side * w * 0.5, 0.0], [0.0, side, 0.0], &[(0.0, r * 0.22), (w * 0.36, r * 0.20), (w * 0.5, r * 0.10)], 14);
    }
    s.paint(STEEL, METAL).lathe([0.0; 3], y, &[(-0.8 * k, r * 0.42), (0.8 * k, r * 0.42)], 20);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_fit_their_vehicles() {
        for (name, m) in models() {
            let tris = m.indices.len() / 3;
            println!("{name} : {tris} triangles, {:?} → {:?}", m.bounds_min, m.bounds_max);
            assert!(tris > 800 && tris < 14_000, "{name} : {tris} triangles");
            assert!(m.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|c| c.is_finite())));
            let (lo, hi) = (m.bounds_min, m.bounds_max);
            match name {
                "veh_wheel" => assert!((hi[2] - WHEEL_RADIUS).abs() < 0.5 && (hi[0] - WHEEL_RADIUS).abs() < 0.5),
                "veh_boat" => assert!(lo[2] < -5.0 && hi[0] > 100.0),
                // La caisse ne touche pas le sol.
                _ => assert!(lo[2] > 5.0 && hi[0] > 80.0 && hi[1] < 60.0),
            }
        }
    }
}
