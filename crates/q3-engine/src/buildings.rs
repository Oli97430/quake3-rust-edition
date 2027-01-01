//! Les bâtiments de l'île : modèle, version lointaine et murs solides.
//!
//! Chaque bâtiment est décrit une seule fois par une [`Site`] : poser un
//! mur ajoute à la fois ce que l'on voit et ce qui arrête un corps ou
//! une balle. Maisons, boutiques, églises et hangars se visitent ; les
//! escaliers se montent et les toits portent. Façade vers +X, sol à z = 0.

use crate::sculpt::Sculpt;
use q3_renderer::scenery::{SceneryMesh, SceneryVertex};
use q3_terrain::town::Build;
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// Matières lues par `scenery.wgsl` (alpha de la couleur de sommet).
mod mat {
    /// Enduit, à la couleur de la maison (teinte d'instance).
    pub const PLASTER: u8 = 84;
    /// Peinture de détail, de la couleur donnée.
    pub const TRIM: u8 = 74;
    /// Tôle ondulée.
    pub const SHEET: u8 = 64;
    pub const WOOD: u8 = 54;
    pub const GLASS: u8 = 44;
    pub const CONCRETE: u8 = 34;
    /// Ampoule ou enseigne lumineuse.
    pub const LAMP: u8 = 24;
}
use mat::*;

/// Hauteur d'un étage, dalle comprise, et épaisseur de la dalle.
const STOREY: f32 = 124.0;
const SLAB: f32 = 6.0;

const WHITE: u32 = 0xF2EDE2;
const CEMENT: u32 = 0x9C9890;
const DARK: u32 = 0x2C2F34;
const PLANK: u32 = 0x8A6239;

/// Mur ou dalle solide, dans le repère du bâtiment.
#[derive(Debug, Clone, Copy)]
pub struct Slab {
    pub center: [f32; 2],
    pub half: [f32; 2],
    pub bottom: f32,
    pub top: f32,
}

#[derive(Clone, Copy)]
enum Fill {
    /// Passage libre.
    Open,
    /// Vitre qui arrête les balles.
    Glass,
    /// Fenêtre ouverte, volets de cette couleur rabattus sur le mur.
    Shutters(u32),
}

/// Ouverture dans un mur : position du centre, largeur, allège, linteau.
#[derive(Clone, Copy)]
struct Gap(f32, f32, f32, f32, Fill);

/// Mur droit, le long de X ou de Y.
struct Wall {
    along_x: bool,
    /// Position sur l'autre axe.
    at: f32,
    from: f32,
    to: f32,
    z: [f32; 2],
    /// Côté extérieur (±1) ; 0 = cloison.
    out: f32,
    paint: (u32, u8),
}

const THICK: f32 = 4.0;

struct Site {
    s: Sculpt,
    solids: Vec<Slab>,
    /// Faux : version lointaine, sans intérieur ni petits objets.
    detail: bool,
}

impl Site {
    /// Volume plein : on le voit et on s'y cogne.
    fn mass(&mut self, c: [f32; 3], h: [f32; 3], rgb: u32, m: u8) {
        self.s.paint(rgb, m).block(c, h);
        self.solid(c, h);
    }

    fn solid(&mut self, c: [f32; 3], h: [f32; 3]) {
        self.solids.push(Slab { center: [c[0], c[1]], half: [h[0], h[1]], bottom: c[2] - h[2], top: c[2] + h[2] });
    }

    /// Décor visible de près seulement.
    fn near(&mut self, build: impl FnOnce(&mut Sculpt)) {
        if self.detail {
            build(&mut self.s);
        }
    }

    /// Dalle entre deux coins, dessus à `z`.
    fn floor(&mut self, x: [f32; 2], y: [f32; 2], z: f32, rgb: u32, m: u8) {
        let c = [(x[0] + x[1]) * 0.5, (y[0] + y[1]) * 0.5, z - SLAB * 0.5];
        self.mass(c, [(x[1] - x[0]) * 0.5, (y[1] - y[0]) * 0.5, SLAB * 0.5], rgb, m);
    }

    /// Fondation : le sol fini, enterré de 70 u.
    fn base(&mut self, x: [f32; 2], y: [f32; 2], rgb: u32) {
        let c = [(x[0] + x[1]) * 0.5, (y[0] + y[1]) * 0.5, -35.0];
        self.mass(c, [(x[1] - x[0]) * 0.5, (y[1] - y[0]) * 0.5, 35.0], rgb, CONCRETE);
    }

    fn wall(&mut self, w: Wall, gaps: &[Gap]) {
        let bar = |a: f32, b: f32, z0: f32, z1: f32, off: f32, t: f32| {
            let (m, l) = ((a + b) * 0.5, (b - a) * 0.5);
            let (c, h) = if w.along_x { ([m, w.at + off], [l, t]) } else { ([w.at + off, m], [t, l]) };
            ([c[0], c[1], (z0 + z1) * 0.5], [h[0], h[1], (z1 - z0) * 0.5])
        };
        let (z0, z1) = (w.z[0], w.z[1]);
        let (rgb, m) = w.paint;
        if !self.detail {
            // De loin : un mur plein, les ouvertures peintes dessus.
            let (c, h) = bar(w.from, w.to, z0, z1, 0.0, THICK);
            self.s.paint(rgb, m).block(c, h);
            for g in gaps {
                let (c, h) = bar(g.0 - g.1 * 0.5, g.0 + g.1 * 0.5, z0 + g.2, z0 + g.3, w.out * THICK, 0.8);
                let open = if matches!(g.4, Fill::Glass) { (0x5B7C8C, GLASS) } else { (0x33302C, TRIM) };
                self.s.paint(open.0, open.1).block(c, h);
            }
            return;
        }
        let mut cursor = w.from;
        for &Gap(at, width, sill, top, fill) in gaps {
            let (a, b) = (at - width * 0.5, at + width * 0.5);
            for (from, to, lo, hi) in [(cursor, a, z0, z1), (a, b, z0, z0 + sill), (a, b, z0 + top, z1)] {
                if to - from > 0.1 && hi - lo > 0.1 {
                    let (c, h) = bar(from, to, lo, hi, 0.0, THICK);
                    self.mass(c, h, rgb, m);
                }
            }
            cursor = b;
            // Encadrement débordant des deux côtés.
            let frame = if rgb == WHITE { 0xFFFDF6 } else { WHITE };
            self.s.paint(frame, TRIM);
            for (x0, x1, lo, hi) in [(a - 3.0, a + 1.5, sill, top + 3.0), (b - 1.5, b + 3.0, sill, top + 3.0), (a - 3.0, b + 3.0, top, top + 4.0)] {
                let (c, h) = bar(x0, x1, z0 + lo, z0 + hi, 0.0, THICK + 1.6);
                self.s.block(c, h);
            }
            if sill > 0.0 {
                let (c, h) = bar(a - 5.0, b + 5.0, z0 + sill - 2.0, z0 + sill + 1.0, w.out * 2.0, THICK + 2.6);
                self.s.block(c, h);
            }
            match fill {
                Fill::Open => {}
                Fill::Glass => {
                    let (c, h) = bar(a, b, z0 + sill, z0 + top, 0.0, 0.8);
                    self.mass(c, h, 0x7FA3B3, GLASS);
                    // Petits bois.
                    self.s.paint(frame, TRIM);
                    let n = (width / 42.0).round().max(1.0) as i32;
                    for k in 1..n {
                        let x = a + width * k as f32 / n as f32;
                        let (c, h) = bar(x - 1.0, x + 1.0, z0 + sill, z0 + top, 0.0, 1.8);
                        self.s.block(c, h);
                    }
                }
                Fill::Shutters(color) => {
                    let leaf = width * 0.5;
                    for (x0, x1) in [(a - leaf - 3.0, a - 3.0), (b + 3.0, b + leaf + 3.0)] {
                        let (c, h) = bar(x0, x1, z0 + sill, z0 + top, w.out * (THICK + 1.4), 1.2);
                        self.s.paint(color, WOOD).block(c, h);
                        for k in 0..3 {
                            let z = z0 + sill + (top - sill) * (0.16 + 0.34 * k as f32);
                            let (c, h) = bar(x0 + 1.0, x1 - 1.0, z - 1.6, z + 1.6, w.out * (THICK + 3.0), 0.8);
                            self.s.block(c, h);
                        }
                    }
                }
            }
        }
        if w.to - cursor > 0.1 {
            let (c, h) = bar(cursor, w.to, z0, z1, 0.0, THICK);
            self.mass(c, h, rgb, m);
        }
    }

    /// Volée de marches du point `from`, `n` marches vers `dir` (axe X ou Y).
    fn stairs(&mut self, from: [f32; 3], dir: [f32; 2], half_width: f32, rise: f32, run: f32, color: u32) {
        let n = (rise / 15.0).ceil();
        let (dz, dl) = (rise / n, run / n);
        if !self.detail {
            return;
        }
        for k in 0..n as i32 {
            let (d, top) = ((k as f32 + 0.5) * dl, from[2] + (k + 1) as f32 * dz);
            let c = [from[0] + dir[0] * d, from[1] + dir[1] * d, top - 5.0];
            let h = [
                if dir[0] != 0.0 { dl * 0.5 + 1.0 } else { half_width },
                if dir[1] != 0.0 { dl * 0.5 + 1.0 } else { half_width },
                5.0,
            ];
            self.mass(c, h, color, CONCRETE);
        }
    }

    /// Toit à quatre pans de tôle, débordant de `over`, posé à `z`.
    fn hip(&mut self, x: [f32; 2], y: [f32; 2], z: f32, rise: f32, over: f32, rgb: u32) {
        let (x0, x1, y0, y1) = (x[0] - over, x[1] + over, y[0] - over, y[1] + over);
        let (cx, cy) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
        let flat = ((x1 - x0) * 0.5).min((y1 - y0) * 0.5);
        let (rx, ry) = ((x1 - x0) * 0.5 - flat, (y1 - y0) * 0.5 - flat);
        let p = |x: f32, y: f32, z: f32| glam::Vec3::new(x, y, z);
        let eaves = [p(x0, y0, z), p(x1, y0, z), p(x1, y1, z), p(x0, y1, z)];
        let top = z + rise;
        let ridge = [p(cx - rx, cy - ry, top), p(cx + rx, cy - ry, top), p(cx + rx, cy + ry, top), p(cx - rx, cy + ry, top)];
        self.s.paint(rgb, SHEET);
        for k in 0..4 {
            let n = (k + 1) % 4;
            self.s.quad(eaves[k], eaves[n], ridge[n], ridge[k]);
        }
        // Sous-face et chéneau.
        self.s.paint(WHITE, TRIM).quad(eaves[3], eaves[2], eaves[1], eaves[0]);
        self.near(|s| {
            for k in 0..4 {
                s.paint(WHITE, TRIM).tube(&[eaves[k].to_array(), eaves[(k + 1) % 4].to_array()], 2.4, 5);
                s.paint(rgb, TRIM).tube(&[eaves[k].to_array(), ridge[k].to_array()], 2.2, 5);
            }
            if rx + ry > 1.0 {
                s.tube(&[ridge[0].to_array(), ridge[2].to_array()], 2.6, 5);
            }
        });
        // Le toit porte : des gradins assez bas pour y marcher.
        let n = (rise / 15.0).ceil();
        for k in 0..n as i32 {
            let f = 1.0 - (k as f32 + 0.5) / n;
            self.solid([cx, cy, z + (k as f32 + 0.5) * rise / n], [rx + flat * f, ry + flat * f, rise / n * 0.5]);
        }
    }

    /// Toit à deux pans, faîtage le long de X, et ses pignons.
    fn gable(&mut self, x: [f32; 2], y: [f32; 2], z: f32, rise: f32, over: f32, roof: u32, wall: (u32, u8)) {
        let p = |x: f32, y: f32, z: f32| glam::Vec3::new(x, y, z);
        let cy = (y[0] + y[1]) * 0.5;
        for px in x {
            self.s.paint(wall.0, wall.1).sheet(p(px, y[0], z), p(px, y[1], z), p(px, cy, z + rise), p(px, cy, z + rise));
        }
        let drop = over * rise / (y[1] - cy);
        let (x0, x1) = (x[0] - over, x[1] + over);
        self.s.paint(roof, SHEET);
        for (edge, side) in [(y[0] - over, -1.0_f32), (y[1] + over, 1.0)] {
            let low = z - drop;
            let q = [p(x0, edge, low), p(x1, edge, low), p(x1, cy, z + rise), p(x0, cy, z + rise)];
            let up = glam::Vec3::Z * 3.0;
            if side < 0.0 {
                self.s.quad(q[0] + up, q[1] + up, q[2] + up, q[3] + up).quad(q[3], q[2], q[1], q[0]);
            } else {
                self.s.quad(q[3] + up, q[2] + up, q[1] + up, q[0] + up).quad(q[0], q[1], q[2], q[3]);
            }
        }
        self.near(|s| {
            s.paint(roof, TRIM).tube(&[[x0, cy, z + rise + 3.0], [x1, cy, z + rise + 3.0]], 3.0, 6);
        });
        // Les versants portent, et laissent le volume libre dessous.
        let n = (rise / 15.0).ceil();
        let half = (y[1] - y[0]) * 0.5;
        for k in 0..n as i32 {
            let (a, b) = (half * (1.0 - k as f32 / n), half * (1.0 - (k + 1) as f32 / n));
            let top = z + (k as f32 + 0.5) * rise / n;
            for side in [-1.0_f32, 1.0] {
                self.solid([(x[0] + x[1]) * 0.5, cy + side * (a + b) * 0.5, top - 5.0], [(x[1] - x[0]) * 0.5, (a - b) * 0.5 + 1.0, 9.0]);
            }
        }
    }

    /// Muret plein autour d'un toit plat ; `gap` = passage côté −Y (x0, x1).
    fn parapet(&mut self, x: [f32; 2], y: [f32; 2], z: f32, h: f32, rgb: u32, m: u8) {
        let (cx, cy) = ((x[0] + x[1]) * 0.5, (y[0] + y[1]) * 0.5);
        let (hx, hy) = ((x[1] - x[0]) * 0.5, (y[1] - y[0]) * 0.5);
        for side in [-1.0_f32, 1.0] {
            self.mass([cx, cy + side * (hy - 3.0), z + h * 0.5], [hx, 3.0, h * 0.5], rgb, m);
        }
        self.mass([x[1] - 3.0, cy, z + h * 0.5], [3.0, hy, h * 0.5], rgb, m);
    }

    /// Garde-corps à barreaux entre deux points d'un même axe.
    fn railing(&mut self, a: [f32; 2], b: [f32; 2], z: f32, rgb: u32) {
        let (c, h) = ([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5], [(b[0] - a[0]).abs() * 0.5 + 1.2, (b[1] - a[1]).abs() * 0.5 + 1.2]);
        self.solid([c[0], c[1], z + 17.0], [h[0], h[1], 17.0]);
        let n = (((b[0] - a[0]).abs() + (b[1] - a[1]).abs()) / 11.0).ceil() as i32;
        self.s.paint(rgb, TRIM).block([c[0], c[1], z + 34.0], [h[0], h[1], 1.6]);
        self.near(|s| {
            s.block([c[0], c[1], z + 5.0], [h[0], h[1], 1.0]);
            for k in 0..=n {
                let t = k as f32 / n as f32;
                s.block([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, z + 17.0], [0.9, 0.9, 17.0]);
            }
        });
    }

    fn bulb(&mut self, at: [f32; 3], r: f32) {
        self.near(|s| {
            s.paint(0xFFE2A8, LAMP).soft(at, [r, r, r * 0.6], r * 0.4);
        });
    }
}

/// Table et deux bancs.
fn table(site: &mut Site, x: f32, y: f32) {
    site.near(|s| {
        s.paint(PLANK, WOOD).soft([x, y, 29.0], [22.0, 34.0, 2.0], 1.0);
        for (a, b) in [(-18.0, -29.0), (18.0, -29.0), (-18.0, 29.0), (18.0, 29.0)] {
            s.block([x + a, y + b, 14.0], [2.0, 2.0, 14.0]);
        }
        for side in [-1.0_f32, 1.0] {
            s.soft([x + side * 34.0, y, 16.0], [6.0, 30.0, 1.6], 0.8);
            s.block([x + side * 34.0, y - 24.0, 7.0], [4.0, 1.6, 7.0]).block([x + side * 34.0, y + 24.0, 7.0], [4.0, 1.6, 7.0]);
        }
    });
    if site.detail {
        site.solid([x, y, 15.0], [22.0, 34.0, 15.0]);
    }
}

fn bed(site: &mut Site, x: f32, y: f32, cloth: u32) {
    site.near(|s| {
        s.paint(PLANK, WOOD).soft([x, y, 10.0], [44.0, 27.0, 6.0], 1.0).soft([x - 44.0, y, 22.0], [2.0, 28.0, 20.0], 1.0);
        s.paint(WHITE, TRIM).soft([x, y, 19.0], [42.0, 25.0, 5.0], 3.0).soft([x - 31.0, y, 26.0], [8.0, 18.0, 3.5], 2.5);
        s.paint(cloth, TRIM).soft([x + 9.0, y, 21.5], [32.0, 26.0, 4.5], 2.5);
    });
    if site.detail {
        site.solid([x, y, 12.0], [44.0, 27.0, 12.0]);
    }
}

fn shelf(site: &mut Site, x: f32, y: f32, along_y: bool, half: f32, goods: bool) {
    let h = if along_y { [9.0, half] } else { [half, 9.0] };
    if !site.detail {
        return;
    }
    site.solid([x, y, 41.0], [h[0], h[1], 41.0]);
    for k in 0..4 {
        site.s.paint(PLANK, WOOD).block([x, y, 3.0 + k as f32 * 25.0], [h[0], h[1], 1.4]);
    }
    for side in [-1.0_f32, 1.0] {
        let at = if along_y { [x, y + side * half, 41.0] } else { [x + side * half, y, 41.0] };
        site.s.block(at, if along_y { [9.0, 1.4, 41.0] } else { [1.4, 9.0, 41.0] });
    }
    if goods {
        const TINS: [u32; 6] = [0xC8352B, 0xE8B32A, 0x2F7DB5, 0x4E9A48, 0xE9E3D2, 0xD9702A];
        let n = (half / 7.5) as i32;
        for row in 0..3 {
            for k in 0..n {
                let d = -half + 7.0 + k as f32 * 15.0;
                let size = 4.0 + ((k * 7 + row * 5) % 4) as f32;
                let at = if along_y { [x, y + d, 0.0] } else { [x + d, y, 0.0] };
                let z = 4.4 + row as f32 * 25.0 + size;
                site.s.paint(TINS[((k * 5 + row * 3) % 6) as usize], TRIM).soft([at[0], at[1], z], [5.5, 5.5, size], 1.2);
            }
        }
    }
}

/// Chauffe-eau solaire : panneau incliné et ballon, comme sur tous les
/// toits de l'île.
fn solar(site: &mut Site, x: f32, y: f32, z: f32) {
    site.near(|s| {
        let p = |dx: f32, dy: f32, dz: f32| glam::Vec3::new(x + dx, y + dy, z + dz);
        s.paint(0x1E2C44, GLASS).sheet(p(26.0, -26.0, 4.0), p(26.0, 26.0, 4.0), p(-20.0, 26.0, 26.0), p(-20.0, -26.0, 26.0));
        s.paint(WHITE, TRIM).lathe([x - 25.0, y, z + 31.0], [0.0, 1.0, 0.0], &[(-30.0, 3.0), (-28.0, 9.0), (28.0, 9.0), (30.0, 3.0)], 12);
        for side in [-1.0_f32, 1.0] {
            s.paint(CEMENT, TRIM).tube(&[[x - 22.0, y + side * 22.0, z], [x - 22.0, y + side * 22.0, z + 24.0]], 1.4, 5);
        }
    });
}

fn creole(t: &mut Site) {
    let (green, roof) = (0x2F6B52, 0xA63E2C);
    let wall = (WHITE, PLASTER);
    t.base([-180.0, 180.0], [-150.0, 150.0], CEMENT);
    let sh = Fill::Shutters(green);
    t.wall(Wall { along_x: false, at: 101.0, from: -140.0, to: 140.0, z: [0.0, 118.0], out: 1.0, paint: wall },
        &[Gap(-84.0, 46.0, 40.0, 92.0, sh), Gap(0.0, 72.0, 0.0, 96.0, Fill::Open), Gap(84.0, 46.0, 40.0, 92.0, sh)]);
    t.wall(Wall { along_x: false, at: -171.0, from: -140.0, to: 140.0, z: [0.0, 118.0], out: -1.0, paint: wall },
        &[Gap(-70.0, 68.0, 0.0, 96.0, Fill::Open), Gap(70.0, 46.0, 40.0, 92.0, sh)]);
    for side in [-1.0_f32, 1.0] {
        t.wall(Wall { along_x: true, at: side * 136.0, from: -175.0, to: 105.0, z: [0.0, 118.0], out: side, paint: wall },
            &[Gap(-108.0, 46.0, 40.0, 92.0, sh), Gap(30.0, 46.0, 40.0, 92.0, sh)]);
    }
    if t.detail {
        let inner = (0xE9E2CF, TRIM);
        t.wall(Wall { along_x: false, at: -40.0, from: -132.0, to: 132.0, z: [0.0, 118.0], out: 0.0, paint: inner },
            &[Gap(-70.0, 68.0, 0.0, 96.0, Fill::Open), Gap(70.0, 68.0, 0.0, 96.0, Fill::Open)]);
        t.wall(Wall { along_x: true, at: 0.0, from: -167.0, to: -44.0, z: [0.0, 118.0], out: 0.0, paint: inner }, &[]);
        t.near(|s| {
            s.paint(0xB98B5A, WOOD).block([-35.0, 0.0, 0.3], [134.0, 132.0, 0.5]);
        });
        table(t, 42.0, 84.0);
        bed(t, -112.0, 104.0, 0x2F7DB5);
        shelf(t, 20.0, -122.0, false, 44.0, true);
        shelf(t, -60.0, -40.0, true, 30.0, true);
        t.bulb([30.0, 0.0, 113.0], 5.0);
        t.bulb([-105.0, 70.0, 113.0], 5.0);
        t.bulb([-105.0, -70.0, 113.0], 5.0);
    }
    t.floor([-175.0, 105.0], [-140.0, 140.0], 124.0, WHITE, TRIM);
    t.hip([-175.0, 105.0], [-140.0, 140.0], 124.0, 92.0, 16.0, roof);
    // Varangue : toit en appentis, poteaux, balustrade et lambrequin.
    let p = |x: f32, y: f32, z: f32| glam::Vec3::new(x, y, z);
    t.s.paint(roof, SHEET).sheet(p(186.0, -156.0, 102.0), p(186.0, 156.0, 102.0), p(100.0, 156.0, 126.0), p(100.0, -156.0, 126.0));
    t.solid([143.0, 0.0, 109.0], [43.0, 156.0, 6.0]);
    for k in 0..5 {
        let y = -138.0 + 69.0 * k as f32;
        // (Pas de poteau dans l'axe de la porte.)
        if k != 2 {
            t.mass([172.0, y, 51.0], [3.4, 3.4, 51.0], WHITE, TRIM);
            t.near(|s| {
                s.soft([172.0, y, 6.0], [5.0, 5.0, 6.0], 1.0).soft([172.0, y, 97.0], [5.4, 5.4, 2.6], 1.0);
                for side in [-1.0_f32, 1.0] {
                    s.tube(&[[172.0, y, 80.0], [172.0, y + side * 7.0, 90.0], [172.0, y + side * 20.0, 97.0]], 1.3, 5);
                }
            });
        }
    }
    for side in [-1.0_f32, 1.0] {
        t.railing([172.0, side * 138.0], [172.0, side * 40.0], 0.0, WHITE);
        t.railing([108.0, side * 138.0], [172.0, side * 138.0], 0.0, WHITE);
    }
    t.near(|s| {
        s.paint(WHITE, TRIM).block([184.5, 0.0, 99.0], [0.8, 156.0, 2.0]);
        for k in 0..31 {
            let y = -150.0 + 10.0 * k as f32;
            s.sheet(p(184.5, y - 5.0, 98.0), p(184.5, y + 5.0, 98.0), p(184.5, y + 2.4, 90.0), p(184.5, y - 2.4, 90.0));
        }
        // Fauteuil, pots de fleurs.
        s.paint(PLANK, WOOD).soft([140.0, 100.0, 15.0], [13.0, 13.0, 2.0], 1.0).soft([127.0, 100.0, 28.0], [2.0, 13.0, 14.0], 1.0);
        for (x, y) in [(190.0, 52.0), (190.0, -52.0), (150.0, -126.0)] {
            s.paint(0xB5643C, TRIM).lathe([x, y, 0.0], [0.0, 0.0, 1.0], &[(-4.0, 5.0), (13.0, 8.0), (15.0, 8.6)], 10);
            s.paint(0x3B7A34, TRIM).lathe([x, y, 15.0], [0.0, 0.0, 1.0], &[(0.0, 5.0), (7.0, 12.0), (15.0, 10.0), (21.0, 3.0)], 9);
            for a in 0..5 {
                let (sn, c) = (a as f32 * TAU / 5.0).sin_cos();
                s.paint(0xD8336B, TRIM).soft([x + c * 9.0, y + sn * 9.0, 30.0], [2.4, 2.4, 2.4], 1.2);
            }
        }
    });
    t.bulb([140.0, 0.0, 104.0], 4.5);
}

fn hut(t: &mut Site) {
    let wall = (0xB79A72, WOOD);
    t.base([-105.0, 100.0], [-90.0, 90.0], CEMENT);
    let sh = Fill::Shutters(0x3C7F9B);
    t.wall(Wall { along_x: false, at: 86.0, from: -80.0, to: 80.0, z: [0.0, 112.0], out: 1.0, paint: wall },
        &[Gap(-28.0, 68.0, 0.0, 94.0, Fill::Open), Gap(44.0, 36.0, 42.0, 88.0, sh)]);
    t.wall(Wall { along_x: false, at: -96.0, from: -80.0, to: 80.0, z: [0.0, 96.0], out: -1.0, paint: wall }, &[Gap(0.0, 40.0, 42.0, 86.0, sh)]);
    for side in [-1.0_f32, 1.0] {
        t.wall(Wall { along_x: true, at: side * 76.0, from: -100.0, to: 90.0, z: [0.0, 100.0], out: side, paint: wall }, &[Gap(-5.0, 40.0, 42.0, 86.0, sh)]);
    }
    let p = |x: f32, y: f32, z: f32| glam::Vec3::new(x, y, z);
    // Un seul pan de tôle, dont l'avancée protège la porte.
    let sides = [p(128.0, -96.0, 122.0), p(128.0, 96.0, 122.0), p(-114.0, 96.0, 97.0), p(-114.0, -96.0, 97.0)];
    t.s.paint(0x8E9CA3, SHEET).sheet(sides[0], sides[1], sides[2], sides[3]);
    for k in 0..4 {
        t.solid([-84.0 + 60.5 * k as f32, 0.0, 97.0 + 6.2 * k as f32], [30.5, 96.0, 4.0]);
    }
    for side in [-1.0_f32, 1.0] {
        t.mass([120.0, side * 84.0, 60.0], [2.6, 2.6, 60.0], PLANK, WOOD);
    }
    if t.detail {
        bed(t, -45.0, -46.0, 0xC8352B);
        shelf(t, -60.0, 62.0, false, 32.0, true);
        t.bulb([0.0, 0.0, 100.0], 4.0);
        t.near(|s| {
            // Citerne d'eau de pluie et tas de bois.
            s.paint(0x3B6FA0, TRIM).lathe([-70.0, 108.0, 0.0], [0.0, 0.0, 1.0], &[(0.0, 20.0), (50.0, 20.0), (56.0, 8.0)], 14);
            for k in 0..9 {
                let (row, z) = ((k % 3) as f32, (k / 3) as f32);
                s.paint(0x6B4A2C, WOOD).tube(&[[20.0, -90.0 - row * 9.0, 4.5 + z * 8.5], [66.0, -90.0 - row * 9.0, 4.5 + z * 8.5]], 4.2, 7);
            }
        });
    }
}

fn villa(t: &mut Site) {
    let wall = (WHITE, PLASTER);
    let (slate, rail) = (0x59636B, 0x3A4046);
    t.base([-155.0, 165.0], [-140.0, 140.0], CEMENT);
    let (xr, yr) = ([-150.0, 110.0], [-135.0, 135.0]);
    for floor in 0..2 {
        let z = [floor as f32 * STOREY, (floor + 1) as f32 * STOREY - SLAB];
        let front: &[Gap] = if floor == 0 {
            &[Gap(-72.0, 96.0, 20.0, 96.0, Fill::Glass), Gap(40.0, 72.0, 0.0, 98.0, Fill::Open)]
        } else {
            &[Gap(-80.0, 54.0, 38.0, 96.0, Fill::Open), Gap(0.0, 76.0, 0.0, 98.0, Fill::Open), Gap(86.0, 54.0, 38.0, 96.0, Fill::Open)]
        };
        t.wall(Wall { along_x: false, at: 106.0, from: -135.0, to: 135.0, z, out: 1.0, paint: wall }, front);
        t.wall(Wall { along_x: false, at: -146.0, from: -135.0, to: 135.0, z, out: -1.0, paint: wall },
            &[Gap(-60.0, 50.0, 44.0, 96.0, Fill::Glass), Gap(50.0, 50.0, 44.0, 96.0, Fill::Glass)]);
        for side in [-1.0_f32, 1.0] {
            t.wall(Wall { along_x: true, at: side * 131.0, from: -142.0, to: 102.0, z, out: side, paint: wall },
                &[Gap(-60.0, 50.0, 40.0, 96.0, if floor == 0 { Fill::Glass } else { Fill::Open }), Gap(50.0, 50.0, 40.0, 96.0, Fill::Open)]);
        }
    }
    if t.detail {
        // Étage : dalle percée au-dessus de l'escalier.
        let tile = 0xC9BBA3;
        t.floor([-88.0, xr[1]], yr, STOREY, tile, TRIM);
        t.floor([xr[0], -88.0], [100.0, yr[1]], STOREY, tile, TRIM);
        t.floor([xr[0], -88.0], [yr[0], -66.0], STOREY, tile, TRIM);
        t.stairs([-116.0, -100.0, 0.0], [0.0, 1.0], 25.0, STOREY, 200.0, CEMENT);
        t.railing([-86.0, -66.0], [-86.0, 72.0], STOREY, rail);
        // Toit : même chose, l'escalier longe le pignon.
        t.floor([62.0, xr[1]], yr, 2.0 * STOREY, CEMENT, CONCRETE);
        t.floor([xr[0], -92.0], yr, 2.0 * STOREY, CEMENT, CONCRETE);
        t.floor([-92.0, 62.0], [-76.0, yr[1]], 2.0 * STOREY, CEMENT, CONCRETE);
        t.stairs([66.0, -102.0, STOREY], [-1.0, 0.0], 24.0, STOREY, 158.0, CEMENT);
        t.railing([-90.0, -74.0], [62.0, -74.0], 2.0 * STOREY, rail);
        t.near(|s| {
            s.paint(tile, TRIM).block([-20.0, 0.0, 0.3], [126.0, 127.0, 0.5]);
            // Canapé et table basse.
            s.paint(0x3F6C74, TRIM).soft([30.0, 104.0, 13.0], [44.0, 15.0, 7.0], 3.0).soft([30.0, 118.0, 26.0], [44.0, 5.0, 13.0], 3.0);
            s.soft([-12.0, 106.0, 21.0], [5.0, 15.0, 6.0], 2.5).soft([72.0, 106.0, 21.0], [5.0, 15.0, 6.0], 2.5);
            s.paint(PLANK, WOOD).soft([30.0, 70.0, 12.0], [22.0, 11.0, 2.0], 1.0).block([30.0, 70.0, 5.0], [16.0, 6.0, 5.0]);
        });
        t.solid([30.0, 110.0, 12.0], [48.0, 20.0, 12.0]);
        // Cuisine.
        t.mass([14.0, -112.0, 20.0], [46.0, 14.0, 20.0], 0xE7E4DD, TRIM);
        t.near(|s| {
            s.paint(DARK, TRIM).soft([14.0, -112.0, 41.0], [48.0, 15.5, 1.6], 0.8);
            s.paint(WHITE, TRIM).soft([78.0, -112.0, 40.0], [14.0, 14.0, 40.0], 2.0);
        });
        t.near(|s| {
            // Lit de l'étage, posé sur la dalle.
            s.placed([10.0, 96.0, STOREY], 0.0, |s| {
                s.paint(PLANK, WOOD).soft([0.0, 0.0, 9.0], [44.0, 30.0, 6.0], 1.0);
                s.paint(0xD9A441, TRIM).soft([6.0, 0.0, 19.0], [36.0, 29.0, 6.0], 3.0);
                s.paint(WHITE, TRIM).soft([-33.0, 0.0, 20.0], [9.0, 27.0, 6.0], 3.0);
            });
        });
        t.solid([10.0, 96.0, STOREY + 12.0], [44.0, 30.0, 12.0]);
        for z in [STOREY - 10.0, 2.0 * STOREY - 10.0] {
            t.bulb([20.0, 20.0, z], 6.0);
        }
    } else {
        t.floor(xr, yr, 2.0 * STOREY, CEMENT, CONCRETE);
    }
    t.parapet(xr, yr, 2.0 * STOREY, 26.0, WHITE, PLASTER);
    t.mass([-147.0, 0.0, 2.0 * STOREY + 13.0], [3.0, 135.0, 13.0], WHITE, PLASTER);
    // Balcon sur pilotis et bandeau d'ardoise.
    t.floor([110.0, 165.0], [-100.0, 100.0], STOREY, CEMENT, CONCRETE);
    for side in [-1.0_f32, 1.0] {
        t.mass([158.0, side * 92.0, 59.0], [5.0, 5.0, 59.0], WHITE, PLASTER);
        t.railing([112.0, side * 98.0], [163.0, side * 98.0], STOREY, rail);
    }
    t.railing([163.0, -98.0], [163.0, 98.0], STOREY, rail);
    t.s.paint(slate, TRIM).block([111.5, 0.0, 2.0 * STOREY - 3.0], [1.5, 136.0, 6.0]);
    t.floor([104.0, 150.0], [-60.0, 60.0], 2.0 * STOREY - 14.0, slate, TRIM);
    solar(t, -115.0, 70.0, 2.0 * STOREY);
    t.near(|s| {
        // Climatiseurs et antenne.
        for z in [90.0, 214.0] {
            s.paint(WHITE, TRIM).soft([-156.0, 0.0, z], [6.0, 15.0, 10.0], 1.4);
            s.paint(DARK, TRIM).lathe([-162.0, -4.0, z], [-1.0, 0.0, 0.0], &[(0.0, 7.5), (0.4, 7.0)], 12);
        }
        s.paint(CEMENT, TRIM).tube(&[[95.0, 120.0, 248.0], [95.0, 120.0, 312.0]], 1.2, 5);
        for k in 0..4 {
            s.tube(&[[95.0, 106.0 + k as f32, 290.0 + k as f32 * 6.0], [95.0, 134.0 - k as f32, 290.0 + k as f32 * 6.0]], 0.7, 4);
        }
    });
    t.bulb([130.0, 40.0, 112.0], 5.0);
}

fn block(t: &mut Site) {
    const LEVELS: i32 = 4;
    let top = LEVELS as f32 * STOREY;
    t.base([-165.0, 170.0], [-210.0, 210.0], CEMENT);
    // Étages habités, non visitables : un seul volume.
    t.mass([55.0, 0.0, top * 0.5], [110.0, 205.0, top * 0.5], WHITE, PLASTER);
    t.parapet([-55.0, 165.0], [-205.0, 205.0], top, 30.0, WHITE, PLASTER);
    // (Ouvert en haut de l'escalier.)
    t.mass([-52.0, 53.5, top + 15.0], [3.0, 151.5, 15.0], WHITE, PLASTER);
    t.mass([-52.0, -186.5, top + 15.0], [3.0, 18.5, 15.0], WHITE, PLASTER);
    let accents = [0xC8553D, 0x2F7D8C, 0xD9A441, 0x6A8F4E];
    for level in 0..LEVELS {
        let z = level as f32 * STOREY;
        // Bandeau de dalle.
        t.s.paint(0xDAD5CA, TRIM).block([55.0, 0.0, z + STOREY - 3.0], [112.0, 207.0, 3.0]);
        for k in 0..4 {
            let y = -150.0 + 100.0 * k as f32;
            if level == 0 {
                // Rez-de-chaussée : vitrines, stores et enseignes.
                let c = accents[k as usize];
                t.s.paint(0x6E8E9C, GLASS).block([165.4, y, 48.0], [1.0, 40.0, 44.0]);
                t.s.paint(c, TRIM).block([167.0, y, 104.0], [3.0, 44.0, 8.0]);
                t.near(|s| {
                    s.paint(0x3A4046, TRIM);
                    for (dy, h) in [(-41.0, 1.6), (0.0, 1.2), (41.0, 1.6)] {
                        s.block([166.6, y + dy, 48.0], [1.6, h, 46.0]);
                    }
                    let p = |x: f32, y: f32, z: f32| glam::Vec3::new(x, y, z);
                    for b in 0..8 {
                        let (a, e) = (y - 42.0 + b as f32 * 10.5, y - 31.5 + b as f32 * 10.5);
                        s.paint(if b % 2 == 0 { c } else { WHITE }, TRIM).sheet(p(205.0, a, 82.0), p(205.0, e, 82.0), p(167.0, e, 97.0), p(167.0, a, 97.0));
                    }
                    s.paint(0xFFE9C0, LAMP).block([170.4, y, 104.0], [0.6, 26.0, 3.0]);
                });
                continue;
            }
            // Portes-fenêtres, balcons, linge qui sèche.
            t.s.paint(0x5B7C8C, GLASS).block([165.4, y, z + 52.0], [1.0, 24.0, 46.0]);
            t.floor([165.0, 205.0], [y - 42.0, y + 42.0], z + 2.0, 0xDAD5CA, TRIM);
            t.railing([203.0, y - 40.0], [203.0, y + 40.0], z + 2.0, 0x3A4046);
            t.near(|s| {
                s.paint(WHITE, TRIM);
                for dy in [-25.0_f32, 0.0, 25.0] {
                    s.block([166.8, y + dy, z + 52.0], [1.8, 1.4, 47.0]);
                }
                s.block([166.8, y, z + 99.0], [2.2, 27.0, 1.8]);
                for side in [-1.0_f32, 1.0] {
                    s.paint(0x3A4046, TRIM).block([184.0, y + side * 41.0, z + 36.0], [20.0, 0.9, 1.4]);
                    for b in 0..4 {
                        s.block([170.0 + b as f32 * 9.0, y + side * 41.0, z + 19.0], [0.8, 0.8, 17.0]);
                    }
                }
                if (level + k) % 3 == 0 {
                    for (b, c) in accents.iter().enumerate() {
                        s.paint(*c, TRIM).block([200.0, y - 26.0 + b as f32 * 17.0, z + 26.0], [0.5, 6.5, 9.0]);
                    }
                }
                if (level * 3 + k) % 4 == 1 {
                    s.paint(WHITE, TRIM).soft([174.0, y + 32.0, z + 12.0], [7.0, 9.0, 8.0], 1.2);
                }
            });
        }
        // Pignons et arrière.
        for side in [-1.0_f32, 1.0] {
            for x in [0.0_f32, 100.0] {
                t.s.paint(0x5B7C8C, GLASS).block([x, side * 205.6, z + 68.0], [18.0, 0.8, 26.0]);
                t.near(|s| {
                    s.paint(WHITE, TRIM).block([x, side * 206.6, z + 40.0], [22.0, 2.4, 1.8]).block([x, side * 206.4, z + 68.0], [1.2, 1.4, 26.0]);
                });
            }
        }
    }
    // Escalier extérieur à deux volées, du sol au toit.
    for level in 0..LEVELS {
        let z = level as f32 * STOREY;
        let up = level % 2 == 0;
        let (x, from, dir) = if up { (-82.0, -100.0, 1.0) } else { (-137.0, 100.0, -1.0) };
        t.stairs([x, from, z], [0.0, dir], 26.0, STOREY, 200.0, CEMENT);
        let y = if up { [100.0, 165.0] } else { [-165.0, -100.0] };
        t.floor([-165.0, -55.0], y, z + STOREY, CEMENT, CONCRETE);
        t.railing([-163.0, y[0] + 2.0], [-163.0, y[1] - 2.0], z + STOREY, DARK);
        let end = if up { y[1] - 2.0 } else { y[0] + 2.0 };
        t.railing([-163.0, end], [-57.0, end], z + STOREY, DARK);
    }
    for y in [-162.0_f32, 162.0] {
        t.mass([-161.0, y, top * 0.5], [4.0, 4.0, top * 0.5], CEMENT, CONCRETE);
    }
    // Édicule, citernes et paraboles sur le toit.
    t.mass([70.0, -140.0, top + 40.0], [40.0, 40.0, 40.0], WHITE, PLASTER);
    solar(t, 90.0, 110.0, top);
    solar(t, 90.0, 20.0, top);
    t.mass([0.0, 110.0, top + 24.0], [24.0, 24.0, 24.0], 0x2E3B46, TRIM);
    t.near(|s| {
        s.paint(WHITE, TRIM).lathe([70.0, -140.0, top + 92.0], [1.0, 0.3, 0.6], &[(0.0, 2.0), (3.0, 11.0), (8.0, 19.0)], 16);
        s.tube(&[[70.0, -140.0, top + 78.0], [70.0, -140.0, top + 94.0]], 1.8, 6);
    });
}

fn shop(t: &mut Site) {
    let wall = (WHITE, PLASTER);
    let sign = 0xC8352B;
    t.base([-120.0, 125.0], [-140.0, 140.0], CEMENT);
    t.wall(Wall { along_x: false, at: 91.0, from: -135.0, to: 135.0, z: [0.0, 130.0], out: 1.0, paint: wall },
        &[Gap(-45.0, 130.0, 0.0, 98.0, Fill::Open), Gap(82.0, 64.0, 26.0, 94.0, Fill::Glass)]);
    t.wall(Wall { along_x: false, at: -111.0, from: -135.0, to: 135.0, z: [0.0, 130.0], out: -1.0, paint: wall }, &[Gap(90.0, 68.0, 0.0, 94.0, Fill::Open)]);
    for side in [-1.0_f32, 1.0] {
        t.wall(Wall { along_x: true, at: side * 131.0, from: -107.0, to: 87.0, z: [0.0, 130.0], out: side, paint: wall }, &[Gap(-10.0, 60.0, 62.0, 100.0, Fill::Glass)]);
    }
    t.floor([-115.0, 95.0], [-135.0, 135.0], 136.0, CEMENT, CONCRETE);
    t.parapet([-115.0, 95.0], [-135.0, 135.0], 136.0, 30.0, WHITE, PLASTER);
    // Fronton et enseigne.
    t.mass([96.0, 0.0, 158.0], [5.0, 120.0, 24.0], sign, TRIM);
    t.s.paint(0xFFE9C0, LAMP).block([101.6, 0.0, 158.0], [0.8, 92.0, 9.0]);
    t.near(|s| {
        // « BAZAR » en lettres bâtons.
        const LETTERS: [[u8; 7]; 5] = [
            [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
            [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
            [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        ];
        s.paint(0x8E1E16, TRIM);
        for (l, rows) in LETTERS.iter().enumerate() {
            for (r, bits) in rows.iter().enumerate() {
                for c in 0..5 {
                    if bits >> (4 - c) & 1 == 1 {
                        // (Vu de la rue, +Y est à droite… donc −Y à gauche.)
                        let y = -58.0 + l as f32 * 25.0 + c as f32 * 3.6;
                        s.block([102.8, y, 164.5 - r as f32 * 2.2], [0.5, 1.9, 1.2]);
                    }
                }
            }
        }
        let p = |x: f32, y: f32, z: f32| glam::Vec3::new(x, y, z);
        for b in 0..16 {
            let (a, e) = (-118.0 + b as f32 * 14.75, -103.25 + b as f32 * 14.75);
            s.paint(if b % 2 == 0 { sign } else { WHITE }, TRIM);
            s.sheet(p(146.0, a, 96.0), p(146.0, e, 96.0), p(96.0, e, 118.0), p(96.0, a, 118.0));
            s.sheet(p(146.0, a, 88.0), p(146.0, e, 88.0), p(146.0, e, 96.0), p(146.0, a, 96.0));
        }
        for y in [-117.0_f32, 117.0] {
            s.paint(CEMENT, TRIM).tube(&[[96.0, y, 84.0], [145.0, y, 95.0]], 1.2, 5);
        }
        s.paint(0xB9AE98, TRIM).block([-12.0, 0.0, 0.3], [98.0, 126.0, 0.5]);
        // Étal de fruits devant la vitrine.
        s.paint(PLANK, WOOD).soft([118.0, 84.0, 14.0], [14.0, 34.0, 13.0], 1.0);
        for k in 0..18 {
            let c = [0xE9A22B, 0xC7402D, 0x8DB63C][(k / 6) as usize];
            s.paint(c, TRIM).soft([110.0 + (k % 3) as f32 * 8.0, 56.0 + (k / 3) as f32 * 11.0, 30.0], [3.6, 3.6, 3.2], 1.8);
        }
    });
    if t.detail {
        t.solid([118.0, 84.0, 14.0], [14.0, 34.0, 14.0]);
        // Comptoir et rayonnages.
        t.mass([-20.0, 100.0, 20.0], [40.0, 12.0, 20.0], PLANK, WOOD);
        t.near(|s| {
            s.paint(DARK, TRIM).soft([-20.0, 100.0, 41.5], [43.0, 14.0, 1.8], 0.8).soft([-4.0, 100.0, 49.0], [8.0, 9.0, 6.0], 1.5);
        });
        shelf(t, -96.0, -50.0, true, 66.0, true);
        shelf(t, -10.0, -116.0, false, 72.0, true);
        shelf(t, -36.0, -40.0, true, 46.0, true);
        t.bulb([20.0, -40.0, 124.0], 6.0);
        t.bulb([-60.0, 50.0, 124.0], 6.0);
    }
}

fn church(t: &mut Site) {
    let wall = (WHITE, PLASTER);
    let (roof, stone) = (0x7D3A2E, 0xB9AF9C);
    t.base([-255.0, 255.0], [-112.0, 112.0], CEMENT);
    let panes: Vec<Gap> = (0..5).map(|k| Gap(-200.0 + 80.0 * k as f32, 30.0, 52.0, 138.0, Fill::Glass)).collect();
    for side in [-1.0_f32, 1.0] {
        t.wall(Wall { along_x: true, at: side * 101.0, from: -250.0, to: 150.0, z: [0.0, 170.0], out: side, paint: wall }, &panes);
        for k in 0..6 {
            t.mass([-240.0 + 80.0 * k as f32, side * 109.0, 66.0], [7.0, 7.0, 66.0], stone, CONCRETE);
        }
    }
    t.wall(Wall { along_x: false, at: -246.0, from: -101.0, to: 101.0, z: [0.0, 170.0], out: -1.0, paint: wall }, &[]);
    t.wall(Wall { along_x: false, at: 146.0, from: -101.0, to: 101.0, z: [0.0, 170.0], out: 1.0, paint: wall }, &[Gap(0.0, 74.0, 0.0, 104.0, Fill::Open)]);
    t.gable([-250.0, 150.0], [-105.0, 105.0], 170.0, 104.0, 12.0, roof, wall);
    // Clocher-porche.
    for side in [-1.0_f32, 1.0] {
        t.wall(Wall { along_x: true, at: side * 56.0, from: 150.0, to: 250.0, z: [0.0, 200.0], out: side, paint: wall }, &[]);
    }
    t.wall(Wall { along_x: false, at: 246.0, from: -60.0, to: 60.0, z: [0.0, 200.0], out: 1.0, paint: wall }, &[Gap(0.0, 74.0, 0.0, 108.0, Fill::Open)]);
    t.mass([200.0, 0.0, 250.0], [50.0, 60.0, 50.0], WHITE, PLASTER);
    for z in [200.0, 300.0, 384.0] {
        t.mass([200.0, 0.0, z], [55.0, 65.0, 5.0], stone, CONCRETE);
    }
    // Chambre des cloches, ouverte aux quatre vents.
    for (x, y) in [(156.0, -52.0), (244.0, -52.0), (156.0, 52.0), (244.0, 52.0)] {
        t.mass([x, y, 342.0], [7.0, 8.0, 38.0], WHITE, PLASTER);
    }
    t.near(|s| {
        s.paint(0xB08A3A, TRIM).lathe([200.0, 0.0, 346.0], [0.0, 0.0, 1.0], &[(0.0, 18.0), (4.0, 15.0), (18.0, 11.0), (26.0, 8.0), (30.0, 2.0)], 16);
        s.paint(DARK, TRIM).tube(&[[200.0, -52.0, 377.0], [200.0, 52.0, 377.0]], 2.4, 6);
        // Rosace et horloge.
        s.paint(0x3F6FB0, GLASS).lathe([250.4, 0.0, 158.0], [1.0, 0.0, 0.0], &[(0.0, 24.0), (0.8, 23.0)], 24);
        s.paint(stone, CONCRETE).ring([250.8, 0.0, 158.0], [1.0, 0.0, 0.0], 24.0, 3.0, 24);
        for k in 0..4 {
            let (sn, c) = (k as f32 * PI / 4.0).sin_cos();
            s.tube(&[[251.0, c * 23.0, 158.0 + sn * 23.0], [251.0, -c * 23.0, 158.0 - sn * 23.0]], 1.3, 5);
        }
        s.paint(WHITE, TRIM).lathe([250.4, 0.0, 250.0], [1.0, 0.0, 0.0], &[(0.0, 21.0), (1.0, 20.0)], 24);
        s.paint(DARK, TRIM).ring([251.0, 0.0, 250.0], [1.0, 0.0, 0.0], 21.0, 1.6, 24);
        s.tube(&[[252.0, 0.0, 250.0], [252.0, 0.0, 266.0]], 1.2, 5).tube(&[[252.0, 0.0, 250.0], [252.0, 10.0, 246.0]], 1.2, 5);
        for k in 0..12 {
            let (sn, c) = (k as f32 * TAU / 12.0).sin_cos();
            s.block([251.8, c * 17.0, 250.0 + sn * 17.0], [0.6, 1.2, 1.2]);
        }
    });
    let p = |x: f32, y: f32, z: f32| glam::Vec3::new(x, y, z);
    let foot = [p(146.0, -64.0, 389.0), p(254.0, -64.0, 389.0), p(254.0, 64.0, 389.0), p(146.0, 64.0, 389.0)];
    let tip = p(200.0, 0.0, 520.0);
    t.s.paint(roof, SHEET);
    for k in 0..4 {
        t.s.quad(foot[k], foot[(k + 1) % 4], tip, tip);
    }
    t.solid([200.0, 0.0, 420.0], [34.0, 40.0, 31.0]);
    t.s.paint(0xD8B24A, TRIM).block([200.0, 0.0, 536.0], [1.8, 1.8, 20.0]).block([200.0, 0.0, 542.0], [1.8, 10.0, 1.8]);
    if t.detail {
        for k in 0..6 {
            for side in [-1.0_f32, 1.0] {
                let x = 92.0 - 42.0 * k as f32;
                t.near(|s| {
                    s.paint(0x6E4A2A, WOOD).soft([x, side * 58.0, 15.0], [8.0, 32.0, 1.6], 0.8).soft([x - 9.0, side * 58.0, 24.0], [1.6, 32.0, 10.0], 0.8);
                    for e in [-28.0_f32, 28.0] {
                        s.block([x - 1.0, side * 58.0 + e, 7.0], [7.0, 1.6, 7.0]);
                    }
                });
                t.solid([x - 2.0, side * 58.0, 16.0], [9.0, 32.0, 16.0]);
            }
        }
        t.mass([-212.0, 0.0, 6.0], [32.0, 70.0, 6.0], stone, CONCRETE);
        t.mass([-216.0, 0.0, 28.0], [12.0, 30.0, 16.0], WHITE, TRIM);
        t.near(|s| {
            s.paint(0xA4232B, TRIM).block([-60.0, 0.0, 0.5], [190.0, 16.0, 0.6]);
            s.paint(0x6E4A2A, WOOD).block([-240.0, 0.0, 104.0], [2.0, 3.0, 34.0]).block([-240.0, 0.0, 118.0], [2.0, 20.0, 3.0]);
        });
        for k in 0..3 {
            t.bulb([80.0 - 110.0 * k as f32, 0.0, 168.0], 7.0);
        }
    }
}

fn temple(t: &mut Site) {
    const HUES: [u32; 7] = [0xE2574C, 0xF0B23C, 0x3FA7B5, 0x6FB356, 0xE987A9, 0x6B62B5, 0xF4EBD8];
    t.base([-155.0, 160.0], [-118.0, 118.0], 0xB05A3C);
    // Gopuram : porche à deux piles, puis étages en retrait couverts de statues.
    for side in [-1.0_f32, 1.0] {
        t.mass([104.0, side * 66.0, 55.0], [44.0, 30.0, 55.0], 0xF4D9A0, TRIM);
        t.near(|s| {
            for k in 0..3 {
                let y = side * (42.0 + 24.0 * k as f32);
                s.paint(HUES[k], TRIM).lathe([150.0, y, 0.0], [0.0, 0.0, 1.0], &[(0.0, 6.0), (6.0, 6.0), (9.0, 4.0), (86.0, 4.0), (92.0, 7.0), (98.0, 7.0)], 10);
            }
        });
    }
    t.mass([104.0, 0.0, 116.0], [48.0, 100.0, 8.0], HUES[0], TRIM);
    let mut z = 124.0;
    for k in 0..5 {
        let f = 1.0 - 0.155 * k as f32;
        let (hx, hy, h) = (40.0 * f, 88.0 * f, 30.0 * (1.0 - 0.07 * k as f32));
        t.mass([104.0, 0.0, z + h * 0.5], [hx * 0.86, hy * 0.90, h * 0.5], HUES[(k + 2) % 7], TRIM);
        t.mass([104.0, 0.0, z + h + 2.0], [hx, hy, 3.0], HUES[(k + 1) % 7], TRIM);
        t.near(|s| {
            let n = (hy / 13.0) as i32;
            for side in [-1.0_f32, 1.0] {
                for i in -n..=n {
                    // Personnages : corps, tête, coiffe.
                    let (y, c) = (i as f32 * 12.5, HUES[((i + 20 + k as i32 * 2) % 7) as usize]);
                    let x = 104.0 + side * hx * 0.92;
                    if y.abs() > hy * 0.86 {
                        continue;
                    }
                    s.paint(c, TRIM).lathe([x, y, z], [0.0, 0.0, 1.0], &[(0.0, 4.4), (h * 0.34, 2.8), (h * 0.58, 4.0), (h * 0.64, 1.2)], 5);
                    s.paint(0xB87A4B, TRIM).lathe([x, y, z + h * 0.62], [0.0, 0.0, 1.0], &[(0.0, 1.4), (h * 0.08, 2.6), (h * 0.16, 1.6)], 5);
                    s.paint(0xF0C23C, TRIM).lathe([x, y, z + h * 0.78], [0.0, 0.0, 1.0], &[(0.0, 2.6), (h * 0.18, 0.4)], 5);
                }
            }
        });
        z += h + 5.0;
    }
    // Faîte en berceau et kalasams dorés.
    t.s.paint(HUES[0], TRIM).lathe([104.0, 0.0, z + 4.0], [0.0, 1.0, 0.0], &[(-36.0, 15.0), (-33.0, 18.0), (33.0, 18.0), (36.0, 15.0)], 14);
    t.near(|s| {
        for k in 0..5 {
            s.paint(0xE8BE46, TRIM).lathe([104.0, -28.0 + 14.0 * k as f32, z + 20.0], [0.0, 0.0, 1.0], &[(0.0, 2.6), (3.0, 1.6), (7.0, 4.2), (11.0, 2.0), (18.0, 0.4)], 8);
        }
    });
    // Salle à colonnes et sanctuaire à dôme.
    for (k, x) in [-20.0_f32, 30.0].into_iter().enumerate() {
        for y in [-92.0_f32, -36.0, 36.0, 92.0] {
            t.mass([x, y, 50.0], [6.0, 6.0, 50.0], HUES[(k + (y > 0.0) as usize) % 7], TRIM);
        }
    }
    t.mass([-46.0, 0.0, 106.0], [104.0, 108.0, 6.0], 0xF4D9A0, TRIM);
    for side in [-1.0_f32, 1.0] {
        t.mass([-100.0, side * 82.0, 50.0], [46.0, 24.0, 50.0], 0xF4D9A0, TRIM);
    }
    t.mass([-140.0, 0.0, 50.0], [8.0, 60.0, 50.0], HUES[2], TRIM);
    t.s.paint(HUES[2], TRIM).lathe([-96.0, 0.0, 112.0], [0.0, 0.0, 1.0], &[(0.0, 44.0), (16.0, 46.0), (20.0, 38.0), (38.0, 34.0), (54.0, 22.0), (62.0, 8.0)], 16);
    t.solid([-96.0, 0.0, 136.0], [32.0, 32.0, 24.0]);
    t.s.paint(0xE8BE46, TRIM).lathe([-96.0, 0.0, 172.0], [0.0, 0.0, 1.0], &[(0.0, 8.0), (5.0, 4.0), (12.0, 9.0), (18.0, 4.0), (32.0, 0.6)], 10);
    t.near(|s| {
        s.paint(0xE8BE46, TRIM).lathe([-122.0, 0.0, 0.0], [0.0, 0.0, 1.0], &[(0.0, 14.0), (10.0, 14.0), (12.0, 9.0), (34.0, 7.0), (44.0, 9.0), (50.0, 5.0), (60.0, 1.0)], 12);
        for k in 0..13 {
            s.paint(HUES[(k % 3) * 2], TRIM).soft([58.0, -90.0 + 15.0 * k as f32, 96.0], [1.0, 3.2, 3.2], 1.0);
        }
    });
    t.bulb([-40.0, 0.0, 96.0], 6.0);
}

fn hangar(t: &mut Site) {
    let wall = (0x8FA3AD, SHEET);
    let steel = 0x4C5660;
    t.base([-212.0, 214.0], [-262.0, 262.0], CEMENT);
    for (x, out) in [(206.0_f32, 1.0_f32), (-206.0, -1.0)] {
        t.wall(Wall { along_x: false, at: x, from: -255.0, to: 255.0, z: [0.0, 190.0], out, paint: wall },
            &[Gap(-190.0, 64.0, 0.0, 96.0, Fill::Open), Gap(0.0, 210.0, 0.0, 158.0, Fill::Open), Gap(190.0, 70.0, 100.0, 150.0, Fill::Glass)]);
        // Vantaux coulissants, grands ouverts.
        t.near(|s| {
            s.paint(0xD07A2C, SHEET).block([x + out * 8.0, 156.0, 78.0], [1.6, 50.0, 78.0]);
            s.paint(steel, TRIM).block([x + out * 9.0, 40.0, 160.0], [3.0, 170.0, 3.0]);
        });
    }
    for side in [-1.0_f32, 1.0] {
        let panes: Vec<Gap> = (0..4).map(|k| Gap(-150.0 + 100.0 * k as f32, 64.0, 128.0, 164.0, Fill::Glass)).collect();
        t.wall(Wall { along_x: true, at: side * 255.0, from: -206.0, to: 206.0, z: [0.0, 190.0], out: side, paint: wall }, &panes);
    }
    t.gable([-206.0, 206.0], [-259.0, 259.0], 190.0, 84.0, 12.0, 0x6E7C86, wall);
    if t.detail {
        // Portiques.
        for k in 0..5 {
            let x = -190.0 + 95.0 * k as f32;
            t.near(|s| {
                s.paint(steel, TRIM);
                for side in [-1.0_f32, 1.0] {
                    s.tube(&[[x, side * 246.0, 0.0], [x, side * 246.0, 186.0], [x, 0.0, 264.0]], 4.0, 6);
                    for q in 0..3 {
                        let (a, b) = (246.0 - 76.0 * q as f32, 208.0 - 76.0 * q as f32);
                        s.tube(&[[x, side * a, 186.0], [x, side * b, 196.0 + 24.0 * q as f32]], 1.8, 5);
                    }
                }
                s.tube(&[[x, -246.0, 186.0], [x, 246.0, 186.0]], 2.6, 6);
            });
            if k % 2 == 1 {
                t.bulb([x, 0.0, 180.0], 8.0);
            }
        }
        // Mezzanine, son escalier, et les caisses.
        t.floor([-200.0, -60.0], [110.0, 250.0], 104.0, PLANK, WOOD);
        t.stairs([30.0, 222.0, 0.0], [-1.0, 0.0], 24.0, 104.0, 92.0, steel);
        t.railing([-62.0, 112.0], [-62.0, 194.0], 104.0, 0xD9A441);
        t.railing([-200.0, 112.0], [-62.0, 112.0], 104.0, 0xD9A441);
        for y in [116.0_f32, 244.0] {
            t.mass([-66.0, y, 49.0], [4.0, 4.0, 49.0], steel, TRIM);
        }
        for (x, y, z, r) in [(-150.0, -200.0, 0.0, 30.0), (-88.0, -206.0, 0.0, 26.0), (-146.0, -202.0, 60.0, 22.0), (110.0, -130.0, 0.0, 30.0), (150.0, 150.0, 0.0, 34.0), (88.0, 158.0, 0.0, 24.0), (-130.0, 180.0, 104.0, 24.0)] {
            t.mass([x, y, z + r], [r, r, r], 0x9A7443, WOOD);
            t.near(|s| {
                s.paint(0x6B4E2B, WOOD);
                for (a, b) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    s.block([x + a * r, y + b * r, z + r], [3.0, 3.0, r + 1.0]);
                    for h in [2.0, 2.0 * r - 2.0] {
                        s.block([x + a * r, y, z + h], [1.4, r, 3.0]).block([x, y + b * r, z + h], [r, 1.4, 3.0]);
                    }
                }
            });
        }
        t.near(|s| {
            for (k, c) in [0x2F7DB5, 0xC8352B, 0x2F7DB5, 0xD9A441].iter().enumerate() {
                s.paint(*c, TRIM).lathe([40.0 + 26.0 * k as f32, -224.0, 0.0], [0.0, 0.0, 1.0], &[(0.0, 11.0), (18.0, 11.0), (19.0, 11.8), (20.0, 11.0), (38.0, 11.0), (39.0, 9.0)], 14);
            }
        });
        t.solid([79.0, -224.0, 19.0], [50.0, 11.0, 19.0]);
    }
}

/// Conteneur maritime de 240 × 96 × 100 le long de Y.
fn container(t: &mut Site, at: [f32; 3], rgb: u32, open: bool) {
    let [x, y, z] = at;
    for side in [-1.0_f32, 1.0] {
        t.mass([x + side * 46.0, y, z + 50.0], [2.0, 120.0, 50.0], rgb, SHEET);
    }
    t.mass([x, y, z + 98.0], [48.0, 120.0, 2.0], rgb, SHEET);
    t.mass([x, y, z + 1.0], [48.0, 120.0, 1.5], 0x6B4E2B, WOOD);
    for end in [-1.0_f32, 1.0] {
        if open {
            // Portes battantes ouvertes.
            t.near(|s| {
                for side in [-1.0_f32, 1.0] {
                    s.paint(rgb, SHEET).block([x + side * 50.0, y + end * 142.0, z + 50.0], [1.6, 22.0, 46.0]);
                }
            });
        } else {
            t.mass([x, y + end * 118.0, z + 50.0], [44.0, 1.6, 48.0], rgb, SHEET);
            t.near(|s| {
                s.paint(0xC9CCD0, TRIM);
                for dx in [-28.0_f32, -12.0, 12.0, 28.0] {
                    s.tube(&[[x + dx, y + end * 120.8, z + 6.0], [x + dx, y + end * 120.8, z + 94.0]], 1.1, 5);
                }
            });
        }
    }
    t.near(|s| {
        s.paint(rgb, TRIM);
        for (a, b) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            s.block([x + a * 46.5, y + b * 119.0, z + 50.0], [3.0, 2.6, 50.6]);
        }
        for h in [2.5, 98.0] {
            for side in [-1.0_f32, 1.0] {
                s.block([x + side * 47.5, y, z + h], [1.8, 121.0, 2.8]);
            }
        }
    });
}

fn containers(t: &mut Site) {
    t.base([-150.0, 150.0], [-135.0, 135.0], CEMENT);
    container(t, [-98.0, 0.0, 0.0], 0xB5402E, false);
    container(t, [6.0, 6.0, 0.0], 0x2E6E9E, true);
    container(t, [-98.0, 0.0, 100.0], 0x3E8A5A, true);
    // Un second escalier de caisses mène au conteneur du haut.
    for k in 0..7 {
        let h = (15.0 * k as f32 + 14.0).min(100.0) * 0.5;
        t.mass([-30.0, -78.0 + 26.0 * k as f32, 100.0 + h], [17.0, 13.0, h], if k % 2 == 0 { 0xD9912B } else { 0x7C848C }, WOOD);
    }
    // Caisses en escalier pour grimper.
    for (k, (y, h)) in [(112.0, 8.0), (82.0, 15.5), (50.0, 23.0), (18.0, 30.5), (-14.0, 38.0), (-46.0, 45.5), (-78.0, 50.0)].into_iter().enumerate() {
        t.mass([84.0, y, h], [24.0, 16.0, h], if k % 2 == 0 { 0x9A7443 } else { 0x84623A }, WOOD);
    }
}

fn tower(t: &mut Site) {
    t.base([-90.0, 90.0], [-90.0, 90.0], CEMENT);
    t.mass([0.0, 0.0, 200.0], [42.0, 42.0, 200.0], WHITE, PLASTER);
    t.mass([0.0, 0.0, 46.0], [80.0, 80.0, 46.0], 0xC9C4B8, CONCRETE);
    for k in 0..3 {
        t.s.paint(0xC8352B, TRIM).block([0.0, 0.0, 150.0 + 90.0 * k as f32], [43.0, 43.0, 12.0]);
    }
    t.near(|s| {
        s.paint(0x3A4046, TRIM).soft([81.0, 0.0, 36.0], [1.6, 22.0, 36.0], 0.8);
        for k in 0..6 {
            s.paint(0x5B7C8C, GLASS).block([42.6, 0.0, 120.0 + 46.0 * k as f32], [0.8, 12.0, 14.0]);
        }
    });
    // Vigie vitrée et passerelle.
    t.mass([0.0, 0.0, 404.0], [86.0, 86.0, 4.0], CEMENT, CONCRETE);
    for side in [-1.0_f32, 1.0] {
        t.railing([-84.0, side * 84.0], [84.0, side * 84.0], 408.0, 0xD9A441);
        t.railing([side * 84.0, -84.0], [side * 84.0, 84.0], 408.0, 0xD9A441);
    }
    t.s.paint(0x3F5C68, GLASS).lathe([0.0, 0.0, 408.0], [0.0, 0.0, 1.0], &[(20.0, 52.0), (76.0, 66.0)], 8);
    t.s.paint(WHITE, TRIM).lathe([0.0, 0.0, 408.0], [0.0, 0.0, 1.0], &[(0.0, 50.0), (20.0, 53.0)], 8);
    t.s.lathe([0.0, 0.0, 484.0], [0.0, 0.0, 1.0], &[(0.0, 72.0), (8.0, 74.0), (14.0, 60.0)], 8);
    t.solid([0.0, 0.0, 453.0], [56.0, 56.0, 45.0]);
    t.near(|s| {
        for k in 0..8 {
            let (sn, c) = ((k as f32 + 0.5) * TAU / 8.0).sin_cos();
            s.paint(WHITE, TRIM).tube(&[[c * 51.0, sn * 51.0, 428.0], [c * 64.0, sn * 64.0, 484.0]], 1.8, 5);
        }
        s.paint(0xC8352B, TRIM).tube(&[[0.0, 0.0, 498.0], [0.0, 0.0, 570.0]], 2.0, 6);
        s.paint(0xFF3020, LAMP).soft([0.0, 0.0, 573.0], [3.5, 3.5, 3.5], 1.5);
        s.paint(WHITE, TRIM).lathe([24.0, -20.0, 512.0], [0.8, 0.2, 0.3], &[(0.0, 2.0), (3.0, 12.0), (8.0, 20.0)], 14);
    });
}

fn construct(build: Build, detail: bool) -> Site {
    let mut t = Site { s: Sculpt::new(), solids: Vec::new(), detail };
    match build {
        Build::Creole => creole(&mut t),
        Build::Hut => hut(&mut t),
        Build::Villa => villa(&mut t),
        Build::Block => block(&mut t),
        Build::Shop => shop(&mut t),
        Build::Church => church(&mut t),
        Build::Temple => temple(&mut t),
        Build::Hangar => hangar(&mut t),
        Build::Containers => containers(&mut t),
        Build::Tower => tower(&mut t),
    }
    t
}

fn scenery_mesh(s: &Sculpt) -> SceneryMesh {
    let vertices: Vec<SceneryVertex> = s
        .corners()
        .iter()
        .map(|c| SceneryVertex { pos: c.pos.to_array(), sway: 0.0, normal: c.normal.to_array(), color: c.color })
        .collect();
    SceneryMesh { indices: (0..vertices.len() as u32).collect(), vertices }
}

/// Modèle affiché : complet, ou simplifié pour le lointain.
pub fn mesh(build: Build, detail: bool) -> SceneryMesh {
    scenery_mesh(&construct(build, detail).s)
}

/// Murs, dalles, marches et toits du bâtiment.
pub fn solids(build: Build) -> &'static [Slab] {
    static ALL: OnceLock<Vec<Vec<Slab>>> = OnceLock::new();
    &ALL.get_or_init(|| Build::ALL.iter().map(|&b| construct(b, true).solids).collect())[build as usize]
}

/// Lampadaire : mât courbe et lanterne.
pub fn lamp_post() -> SceneryMesh {
    let mut s = Sculpt::new();
    s.paint(0x3A4A44, TRIM).lathe([0.0; 3], [0.0, 0.0, 1.0], &[(-12.0, 6.0), (14.0, 5.0), (18.0, 2.8), (150.0, 2.0)], 8);
    s.tube(&[[0.0, 0.0, 148.0], [3.0, 0.0, 164.0], [14.0, 0.0, 172.0], [30.0, 0.0, 172.0]], 1.8, 6);
    s.soft([38.0, 0.0, 173.0], [13.0, 6.0, 3.0], 1.6);
    s.paint(0xFFE2A8, LAMP).soft([39.0, 0.0, 169.6], [10.0, 4.6, 1.4], 0.8);
    scenery_mesh(&s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_fit_their_lots() {
        for b in Build::ALL {
            let (near, far) = (mesh(b, true), mesh(b, false));
            let (n, f, walls) = (near.indices.len() / 3, far.indices.len() / 3, solids(b).len());
            println!("{b:?} : {n} triangles de près, {f} de loin, {walls} solides");
            assert!((400..=10_000).contains(&n), "{b:?} : {n} triangles");
            assert!(f * 2 < n && f < 1_100, "{b:?} : {f} triangles de loin");
            assert!(near.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|c| c.is_finite())));
            // Rien de solide ne déborde franchement de la parcelle.
            let [hx, hy] = b.half();
            for s in solids(b) {
                assert!(s.center[0].abs() + s.half[0] <= hx + 42.0, "{b:?} déborde en X : {s:?}");
                assert!(s.center[1].abs() + s.half[1] <= hy + 20.0, "{b:?} déborde en Y : {s:?}");
                assert!(s.top > s.bottom && s.half[0] > 0.0 && s.half[1] > 0.0, "{b:?} : {s:?}");
            }
        }
    }
}
