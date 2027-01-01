//! Modelage procédural commun aux véhicules et aux bâtiments.
//!
//! On pose des volumes (pavés chanfreinés, coques, tubes, révolutions) ;
//! l'orientation des faces et les normales sont calculées à la fin : les
//! faces voisines se fondent en un arrondi quand leur angle est doux, et
//! gardent une arête franche sinon.

use glam::Vec3;

/// Matières lues par `drone.wgsl` dans l'alpha de la couleur de sommet.
pub mod mat {
    /// Carrosserie vernie.
    pub const PAINT: u8 = 200;
    /// Métal nu ou chromé.
    pub const METAL: u8 = 160;
    /// Caoutchouc, plastique mat, tissu.
    pub const MATTE: u8 = 120;
    pub const GLASS: u8 = 90;
    /// Ampoule : éclaire par elle-même.
    pub const LAMP: u8 = 60;
}

/// Angle maximal (cosinus) entre deux faces qui se fondent en un arrondi.
const CREASE: f32 = 0.70;

#[derive(Clone, Copy)]
struct Face {
    p: [Vec3; 3],
    color: [u8; 4],
    /// Seules les faces d'un même volume se fondent entre elles.
    solid: u32,
}

/// Sommet fini : position, normale, couleur (alpha = matière).
pub struct Corner {
    pub pos: Vec3,
    pub normal: Vec3,
    pub color: [u8; 4],
}

#[derive(Default)]
pub struct Sculpt {
    faces: Vec<Face>,
    color: [u8; 4],
    solid: u32,
}

impl Sculpt {
    pub fn new() -> Self {
        Self { color: [255; 4], ..Self::default() }
    }

    /// Couleur `0xRRGGBB` et matière des volumes suivants.
    pub fn paint(&mut self, rgb: u32, mat: u8) -> &mut Self {
        self.color = [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8, mat];
        self
    }

    fn face(&mut self, a: Vec3, b: Vec3, c: Vec3) {
        // (Un côté réduit à un point ne donne pas de triangle.)
        if (b - a).cross(c - a).length_squared() > 1e-8 {
            self.faces.push(Face { p: [a, b, c], color: self.color, solid: self.solid });
        }
    }

    /// Quadrilatère ; `a b c d` tournent dans le sens direct vu de dehors.
    pub fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> &mut Self {
        self.solid += 1;
        self.face(a, b, c);
        self.face(a, c, d);
        self
    }

    /// Quadrilatère visible des deux côtés.
    pub fn sheet(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> &mut Self {
        self.quad(a, b, c, d).quad(d, c, b, a)
    }

    /// Volume fermé posé par `build` : ses faces sont retournées vers
    /// l'extérieur si besoin.
    fn volume(&mut self, build: impl FnOnce(&mut Self)) -> &mut Self {
        self.solid += 1;
        let start = self.faces.len();
        build(self);
        let faces = &mut self.faces[start..];
        let o = faces.first().map_or(Vec3::ZERO, |f| f.p[0]);
        let volume: f32 = faces.iter().map(|f| (f.p[0] - o).dot((f.p[1] - o).cross(f.p[2] - o))).sum();
        if volume < 0.0 {
            faces.iter_mut().for_each(|f| f.p.swap(1, 2));
        }
        self
    }

    /// Pavé `centre ± demi-tailles`.
    pub fn block(&mut self, c: [f32; 3], h: [f32; 3]) -> &mut Self {
        let (c, h) = (Vec3::from(c), Vec3::from(h));
        let ring = |z: f32| {
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(x, y)| c + Vec3::new(x * h.x, y * h.y, z * h.z))
                .to_vec()
        };
        self.loft(&[ring(-1.0), ring(1.0)])
    }

    /// Pavé aux arêtes abattues de `b` : les arêtes prennent la lumière.
    pub fn soft(&mut self, c: [f32; 3], h: [f32; 3], b: f32) -> &mut Self {
        let (c, h) = (Vec3::from(c), Vec3::from(h));
        let b = b.min(h.min_element() * 0.95);
        let ring = |z: f32, inset: f32| -> Vec<Vec3> {
            let (x, y) = (h.x - inset, h.y - inset);
            [(x - b, -y), (x, b - y), (x, y - b), (x - b, y), (b - x, y), (-x, y - b), (-x, b - y), (b - x, -y)]
                .map(|(px, py)| c + Vec3::new(px, py, z))
                .to_vec()
        };
        self.loft(&[ring(-h.z, b), ring(b - h.z, 0.0), ring(h.z - b, 0.0), ring(h.z, b)])
    }

    /// Coque tendue sur des sections fermées (mêmes nombres de points),
    /// bouchée aux deux bouts. Les sections doivent être convexes.
    pub fn loft(&mut self, sections: &[Vec<Vec3>]) -> &mut Self {
        self.volume(|s| {
            for pair in sections.windows(2) {
                let n = pair[0].len();
                for i in 0..n {
                    let j = (i + 1) % n;
                    s.face(pair[0][i], pair[0][j], pair[1][j]);
                    s.face(pair[0][i], pair[1][j], pair[1][i]);
                }
            }
            if let (Some(a), Some(z)) = (sections.first(), sections.last()) {
                for k in 1..a.len().saturating_sub(1) {
                    s.face(a[0], a[k + 1], a[k]);
                    s.face(z[0], z[k], z[k + 1]);
                }
            }
        })
    }

    /// Nappe ouverte tendue sur des lignes, visible des deux côtés.
    pub fn skin(&mut self, lines: &[Vec<Vec3>]) -> &mut Self {
        for back in [false, true] {
            self.solid += 1;
            for pair in lines.windows(2) {
                for i in 0..pair[0].len().saturating_sub(1) {
                    let (a, b, c, d) = (pair[0][i], pair[0][i + 1], pair[1][i + 1], pair[1][i]);
                    if back {
                        self.face(a, c, b);
                        self.face(a, d, c);
                    } else {
                        self.face(a, b, c);
                        self.face(a, c, d);
                    }
                }
            }
        }
        self
    }

    /// Tube de rayon `r` le long de `path`.
    pub fn tube(&mut self, path: &[[f32; 3]], r: f32, sides: usize) -> &mut Self {
        let p: Vec<Vec3> = path.iter().map(|&q| Vec3::from(q)).collect();
        let mut side = Vec3::ZERO;
        let rings: Vec<Vec<Vec3>> = (0..p.len())
            .map(|i| {
                let along = (p[(i + 1).min(p.len() - 1)] - p[i.saturating_sub(1)]).normalize_or(Vec3::Z);
                // Repère transporté d'un anneau au suivant : le tube ne vrille pas.
                let hint = if side == Vec3::ZERO { along.any_orthonormal_vector() } else { side };
                side = (hint - along * hint.dot(along)).normalize_or(along.any_orthonormal_vector());
                let up = along.cross(side);
                (0..sides)
                    .map(|k| {
                        let (s, c) = (k as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                        p[i] + (side * c + up * s) * r
                    })
                    .collect()
            })
            .collect();
        self.loft(&rings)
    }

    /// Solide de révolution autour de l'axe `axis` passant par `c` ;
    /// `profile` = (position sur l'axe, rayon).
    pub fn lathe(&mut self, c: [f32; 3], axis: [f32; 3], profile: &[(f32, f32)], sides: usize) -> &mut Self {
        let (c, axis) = (Vec3::from(c), Vec3::from(axis).normalize_or(Vec3::Z));
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        let rings: Vec<Vec<Vec3>> = profile
            .iter()
            .map(|&(t, r)| {
                (0..sides)
                    .map(|k| {
                        let (s, co) = (k as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                        c + axis * t + (u * co + v * s) * r
                    })
                    .collect()
            })
            .collect();
        self.loft(&rings)
    }

    /// Anneau : tore d'axe `axis`.
    pub fn ring(&mut self, c: [f32; 3], axis: [f32; 3], radius: f32, r: f32, sides: usize) -> &mut Self {
        let (c, axis) = (Vec3::from(c), Vec3::from(axis).normalize_or(Vec3::Z));
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        self.volume(|s| {
            let at = |i: usize, k: usize| {
                let (sa, ca) = ((i % sides) as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
                let (sb, cb) = ((k % 6) as f32 / 6.0 * std::f32::consts::TAU).sin_cos();
                let out = u * ca + v * sa;
                c + out * (radius + r * cb) + axis * (r * sb)
            };
            for i in 0..sides {
                for k in 0..6 {
                    s.face(at(i, k), at(i + 1, k), at(i + 1, k + 1));
                    s.face(at(i, k), at(i + 1, k + 1), at(i, k + 1));
                }
            }
        })
    }

    /// Pose ce que construit `build`, et son symétrique gauche/droite.
    pub fn mirrored(&mut self, build: impl FnOnce(&mut Self)) -> &mut Self {
        let start = self.faces.len();
        build(self);
        let shift = self.solid + 1;
        let copies: Vec<Face> = self.faces[start..]
            .iter()
            .map(|f| {
                let m = |p: Vec3| Vec3::new(p.x, -p.y, p.z);
                Face { p: [m(f.p[0]), m(f.p[2]), m(f.p[1])], solid: f.solid + shift, ..*f }
            })
            .collect();
        self.solid = self.solid * 2 + 2;
        self.faces.extend(copies);
        self
    }

    /// Pose ce que construit `build`, tourné de `yaw` puis déplacé.
    pub fn placed(&mut self, at: [f32; 3], yaw: f32, build: impl FnOnce(&mut Self)) -> &mut Self {
        let start = self.faces.len();
        build(self);
        let m = glam::Mat4::from_rotation_translation(glam::Quat::from_rotation_z(yaw), Vec3::from(at));
        for f in &mut self.faces[start..] {
            f.p = f.p.map(|p| m.transform_point3(p));
        }
        self
    }

    /// Sommets finis, trois par triangle.
    pub fn corners(&self) -> Vec<Corner> {
        let key = |p: Vec3, solid: u32| {
            let q = (p * 32.0).round();
            (q.x as i32, q.y as i32, q.z as i32, solid)
        };
        // Produit vectoriel non normé : une grande face pèse davantage.
        let cross: Vec<Vec3> = self.faces.iter().map(|f| (f.p[1] - f.p[0]).cross(f.p[2] - f.p[0])).collect();
        let mut around: hashbrown::HashMap<(i32, i32, i32, u32), Vec<usize>> = hashbrown::HashMap::new();
        for (i, f) in self.faces.iter().enumerate() {
            for p in f.p {
                around.entry(key(p, f.solid)).or_default().push(i);
            }
        }
        let mut out = Vec::with_capacity(self.faces.len() * 3);
        for (i, f) in self.faces.iter().enumerate() {
            let own = cross[i].normalize_or(Vec3::Z);
            for p in f.p {
                let sum: Vec3 = around[&key(p, f.solid)]
                    .iter()
                    .filter(|&&j| cross[j].normalize_or(Vec3::Z).dot(own) > CREASE)
                    .map(|&j| cross[j])
                    .sum();
                out.push(Corner { pos: p, normal: sum.normalize_or(own), color: f.color });
            }
        }
        out
    }

    /// Modèle prêt pour `queue_prop`.
    pub fn glb(&self) -> q3_model::glb::GlbMesh {
        let corners = self.corners();
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        let vertices = corners
            .iter()
            .map(|c| {
                lo = lo.min(c.pos);
                hi = hi.max(c.pos);
                q3_model::glb::GlbVertex {
                    pos: c.pos.to_array(),
                    _pad0: 0.0,
                    normal: c.normal.to_array(),
                    _pad1: 0.0,
                    uv: [0.0, 0.0],
                    color: c.color,
                    _pad2: 0.0,
                }
            })
            .collect::<Vec<_>>();
        q3_model::glb::GlbMesh {
            indices: (0..vertices.len() as u32).collect(),
            vertices,
            bounds_min: lo.to_array(),
            bounds_max: hi.to_array(),
            base_color_texture: None,
            base_color_factor: [1.0; 4],
            normal_texture: None,
            metallic_roughness_texture: None,
            metallic_factor: 0.0,
            roughness_factor: 0.8,
            lights: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chaque volume est orienté vers l'extérieur, quel que soit le sens
    /// dans lequel on a donné ses sections.
    #[test]
    fn volumes_face_outwards() {
        let mut s = Sculpt::new();
        s.block([0.0; 3], [5.0, 6.0, 7.0])
            .soft([0.0; 3], [9.0, 9.0, 9.0], 2.0)
            .lathe([0.0; 3], [0.0, 1.0, 0.0], &[(-3.0, 5.0), (3.0, 5.0)], 12);
        for c in s.corners() {
            assert!(c.normal.dot(c.pos) > 0.0, "{:?} regarde vers l'intérieur", c.pos);
        }
        s.mirrored(|s| {
            s.block([0.0, 40.0, 0.0], [2.0; 3]);
        });
        assert!(s.corners().iter().filter(|c| c.pos.y < -30.0).all(|c| c.normal.dot(c.pos + Vec3::Y * 40.0) > 0.0));
    }

    /// Un cylindre est lisse sur le flanc, un cube garde ses arêtes.
    #[test]
    fn creases_stay_sharp() {
        let mut cube = Sculpt::new();
        cube.block([0.0; 3], [1.0; 3]);
        assert!(cube.corners().iter().all(|c| c.normal.abs().max_element() > 0.999));
        let mut rod = Sculpt::new();
        rod.lathe([0.0; 3], [0.0, 0.0, 1.0], &[(-9.0, 5.0), (9.0, 5.0)], 16);
        for c in rod.corners().iter().filter(|c| c.normal.z.abs() < 0.5) {
            assert!(c.normal.dot(Vec3::new(c.pos.x, c.pos.y, 0.0).normalize()) > 0.995);
        }
    }
}
