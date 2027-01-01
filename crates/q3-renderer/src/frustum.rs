//! Frustum de vue réduit à ses **4 plans latéraux** — suffisant pour
//! rejeter ce qui est derrière ou à côté de la caméra, et indépendant de
//! la convention de profondeur (le rejet par distance est fait à part).

/// Marge (unités monde) ajoutée à chaque plan : absorbe le jitter TAA et
/// l'écart entre les deux yeux en VR.
const MARGIN: f32 = 48.0;

#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    /// Plans `(nx, ny, nz, d)` normalisés, normale vers l'intérieur.
    planes: [[f32; 4]; 4],
}

impl Frustum {
    /// Extraction de Gribb-Hartmann depuis une matrice `proj × view`
    /// en colonnes (`m[colonne][ligne]`).
    pub fn from_view_proj(m: &[[f32; 4]; 4]) -> Self {
        let row = |i: usize| [m[0][i], m[1][i], m[2][i], m[3][i]];
        let (r0, r1, r3) = (row(0), row(1), row(3));
        let combine = |a: [f32; 4], b: [f32; 4], sign: f32| {
            let p = [
                a[0] + sign * b[0],
                a[1] + sign * b[1],
                a[2] + sign * b[2],
                a[3] + sign * b[3],
            ];
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
            [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
        };
        Self {
            planes: [
                combine(r3, r0, 1.0),  // gauche
                combine(r3, r0, -1.0), // droite
                combine(r3, r1, 1.0),  // bas
                combine(r3, r1, -1.0), // haut
            ],
        }
    }

    /// `false` si la boîte est entièrement hors champ (test conservateur).
    pub fn aabb_visible(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for p in &self.planes {
            // Sommet de la boîte le plus loin dans le sens de la normale.
            let x = if p[0] >= 0.0 { max[0] } else { min[0] };
            let y = if p[1] >= 0.0 { max[1] } else { min[1] };
            let z = if p[2] >= 0.0 { max[2] } else { min[2] };
            if p[0] * x + p[1] * y + p[2] * z + p[3] < -MARGIN {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use q3_math::{Mat4, Vec3};

    fn looking_down_x() -> Frustum {
        let view = Mat4::look_at_rh(Vec3::ZERO, Vec3::X, Vec3::Z);
        let proj = Mat4::perspective_rh(90f32.to_radians(), 1.0, 1.0, 10_000.0);
        Frustum::from_view_proj(&(proj * view).to_cols_array_2d())
    }

    #[test]
    fn box_in_front_is_visible() {
        let f = looking_down_x();
        assert!(f.aabb_visible([900.0, -50.0, -50.0], [1000.0, 50.0, 50.0]));
    }

    #[test]
    fn box_behind_is_culled() {
        let f = looking_down_x();
        assert!(!f.aabb_visible([-1000.0, -50.0, -50.0], [-900.0, 50.0, 50.0]));
    }

    #[test]
    fn box_far_to_the_side_is_culled() {
        let f = looking_down_x();
        assert!(!f.aabb_visible([100.0, 2000.0, -50.0], [200.0, 2100.0, 50.0]));
        assert!(!f.aabb_visible([100.0, -50.0, 2000.0], [200.0, 50.0, 2100.0]));
    }

    #[test]
    fn box_straddling_a_plane_is_kept() {
        let f = looking_down_x();
        assert!(f.aabb_visible([100.0, 0.0, -50.0], [200.0, 5000.0, 50.0]));
    }
}
