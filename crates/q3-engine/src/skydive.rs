//! Largage au départ d'un match Battle Royale en zone.
//!
//! (Le freinage final — étape `Canopy` — est rendu par le moteur comme
//! un jetpack : mêmes lois qu'une voile, des flammes à la place.)
//!
//! Trois temps, comme dans les jeux du genre : l'avion qui traverse la
//! zone, la chute libre (on pique pour tomber vite, on se redresse pour
//! planer loin), puis la voile, lente et pilotable jusqu'au sol.
//!
//! Tout est une fonction pure de l'état et des commandes : le moteur
//! appelle [`Skydive::step`] à chaque pas de physique à la place du
//! déplacement au sol, tant que [`Skydive::stage`] n'est pas `Landed`.

use glam::Vec3;

/// Vitesse de l'avion (u/s).
pub const PLANE_SPEED: f32 = 1400.0;
/// Hauteur au-dessus du sol où la voile s'ouvre d'office.
pub const AUTO_OPEN_HEIGHT: f32 = 1500.0;
/// Chute libre à plat / en piqué (u/s vers le bas).
const FALL_FLAT: f32 = 800.0;
const FALL_DIVE: f32 = 1500.0;
/// Vitesse horizontale en chute libre à plat / en piqué.
const GLIDE_FLAT: f32 = 900.0;
const GLIDE_DIVE: f32 = 150.0;

/// Étape du largage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Plane,
    Freefall,
    Canopy,
    Landed,
}

/// Commandes du joueur pour un pas de largage.
#[derive(Debug, Clone, Copy)]
pub struct Controls {
    /// Avant / arrière, dans `[-1, 1]`.
    pub forward: f32,
    /// Droite / gauche, dans `[-1, 1]`.
    pub side: f32,
    /// Touche de saut enfoncée (sauter de l'avion, ouvrir la voile).
    pub jump: bool,
    /// Direction du regard (unitaire).
    pub look: Vec3,
}

/// État d'un largage.
#[derive(Debug, Clone)]
pub struct Skydive {
    /// Vitesse de croisière de l'avion (u/s).
    speed: f32,
    pub stage: Stage,
    /// Trajet de l'avion.
    from: Vec3,
    to: Vec3,
    /// Temps passé dans l'étape courante.
    since: f32,
    /// La touche de saut était enfoncée au pas précédent (on n'agit que
    /// sur un nouvel appui).
    jump_held: bool,
    /// L'allumage d'office du réacteur a déjà servi : si on le coupe
    /// ensuite, c'est à nous de le rallumer à temps.
    auto_opened: bool,
    /// Vitesse verticale à l'impact (u/s, positive vers le bas).
    impact: f32,
}

/// Vitesse d'impact sans dommage (le freinage normal pose à 230–400 u/s).
const SAFE_IMPACT: f32 = 520.0;

/// Dégâts d'un atterrissage à `impact` u/s : rien sous [`SAFE_IMPACT`],
/// 35 en chute libre à plat, mortel en piqué.
pub fn fall_damage(impact: f32) -> i32 {
    ((impact - SAFE_IMPACT) / 8.0).max(0.0).round() as i32
}

impl Skydive {
    /// Largage au-dessus de la zone `(center, radius)` : l'avion la
    /// traverse par son centre, cap `heading` (radians), à l'altitude
    /// `altitude`.
    pub fn over_zone(center: Vec3, radius: f32, heading: f32, altitude: f32) -> Self {
        let dir = Vec3::new(heading.cos(), heading.sin(), 0.0);
        let mid = Vec3::new(center.x, center.y, altitude);
        Self {
            speed: PLANE_SPEED,
            stage: Stage::Plane,
            from: mid - dir * radius * 1.15,
            to: mid + dir * radius * 1.15,
            since: 0.0,
            // Un appui en cours au lancement du match ne fait pas sauter.
            jump_held: true,
            auto_opened: false,
            impact: 0.0,
        }
    }

    /// Même largage, avec un avion plus rapide (traversée de l'île entière).
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = speed.max(PLANE_SPEED);
        self
    }

    /// Trajet de l'avion au-dessus de la zone : (entrée, sortie).
    pub fn route(&self) -> (Vec3, Vec3) {
        (self.from, self.to)
    }

    /// Vitesse verticale au moment de toucher le sol (u/s).
    pub fn impact_speed(&self) -> f32 {
        self.impact
    }

    /// Position de départ (à bord de l'avion).
    pub fn start(&self) -> Vec3 {
        self.from
    }

    /// Cap de l'avion (unitaire, horizontal).
    pub fn heading(&self) -> Vec3 {
        (self.to - self.from).normalize_or_zero()
    }

    /// Position de l'avion `clock` secondes après le décollage. Il
    /// poursuit sa route douze secondes après la zone, puis disparaît.
    pub fn plane_at(&self, clock: f32) -> Option<Vec3> {
        let length = (self.to - self.from).length();
        let travelled = clock.max(0.0) * self.speed;
        (travelled <= length + 12.0 * self.speed).then(|| self.from + self.heading() * travelled)
    }

    /// Instant (depuis le décollage) où sauter de l'avion pour viser
    /// `target` : quand l'avion passe au plus près.
    pub fn jump_time(&self, target: Vec3) -> f32 {
        let length = (self.to - self.from).length();
        let along = (target - self.from).dot(self.heading()).clamp(0.0, length);
        (along / self.speed - 0.5).max(1.2)
    }

    /// Pilote automatique (bots) : saute à `jump_at`, plane vers
    /// `target`, pique une fois la cible à portée, puis pose la voile
    /// dessus. `clock` = temps écoulé depuis le décollage.
    pub fn autopilot(&self, clock: f32, jump_at: f32, origin: Vec3, target: Vec3, floor_z: f32) -> Controls {
        let to = (target - origin).truncate();
        let dist = to.length();
        let height = (origin.z - floor_z).max(0.0);
        let ahead = if dist > 1.0 { Vec3::new(to.x / dist, to.y / dist, 0.0) } else { self.heading() };
        match self.stage {
            Stage::Plane => Controls { forward: 0.0, side: 0.0, jump: clock >= jump_at, look: self.heading() },
            Stage::Freefall => {
                let look = if dist < height * 0.8 { (ahead * 0.25 - Vec3::Z).normalize() } else { ahead };
                Controls { forward: 1.0, side: 0.0, jump: false, look }
            }
            _ => Controls { forward: if dist > 250.0 { 1.0 } else { -1.0 }, side: 0.0, jump: false, look: ahead },
        }
    }

    /// Temps de vol, tant qu'on est à bord de l'avion.
    pub fn aboard_clock(&self) -> Option<f32> {
        (self.stage == Stage::Plane).then_some(self.since)
    }

    /// Cale un passager encore à bord sur l'horloge de l'avion.
    pub fn ride(&mut self, clock: f32) {
        if self.stage == Stage::Plane {
            self.since = clock.max(0.0);
        }
    }

    /// Le largage est-il terminé ?
    pub fn landed(&self) -> bool {
        self.stage == Stage::Landed
    }

    /// Avance d'un pas `dt`. `floor_z` est l'altitude de `origin` une
    /// fois posé (sol ou surface de l'eau, + hauteur du corps).
    pub fn step(&mut self, c: Controls, origin: &mut Vec3, velocity: &mut Vec3, floor_z: f32, dt: f32) {
        let pressed = c.jump && !self.jump_held;
        self.jump_held = c.jump;
        self.since += dt;
        let height = origin.z - floor_z;
        match self.stage {
            Stage::Plane => {
                let length = (self.to - self.from).length().max(1.0);
                let travelled = self.since * self.speed;
                *origin = self.from + self.heading() * travelled.min(length);
                *velocity = self.heading() * self.speed;
                // Saut au choix (après une seconde de vol), d'office en bout de trajet.
                if (pressed && self.since > 1.0) || travelled >= length {
                    self.enter(Stage::Freefall);
                    *velocity = self.heading() * PLANE_SPEED * 0.45; // (élan d'un avion normal)
                }
            }
            Stage::Freefall => {
                // Piqué : 0 = regard à l'horizontale ou au-dessus, 1 = à la verticale.
                let dive = (-c.look.z).clamp(0.0, 1.0);
                let fall = FALL_FLAT + (FALL_DIVE - FALL_FLAT) * dive;
                let glide = (GLIDE_FLAT + (GLIDE_DIVE - GLIDE_FLAT) * dive)
                    * if c.forward < -0.1 { 0.35 } else { 1.0 };
                let ahead = Vec3::new(c.look.x, c.look.y, 0.0).normalize_or_zero();
                let right = Vec3::new(ahead.y, -ahead.x, 0.0);
                let wish = ahead * glide + right * c.side * 260.0;
                let k = (2.2 * dt).min(1.0);
                velocity.x += (wish.x - velocity.x) * k;
                velocity.y += (wish.y - velocity.y) * k;
                velocity.z += (-fall - velocity.z) * (1.6 * dt).min(1.0);
                *origin += *velocity * dt;
                // Allumage d'office une seule fois : qui coupe son réacteur
                // doit le rallumer lui-même avant le sol.
                let auto = height <= AUTO_OPEN_HEIGHT && !self.auto_opened;
                if auto || (pressed && self.since > 0.8) {
                    self.auto_opened |= auto;
                    self.enter(Stage::Canopy);
                }
            }
            Stage::Canopy => {
                // Avant = on file et on descend plus vite ; arrière = on freine.
                let (fall, speed) = if c.forward > 0.1 {
                    (400.0, 680.0)
                } else if c.forward < -0.1 {
                    (230.0, 220.0)
                } else {
                    (300.0, 430.0)
                };
                let ahead = Vec3::new(c.look.x, c.look.y, 0.0).normalize_or_zero();
                let right = Vec3::new(ahead.y, -ahead.x, 0.0);
                let wish = ahead * speed + right * c.side * 220.0;
                let k = (1.8 * dt).min(1.0);
                velocity.x += (wish.x - velocity.x) * k;
                velocity.y += (wish.y - velocity.y) * k;
                // L'ouverture freine sec : c'est la secousse de la voile.
                velocity.z += (-fall - velocity.z) * (3.5 * dt).min(1.0);
                *origin += *velocity * dt;
                // Nouvel appui : on coupe le réacteur et on retombe.
                if pressed && self.since > 0.5 {
                    self.auto_opened = true;
                    self.enter(Stage::Freefall);
                }
            }
            Stage::Landed => {}
        }
        if !matches!(self.stage, Stage::Plane | Stage::Landed) && origin.z <= floor_z {
            origin.z = floor_z;
            self.impact = (-velocity.z).max(0.0);
            velocity.z = 0.0;
            self.enter(Stage::Landed);
        }
    }

    fn enter(&mut self, stage: Stage) {
        self.stage = stage;
        self.since = 0.0;
    }
}

/// Place du joueur dans la cabine, en repère avion (X vers le nez, Z
/// vers le haut) : debout près de la rampe arrière, ouverte.
pub const CABIN_SEAT: [f32; 3] = [-300.0, 0.0, -46.0];
/// Moyeux des deux hélices, en repère avion.
pub const PROP_HUBS: [[f32; 3]; 2] = [[236.0, 380.0, 96.0], [236.0, -380.0, 96.0]];

/// Constructeur de pavés colorés (faces doublées : visibles des deux
/// côtés, donc de l'intérieur comme de l'extérieur de la cabine).
pub(crate) struct Blocks {
    vertices: Vec<q3_model::glb::GlbVertex>,
    indices: Vec<u32>,
}

impl Blocks {
    pub(crate) fn new() -> Self {
        Self { vertices: Vec::new(), indices: Vec::new() }
    }

    /// Pavé `centre ± demi-tailles`, effilé en X : `taper` est l'échelle
    /// de la section à l'extrémité +X (si > 0) ou −X (si < 0).
    pub(crate) fn add(&mut self, c: [f32; 3], h: [f32; 3], taper: f32, color: [u8; 4]) {
        let corner = |q: [f32; 3]| {
            let k = if (taper > 0.0 && q[0] > 0.0) || (taper < 0.0 && q[0] < 0.0) { taper.abs() } else { 1.0 };
            [c[0] + q[0] * h[0], c[1] + q[1] * h[1] * k, c[2] + q[2] * h[2] * k]
        };
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([1.0, 0.0, 0.0], [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0]]),
            ([-1.0, 0.0, 0.0], [[-1.0, 1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]]),
            ([0.0, 1.0, 0.0], [[1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
            ([0.0, -1.0, 0.0], [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]]),
            ([0.0, 0.0, 1.0], [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]),
            ([0.0, 0.0, -1.0], [[-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]),
        ];
        for (normal, quad) in faces {
            let base = self.vertices.len() as u32;
            // UV distincts par sommet : le shader en dérive son repère
            // tangent (des UV constants y donnent des NaN).
            for (q, uv) in quad.into_iter().zip([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]) {
                self.vertices.push(q3_model::glb::GlbVertex {
                    pos: corner(q),
                    _pad0: 0.0,
                    normal,
                    _pad1: 0.0,
                    uv,
                    color,
                    _pad2: 0.0,
                });
            }
            self.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            self.indices.extend([base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }

    pub(crate) fn finish(self) -> q3_model::glb::GlbMesh {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for v in &self.vertices {
            for a in 0..3 {
                lo[a] = lo[a].min(v.pos[a]);
                hi[a] = hi[a].max(v.pos[a]);
            }
        }
        q3_model::glb::GlbMesh {
            vertices: self.vertices,
            indices: self.indices,
            bounds_min: lo,
            bounds_max: hi,
            base_color_texture: None,
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            normal_texture: None,
            metallic_roughness_texture: None,
            metallic_factor: 0.0,
            roughness_factor: 0.8,
            lights: Vec::new(),
        }
    }
}

/// Modèle de l'avion de largage : cargo bimoteur à ailes hautes, nez
/// vers +X, Z vers le haut. Le fuselage est **creux** : une cabine de
/// 800 × 340 × 180 u, hublots sur les flancs, rampe arrière ouverte par
/// où l'on saute. Les hélices sont à part (cf. [`propeller_mesh`]).
pub fn plane_mesh() -> q3_model::glb::GlbMesh {
    let mut m = Blocks { vertices: Vec::new(), indices: Vec::new() };
    let (hull, floor, dark, stripe, seat) = (
        [196, 200, 204, 255],
        [84, 88, 94, 255],
        [38, 40, 46, 255],
        [214, 96, 30, 255],
        [150, 60, 40, 255],
    );
    // Cabine : x de −420 (rampe ouverte) à +380 (cloison), |y| ≤ 170,
    // plancher à z = −70, plafond à z = +110.
    m.add([-20.0, 0.0, -75.0], [400.0, 176.0, 5.0], 1.0, floor);
    m.add([-20.0, 0.0, 115.0], [400.0, 176.0, 5.0], 1.0, hull);
    m.add([384.0, 0.0, 20.0], [4.0, 176.0, 96.0], 1.0, hull);
    m.add([379.0, 0.0, -5.0], [2.0, 34.0, 64.0], 1.0, dark); // porte du poste
    for side in [-1.0_f32, 1.0] {
        let y = side * 173.0;
        // Flanc : bandeau bas, bandeau haut, montants entre les hublots.
        m.add([-20.0, y, -40.0], [400.0, 4.0, 32.0], 1.0, hull);
        m.add([-20.0, y, 85.0], [400.0, 4.0, 27.0], 1.0, hull);
        for k in 0..6 {
            m.add([-420.0 + 160.0 * k as f32, y, 25.0], [26.0, 4.0, 34.0], 1.0, hull);
        }
        m.add([-20.0, side * 178.0, -4.0], [400.0, 1.5, 5.0], 1.0, stripe);
        // Banquette le long du flanc et lampe de saut près de la rampe.
        m.add([20.0, side * 150.0, -52.0], [330.0, 18.0, 7.0], 1.0, seat);
        m.add([-404.0, side * 150.0, 70.0], [5.0, 8.0, 8.0], 1.0, [60, 230, 90, 255]);
    }
    // Rampe arrière, abaissée.
    m.add([-500.0, 0.0, -98.0], [84.0, 150.0, 4.0], 1.0, floor);
    // Nez effilé, vitres du poste.
    m.add([520.0, 0.0, 10.0], [136.0, 176.0, 96.0], 0.3, hull);
    m.add([470.0, 0.0, 78.0], [60.0, 120.0, 12.0], 1.0, dark);
    // Poutre de queue au-dessus de la rampe, dérive et plan horizontal.
    m.add([-640.0, 0.0, 90.0], [220.0, 120.0, 30.0], -0.3, hull);
    m.add([-780.0, 0.0, 220.0], [80.0, 8.0, 110.0], 1.0, hull);
    m.add([-790.0, 0.0, 334.0], [70.0, 9.0, 8.0], 1.0, stripe);
    m.add([-780.0, 0.0, 120.0], [64.0, 330.0, 8.0], 1.0, hull);
    // Aile haute d'un seul tenant, saumons, nacelles.
    m.add([40.0, 0.0, 132.0], [120.0, 900.0, 12.0], 1.0, hull);
    for side in [-1.0_f32, 1.0] {
        m.add([40.0, side * 900.0, 132.0], [90.0, 9.0, 15.0], 1.0, stripe);
        m.add([90.0, side * 380.0, 96.0], [130.0, 40.0, 38.0], 1.0, floor);
        m.add([226.0, side * 380.0, 96.0], [8.0, 18.0, 18.0], 1.0, dark);
    }
    m.finish()
}

/// Demi-longueur et hauteur d'un muret d'abri.
pub const WALL_HALF: f32 = 80.0;
pub const WALL_HEIGHT: f32 = 72.0;
/// Demi-côté et hauteur sous toit d'une cabane.
pub const HUT_HALF: f32 = 84.0;
pub const HUT_HEIGHT: f32 = 112.0;

/// Muret de pierre sèche, allongé sur X, posé sur son origine : assez
/// haut pour s'abriter debout, crête irrégulière.
pub fn wall_mesh() -> q3_model::glb::GlbMesh {
    let mut m = Blocks::new();
    let (stone, dark, moss) = ([128, 124, 116, 255], [92, 90, 86, 255], [96, 118, 70, 255]);
    m.add([0.0, 0.0, 26.0], [WALL_HALF, 11.0, 34.0], 1.0, stone);
    // (Le pied s'enfonce de 8 u : pas de jour sous le mur en pente.)
    for (x, half, top, color) in [(-52.0_f32, 26.0_f32, 12.0_f32, dark), (6.0, 30.0, 6.0, stone), (56.0, 22.0, 12.0, dark)] {
        m.add([x, 0.0, 60.0 + top * 0.5], [half, 10.0, top * 0.5], 1.0, color);
    }
    m.add([-20.0, 0.0, 61.0], [14.0, 11.5, 1.5], 1.0, moss);
    m.finish()
}

/// Cabane de planches ouverte vers +X : trois murs, un toit de tôle.
pub fn hut_mesh() -> q3_model::glb::GlbMesh {
    let mut m = Blocks::new();
    let (plank, post, roof) = ([150, 108, 62, 255], [86, 60, 38, 255], [120, 126, 132, 255]);
    let (h, top) = (HUT_HALF, HUT_HEIGHT);
    m.add([-h, 0.0, top * 0.5 - 4.0], [5.0, h, top * 0.5 + 4.0], 1.0, plank);
    for side in [-1.0_f32, 1.0] {
        m.add([-12.0, side * h, top * 0.5 - 4.0], [h - 12.0, 5.0, top * 0.5 + 4.0], 1.0, plank);
        m.add([h - 8.0, side * h, top * 0.5 - 4.0], [6.0, 6.0, top * 0.5 + 4.0], 1.0, post);
    }
    m.add([0.0, 0.0, top + 4.0], [h + 14.0, h + 14.0, 4.0], 1.0, roof);
    m.finish()
}

/// Caisse de butin : coffre en bois cerclé, posé sur son origine.
pub fn crate_mesh() -> q3_model::glb::GlbMesh {
    let mut m = Blocks { vertices: Vec::new(), indices: Vec::new() };
    let (wood, band, lid) = ([156, 112, 62, 255], [52, 54, 60, 255], [176, 130, 74, 255]);
    m.add([0.0, 0.0, 20.0], [38.0, 26.0, 20.0], 1.0, wood);
    m.add([0.0, 0.0, 43.0], [40.0, 28.0, 3.0], 1.0, lid);
    for x in [-26.0_f32, 26.0] {
        m.add([x, 0.0, 22.0], [4.0, 27.5, 22.5], 1.0, band);
    }
    m.add([0.0, -27.5, 30.0], [6.0, 1.5, 5.0], 1.0, [220, 190, 70, 255]);
    m.finish()
}

/// Hélice : quatre pales et leur moyeu, axe de rotation X, centrée sur
/// l'origine (à poser sur chacun des [`PROP_HUBS`]).
pub fn propeller_mesh() -> q3_model::glb::GlbMesh {
    let mut m = Blocks { vertices: Vec::new(), indices: Vec::new() };
    let dark = [38, 40, 46, 255];
    m.add([0.0, 0.0, 0.0], [3.0, 150.0, 11.0], 1.0, dark);
    m.add([0.0, 0.0, 0.0], [3.0, 11.0, 150.0], 1.0, dark);
    m.add([6.0, 0.0, 0.0], [12.0, 14.0, 14.0], 0.4, [214, 96, 30, 255]);
    m.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 120.0;

    fn idle(look: Vec3) -> Controls {
        Controls { forward: 0.0, side: 0.0, jump: false, look: look.normalize() }
    }

    /// Joue le largage jusqu'au sol (z = 0) ; renvoie (durée, distance
    /// horizontale depuis le saut, vitesse verticale à l'atterrissage).
    fn fly(mut sky: Skydive, mut pilot: impl FnMut(&Skydive, f32) -> Controls) -> (f32, f32, f32) {
        let (mut p, mut v) = (sky.start(), Vec3::ZERO);
        let (mut t, mut jumped_at, mut last_vz) = (0.0_f32, None, 0.0);
        while !sky.landed() {
            let c = pilot(&sky, p.z);
            sky.step(c, &mut p, &mut v, 0.0, DT);
            if sky.stage != Stage::Plane && jumped_at.is_none() {
                jumped_at = Some(p);
            }
            if !sky.landed() {
                last_vz = v.z;
            }
            t += DT;
            assert!(t < 600.0, "le largage ne se termine pas");
        }
        let from: Vec3 = jumped_at.unwrap();
        (t, (p - from).truncate().length(), last_vz)
    }

    #[test]
    fn plane_crosses_the_zone_then_drops_its_passenger() {
        let sky = Skydive::over_zone(Vec3::new(100.0, 200.0, 0.0), 10_000.0, 0.7, 9_000.0);
        assert!((sky.start().z - 9_000.0).abs() < 1.0);
        let mut copy = sky.clone();
        let (mut p, mut v) = (copy.start(), Vec3::ZERO);
        let mut t = 0.0;
        while copy.stage == Stage::Plane {
            copy.step(idle(Vec3::X), &mut p, &mut v, 0.0, DT);
            t += DT;
        }
        // 23 000 u à 1 400 u/s : seize secondes et demie, sans perdre d'altitude.
        assert!((t - 23_000.0 / PLANE_SPEED).abs() < 0.2, "{t}");
        assert!((p.z - 9_000.0).abs() < 1.0);
        assert!((p.truncate() - glam::Vec2::new(100.0, 200.0)).length() > 11_000.0);
    }

    #[test]
    fn diving_falls_faster_and_gliding_goes_further() {
        let sky = || Skydive::over_zone(Vec3::ZERO, 2_000.0, 0.0, 9_000.0);
        let jump_then = |look: Vec3| move |s: &Skydive, _z: f32| Controls { jump: s.stage == Stage::Plane && s.since > 1.2, ..idle(look) };
        let (t_dive, d_dive, _) = fly(sky(), jump_then(Vec3::new(0.2, 0.0, -1.0)));
        let (t_flat, d_flat, _) = fly(sky(), jump_then(Vec3::X));
        assert!(t_dive < t_flat - 2.0, "piqué {t_dive} s, à plat {t_flat} s");
        assert!(d_flat > d_dive * 2.0, "à plat {d_flat} u, piqué {d_dive} u");
        // Une chute qui se vit : ni instantanée, ni interminable.
        assert!((8.0..40.0).contains(&t_dive) && (10.0..60.0).contains(&t_flat));
    }

    #[test]
    fn canopy_opens_by_itself_and_lands_softly() {
        let sky = Skydive::over_zone(Vec3::ZERO, 2_000.0, 0.0, 9_000.0);
        let mut opened_at = None;
        let (_, _, vz) = fly(sky, |s, z| {
            if s.stage == Stage::Canopy && opened_at.is_none() {
                opened_at = Some(z);
            }
            Controls { jump: s.stage == Stage::Plane && s.since > 1.2, ..idle(Vec3::new(0.0, 0.3, -1.0)) }
        });
        let opened: f32 = opened_at.expect("la voile ne s'est pas ouverte");
        assert!(opened <= AUTO_OPEN_HEIGHT + 20.0 && opened > 1_000.0, "ouverture à {opened}");
        assert!(vz > -330.0, "atterrissage à {vz} u/s");
    }

    #[test]
    fn cutting_the_jetpack_too_late_hurts() {
        let land = |cut_at: Option<f32>| {
            let mut sky = Skydive::over_zone(Vec3::ZERO, 5000.0, 0.0, 9000.0);
            let (mut o, mut v) = (sky.start(), Vec3::ZERO);
            let look = Vec3::X;
            let mut t = 0.0;
            // Saut au bout de 2 s, puis descente sans rien toucher.
            while !sky.landed() && t < 200.0 {
                let jump = (t > 2.0 && t < 2.1)
                    || cut_at.is_some_and(|h| sky.stage == Stage::Canopy && o.z < h && sky.since > 0.6);
                sky.step(Controls { forward: 0.0, side: 0.0, jump, look }, &mut o, &mut v, 0.0, 1.0 / 60.0);
                // (On relâche la touche un pas sur deux pour refaire un appui.)
                sky.step(Controls { forward: 0.0, side: 0.0, jump: false, look }, &mut o, &mut v, 0.0, 1.0 / 60.0);
                t += 2.0 / 60.0;
            }
            assert!(sky.landed());
            fall_damage(sky.impact_speed())
        };
        // Freinage tenu jusqu'au sol : indemne.
        assert_eq!(land(None), 0);
        // Réacteur coupé à 600 u du sol et jamais rallumé : on se fait mal.
        let hurt = land(Some(600.0));
        assert!((5..100).contains(&hurt), "dégâts {hurt}");
        assert!(fall_damage(1500.0) >= 100);
    }

    #[test]
    fn plane_model_and_route_are_sane() {
        let m = plane_mesh();
        assert!(m.vertices.len() > 300 && m.indices.len() % 3 == 0);
        // La place du joueur est dans la cabine, pieds sur le plancher,
        // et rien ne bouche la rampe derrière lui.
        let [sx, sy, sz] = CABIN_SEAT;
        assert!((-420.0..380.0).contains(&sx) && sy.abs() < 170.0 && (sz - 24.0 + 70.0).abs() < 1.0);
        let blocked = m.vertices.chunks(4).any(|quad| {
            let x = quad[0].pos[0];
            let flat = quad.iter().all(|v| (v.pos[0] - x).abs() < 0.01);
            let spans = |a: usize, lo: f32, hi: f32| {
                quad.iter().any(|v| v.pos[a] <= lo) && quad.iter().any(|v| v.pos[a] >= hi)
            };
            flat && x < sx && x > -700.0 && spans(1, -60.0, 60.0) && spans(2, -40.0, 20.0)
        });
        assert!(!blocked, "la rampe arrière est bouchée");
        let prop = propeller_mesh();
        assert!(prop.bounds_max[2] > 140.0 && prop.bounds_max[1] > 140.0 && prop.bounds_max[0] < 30.0);
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
        // Nez vers +X, plus large que long, dérive vers le haut.
        assert!(m.bounds_max[0] > 450.0 && m.bounds_min[0] < -450.0);
        assert!(m.bounds_max[1] > 600.0 && (m.bounds_max[1] + m.bounds_min[1]).abs() < 1.0);
        assert!(m.bounds_max[2] > 200.0);
        let sky = Skydive::over_zone(Vec3::ZERO, 10_000.0, 0.0, 9_000.0);
        assert_eq!(sky.plane_at(0.0), Some(sky.start()));
        let later = sky.plane_at(20.0).expect("l'avion poursuit sa route après la zone");
        assert!((later.x - sky.start().x - 20.0 * PLANE_SPEED).abs() < 1.0);
        assert!(sky.plane_at(40.0).is_none());
    }

    #[test]
    fn autopilot_lands_near_its_target() {
        for (k, side) in [(0.3_f32, 4_000.0_f32), (0.7, -2_500.0), (0.5, 0.0)] {
            let mut sky = Skydive::over_zone(Vec3::ZERO, 10_000.0, 0.4, 9_000.0);
            let h = sky.heading();
            let target = sky.start().lerp(sky.start() + h * 23_000.0, k) * Vec3::new(1.0, 1.0, 0.0)
                + Vec3::new(h.y, -h.x, 0.0) * side;
            let jump_at = sky.jump_time(target);
            let (mut p, mut v, mut clock) = (sky.start(), Vec3::ZERO, 0.0);
            while !sky.landed() {
                let c = sky.autopilot(clock, jump_at, p, target, 0.0);
                sky.step(c, &mut p, &mut v, 0.0, DT);
                clock += DT;
                assert!(clock < 300.0);
            }
            let miss = (p - target).truncate().length();
            assert!(miss < 900.0, "atterrissage à {miss} u de la cible (côté {side})");
        }
    }

    #[test]
    fn opening_early_carries_across_the_zone() {
        let sky = Skydive::over_zone(Vec3::ZERO, 2_000.0, 0.0, 9_000.0);
        let mut taps = 0;
        let (t, dist, _) = fly(sky, |s, _| {
            // Un appui pour sauter, relâché, puis un appui pour ouvrir.
            let jump = match s.stage {
                Stage::Plane => s.since > 1.2,
                Stage::Freefall => s.since > 1.5,
                _ => false,
            };
            taps += usize::from(jump);
            Controls { forward: 1.0, jump, ..idle(Vec3::Y) }
        });
        assert!(taps > 0);
        assert!(dist > 12_000.0, "portée sous voile : {dist}");
        assert!(t > 20.0);
    }
}
