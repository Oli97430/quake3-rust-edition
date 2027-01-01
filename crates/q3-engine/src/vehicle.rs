//! Buggy tout-terrain pour traverser l'île de la Réunion.
//!
//! Conduite « arcade » : accélération franche, direction qui se durcit
//! avec la vitesse, pentes qui freinent ou emportent, gués lents. Le
//! véhicule colle au relief ; son assiette (tangage, roulis) se lit sur
//! quatre points du sol. Fonction pure de l'état et des commandes : le
//! moteur fournit la hauteur du sol par une fermeture.

use crate::skydive::Blocks;
use glam::Vec3;

/// Vitesse de pointe sur route, en marche avant (u/s).
pub const TOP_SPEED: f32 = 2000.0;
/// Vitesse de pointe hors route.
pub const OFFROAD_SPEED: f32 = 1300.0;
const REVERSE_SPEED: f32 = 500.0;
/// Vitesse maximale dans l'eau (gué).
const FORD_SPEED: f32 = 260.0;
/// Empattement et demi-voie (u).
const WHEEL_BASE: f32 = 58.0;
const HALF_TRACK: f32 = 34.0;
/// Rayon d'une roue.
pub const WHEEL_RADIUS: f32 = 17.0;
/// Distance jusqu'à laquelle on peut monter à bord.
pub const BOARD_REACH: f32 = 170.0;

/// Positions des quatre roues en repère véhicule (X vers l'avant).
pub const WHEELS: [[f32; 3]; 4] = [
    [WHEEL_BASE, HALF_TRACK + 6.0, WHEEL_RADIUS],
    [WHEEL_BASE, -HALF_TRACK - 6.0, WHEEL_RADIUS],
    [-WHEEL_BASE, HALF_TRACK + 6.0, WHEEL_RADIUS],
    [-WHEEL_BASE, -HALF_TRACK - 6.0, WHEEL_RADIUS],
];

/// Commandes du conducteur pour un pas.
#[derive(Debug, Clone, Copy, Default)]
pub struct Drive {
    /// Gaz : avant (+1) / arrière (−1).
    pub throttle: f32,
    /// Volant : droite (+1) / gauche (−1).
    pub steer: f32,
    /// Frein à main.
    pub brake: bool,
    /// Les roues sont sur une route : on y roule bien plus vite.
    pub road: bool,
}

/// Vitesse de pointe d'un bateau en eau libre.
pub const BOAT_SPEED: f32 = 1500.0;
/// Solidité d'un véhicule neuf.
pub const FULL_HEALTH: f32 = 220.0;

/// Genre de véhicule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Buggy,
    Boat,
}

/// Un véhicule posé sur l'île.
#[derive(Debug, Clone)]
pub struct Vehicle {
    pub kind: Kind,
    /// Solidité restante ; à zéro, c'est une épave.
    pub health: f32,
    /// Point au sol sous le centre du châssis.
    pub pos: Vec3,
    /// Cap (radians, 0 = +X).
    pub yaw: f32,
    /// Vitesse le long du cap (u/s, négative en marche arrière).
    pub speed: f32,
    /// Assiette lue sur le relief (radians).
    pub pitch: f32,
    pub roll: f32,
    /// Angle des roues (rotation) et braquage courant des roues avant.
    pub wheel_spin: f32,
    pub steer: f32,
}

impl Vehicle {
    pub fn new(pos: Vec3, yaw: f32) -> Self {
        Self {
            kind: Kind::Buggy,
            health: FULL_HEALTH,
            pos,
            yaw,
            speed: 0.0,
            pitch: 0.0,
            roll: 0.0,
            wheel_spin: 0.0,
            steer: 0.0,
        }
    }

    /// Bateau à moteur, à flot en `pos`.
    pub fn boat(pos: Vec3, yaw: f32) -> Self {
        Self { kind: Kind::Boat, ..Self::new(pos, yaw) }
    }

    /// Épave : ni conduite ni embarquement.
    pub fn wrecked(&self) -> bool {
        self.health <= 0.0
    }

    /// Encaisse `amount` ; renvoie vrai si le véhicule vient d'être détruit.
    pub fn damage(&mut self, amount: f32) -> bool {
        let was_alive = !self.wrecked();
        self.health = (self.health - amount).max(0.0);
        if self.wrecked() {
            self.speed = 0.0;
        }
        was_alive && self.wrecked()
    }

    /// Cap unitaire, horizontal.
    pub fn heading(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), self.yaw.sin(), 0.0)
    }

    /// Avance d'un pas `dt`. `ground(x, y)` donne l'altitude du sol,
    /// `sea` celle de l'eau.
    pub fn step(&mut self, d: Drive, ground: impl Fn(f32, f32) -> f32, sea: f32, dt: f32) {
        if self.kind == Kind::Boat {
            return self.step_boat(d, ground, sea, dt);
        }
        let h = self.heading();
        let right = Vec3::new(h.y, -h.x, 0.0);
        let at = |p: Vec3| ground(p.x, p.y);
        // Assiette : pente sous l'empattement et sous la voie.
        let (front, back) = (at(self.pos + h * WHEEL_BASE), at(self.pos - h * WHEEL_BASE));
        let (rz, lz) = (at(self.pos + right * HALF_TRACK), at(self.pos - right * HALF_TRACK));
        let slope = (front - back) / (2.0 * WHEEL_BASE);
        let k = (10.0 * dt).min(1.0);
        self.pitch += (slope.atan() - self.pitch) * k;
        self.roll += (((rz - lz) / (2.0 * HALF_TRACK)).atan() - self.roll) * k;

        // Moteur, frein, résistances.
        let wading = at(self.pos) < sea - 12.0;
        let top = if wading {
            FORD_SPEED
        } else if d.road {
            TOP_SPEED
        } else {
            OFFROAD_SPEED
        };
        let throttle = d.throttle.clamp(-1.0, 1.0);
        let mut accel = 0.0;
        if throttle > 0.05 {
            // Le couple s'épuise en approchant de la vitesse de pointe.
            accel += 1300.0 * throttle * (1.0 - (self.speed / top).clamp(0.0, 1.0));
            if self.speed < 0.0 {
                accel += 1600.0; // on freine avant de repartir
            }
        } else if throttle < -0.05 {
            accel += if self.speed > 30.0 { -1800.0 } else { 700.0 * throttle };
        }
        // La pente tire le véhicule (gravité le long du cap).
        accel -= 800.0 * slope / (1.0 + slope * slope).sqrt();
        self.speed += accel * dt;
        // Roulement + air ; frein à main ; eau.
        // (Gaz coupés, le frein moteur ralentit franchement.)
        let coast = if throttle.abs() <= 0.05 { 0.6 } else { 0.05 };
        let drag = coast + if d.brake { 3.5 } else { 0.0 } + if wading { 2.5 } else { 0.0 };
        self.speed -= self.speed * (drag * dt).min(1.0);
        if throttle.abs() <= 0.05 && self.speed.abs() < 12.0 && slope.abs() < 0.12 {
            self.speed = 0.0;
        }
        self.speed = self.speed.clamp(-REVERSE_SPEED, TOP_SPEED);

        // Direction : vive à basse vitesse, douce à fond ; nulle à l'arrêt.
        self.steer += (d.steer.clamp(-1.0, 1.0) - self.steer) * (8.0 * dt).min(1.0);
        let grip = (self.speed.abs() / 220.0).min(1.0);
        let rate = (2.1 - 1.2 * (self.speed.abs() / TOP_SPEED)).max(0.8);
        self.yaw -= self.steer * rate * grip * self.speed.signum() * dt;

        self.pos += self.heading() * self.speed * dt;
        self.pos.z = at(self.pos).max(sea - 26.0);
        self.wheel_spin += self.speed / WHEEL_RADIUS * dt;
    }

    /// Pas d'un bateau : il flotte à la surface, file en eau libre et
    /// s'échoue (presque à l'arrêt) dès que le fond remonte.
    fn step_boat(&mut self, d: Drive, ground: impl Fn(f32, f32) -> f32, sea: f32, dt: f32) {
        let afloat = ground(self.pos.x, self.pos.y) < sea - 14.0;
        let top = if afloat { BOAT_SPEED } else { 70.0 };
        let throttle = d.throttle.clamp(-1.0, 1.0);
        if throttle > 0.05 {
            self.speed += 1400.0 * throttle * (1.0 - (self.speed / top).clamp(0.0, 1.0)) * dt;
        } else if throttle < -0.05 {
            self.speed += 600.0 * throttle * dt;
        }
        let coast = if throttle.abs() <= 0.05 { 0.5 } else { 0.07 };
        let drag = coast + if d.brake { 2.0 } else { 0.0 } + if afloat { 0.0 } else { 12.0 };
        self.speed -= self.speed * (drag * dt).min(1.0);
        self.speed = self.speed.clamp(-300.0, BOAT_SPEED);
        // La barre : le bateau vire en dérapant, plus mollement qu'un buggy.
        self.steer += (d.steer.clamp(-1.0, 1.0) - self.steer) * (4.0 * dt).min(1.0);
        let grip = (self.speed.abs() / 300.0).min(1.0);
        self.yaw -= self.steer * 1.1 * grip * self.speed.signum() * dt;
        // La coque ne monte pas sur la plage : elle bute et s'arrête.
        let next = self.pos + self.heading() * self.speed * dt;
        if ground(next.x, next.y) < sea - 14.0 || !afloat {
            self.pos = next;
        } else {
            self.speed = 0.0;
        }
        self.pos.z = sea - 4.0;
        // Il se cabre en accélérant et gîte dans les virages.
        let k = (4.0 * dt).min(1.0);
        self.pitch += ((self.speed / BOAT_SPEED) * 0.16 - self.pitch) * k;
        self.roll += (self.steer * grip * 0.25 - self.roll) * k;
        self.wheel_spin += dt;
    }

    /// Après un pas parti de `before` : si les obstacles repoussent le
    /// véhicule (`push_out(corps, vitesse)`), il glisse le long et son cap
    /// suit la déviation ; s'il bute de face, il pivote pour contourner.
    pub fn collide(&mut self, before: Vec3, push_out: impl FnOnce(&mut Vec3, &mut Vec3), dt: f32) {
        let mut hull = self.pos + Vec3::Z * 24.0;
        let mut vel = self.heading() * self.speed;
        push_out(&mut hull, &mut vel);
        if (hull - self.pos).truncate().length() <= 0.5 {
            return;
        }
        self.pos.x = hull.x;
        self.pos.y = hull.y;
        let moved = (self.pos - before).truncate();
        if moved.length() > self.speed.abs() * dt * 0.35 && self.speed > 0.0 {
            let along = moved.y.atan2(moved.x);
            let turn = (along - self.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            self.yaw += turn * (6.0 * dt).min(1.0);
        } else {
            let side = if self.steer > 0.05 { -1.0 } else { 1.0 };
            self.yaw += side * 1.8 * dt * self.speed.signum();
        }
        self.speed *= 0.985;
    }

    /// Matrice monde du châssis (cap, tangage, roulis, puis position).
    pub fn chassis(&self) -> glam::Mat4 {
        let rot = glam::Quat::from_rotation_z(self.yaw)
            * glam::Quat::from_rotation_y(-self.pitch)
            * glam::Quat::from_rotation_x(self.roll);
        glam::Mat4::from_rotation_translation(rot, self.pos)
    }

    /// Matrice locale de la roue `i` (braquage à l'avant, rotation).
    pub fn wheel_local(&self, i: usize) -> glam::Mat4 {
        let steer = if i < 2 { -self.steer * 0.45 } else { 0.0 };
        glam::Mat4::from_translation(Vec3::from(WHEELS[i]))
            * glam::Mat4::from_rotation_z(steer)
            * glam::Mat4::from_rotation_y(self.wheel_spin)
    }
}

/// Châssis du buggy : nez vers +X, posé sur son origine, Z vers le haut.
pub fn buggy_mesh() -> q3_model::glb::GlbMesh {
    let mut m = Blocks::new();
    let (body, dark, frame, seat, lamp) = (
        [214, 96, 30, 255],
        [40, 42, 48, 255],
        [70, 74, 82, 255],
        [120, 70, 40, 255],
        [255, 240, 170, 255],
    );
    // Plancher, capot effilé, plateau arrière.
    m.add([0.0, 0.0, 22.0], [72.0, 30.0, 5.0], 1.0, dark);
    m.add([52.0, 0.0, 34.0], [30.0, 28.0, 9.0], 0.6, body);
    m.add([-50.0, 0.0, 32.0], [26.0, 30.0, 7.0], 1.0, body);
    // Flancs bas et pare-chocs.
    for side in [-1.0_f32, 1.0] {
        m.add([0.0, side * 31.0, 31.0], [44.0, 2.5, 7.0], 1.0, body);
        m.add([78.0, side * 20.0, 36.0], [3.0, 5.0, 5.0], 1.0, lamp);
    }
    m.add([84.0, 0.0, 24.0], [4.0, 34.0, 5.0], 1.0, frame);
    m.add([-80.0, 0.0, 24.0], [4.0, 34.0, 5.0], 1.0, frame);
    // Sièges et volant.
    for side in [-1.0_f32, 1.0] {
        m.add([-8.0, side * 15.0, 33.0], [12.0, 11.0, 4.0], 1.0, seat);
        m.add([-21.0, side * 15.0, 46.0], [3.0, 11.0, 14.0], 1.0, seat);
    }
    m.add([20.0, 15.0, 46.0], [2.0, 8.0, 8.0], 1.0, dark);
    // Arceau : quatre montants et le toit en tubes.
    for (x, top) in [(26.0_f32, 78.0_f32), (-34.0, 82.0)] {
        for side in [-1.0_f32, 1.0] {
            m.add([x, side * 29.0, (top + 30.0) * 0.5], [2.5, 2.5, (top - 30.0) * 0.5], 1.0, frame);
        }
        m.add([x, 0.0, top], [2.5, 31.0, 2.5], 1.0, frame);
    }
    for side in [-1.0_f32, 1.0] {
        m.add([-4.0, side * 29.0, 80.0], [32.0, 2.5, 2.5], 1.0, frame);
    }
    // Roue de secours à l'arrière.
    m.add([-78.0, 0.0, 46.0], [5.0, 14.0, 14.0], 1.0, dark);
    m.finish()
}

/// Bateau à moteur : coque effilée vers +X, posée sur la ligne de
/// flottaison (origine), pare-brise et moteur hors-bord.
pub fn boat_mesh() -> q3_model::glb::GlbMesh {
    let mut m = Blocks::new();
    let (hull, deck, dark, glass, seat) = (
        [236, 238, 240, 255],
        [176, 130, 74, 255],
        [40, 42, 48, 255],
        [120, 170, 200, 255],
        [200, 60, 40, 255],
    );
    // Coque : arrière carré, étrave effilée.
    m.add([-30.0, 0.0, 6.0], [60.0, 34.0, 14.0], 1.0, hull);
    m.add([70.0, 0.0, 6.0], [42.0, 34.0, 14.0], 0.15, hull);
    m.add([-30.0, 0.0, 21.0], [58.0, 30.0, 1.5], 1.0, deck);
    m.add([-30.0, 0.0, 15.0], [61.0, 35.0, 2.0], 1.0, seat);
    // Pare-brise, banquette, moteur.
    m.add([22.0, 0.0, 34.0], [2.0, 28.0, 11.0], 1.0, glass);
    m.add([-36.0, 0.0, 28.0], [10.0, 24.0, 5.0], 1.0, seat);
    m.add([-98.0, 0.0, 18.0], [9.0, 9.0, 18.0], 1.0, dark);
    m.finish()
}

/// Roue : pneu octogonal approché par trois pavés croisés, axe Y,
/// centrée sur l'origine.
pub fn wheel_mesh() -> q3_model::glb::GlbMesh {
    let mut m = Blocks::new();
    let (tyre, rim) = ([30, 30, 34, 255], [170, 174, 180, 255]);
    let r = WHEEL_RADIUS;
    m.add([0.0, 0.0, 0.0], [r, 7.0, r * 0.42], 1.0, tyre);
    m.add([0.0, 0.0, 0.0], [r * 0.42, 7.0, r], 1.0, tyre);
    m.add([0.0, 0.0, 0.0], [r * 0.74, 7.0, r * 0.74], 1.0, tyre);
    m.add([0.0, 0.0, 0.0], [r * 0.4, 8.0, r * 0.4], 1.0, rim);
    m.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(v: &mut Vehicle, d: Drive, ground: impl Fn(f32, f32) -> f32 + Copy, secs: f32) {
        let mut t = 0.0;
        while t < secs {
            v.step(d, ground, -1000.0, 1.0 / 60.0);
            t += 1.0 / 60.0;
        }
    }

    #[test]
    fn accelerates_then_tops_out_on_the_flat() {
        let mut v = Vehicle::new(Vec3::ZERO, 0.0);
        run(&mut v, Drive { throttle: 1.0, road: true, ..Default::default() }, |_, _| 0.0, 12.0);
        assert!(v.speed > TOP_SPEED * 0.75 && v.speed <= TOP_SPEED, "vitesse {}", v.speed);
        // Hors route, on plafonne nettement plus bas.
        let mut off = Vehicle::new(Vec3::ZERO, 0.0);
        run(&mut off, Drive { throttle: 1.0, ..Default::default() }, |_, _| 0.0, 12.0);
        assert!(off.speed < v.speed * 0.8 && off.speed > 800.0, "hors route {}", off.speed);
        assert!(v.pos.x > 8000.0 && v.pos.y.abs() < 1.0);
        // Lâcher les gaz et tirer le frein à main : arrêt en quelques secondes.
        run(&mut v, Drive { brake: true, ..Default::default() }, |_, _| 0.0, 4.0);
        assert_eq!(v.speed, 0.0);
    }

    #[test]
    fn steering_turns_and_slopes_slow_the_climb() {
        // Volant à droite : le cap tourne vers −Y.
        let mut v = Vehicle::new(Vec3::ZERO, 0.0);
        run(&mut v, Drive { throttle: 1.0, steer: 1.0, ..Default::default() }, |_, _| 0.0, 1.5);
        assert!(v.yaw < -0.5, "cap {}", v.yaw);
        // En côte (30 %), on plafonne plus bas que sur le plat et le nez se lève.
        let mut up = Vehicle::new(Vec3::ZERO, 0.0);
        run(&mut up, Drive { throttle: 1.0, ..Default::default() }, |x, _| x * 0.3, 10.0);
        let mut flat = Vehicle::new(Vec3::ZERO, 0.0);
        run(&mut flat, Drive { throttle: 1.0, ..Default::default() }, |_, _| 0.0, 10.0);
        assert!(up.speed > 300.0 && up.speed < flat.speed * 0.9, "côte {} plat {}", up.speed, flat.speed);
        assert!(up.pitch > 0.2 && (up.pos.z - up.pos.x * 0.3).abs() < 1.0);
    }

    #[test]
    fn water_is_a_slow_ford_and_models_are_sane() {
        let mut v = Vehicle::new(Vec3::ZERO, 0.0);
        let mut t = 0.0;
        while t < 8.0 {
            v.step(Drive { throttle: 1.0, ..Default::default() }, |_, _| -60.0, 0.0, 1.0 / 60.0);
            t += 1.0 / 60.0;
        }
        assert!(v.speed > 20.0 && v.speed <= FORD_SPEED, "gué {}", v.speed);
        // (Le châssis reste à fleur d'eau, pas au fond.)
        assert!(v.pos.z >= -26.5);
        // Bateau : rapide au large, échoué sur la plage, toujours à flot.
        let mut b = Vehicle::boat(Vec3::ZERO, 0.0);
        let shore = |x: f32, _: f32| if x < 9000.0 { -200.0 } else { 20.0 };
        let mut fastest = 0.0_f32;
        let mut t = 0.0;
        while t < 30.0 {
            b.step(Drive { throttle: 1.0, ..Default::default() }, shore, 0.0, 1.0 / 60.0);
            fastest = fastest.max(b.speed);
            t += 1.0 / 60.0;
        }
        assert!(fastest > BOAT_SPEED * 0.7, "bateau {fastest}");
        assert!(b.speed < 80.0 && b.pos.x > 8900.0 && b.pos.x < 9100.0, "échouage {} à {}", b.speed, b.pos.x);
        assert!((b.pos.z + 4.0).abs() < 0.01);
        // Solidité : le coup de grâce est signalé une seule fois.
        assert!(!b.damage(100.0) && b.damage(500.0) && !b.damage(10.0) && b.wrecked());
        assert!(boat_mesh().vertices.len() > 100);
        let (body, wheel) = (buggy_mesh(), wheel_mesh());
        assert!(body.vertices.len() > 200 && body.indices.len() % 3 == 0);
        assert!(body.bounds_min[2] >= 0.0 && body.bounds_max[0] > 70.0);
        assert!((wheel.bounds_max[2] - WHEEL_RADIUS).abs() < 0.5);
    }
}
