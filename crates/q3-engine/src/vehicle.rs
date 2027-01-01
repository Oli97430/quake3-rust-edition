//! Véhicules pour traverser l'île de la Réunion : buggy, pick-up, vedette.
//!
//! Conduite « arcade » : accélération franche, direction qui se durcit
//! avec la vitesse, pentes qui freinent ou emportent, gués lents. Le
//! véhicule colle au relief ; son assiette (tangage, roulis) se lit sur
//! quatre points du sol. Fonction pure de l'état et des commandes : le
//! moteur fournit la hauteur du sol par une fermeture.

use glam::Vec3;

/// Vitesse de pointe du plus rapide des véhicules, sur route (u/s).
pub const TOP_SPEED: f32 = 2000.0;
const REVERSE_SPEED: f32 = 500.0;
/// Vitesse maximale dans l'eau (gué).
const FORD_SPEED: f32 = 260.0;
/// Débattement d'une roue de part et d'autre du repos (u).
const TRAVEL: f32 = 7.0;
/// Rayon d'une roue.
pub const WHEEL_RADIUS: f32 = 17.0;
/// Distance jusqu'à laquelle on peut monter à bord.
pub const BOARD_REACH: f32 = 170.0;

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
/// Genre de véhicule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Léger et vif.
    Buggy,
    /// Plus lent, mais encaisse bien davantage et grimpe mieux.
    Pickup,
    Boat,
}

/// Ce qui distingue un véhicule d'un autre.
struct Spec {
    /// Vitesse de pointe sur route, puis hors route.
    top: f32,
    offroad: f32,
    accel: f32,
    /// Part de la pente qui le retient.
    weight: f32,
    health: f32,
    /// Demi-empattement, demi-voie, rayon de roue.
    base: f32,
    track: f32,
    wheel: f32,
}

impl Kind {
    fn spec(self) -> Spec {
        match self {
            Kind::Buggy => Spec { top: TOP_SPEED, offroad: 1300.0, accel: 1300.0, weight: 1.0, health: 220.0, base: 58.0, track: 40.0, wheel: WHEEL_RADIUS },
            Kind::Pickup => Spec { top: 1750.0, offroad: 1150.0, accel: 1050.0, weight: 0.75, health: 380.0, base: 72.0, track: 41.0, wheel: 20.0 },
            Kind::Boat => Spec { top: BOAT_SPEED, offroad: BOAT_SPEED, accel: 1400.0, weight: 0.0, health: 220.0, base: 58.0, track: 30.0, wheel: WHEEL_RADIUS },
        }
    }

    /// Nom du modèle chargé dans le moteur de rendu.
    pub fn model(self) -> &'static str {
        match self {
            Kind::Buggy => "veh_buggy",
            Kind::Pickup => "veh_pickup",
            Kind::Boat => "veh_boat",
        }
    }

    /// Nom affiché au joueur.
    pub fn label(self) -> &'static str {
        match self {
            Kind::Buggy => "BUGGY",
            Kind::Pickup => "PICKUP",
            Kind::Boat => "BOAT",
        }
    }

    /// Solidité à l'état neuf.
    pub fn full_health(self) -> f32 {
        self.spec().health
    }

    pub fn top_speed(self) -> f32 {
        self.spec().top
    }

    /// Centres des roues, en repère véhicule : les deux avant d'abord.
    pub fn wheels(self) -> [[f32; 3]; 4] {
        let Spec { base, track, wheel, .. } = self.spec();
        [[base, track, wheel], [base, -track, wheel], [-base, track, wheel], [-base, -track, wheel]]
    }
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
    /// Course de chaque roue sur sa suspension (u).
    travel: [f32; 4],
    /// La caisse plonge au freinage et penche en virage (radians).
    lean: glam::Vec2,
    /// Vitesse au pas précédent, pour en tirer l'accélération.
    last_speed: f32,
}

impl Vehicle {
    pub fn new(pos: Vec3, yaw: f32) -> Self {
        Self {
            kind: Kind::Buggy,
            health: Kind::Buggy.full_health(),
            pos,
            yaw,
            speed: 0.0,
            pitch: 0.0,
            roll: 0.0,
            wheel_spin: 0.0,
            steer: 0.0,
            travel: [0.0; 4],
            lean: glam::Vec2::ZERO,
            last_speed: 0.0,
        }
    }

    /// Pick-up, ou buggy deux fois sur trois selon le rang `k`.
    pub fn land(k: usize, pos: Vec3, yaw: f32) -> Self {
        let kind = if k % 3 == 1 { Kind::Pickup } else { Kind::Buggy };
        Self { kind, health: kind.full_health(), ..Self::new(pos, yaw) }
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
        let spec = self.kind.spec();
        let at = |p: Vec3| ground(p.x, p.y);
        let slope = self.settle(&ground, dt);

        // Moteur, frein, résistances.
        let wading = at(self.pos) < sea - 12.0;
        let top = if wading {
            FORD_SPEED
        } else if d.road {
            spec.top
        } else {
            spec.offroad
        };
        let throttle = d.throttle.clamp(-1.0, 1.0);
        let mut accel = 0.0;
        if throttle > 0.05 {
            // Le couple s'épuise en approchant de la vitesse de pointe.
            accel += spec.accel * throttle * (1.0 - (self.speed / top).clamp(0.0, 1.0));
            if self.speed < 0.0 {
                accel += 1600.0; // on freine avant de repartir
            }
        } else if throttle < -0.05 {
            accel += if self.speed > 30.0 { -1800.0 } else { 700.0 * throttle };
        }
        // La pente tire le véhicule (gravité le long du cap).
        accel -= 800.0 * spec.weight * slope / (1.0 + slope * slope).sqrt();
        self.speed += accel * dt;
        // Roulement + air ; frein à main ; eau.
        // (Gaz coupés, le frein moteur ralentit franchement.)
        let coast = if throttle.abs() <= 0.05 { 0.6 } else { 0.05 };
        let drag = coast + if d.brake { 3.5 } else { 0.0 } + if wading { 2.5 } else { 0.0 };
        self.speed -= self.speed * (drag * dt).min(1.0);
        if throttle.abs() <= 0.05 && self.speed.abs() < 12.0 && slope.abs() < 0.12 {
            self.speed = 0.0;
        }
        self.speed = self.speed.clamp(-REVERSE_SPEED, spec.top);

        // Direction : vive à basse vitesse, douce à fond ; nulle à l'arrêt.
        self.steer += (d.steer.clamp(-1.0, 1.0) - self.steer) * (8.0 * dt).min(1.0);
        let grip = (self.speed.abs() / 220.0).min(1.0);
        let rate = (2.1 - 1.2 * (self.speed.abs() / TOP_SPEED)).max(0.8);
        self.yaw -= self.steer * rate * grip * self.speed.signum() * dt;

        self.pos += self.heading() * self.speed * dt;
        self.pos.z = at(self.pos).max(sea - 26.0);
    }

    /// Pose la caisse et les roues sur le relief, fait tourner les roues
    /// et jouer les suspensions. Renvoie la pente le long du cap. (Seul,
    /// pour les véhicules dont la position vient du serveur.)
    pub fn settle(&mut self, ground: &impl Fn(f32, f32) -> f32, dt: f32) -> f32 {
        let Spec { base, track, wheel, .. } = self.kind.spec();
        let h = self.heading();
        let right = Vec3::new(h.y, -h.x, 0.0);
        let at = |p: Vec3| ground(p.x, p.y);
        let (front, back) = (at(self.pos + h * base), at(self.pos - h * base));
        let (rz, lz) = (at(self.pos + right * track), at(self.pos - right * track));
        let slope = (front - back) / (2.0 * base);
        let k = (10.0 * dt).min(1.0);
        self.pitch += (slope.atan() - self.pitch) * k;
        self.roll += (((rz - lz) / (2.0 * track)).atan() - self.roll) * k;
        self.wheel_spin += self.speed / wheel * dt;
        // Chaque roue rejoint le sol, dans la limite de son débattement.
        let chassis = self.chassis();
        for (i, w) in self.kind.wheels().into_iter().enumerate() {
            let foot = chassis.transform_point3(Vec3::new(w[0], w[1], 0.0));
            let gap = (at(foot) - foot.z).clamp(-TRAVEL, TRAVEL);
            self.travel[i] += (gap - self.travel[i]) * (18.0 * dt).min(1.0);
        }
        let push = ((self.speed - self.last_speed) / dt.max(1e-3) / 1800.0).clamp(-1.0, 1.0);
        self.last_speed = self.speed;
        let drift = self.steer * (self.speed / TOP_SPEED).clamp(-1.0, 1.0);
        let goal = glam::Vec2::new(push * 0.045, -drift * 0.11);
        self.lean += (goal - self.lean) * (7.0 * dt).min(1.0);
        slope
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
    /// On sonde le nez, le milieu et l'arrière : la caisse est longue.
    pub fn collide(&mut self, before: Vec3, push_out: impl Fn(&mut Vec3, &mut Vec3), dt: f32) {
        let h = self.heading();
        let mut hull = self.pos;
        let mut vel = h * self.speed;
        for along in [0.0, self.kind.spec().base, -self.kind.spec().base] {
            let probe = hull + h * along + Vec3::Z * 24.0;
            let mut body = probe;
            push_out(&mut body, &mut vel);
            hull += (body - probe).truncate().extend(0.0);
        }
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

    /// Matrice monde de la caisse : le châssis, plus le jeu des suspensions.
    pub fn body(&self) -> glam::Mat4 {
        let up = glam::Mat4::from_translation(Vec3::Z * 20.0);
        let lean = glam::Quat::from_rotation_y(-self.lean.x) * glam::Quat::from_rotation_x(self.lean.y);
        self.chassis() * up * glam::Mat4::from_quat(lean) * up.inverse()
    }

    /// Matrice locale de la roue `i` (suspension, braquage, rotation).
    pub fn wheel_local(&self, i: usize) -> glam::Mat4 {
        let steer = if i < 2 { -self.steer * 0.45 } else { 0.0 };
        glam::Mat4::from_translation(Vec3::from(self.kind.wheels()[i]) + Vec3::Z * self.travel[i])
            * glam::Mat4::from_rotation_z(steer)
            * glam::Mat4::from_rotation_y(self.wheel_spin)
            * glam::Mat4::from_scale(Vec3::splat(self.kind.spec().wheel / WHEEL_RADIUS))
    }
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
    fn water_is_a_slow_ford() {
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
    }

    #[test]
    fn suspension_follows_the_ground_and_settles() {
        // Une bosse sous la roue avant gauche seulement.
        let bump = |x: f32, y: f32| if x > 30.0 && y > 20.0 { 5.0 } else { 0.0 };
        let mut v = Vehicle::new(Vec3::ZERO, 0.0);
        run(&mut v, Drive::default(), bump, 2.0);
        let z = |v: &Vehicle, i: usize| (v.chassis() * v.wheel_local(i)).w_axis.z;
        assert!(z(&v, 0) > z(&v, 1) + 2.0, "roue levée par la bosse");
        assert!((z(&v, 0) - 5.0 - WHEEL_RADIUS).abs() < 1.5, "roue posée : {}", z(&v, 0));
        assert!(v.body().abs_diff_eq(v.chassis(), 1e-2), "caisse au repos");
        // Le pick-up est plus solide et moins rapide.
        let p = Vehicle::land(1, Vec3::ZERO, 0.0);
        assert_eq!(p.kind, Kind::Pickup);
        assert!(p.health > v.health && p.kind.top_speed() < v.kind.top_speed());
    }
}
