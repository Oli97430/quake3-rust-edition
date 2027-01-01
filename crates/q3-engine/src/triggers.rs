//! Déclencheurs d'une arène : propulseurs, téléporteurs et zones de dégâts.
//!
//! Lus une seule fois dans la carte, et partagés par le jeu solo, le serveur
//! et la prédiction du client : les trois voient exactement les mêmes.

use q3_game::movement::PlayerMove;
use q3_game::{EntityKind, World};
use q3_math::{Aabb, Angles, Vec3};
use tracing::warn;

/// `trigger_push` : vitesse de départ calculée pour retomber sur la cible.
#[derive(Debug, Clone, Copy)]
pub struct Push {
    pub bounds: Aabb,
    pub center: Vec3,
    pub velocity: Vec3,
    pub target: Vec3,
}

/// `trigger_teleport` et sa destination.
#[derive(Debug, Clone, Copy)]
pub struct Teleport {
    pub bounds: Aabb,
    pub center: Vec3,
    pub to: Vec3,
    pub angles: Angles,
}

/// `trigger_hurt` : vide, lave, pièges.
#[derive(Debug, Clone, Copy)]
pub struct Hurt {
    pub bounds: Aabb,
    pub damage: i32,
    /// Secondes entre deux applications.
    pub interval: f32,
    /// Ni l'armure ni les bonus ne protègent.
    pub no_protection: bool,
    /// `q3_net::world_kill::*`.
    pub cause: u8,
}

#[derive(Debug, Clone, Default)]
pub struct MapTriggers {
    pub pushes: Vec<Push>,
    pub teleports: Vec<Teleport>,
    pub hurts: Vec<Hurt>,
}

/// Gabarit du joueur debout posé en `origin`.
pub fn player_hull(origin: Vec3) -> Aabb {
    Aabb::new(origin + Vec3::new(-15.0, -15.0, -24.0), origin + Vec3::new(15.0, 15.0, 32.0))
}

/// `AimAtTarget` de `g_trigger.c` : la montée dure `sqrt(2h/g)`, et la
/// distance horizontale est couverte pendant ce temps. `None` si la cible
/// n'est pas plus haute que le départ.
fn launch_velocity(from: Vec3, to: Vec3, gravity: f32) -> Option<Vec3> {
    let height = to.z - from.z;
    if height <= 0.0 {
        return None;
    }
    let time = (height / (0.5 * gravity)).sqrt();
    let flat = (to - from).truncate() / time;
    (time.is_finite() && time > 0.0).then(|| flat.extend(time * gravity))
}

impl MapTriggers {
    pub fn from_world(world: &World, gravity: f32) -> Self {
        let gravity = gravity.max(1.0);
        let mut out = Self::default();
        for ent in &world.entities {
            let bounds = ent.bounds;
            let center = (bounds.mins + bounds.maxs) * 0.5;
            let target = || {
                let dst = ent.target.as_deref().and_then(|t| world.find_by_targetname(t).next());
                if dst.is_none() {
                    warn!("déclencheur #{:?} : cible {:?} introuvable, ignoré", ent.id, ent.target);
                }
                dst
            };
            let number = |key: &str| ent.extra.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.parse::<i32>().ok());
            match ent.kind {
                EntityKind::TriggerPush => {
                    let Some(dst) = target() else { continue };
                    match launch_velocity(center, dst.origin, gravity) {
                        Some(velocity) => out.pushes.push(Push { bounds, center, velocity, target: dst.origin }),
                        None => warn!("trigger_push #{:?} : cible trop basse, ignoré", ent.id),
                    }
                }
                EntityKind::TriggerTeleport => {
                    let Some(dst) = target() else { continue };
                    out.teleports.push(Teleport { bounds, center, to: dst.origin, angles: dst.angles });
                }
                EntityKind::TriggerHurt => {
                    // Options Q3 : 4 = sans protection, 16 = lent.
                    let flags = number("spawnflags").unwrap_or(0);
                    let damage = number("dmg").unwrap_or(5).max(1);
                    let no_protection = flags & 4 != 0;
                    out.hurts.push(Hurt {
                        bounds,
                        damage,
                        interval: if flags & 16 != 0 { 1.0 } else { 0.1 },
                        no_protection,
                        cause: match (damage >= 100, no_protection) {
                            (true, _) => q3_net::world_kill::VOID,
                            (_, true) => q3_net::world_kill::LAVA,
                            _ => q3_net::world_kill::HURT,
                        },
                    });
                }
                _ => {}
            }
        }
        out
    }

    /// Propulse ou téléporte un joueur qui vient d'entrer dans un
    /// déclencheur en allant de `from` à sa position actuelle. Ne dépend que
    /// de ces deux points : le serveur et le client qui rejoue la même
    /// commande obtiennent le même résultat. Rend `true` s'il est emporté.
    pub fn carry(&self, player: &mut PlayerMove, from: Vec3) -> bool {
        let (before, now) = (player_hull(from), player_hull(player.origin));
        let entered = |b: Aabb| now.intersects(b) && !before.intersects(b);
        if let Some(t) = self.teleports.iter().find(|t| entered(t.bounds)) {
            player.origin = t.to;
            player.velocity = Vec3::ZERO;
            player.on_ground = false;
        } else if let Some(p) = self.pushes.iter().find(|p| entered(p.bounds)) {
            player.velocity = p.velocity;
            player.on_ground = false;
        } else {
            return false;
        }
        true
    }

    /// Zone de dégâts la plus violente touchée en `origin`.
    pub fn hurt_at(&self, origin: Vec3) -> Option<&Hurt> {
        let hull = player_hull(origin);
        self.hurts.iter().filter(|h| hull.intersects(h.bounds)).max_by_key(|h| h.damage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(center: Vec3) -> Aabb {
        Aabb::new(center - Vec3::splat(20.0), center + Vec3::splat(20.0))
    }

    /// La parabole d'un propulseur passe par sa cible, à son sommet.
    #[test]
    fn launch_reaches_its_target() {
        let (from, to, g) = (Vec3::ZERO, Vec3::new(300.0, -100.0, 400.0), 800.0);
        let v = launch_velocity(from, to, g).unwrap();
        let t = v.z / g;
        let at = from + v * t - Vec3::Z * 0.5 * g * t * t;
        assert!((at - to).length() < 0.5, "sommet en {at:?}");
        assert!(launch_velocity(to, from, g).is_none());
    }

    /// On est emporté en entrant, pas tant qu'on reste dedans.
    #[test]
    fn carries_only_on_entry() {
        let mut map = MapTriggers::default();
        map.pushes.push(Push { bounds: cube(Vec3::ZERO), center: Vec3::ZERO, velocity: Vec3::Z * 900.0, target: Vec3::Z });
        let far = Vec3::X * 200.0;
        map.teleports.push(Teleport { bounds: cube(far), center: far, to: Vec3::Y * 500.0, angles: Angles::ZERO });
        let mut p = PlayerMove::new(Vec3::ZERO);
        map.carry(&mut p, Vec3::X * -100.0);
        assert_eq!(p.velocity, Vec3::Z * 900.0);
        p.velocity = Vec3::ZERO;
        map.carry(&mut p, Vec3::ZERO);
        assert_eq!(p.velocity, Vec3::ZERO, "déjà dedans");
        p.origin = far;
        map.carry(&mut p, Vec3::X * 100.0);
        assert_eq!(p.origin, Vec3::Y * 500.0);
    }
}
