//! Obstacles solides d'une carte terrain : troncs, rochers et abris.
//!
//! [`SceneryColliders`] est la grille de recherche, commune au jeu local
//! et au serveur. [`Solids`] l'alimente côté serveur : le décor étant une
//! fonction pure du lieu, le serveur retrouve sans rien recevoir les
//! obstacles que chaque client affiche, autour de tous les joueurs.

use crate::scenery::{sector_key, Collider, Generator, Tier};
use glam::Vec3;
use std::sync::{mpsc, Arc, Mutex, MutexGuard};

/// Obstacles cylindriques du décor instancié, rangés dans une grille
/// pour ne tester que le voisinage d'un point.
#[derive(Default)]
pub struct SceneryColliders {
    cells: hashbrown::HashMap<(i32, i32), Vec<(u64, Collider)>>,
    /// Cellules touchées par chaque secteur de décor (pour le retirer).
    sectors: hashbrown::HashMap<u64, Vec<(i32, i32)>>,
}

impl SceneryColliders {
    /// Côté de cellule — supérieur au diamètre du plus gros obstacle.
    const CELL: f32 = 384.0;
    /// Rayon horizontal de la capsule joueur.
    const BODY_RADIUS: f32 = 15.0;

    /// Ajoute les obstacles du secteur de décor `key`.
    pub fn add_sector(&mut self, key: u64, colliders: &[Collider]) {
        self.remove_sector(key);
        let mut touched: Vec<(i32, i32)> = Vec::new();
        for c in colliders {
            let cell = ((c.x / Self::CELL).floor() as i32, (c.y / Self::CELL).floor() as i32);
            self.cells.entry(cell).or_default().push((key, *c));
            if touched.last() != Some(&cell) && !touched.contains(&cell) {
                touched.push(cell);
            }
        }
        if !touched.is_empty() {
            self.sectors.insert(key, touched);
        }
    }

    /// Retire les obstacles du secteur de décor `key`.
    pub fn remove_sector(&mut self, key: u64) {
        for cell in self.sectors.remove(&key).unwrap_or_default() {
            if let Some(list) = self.cells.get_mut(&cell) {
                list.retain(|(k, _)| *k != key);
                if list.is_empty() {
                    self.cells.remove(&cell);
                }
            }
        }
    }

    /// Un tronc ou un rocher coupe-t-il le segment `a → b` ? (Les deux
    /// extrémités sont des yeux : un obstacle plus bas ne gêne pas.)
    pub fn blocks(&self, a: Vec3, b: Vec3) -> bool {
        if self.cells.is_empty() {
            return false;
        }
        let ab = (b - a).truncate();
        let len2 = ab.length_squared().max(1e-3);
        let steps = (len2.sqrt() / (Self::CELL * 0.5)).ceil().max(1.0) as i32;
        let mut last = (i32::MAX, i32::MAX);
        for i in 0..=steps {
            let p = a + (b - a) * (i as f32 / steps as f32);
            let cell = ((p.x / Self::CELL).floor() as i32, (p.y / Self::CELL).floor() as i32);
            if cell == last {
                continue;
            }
            last = cell;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let Some(list) = self.cells.get(&(cell.0 + dx, cell.1 + dy)) else { continue };
                    for (_, c) in list {
                        let t = ((glam::Vec2::new(c.x, c.y) - a.truncate()).dot(ab) / len2).clamp(0.0, 1.0);
                        let q = a + (b - a) * t;
                        let (ox, oy) = (q.x - c.x, q.y - c.y);
                        if ox * ox + oy * oy < c.radius * c.radius && q.z < c.top {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Obstacle haut (≥ `min_top`) le plus proche de `at`, à `reach` au plus.
    pub fn nearest_tall(&self, at: Vec3, reach: f32, min_top: f32) -> Option<Collider> {
        let span = (reach / Self::CELL).ceil() as i32;
        let (cx, cy) = ((at.x / Self::CELL).floor() as i32, (at.y / Self::CELL).floor() as i32);
        let mut best: Option<(f32, Collider)> = None;
        for dy in -span..=span {
            for dx in -span..=span {
                let Some(list) = self.cells.get(&(cx + dx, cy + dy)) else { continue };
                for (_, c) in list {
                    let d = ((c.x - at.x).powi(2) + (c.y - at.y).powi(2)).sqrt();
                    if d <= reach && c.top >= min_top && best.map_or(true, |(b, _)| d < b) {
                        best = Some((d, *c));
                    }
                }
            }
        }
        best.map(|(_, c)| c)
    }

    /// Repousse horizontalement un corps hors des obstacles qu'il
    /// pénètre et annule sa vitesse vers l'obstacle (il glisse le long).
    pub fn push_out(&self, origin: &mut Vec3, velocity: &mut Vec3) {
        if self.cells.is_empty() {
            return;
        }
        let (cx, cy) = (
            (origin.x / Self::CELL).floor() as i32,
            (origin.y / Self::CELL).floor() as i32,
        );
        // Pieds du joueur (l'origine est 24u au-dessus du sol).
        let feet = origin.z - 24.0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let Some(list) = self.cells.get(&(cx + dx, cy + dy)) else { continue };
                for (_, c) in list {
                    if feet >= c.top {
                        continue; // au-dessus de l'obstacle
                    }
                    let (ox, oy) = (origin.x - c.x, origin.y - c.y);
                    let min = c.radius + Self::BODY_RADIUS;
                    let d2 = ox * ox + oy * oy;
                    if d2 >= min * min {
                        continue;
                    }
                    let d = d2.sqrt();
                    let (nx, ny) = if d > 1e-3 { (ox / d, oy / d) } else { (1.0, 0.0) };
                    origin.x = c.x + nx * min;
                    origin.y = c.y + ny * min;
                    let into = velocity.x * nx + velocity.y * ny;
                    if into < 0.0 {
                        velocity.x -= nx * into;
                        velocity.y -= ny * into;
                    }
                }
            }
        }
    }

    /// Premier obstacle touché en allant de `a` à `b` : (fraction du
    /// trajet, normale). Un départ à l'intérieur compte comme un contact.
    pub fn first_hit(&self, a: Vec3, b: Vec3) -> Option<(f32, Vec3)> {
        if self.cells.is_empty() {
            return None;
        }
        let ab = b - a;
        let d2 = ab.truncate().length_squared();
        let steps = (d2.sqrt() / (Self::CELL * 0.5)).ceil().max(1.0) as i32;
        let mut last = (i32::MAX, i32::MAX);
        let mut best: Option<(f32, Vec3)> = None;
        for i in 0..=steps {
            let p = a + ab * (i as f32 / steps as f32);
            let cell = ((p.x / Self::CELL).floor() as i32, (p.y / Self::CELL).floor() as i32);
            if cell == last {
                continue;
            }
            last = cell;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let Some(list) = self.cells.get(&(cell.0 + dx, cell.1 + dy)) else { continue };
                    for (_, c) in list {
                        if let Some(hit) = cylinder_hit(c, a, ab, d2) {
                            if best.map_or(true, |(t, _)| hit.0 < t) {
                                best = Some(hit);
                            }
                        }
                    }
                }
            }
        }
        best
    }
}

/// Contact du trajet `a + t·ab` (`t` dans `[0, 1]`) avec un cylindre
/// vertical, par le flanc ou par le dessus. `d2` = longueur horizontale².
fn cylinder_hit(c: &Collider, a: Vec3, ab: Vec3, d2: f32) -> Option<(f32, Vec3)> {
    let o = a.truncate() - glam::Vec2::new(c.x, c.y);
    let out = o.length_squared() - c.radius * c.radius;
    // Intervalle de `t` passé dans le disque.
    let (enter, leave) = if d2 < 1e-6 {
        if out > 0.0 {
            return None;
        }
        (0.0, 1.0)
    } else {
        let half_b = o.dot(ab.truncate());
        let disc = half_b * half_b - d2 * out;
        if disc < 0.0 {
            return None;
        }
        let root = disc.sqrt();
        (((-half_b - root) / d2).max(0.0), ((-half_b + root) / d2).min(1.0))
    };
    if enter > leave {
        return None;
    }
    if a.z + ab.z * enter < c.top {
        let side = o + ab.truncate() * enter;
        return Some((enter, side.extend(0.0).try_normalize().unwrap_or(Vec3::Z)));
    }
    if ab.z < 0.0 {
        let t = (c.top - a.z) / ab.z;
        if t <= leave {
            return Some((t, Vec3::Z));
        }
    }
    None
}

/// Clé du secteur d'obstacles réservé aux abris du match en zone.
pub const SHELTER_SECTOR: u64 = u64::MAX - 7;

type SectorId = (Tier, i32, i32);

/// Strates qui portent des obstacles (l'herbe n'en a pas).
const SOLID_TIERS: [Tier; 2] = [Tier::Shrub, Tier::Tree];

#[derive(Default)]
struct Loaded {
    grid: SceneryColliders,
    sectors: hashbrown::HashSet<SectorId>,
}

impl Loaded {
    fn insert(&mut self, id: SectorId, colliders: &[Collider]) {
        if self.sectors.insert(id) {
            self.grid.add_sector(sector_key(id.0, id.1, id.2), colliders);
        }
    }
}

/// Obstacles vus par le serveur. Un thread de fond prépare les secteurs
/// autour des joueurs ; un secteur demandé avant d'être prêt est produit
/// sur place, pour que le résultat ne dépende jamais du chargement.
#[derive(Default)]
pub struct Solids {
    generator: Option<Arc<Generator>>,
    loaded: Arc<Mutex<Loaded>>,
    /// Positions des joueurs. Fermer ce canal arrête le thread.
    wake: Option<Mutex<mpsc::Sender<Vec<[f32; 2]>>>>,
}

fn lock(m: &Mutex<Loaded>) -> MutexGuard<'_, Loaded> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Solids {
    /// Distance de préparation autour de chaque joueur.
    const REACH: f32 = 6_000.0;
    /// Plus grand débord d'un obstacle (rayon + corps) hors de son site.
    const MARGIN: f32 = 80.0;

    pub fn new(generator: Arc<Generator>) -> Self {
        let loaded = Arc::new(Mutex::new(Loaded::default()));
        let (tx, rx) = mpsc::channel::<Vec<[f32; 2]>>();
        let (shared, source) = (loaded.clone(), generator.clone());
        let worker = move || {
            while let Ok(mut players) = rx.recv() {
                loop {
                    while let Ok(newer) = rx.try_recv() {
                        players = newer;
                    }
                    // Le secteur manquant le plus proche d'un joueur.
                    let Some(id) = next_missing(&shared, &players) else { break };
                    let colliders = source.sector_colliders(id.0, id.1, id.2);
                    lock(&shared).insert(id, &colliders);
                }
            }
        };
        let wake = match std::thread::Builder::new().name("server-solids".into()).spawn(worker) {
            Ok(_) => Some(Mutex::new(tx)),
            Err(e) => {
                tracing::warn!("solids: thread impossible à lancer ({e}) — obstacles produits à la demande");
                None
            }
        };
        Self { generator: Some(generator), loaded, wake }
    }

    /// Signale où sont les joueurs (à appeler quelques fois par seconde).
    pub fn follow(&self, players: Vec<[f32; 2]>) {
        if let Some(tx) = self.wake.as_ref().filter(|_| !players.is_empty()) {
            let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send(players);
        }
    }

    /// Remplace les abris du match (liste vide : aucun).
    pub fn set_shelters(&self, colliders: &[Collider]) {
        lock(&self.loaded).grid.add_sector(SHELTER_SECTOR, colliders);
    }

    /// Repousse un corps hors des obstacles.
    pub fn push_out(&self, origin: &mut Vec3, velocity: &mut Vec3) {
        self.ready(*origin, *origin).grid.push_out(origin, velocity);
    }

    /// Premier obstacle entre `a` et `b` (cf. [`SceneryColliders::first_hit`]).
    pub fn first_hit(&self, a: Vec3, b: Vec3) -> Option<(f32, Vec3)> {
        self.ready(a, b).grid.first_hit(a, b)
    }

    /// Grille garantie complète le long du trajet `a → b`.
    fn ready(&self, a: Vec3, b: Vec3) -> MutexGuard<'_, Loaded> {
        let mut loaded = lock(&self.loaded);
        let Some(generator) = self.generator.as_ref() else { return loaded };
        for tier in SOLID_TIERS {
            let size = tier.sector_size();
            let cell = |v: f32| (v / size).floor() as i32;
            let steps = ((b - a).truncate().length() / (size * 0.25)).ceil() as i32;
            for i in 0..=steps {
                let p = a + (b - a) * (i as f32 / steps.max(1) as f32);
                // (Entre deux pas, le trajet s'écarte d'un huitième de secteur.)
                let m = if steps > 0 { Self::MARGIN + size * 0.125 } else { Self::MARGIN };
                for cy in cell(p.y - m)..=cell(p.y + m) {
                    for cx in cell(p.x - m)..=cell(p.x + m) {
                        if !loaded.sectors.contains(&(tier, cx, cy)) {
                            let colliders = generator.sector_colliders(tier, cx, cy);
                            loaded.insert((tier, cx, cy), &colliders);
                        }
                    }
                }
            }
        }
        loaded
    }
}

/// Retire les secteurs loin de tout joueur, et rend le plus proche de
/// ceux qui manquent (`None` : tout est prêt).
fn next_missing(shared: &Mutex<Loaded>, players: &[[f32; 2]]) -> Option<SectorId> {
    let near = |(t, cx, cy): SectorId| {
        let s = t.sector_size();
        let (x, y) = ((cx as f32 + 0.5) * s, (cy as f32 + 0.5) * s);
        players.iter().map(|p| ((p[0] - x).powi(2) + (p[1] - y).powi(2)).sqrt()).fold(f32::INFINITY, f32::min)
    };
    let mut loaded = lock(shared);
    let Loaded { grid, sectors } = &mut *loaded;
    sectors.retain(|&id| {
        let keep = near(id) < Solids::REACH * 2.0;
        if !keep {
            grid.remove_sector(sector_key(id.0, id.1, id.2));
        }
        keep
    });
    let mut best: Option<(f32, SectorId)> = None;
    for tier in SOLID_TIERS {
        let size = tier.sector_size();
        let cell = |v: f32| (v / size).floor() as i32;
        for p in players {
            for cy in cell(p[1] - Solids::REACH)..=cell(p[1] + Solids::REACH) {
                for cx in cell(p[0] - Solids::REACH)..=cell(p[0] + Solids::REACH) {
                    let id = (tier, cx, cy);
                    let d = near(id);
                    if d <= Solids::REACH && !sectors.contains(&id) && best.map_or(true, |(b, _)| d < b) {
                        best = Some((d, id));
                    }
                }
            }
        }
    }
    best.map(|(_, id)| id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn post() -> SceneryColliders {
        let mut g = SceneryColliders::default();
        g.add_sector(1, &[Collider { x: 100.0, y: 0.0, radius: 20.0, top: 50.0 }]);
        g
    }

    #[test]
    fn first_hit_finds_flank_top_and_misses() {
        let g = post();
        let (t, n) = g.first_hit(Vec3::ZERO, Vec3::new(1000.0, 0.0, 0.0)).unwrap();
        assert!((t - 0.08).abs() < 1e-4 && n.x < -0.99, "flanc : {t} {n:?}");
        // Par-dessus, à côté, trop court, derrière.
        assert!(g.first_hit(Vec3::Z * 60.0, Vec3::new(1000.0, 0.0, 60.0)).is_none());
        assert!(g.first_hit(Vec3::Y * 21.0, Vec3::new(1000.0, 21.0, 0.0)).is_none());
        assert!(g.first_hit(Vec3::ZERO, Vec3::new(79.0, 0.0, 0.0)).is_none());
        assert!(g.first_hit(Vec3::X * 121.0, Vec3::X * 500.0).is_none());
        // Chute verticale sur le sommet.
        let (t, n) = g.first_hit(Vec3::new(100.0, 0.0, 150.0), Vec3::new(100.0, 0.0, 0.0)).unwrap();
        assert!((t - 100.0 / 150.0).abs() < 1e-4 && n == Vec3::Z);
        // Plongeon qui passe le bord puis touche le dessus.
        let (_, n) = g.first_hit(Vec3::new(60.0, 0.0, 70.0), Vec3::new(140.0, 0.0, 30.0)).unwrap();
        assert_eq!(n, Vec3::Z);
    }

    /// Les obstacles du serveur sont exactement ceux du décor affiché,
    /// que le thread de fond ait eu le temps de passer ou non.
    #[test]
    fn server_solids_match_the_displayed_scenery() {
        let mut meta = q3_terrain::TerrainMeta::reunion_default();
        meta.width /= 8;
        meta.height /= 8;
        meta.units_per_sample *= 8.0;
        let land = Arc::new(q3_terrain::synth::synthesize(meta));
        let generator = Arc::new(Generator::new(land.clone()));
        let c = land.center();
        let size = Tier::Tree.sector_size();
        let (cx, cy, shown) = (0..64)
            .map(|k| ((c.x / size) as i32 + k % 8 - 4, (c.y / size) as i32 + k / 8 - 4))
            .map(|(x, y)| (x, y, generator.sector(Tier::Tree, x, y).colliders))
            .find(|(_, _, t)| t.len() > 20)
            .expect("un secteur boisé");
        let bare = generator.sector_colliders(Tier::Tree, cx, cy);
        assert_eq!(bare.len(), shown.len());
        let solids = Solids::new(generator);
        solids.follow(vec![[(cx as f32 + 0.5) * size, (cy as f32 + 0.5) * size]]);
        for t in &shown {
            let at = Vec3::new(t.x, t.y, t.top - 10.0);
            assert!(solids.first_hit(at - Vec3::X * 300.0, at).is_some(), "tronc traversé en {at:?}");
            let (mut body, mut v) = (at, Vec3::ZERO);
            solids.push_out(&mut body, &mut v);
            assert!((body - at).truncate().length() > t.radius * 0.5, "corps resté dans le tronc");
        }
    }
}
