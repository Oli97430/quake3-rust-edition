//! Navigation des bots — graphe généré à chaud depuis la collision + A*.
//!
//! Le Q3 original précalcule un fichier `.aas` avec `bspc`. Ici on
//! construit un graphe équivalent **au chargement de la map**, sans outil
//! externe, par *flood-fill* :
//!
//! 1. on part de graines (spawn points, items, sorties de téléporteur) ;
//! 2. depuis chaque nœud on tente un pas de [`NAV_STEP`] unités dans les
//!    8 directions en balayant le hull joueur dans le monde — exactement
//!    ce que ferait le `PlayerMove` (step-up de 18u, chute, saut) ;
//! 3. chaque pas réussi crée une arête **orientée** : marcher, tomber
//!    (aller simple), sauter. Les jump pads et téléporteurs sont ajoutés
//!    par l'engine via [`NavGraph::add_link`].
//!
//! Les nœuds restent sur une grille XY régulière, ce qui rend la
//! déduplication et la recherche du nœud le plus proche triviales.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use q3_collision::{CollisionWorld, Contents, TraceBox};
use q3_math::Vec3;
use smallvec::SmallVec;

/// Pas de la grille de navigation (unités de map).
pub const NAV_STEP: f32 = 48.0;
/// Plafond de nœuds par défaut — borne le temps de build et la mémoire
/// sur les très grandes maps custom.
pub const DEFAULT_MAX_NODES: usize = 24_000;

/// Marche franchissable sans sauter (identique au `PlayerMove`).
const STEP_HEIGHT: f32 = 18.0;
/// Hauteur atteignable par un saut (v=270, g=800 → apex ≈ 45u), avec
/// une marge : un rebord pile à l'apex est raté une fois sur deux.
const JUMP_HEIGHT: f32 = 40.0;
/// Un pas de grille est simulé en sous-pas, chacun avec son step-up,
/// comme le ferait le `PlayerMove` — indispensable pour les escaliers.
const WALK_SUBSTEPS: usize = 3;
/// Chute maximale acceptée pour une arête « tomber ».
const MAX_DROP: f32 = 200.0;
/// Pente praticable minimale (composante Z de la normale du sol).
const MIN_WALK_NORMAL_Z: f32 = 0.7;
/// Deux nœuds de la même colonne XY plus proches que ça en Z fusionnent.
const LAYER_MERGE_Z: f32 = 24.0;
/// Décollement du sol des positions stockées — évite qu'un balayage
/// partant pile au contact soit vu `start_solid`.
const GROUND_LIFT: f32 = 0.25;

const HULL_MINS: Vec3 = Vec3::new(-15.0, -15.0, -24.0);
const HULL_MAXS: Vec3 = Vec3::new(15.0, 15.0, 32.0);

/// Résultat d'un balayage du hull joueur.
#[derive(Debug, Clone, Copy)]
pub struct NavSweep {
    /// 1.0 = arrivé à destination sans contact.
    pub fraction: f32,
    pub end_pos: Vec3,
    /// Le départ était déjà dans du solide.
    pub start_solid: bool,
    /// Composante Z de la normale touchée (1.0 = sol plat).
    pub normal_z: f32,
}

/// Monde vu par le générateur de graphe. Découplé de `CollisionWorld`
/// pour les tests et pour que l'engine puisse y ajouter ses zones
/// mortelles (`trigger_hurt`).
pub trait NavWorld {
    /// Balaye le hull joueur (origine = centre Q3) de `start` à `end`.
    fn sweep(&self, start: Vec3, end: Vec3) -> NavSweep;
    /// `true` si se tenir en `pos` est mortel (lave, slime, void).
    fn is_hazard(&self, pos: Vec3) -> bool;
}

impl NavWorld for CollisionWorld {
    fn sweep(&self, start: Vec3, end: Vec3) -> NavSweep {
        let tr = self.trace_box(
            start,
            end,
            TraceBox::new(HULL_MINS, HULL_MAXS),
            Contents::MASK_PLAYERSOLID,
        );
        NavSweep {
            fraction: tr.fraction,
            end_pos: tr.end_pos,
            start_solid: tr.start_solid || tr.all_solid,
            normal_z: tr.plane_normal.z,
        }
    }

    fn is_hazard(&self, pos: Vec3) -> bool {
        // Test aux pieds : la lave affleure souvent sous l'origine.
        let feet = pos + Vec3::Z * (HULL_MINS.z + 1.0);
        self.point_contents(feet)
            .intersects(Contents::LAVA | Contents::SLIME)
    }
}

/// Nature d'une arête — détermine son coût et la façon de la franchir.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    Walk,
    /// Chute : aller simple.
    Drop,
    /// Montée nécessitant un saut.
    Jump,
    /// Jump pad / téléporteur (ajouté par l'engine).
    Link,
}

#[derive(Debug, Clone, Copy)]
struct NavEdge {
    to: u32,
    cost: f32,
    kind: EdgeKind,
}

/// Point d'un chemin calculé par [`NavGraph::find_route`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavPoint {
    pub pos: Vec3,
    /// `true` : ce point est plus haut qu'un step-up, il faut sauter
    /// pour l'atteindre depuis le point précédent.
    pub jump: bool,
}

/// Graphe de navigation d'une map.
#[derive(Debug, Default)]
pub struct NavGraph {
    nodes: Vec<Vec3>,
    edges: Vec<SmallVec<[NavEdge; 8]>>,
    /// Colonne XY de la grille → nœuds empilés (étages).
    columns: HashMap<(i32, i32), SmallVec<[u32; 2]>>,
    /// Liens spéciaux `(départ, arrivée, point d'entrée exact)`.
    links: Vec<(u32, u32, Vec3)>,
}

const DIRS: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

fn cell_of(p: Vec3) -> (i32, i32) {
    (
        (p.x / NAV_STEP).round() as i32,
        (p.y / NAV_STEP).round() as i32,
    )
}

fn horiz_dist(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    (dx * dx + dy * dy).sqrt()
}

impl NavGraph {
    /// Construit le graphe par flood-fill depuis `seeds`.
    pub fn build(world: &dyn NavWorld, seeds: &[Vec3], max_nodes: usize) -> Self {
        let mut g = Self::default();
        let mut queue: VecDeque<u32> = VecDeque::new();

        for &seed in seeds {
            let (cx, cy) = cell_of(seed);
            // La graine n'est pas sur la grille : on essaie les 9 points
            // de grille autour, le flood-fill fera le reste.
            for ox in -1..=1 {
                for oy in -1..=1 {
                    let x = (cx + ox) as f32 * NAV_STEP;
                    let y = (cy + oy) as f32 * NAV_STEP;
                    if let Some(p) = settle(world, x, y, seed.z) {
                        if let (idx, true) = g.add_node(p) {
                            queue.push_back(idx);
                        }
                    }
                }
            }
        }

        while let Some(idx) = queue.pop_front() {
            let p = g.nodes[idx as usize];
            for &(dx, dy) in &DIRS {
                let Some((land, kind)) = try_move(world, p, dx, dy) else {
                    continue;
                };
                let to = match g.find_in_column(cell_of(land), land.z) {
                    Some(existing) => existing,
                    None => {
                        if g.nodes.len() >= max_nodes {
                            continue;
                        }
                        let (new_idx, _) = g.add_node(land);
                        queue.push_back(new_idx);
                        new_idx
                    }
                };
                if to == idx {
                    continue;
                }
                let dist = (g.nodes[to as usize] - p).length();
                let cost = match kind {
                    EdgeKind::Walk => dist,
                    EdgeKind::Drop => dist * 1.2,
                    EdgeKind::Jump => dist * 2.0,
                    EdgeKind::Link => dist,
                };
                g.edges[idx as usize].push(NavEdge { to, cost, kind });
            }
        }
        g
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.iter().map(|e| e.len()).sum()
    }

    pub fn link_count(&self) -> usize {
        self.links.len()
    }

    /// Position d'un nœud (debug / tests).
    pub fn node_pos(&self, idx: u32) -> Option<Vec3> {
        self.nodes.get(idx as usize).copied()
    }

    /// Ajoute un lien orienté jump pad / téléporteur : entrer en `from`
    /// amène en `to`. `cost` ≈ temps de trajet × vitesse de course.
    /// Retourne `false` si une des extrémités n'est pas sur le graphe.
    pub fn add_link(&mut self, from: Vec3, to: Vec3, cost: f32) -> bool {
        let (Some(a), Some(b)) = (self.nearest(from), self.nearest(to)) else {
            return false;
        };
        if a == b {
            return false;
        }
        self.edges[a as usize].push(NavEdge {
            to: b,
            cost,
            kind: EdgeKind::Link,
        });
        let entry = Vec3::new(from.x, from.y, self.nodes[a as usize].z);
        self.links.push((a, b, entry));
        true
    }

    /// Nœud le plus proche de `pos` (le Z compte double : on préfère le
    /// bon étage à la bonne colonne).
    pub fn nearest(&self, pos: Vec3) -> Option<u32> {
        let (cx, cy) = cell_of(pos);
        for radius in [2i32, 6] {
            let mut best: Option<(f32, u32)> = None;
            for x in (cx - radius)..=(cx + radius) {
                for y in (cy - radius)..=(cy + radius) {
                    let Some(col) = self.columns.get(&(x, y)) else {
                        continue;
                    };
                    for &idx in col {
                        let n = self.nodes[idx as usize];
                        let score = horiz_dist(n, pos) + 2.0 * (n.z - pos.z).abs();
                        if best.map_or(true, |(s, _)| score < s) {
                            best = Some((score, idx));
                        }
                    }
                }
            }
            if let Some((_, idx)) = best {
                return Some(idx);
            }
        }
        None
    }

    /// Chemin de `from` à `to`, positions seules (cf. [`Self::find_route`]).
    pub fn find_path(&self, from: Vec3, to: Vec3) -> Option<Vec<Vec3>> {
        Some(self.find_route(from, to)?.into_iter().map(|p| p.pos).collect())
    }

    /// Chemin de `from` à `to` sous forme de points à suivre dans l'ordre
    /// (segments rectilignes fusionnés), chacun indiquant s'il faut
    /// SAUTER pour l'atteindre. `None` si l'une des extrémités est hors
    /// graphe ou si aucun chemin n'existe.
    pub fn find_route(&self, from: Vec3, to: Vec3) -> Option<Vec<NavPoint>> {
        let a = self.nearest(from)?;
        let b = self.nearest(to)?;
        let (ids, kinds) = self.astar(a, b)?;

        let mut pts: Vec<NavPoint> = Vec::with_capacity(ids.len() + 1);
        let last = ids.len() - 1;
        for i in 0..ids.len() {
            let pos = self.nodes[ids[i] as usize];
            // `kinds[i]` = arête qui ARRIVE en `ids[i]` (i ≥ 1).
            let keep = i == 0
                || i == last
                || kinds[i] != EdgeKind::Walk
                || kinds[i + 1] != EdgeKind::Walk
                || self.step_delta(ids[i - 1], ids[i]) != self.step_delta(ids[i], ids[i + 1]);
            if i > 0 && kinds[i] == EdgeKind::Link {
                // Point d'entrée exact du pad / téléporteur.
                if let Some(&(_, _, entry)) = self
                    .links
                    .iter()
                    .find(|l| l.0 == ids[i - 1] && l.1 == ids[i])
                {
                    pts.push(NavPoint { pos: entry, jump: false });
                }
            }
            if keep {
                pts.push(NavPoint { pos, jump: kinds[i] == EdgeKind::Jump });
            }
        }

        // Le bot est déjà engagé sur le premier segment : inutile de
        // revenir au nœud de départ.
        if pts.len() >= 2
            && kinds.get(1).copied() == Some(EdgeKind::Walk)
            && horiz_dist(from, pts[1].pos) <= horiz_dist(pts[0].pos, pts[1].pos)
        {
            pts.remove(0);
        }
        // Termine sur la cible exacte (item à ramasser) si elle est à
        // portée directe du dernier nœud.
        if let Some(end) = pts.last().map(|p| p.pos) {
            let d = horiz_dist(end, to);
            if d > 8.0 && d < NAV_STEP * 1.5 {
                pts.push(NavPoint { pos: Vec3::new(to.x, to.y, end.z), jump: false });
            }
        }
        Some(pts)
    }

    fn step_delta(&self, a: u32, b: u32) -> (i32, i32) {
        let ca = cell_of(self.nodes[a as usize]);
        let cb = cell_of(self.nodes[b as usize]);
        (cb.0 - ca.0, cb.1 - ca.1)
    }

    /// A* ; retourne les nœuds du chemin et, pour chacun, le type de
    /// l'arête entrante (`Walk` factice pour le premier).
    fn astar(&self, start: u32, goal: u32) -> Option<(Vec<u32>, Vec<EdgeKind>)> {
        #[derive(PartialEq)]
        struct Open(f32, u32);
        impl Eq for Open {}
        impl Ord for Open {
            fn cmp(&self, o: &Self) -> Ordering {
                // Min-heap sur f.
                o.0.total_cmp(&self.0)
            }
        }
        impl PartialOrd for Open {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }

        let n = self.nodes.len();
        let goal_pos = self.nodes[goal as usize];
        // Un téléporteur coûte moins que la distance à vol d'oiseau :
        // l'heuristique euclidienne n'est plus admissible → Dijkstra.
        let h_scale = if self.links.is_empty() { 1.0 } else { 0.0 };
        let h = |i: u32| (self.nodes[i as usize] - goal_pos).length() * h_scale;

        let mut g = vec![f32::INFINITY; n];
        let mut came: Vec<(u32, EdgeKind)> = vec![(u32::MAX, EdgeKind::Walk); n];
        let mut open = BinaryHeap::new();
        g[start as usize] = 0.0;
        open.push(Open(h(start), start));

        while let Some(Open(f, cur)) = open.pop() {
            if cur == goal {
                break;
            }
            let gc = g[cur as usize];
            if f > gc + h(cur) + 1e-3 {
                continue; // entrée périmée
            }
            for e in &self.edges[cur as usize] {
                let ng = gc + e.cost;
                if ng < g[e.to as usize] {
                    g[e.to as usize] = ng;
                    came[e.to as usize] = (cur, e.kind);
                    open.push(Open(ng + h(e.to), e.to));
                }
            }
        }

        if !g[goal as usize].is_finite() {
            return None;
        }
        let mut ids = vec![goal];
        let mut kinds = vec![came[goal as usize].1];
        let mut cur = goal;
        while cur != start {
            cur = came[cur as usize].0;
            ids.push(cur);
            kinds.push(came[cur as usize].1);
        }
        ids.reverse();
        kinds.reverse();
        // Sentinelle : « arête sortante » du dernier nœud.
        kinds.push(EdgeKind::Walk);
        Some((ids, kinds))
    }

    fn find_in_column(&self, cell: (i32, i32), z: f32) -> Option<u32> {
        self.columns.get(&cell)?.iter().copied().find(|&i| {
            (self.nodes[i as usize].z - z).abs() < LAYER_MERGE_Z
        })
    }

    /// Ajoute un nœud ou retourne l'existant. Le booléen vaut `true` si
    /// le nœud vient d'être créé.
    fn add_node(&mut self, p: Vec3) -> (u32, bool) {
        let cell = cell_of(p);
        if let Some(existing) = self.find_in_column(cell, p.z) {
            return (existing, false);
        }
        let idx = self.nodes.len() as u32;
        self.nodes.push(p);
        self.edges.push(SmallVec::new());
        self.columns.entry(cell).or_default().push(idx);
        (idx, true)
    }
}

/// Pose un point sur le sol sous `(x, y, z)`. Essaie plusieurs hauteurs
/// de départ : selon la map l'origine d'un spawn est au sol ou 24u
/// au-dessus.
fn settle(world: &dyn NavWorld, x: f32, y: f32, z: f32) -> Option<Vec3> {
    for lift in [STEP_HEIGHT, 48.0, 80.0] {
        let start = Vec3::new(x, y, z + lift);
        let s = world.sweep(start, start - Vec3::Z * (lift + 128.0));
        if s.start_solid {
            continue;
        }
        if s.fraction >= 1.0 || s.normal_z < MIN_WALK_NORMAL_Z {
            return None;
        }
        let p = Vec3::new(x, y, s.end_pos.z + GROUND_LIFT);
        return (!world.is_hazard(p)).then_some(p);
    }
    None
}

/// Tente un pas de grille depuis `p`. Retourne la position d'arrivée au
/// sol et le type de déplacement, ou `None` si c'est infranchissable.
fn try_move(world: &dyn NavWorld, p: Vec3, dx: i32, dy: i32) -> Option<(Vec3, EdgeKind)> {
    let delta = Vec3::new(dx as f32 * NAV_STEP, dy as f32 * NAV_STEP, 0.0);

    // --- Marche (avec step-up) ou chute, en sous-pas : un escalier
    // (plusieurs marches de ≤ 18u dans un même pas de grille) est une
    // MARCHE, pas un saut.
    match walk_substeps(world, p, delta) {
        WalkResult::Reached(land, kind) => return Some((land, kind)),
        // Vide ou zone mortelle : on ne tente PAS de saut par-dessus.
        WalkResult::Deadly => return None,
        WalkResult::Blocked => {}
    }

    // --- Saut : même test, mais depuis la hauteur d'un saut.
    let up = world.sweep(p, p + Vec3::Z * JUMP_HEIGHT);
    if up.start_solid {
        return None;
    }
    let top = up.end_pos;
    if top.z - p.z <= STEP_HEIGHT + 1.0 {
        return None; // plafond bas
    }
    let fwd = world.sweep(top, top + delta);
    if fwd.fraction < 0.999 || fwd.start_solid {
        return None;
    }
    let from = top + delta;
    let down = world.sweep(from, from - Vec3::Z * (top.z - p.z));
    if down.start_solid || down.fraction >= 1.0 || down.normal_z < MIN_WALK_NORMAL_Z {
        return None;
    }
    let land = Vec3::new(from.x, from.y, down.end_pos.z + GROUND_LIFT);
    if land.z - p.z <= STEP_HEIGHT * 0.5 || world.is_hazard(land) {
        return None;
    }
    Some((land, EdgeKind::Jump))
}

enum WalkResult {
    Reached(Vec3, EdgeKind),
    /// Obstacle : un saut peut encore passer.
    Blocked,
    /// Vide / danger : infranchissable.
    Deadly,
}

/// Simule la marche de `p` à `p + delta` en [`WALK_SUBSTEPS`] sous-pas.
fn walk_substeps(world: &dyn NavWorld, p: Vec3, delta: Vec3) -> WalkResult {
    let sub = delta / WALK_SUBSTEPS as f32;
    let mut cur = p;
    let mut dropped = false;
    for i in 1..=WALK_SUBSTEPS {
        let up = world.sweep(cur, cur + Vec3::Z * STEP_HEIGHT);
        if up.start_solid {
            return WalkResult::Blocked;
        }
        let top = up.end_pos;
        // XY recalculé depuis `p` : pas de dérive, on reste sur la grille.
        let target = p + sub * i as f32;
        let from = Vec3::new(target.x, target.y, top.z);
        let fwd = world.sweep(top, from);
        if fwd.fraction < 0.999 || fwd.start_solid {
            return WalkResult::Blocked;
        }
        let down = world.sweep(from, from - Vec3::Z * (top.z - cur.z + MAX_DROP));
        if down.start_solid {
            return WalkResult::Blocked;
        }
        if down.fraction >= 1.0 {
            return WalkResult::Deadly;
        }
        if down.normal_z < MIN_WALK_NORMAL_Z {
            return WalkResult::Blocked;
        }
        let land = Vec3::new(from.x, from.y, down.end_pos.z + GROUND_LIFT);
        if land.z - cur.z < -(STEP_HEIGHT + 0.5) {
            dropped = true;
        }
        cur = land;
    }
    if world.is_hazard(cur) || cur.z - p.z < -MAX_DROP {
        return WalkResult::Deadly;
    }
    let kind = if dropped { EdgeKind::Drop } else { EdgeKind::Walk };
    WalkResult::Reached(cur, kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Monde de test : champ de hauteur. `height(x, y)` = altitude du
    /// sol, `None` = vide sans fond. Le hull est assimilé à un point
    /// (largeur ignorée), origine 24u au-dessus du sol.
    struct HeightWorld<F: Fn(f32, f32) -> Option<f32>> {
        height: F,
        hazard_below_z: f32,
    }

    impl<F: Fn(f32, f32) -> Option<f32>> HeightWorld<F> {
        fn floor(&self, x: f32, y: f32) -> f32 {
            (self.height)(x, y).map_or(f32::NEG_INFINITY, |h| h + 24.0)
        }
    }

    impl<F: Fn(f32, f32) -> Option<f32>> NavWorld for HeightWorld<F> {
        fn sweep(&self, start: Vec3, end: Vec3) -> NavSweep {
            let free = |end_pos| NavSweep {
                fraction: 1.0,
                end_pos,
                start_solid: false,
                normal_z: 1.0,
            };
            if start.z < self.floor(start.x, start.y) - 0.01 {
                return NavSweep {
                    fraction: 0.0,
                    end_pos: start,
                    start_solid: true,
                    normal_z: 1.0,
                };
            }
            let d = end - start;
            if d.x == 0.0 && d.y == 0.0 {
                let floor = self.floor(start.x, start.y);
                if end.z >= floor {
                    return free(end);
                }
                let fraction = (start.z - floor) / (start.z - end.z);
                return NavSweep {
                    fraction,
                    end_pos: Vec3::new(start.x, start.y, floor),
                    start_solid: false,
                    normal_z: 1.0,
                };
            }
            // Déplacement horizontal : échantillonnage tous les 4u.
            let steps = (d.length() / 4.0).ceil() as i32;
            for i in 1..=steps {
                let t = i as f32 / steps as f32;
                let p = start + d * t;
                if p.z < self.floor(p.x, p.y) - 0.01 {
                    let t_prev = (i - 1) as f32 / steps as f32;
                    return NavSweep {
                        fraction: t_prev,
                        end_pos: start + d * t_prev,
                        start_solid: false,
                        normal_z: 0.0,
                    };
                }
            }
            free(end)
        }

        fn is_hazard(&self, pos: Vec3) -> bool {
            pos.z < self.hazard_below_z
        }
    }

    fn world<F: Fn(f32, f32) -> Option<f32>>(height: F) -> HeightWorld<F> {
        HeightWorld {
            height,
            hazard_below_z: f32::NEG_INFINITY,
        }
    }

    /// Salle carrée de 960u de côté, bordée par le vide.
    fn in_room(x: f32, y: f32) -> bool {
        x.abs() <= 480.0 && y.abs() <= 480.0
    }

    #[test]
    fn flat_room_is_fully_covered() {
        let w = world(|x, y| in_room(x, y).then_some(0.0));
        let g = NavGraph::build(&w, &[Vec3::new(0.0, 0.0, 24.0)], DEFAULT_MAX_NODES);
        // Grille 21×21 (de -480 à +480 par pas de 48).
        assert_eq!(g.node_count(), 21 * 21);
        let path = g
            .find_path(Vec3::new(-400.0, -400.0, 24.0), Vec3::new(400.0, 400.0, 24.0))
            .expect("chemin");
        // Diagonale pure → segments fusionnés.
        assert!(path.len() <= 4, "chemin non simplifié : {path:?}");
        assert!(horiz_dist(*path.last().unwrap(), Vec3::new(400.0, 400.0, 0.0)) < 1.0);
    }

    #[test]
    fn path_goes_around_a_wall() {
        // Mur haut sur x∈[-24,24], ouvert seulement pour y > 300.
        let w = world(|x, y| {
            if !in_room(x, y) {
                None
            } else if x.abs() <= 24.0 && y <= 300.0 {
                Some(500.0)
            } else {
                Some(0.0)
            }
        });
        let g = NavGraph::build(&w, &[Vec3::new(-300.0, 0.0, 24.0)], DEFAULT_MAX_NODES);
        let from = Vec3::new(-300.0, -300.0, 24.0);
        let to = Vec3::new(300.0, -300.0, 24.0);
        let path = g.find_path(from, to).expect("chemin");
        // Le chemin doit passer par l'ouverture (y > 300), donc être bien
        // plus long que la ligne droite, et ne jamais traverser le mur.
        assert!(path.iter().any(|p| p.y > 300.0), "{path:?}");
        assert!(path.iter().all(|p| p.z < 100.0), "{path:?}");
    }

    #[test]
    fn void_is_never_entered() {
        let w = world(|x, y| in_room(x, y).then_some(0.0));
        let g = NavGraph::build(&w, &[Vec3::new(0.0, 0.0, 24.0)], DEFAULT_MAX_NODES);
        for i in 0..g.node_count() as u32 {
            let p = g.node_pos(i).unwrap();
            assert!(in_room(p.x, p.y), "nœud dans le vide : {p:?}");
        }
    }

    #[test]
    fn ledge_is_jump_up_and_drop_down() {
        // Plateforme à +40u pour x > 100 : trop haute pour un step,
        // atteignable en sautant.
        let w = world(|x, y| {
            in_room(x, y).then_some(if x > 100.0 { 40.0 } else { 0.0 })
        });
        let g = NavGraph::build(&w, &[Vec3::new(0.0, 0.0, 24.0)], DEFAULT_MAX_NODES);
        let low = Vec3::new(-200.0, 0.0, 24.0);
        let high = Vec3::new(300.0, 0.0, 64.0);
        let up = g.find_path(low, high).expect("montée");
        assert!(up.last().unwrap().z > 50.0);
        // Exactement un point du chemin demande un saut : le rebord.
        let route = g.find_route(low, high).expect("montée");
        assert_eq!(route.iter().filter(|p| p.jump).count(), 1);
        let down = g.find_path(high, low).expect("descente");
        assert!(down.last().unwrap().z < 30.0);

        let kinds: Vec<EdgeKind> = g.edges.iter().flatten().map(|e| e.kind).collect();
        assert!(kinds.contains(&EdgeKind::Jump));
        assert!(kinds.contains(&EdgeKind::Drop));
    }

    #[test]
    fn stairs_are_walked_not_jumped() {
        // Escalier raide vers +x : marches de 16u de haut tous les 16u
        // (48u de dénivelé par pas de grille, bien plus qu'un step-up).
        let w = world(|x, y| {
            in_room(x, y).then_some(if x > 0.0 { (x / 16.0).floor() * 16.0 } else { 0.0 })
        });
        let g = NavGraph::build(&w, &[Vec3::new(-200.0, 0.0, 24.0)], DEFAULT_MAX_NODES);
        let top = Vec3::new(400.0, 0.0, 424.0);
        assert!(g.find_path(Vec3::new(-200.0, 0.0, 24.0), top).is_some());
        assert!(
            g.edges.iter().flatten().all(|e| e.kind != EdgeKind::Jump),
            "un escalier ne doit générer aucune arête de saut"
        );
    }

    #[test]
    fn tall_cliff_is_one_way() {
        // Falaise de 120u : on peut tomber, pas remonter.
        let w = world(|x, y| {
            in_room(x, y).then_some(if x > 100.0 { 120.0 } else { 0.0 })
        });
        let g = NavGraph::build(&w, &[Vec3::new(300.0, 0.0, 144.0)], DEFAULT_MAX_NODES);
        let low = Vec3::new(-200.0, 0.0, 24.0);
        let high = Vec3::new(300.0, 0.0, 144.0);
        assert!(g.find_path(high, low).is_some());
        assert!(g.find_path(low, high).is_none());
    }

    #[test]
    fn link_makes_cliff_climbable() {
        let w = world(|x, y| {
            in_room(x, y).then_some(if x > 100.0 { 120.0 } else { 0.0 })
        });
        let mut g = NavGraph::build(&w, &[Vec3::new(300.0, 0.0, 144.0)], DEFAULT_MAX_NODES);
        let pad = Vec3::new(-10.0, 5.0, 24.0);
        let target = Vec3::new(300.0, 0.0, 144.0);
        assert!(g.add_link(pad, target, 300.0));
        let path = g
            .find_path(Vec3::new(-300.0, 0.0, 24.0), target)
            .expect("chemin via pad");
        // Le point d'entrée exact du pad figure dans le chemin.
        assert!(path.iter().any(|p| horiz_dist(*p, pad) < 0.5), "{path:?}");
    }

    #[test]
    fn hazard_floor_is_excluded() {
        // Fosse de lave à -64u pour x > 100.
        let mut w = world(|x, y| {
            in_room(x, y).then_some(if x > 100.0 { -64.0 } else { 0.0 })
        });
        w.hazard_below_z = 0.0;
        let g = NavGraph::build(&w, &[Vec3::new(0.0, 0.0, 24.0)], DEFAULT_MAX_NODES);
        for i in 0..g.node_count() as u32 {
            assert!(g.node_pos(i).unwrap().x <= 100.0);
        }
    }

    #[test]
    fn max_nodes_is_respected() {
        let w = world(|x, y| in_room(x, y).then_some(0.0));
        let g = NavGraph::build(&w, &[Vec3::new(0.0, 0.0, 24.0)], 50);
        assert!(g.node_count() <= 50);
    }
}
