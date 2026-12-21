//! Métadonnées d'un terrain — sérialisée en JSON à côté du `.r16`.

use serde::{Deserialize, Serialize};

use crate::poi::Poi;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainMeta {
    /// Nom court (utilisé en log + comme clé dans le menu).
    pub name: String,
    /// Largeur du heightmap en samples.
    pub width: usize,
    /// Hauteur du heightmap en samples.
    pub height: usize,
    /// Hauteur monde correspondant à `samples == 0`.
    pub z_min: f32,
    /// Hauteur monde correspondant à `samples == 65535`.
    pub z_max: f32,
    /// Coordonnée X monde du sample (0,0).  Convention : centre carte
    /// au monde (0,0), origine = `-(width/2) * units_per_sample`.
    pub origin_x: f32,
    /// Coordonnée Y monde du sample (0,0).
    pub origin_y: f32,
    /// Combien d'unités Q3 sépare deux samples consécutifs.  Pour la
    /// Réunion 1/10 avec 1 unité = 25 cm et SRTM 30 m → 30 m / 0.25 m
    /// / 10 = **12 unités/sample**.  Carte 25 200×18 000 = 2100×1500
    /// samples → 4.5 M tris non-LOD.
    pub units_per_sample: f32,
    /// Hauteur monde de l'océan (terrain hors-carte renvoie cette
    /// valeur). Typiquement 0 ou légèrement négative pour que les
    /// plages plongent visuellement dans la mer.
    pub ocean_z: f32,
    /// Hauteur monde du niveau d'eau (lagons, lacs, rivières) — au-
    /// dessus, terrain visible ; en dessous, biome aquatique.
    pub water_level: f32,
    /// POI géolocalisés sur la carte (capitale, volcan, plages...).
    pub pois: Vec<Poi>,
    /// Échelle du monde par rapport à la carte « 1/10 » d'origine :
    /// 1.0 = 1/10 (1 unité = 2,5 m réels), 10.0 = **échelle réelle**
    /// (1 unité = 25 cm). Utilisée par le générateur procédural, dont
    /// toutes les formes sont décrites au 1/10.
    #[serde(default = "default_world_scale")]
    pub world_scale: f32,
}

fn default_world_scale() -> f32 {
    1.0
}

/// Facteur de l'échelle réelle par rapport à la carte 1/10.
pub const REAL_SCALE: f32 = 10.0;

impl TerrainMeta {
    /// Constructeur de la carte canonique « Réunion à l'échelle réelle »,
    /// chargée par `\map br_reunion` (1 unité = 25 cm).
    ///
    /// L'île réelle tient dans ~70×60 km (lat -21.40..-20.87, lon
    /// 55.20..55.84) : avec la marge d'océan, la carte fait
    /// 288 000 × 264 000 unités (72 × 66 km) et le Piton des Neiges
    /// culmine à ~12 300 unités (3 071 m).
    ///
    /// À cette taille le relief n'est plus stocké mais **calculé** en
    /// tout point ([`crate::synth::Island`]) ; la grille ci-dessous
    /// (2400×2200 samples, un tous les 30 m) n'en est qu'une vue
    /// d'ensemble pour la mini-carte et les tirages aléatoires.
    pub fn reunion_default() -> Self {
        let units_per_sample = 12.0 * REAL_SCALE;
        let width = 2400;
        let height = 2200;
        let map_w = width as f32 * units_per_sample;
        let map_h = height as f32 * units_per_sample;
        Self {
            name: "br_reunion".into(),
            width,
            height,
            // Z : fond marin -150 (non mis à l'échelle), sommet 12 284.
            z_min: -200.0,
            z_max: 1240.0 * REAL_SCALE,
            origin_x: -map_w * 0.5,
            origin_y: -map_h * 0.5,
            units_per_sample,
            ocean_z: 0.0,
            water_level: 4.0, // niveau lagon, légèrement au-dessus de l'océan
            pois: crate::poi::reunion_pois(),
            world_scale: REAL_SCALE,
        }
    }
}
