//! Terrain large-échelle hors-BSP — pensé pour les cartes BR (jusqu'à
//! ±32k unités sur chaque axe) où le format BSP v46 sature.
//!
//! # Carte cible : Île de la Réunion 1/10
//!
//! La carte de référence de ce module est l'Île de la Réunion à
//! l'échelle horizontale 1/10 (vraie île 63×45 km → carte 25.2×18 km
//! en unités où 1 unité = 25 cm).  Le format est néanmoins générique :
//! n'importe quelle heightmap rectangulaire peut être chargée.
//!
//! # Pipeline d'authoring (cf. `tools/dem_to_terrain.py`)
//!
//! ```text
//!   SRTM .tif (30 m, gratuit USGS)
//!     ↓ rasterio + numpy
//!   décimation 1/10 + clamp + smoothing
//!     ↓
//!   heightmap PNG 16-bit grayscale  ──→  reunion.r16
//!     +
//!   classification biome (altitude + pente + biomap CC0)
//!     ↓
//!   splatmap RGBA 4-canaux            ──→  reunion.splat.png
//!     +
//!   metadata (JSON)                   ──→  reunion.terrain.json
//! ```
//!
//! Les 3 fichiers sont les inputs de [`Terrain::load_from_files`].
//!
//! # Format runtime
//!
//! * **Heightmap** : `.r16` raw 16-bit big-endian, `width × height` u16,
//!   où `0 = z_min`, `65535 = z_max` (interpolation linéaire).
//! * **Splatmap** : PNG RGBA — chaque canal pondère un material du jeu
//!   (R = roche basaltique, G = sable noir, B = végétation, A = urbain).
//! * **Metadata** : JSON décrivant la projection (m/unit), z_min/z_max,
//!   POI de la carte, et la table de matériaux.
//!
//! Le terrain est dessiné en **patches LOD** (quadtree adaptatif) pour
//! qu'on n'envoie pas 4.5 M tris d'un coup au GPU.  La collision passe
//! par un **trace heightfield** dédié (pas de BSP), implémenté dans le
//! module [`collision`].
//!
//! # État actuel (v0.9.5)
//!
//! **Scaffold + I/O.**  Les loaders heightmap/splatmap/metadata sont
//! fonctionnels et testés.  La génération de mesh tuilés et le LOD
//! dynamique restent à faire — c'est volontairement isolé dans un crate
//! à part pour ne pas pourrir `q3-engine` tant que le pipeline n'est
//! pas mature.

#![forbid(unsafe_code)]

pub mod br;
pub mod collision;
pub mod mesh;
pub mod metadata;
pub mod poi;
pub mod clipmap;
pub mod synth;
pub mod town;

use std::io::Read;
use std::path::Path;

use q3_math::Vec3;
use thiserror::Error;
use tracing::info;

pub use metadata::TerrainMeta;
pub use poi::{Poi, PoiKind};

#[derive(Debug, Error)]
pub enum TerrainError {
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("metadata JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("dimensions inconsistantes : heightmap {hm} vs metadata {meta}")]
    DimMismatch { hm: usize, meta: usize },
    #[error("heightmap vide")]
    Empty,
    #[error("dimensions terrain invalides : {w}×{h} (max {max})")]
    BadDimensions { w: usize, h: usize, max: usize },
    #[error("format inattendu : {0}")]
    Format(String),
}

/// Dimension maximale d'un côté de heightmap acceptée depuis un JSON de
/// métadonnées (anti allocation-bomb).  16384² samples = 512 Mo de r16,
/// déjà énorme ; au-delà on refuse plutôt que de risquer un overflow
/// arithmétique ou une allocation démesurée sur un fichier forgé.
const MAX_TERRAIN_DIM: usize = 16_384;

/// Terrain heightfield large-échelle.  Une seule instance représente
/// toute la carte (jusqu'à ±32768 unités), le LOD côté renderer
/// découpe en patches.
pub struct Terrain {
    /// Largeur en samples.
    pub width: usize,
    /// Hauteur en samples.
    pub height: usize,
    /// Heightmap brute, 16-bit normalisée — `samples[y * width + x]`.
    pub samples: Vec<u16>,
    /// Splatmap RGBA — 4 canaux par sample (roche/sable/végétation/urbain).
    pub splat: Vec<[u8; 4]>,
    /// Métadonnées (échelle, biomes, POI).
    pub meta: TerrainMeta,
    /// Ombre portée du décor, par sample (0 = plein soleil, 255 = ombre
    /// dense). Vide = aucune ombre. Cuite dans les sommets du terrain :
    /// coût nul au rendu.
    pub shade: Vec<u8>,
    /// Tracé peint sur le sol, par sample : `> 0` = route (127 = axe de
    /// la chaussée), `< 0` = rivière (-127 = milieu du lit). Vide = rien.
    pub feature: Vec<i8>,
    /// Relief procédural exact, quand la carte en a un : les requêtes
    /// ([`Terrain::height_at`], normales, biomes, tracés) le consultent
    /// alors directement, et la grille ne sert plus que de vue d'ensemble.
    pub source: Option<std::sync::Arc<synth::Island>>,
}

impl Terrain {
    /// Bâtiment dont l'emprise, élargie de `margin`, couvre `(x, y)`.
    pub fn building_over(&self, x: f32, y: f32, margin: f32) -> Option<town::Lot> {
        let island = self.source.as_ref()?;
        island.towns().over(x, y, margin, &|x, y| island.natural(x, y, 0.0), island.sea_level())
    }

    /// Charge un terrain depuis le triple `.r16 + .splat.png + .json`
    /// produit par `tools/dem_to_terrain.py`.
    ///
    /// `base` désigne le préfixe sans extension : pour
    /// `data/maps/reunion.r16` + `reunion.splat.png` + `reunion.terrain.json`,
    /// passer `base = "data/maps/reunion"`.
    pub fn load_from_files(base: impl AsRef<Path>) -> Result<Self, TerrainError> {
        let base = base.as_ref();
        let r16_path = base.with_extension("r16");
        let splat_path = base.with_file_name(format!(
            "{}.splat.png",
            base.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("terrain")
        ));
        let meta_path = base.with_file_name(format!(
            "{}.terrain.json",
            base.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("terrain")
        ));

        let meta_bytes = std::fs::read(&meta_path)?;
        let meta: TerrainMeta = serde_json::from_slice(&meta_bytes)?;
        info!(
            "terrain: load '{}' ({}×{}, z=[{:.0},{:.0}])",
            meta.name, meta.width, meta.height, meta.z_min, meta.z_max
        );

        // **Bornes sur JSON hostile** (v0.10.3) — width/height viennent
        // d'un fichier de métadonnées non fiable ; sans borne, `width *
        // height * 2` peut déborder (usize) et `Vec::with_capacity` réclamer
        // une allocation démesurée.  On rejette d'abord les dimensions
        // absurdes puis on calcule en arithmétique checked.
        if meta.width == 0
            || meta.height == 0
            || meta.width > MAX_TERRAIN_DIM
            || meta.height > MAX_TERRAIN_DIM
        {
            return Err(TerrainError::BadDimensions {
                w: meta.width,
                h: meta.height,
                max: MAX_TERRAIN_DIM,
            });
        }
        // `units_per_sample` est un diviseur dans height_at / normal_at :
        // 0 (ou non-fini) produirait des NaN propagés dans la collision.
        // Le JSON n'est pas fiable → on rejette.
        if !(meta.units_per_sample.is_finite() && meta.units_per_sample > 0.0) {
            return Err(TerrainError::Format(format!(
                "units_per_sample invalide ({})",
                meta.units_per_sample
            )));
        }
        let sample_count = meta.width * meta.height; // ≤ 16384² sans overflow
        let expected_bytes = sample_count * 2;

        let r16_bytes = std::fs::read(&r16_path)?;
        if r16_bytes.len() != expected_bytes {
            return Err(TerrainError::DimMismatch {
                hm: r16_bytes.len() / 2,
                meta: sample_count,
            });
        }
        // Big-endian u16 pour matcher la convention `.r16` standard
        // (Unity / UE / WorldMachine la produisent en BE par défaut).
        let mut samples = Vec::with_capacity(meta.width * meta.height);
        let mut cur = std::io::Cursor::new(&r16_bytes);
        for _ in 0..(meta.width * meta.height) {
            let mut buf = [0u8; 2];
            cur.read_exact(&mut buf)?;
            samples.push(u16::from_be_bytes(buf));
        }

        // Splatmap : si absent, fallback "tout roche" (canal R = 255).
        let splat = if splat_path.exists() {
            load_splatmap_rgba(&splat_path, meta.width, meta.height)?
        } else {
            info!("terrain: splatmap absente, fallback all-rock");
            vec![[255, 0, 0, 0]; meta.width * meta.height]
        };

        if samples.is_empty() {
            return Err(TerrainError::Empty);
        }

        Ok(Self {
            width: meta.width,
            height: meta.height,
            samples,
            splat,
            meta,
            shade: Vec::new(),
            feature: Vec::new(),
            source: None,
        })
    }

    /// Hauteur monde au point `(x, y)` en unités Q3.  Hors carte → océan
    /// (z = 0). Interpolation bilinéaire entre les 4 samples voisins.
    pub fn height_at(&self, x: f32, y: f32) -> f32 {
        if let Some(src) = &self.source {
            return src.height(x, y);
        }
        let gx = (x - self.meta.origin_x) / self.meta.units_per_sample;
        let gy = (y - self.meta.origin_y) / self.meta.units_per_sample;
        if gx < 0.0
            || gy < 0.0
            || gx >= (self.width - 1) as f32
            || gy >= (self.height - 1) as f32
        {
            return self.meta.ocean_z;
        }
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;
        let h00 = self.sample_z(x0, y0);
        let h10 = self.sample_z(x1, y0);
        let h01 = self.sample_z(x0, y1);
        let h11 = self.sample_z(x1, y1);
        let hx0 = h00 * (1.0 - fx) + h10 * fx;
        let hx1 = h01 * (1.0 - fx) + h11 * fx;
        hx0 * (1.0 - fy) + hx1 * fy
    }

    /// Retourne la hauteur monde Z d'un sample heightmap discret.
    pub fn sample_z(&self, x: usize, y: usize) -> f32 {
        let s = self.samples[y * self.width + x] as f32 / 65535.0;
        self.meta.z_min + s * (self.meta.z_max - self.meta.z_min)
    }

    /// Retourne le poids du biome `channel` (0=roche, 1=sable, 2=végé,
    /// 3=urbain) au point monde `(x, y)`. Pour le rendu material splat.
    pub fn biome_weight(&self, x: f32, y: f32, channel: usize) -> f32 {
        if channel >= 4 {
            return 0.0;
        }
        if let Some(src) = &self.source {
            return src.ground(x, y).splat[channel] as f32 / 255.0;
        }
        let gx = ((x - self.meta.origin_x) / self.meta.units_per_sample).max(0.0);
        let gy = ((y - self.meta.origin_y) / self.meta.units_per_sample).max(0.0);
        let xi = (gx as usize).min(self.width - 1);
        let yi = (gy as usize).min(self.height - 1);
        self.splat[yi * self.width + xi][channel] as f32 / 255.0
    }

    /// Tracé au sol en `(x, y)` : `> 0` route, `< 0` rivière, dans
    /// `[-1, 1]` (sample le plus proche ; 0 hors carte ou sans tracé).
    pub fn feature_at(&self, x: f32, y: f32) -> f32 {
        if let Some(src) = &self.source {
            return src.ground(x, y).feature as f32 / 127.0;
        }
        if self.feature.is_empty() {
            return 0.0;
        }
        let gx = ((x - self.meta.origin_x) / self.meta.units_per_sample).round();
        let gy = ((y - self.meta.origin_y) / self.meta.units_per_sample).round();
        if gx < 0.0 || gy < 0.0 || gx >= self.width as f32 || gy >= self.height as f32 {
            return 0.0;
        }
        self.feature[gy as usize * self.width + gx as usize] as f32 / 127.0
    }

    /// Pas d'échantillonnage du relief pour les différences finies et
    /// les lancers de rayon : celui de la grille, ou 12u quand le
    /// relief est procédural (la grille est alors bien plus grossière).
    pub fn probe_step(&self) -> f32 {
        if self.source.is_some() {
            12.0
        } else {
            self.meta.units_per_sample
        }
    }

    /// Renvoie tous les POI de la carte.
    pub fn pois(&self) -> &[Poi] {
        &self.meta.pois
    }

    /// Centre monde du terrain (utile pour positionner la caméra ou
    /// le ring shrink BR).
    pub fn center(&self) -> Vec3 {
        Vec3::new(
            self.meta.origin_x + (self.width as f32 * self.meta.units_per_sample) * 0.5,
            self.meta.origin_y + (self.height as f32 * self.meta.units_per_sample) * 0.5,
            (self.meta.z_min + self.meta.z_max) * 0.5,
        )
    }

    /// Étendue carrée recommandée pour le ring BR initial — basée sur
    /// la diagonale de la carte (l'océan plein autour assure que ring
    /// = carte au début, puis se contracte vers le centre).
    pub fn br_initial_radius(&self) -> f32 {
        let w = self.width as f32 * self.meta.units_per_sample;
        let h = self.height as f32 * self.meta.units_per_sample;
        ((w * w + h * h).sqrt()) * 0.5
    }
}

fn load_splatmap_rgba(
    _path: &Path,
    width: usize,
    height: usize,
) -> Result<Vec<[u8; 4]>, TerrainError> {
    // PNG decode désactivé pour l'instant — on garde l'API pour qu'un
    // futur commit branche la crate `image` (déjà workspace-dep) sans
    // toucher au reste.  Fallback déterministe : tout en roche.
    Ok(vec![[255, 0, 0, 0]; width * height])
}

#[cfg(test)]
mod tests {
    use super::*;
    use poi::PoiKind;

    fn synthetic_terrain() -> Terrain {
        let w = 4;
        let h = 4;
        let samples: Vec<u16> = (0..(w * h) as u16).map(|i| i * 4096).collect();
        let splat = vec![[200, 50, 0, 0]; w * h];
        let meta = TerrainMeta {
            name: "test".into(),
            world_scale: 1.0,
            width: w,
            height: h,
            z_min: 0.0,
            z_max: 1000.0,
            origin_x: 0.0,
            origin_y: 0.0,
            units_per_sample: 100.0,
            ocean_z: -50.0,
            pois: vec![Poi {
                name: "Piton".into(),
                kind: PoiKind::Volcano,
                x: 200.0,
                y: 200.0,
                radius: 80.0,
                tier: 4,
            }],
            water_level: 0.0,
        };
        Terrain {
            width: w,
            height: h,
            samples,
            splat,
            meta,
            shade: Vec::new(),
            feature: Vec::new(),
            source: None,
        }
    }

    #[test]
    fn height_in_bounds_interpolates() {
        let t = synthetic_terrain();
        // Au sample (0,0) → s=0 → z=z_min=0
        assert!((t.height_at(0.0, 0.0) - 0.0).abs() < 1e-2);
    }

    #[test]
    fn height_out_of_bounds_returns_ocean() {
        let t = synthetic_terrain();
        assert_eq!(t.height_at(-1000.0, 0.0), t.meta.ocean_z);
        assert_eq!(t.height_at(100000.0, 0.0), t.meta.ocean_z);
    }

    #[test]
    fn biome_weight_in_range() {
        let t = synthetic_terrain();
        let w = t.biome_weight(50.0, 50.0, 0);
        assert!(w > 0.0 && w <= 1.0);
    }

    #[test]
    fn pois_accessible() {
        let t = synthetic_terrain();
        assert_eq!(t.pois().len(), 1);
        assert_eq!(t.pois()[0].name, "Piton");
    }

    #[test]
    fn br_initial_radius_positive() {
        let t = synthetic_terrain();
        assert!(t.br_initial_radius() > 0.0);
    }
}
