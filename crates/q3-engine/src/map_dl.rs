//! **Map download manager** (v0.9.5++, refonte v0.10.3) — catalogue de
//! maps community + téléchargement HTTP en arrière-plan + vérification
//! SHA256 + extraction des `.pk3` vers `<base>/baseq3/`.
//!
//! Architecture :
//!
//! ```text
//!   Catalog (statique, en code) ─┐
//!                                ├─→ MapDownloader::start(id)
//!   Menu / "mapdl get <id>"    ──┘            │
//!                                              │ thread spawn
//!                                              ▼
//!                                        run_download
//!                                          ureq::get() → bytes (redirects OK)
//!                                          sha2 verify (si catalogue)
//!                                          zip wrapper → extrait chaque .pk3
//!                                          (ou pk3 direct → copie)
//!                                          → <base>/baseq3/<nom>.pk3
//!                                              │
//!                                              ▼
//!                                        status: Mutex<DownloadStatus>
//!                                              │
//!                                              ▼
//!                                 App::poll_map_downloader (chaque frame)
//!                                   Done → take_done → remount VFS
//!                                   → la map apparaît dans PLAY
//! ```
//!
//! **Source** : le miroir archival de lvlworld hébergé sur archive.org
//! (`lvlworld_lvlmirror.mhgaming.com_022013`, ~2 500 maps).  archive.org
//! sait servir un fichier *à l'intérieur* d'un `.tar` via
//! `/download/<item>/<archive>.tar/<chemin>` — chaque URL est stable,
//! sans token ni challenge anti-bot (contrairement à q3df / lvlworld
//! direct qui répondent 403 / liens à usage unique).  Les archives sont
//! des `.zip` lvlworld classiques (readme + `.pk3`), d'où l'étape
//! d'extraction.
//!
//! ⚠️ **Légalité** : seules des maps community libres de redistribution
//! sont à inclure dans le catalogue.  PAS les pak0.pk3 id Software.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use tracing::{info, warn};

/// Préfixe commun des URLs du miroir lvlworld (archive.org, extraction
/// à la volée depuis le `.tar`).  Le chemin interne est URL-encodé
/// (`%2F` = `/`).
macro_rules! lvl_mirror_prefix {
    () => {
        "https://archive.org/download/lvlworld_lvlmirror.mhgaming.com_022013/lvlmirror.mhgaming.com_022013.tar/lvlmirror.mhgaming.com%2F"
    };
}
/// Préfixe commun des URLs du miroir (voir doc module).
const LVL_MIRROR_PREFIX: &str = lvl_mirror_prefix!();

/// Une entrée du catalogue de maps téléchargeables.
#[derive(Debug, Clone)]
pub struct CatalogEntry {
    /// Identifiant court — clé menu/console.  Alphanumérique/underscore.
    pub id: &'static str,
    /// Nom affiché dans l'UI.
    pub name: &'static str,
    /// URL HTTP(S) directe vers l'archive (`.zip` lvlworld ou `.pk3`).
    pub url: &'static str,
    /// Nom du `.pk3` principal une fois extrait (sert à détecter « déjà
    /// installée » sans re-télécharger).
    pub pk3: &'static str,
    /// SHA256 attendu de l'archive téléchargée (hex lowercase).  `None`
    /// = vérification skip.
    pub sha256: Option<&'static str>,
    /// Taille attendue en bytes (progress % quand le serveur envoie en
    /// chunked sans Content-Length — cas archive.org).
    pub size_bytes: Option<u64>,
    /// Auteur, pour les credits.
    pub author: Option<&'static str>,
    /// 1-line description.
    pub description: Option<&'static str>,
}

/// État courant d'un job de téléchargement.
#[derive(Debug, Clone)]
pub enum DownloadStatus {
    /// Pas de job actif.
    Idle,
    /// Téléchargement en cours.  `received` / `total` en bytes.
    Downloading { id: String, received: u64, total: u64 },
    /// Vérification SHA256 (post-DL, pré-extract).
    Verifying { id: String },
    /// Extraction des PK3 vers `baseq3/`.
    Extracting { id: String },
    /// Terminé.  `path` = premier `.pk3` écrit, `maps` = noms des BSP
    /// trouvés (sans `maps/` ni `.bsp`), pour l'UI.
    Done { id: String, path: PathBuf, maps: Vec<String> },
    /// Erreur — message + id pour identifier la map qui a échoué.
    Error { id: String, message: String },
}

impl DownloadStatus {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Downloading { .. } | Self::Verifying { .. } | Self::Extracting { .. })
    }
}

/// Dispatcher des téléchargements de maps.  Un seul job à la fois.
pub struct MapDownloader {
    /// Statut du job courant (lu par l'App pour le HUD).
    pub status: Arc<Mutex<DownloadStatus>>,
    /// Dossier où placer les `.pk3` téléchargés (`<base>/baseq3`).
    pub destination: PathBuf,
    /// Catalog résolu au boot.
    pub catalog: Vec<CatalogEntry>,
}

impl MapDownloader {
    pub fn new(destination: PathBuf) -> Self {
        Self {
            status: Arc::new(Mutex::new(DownloadStatus::Idle)),
            destination,
            catalog: Self::default_catalog(),
        }
    }

    /// Catalogue **par défaut** — maps community classiques, toutes
    /// vérifiées téléchargeables (SHA256 + taille figés : le miroir est
    /// un snapshot immuable de 2013).
    pub fn default_catalog() -> Vec<CatalogEntry> {
        vec![
            CatalogEntry {
                id: "q3aerowalk301",
                name: "Aerowalk",
                url: concat!(lvl_mirror_prefix!(), "m-r%2Fq3aerowalk301.zip"),
                pk3: "q3aerowalk.pk3",
                sha256: Some("10a06c854a1ff28471e50800376117811393820521a9bd476d1bd82b04caacb2"),
                size_bytes: Some(864397),
                author: Some("Preacher (port Q3)"),
                description: Some("Le duel 1v1 le plus celebre de Quake - 3 niveaux verticaux"),
            },
            CatalogEntry {
                id: "ztn3tourney1",
                name: "Blood Run (ztn3tourney1)",
                url: concat!(lvl_mirror_prefix!(), "s-z%2Fztn3tourney1.zip"),
                pk3: "ztn3tourney1.pk3",
                sha256: Some("c8a2d186a286e9d95f87066e438a4e5247eaa5810879ca7b2fab2d2a44a55364"),
                size_bytes: Some(883360),
                author: Some("ztn"),
                description: Some("Duel classique, flow rapide, repris dans Quake Live"),
            },
            CatalogEntry {
                id: "ztn3dm2",
                name: "ZTN3DM2",
                url: concat!(lvl_mirror_prefix!(), "s-z%2Fztn3dm2.zip"),
                pk3: "ztn3dm2.pk3",
                sha256: Some("c359eb9b9b5acd7a57df876d081f6a39bb82a823baa54fb45b8428b1056d7764"),
                size_bytes: Some(870170),
                author: Some("ztn"),
                description: Some("FFA / tourney gothique par l'auteur de Blood Run"),
            },
            CatalogEntry {
                id: "pukka3tourney2",
                name: "Pukka3Tourney2",
                url: concat!(lvl_mirror_prefix!(), "m-r%2Fpukka3tourney2.zip"),
                pk3: "pukka3tourney2.pk3",
                sha256: Some("5b3a65f224e2ba136721aab8c0d607bfa3bedd1b360ae9144a48f5bcd8123bbc"),
                size_bytes: Some(10294739),
                author: Some("Pukka"),
                description: Some("Tourney tres soignee visuellement"),
            },
            CatalogEntry {
                id: "cpm4a",
                name: "CPM4A",
                url: concat!(lvl_mirror_prefix!(), "a-f%2Fcpm4a.zip"),
                pk3: "map_cpm4a.pk3",
                sha256: Some("e8366b12da7c8464ecb4a1982d1f1ff64ad0f467bb606daca4325b477a1b3284"),
                size_bytes: Some(5219289),
                author: Some("CPMA team"),
                description: Some("Duel CPMA de reference, tres joue en competition"),
            },
            CatalogEntry {
                id: "cpm1a",
                name: "CPM1A",
                url: concat!(lvl_mirror_prefix!(), "a-f%2Fcpm1a.zip"),
                pk3: "cpm1a.pk3",
                sha256: Some("8fcffbc9e6806cb868970f76ec7ba56d59504390c45f12ab7eb2c206de75fc4e"),
                size_bytes: Some(1785056),
                author: Some("CPMA team"),
                description: Some("Tourney CPMA compacte et nerveuse"),
            },
            CatalogEntry {
                id: "hub3dm1",
                name: "HUB3DM1",
                url: concat!(lvl_mirror_prefix!(), "g-l%2Fhub3dm1.zip"),
                pk3: "hub3dm1.pk3",
                sha256: Some("5861b5c515502593e5ea6855c5fe31be0d2202c6d08134d90c99d10f1a813c5d"),
                size_bytes: Some(1724989),
                author: Some("Hubster"),
                description: Some("FFA/duel par l'auteur du portage Aerowalk CPMA"),
            },
            CatalogEntry {
                id: "bal3dm3",
                name: "BAL3DM3",
                url: concat!(lvl_mirror_prefix!(), "a-f%2Fbal3dm3.zip"),
                pk3: "Bal3dm3.pk3",
                sha256: Some("aab7987bab43d103c86c8a91680ca82226f814d6c38bad778b30893ff7bd300c"),
                size_bytes: Some(3960159),
                author: Some("Bal"),
                description: Some("FFA gothique 4-8 joueurs, tres populaire"),
            },
            CatalogEntry {
                id: "tig_den",
                name: "Tigger's Den",
                url: concat!(lvl_mirror_prefix!(), "s-z%2Ftig_den.zip"),
                pk3: "tig_den.pk3",
                sha256: Some("7da2f01adf14c787cd5679019b43b56cdfc10c7e04f44b9d2af5878a71585105"),
                size_bytes: Some(3646098),
                author: Some("Tigger-oN"),
                description: Some("FFA / tourney par le fondateur de lvlworld"),
            },
            CatalogEntry {
                id: "mrcq3t2",
                name: "MRCQ3T2",
                url: concat!(lvl_mirror_prefix!(), "m-r%2Fmrcq3t2.zip"),
                pk3: "mrcq3t2.pk3",
                sha256: Some("88fa7dfc94b851ab3bc58accf7592680156e082fdd6dc8ad7bc2b1b297f41e16"),
                size_bytes: Some(3431201),
                author: Some("Mr.CleaN"),
                description: Some("Tourney tres jouee sur les serveurs OSP"),
            },
            CatalogEntry {
                id: "overkill",
                name: "Overkill",
                url: concat!(lvl_mirror_prefix!(), "m-r%2Foverkill.zip"),
                pk3: "overkill.pk3",
                sha256: Some("06bd85cf38842f7476d603e4fe658d9cf9adec5805253eefff12339168cef6f2"),
                size_bytes: Some(2475297),
                author: None,
                description: Some("FFA moyenne, arenes multiples"),
            },
            CatalogEntry {
                id: "kaos",
                name: "Kaos",
                url: concat!(lvl_mirror_prefix!(), "g-l%2Fkaos.zip"),
                pk3: "kaos.pk3",
                sha256: Some("606a0a96b407d7e7c85256f677a8165d09dc0792c07492ca8bbf5130c2e72d6a"),
                size_bytes: Some(1157602),
                author: None,
                description: Some("Petite FFA / tourney rapide"),
            },
        ]
    }

    /// `true` si le `.pk3` de l'entrée est déjà présent dans la
    /// destination (pas besoin de re-télécharger).
    pub fn is_installed(&self, entry_id: &str) -> bool {
        self.catalog
            .iter()
            .find(|e| e.id == entry_id)
            .map(|e| self.destination.join(e.pk3).is_file())
            .unwrap_or(false)
    }

    /// Labels `(id, texte)` pour la page menu — marqueur `[OK]` devant
    /// les maps déjà installées, taille en Mo sinon.
    pub fn menu_labels(&self) -> Vec<(String, String)> {
        self.catalog
            .iter()
            .map(|e| {
                let tag = if self.destination.join(e.pk3).is_file() {
                    "[OK] ".to_string()
                } else if let Some(sz) = e.size_bytes {
                    format!("[{:.1}Mo] ", sz as f64 / (1024.0 * 1024.0))
                } else {
                    String::new()
                };
                (
                    e.id.to_string(),
                    format!("{}{} - {}", tag, e.name, e.author.unwrap_or("?")),
                )
            })
            .collect()
    }

    /// Lance un téléchargement en thread séparé.  Retourne `false` si un
    /// job est déjà actif ou si l'id est inconnu.
    pub fn start(&self, entry_id: &str) -> bool {
        // **Atomic check-and-set** — on prend le lock, teste idle, ET pose
        // le statut "Downloading" AVANT de relâcher le lock.  Sans ça,
        // deux appels concurrents pouvaient spawn deux threads.
        {
            let mut st = self.status.lock();
            if st.is_active() {
                warn!("mapdl: job déjà actif, attente terminée requise");
                return false;
            }
            *st = DownloadStatus::Downloading {
                id: entry_id.to_string(),
                received: 0,
                total: 0,
            };
        }
        let Some(entry) = self.catalog.iter().find(|e| e.id == entry_id).cloned() else {
            *self.status.lock() = DownloadStatus::Idle;
            warn!("mapdl: id inconnu `{}` (utilise `mapdl list`)", entry_id);
            return false;
        };
        let status = self.status.clone();
        let dest = self.destination.clone();
        let entry_id_log = entry.id;
        // **Spawn safe** — pas d'`expect`, on log et reset en cas
        // d'échec OS (table threads pleine, etc.).
        let spawn_result = thread::Builder::new()
            .name(format!("mapdl-{}", entry.id))
            .spawn(move || {
                if let Err(e) = run_download(&entry, &dest, &status) {
                    warn!("mapdl: échec `{}`: {}", entry.id, e);
                    *status.lock() = DownloadStatus::Error {
                        id: entry.id.to_string(),
                        message: e,
                    };
                }
            });
        if let Err(e) = spawn_result {
            *self.status.lock() = DownloadStatus::Error {
                id: entry_id_log.to_string(),
                message: format!("thread spawn: {}", e),
            };
            warn!("mapdl: spawn thread KO `{}`: {}", entry_id_log, e);
            return false;
        }
        info!("mapdl: download `{}` lancé", entry_id_log);
        true
    }

    /// Status snapshot — utilisé par l'App tick pour le HUD.
    pub fn status_snapshot(&self) -> DownloadStatus {
        self.status.lock().clone()
    }

    /// Consomme un état `Done` (→ `Idle`) et retourne `(id, path, maps)`.
    /// Garantit que l'App ne remonte le VFS qu'une seule fois par job.
    pub fn take_done(&self) -> Option<(String, PathBuf, Vec<String>)> {
        let mut st = self.status.lock();
        if let DownloadStatus::Done { .. } = &*st {
            let done = std::mem::replace(&mut *st, DownloadStatus::Idle);
            if let DownloadStatus::Done { id, path, maps } = done {
                return Some((id, path, maps));
            }
        }
        None
    }

    /// Liste compacte du catalogue pour la commande `mapdl list`.
    pub fn list_for_console(&self) -> Vec<String> {
        self.catalog
            .iter()
            .map(|e| {
                let installed = if self.destination.join(e.pk3).is_file() { " [installée]" } else { "" };
                format!("  {} — {} ({}){}", e.id, e.name, e.author.unwrap_or("?"), installed)
            })
            .collect()
    }
}

/// Plafond de taille d'une archive téléchargée — empêche un serveur
/// malveillant de servir un payload géant qui ferait OOM le process.
/// 100 MB est largement au-dessus des plus gros PK3 community.
const MAX_PK3_BYTES: u64 = 100 * 1024 * 1024;

/// Exécute un téléchargement complet : fetch HTTP → vérif SHA256 →
/// extraction → `.pk3` dans `dest`.  Met à jour le status à chaque étape.
fn run_download(
    entry: &CatalogEntry,
    dest: &Path,
    status: &Arc<Mutex<DownloadStatus>>,
) -> Result<(), String> {
    use std::io::Read;

    // ─── Étape 1 : fetch HTTP ─────────────────────────────────────
    let set_progress = |received: u64, total: u64| {
        *status.lock() = DownloadStatus::Downloading {
            id: entry.id.to_string(),
            received,
            total,
        };
    };
    set_progress(0, entry.size_bytes.unwrap_or(0));

    // Timeouts **par phase** (connexion / lecture) plutôt qu'un timeout
    // global : un pk3 de 20 Mo sur une connexion lente dépassait les
    // 60 s globaux et échouait à 90 %.
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(20))
        .timeout_read(std::time::Duration::from_secs(90))
        .user_agent(concat!("quake3-rust-edition/", env!("CARGO_PKG_VERSION")))
        .build();
    // ureq suit les redirections (archive.org → nœud de stockage).
    let resp = agent
        .get(entry.url)
        .call()
        .map_err(|e| format!("HTTP: {}", short_http_error(&e)))?;

    if resp.status() != 200 {
        return Err(format!("HTTP status {}", resp.status()));
    }

    // Content-Length si présent (archive.org envoie en chunked → on
    // retombe sur `size_bytes` du catalogue pour le %).
    let total = resp
        .header("Content-Length")
        .and_then(|s| s.parse::<u64>().ok())
        .or(entry.size_bytes)
        .unwrap_or(0);

    // **Anti-DoS** — refuse les payloads géants annoncés.
    if total > MAX_PK3_BYTES {
        return Err(format!(
            "Content-Length {} dépasse le plafond {} bytes",
            total, MAX_PK3_BYTES
        ));
    }

    let mut reader = resp.into_reader();
    // Cap la pré-allocation à 16 MB max — évite qu'un serveur mente
    // dans Content-Length pour pré-allouer 4 GB côté client.
    let prealloc = (total.min(16 * 1024 * 1024)) as usize;
    let mut bytes = Vec::with_capacity(prealloc);
    let mut buf = [0u8; 65536];
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("read: {}", e))?;
        if n == 0 {
            break;
        }
        bytes.extend_from_slice(&buf[..n]);
        // **Anti-DoS streaming** — tronque dès qu'on dépasse le cap.
        if bytes.len() as u64 > MAX_PK3_BYTES {
            return Err(format!(
                "payload dépasse cap {} bytes (serveur mensonge ?)",
                MAX_PK3_BYTES
            ));
        }
        set_progress(bytes.len() as u64, total);
    }
    if bytes.is_empty() {
        return Err("réponse vide (fichier absent du miroir ?)".into());
    }

    // ─── Étape 2 : vérif SHA256 (si fourni) ───────────────────────
    *status.lock() = DownloadStatus::Verifying { id: entry.id.to_string() };
    if let Some(expected_hex) = entry.sha256 {
        let got_hex = sha256_hex(&bytes);
        if !got_hex.eq_ignore_ascii_case(expected_hex) {
            return Err(format!(
                "SHA256 mismatch (got {}, expected {})",
                got_hex, expected_hex
            ));
        }
    }

    // ─── Étape 3 : extraction ─────────────────────────────────────
    *status.lock() = DownloadStatus::Extracting { id: entry.id.to_string() };
    std::fs::create_dir_all(dest).map_err(|e| format!("create_dir_all: {}", e))?;
    let written = extract_pk3s(&bytes, entry.id, dest)?;
    let (first_path, maps) = written
        .first()
        .cloned()
        .map(|(p, _)| (p, written.iter().flat_map(|(_, m)| m.clone()).collect::<Vec<_>>()))
        .ok_or_else(|| "aucun PK3 valide dans l'archive".to_string())?;

    info!(
        "mapdl: `{}` téléchargé OK ({} bytes) → {} (maps: {})",
        entry.id,
        bytes.len(),
        first_path.display(),
        maps.join(", ")
    );
    *status.lock() = DownloadStatus::Done {
        id: entry.id.to_string(),
        path: first_path,
        maps,
    };
    Ok(())
}

/// Extrait les `.pk3` d'une archive téléchargée vers `dest`.
///
/// Deux formes acceptées :
/// * **zip wrapper** (lvlworld) : contient un ou plusieurs `.pk3` (+
///   readme).  Chaque `.pk3` valide est écrit sous son propre nom
///   (assaini — pas de chemin, pas de caractères exotiques).
/// * **pk3 direct** : l'archive contient elle-même des `maps/*.bsp` →
///   copiée telle quelle sous `<id>.pk3`.
///
/// Retourne `(chemin écrit, noms de maps)` pour chaque pk3 écrit.
/// Un pk3 sans BSP `IBSP` est ignoré (avec warn) ; erreur si aucun
/// pk3 exploitable.
fn extract_pk3s(bytes: &[u8], id: &str, dest: &Path) -> Result<Vec<(PathBuf, Vec<String>)>, String> {
    use std::io::Read;

    if bytes.len() < 4 || &bytes[..4] != b"PK\x03\x04" {
        return Err(format!(
            "pas un fichier ZIP/PK3 valide (magic = {:?})",
            &bytes[..4.min(bytes.len())]
        ));
    }
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))
        .map_err(|e| format!("zip parse: {}", e))?;

    // Cas 1 : pk3 direct (des .bsp à la racine de l'archive).
    let direct_maps = bsp_names(&mut archive);
    if !direct_maps.is_empty() {
        let path = dest.join(format!("{}.pk3", sanitize_stem(id)));
        std::fs::write(&path, bytes).map_err(|e| format!("write {}: {}", path.display(), e))?;
        return Ok(vec![(path, direct_maps)]);
    }

    // Cas 2 : zip wrapper → chaque .pk3 interne.
    let mut out = Vec::new();
    for i in 0..archive.len() {
        let mut inner_bytes = Vec::new();
        let name = {
            let mut f = match archive.by_index(i) {
                Ok(f) => f,
                Err(_) => continue,
            };
            let name = f.name().to_string();
            if !name.to_ascii_lowercase().ends_with(".pk3") || f.is_dir() {
                continue;
            }
            if f.size() > MAX_PK3_BYTES {
                warn!("mapdl: `{}` ignoré ({} bytes > cap)", name, f.size());
                continue;
            }
            f.read_to_end(&mut inner_bytes)
                .map_err(|e| format!("lecture `{}`: {}", name, e))?;
            name
        };
        let mut inner = match zip::ZipArchive::new(std::io::Cursor::new(&inner_bytes[..])) {
            Ok(a) => a,
            Err(e) => {
                warn!("mapdl: `{}` n'est pas un zip valide ({}), ignoré", name, e);
                continue;
            }
        };
        let maps = bsp_names(&mut inner);
        if maps.is_empty() {
            warn!("mapdl: `{}` sans BSP IBSP, ignoré", name);
            continue;
        }
        let stem = Path::new(&name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(id);
        let path = dest.join(format!("{}.pk3", sanitize_stem(stem)));
        std::fs::write(&path, &inner_bytes)
            .map_err(|e| format!("write {}: {}", path.display(), e))?;
        out.push((path, maps));
    }
    if out.is_empty() {
        return Err("archive sans PK3 exploitable (aucun BSP IBSP)".into());
    }
    Ok(out)
}

/// Noms des maps (`maps/<nom>.bsp` avec magic `IBSP`) d'un pk3.
fn bsp_names<R: std::io::Read + std::io::Seek>(archive: &mut zip::ZipArchive<R>) -> Vec<String> {
    use std::io::Read;
    let mut maps = Vec::new();
    for i in 0..archive.len() {
        let mut entry = match archive.by_index(i) {
            Ok(e) => e,
            Err(_) => continue,
        };
        let name = entry.name().to_string();
        let lc = name.to_ascii_lowercase();
        if !lc.ends_with(".bsp") {
            continue;
        }
        let mut header = [0u8; 4];
        if entry.read_exact(&mut header).is_ok() && &header == b"IBSP" {
            let stem = Path::new(&name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&name)
                .to_string();
            maps.push(stem);
        }
    }
    maps
}

/// Assainit un nom de fichier destination : alphanumérique, `_`, `-`,
/// `.` uniquement ; vide → `map`.  Empêche tout path traversal depuis
/// un nom d'entrée zip hostile.
fn sanitize_stem(s: &str) -> String {
    let clean: String = s
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .collect();
    let clean = clean.trim_matches('.').to_string();
    if clean.is_empty() {
        "map".to_string()
    } else {
        clean
    }
}

/// Message d'erreur ureq compact pour l'UI (sans le dump de l'URL).
fn short_http_error(e: &ureq::Error) -> String {
    match e {
        ureq::Error::Status(code, _) => format!("status {}", code),
        ureq::Error::Transport(t) => {
            let kind = format!("{:?}", t.kind()).to_ascii_lowercase();
            match t.message() {
                Some(m) => format!("{} ({})", kind, m),
                None => kind,
            }
        }
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

/// Helper hex encode (sans dépendre de la crate `hex`).
fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Construit un zip en mémoire à partir de `(nom, contenu)`.
    fn make_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cur = std::io::Cursor::new(Vec::new());
        {
            let mut w = zip::ZipWriter::new(&mut cur);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            for (name, data) in files {
                w.start_file(*name, opts).unwrap();
                w.write_all(data).unwrap();
            }
            w.finish().unwrap();
        }
        cur.into_inner()
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("q3_mapdl_test_{}_{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn sanitize_stem_strips_paths_and_traversal() {
        assert_eq!(sanitize_stem("../../evil"), "evil");
        assert_eq!(sanitize_stem("dir/sub\\name"), "dirsubname");
        assert_eq!(sanitize_stem("ztn3dm2"), "ztn3dm2");
        assert_eq!(sanitize_stem("..."), "map");
        assert_eq!(sanitize_stem(""), "map");
    }

    #[test]
    fn extract_wrapper_zip_writes_inner_pk3() {
        let pk3 = make_zip(&[("maps/ztn3dm2.bsp", b"IBSP\x2e\0\0\0rest"), ("readme.txt", b"hi")]);
        let wrapper = make_zip(&[("ztn3dm2.txt", b"readme"), ("sub/ztn3dm2.pk3", &pk3)]);
        let dest = tmp_dir("wrapper");
        let out = extract_pk3s(&wrapper, "ztn3dm2", &dest).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, dest.join("ztn3dm2.pk3"));
        assert_eq!(out[0].1, vec!["ztn3dm2".to_string()]);
        assert_eq!(std::fs::read(&out[0].0).unwrap(), pk3);
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[test]
    fn extract_direct_pk3_copies_under_id() {
        let pk3 = make_zip(&[("maps/cure.bsp", b"IBSP\x2e\0\0\0rest")]);
        let dest = tmp_dir("direct");
        let out = extract_pk3s(&pk3, "cure", &dest).unwrap();
        assert_eq!(out[0].0, dest.join("cure.pk3"));
        assert_eq!(out[0].1, vec!["cure".to_string()]);
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[test]
    fn extract_rejects_archive_without_bsp() {
        let wrapper = make_zip(&[("readme.txt", b"nothing"), ("x.pk3", b"not a zip")]);
        let dest = tmp_dir("nobsp");
        assert!(extract_pk3s(&wrapper, "x", &dest).is_err());
        assert!(extract_pk3s(b"garbage", "x", &dest).is_err());
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[test]
    fn take_done_consumes_once() {
        let dl = MapDownloader::new(tmp_dir("take"));
        *dl.status.lock() = DownloadStatus::Done {
            id: "a".into(),
            path: PathBuf::from("a.pk3"),
            maps: vec!["a".into()],
        };
        assert!(dl.take_done().is_some());
        assert!(dl.take_done().is_none());
        assert!(matches!(dl.status_snapshot(), DownloadStatus::Idle));
        let _ = std::fs::remove_dir_all(&dl.destination);
    }

    #[test]
    fn catalog_ids_unique_and_urls_https() {
        let cat = MapDownloader::default_catalog();
        let mut ids: Vec<&str> = cat.iter().map(|e| e.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), cat.len(), "ids dupliqués");
        for e in &cat {
            assert!(e.url.starts_with(LVL_MIRROR_PREFIX), "{}", e.id);
            assert!(e.pk3.ends_with(".pk3"), "{}", e.id);
            assert_eq!(sanitize_stem(e.id), e.id, "id non assaini: {}", e.id);
            assert_eq!(e.sha256.map(str::len), Some(64), "{}", e.id);
            assert!(e.size_bytes.unwrap_or(0) > 0, "{}", e.id);
        }
    }

    /// Téléchargement **réel** (réseau) de la plus petite map du
    /// catalogue — vérifie redirections archive.org, chunked, SHA256 et
    /// extraction.  `cargo test -p q3-engine -- --ignored real_download`.
    #[test]
    #[ignore]
    fn real_download_smallest_catalog_entry() {
        let dl = MapDownloader::new(tmp_dir("real"));
        let entry = dl
            .catalog
            .iter()
            .min_by_key(|e| e.size_bytes.unwrap_or(u64::MAX))
            .unwrap()
            .clone();
        run_download(&entry, &dl.destination, &dl.status).expect("download");
        let (id, path, maps) = dl.take_done().expect("done");
        assert_eq!(id, entry.id);
        assert!(path.is_file());
        assert_eq!(path.file_name().unwrap().to_str().unwrap(), entry.pk3);
        assert!(!maps.is_empty());
        assert!(dl.is_installed(entry.id));
        let _ = std::fs::remove_dir_all(&dl.destination);
    }

    #[test]
    fn menu_labels_mark_installed() {
        let dl = MapDownloader::new(tmp_dir("labels"));
        let first = &dl.catalog[0];
        std::fs::write(dl.destination.join(first.pk3), b"x").unwrap();
        assert!(dl.is_installed(first.id));
        let labels = dl.menu_labels();
        assert!(labels[0].1.starts_with("[OK] "));
        assert!(!labels[1].1.starts_with("[OK] "));
        let _ = std::fs::remove_dir_all(&dl.destination);
    }
}
