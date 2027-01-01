//! Lecteur de cinématiques : suite d'images JPEG concaténées (`.mjpeg`,
//! produite par `ffmpeg -f mjpeg`) et piste audio séparée (`.ogg`).
//!
//! Le décodage tourne dans un fil à part ; le jeu ne fait que prendre la
//! trame due à l'instant courant. Sert au fond animé du menu (en boucle,
//! muet) et à la lecture du trailer (une fois, avec le son).

use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

use tracing::{info, warn};

/// Cadence des cinématiques (images par seconde).
pub const FPS: f32 = 24.0;

/// Trame décodée : numéro dans la lecture (croissant, boucles comprises),
/// dimensions, pixels RGBA.
struct Frame {
    serial: u64,
    width: u32,
    height: u32,
    pixels: Arc<[u8]>,
}

/// Dossier des cinématiques et nom de base du trailer.
pub fn trailer_path() -> Option<PathBuf> {
    ["assets/video/trailer.mjpeg", "video/trailer.mjpeg"]
        .iter()
        .map(PathBuf::from)
        .find(|p| p.is_file())
}

/// Position de chaque image JPEG dans le flux : `(début, fin)`.
/// Une image commence au marqueur SOI `FF D8 FF` ; dans les données
/// compressées un `FF` est toujours suivi de `00` ou d'un RSTn, donc ce
/// motif n'apparaît qu'en tête d'image.
pub fn index_frames(data: &[u8]) -> Vec<(usize, usize)> {
    let mut starts: Vec<usize> = Vec::new();
    let mut i = 0;
    while i + 2 < data.len() {
        if data[i] == 0xFF && data[i + 1] == 0xD8 && data[i + 2] == 0xFF {
            starts.push(i);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &s) in starts.iter().enumerate() {
        out.push((s, starts.get(k + 1).copied().unwrap_or(data.len())));
    }
    out
}

/// Numéro de la trame due après `elapsed` secondes de lecture.
fn due_serial(elapsed: f32) -> u64 {
    (elapsed.max(0.0) * FPS) as u64
}

pub struct VideoPlayer {
    rx: Receiver<Frame>,
    /// Trame décodée en avance, pas encore due.
    pending: Option<Frame>,
    started: Instant,
    frames: usize,
    looped: bool,
    /// Le fil de décodage a fini (lecture unique terminée, ou erreur).
    drained: bool,
}

impl VideoPlayer {
    /// Ouvre la cinématique `path`. `looped` : reprise sans fin au début.
    pub fn open(path: &Path, looped: bool) -> Option<Self> {
        let data = match std::fs::read(path) {
            Ok(d) => d,
            Err(e) => {
                warn!("video: lecture de {} impossible : {e}", path.display());
                return None;
            }
        };
        let index = index_frames(&data);
        if index.is_empty() {
            warn!("video: aucune image JPEG dans {}", path.display());
            return None;
        }
        let frames = index.len();
        info!(
            "video: {} — {frames} images, {:.1} s{}",
            path.display(),
            frames as f32 / FPS,
            if looped { ", en boucle" } else { "" }
        );
        // (Trois trames d'avance : assez pour lisser, peu de mémoire.)
        let (tx, rx) = sync_channel::<Frame>(3);
        let spawned = std::thread::Builder::new().name("video-decode".into()).spawn(move || {
            let mut serial: u64 = 0;
            loop {
                for &(a, b) in &index {
                    match q3_image::Image::decode(&data[a..b], Some("jpg")) {
                        Ok(img) => {
                            let frame =
                                Frame { serial, width: img.width, height: img.height, pixels: img.pixels };
                            // (Le lecteur a été fermé : on s'arrête.)
                            if tx.send(frame).is_err() {
                                return;
                            }
                        }
                        Err(e) => warn!("video: image {serial} illisible : {e}"),
                    }
                    serial += 1;
                }
                if !looped {
                    return;
                }
            }
        });
        if let Err(e) = spawned {
            warn!("video: fil de décodage non créé : {e}");
            return None;
        }
        Some(Self { rx, pending: None, started: Instant::now(), frames, looped, drained: false })
    }

    /// Durée d'un passage, en secondes.
    pub fn duration(&self) -> f32 {
        self.frames as f32 / FPS
    }

    /// Lecture unique arrivée au bout ?
    pub fn finished(&self) -> bool {
        !self.looped && (self.started.elapsed().as_secs_f32() >= self.duration() || self.drained)
    }

    /// Trame à afficher maintenant, s'il y en a une nouvelle : la plus
    /// récente parmi celles dues (les trames en retard sont sautées).
    pub fn poll(&mut self) -> Option<(u32, u32, Arc<[u8]>)> {
        let due = due_serial(self.started.elapsed().as_secs_f32());
        let mut latest: Option<Frame> = None;
        loop {
            let next = match self.pending.take() {
                Some(f) => f,
                None => match self.rx.try_recv() {
                    Ok(f) => f,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.drained = true;
                        break;
                    }
                },
            };
            if next.serial > due {
                self.pending = Some(next);
                break;
            }
            latest = Some(next);
        }
        latest.map(|f| (f.width, f.height, f.pixels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_split_on_jpeg_start_markers() {
        // Trois « images » : en-tête SOI puis données avec octets FF bourrés.
        let mut data = Vec::new();
        for body in [&[0xE0, 1, 2, 0xFF, 0x00, 3][..], &[0xDB, 9][..], &[0xE0, 0xFF, 0xD0, 7, 0xFF, 0xD9][..]] {
            data.extend_from_slice(&[0xFF, 0xD8, 0xFF]);
            data.extend_from_slice(body);
        }
        let index = index_frames(&data);
        assert_eq!(index, vec![(0, 9), (9, 14), (14, 23)]);
        assert!(index_frames(&[1, 2, 3]).is_empty());
    }

    #[test]
    fn due_frame_follows_the_clock() {
        assert_eq!(due_serial(0.0), 0);
        assert_eq!(due_serial(1.0), 24);
        assert_eq!(due_serial(-3.0), 0);
        assert_eq!(due_serial(41.4), 993);
    }
}
