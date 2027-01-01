//! Sons d'ambiance **synthétisés** : ressac, vent, pluie, rivière, oiseaux,
//! grillons. Aucun fichier : chaque son est une boucle WAV calculée au
//! chargement (bruit filtré ou sinusoïdes), raccordée sans clic, à passer
//! à [`crate::SoundSystem::load`] puis à jouer en boucle.

/// Fréquence d'échantillonnage des boucles (mono, 16 bits).
pub const RATE: u32 = 22_050;

/// Les ambiances disponibles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ambient {
    /// Ressac : grondement continu et vagues qui déferlent.
    Surf,
    /// Vent : souffle grave qui enfle et retombe.
    Wind,
    /// Pluie : crépitement régulier.
    Rain,
    /// Rivière : bouillonnement médium.
    River,
    /// Oiseaux : pépiements espacés.
    Birds,
    /// Grillons : stridulation nocturne.
    Crickets,
    /// Avion de largage : bourdon de turbopropulseurs.
    Plane,
    /// Réacteur de jetpack : rugissement continu.
    Jet,
    /// Moteur du buggy : monocylindre qui pétarade.
    Buggy,
}

impl Ambient {
    pub const ALL: [Ambient; 6] =
        [Ambient::Surf, Ambient::Wind, Ambient::Rain, Ambient::River, Ambient::Birds, Ambient::Crickets];

    /// Moteurs (hors [`Ambient::ALL`] : pilotés à part par le jeu).
    pub const ENGINES: [Ambient; 3] = [Ambient::Plane, Ambient::Jet, Ambient::Buggy];

    /// Nom sous lequel la boucle est enregistrée dans le cache de sons.
    pub fn name(self) -> &'static str {
        match self {
            Ambient::Surf => "ambient/surf",
            Ambient::Wind => "ambient/wind",
            Ambient::Rain => "ambient/rain",
            Ambient::River => "ambient/river",
            Ambient::Birds => "ambient/birds",
            Ambient::Crickets => "ambient/crickets",
            Ambient::Plane => "ambient/plane",
            Ambient::Jet => "ambient/jet",
            Ambient::Buggy => "ambient/buggy",
        }
    }

    /// Durée de la boucle, en secondes.
    fn seconds(self) -> f32 {
        match self {
            Ambient::Surf => 12.0,
            Ambient::Wind => 10.0,
            Ambient::Rain => 4.0,
            Ambient::River => 5.0,
            Ambient::Birds => 14.0,
            Ambient::Crickets => 6.0,
            Ambient::Plane => 4.0,
            Ambient::Jet => 3.0,
            Ambient::Buggy => 2.0,
        }
    }
}

/// Générateur xorshift → bruit blanc `[-1, 1]`.
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 8_388_608.0 - 1.0
    }

    /// Tirage uniforme `[0, 1[`.
    fn unit(&mut self) -> f32 {
        self.next() * 0.5 + 0.5
    }
}

/// Passe-bas à un pôle (`a` = part du nouvel échantillon).
struct LowPass {
    a: f32,
    y: f32,
}

impl LowPass {
    fn new(a: f32) -> Self {
        Self { a, y: 0.0 }
    }

    fn feed(&mut self, x: f32) -> f32 {
        self.y += self.a * (x - self.y);
        self.y
    }
}

/// Échantillons bruts de l'ambiance, sur `n` échantillons. Les sons à
/// base de bruit ne bouclent pas encore (cf. [`samples`]).
fn raw(kind: Ambient, n: usize) -> Vec<f32> {
    let tau = std::f32::consts::TAU;
    let total = n as f32 / RATE as f32;
    let mut rng = Noise(0x1234_5678 ^ (kind as u32 + 1).wrapping_mul(0x9E37_79B9));
    let mut out = vec![0.0_f32; n];
    match kind {
        Ambient::Surf => {
            let (mut rumble, mut hiss_lo, mut wash) = (LowPass::new(0.035), LowPass::new(0.30), LowPass::new(0.12));
            for (i, o) in out.iter_mut().enumerate() {
                let t = i as f32 / RATE as f32;
                let w = rng.next();
                // Deux vagues par boucle : montée lente, déferlement, retrait.
                let phase = (t / 6.0).fract();
                let swell = (phase * std::f32::consts::PI).sin().powi(3);
                let crash = ((phase - 0.45).max(0.0) * 4.0).min(1.0) * (1.0 - phase).powf(1.5) * 2.2;
                let hiss = w - hiss_lo.feed(w);
                *o = rumble.feed(w) * 5.0 * (0.45 + 0.55 * swell) + wash.feed(w) * 1.2 * swell + hiss * 0.35 * crash;
            }
        }
        Ambient::Wind => {
            let (mut low, mut mid) = (LowPass::new(0.020), LowPass::new(0.075));
            for (i, o) in out.iter_mut().enumerate() {
                let t = i as f32 / RATE as f32;
                let w = rng.next();
                // Rafales : cycles entiers sur la boucle, donc raccord exact.
                let gust = 0.55 + 0.30 * (tau * t / total).sin() + 0.15 * (tau * 3.0 * t / total + 1.3).sin();
                let l = low.feed(w);
                *o = l * 7.0 * gust + (mid.feed(w) - l) * 1.3 * gust * gust;
            }
        }
        Ambient::Rain => {
            let (mut body, mut soft) = (LowPass::new(0.22), LowPass::new(0.55));
            for o in out.iter_mut() {
                let w = rng.next();
                // Gouttes isolées : impulsions rares et fortes.
                let drop = if rng.unit() > 0.9993 { rng.next() * 2.5 } else { 0.0 };
                let s = soft.feed(w + drop);
                *o = (s - body.feed(s)) * 1.6;
            }
        }
        Ambient::River => {
            let (mut top, mut bottom, mut flutter) = (LowPass::new(0.16), LowPass::new(0.018), LowPass::new(0.0012));
            for o in out.iter_mut() {
                let w = rng.next();
                let band = top.feed(w) - bottom.feed(w);
                let f = 0.75 + flutter.feed(rng.next()) * 9.0;
                *o = band * 2.4 * f.clamp(0.4, 1.3);
            }
        }
        Ambient::Birds => {
            // Pépiements : petites séries de notes glissées, espacées.
            let mut t0 = 0.4;
            while t0 < total - 1.2 {
                let base = 2400.0 + 2600.0 * rng.unit();
                let notes = 2 + (rng.unit() * 4.0) as usize;
                let note_len = 0.07 + 0.09 * rng.unit();
                let sweep = (rng.unit() - 0.4) * 1800.0;
                let gain = 0.35 + 0.65 * rng.unit();
                for k in 0..notes {
                    let start = ((t0 + k as f32 * note_len * 1.35) * RATE as f32) as usize;
                    let len = (note_len * RATE as f32) as usize;
                    let mut phase = 0.0_f32;
                    for j in 0..len {
                        let Some(o) = out.get_mut(start + j) else { break };
                        let u = j as f32 / len as f32;
                        phase += tau * (base + sweep * u) / RATE as f32;
                        *o += phase.sin() * (u * std::f32::consts::PI).sin().powi(2) * gain;
                    }
                }
                t0 += 0.5 + 1.6 * rng.unit();
            }
        }
        Ambient::Plane => {
            // Deux hélices légèrement désaccordées : harmoniques d'une
            // fondamentale grave, qui battent entre elles. Fréquences
            // multiples de 1/durée : la boucle se raccorde exactement.
            let cycle = |hz: f32| (hz * total).round() / total;
            let (f1, f2) = (cycle(78.0), cycle(81.5));
            for (i, o) in out.iter_mut().enumerate() {
                let t = i as f32 / RATE as f32;
                let mut v = 0.0;
                for (k, gain) in [(1.0_f32, 1.0_f32), (2.0, 0.55), (3.0, 0.38), (4.0, 0.2), (6.0, 0.12)] {
                    v += gain * ((tau * f1 * k * t).sin() + 0.9 * (tau * f2 * k * t + 0.7).sin());
                }
                // Souffle des pales : bruit haché à la fréquence des hélices.
                let chop = 0.5 + 0.5 * (tau * f1 * 4.0 * t).sin();
                *o = v + rng.next() * 0.25 * chop;
            }
        }
        Ambient::Buggy => {
            // Monocylindre : une explosion sèche par tour (46 Hz), riche
            // en harmoniques, plus le cliquetis de la mécanique.
            let cycle = |hz: f32| (hz * total).round() / total;
            let f = cycle(46.0);
            for (i, o) in out.iter_mut().enumerate() {
                let t = i as f32 / RATE as f32;
                let turn = (f * t).fract();
                // Coup de piston : attaque franche, extinction rapide.
                let pop = (-turn * 9.0).exp();
                let mut v = 0.0;
                for (k, gain) in [(1.0_f32, 1.0_f32), (2.0, 0.7), (3.0, 0.5), (5.0, 0.3), (7.0, 0.18)] {
                    v += gain * (tau * f * k * t).sin();
                }
                *o = v * (0.35 + pop) + rng.next() * 0.3 * pop;
            }
        }
        Ambient::Jet => {
            // Rugissement : grondement grave + souffle large + crépitement.
            let (mut rumble, mut low, mut high, mut wobble) =
                (LowPass::new(0.012), LowPass::new(0.05), LowPass::new(0.45), LowPass::new(0.002));
            for o in out.iter_mut() {
                let w = rng.next();
                let l = low.feed(w);
                let band = high.feed(w) - l;
                let flutter = 0.8 + wobble.feed(rng.next()) * 14.0;
                let crackle = if rng.unit() > 0.997 { rng.next() * 1.5 } else { 0.0 };
                *o = rumble.feed(w) * 9.0 + (l * 2.5 + band * 1.1) * flutter.clamp(0.5, 1.2) + crackle;
            }
        }
        Ambient::Crickets => {
            // Deux grillons : porteuses à cycles entiers sur la boucle,
            // hachées en trilles — tout est périodique, raccord exact.
            for (i, o) in out.iter_mut().enumerate() {
                let t = i as f32 / RATE as f32;
                let voice = |freq: f32, period: f32, on: f32, rate: f32, shift: f32| {
                    let p = ((t + shift) / period).fract();
                    if p > on {
                        return 0.0;
                    }
                    let pulse = (tau * rate * p * period).sin().max(0.0);
                    (tau * freq * t).sin() * pulse * (p / on * std::f32::consts::PI).sin()
                };
                *o = voice(4300.0, 0.6, 0.6, 30.0, 0.0) + 0.6 * voice(3900.0, 0.75, 0.5, 24.0, 0.31);
            }
        }
    }
    out
}

/// Boucle de l'ambiance, normalisée, raccordée sans clic.
pub fn samples(kind: Ambient) -> Vec<f32> {
    let n = (kind.seconds() * RATE as f32) as usize;
    let periodic = matches!(kind, Ambient::Birds | Ambient::Crickets | Ambient::Plane | Ambient::Buggy);
    let mut out = if periodic {
        raw(kind, n)
    } else {
        // Bruit : on calcule un peu plus long, puis la queue est fondue
        // dans la tête (fondu à puissance constante).
        let fade = RATE as usize / 2;
        let long = raw(kind, n + fade);
        let mut out = long[..n].to_vec();
        for i in 0..fade {
            let u = i as f32 / fade as f32 * std::f32::consts::FRAC_PI_2;
            out[i] = long[i] * u.sin() + long[n + i] * u.cos();
        }
        out
    };
    let peak = out.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-6);
    for v in &mut out {
        *v *= 0.8 / peak;
    }
    out
}

/// Boucle de l'ambiance en fichier WAV (PCM 16 bits mono).
pub fn wav(kind: Ambient) -> Vec<u8> {
    let pcm = samples(kind);
    let data_len = (pcm.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + pcm.len() * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&RATE.to_le_bytes());
    bytes.extend_from_slice(&(RATE * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for v in pcm {
        bytes.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loops_are_audible_bounded_and_seamless() {
        for kind in Ambient::ALL.into_iter().chain(Ambient::ENGINES) {
            let s = samples(kind);
            assert_eq!(s.len(), (kind.seconds() * RATE as f32) as usize);
            assert!(s.iter().all(|v| v.is_finite() && v.abs() <= 0.8001), "{kind:?} sature");
            let rms = (s.iter().map(|v| v * v).sum::<f32>() / s.len() as f32).sqrt();
            assert!(rms > 0.01, "{kind:?} presque muet : {rms}");
            // Raccord : le saut fin → début ne dépasse pas les sauts
            // ordinaires entre deux échantillons voisins.
            let biggest = s.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0_f32, f32::max);
            let seam = (s[0] - s[s.len() - 1]).abs();
            assert!(seam <= biggest * 1.5 + 0.02, "{kind:?} : clic au raccord ({seam} > {biggest})");
        }
    }

    #[test]
    fn wav_is_decodable() {
        use rodio::Source;
        for kind in Ambient::ALL.into_iter().chain(Ambient::ENGINES) {
            let bytes = wav(kind);
            assert_eq!(&bytes[..4], b"RIFF");
            let dec = rodio::Decoder::new(std::io::Cursor::new(bytes)).expect("WAV illisible");
            assert_eq!(dec.sample_rate(), RATE);
            assert_eq!(dec.channels(), 1);
            assert_eq!(dec.count(), (kind.seconds() * RATE as f32) as usize);
        }
    }

    #[test]
    fn names_are_distinct() {
        let mut names: Vec<_> = Ambient::ALL.iter().chain(&Ambient::ENGINES).map(|k| k.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Ambient::ALL.len() + Ambient::ENGINES.len());
    }
}
