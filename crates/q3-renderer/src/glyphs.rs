//! Police et icônes de l'interface, entièrement vectorielles : chaque signe
//! est une suite de traits, convertie au démarrage en champ de distance.
//! Nettes à toute taille, sans fichier ni licence de police.
//!
//! Repère d'un signe : case de 8 × 8, capitales de y = 1 à y = 7 (ligne de
//! base), descendantes jusqu'à 8,7. Tracé façon SVG : `M` déplacer, `L`
//! ligne, `Q` courbe ; un `F` en tête remplit la forme au lieu de la tracer.

/// Demi-épaisseur des traits.
pub const HALF_STROKE: f32 = 0.43;

/// Icônes, rangées dans les codes 1 à 31.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Icon {
    Health = 1,
    Shield,
    Skull,
    Clock,
    People,
    Crosshair,
    ChevronRight,
    ChevronLeft,
    /// Flèche pleine vers le haut (joueur sur la carte).
    Cursor,
    Diamond,
    Gear,
    Play,
    Exit,
    Mountain,
    Monitor,
    Speaker,
    Note,
    Download,
    Mouse,
    Back,
    Wrench,
    Gauntlet,
    Machinegun,
    Shotgun,
    Grenade,
    Rocket,
    Lightning,
    Railgun,
    Plasma,
    Bfg,
}

impl Icon {
    /// Icône de l'arme d'un emplacement 1..=9.
    pub fn weapon(slot: u8) -> Self {
        match slot {
            1 => Self::Gauntlet,
            2 => Self::Machinegun,
            3 => Self::Shotgun,
            4 => Self::Grenade,
            5 => Self::Rocket,
            6 => Self::Lightning,
            7 => Self::Railgun,
            8 => Self::Plasma,
            _ => Self::Bfg,
        }
    }
}

/// Tracés d'un code : plusieurs formes, réunies.
#[rustfmt::skip]
fn outline(code: u8) -> &'static [&'static str] {
    match code {
        // ── Icônes ──
        1 => &["F M2.9 .8 L5.1 .8 L5.1 2.9 L7.2 2.9 L7.2 5.1 L5.1 5.1 L5.1 7.2 L2.9 7.2 L2.9 5.1 L.8 5.1 L.8 2.9 L2.9 2.9 Z"],
        2 => &["M4 .8 L7 1.8 L7 4 Q7 6.3 4 7.4 Q1 6.3 1 4 L1 1.8 Z", "F M4 2 L4 6.3 Q2 5.5 2 3.9 L2 2.6 Z"],
        3 => &["M2.6 5.6 L1.7 5.2 Q1 4.6 1 3.6 Q1 .9 4 .9 Q7 .9 7 3.6 Q7 4.6 6.3 5.2 L5.4 5.6 L5.4 7 L2.6 7 Z", "M2.75 3.5 L2.8 3.5", "M5.2 3.5 L5.25 3.5"],
        4 => &["M4 .9 Q7.1 .9 7.1 4 Q7.1 7.1 4 7.1 Q.9 7.1 .9 4 Q.9 .9 4 .9 Z", "M4 2.3 L4 4.1 L5.3 4.9"],
        5 => &["M2.9 1.1 Q4.3 1.1 4.3 2.4 Q4.3 3.7 2.9 3.7 Q1.5 3.7 1.5 2.4 Q1.5 1.1 2.9 1.1 Z", "M.7 6.9 Q.7 4.9 2.9 4.9 Q5.1 4.9 5.1 6.9 Z", "M5.4 1.3 Q6.5 1.4 6.5 2.5 Q6.5 3.5 5.5 3.7", "M6 4.9 Q7.4 5.2 7.4 6.9 L6.7 6.9"],
        6 => &["M4 1.6 Q6.4 1.6 6.4 4 Q6.4 6.4 4 6.4 Q1.6 6.4 1.6 4 Q1.6 1.6 4 1.6 Z", "M4 .5 L4 2.6", "M4 5.4 L4 7.5", "M.5 4 L2.6 4", "M5.4 4 L7.5 4"],
        7 => &["M2.9 1.6 L5.3 4 L2.9 6.4"],
        8 => &["M5.1 1.6 L2.7 4 L5.1 6.4"],
        9 => &["F M4 .6 L6.8 7.2 L4 5.6 L1.2 7.2 Z"],
        10 => &["F M4 1 L7 4 L4 7 L1 4 Z"],
        11 => &["M4 2.4 Q5.6 2.4 5.6 4 Q5.6 5.6 4 5.6 Q2.4 5.6 2.4 4 Q2.4 2.4 4 2.4 Z", "M4 .7 L4 1.9", "M4 6.1 L4 7.3", "M.7 4 L1.9 4", "M6.1 4 L7.3 4", "M1.7 1.7 L2.5 2.5", "M5.5 5.5 L6.3 6.3", "M6.3 1.7 L5.5 2.5", "M2.5 5.5 L1.7 6.3"],
        12 => &["F M2 1 L7 4 L2 7 Z"],
        13 => &["M4.2 1 L1.2 1 L1.2 7 L4.2 7", "M3.2 4 L7 4", "M5.3 2.2 L7.1 4 L5.3 5.8"],
        14 => &["M.6 7 L3.2 2 L4.6 4.7 L5.4 3.6 L7.4 7 Z"],
        15 => &["M.9 1.3 L7.1 1.3 L7.1 5.5 L.9 5.5 Z", "M4 5.5 L4 7", "M2.5 7 L5.5 7"],
        16 => &["F M.7 2.8 L2.2 2.8 L4.3 .9 L4.3 7.1 L2.2 5.2 L.7 5.2 Z", "M5.5 2.7 Q6.3 4 5.5 5.3", "M6.7 1.6 Q8 4 6.7 6.4"],
        17 => &["M2.9 6.1 L2.9 1.4 L6.7 .8 L6.7 5.4", "M1.9 5.5 Q2.9 5.4 2.9 6.2 Q2.9 7 1.9 7 Q1 7 1 6.3 Q1 5.6 1.9 5.5 Z", "M5.7 4.8 Q6.7 4.7 6.7 5.5 Q6.7 6.3 5.7 6.3 Q4.8 6.3 4.8 5.6 Q4.8 4.9 5.7 4.8 Z"],
        18 => &["M4 .9 L4 5", "M2 3.2 L4 5.2 L6 3.2", "M1 5.6 L1 7.1 L7 7.1 L7 5.6"],
        19 => &["M4 .8 Q6.4 .8 6.4 3.2 L6.4 4.8 Q6.4 7.2 4 7.2 Q1.6 7.2 1.6 4.8 L1.6 3.2 Q1.6 .8 4 .8 Z", "M4 2.1 L4 3.3"],
        20 => &["M3.2 1.6 L.9 3.7 L3.2 5.8", "M.9 3.7 L5.2 3.7 Q7.1 3.7 7.1 5.3 L7.1 6.8"],
        21 => &["M1.1 6.9 L4.4 3.6", "M6.8 2.9 Q6.6 4.4 5.2 4.4 Q3.6 4.4 3.6 2.8 Q3.6 1.3 5.1 1.2"],
        22 => &["M3 2.2 Q4.9 2.2 4.9 4 Q4.9 5.8 3 5.8 Q1.2 5.8 1.2 4 Q1.2 2.2 3 2.2 Z", "M2.9 4 L3.1 4", "M3 .8 L3 1.6", "M3 6.4 L3 7.2", "M5.4 4 L7.5 4", "M6.6 2.9 L6.6 5.1"],
        23 => &["M.6 3 L7.5 3", "M1 3 L1 4.9 L2.2 4.9", "F M2.2 2.6 L5.4 2.6 L5.4 4.6 L2.2 4.6 Z", "M3.2 4.6 L2.8 6.6", "M4.7 4.6 L5 6.2"],
        24 => &["M2.4 2.7 L7.6 2.7", "M2.4 3.8 L7 3.8", "M2.5 3.1 L.7 5.3", "F M3.9 4 L6 4 L5.8 4.9 L4 4.9 Z"],
        25 => &["M1.3 5.6 L6.6 2", "M2.6 6.4 L7.3 3.2", "M1.3 5.6 L2.6 6.4", "M3.1 5.9 L3.7 7.2", "F M4.4 2.9 L5.3 4.2 L3.7 5.3 L2.8 4 Z"],
        26 => &["M.6 2.6 L6.1 2.6 L7.4 4 L6.1 5.4 L.6 5.4 Z", "M2 2.6 L2 5.4", "M3.2 5.4 L3.2 7"],
        27 => &["F M4.9 .6 L1.7 4.5 L3.7 4.5 L2.9 7.4 L6.3 3.4 L4.3 3.4 Z"],
        28 => &["M.6 4.2 L7.6 4.2", "M1.9 2.7 L5 2.7", "F M1 3.9 L3.6 3.9 L2.9 5.6 L1 5.6 Z", "M5.7 3.3 L5.7 5.1", "M4.4 4.4 L4.1 5.9"],
        29 => &["M1.1 2.7 L4.5 2.7 L4.5 5.3 L1.1 5.3 Z", "M4.5 4 L5.3 4", "F M6.5 2.7 L7.8 4 L6.5 5.3 L5.2 4 Z", "M2.4 5.3 L2 6.8"],
        30 => &["M3.6 1.5 Q6.1 1.5 6.1 4 Q6.1 6.5 3.6 6.5 Q1.1 6.5 1.1 4 Q1.1 1.5 3.6 1.5 Z", "F M3.6 2.8 L4.8 4 L3.6 5.2 L2.4 4 Z", "M6.2 2.5 L7.5 2.5", "M6.2 5.5 L7.5 5.5"],
        // ── Ponctuation ──
        b'!' => &["M3.8 1 L3.8 4.9", "M3.8 6.9 L3.8 7"],
        b'"' => &["M2.8 1 L2.8 2.5", "M4.8 1 L4.8 2.5"],
        b'#' => &["M2.8 1.2 L2.2 6.8", "M5.4 1.2 L4.8 6.8", "M1 2.9 L6.8 2.9", "M.8 5.1 L6.6 5.1"],
        b'$' => &["M6.3 2.6 Q6.3 1.5 5 1.5 L2.6 1.5 Q1.3 1.5 1.3 2.7 Q1.3 4 2.6 4 L5 4 Q6.4 4 6.4 5.2 Q6.4 6.5 5 6.5 L2.6 6.5 Q1.2 6.5 1.2 5.4", "M3.8 .5 L3.8 7.5"],
        b'%' => &["M6.4 1 L1.2 7", "M2.1 1.2 L2.1 1.9", "M5.5 6.1 L5.5 6.8"],
        b'&' => &["M6.6 7 L2.3 2.9 Q1.8 1 3.5 1 Q5 1 4.8 2.6 L2.2 4.4 Q1 5.2 1.2 6 Q1.5 7 3 7 Q5.4 7 6.4 4.4"],
        b'\'' => &["M3.8 1 L3.8 2.5"],
        b'(' => &["M4.9 .7 Q2.7 2 2.7 4 Q2.7 6 4.9 7.5"],
        b')' => &["M2.7 .7 Q4.9 2 4.9 4 Q4.9 6 2.7 7.5"],
        b'*' => &["M3.8 1.4 L3.8 4.8", "M2.2 2.2 L5.4 4", "M5.4 2.2 L2.2 4"],
        b'+' => &["M3.8 2.2 L3.8 6.2", "M1.8 4.2 L5.8 4.2"],
        b',' => &["M3.9 6.9 L3.3 8.2"],
        b'-' => &["M2 4.2 L5.6 4.2"],
        b'.' => &["M3.8 6.9 L3.8 7"],
        b'/' => &["M5.8 .9 L1.8 7.3"],
        b'0' => &["M2.9 1 L4.7 1 Q6.3 1 6.3 2.6 L6.3 5.4 Q6.3 7 4.7 7 L2.9 7 Q1.3 7 1.3 5.4 L1.3 2.6 Q1.3 1 2.9 1 Z"],
        b'1' => &["M2.1 2.4 L4 1 L4 7"],
        b'2' => &["M1.2 2.5 Q1.2 1 2.8 1 L4.9 1 Q6.4 1 6.4 2.5 Q6.4 3.5 5.4 4.1 L1.2 7 L6.5 7"],
        b'3' => &["M1.2 2.3 Q1.2 1 2.7 1 L4.9 1 Q6.3 1 6.3 2.5 Q6.3 3.9 4.9 3.9 L3 3.9", "M4.9 3.9 Q6.5 3.9 6.5 5.4 Q6.5 7 4.9 7 L2.7 7 Q1.1 7 1.1 5.7"],
        b'4' => &["M5.1 7 L5.1 1 L1 5.3 L6.7 5.3"],
        b'5' => &["M6.2 1 L1.4 1 L1.4 3.7 L4.9 3.7 Q6.5 3.7 6.5 5.3 Q6.5 7 4.9 7 L2.6 7 Q1.1 7 1.1 5.8"],
        b'6' => &["M6.2 2.2 Q6.1 1 4.8 1 L2.8 1 Q1.2 1 1.2 2.6 L1.2 5.4 Q1.2 7 2.8 7 L4.8 7 Q6.4 7 6.4 5.4 Q6.4 3.8 4.8 3.8 L1.2 3.8"],
        b'7' => &["M1.1 1 L6.5 1 L3.2 7"],
        b'8' => &["M2.8 3.9 Q1.4 3.9 1.4 2.4 Q1.4 1 2.8 1 L4.8 1 Q6.2 1 6.2 2.4 Q6.2 3.9 4.8 3.9 L2.8 3.9 Q1.2 3.9 1.2 5.4 Q1.2 7 2.8 7 L4.8 7 Q6.4 7 6.4 5.4 Q6.4 3.9 4.8 3.9"],
        b'9' => &["M1.4 5.8 Q1.5 7 2.8 7 L4.8 7 Q6.4 7 6.4 5.4 L6.4 2.6 Q6.4 1 4.8 1 L2.8 1 Q1.2 1 1.2 2.6 Q1.2 4.2 2.8 4.2 L6.4 4.2"],
        b':' => &["M3.8 3 L3.8 3.1", "M3.8 6.3 L3.8 6.4"],
        b';' => &["M3.8 3 L3.8 3.1", "M3.9 6.3 L3.3 7.8"],
        b'<' => &["M5.4 1.7 L2.2 4.2 L5.4 6.7"],
        b'=' => &["M1.8 3.1 L5.8 3.1", "M1.8 5.3 L5.8 5.3"],
        b'>' => &["M2.2 1.7 L5.4 4.2 L2.2 6.7"],
        b'?' => &["M1.5 2.5 Q1.5 1 3 1 L4.7 1 Q6.2 1 6.2 2.4 Q6.2 3.5 5 3.9 Q3.8 4.3 3.8 5.2", "M3.8 6.9 L3.8 7"],
        b'@' => &["M5.2 5 L3.6 5 Q2.7 5 2.7 4 Q2.7 3 3.6 3 L5.2 3 L5.2 5 L6.8 5 L6.8 2.6 Q6.8 1 5.2 1 L2.4 1 Q.8 1 .8 2.6 L.8 5.4 Q.8 7 2.4 7 L6 7"],
        // ── Capitales ──
        b'A' => &["M.8 7 L3.8 1 L6.8 7", "M1.9 5 L5.7 5"],
        b'B' => &["M1 1 L4.9 1 Q6.2 1 6.2 2.4 Q6.2 3.9 4.9 3.9 L1 3.9", "M4.9 3.9 L5.1 3.9 Q6.6 3.9 6.6 5.4 Q6.6 7 5.1 7 L1 7 L1 1"],
        b'C' => &["M6.5 2.5 Q6.5 1 5 1 L2.6 1 Q1 1 1 2.6 L1 5.4 Q1 7 2.6 7 L5 7 Q6.5 7 6.5 5.5"],
        b'D' => &["M1 1 L4.6 1 Q6.6 1 6.6 3 L6.6 5 Q6.6 7 4.6 7 L1 7 Z"],
        b'E' => &["M6.2 1 L1 1 L1 7 L6.2 7", "M1 4 L5.5 4"],
        b'F' => &["M6.2 1 L1 1 L1 7", "M1 4 L5.5 4"],
        b'G' => &["M6.5 2.4 Q6.5 1 5 1 L2.6 1 Q1 1 1 2.6 L1 5.4 Q1 7 2.6 7 L5 7 Q6.6 7 6.6 5.4 L6.6 4.1 L4.2 4.1"],
        b'H' => &["M1 1 L1 7", "M6.6 1 L6.6 7", "M1 4 L6.6 4"],
        b'I' => &["M3.8 1 L3.8 7"],
        b'J' => &["M6 1 L6 5.4 Q6 7 4.4 7 L2.8 7 Q1.2 7 1.2 5.4 L1.2 5"],
        b'K' => &["M1 1 L1 7", "M6.3 1 L2.1 4 L6.6 7", "M1 4 L2.1 4"],
        b'L' => &["M1 1 L1 7 L6 7"],
        b'M' => &["M.9 7 L.9 1 L3.8 4.9 L6.7 1 L6.7 7"],
        b'N' => &["M1 7 L1 1 L6.6 7 L6.6 1"],
        b'O' => &["M2.6 1 L5 1 Q6.6 1 6.6 2.6 L6.6 5.4 Q6.6 7 5 7 L2.6 7 Q1 7 1 5.4 L1 2.6 Q1 1 2.6 1 Z"],
        b'P' => &["M1 7 L1 1 L5 1 Q6.6 1 6.6 2.7 Q6.6 4.4 5 4.4 L1 4.4"],
        b'Q' => &["M2.6 1 L5 1 Q6.6 1 6.6 2.6 L6.6 5.4 Q6.6 7 5 7 L2.6 7 Q1 7 1 5.4 L1 2.6 Q1 1 2.6 1 Z", "M4.4 5 L6.9 7.6"],
        b'R' => &["M1 7 L1 1 L5 1 Q6.6 1 6.6 2.7 Q6.6 4.4 5 4.4 L1 4.4", "M4.1 4.4 L6.6 7"],
        b'S' => &["M6.4 2.4 Q6.4 1 5 1 L2.6 1 Q1.1 1 1.1 2.5 Q1.1 4 2.6 4 L5 4 Q6.6 4 6.6 5.5 Q6.6 7 5 7 L2.5 7 Q1 7 1 5.7"],
        b'T' => &["M.9 1 L6.7 1", "M3.8 1 L3.8 7"],
        b'U' => &["M1 1 L1 5.4 Q1 7 2.6 7 L5 7 Q6.6 7 6.6 5.4 L6.6 1"],
        b'V' => &["M.8 1 L3.8 7 L6.8 1"],
        b'W' => &["M.6 1 L2 7 L3.8 2.4 L5.6 7 L7 1"],
        b'X' => &["M1 1 L6.6 7", "M6.6 1 L1 7"],
        b'Y' => &["M.8 1 L3.8 4.3 L6.8 1", "M3.8 4.3 L3.8 7"],
        b'Z' => &["M1.1 1 L6.5 1 L1.1 7 L6.5 7"],
        b'[' => &["M5 .7 L2.9 .7 L2.9 7.5 L5 7.5"],
        b'\\' => &["M1.8 .9 L5.8 7.3"],
        b']' => &["M2.6 .7 L4.7 .7 L4.7 7.5 L2.6 7.5"],
        b'^' => &["M2 3.2 L3.8 1.2 L5.6 3.2"],
        b'_' => &["M1 7.9 L6.6 7.9"],
        b'`' => &["M3.2 1 L4.4 2.2"],
        // ── Minuscules ──
        b'a' => &["M1.5 2.8 L4.6 2.8 Q6.1 2.8 6.1 4.3 L6.1 7 L2.7 7 Q1.2 7 1.2 5.9 Q1.2 4.8 2.7 4.8 L6.1 4.8"],
        b'b' => &["M1.3 .8 L1.3 7 L4.6 7 Q6.2 7 6.2 5.4 L6.2 4.4 Q6.2 2.8 4.6 2.8 L1.3 2.8"],
        b'c' => &["M5.9 2.8 L2.9 2.8 Q1.3 2.8 1.3 4.4 L1.3 5.4 Q1.3 7 2.9 7 L5.9 7"],
        b'd' => &["M6.2 .8 L6.2 7 L2.9 7 Q1.3 7 1.3 5.4 L1.3 4.4 Q1.3 2.8 2.9 2.8 L6.2 2.8"],
        b'e' => &["M1.3 4.9 L6.2 4.9 L6.2 4.3 Q6.2 2.8 4.6 2.8 L2.9 2.8 Q1.3 2.8 1.3 4.4 L1.3 5.4 Q1.3 7 2.9 7 L5.9 7"],
        b'f' => &["M5.6 .8 L4.6 .8 Q3.2 .8 3.2 2.2 L3.2 7", "M1.7 2.9 L5.3 2.9"],
        b'g' => &["M6.2 2.8 L2.9 2.8 Q1.3 2.8 1.3 4.4 L1.3 5.2 Q1.3 6.7 2.9 6.7 L6.2 6.7", "M6.2 2.8 L6.2 7.4 Q6.2 8.7 4.7 8.7 L1.8 8.7"],
        b'h' => &["M1.3 .8 L1.3 7", "M1.3 2.8 L4.6 2.8 Q6.2 2.8 6.2 4.4 L6.2 7"],
        b'i' => &["M3.8 2.9 L3.8 7", "M3.8 1 L3.8 1.1"],
        b'j' => &["M4.4 2.9 L4.4 7.4 Q4.4 8.7 3 8.7 L2.2 8.7", "M4.4 1 L4.4 1.1"],
        b'k' => &["M1.4 .8 L1.4 7", "M5.8 2.8 L2.5 4.9 L6 7", "M1.4 4.9 L2.5 4.9"],
        b'l' => &["M3.2 .8 L3.2 5.7 Q3.2 7 4.5 7"],
        b'm' => &["M.9 7 L.9 2.8 L5.3 2.8 Q6.7 2.8 6.7 4.2 L6.7 7", "M3.8 2.8 L3.8 7"],
        b'n' => &["M1.3 7 L1.3 2.8 L4.6 2.8 Q6.2 2.8 6.2 4.4 L6.2 7"],
        b'o' => &["M2.9 2.8 L4.6 2.8 Q6.2 2.8 6.2 4.4 L6.2 5.4 Q6.2 7 4.6 7 L2.9 7 Q1.3 7 1.3 5.4 L1.3 4.4 Q1.3 2.8 2.9 2.8 Z"],
        b'p' => &["M1.3 8.7 L1.3 2.8 L4.6 2.8 Q6.2 2.8 6.2 4.4 L6.2 5.4 Q6.2 7 4.6 7 L1.3 7"],
        b'q' => &["M6.2 8.7 L6.2 2.8 L2.9 2.8 Q1.3 2.8 1.3 4.4 L1.3 5.4 Q1.3 7 2.9 7 L6.2 7"],
        b'r' => &["M1.9 7 L1.9 2.8", "M1.9 4.3 Q2 2.8 3.5 2.8 L5.4 2.8"],
        b's' => &["M5.8 2.8 L2.6 2.8 Q1.3 2.8 1.3 3.85 Q1.3 4.9 2.6 4.9 L4.8 4.9 Q6.2 4.9 6.2 5.95 Q6.2 7 4.8 7 L1.5 7"],
        b't' => &["M3 1.2 L3 5.6 Q3 7 4.4 7 L5.3 7", "M1.6 2.8 L5.3 2.8"],
        b'u' => &["M1.3 2.8 L1.3 5.4 Q1.3 7 2.9 7 L6.2 7 L6.2 2.8"],
        b'v' => &["M1.1 2.8 L3.75 7 L6.4 2.8"],
        b'w' => &["M.7 2.8 L2.2 7 L3.8 3.8 L5.4 7 L6.9 2.8"],
        b'x' => &["M1.3 2.8 L6.2 7", "M6.2 2.8 L1.3 7"],
        b'y' => &["M1.3 2.8 L1.3 5.2 Q1.3 6.7 2.9 6.7 L6.2 6.7", "M6.2 2.8 L6.2 7.4 Q6.2 8.7 4.7 8.7 L1.8 8.7"],
        b'z' => &["M1.4 2.8 L6 2.8 L1.4 7 L6 7"],
        b'{' => &["M5 .7 Q3.5 .7 3.5 2.2 L3.5 3.2 Q3.5 4.1 2.4 4.1 Q3.5 4.1 3.5 5 L3.5 6 Q3.5 7.5 5 7.5"],
        b'|' => &["M3.8 .5 L3.8 7.8"],
        b'}' => &["M2.6 .7 Q4.1 .7 4.1 2.2 L4.1 3.2 Q4.1 4.1 5.2 4.1 Q4.1 4.1 4.1 5 L4.1 6 Q4.1 7.5 2.6 7.5"],
        b'~' => &["M1.6 4.6 Q2.7 3.2 3.8 4.2 Q4.9 5.2 6 3.8"],
        _ => &[],
    }
}

struct Shape {
    points: Vec<[f32; 2]>,
    filled: bool,
}

pub struct Glyph {
    shapes: Vec<Shape>,
}

impl Glyph {
    pub fn new(code: u8) -> Option<Self> {
        let paths = outline(code);
        (!paths.is_empty()).then(|| Self { shapes: paths.iter().map(|p| parse(p)).collect() })
    }

    /// Bords gauche et droit de l'encre.
    pub fn extent(&self) -> (f32, f32) {
        let mut e = (f32::INFINITY, f32::NEG_INFINITY);
        for s in &self.shapes {
            let pad = if s.filled { 0.0 } else { HALF_STROKE };
            for p in &s.points {
                e = (e.0.min(p[0] - pad), e.1.max(p[0] + pad));
            }
        }
        e
    }

    /// Distance signée au bord, positive à l'intérieur.
    pub fn distance(&self, x: f32, y: f32) -> f32 {
        self.shapes.iter().map(|s| s.distance(x, y)).fold(f32::NEG_INFINITY, f32::max)
    }
}

impl Shape {
    fn distance(&self, x: f32, y: f32) -> f32 {
        let mut near = f32::INFINITY;
        let mut inside = false;
        let mut segment = |a: [f32; 2], b: [f32; 2]| {
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let t = (((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy).max(1e-9)).clamp(0.0, 1.0);
            near = near.min((a[0] + t * dx - x).hypot(a[1] + t * dy - y));
            if (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) / (b[1] - a[1]) * dx {
                inside = !inside;
            }
        };
        for w in self.points.windows(2) {
            segment(w[0], w[1]);
        }
        match (self.filled, inside) {
            (false, _) => HALF_STROKE - near,
            (true, true) => near,
            (true, false) => -near,
        }
    }
}

fn parse(path: &str) -> Shape {
    let (path, filled) = path.strip_prefix("F ").map_or((path, false), |p| (p, true));
    let mut points: Vec<[f32; 2]> = Vec::new();
    let mut words = path.split_whitespace();
    while let Some(word) = words.next() {
        let (cmd, first) = word.split_at(1);
        if cmd == "Z" {
            points.extend(points.first().copied());
            break;
        }
        let number = |w: Option<&str>| w.and_then(|w| w.parse::<f32>().ok()).expect("tracé de glyphe invalide");
        let p = [number(Some(first)), number(words.next())];
        if cmd == "Q" {
            let end = [number(words.next()), number(words.next())];
            let start = *points.last().expect("courbe sans départ");
            for k in 1..=8 {
                let t = k as f32 / 8.0;
                let u = 1.0 - t;
                points.push(std::array::from_fn(|i| u * u * start[i] + 2.0 * u * t * p[i] + t * t * end[i]));
            }
        } else {
            points.push(p);
        }
    }
    Shape { points, filled }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_printable_sign_is_drawn_inside_its_cell() {
        for code in (1..=30u8).chain(b'!'..=b'~') {
            let g = Glyph::new(code).unwrap_or_else(|| panic!("signe {code} absent"));
            let (a, b) = g.extent();
            assert!(a > -0.5 && b < 8.5 && b > a, "signe {code} : {a}..{b}");
        }
    }

    #[test]
    fn distance_is_positive_inside_only() {
        let bar = Glyph::new(b'I').unwrap();
        assert!(bar.distance(3.8, 4.0) > 0.4);
        assert!(bar.distance(5.0, 4.0) < 0.0);
        let cross = Glyph::new(Icon::Health as u8).unwrap();
        assert!(cross.distance(4.0, 4.0) > 0.9);
        assert!(cross.distance(1.2, 1.2) < 0.0);
    }
}
