//! Affichage en jeu et vocabulaire graphique commun aux menus.
//!
//! Tout est dessiné par le moteur vectoriel (`q3_renderer::text`). Les
//! coordonnées sont **virtuelles** : l'écran mesure toujours 1080 unités
//! de haut (cf. `Renderer::hud_size`), donc rien ne rapetisse en 4K.

use q3_renderer::glyphs::Icon;
use q3_renderer::text::Panel;
use q3_renderer::Renderer;

pub type Color = [f32; 4];

/// Couleur écran `0xRRGGBB` : le HUD se mélange en lumière linéaire, une
/// valeur sRGB passée telle quelle ressortirait délavée.
pub const fn rgb(hex: u32, alpha: f32) -> Color {
    const fn lin(v: u32) -> f32 {
        // Approximation de la courbe sRGB (puissance 2,2 évaluable en `const`).
        let c = (v & 0xFF) as f32 / 255.0;
        c * (c * (c * 0.305_306 + 0.682_171_1) + 0.012_522_9)
    }
    [lin(hex >> 16), lin(hex >> 8), lin(hex), alpha]
}

pub const TEXT: Color = rgb(0xF2F5FA, 1.0);
pub const MUTED: Color = rgb(0x9AA8BC, 1.0);
pub const ORANGE: Color = rgb(0xFF8A1F, 1.0);
pub const AMBER: Color = rgb(0xFFC65A, 1.0);
pub const CYAN: Color = rgb(0x5CC8FF, 1.0);
pub const GREEN: Color = rgb(0x62E58A, 1.0);
pub const RED: Color = rgb(0xFF4A3D, 1.0);

/// Marge entre l'affichage et le bord de l'écran.
pub const MARGIN: f32 = 28.0;
/// Hauteur des panneaux du bas.
const DOCK_H: f32 = 92.0;
/// Graisse des titres et des grands chiffres.
const BOLD: f32 = 0.12;

pub fn fade(c: Color, alpha: f32) -> Color {
    [c[0], c[1], c[2], c[3] * alpha]
}

/// Panneau standard : verre sombre, coins coupés, liseré fin.
pub fn plate(r: &mut Renderer, x: f32, y: f32, w: f32, h: f32, alpha: f32) {
    let ui = r.ui();
    ui.push_glow(x, y + 3.0, w, h, 6.0, 14.0, rgb(0x000000, 0.35 * alpha));
    ui.push_panel(
        x,
        y,
        w,
        h,
        &Panel {
            radius: (h * 0.22).min(16.0),
            bevel: true,
            top: rgb(0x1A2432, 0.80 * alpha),
            bottom: rgb(0x080C13, 0.86 * alpha),
            border: rgb(0x8FB4DC, 0.22 * alpha),
            border_width: 1.2,
        },
    );
}

/// Texte à chasse variable centré sur `cx`.
pub fn centered(r: &mut Renderer, cx: f32, y: f32, scale: f32, color: Color, weight: f32, text: &str) {
    let w = r.ui().label_width(scale, text);
    r.ui().push_label(cx - w * 0.5, y, scale, color, weight, text);
}

/// Texte à chasse variable aligné à droite sur `right`.
pub fn right_aligned(r: &mut Renderer, right: f32, y: f32, scale: f32, color: Color, weight: f32, text: &str) {
    let w = r.ui().label_width(scale, text);
    r.ui().push_label(right - w, y, scale, color, weight, text);
}

/// Jauge arrondie, remplie à `ratio`, avec dégradé et reflet.
pub fn gauge(r: &mut Renderer, x: f32, y: f32, w: f32, h: f32, ratio: f32, color: Color) {
    let ui = r.ui();
    let flat = |c| Panel::flat(h * 0.5, c);
    ui.push_panel(x, y, w, h, &flat(rgb(0x000000, 0.55 * color[3])));
    let fill = w * ratio.clamp(0.0, 1.0);
    if fill >= 1.0 {
        let dark = [color[0] * 0.55, color[1] * 0.55, color[2] * 0.55, color[3]];
        ui.push_panel(x, y, fill.max(h), h, &Panel { top: color, bottom: dark, ..flat(color) });
    }
}

/// Jauge découpée en crans (santé, armure, blindage de véhicule).
#[allow(clippy::too_many_arguments)]
fn notched(r: &mut Renderer, x: f32, y: f32, w: f32, h: f32, ratio: f32, notches: u32, color: Color) {
    let gap = 3.0;
    let step = (w + gap) / notches as f32;
    for i in 0..notches {
        let full = (ratio * notches as f32 - i as f32).clamp(0.0, 1.0);
        gauge(r, x + i as f32 * step, y, step - gap, h, full, color);
    }
}

/// Santé et armure, en bas à gauche.
pub fn vitals(r: &mut Renderer, x: f32, bottom: f32, health: i32, max: i32, armor: i32, now: f32) {
    let (w, y) = (430.0, bottom - DOCK_H);
    plate(r, x, y, w, DOCK_H, 1.0);
    let hp = health.max(0);
    let hp_color = match hp {
        0..=25 => {
            let beat = 0.72 + 0.28 * (now * 9.0).sin();
            [RED[0], RED[1] * beat, RED[2] * beat, 1.0]
        }
        26..=50 => AMBER,
        _ => TEXT,
    };
    let bar = |low: Color, full: Color, t: f32| std::array::from_fn(|i| low[i] + (full[i] - low[i]) * t);
    let ratio = (hp as f32 / max.max(1) as f32).clamp(0.0, 1.0);
    let hp_bar: Color = if hp > max { CYAN } else { bar(RED, GREEN, ((ratio - 0.2) / 0.5).clamp(0.0, 1.0)) };
    let armor_ratio = (armor as f32 / 200.0).clamp(0.0, 1.0);
    let half = w * 0.56;
    for (left, span, icon, tint, value, color, ratio, notches, bar) in [
        (x + 20.0, half - 34.0, Icon::Health, hp_bar, hp, hp_color, ratio, 10, hp_bar),
        (x + half + 12.0, w - half - 32.0, Icon::Shield, CYAN, armor, if armor > 0 { TEXT } else { MUTED }, armor_ratio, 8, CYAN),
    ] {
        r.ui().push_icon(icon, left + 17.0, y + 37.0, 34.0, 0.0, tint);
        r.ui().push_label(left + 46.0, y + 12.0, 6.2, color, BOLD, &value.to_string());
        notched(r, left, y + 70.0, span, 7.0, ratio, notches, bar);
    }
    r.push_rect(x + half, y + 18.0, 1.2, DOCK_H - 36.0, rgb(0x8FB4DC, 0.20));
}

/// Arme en main et munitions, en bas à droite. `drop` et `alpha` animent
/// le changement d'arme.
#[allow(clippy::too_many_arguments)]
pub fn weapon(r: &mut Renderer, right: f32, bottom: f32, slot: u8, name: &str, ammo: Option<i32>, now: f32, (drop, alpha): (f32, f32)) {
    let (w, y) = (360.0, bottom - DOCK_H + drop);
    let x = right - w;
    plate(r, x, y, w, DOCK_H, alpha);
    let low = ammo.is_some_and(|n| n < 5);
    let blink = if low { 0.65 + 0.35 * (now * 14.0).sin() } else { 1.0 };
    let tint = weapon_tint(slot);
    r.ui().push_icon(Icon::weapon(slot), x + 64.0, y + 35.0, 74.0, 0.0, fade(tint, alpha));
    r.ui().push_label(x + 24.0, y + 68.0, 1.9, fade(MUTED, alpha), 0.05, &name.to_uppercase());
    let color = if low { RED } else { TEXT };
    match ammo {
        Some(n) => right_aligned(r, right - 24.0, y + 6.0, 7.0, fade(color, alpha * blink), BOLD, &n.to_string()),
        None => right_aligned(r, right - 24.0, y + 18.0, 2.6, fade(MUTED, alpha), 0.05, "MELEE"),
    }
}

/// Teinte propre à chaque arme (icône, réticule).
pub fn weapon_tint(slot: u8) -> Color {
    match slot {
        2 => rgb(0xFFF0CC, 1.0),
        3 => rgb(0xFFC96B, 1.0),
        4 => rgb(0xFFAA4A, 1.0),
        5 => rgb(0xFF8A55, 1.0),
        6 => rgb(0x8CDCFF, 1.0),
        7 => rgb(0xFF6BA8, 1.0),
        8 => rgb(0x6BE0FF, 1.0),
        9 => rgb(0x7CFF9A, 1.0),
        _ => TEXT,
    }
}

/// Armes possédées, en bas au centre : icône, touche et munitions.
pub fn weapon_strip(r: &mut Renderer, cx: f32, bottom: f32, owned: u32, ammo: &[i32], active: u8) {
    let slots: Vec<u8> = (1..=9).filter(|s| owned & (1 << s) != 0).collect();
    let (w, h, gap) = (62.0, 54.0, 6.0);
    let total = slots.len() as f32 * (w + gap) - gap;
    for (i, &slot) in slots.iter().enumerate() {
        let x = cx - total * 0.5 + i as f32 * (w + gap);
        let on = slot == active;
        let y = bottom - h - if on { 6.0 } else { 0.0 };
        let left = ammo.get(slot as usize).copied().unwrap_or(0);
        let empty = slot != 1 && left <= 0;
        let (top, low) = if on { (rgb(0x5A3A12, 0.88), rgb(0x1C1208, 0.90)) } else { (rgb(0x151D29, 0.62), rgb(0x080C13, 0.66)) };
        let border = if on { ORANGE } else { rgb(0x8FB4DC, 0.16) };
        r.ui().push_panel(x, y, w, h, &Panel { radius: 9.0, bevel: true, top, bottom: low, border, border_width: if on { 1.8 } else { 1.0 } });
        let tint = if empty { fade(RED, 0.55) } else { fade(weapon_tint(slot), if on { 1.0 } else { 0.72 }) };
        r.ui().push_icon(Icon::weapon(slot), x + w * 0.5, y + 20.0, 34.0, 0.0, tint);
        r.ui().push_label(x + 7.0, y + 36.0, 1.7, if on { AMBER } else { MUTED }, 0.05, &slot.to_string());
        if slot != 1 {
            right_aligned(r, x + w - 8.0, y + 36.0, 1.7, if empty { RED } else { TEXT }, 0.05, &left.to_string());
        }
    }
}

/// Score et chrono d'arène, en haut au centre.
pub fn score(r: &mut Renderer, cx: f32, (frags, limit, deaths): (u32, u32, u32), time: f32) {
    let (w, h, y) = (430.0, 62.0, 18.0);
    plate(r, cx - w * 0.5, y, w, h, 1.0);
    let total = time.max(0.0) as i32;
    let color = match total {
        0..=30 => RED,
        31..=60 => AMBER,
        _ => TEXT,
    };
    centered(r, cx, y + 13.0, 4.4, color, BOLD, &format!("{}:{:02}", total / 60, total % 60));
    for (side, icon, tint, value, label) in [
        (-1.0, Icon::Crosshair, AMBER, frags.to_string(), format!("OF {limit}")),
        (1.0, Icon::Skull, MUTED, deaths.to_string(), "DEATHS".to_string()),
    ] {
        let at = cx + side * 150.0;
        r.ui().push_icon(icon, at - 38.0, y + 31.0, 26.0, 0.0, tint);
        r.ui().push_label(at - 16.0, y + 10.0, 3.0, TEXT, BOLD, &value);
        r.ui().push_label(at - 16.0, y + 39.0, 1.6, MUTED, 0.03, &label);
    }
}

/// Étiquettes (icône, texte, couleur) alignées et centrées sur `cx`.
pub fn chips(r: &mut Renderer, cx: f32, y: f32, items: &[(Option<Icon>, String, Color)]) {
    let (scale, h, pad, gap) = (2.1, 34.0, 13.0, 8.0);
    let widths: Vec<f32> = items
        .iter()
        .map(|(icon, text, _)| r.ui().label_width(scale, text) + pad * 2.0 + if icon.is_some() { 27.0 } else { 0.0 })
        .collect();
    let mut x = cx - (widths.iter().sum::<f32>() + gap * (items.len().max(1) - 1) as f32) * 0.5;
    for ((icon, text, color), w) in items.iter().zip(widths) {
        plate(r, x, y, w, h, color[3]);
        let mut tx = x + pad;
        if let Some(icon) = icon {
            r.ui().push_icon(*icon, tx + 9.0, y + h * 0.5, 20.0, 0.0, *color);
            tx += 27.0;
        }
        r.ui().push_label(tx, y + 8.5, scale, *color, 0.05, text);
        x += w + gap;
    }
}

/// Invite « touche : action », centrée sur `cx`. `text` suit la forme
/// `TOUCHE: ACTION` ; plusieurs invites se séparent par quatre espaces.
pub fn prompts(r: &mut Renderer, cx: f32, y: f32, text: &str) {
    let scale = 2.0;
    let parts: Vec<(&str, &str)> =
        text.split("    ").map(|p| p.split_once(": ").unwrap_or(("", p))).map(|(k, v)| (k.trim(), v.trim())).collect();
    let width = |r: &mut Renderer, (k, v): (&str, &str)| {
        let key = if k.is_empty() { 0.0 } else { r.ui().label_width(scale, k) + 20.0 + 10.0 };
        key + r.ui().label_width(scale, v)
    };
    let gap = 30.0;
    let total = parts.iter().map(|&p| width(r, p)).sum::<f32>() + gap * (parts.len() - 1) as f32;
    let mut x = cx - total * 0.5;
    plate(r, x - 16.0, y - 11.0, total + 32.0, 38.0, 1.0);
    for (k, v) in parts {
        if !k.is_empty() {
            x += key_cap(r, x, y - 5.0, scale, k) + 10.0;
        }
        r.ui().push_label(x, y, scale, TEXT, 0.03, v);
        x += r.ui().label_width(scale, v) + gap;
    }
}

/// Touche de clavier dessinée ; renvoie sa largeur.
pub fn key_cap(r: &mut Renderer, x: f32, y: f32, scale: f32, key: &str) -> f32 {
    let w = r.ui().label_width(scale, key) + 10.0 * scale;
    let h = 13.0 * scale;
    r.ui().push_panel(
        x,
        y,
        w,
        h,
        &Panel {
            radius: 2.6 * scale,
            bevel: false,
            top: rgb(0x46566C, 0.95),
            bottom: rgb(0x243040, 0.95),
            border: rgb(0xB8CCE4, 0.45),
            border_width: 1.0,
        },
    );
    r.ui().push_label(x + 5.0 * scale, y + 2.5 * scale, scale, AMBER, 0.05, key);
    w
}

/// Boussole : bande de 180° autour du cap `yaw` (degrés, 0 = est, 90 =
/// nord), avec la direction `target` de la zone sûre.
pub fn compass(r: &mut Renderer, cx: f32, y: f32, yaw: f32, target: Option<f32>) {
    let (w, h) = (620.0, 40.0);
    plate(r, cx - w * 0.5, y, w, h, 0.9);
    let place = |angle: f32| {
        let diff = (yaw - angle + 180.0).rem_euclid(360.0) - 180.0;
        let edge = 1.0 - (diff.abs() / 90.0);
        (edge > 0.03).then(|| (cx + diff / 90.0 * (w * 0.5 - 14.0), (edge * 3.0).min(1.0)))
    };
    for tick in (0..360).step_by(15) {
        let Some((x, a)) = place(tick as f32) else { continue };
        let name = match tick {
            0 => "E",
            45 => "NE",
            90 => "N",
            135 => "NW",
            180 => "W",
            225 => "SW",
            270 => "S",
            315 => "SE",
            _ => "",
        };
        if name.is_empty() {
            r.ui().push_line([x, y + 15.0], [x, y + 24.0], 1.5, fade(MUTED, a * 0.7));
        } else if tick % 90 == 0 {
            centered(r, x, y + 9.0, 2.7, fade(if tick == 90 { ORANGE } else { TEXT }, a), BOLD, name);
        } else {
            centered(r, x, y + 13.0, 1.6, fade(MUTED, a), 0.0, name);
        }
    }
    r.ui().push_icon(Icon::Cursor, cx, y + h + 3.0, 12.0, 0.0, TEXT);
    if let Some((x, a)) = target.and_then(place) {
        r.ui().push_icon(Icon::Diamond, x, y + 1.0, 15.0, 0.0, fade(AMBER, a));
    }
}

/// Ligne du fil des éliminations ; renvoie sa hauteur avec l'espacement.
pub fn kill_row(r: &mut Renderer, right: f32, y: f32, killer: (&str, Color), cause: (Option<Icon>, &str), victim: (&str, Color), alpha: f32) -> f32 {
    let (scale, h) = (1.9, 32.0);
    let (kw, vw) = (r.ui().label_width(scale, killer.0), r.ui().label_width(scale, victim.0));
    let mid = if cause.0.is_some() { 36.0 } else { r.ui().label_width(1.5, cause.1) };
    let w = kw + vw + mid + 24.0 + 28.0;
    let x = right - w;
    plate(r, x, y, w, h, alpha * 0.92);
    r.ui().push_label(x + 14.0, y + 9.0, scale, fade(killer.1, alpha), 0.05, killer.0);
    let at = x + 14.0 + kw + 12.0;
    match cause.0 {
        Some(icon) => r.ui().push_icon(icon, at + 18.0, y + h * 0.5, 30.0, 0.0, fade(AMBER, alpha)),
        None => r.ui().push_label(at, y + 11.0, 1.5, fade(AMBER, alpha), 0.0, cause.1),
    }
    r.ui().push_label(at + mid + 12.0, y + 9.0, scale, fade(victim.1, alpha), 0.05, victim.0);
    h + 6.0
}

/// Message sur fond assombri, barre de couleur à gauche (ramassages, chat).
pub fn notice(r: &mut Renderer, x: f32, y: f32, scale: f32, accent: Color, text: &str, alpha: f32) -> f32 {
    let (w, h) = (r.ui().label_width(scale, text) + 15.0 * scale, 15.0 * scale);
    plate(r, x, y, w, h, alpha * 0.9);
    r.ui().push_panel(x + 3.0 * scale, y + h * 0.25, 1.4 * scale, h * 0.5, &Panel::flat(scale, fade(accent, alpha)));
    r.ui().push_label(x + 7.5 * scale, y + 3.6 * scale, scale, fade(TEXT, alpha), 0.03, text);
    h
}

/// Tableau de bord d'un véhicule : compte-tours, vitesse et blindage.
pub fn dashboard(r: &mut Renderer, cx: f32, cy: f32, (speed, top): (f32, f32), hull: f32, ground: &str) {
    use std::f32::consts::{FRAC_PI_4, PI};
    let (from, to, radius) = (PI - FRAC_PI_4, 2.0 * PI + FRAC_PI_4, 74.0);
    r.ui().push_glow(cx - 40.0, cy - 40.0, 80.0, 80.0, 40.0, 60.0, rgb(0x000000, 0.55));
    let arc = |t: f32| from + (to - from) * t;
    r.ui().push_arc(cx, cy, radius, 8.0, from, to, rgb(0x0A0F17, 0.75));
    let t = (speed.abs() / top).clamp(0.0, 1.0);
    if t > 0.01 {
        let hot: Color = std::array::from_fn(|i| CYAN[i] + (ORANGE[i] - CYAN[i]) * t * t);
        r.ui().push_arc(cx, cy, radius, 8.0, from, arc(t), hot);
    }
    for k in 0..=10 {
        let (s, c) = arc(k as f32 / 10.0).sin_cos();
        let inner = if k % 5 == 0 { 54.0 } else { 60.0 };
        r.ui().push_line([cx + c * inner, cy + s * inner], [cx + c * 65.0, cy + s * 65.0], 1.8, fade(TEXT, 0.7));
    }
    // (1 m = 4 unités, et le jeu se déroule dix fois plus vite que nature.)
    centered(r, cx, cy - 20.0, 5.0, TEXT, BOLD, &format!("{:.0}", speed.abs() * 0.09));
    centered(r, cx, cy + 20.0, 1.5, MUTED, 0.0, "KM/H");
    centered(r, cx, cy + 42.0, 1.5, AMBER, 0.05, ground);
    notched(r, cx - 62.0, cy + 66.0, 124.0, 7.0, hull, 8, if hull < 0.35 { RED } else { GREEN });
}

/// Cadre coloré qui s'estompe vers l'intérieur, sur `thick` unités. Un
/// poids par bord : haut, droite, bas, gauche.
pub fn edges(r: &mut Renderer, w: f32, h: f32, thick: f32, color: Color, weights: [f32; 4]) {
    let clear = fade(color, 0.0);
    for (i, weight) in weights.into_iter().enumerate() {
        if weight <= 0.004 {
            continue;
        }
        let c = fade(color, weight);
        // Coins coupés en biais : les bords voisins se rejoignent sans surépaisseur.
        let quad = match i {
            0 => [[0.0, 0.0], [w, 0.0], [w - thick, thick], [thick, thick]],
            1 => [[w, 0.0], [w, h], [w - thick, h - thick], [w - thick, thick]],
            2 => [[w, h], [0.0, h], [thick, h - thick], [w - thick, h - thick]],
            _ => [[0.0, h], [0.0, 0.0], [thick, thick], [thick, h - thick]],
        };
        r.ui().push_quad(quad, [c, c, clear, clear]);
    }
}

/// Cadre complet (cf. [`edges`]).
pub fn frame_flash(r: &mut Renderer, w: f32, h: f32, thick: f32, color: Color) {
    edges(r, w, h, thick, color, [1.0; 4]);
}

/// Quatre traits obliques autour du réticule (touche ou élimination).
pub fn hit_cross(r: &mut Renderer, cx: f32, cy: f32, inner: f32, len: f32, thickness: f32, color: Color) {
    for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let at = |d: f32| [cx + sx * d, cy + sy * d];
        r.ui().push_line(at(inner), at(inner + len), thickness + 2.0, fade(rgb(0x000000, 0.55), color[3]));
        r.ui().push_line(at(inner), at(inner + len), thickness, color);
    }
}

/// Deux colonnes « libellé, valeur » dans un panneau ; renvoie sa hauteur.
pub fn table(r: &mut Renderer, x: f32, y: f32, w: f32, rows: &[(String, String, Color)]) -> f32 {
    let (scale, line) = (2.0, 27.0);
    let h = rows.len() as f32 * line + 18.0;
    plate(r, x, y, w, h, 1.0);
    for (i, (label, value, color)) in rows.iter().enumerate() {
        let ty = y + 15.0 + i as f32 * line;
        r.ui().push_label(x + 16.0, ty, scale, *color, 0.03, label);
        right_aligned(r, x + w - 16.0, ty, scale, TEXT, 0.05, value);
    }
    h
}

/// Grand titre sur une bande qui s'efface vers les côtés.
pub fn banner(r: &mut Renderer, w: f32, y: f32, scale: f32, color: Color, text: &str, sub: &str) {
    let h = 13.0 * scale + if sub.is_empty() { 0.0 } else { 34.0 };
    let (dark, clear) = (rgb(0x000000, 0.72), rgb(0x000000, 0.0));
    let (mid, top) = (w * 0.5, y - 2.5 * scale);
    for (a, b, ca, cb) in [(0.0, mid, clear, dark), (mid, w, dark, clear)] {
        r.ui().push_quad([[a, top], [b, top], [b, top + h], [a, top + h]], [ca, cb, cb, ca]);
        for ly in [top, top + h] {
            let (la, lb) = (fade(color, ca[3]), fade(color, cb[3]));
            r.ui().push_quad([[a, ly], [b, ly], [b, ly + 2.0], [a, ly + 2.0]], [la, lb, lb, la]);
        }
    }
    centered(r, mid, y, scale, color, BOLD, text);
    if !sub.is_empty() {
        centered(r, mid, y + 9.5 * scale, 2.3, TEXT, 0.03, sub);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_colors_are_linearised() {
        assert_eq!(rgb(0xFFFFFF, 0.5)[3], 0.5);
        assert!((rgb(0xFFFFFF, 1.0)[0] - 1.0).abs() < 1e-3);
        // Gris moyen écran = 21,6 % de lumière.
        assert!((rgb(0x808080, 1.0)[1] - 0.216).abs() < 0.01);
        assert_eq!(rgb(0xFF0000, 1.0)[2], 0.0);
    }
}
