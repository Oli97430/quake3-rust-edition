//! Logo « Q3 RUST ARENA », dessiné par le moteur vectoriel : net à toute
//! taille, aucune image à distribuer.

use crate::hud::{rgb, AMBER, ORANGE, TEXT};
use q3_renderer::text::Panel;
use q3_renderer::Renderer;

/// Hauteur du logo à l'échelle 1.
pub const HEIGHT: f32 = 132.0;

/// Dessine le logo, coin haut-gauche en `(x, y)`.
pub fn draw(r: &mut Renderer, x: f32, y: f32, scale: f32) {
    let s = scale;
    let ui = r.ui();
    // Blason : plaque orange aux coins coupés, « Q3 » en réserve.
    let (bw, bh) = (170.0 * s, HEIGHT * s);
    ui.push_glow(x, y, bw, bh, 20.0 * s, 46.0 * s, rgb(0xFF7A12, 0.30));
    ui.push_panel(
        x,
        y,
        bw,
        bh,
        &Panel {
            radius: 26.0 * s,
            bevel: true,
            top: AMBER,
            bottom: rgb(0xE85A08, 1.0),
            border: rgb(0xFFE9C2, 0.85),
            border_width: 2.0 * s,
        },
    );
    let text = 9.8 * s;
    let w = ui.label_width(text, "Q3");
    ui.push_label(x + (bw - w) * 0.5, y + 27.0 * s, text, rgb(0x1A0D04, 1.0), 0.12, "Q3");
    // Nom, puis ligne « ARENA » espacée entre deux filets.
    let tx = x + bw + 26.0 * s;
    let big = 11.6 * s;
    let w = ui.label_width(big, "RUST");
    ui.push_label(tx + 3.0 * s, y - 1.0 * s, big, rgb(0x000000, 0.6), 0.16, "RUST");
    ui.push_label(tx, y - 4.0 * s, big, TEXT, 0.16, "RUST");
    let small = 3.2 * s;
    let spacing = 15.0 * s;
    let word: f32 = "ARENA".chars().map(|c| ui.label_width(small, &c.to_string()) + spacing).sum::<f32>() - spacing;
    let rule = (w - word) * 0.5 - 12.0 * s;
    let ly = y + 104.0 * s;
    for at in [tx, tx + w - rule] {
        ui.push_panel(at, ly + 11.0 * s, rule, 3.0 * s, &Panel::flat(1.5 * s, ORANGE));
    }
    let mut at = tx + (w - word) * 0.5;
    for ch in "ARENA".chars() {
        let letter = ch.to_string();
        ui.push_label(at, ly, small, AMBER, 0.1, &letter);
        at += ui.label_width(small, &letter) + spacing;
    }
}
