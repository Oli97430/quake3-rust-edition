//! Textures vectorielles (`.q3v`) : un maillage de triangles dont les couleurs
//! fondent d'un sommet à l'autre, redessiné en image au chargement.
//!
//! Seuls les sommets sont enregistrés ; le maillage de Delaunay est recalculé
//! ici. Écrites par `tools/vector_texture.py`, qui documente le format.

use std::io::Read;

use crate::Image;

const NONE: u32 = u32::MAX;
const CELL: usize = 16;
const STEP: [f32; 4] = [3.0, 5.0, 5.0, 6.0];
const MAX_SIDE: usize = 4096;

/// Rend `None` si le fichier est abîmé.
pub fn decode(bytes: &[u8]) -> Option<Image> {
    let head = bytes.get(..13)?;
    if &head[..4] != b"Q3V1" {
        return None;
    }
    let w = u16::from_le_bytes([head[4], head[5]]) as usize;
    let h = u16::from_le_bytes([head[6], head[7]]) as usize;
    let n = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
    let channels = head[12] as usize;
    if !(2..=MAX_SIDE).contains(&w) || !(2..=MAX_SIDE).contains(&h) || n < 4 || n > w * h || !(3..=4).contains(&channels) {
        return None;
    }
    let mut body = Vec::new();
    let limit = n * (channels + 1) + w * h / 255 + 1;
    flate2::read::ZlibDecoder::new(&bytes[13..]).take(limit as u64).read_to_end(&mut body).ok()?;

    // Sommets, dans l'ordre de lecture.
    let mut at = 0;
    let mut next = 0usize;
    let mut xy = Vec::with_capacity(n);
    for _ in 0..n {
        let mut gap = 0usize;
        loop {
            let b = *body.get(at)?;
            at += 1;
            gap += b as usize;
            if b < 255 {
                break;
            }
        }
        if gap == 0 {
            return None;
        }
        next += gap;
        if next > w * h {
            return None;
        }
        xy.push([(next - 1) % w, (next - 1) / w]);
    }
    let planes = body.get(at..at + n * channels)?;
    let colors = unpredict(&xy, planes, channels, w, h);
    let points: Vec<[i64; 2]> = xy.iter().map(|&p| jitter(p, w, h)).collect();
    let tris = delaunay(&xy, &points, w, h)?;
    let pixels = draw(&points, &tris, &colors, w, h);
    let has_alpha = channels == 4 && pixels.chunks_exact(4).any(|p| p[3] < 255);
    Some(Image { width: w as u32, height: h as u32, pixels: pixels.into(), has_alpha })
}

/// Position en 64es de pixel, décalée par un hachage : jamais quatre points
/// cocycliques, donc un seul maillage possible.
fn jitter([x, y]: [usize; 2], w: usize, h: usize) -> [i64; 2] {
    let mut k = ((x as u64 * 73_856_093) ^ (y as u64 * 19_349_663)) & 0xFFFF_FFFF;
    k = ((k ^ (k >> 13)) * 1_274_126_177) & 0xFFFF_FFFF;
    k ^= k >> 16;
    let jx = if x == 0 || x == w - 1 { 0 } else { (k & 31) as i64 - 16 };
    let jy = if y == 0 || y == h - 1 { 0 } else { ((k >> 8) & 31) as i64 - 16 };
    [x as i64 * 64 + jx, y as i64 * 64 + jy]
}

/// Chaque couleur est un écart à la moyenne des trois plus proches sommets
/// déjà lus. Rend du RGBA flottant.
fn unpredict(xy: &[[usize; 2]], planes: &[u8], channels: usize, w: usize, h: usize) -> Vec<[f32; 4]> {
    let n = xy.len();
    let (cw, ch) = (w / CELL + 1, h / CELL + 1);
    let mut cells: Vec<Vec<u32>> = vec![Vec::new(); cw * ch];
    let mut q: Vec<[i32; 4]> = Vec::with_capacity(n);
    for (i, &[x, y]) in xy.iter().enumerate() {
        let (cx, cy) = (x / CELL, y / CELL);
        let mut best = [(u64::MAX, 0usize); 3];
        for v in cy.saturating_sub(1)..=cy {
            for u in cx.saturating_sub(1)..(cx + 2).min(cw) {
                for &j in &cells[v * cw + u] {
                    let p = xy[j as usize];
                    let d = (p[0].abs_diff(x).pow(2) + p[1].abs_diff(y).pow(2)) as u64;
                    let key = (d << 24) + u64::from(j);
                    if key < best[2].0 {
                        best[2] = (key, j as usize);
                        best.sort_unstable();
                    }
                }
            }
        }
        let near = best.iter().filter(|b| b.0 != u64::MAX).count() as i32;
        let mut c = [0i32; 4];
        for (k, c) in c.iter_mut().enumerate().take(channels) {
            let guess = if near > 0 {
                let sum: i32 = best[..near as usize].iter().map(|b| q[b.1][k]).sum();
                (2 * sum + near).div_euclid(2 * near)
            } else {
                q.last().map_or(0, |p| p[k])
            };
            let z = i32::from(planes[k * n + i]);
            *c = guess + ((z >> 1) ^ -(z & 1));
        }
        q.push(c);
        cells[cy * cw + cx].push(i as u32);
    }
    q.iter()
        .map(|c| {
            let v: [f32; 4] = std::array::from_fn(|k| c[k] as f32 * STEP[k]);
            let r = v[0] + v[2] / 0.713;
            let b = v[0] + v[1] / 0.564;
            let g = (v[0] - 0.299 * r - 0.114 * b) / 0.587;
            [r, g, b, if channels == 4 { v[3] } else { 255.0 }]
        })
        .collect()
}

fn orient(a: [i64; 2], b: [i64; 2], c: [i64; 2]) -> i64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// `p` est-il strictement dans le cercle passant par a, b, c (sens direct) ?
fn in_circle(a: [i64; 2], b: [i64; 2], c: [i64; 2], p: [i64; 2]) -> bool {
    let d = |q: [i64; 2]| [q[0] - p[0], q[1] - p[1]];
    let (a, b, c) = (d(a), d(b), d(c));
    let sq = |q: [i64; 2]| q[0] * q[0] + q[1] * q[1];
    let cross = |u: [i64; 2], v: [i64; 2]| u[0] * v[1] - u[1] * v[0];
    let terms = [(sq(a), cross(b, c)), (sq(b), cross(c, a)), (sq(c), cross(a, b))];
    // Les flottants suffisent presque toujours ; entiers exacts si c'est serré.
    let (mut det, mut size) = (0.0f64, 0.0f64);
    for (s, x) in terms {
        let t = s as f64 * x as f64;
        det += t;
        size += t.abs();
    }
    if det.abs() > size * 1e-14 {
        return det > 0.0;
    }
    terms.iter().map(|&(s, x)| i128::from(s) * i128::from(x)).sum::<i128>() > 0
}

/// Maillage de Delaunay par insertion (Bowyer-Watson).
fn delaunay(xy: &[[usize; 2]], p: &[[i64; 2]], w: usize, h: usize) -> Option<Vec<[u32; 3]>> {
    let n = xy.len();
    let find = |c: [usize; 2]| xy.binary_search_by_key(&(c[1], c[0]), |q| (q[1], q[0])).ok();
    let corners = [find([0, 0])?, find([w - 1, 0])?, find([w - 1, h - 1])?, find([0, h - 1])?];
    let [a, b, c, d] = corners.map(|i| i as u32);
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(2 * n);
    // `near[t][k]` : triangle de l'autre côté de l'arête k → k+1.
    let mut near: Vec<[u32; 3]> = Vec::with_capacity(2 * n);
    tris.extend([[a, b, c], [a, c, d]]);
    near.extend([[NONE, NONE, 1], [0, NONE, NONE]]);

    // Insertion par cases en zigzag : chaque point est près du précédent.
    let mut order: Vec<u32> = (0..n as u32).filter(|i| !corners.contains(&(*i as usize))).collect();
    order.sort_by_key(|&i| {
        let [x, y] = xy[i as usize];
        let (cx, cy) = (x / CELL, y / CELL);
        (cy, if cy % 2 == 0 { cx } else { usize::MAX - cx })
    });
    let mut mark: Vec<u32> = vec![NONE; 2];
    let (mut hole, mut rim): (Vec<u32>, Vec<(u32, u32, u32)>) = (Vec::new(), Vec::new());
    let mut fresh: Vec<(u32, u32, u32)> = Vec::new();
    let mut at = 0usize;
    for i in order {
        let q = p[i as usize];
        // Marche vers le triangle qui contient le point.
        let mut steps = 0;
        while let Some(k) = (0..3).find(|&k| {
            near[at][k] != NONE && orient(p[tris[at][k] as usize], p[tris[at][(k + 1) % 3] as usize], q) < 0
        }) {
            at = near[at][k] as usize;
            steps += 1;
            if steps > tris.len() {
                return None;
            }
        }
        // Trou : tous les triangles dont le cercle contient le point.
        hole.clear();
        rim.clear();
        hole.push(at as u32);
        mark[at] = i;
        let mut k = 0;
        while k < hole.len() {
            let t = hole[k] as usize;
            k += 1;
            for e in 0..3 {
                let (u, v, o) = (tris[t][e], tris[t][(e + 1) % 3], near[t][e]);
                if o != NONE {
                    if mark[o as usize] == i {
                        continue;
                    }
                    let [x, y, z] = tris[o as usize].map(|j| p[j as usize]);
                    if in_circle(x, y, z, q) {
                        mark[o as usize] = i;
                        hole.push(o);
                        continue;
                    }
                }
                rim.push((u, v, o));
            }
        }
        fresh.clear();
        for &(u, v, o) in &rim {
            if orient(p[u as usize], p[v as usize], q) == 0 {
                continue; // point posé sur le bord de l'image
            }
            let id = hole.pop().unwrap_or_else(|| {
                tris.push([0; 3]);
                near.push([NONE; 3]);
                mark.push(NONE);
                tris.len() as u32 - 1
            });
            tris[id as usize] = [u, v, i];
            near[id as usize] = [o, NONE, NONE];
            if o != NONE {
                let e = (0..3).find(|&e| tris[o as usize][e] == v && tris[o as usize][(e + 1) % 3] == u)?;
                near[o as usize][e] = id;
            }
            fresh.push((u, v, id));
        }
        for &(_, v, id) in &fresh {
            if let Some(&(_, _, other)) = fresh.iter().find(|f| f.0 == v) {
                near[id as usize][1] = other;
                near[other as usize][2] = id;
            }
        }
        at = fresh.first()?.2 as usize;
    }
    Some(tris)
}

fn draw(p: &[[i64; 2]], tris: &[[u32; 3]], colors: &[[f32; 4]], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    for t in tris {
        let [a, b, c] = t.map(|i| p[i as usize]);
        let area = orient(a, b, c);
        if area <= 0 {
            continue;
        }
        let [ca, cb, cc] = t.map(|i| glam::Vec4::from(colors[i as usize]));
        let inv = 1.0 / area as f32;
        let range = |k: usize, max: usize| {
            let lo = a[k].min(b[k]).min(c[k]);
            let hi = a[k].max(b[k]).max(c[k]);
            ((lo + 63) / 64, (hi / 64).min(max as i64 - 1))
        };
        let ((x0, x1), (y0, y1)) = (range(0, w), range(1, h));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let q = [x * 64, y * 64];
                let (u, v) = (orient(b, c, q), orient(c, a, q));
                let s = area - u - v;
                if u < 0 || v < 0 || s < 0 {
                    continue;
                }
                let col = (ca * u as f32 + cb * v as f32 + cc * s as f32) * inv + 0.5;
                let at = (y as usize * w + x as usize) * 4;
                out[at..at + 4].copy_from_slice(&col.to_array().map(|f| f as u8));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dégradé, disque et transparence, écrits par `tools/vector_texture.py`.
    const SAMPLE: &[u8] = include_bytes!("testdata/sample.q3v");
    /// La même image, redessinée par l'outil (RGBA brut).
    const EXPECTED: &[u8] = include_bytes!("testdata/sample.rgba");

    #[test]
    fn draws_what_the_tool_drew() {
        let img = decode(SAMPLE).unwrap();
        assert_eq!((img.width, img.height), (96, 64));
        assert!(img.has_alpha);
        let worst = img.pixels.iter().zip(EXPECTED).map(|(a, b)| a.abs_diff(*b)).max();
        assert_eq!(img.pixels.len(), EXPECTED.len());
        assert!(worst <= Some(1), "écart {worst:?}");
    }

    #[test]
    fn mesh_covers_the_image_and_is_delaunay() {
        let (w, h) = (40, 30);
        let xy: Vec<[usize; 2]> = (0..w * h)
            .filter(|i| {
                let (x, y) = (i % w, i / w);
                i % 7 == 0 || ((x == 0 || x == w - 1) && (y == 0 || y == h - 1))
            })
            .map(|i| [i % w, i / w])
            .collect();
        let p: Vec<[i64; 2]> = xy.iter().map(|&q| jitter(q, w, h)).collect();
        let tris = delaunay(&xy, &p, w, h).unwrap();
        let area: i64 = tris.iter().map(|t| orient(p[t[0] as usize], p[t[1] as usize], p[t[2] as usize])).sum();
        assert_eq!(area, 2 * 64 * 64 * (w as i64 - 1) * (h as i64 - 1));
        for t in &tris {
            let [a, b, c] = t.map(|i| p[i as usize]);
            assert!(p.iter().all(|&q| !in_circle(a, b, c, q)));
        }
    }

    #[test]
    fn damaged_files_are_refused() {
        assert!(decode(b"").is_none());
        assert!(decode(&SAMPLE[..SAMPLE.len() / 2]).is_none());
        for i in 0..SAMPLE.len() {
            let mut bad = SAMPLE.to_vec();
            bad[i] ^= 0x55;
            let _ = decode(&bad); // ne doit pas paniquer
        }
    }
}
