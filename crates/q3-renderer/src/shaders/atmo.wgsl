// Atmosphère commune au ciel, au terrain et au décor des cartes terrain :
// cycle jour/nuit, brouillard de distance, mer de nuages accrochée aux
// pentes et brume dans les cirques.
//
// Fichier **préfixé** aux shaders qui s'en servent (cf. `concat!` côté
// Rust) : il ne déclare aucun uniforme, tout lui est passé en argument.

// Direction du soleil : celle de la caméra (`time_info.yzw`, cycle
// jour/nuit) si elle est renseignée, sinon `fallback` (soleil fixe).
fn atmo_sun(time_info: vec4<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let s = time_info.yzw;
    if (dot(s, s) > 0.01) {
        return normalize(s);
    }
    return normalize(fallback);
}

// 0 = nuit noire, 1 = plein jour. `sz` = hauteur du soleil (sin de l'élévation).
fn atmo_day(sz: f32) -> f32 {
    return smoothstep(-0.12, 0.22, sz);
}

// 1 au lever et au coucher, 0 le reste du temps.
fn atmo_dusk(sz: f32) -> f32 {
    return smoothstep(-0.14, 0.04, sz) * (1.0 - smoothstep(0.04, 0.38, sz));
}

// Couleur de la lumière directe : blanche à midi, orangée au ras de
// l'horizon, éteinte la nuit.
fn atmo_sun_color(sz: f32) -> vec3<f32> {
    let warm = mix(vec3<f32>(1.0, 0.42, 0.16), vec3<f32>(1.0, 0.95, 0.82), smoothstep(0.0, 0.38, sz));
    return warm * smoothstep(-0.05, 0.10, sz);
}

// Facteur de la lumière ambiante : clair de lune bleuté la nuit.
fn atmo_ambient(sz: f32) -> vec3<f32> {
    return mix(vec3<f32>(0.23, 0.30, 0.49), vec3<f32>(1.0, 1.0, 1.0), atmo_day(sz));
}

// Clair de lune reçu par une surface de normale `n` (lune à l'opposé du
// soleil, cf. `sky.wgsl`).
fn atmo_moon(sun: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let moon = normalize(vec3<f32>(-sun.x, -sun.y * 0.6 + 0.25, -sun.z));
    return vec3<f32>(0.16, 0.22, 0.36) * (max(dot(n, moon), 0.0) * smoothstep(0.0, 0.25, moon.z) * (1.0 - atmo_day(sun.z)));
}

// Teinte d'une couleur de ciel ou de brouillard donnée pour le plein jour.
fn atmo_sky(col: vec3<f32>, sz: f32) -> vec3<f32> {
    let lit = col * mix(vec3<f32>(0.030, 0.048, 0.105), vec3<f32>(1.0, 1.0, 1.0), atmo_day(sz));
    return lit + vec3<f32>(0.34, 0.13, 0.03) * atmo_dusk(sz) * 0.55;
}

// Hachage **entier** d'un point de grille. Le classique
// `fract(sin(dot(p, k)) * 43758.5)` n'est pas stable : le GPU n'évalue pas
// le même point au bit près depuis deux cellules voisines, et le bruit
// casse le long de la grille (nuages à bords droits).
fn atmo_hash(p: vec2<f32>) -> f32 {
    var h = bitcast<u32>(i32(floor(p.x))) * 0x27d4eb2du
          ^ (bitcast<u32>(i32(floor(p.y))) * 0x165667b1u + 0x9e3779b9u);
    h = (h ^ (h >> 15u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}

fn atmo_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(atmo_hash(i), atmo_hash(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(atmo_hash(i + vec2<f32>(0.0, 1.0)), atmo_hash(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

// Bruit de gradient (Perlin) ramené dans [0, 1]. Contrairement au
// bruit de valeur, ses lignes de niveau ne suivent pas la grille : un
// seuil dessus donne des masses arrondies, pas des rectangles.
fn atmo_perlin(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a00 = atmo_hash(i) * 6.2831853;
    let a10 = atmo_hash(i + vec2<f32>(1.0, 0.0)) * 6.2831853;
    let a01 = atmo_hash(i + vec2<f32>(0.0, 1.0)) * 6.2831853;
    let a11 = atmo_hash(i + vec2<f32>(1.0, 1.0)) * 6.2831853;
    let d00 = dot(vec2<f32>(cos(a00), sin(a00)), f);
    let d10 = dot(vec2<f32>(cos(a10), sin(a10)), f - vec2<f32>(1.0, 0.0));
    let d01 = dot(vec2<f32>(cos(a01), sin(a01)), f - vec2<f32>(0.0, 1.0));
    let d11 = dot(vec2<f32>(cos(a11), sin(a11)), f - vec2<f32>(1.0, 1.0));
    return 0.5 + 0.7 * mix(mix(d00, d10, u.x), mix(d01, d11, u.x), u.y);
}

// Bruit de nuage : deux octaves de gradient tournées l'une par rapport
// à l'autre, plus un grain fin bon marché.
fn atmo_cloud(p: vec2<f32>) -> f32 {
    let q = vec2<f32>(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8) * 2.3 + vec2<f32>(11.3, 4.9);
    return atmo_perlin(p) * 0.58 + atmo_perlin(q) * 0.30 + atmo_noise(q * 2.7) * 0.12;
}

// Ombre des nuages au sol : part de soleil qui passe (1 = ciel dégagé).
// Grandes masses (~1 km) qui dérivent avec le vent. Sans effet sur les
// cartes à l'échelle 1 (`scale` < 1,5).
fn atmo_cloud_shade(pos: vec2<f32>, t: f32, scale: f32) -> f32 {
    if (scale < 1.5) {
        return 1.0;
    }
    let p = pos * 0.00011 + vec2<f32>(t * 0.012, t * 0.007);
    let c = atmo_perlin(p) * 0.65 + atmo_perlin(p * 2.3 + vec2<f32>(11.0, 5.0)) * 0.35;
    return 1.0 - 0.50 * smoothstep(0.50, 0.66, c);
}

// Portion du segment caméra → point comprise entre les altitudes `z0` et
// `z1` : x = longueur dans la couche, y = paramètre [0, 1] de son milieu.
fn atmo_slab(cam: vec3<f32>, pos: vec3<f32>, z0: f32, z1: f32) -> vec2<f32> {
    let dz = pos.z - cam.z;
    var t0 = 0.0;
    var t1 = 1.0;
    if (abs(dz) < 0.01) {
        if (cam.z < z0 || cam.z > z1) {
            return vec2<f32>(0.0, 0.0);
        }
    } else {
        let ta = (z0 - cam.z) / dz;
        let tb = (z1 - cam.z) / dz;
        t0 = max(min(ta, tb), 0.0);
        t1 = min(max(ta, tb), 1.0);
    }
    return vec2<f32>(max(t1 - t0, 0.0) * distance(cam, pos), 0.5 * (t0 + t1));
}

// Brume d'une cuvette `bowl` (xy centre, z rayon, w plafond) sur le
// segment caméra → point : opacité optique ajoutée.
fn atmo_bowl(cam: vec3<f32>, pos: vec3<f32>, bowl: vec4<f32>, scale: f32, t: f32) -> f32 {
    if (bowl.z <= 0.0) {
        return 0.0;
    }
    let seg = atmo_slab(cam, pos, -100000.0, bowl.w);
    if (seg.x <= 0.0) {
        return 0.0;
    }
    let mid = mix(cam, pos, seg.y);
    let inside = 1.0 - smoothstep(bowl.z * 0.55, bowl.z, distance(mid.xy, bowl.xy));
    // Hors de la cuvette (presque toute l'île) : rien à calculer.
    if (inside <= 0.0) {
        return 0.0;
    }
    let wisps = 0.25 + 1.5 * atmo_cloud(mid.xy / (700.0 * scale) + vec2<f32>(t * 0.010, t * 0.006));
    // Plus dense au fond qu'au plafond.
    let low = clamp((bowl.w - min(mid.z, bowl.w)) / (190.0 * scale), 0.0, 1.0);
    return seg.x / (4200.0 * scale) * inside * wisps * low;
}

// Voile atmosphérique entre la caméra et `pos` : brouillard de distance,
// mer de nuages et brume des cirques. Renvoie `rgb` = lumière ajoutée,
// `a` = part de la couleur d'origine conservée :
// `couleur finale = couleur * a + rgb`. Linéaire, donc calculable par
// sommet pour les petits objets (décor) et par pixel pour le terrain.
//
// * `fog_color.a` : échelle des altitudes (1 = carte 1/10, 10 = réelle) ;
//   nuages et brume n'existent qu'à l'échelle réelle.
// * `fog_params` : x = début, y = fin, z = densité.
// * `m0..m2` : cuvettes à brume.
fn atmo_veil(
    cam: vec3<f32>,
    pos: vec3<f32>,
    t: f32,
    sun: vec3<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
) -> vec4<f32> {
    let scale = fog_color.a;
    let sz = sun.z;
    let view_dist = distance(cam, pos);
    var add = vec3<f32>(0.0, 0.0, 0.0);
    var keep = 1.0;
    if (scale > 1.5) {
        let veil = atmo_sky(vec3<f32>(0.93, 0.94, 0.96), sz);
        // Mer de nuages : couche entre 1 600 et 2 000 m, trouée par un
        // bruit lent qui dérive avec l'alizé.
        let seg = atmo_slab(cam, pos, 640.0 * scale, 800.0 * scale);
        if (seg.x > 0.0) {
            let mid = mix(cam, pos, seg.y);
            let q = mid.xy / (800.0 * scale) + vec2<f32>(t * 0.007, t * 0.0045);
            var cover = smoothstep(0.50, 0.66, atmo_cloud(q));
            // Caméra dans la couche : le trajet y est long et rasant, un
            // seul échantillon s'étirerait en traînées. On en moyenne trois.
            if (cam.z > 640.0 * scale && cam.z < 800.0 * scale) {
                let half = 0.5 * seg.x / max(view_dist, 1.0);
                let drift = vec2<f32>(t * 0.007, t * 0.0045);
                let qa = mix(cam, pos, seg.y - 0.66 * half).xy / (800.0 * scale) + drift;
                let qb = mix(cam, pos, seg.y + 0.66 * half).xy / (800.0 * scale) + drift;
                cover = (cover + smoothstep(0.50, 0.66, atmo_cloud(qa)) + smoothstep(0.50, 0.66, atmo_cloud(qb))) / 3.0;
            }
            if (cover > 0.0) {
                let a = (1.0 - exp(-seg.x / (650.0 * scale) * cover)) * 0.88;
                add = veil * a;
                keep = 1.0 - a;
            }
        }
        // Brume des cirques : épaisse à l'aube et la nuit, légère de jour.
        let od = atmo_bowl(cam, pos, m0, scale, t)
               + atmo_bowl(cam, pos, m1, scale, t)
               + atmo_bowl(cam, pos, m2, scale, t);
        if (od > 0.0) {
            let a = (1.0 - exp(-od * mix(1.0, 0.32, atmo_day(sz)))) * 0.72;
            add = add * (1.0 - a) + veil * a;
            keep = keep * (1.0 - a);
        }
    }
    let lin = clamp((view_dist - fog_params.x) / max(fog_params.y - fog_params.x, 1.0), 0.0, 1.0);
    var fog_t = pow(lin, 1.6) * fog_params.z;
    let fog_col = mix(fog_color.rgb, vec3<f32>(0.30, 0.50, 0.75), clamp(pos.z / (1200.0 * scale), 0.0, 1.0));
    var fog_rgb = atmo_sky(fog_col, sz);
    if (scale > 1.5) {
        // **Perspective aérienne** : voile bleuté qui s'épaissit avec la
        // distance et s'accumule au fond des vallées — les plans du relief
        // se détachent les uns des autres bien avant le brouillard.
        let low = exp(-max(0.5 * (cam.z + pos.z), 0.0) / (1500.0 * scale));
        let haze = (1.0 - exp(-view_dist / (9000.0 * scale))) * (0.08 + 0.24 * low);
        fog_t = 1.0 - (1.0 - fog_t) * (1.0 - haze);
        // **Diffusion vers le soleil** : la brume s'embrase quand on
        // regarde vers lui (doré le jour, orangé au couchant).
        let toward = max(dot((pos - cam) / max(view_dist, 1.0), sun), 0.0);
        let glow = toward * toward * toward * toward;
        fog_rgb = fog_rgb + atmo_sun_color(sz) * (glow * 0.45 + glow * glow * glow * 0.9) * atmo_day(sz + 0.12);
    }
    return vec4<f32>(add * (1.0 - fog_t) + fog_rgb * fog_t, keep * (1.0 - fog_t));
}
