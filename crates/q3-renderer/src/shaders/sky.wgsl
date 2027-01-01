// Ciel procédural — gradient bleu → horizon ocre, avec un léger halo
// "soleil" dans la direction fixée par `sun_dir`. Dessiné après le monde
// avec depth test = LessEqual et z = 1.0 (dernier plan).
//
// On réutilise le Camera group pour récupérer view + projection, afin de
// reconstruire la direction monde par pixel.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec4<f32>,
    inv_view_proj_rot: mat4x4<f32>,
    time_info: vec4<f32>,
};
@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct VOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VOut {
    // Plein écran en 3 vertices : (-1,-1), (3,-1), (-1,3).
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[idx];
    var out: VOut;
    // z = 1.0 = far plane → passe LessEqual.
    out.clip_pos = vec4<f32>(p, 1.0, 1.0);
    out.ndc = p;
    return out;
}

// Reconstruit la direction monde à partir d'un NDC via inv(proj × view_rot_only).
// Le résultat est en coordonnées Q3 : X=fwd, Y=left, Z=up.
fn world_dir_from_ndc(ndc: vec2<f32>) -> vec3<f32> {
    // WGPU : NDC z = 0 (near) .. 1 (far). z=1 → point à l'infini.
    let clip = vec4<f32>(ndc, 1.0, 1.0);
    let w = camera.inv_view_proj_rot * clip;
    return normalize(w.xyz / max(w.w, 1e-6));
}

// **FBM noise pour les nuages volumétriques** — variantes 2D
// échantillonnées sur la projection ciel.  Pas de noise lib, donc
// hash + value noise classique.
fn hash22(p: vec2<f32>) -> f32 {
    // Hachage entier, stable d'une cellule à l'autre (cf. atmo.wgsl).
    return atmo_hash(p);
}
fn vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash22(i);
    let b = hash22(i + vec2<f32>(1.0, 0.0));
    let c = hash22(i + vec2<f32>(0.0, 1.0));
    let d = hash22(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn cloud_fbm(p: vec2<f32>, t: f32, octaves: i32) -> f32 {
    // Drift lent du ciel : les nuages avancent vers l'est.
    let q = p + vec2<f32>(t * 0.015, 0.0);
    var s = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i = 0; i < octaves; i = i + 1) {
        s = s + vnoise2(q * freq) * amp;
        amp = amp * 0.55;
        freq = freq * 2.1;
    }
    return s;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let dir = world_dir_from_ndc(in.ndc);
    let t = clamp(dir.z * 0.5 + 0.5, 0.0, 1.0);

    // **Atmospheric scattering simplifié Rayleigh + Mie** (v0.9.5++)
    // — approximation analytique : la couleur ciel dépend de l'angle
    // entre la direction de vue et le soleil. Quand on regarde près
    // du soleil, le ciel est plus chaud (rouge/jaune par dispersion
    // Mie) ; loin, il est plus froid (bleu Rayleigh).
    let sun_dir_local = atmo_sun(camera.time_info, vec3<f32>(-0.4, -0.3, 0.86));
    let sz = sun_dir_local.z;
    let dusk = atmo_dusk(sz);
    let dir_dot_sun = clamp(dot(dir, sun_dir_local), -1.0, 1.0);
    // Rayleigh phase function (1 + cos²) approximée.
    let rayleigh_phase = 0.75 * (1.0 + dir_dot_sun * dir_dot_sun);
    // Mie phase function — Henyey-Greenstein g=0.76 (forward scatter).
    let g = 0.76;
    let g2 = g * g;
    let mie_phase = (1.0 - g2) /
        max(pow(1.0 + g2 - 2.0 * g * dir_dot_sun, 1.5), 0.001) * 0.011;
    // Gradient base ciel tropical : du turquoise horizon au bleu profond zénith.
    // Au lever et au coucher l'horizon s'embrase du côté du soleil.
    let toward_sun = pow(max(dir_dot_sun, 0.0), 2.0);
    var horizon_base = mix(vec3<f32>(0.34, 0.60, 0.90), vec3<f32>(1.0, 0.40, 0.12), dusk * (0.40 + 0.60 * toward_sun));
    // À l'opposé du soleil couchant : bande rose au-dessus de l'ombre de la Terre.
    horizon_base = mix(horizon_base, vec3<f32>(0.62, 0.40, 0.55), dusk * 0.45 * pow(max(-dir_dot_sun, 0.0), 2.0));
    let zenith_base  = mix(vec3<f32>(0.035, 0.13, 0.42), vec3<f32>(0.045, 0.06, 0.22), dusk);
    let altitude_t = smoothstep(0.0, 0.85, t);
    let sky_base = mix(horizon_base, zenith_base, altitude_t);
    // Rayleigh (bleu) + Mie (chaud près du soleil).
    let rayleigh_col = vec3<f32>(0.45, 0.68, 1.00) * rayleigh_phase * 0.14;
    let mie_col = vec3<f32>(1.00, 0.85, 0.55) * mie_phase;
    let day = atmo_day(sz);
    let night_tint = mix(vec3<f32>(0.030, 0.048, 0.105), vec3<f32>(1.0, 1.0, 1.0), day);
    let sky_grad = (sky_base + rayleigh_col) * night_tint + mie_col * atmo_sun_color(sz);

    // **Volumetric haze sur l'horizon** (v0.9.5++) — la ligne sol-ciel
    // est noyée dans une brume tropicale (humidité haute Réunion).
    // Plus dense près de l'horizon (z ≈ 0), s'atténue vers le zénith.
    let haze_band = pow(1.0 - abs(dir.z), 10.0); // pic à l'équateur
    // Même teinte que le brouillard du terrain (cf. `TerrainParams`), pour
    // que la mer et le relief lointains se fondent dans le ciel sans couture ;
    // elle rougit du côté du soleil couchant.
    let haze_day = mix(vec3<f32>(0.56, 0.72, 0.86), vec3<f32>(1.0, 0.46, 0.16), dusk * (0.25 + 0.60 * toward_sun));
    let haze_col = atmo_sky(haze_day, sz);
    let sky_with_haze = mix(sky_grad, haze_col, haze_band * 0.70);

    // **Sun disk + halo + god rays** — réutilise sun_dir_local défini plus haut.
    let sun_dir = sun_dir_local;
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    // Disque net (bord assombri), couronne serrée, puis lueur large.
    let glow_disk = smoothstep(0.99962, 0.99978, sun_dot) * (6.0 + 6.0 * smoothstep(0.99978, 0.99997, sun_dot));
    let glow_inner = pow(sun_dot, 260.0) * 0.45 + pow(sun_dot, 40.0) * 0.07;
    let glow_outer = pow(sun_dot, 8.0) * 0.04;
    let sun_col = mix(vec3<f32>(1.0, 0.36, 0.10), vec3<f32>(1.0, 0.95, 0.78), smoothstep(0.02, 0.30, sz)) * smoothstep(-0.08, 0.02, sz);
    let halo_col = vec3<f32>(1.0, 0.75, 0.40) * atmo_sun_color(sz);
    let sun = sun_col * glow_disk + halo_col * glow_inner
            + halo_col * glow_outer * (1.0 - haze_band * 0.6);

    // **God rays radiaux** depuis la direction soleil — bandes claires
    // qui rayonnent dans la haze. On utilise un noise rotatif simple
    // pour briser la régularité (sans noise lib, on hash le sun_dot).
    let radial_phase = sin(sun_dot * 80.0 + camera.time_info.x * 0.4) * 0.5 + 0.5;
    let god_ray_strength = pow(sun_dot, 4.0) * radial_phase * haze_band * 0.25;
    let god_col = vec3<f32>(1.0, 0.85, 0.55) * day;
    let god_rays = god_col * god_ray_strength;

    var sky_col = sky_with_haze + sun + god_rays;

    // **Étoiles** : semis fixe sur la voûte, visible la nuit seulement.
    if (day < 0.6 && dir.z > 0.0) {
        let sp = dir * 300.0;
        let cell = floor(sp);
        // Un point net au centre de la cellule, pas la cellule entière.
        let star = step(0.985, atmo_hash(cell.xy + cell.z * 31.7))
                 * (1.0 - smoothstep(0.05, 0.22, length(fract(sp) - 0.5)));
        let twinkle = 0.7 + 0.3 * sin(camera.time_info.x * 2.0 + cell.x * 3.1 + cell.y);
        sky_col = sky_col + vec3<f32>(0.85, 0.90, 1.0) * star * twinkle * (1.0 - day / 0.6) * smoothstep(0.0, 0.25, dir.z);
    }

    // **Voie lactée** : bande laiteuse et grumeleuse en travers de la voûte.
    if (day < 0.5 && dir.z > 0.0) {
        let pole = normalize(vec3<f32>(0.35, 0.55, 0.45));
        let off = dot(dir, pole);
        let band = exp(-off * off * 22.0);
        let along = cross(pole, dir);
        let clumps = atmo_perlin(along.xy * 5.0 + along.z * 3.0) * 0.6 + atmo_perlin(dir.xy * 17.0 + dir.z * 5.0) * 0.4;
        let milky = band * smoothstep(0.35, 0.70, clumps);
        sky_col = sky_col + vec3<f32>(0.30, 0.36, 0.55) * milky * 0.16 * (1.0 - day / 0.5) * smoothstep(0.0, 0.3, dir.z);
    }

    // **Lune** : à l'opposé du soleil, disque marbré de mers et halo.
    let moon_dir = normalize(vec3<f32>(-sun_dir.x, -sun_dir.y * 0.6 + 0.25, -sun_dir.z));
    if (day < 0.8 && moon_dir.z > -0.05) {
        let md = dot(dir, moon_dir);
        let night = 1.0 - day / 0.8;
        let disk = smoothstep(0.99955, 0.99972, md);
        // Repère local au disque pour y dessiner les mers.
        let mx = normalize(cross(moon_dir, vec3<f32>(0.0, 0.0, 1.0)));
        let my = cross(mx, moon_dir);
        let mp = vec2<f32>(dot(dir, mx), dot(dir, my)) * 60.0;
        let maria = smoothstep(0.45, 0.70, atmo_noise(mp * 2.2 + vec2<f32>(3.0, 8.0)));
        let moon_col = vec3<f32>(0.95, 0.96, 1.0) * (1.6 - 0.55 * maria);
        let halo = pow(max(md, 0.0), 900.0) * 0.30 + pow(max(md, 0.0), 60.0) * 0.05;
        sky_col = mix(sky_col, moon_col, disk * night) + vec3<f32>(0.55, 0.65, 0.90) * halo * night;
    }

    // **Volumetric clouds** (v0.9.5++ #34) — FBM 2D projeté sur une
    // sphère imaginaire à altitude fixe.  On échantillonne uniquement
    // dans la moitié supérieure du ciel (z > 0.05) pour ne pas mettre
    // de nuages dans l'horizon ou l'océan.  La projection plane sur
    // dir.xy (puis scale) donne l'effet "perspective" : nuages plus
    // serrés près de l'horizon, plus écartés au zénith.
    // **Cirrus** : voiles hauts et fins, étirés par le vent d'altitude.
    if dir.z > 0.06 {
        let cp = dir.xy / (dir.z + 0.25) * vec2<f32>(1.1, 3.4) + vec2<f32>(camera.time_info.x * 0.004, 7.0);
        let wisp = vnoise2(cp) * 0.6 + vnoise2(cp * vec2<f32>(2.7, 2.1) + vec2<f32>(3.0, 1.0)) * 0.4;
        let veil = smoothstep(0.56, 0.82, wisp) * smoothstep(0.06, 0.35, dir.z) * 0.32;
        let cirrus_col = (atmo_sun_color(sz) * 0.55 + atmo_sky(vec3<f32>(0.55, 0.62, 0.78), sz) * 0.45)
                       * mix(0.60, 1.0, smoothstep(0.02, 0.40, sz));
        sky_col = mix(sky_col, cirrus_col, veil);
    }
    let cloud_alt = 0.15;
    if dir.z > cloud_alt {
        let proj_factor = cloud_alt / max(dir.z, 0.001);
        let cloud_uv = dir.xy * proj_factor * 4.0;
        let density = cloud_fbm(cloud_uv, camera.time_info.x, 5);
        // Threshold + smooth pour des nuages avec bord nets.
        let cloud_alpha = smoothstep(0.45, 0.72, density);
        let alt_atten = smoothstep(cloud_alt, 0.50, dir.z);
        let final_alpha = cloud_alpha * alt_atten;
        if (final_alpha > 0.002) {
            // **Relief des nuages** : on regarde l'épaisseur de nuage en
            // allant vers le soleil. Peu de nuage devant = flanc éclairé,
            // beaucoup = flanc à l'ombre ; le cœur épais a une base grise.
            let sun_h = sun_dir.xy / max(length(sun_dir.xy), 0.05);
            let toward = cloud_fbm(cloud_uv + sun_h * 0.22, camera.time_info.x, 3);
            let lit = exp(-max(toward - 0.40, 0.0) * 5.5);
            let core = smoothstep(0.62, 0.92, density);
            let sun_part = atmo_sun_color(sz) * (0.20 + 0.75 * lit) * (1.0 - 0.45 * core);
            let sky_part = atmo_sky(vec3<f32>(0.46, 0.55, 0.72), sz) * (0.80 - 0.30 * core);
            // Soleil bas : les nuages s'assombrissent et prennent sa couleur.
            var cloud_color = (sun_part + sky_part) * mix(0.62, 1.0, smoothstep(0.02, 0.40, sz));
            // Liseré d'argent : le bord fin du nuage s'illumine près du soleil.
            let edge = final_alpha * (1.0 - cloud_alpha);
            cloud_color = cloud_color + atmo_sun_color(sz) * pow(sun_dot, 10.0) * edge * 1.4;
            sky_col = mix(sky_col, cloud_color, final_alpha);
        }
    }

    // Averse : le ciel se couvre d'un gris uniforme.
    sky_col = mix(sky_col, atmo_sky(vec3<f32>(0.40, 0.44, 0.50), sz), camera.view_pos.w * 0.88);
    return vec4<f32>(sky_col, 1.0);
}
