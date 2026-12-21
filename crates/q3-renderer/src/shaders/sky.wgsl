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
fn cloud_fbm(p: vec2<f32>, t: f32) -> f32 {
    // Drift lent du ciel : les nuages avancent vers l'est.
    let q = p + vec2<f32>(t * 0.015, 0.0);
    var s = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i = 0; i < 5; i = i + 1) {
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
        max(pow(1.0 + g2 - 2.0 * g * dir_dot_sun, 1.5), 0.001) * 0.05;
    // Gradient base ciel tropical : du turquoise horizon au bleu profond zénith.
    // Au lever et au coucher l'horizon s'embrase du côté du soleil.
    let toward_sun = pow(max(dir_dot_sun, 0.0), 2.0);
    let horizon_base = mix(vec3<f32>(0.45, 0.70, 0.90), vec3<f32>(1.0, 0.42, 0.14), dusk * (0.35 + 0.55 * toward_sun));
    let zenith_base  = vec3<f32>(0.04, 0.14, 0.40);
    let altitude_t = smoothstep(0.0, 0.85, t);
    let sky_base = mix(horizon_base, zenith_base, altitude_t);
    // Rayleigh (bleu) + Mie (chaud près du soleil).
    let rayleigh_col = vec3<f32>(0.55, 0.75, 1.00) * rayleigh_phase * 0.4;
    let mie_col = vec3<f32>(1.00, 0.85, 0.55) * mie_phase;
    let day = atmo_day(sz);
    let night_tint = mix(vec3<f32>(0.030, 0.048, 0.105), vec3<f32>(1.0, 1.0, 1.0), day);
    let sky_grad = (sky_base + rayleigh_col) * night_tint + mie_col * atmo_sun_color(sz);

    // **Volumetric haze sur l'horizon** (v0.9.5++) — la ligne sol-ciel
    // est noyée dans une brume tropicale (humidité haute Réunion).
    // Plus dense près de l'horizon (z ≈ 0), s'atténue vers le zénith.
    let haze_band = pow(1.0 - abs(dir.z), 8.0); // pic à l'équateur
    let haze_col = atmo_sky(vec3<f32>(0.85, 0.82, 0.72), sz); // brume blanc-or
    let sky_with_haze = mix(sky_grad, haze_col, haze_band * 0.55);

    // **Sun disk + halo + god rays** — réutilise sun_dir_local défini plus haut.
    let sun_dir = sun_dir_local;
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let glow_disk = pow(sun_dot, 512.0) * 2.0;   // disque solaire dur
    let glow_inner = pow(sun_dot, 64.0) * 0.55;  // halo proche
    let glow_outer = pow(sun_dot, 8.0) * 0.18;   // halo lointain (god rays)
    let sun_col = vec3<f32>(1.0, 0.95, 0.78) * smoothstep(-0.08, 0.02, sz);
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
    let cloud_alt = 0.15;
    if dir.z > cloud_alt {
        let proj_factor = cloud_alt / max(dir.z, 0.001);
        let cloud_uv = dir.xy * proj_factor * 4.0;
        let density = cloud_fbm(cloud_uv, camera.time_info.x);
        // Threshold + smooth pour des nuages avec bord nets.
        let cloud_alpha = smoothstep(0.45, 0.78, density);
        // Couleur nuage : blanc en plein soleil, gris foncé sous-côté.
        let cloud_lit = mix(0.6, 1.0, max(dot(dir, sun_dir), 0.0));
        let cloud_color = atmo_sky(vec3<f32>(0.95, 0.92, 0.88), sz) * cloud_lit;
        // Atténuation par altitude (cumulus, pas overhead massif).
        let alt_atten = smoothstep(cloud_alt, 0.55, dir.z);
        let final_alpha = cloud_alpha * alt_atten;
        sky_col = mix(sky_col, cloud_color, final_alpha);
    }

    // Averse : le ciel se couvre d'un gris uniforme.
    sky_col = mix(sky_col, atmo_sky(vec3<f32>(0.40, 0.44, 0.50), sz), camera.view_pos.w * 0.88);
    return vec4<f32>(sky_col, 1.0);
}
