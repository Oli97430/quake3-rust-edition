// Terrain BR (Réunion) — pipeline shader.
//
// Vertex layout match `q3_terrain::mesh::TerrainVertex` (48 octets):
//   pos:    vec3<f32>  + 1 pad
//   normal: vec3<f32>  + 1 pad
//   splat:  vec4<f32>
//
// **v0.9.5 polish** — gros pass de qualité visuelle :
//   * detail noise haute fréquence dans le fragment pour casser
//     l'aspect "carpet" plat de 4 couleurs uniformes
//   * slope-based blending : les faces verticales (falaises) prennent
//     la couleur roche même si le splat dit "végétation", ce qui
//     produit des cliffs gris au flanc des collines vertes
//   * rim lighting : un fresnel léger à grand angle qui souligne les
//     crêtes — donne du relief volumétrique
//   * atmospheric haze : fog plus chaud à l'horizon, plus froid en
//     altitude, accumulation linéaire avec densité
//   * macro-noise variation par biome : la végétation n'est pas un
//     vert plat mais varie en clairières plus claires/sombres

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec4<f32>,
    inv_view_proj_rot: mat4x4<f32>,
    time_info: vec4<f32>,
};
@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct TerrainParams {
    sun_dir: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>, // x=near y=far z=density w=water_level
    mist: array<vec4<f32>, 3>, // cuvettes à brume (cf. atmo.wgsl)
};
@group(1) @binding(0) var<uniform> tparams: TerrainParams;


// ─── Ombres dynamiques du décor ────────────────────────────────────
// Carte de profondeur vue du soleil, centrée sur la caméra (cf.
// `Renderer::render`, passe « scenery-shadow »).
struct SunShadow {
    view_proj: mat4x4<f32>,
};
@group(2) @binding(0) var<uniform> sun_shadow: SunShadow;
@group(2) @binding(1) var shadow_map: texture_depth_2d;
@group(2) @binding(2) var shadow_cmp: sampler_comparison;

// ─── Reflets de l'eau ──────────────────────────────────────────────
// Image et profondeur de la frame précédente : un rayon réfléchi y est
// marché pour retrouver ce que l'eau doit refléter (rivage, arbres,
// relief). Une frame de retard, invisible sur une surface mouvante.
@group(3) @binding(0) var prev_hdr: texture_2d<f32>;
@group(3) @binding(1) var prev_depth: texture_depth_2d;
@group(3) @binding(2) var prev_samp: sampler;

// Demi-côté de la zone couverte par la carte d'ombre (unités monde) —
// identique à `SCENERY_SHADOW_HALF` côté Rust.
const SHADOW_HALF: f32 = 2200.0;

// Part de soleil reçue en `pos` : 1 = plein soleil, 0 = à l'ombre.
// `bias` = décalage vers le soleil, en unités monde.
fn sun_visibility(pos: vec3<f32>, bias: f32) -> f32 {
    let c = sun_shadow.view_proj * vec4<f32>(pos, 1.0);
    let uv = c.xy * vec2<f32>(0.5, -0.5) + 0.5;
    // Profondeur linéaire sur 60 000u (cf. projection orthographique).
    let depth = c.z - bias / 60000.0;
    let texel = 1.0 / 2048.0;
    var lit = 0.0;
    lit = lit + textureSampleCompareLevel(shadow_map, shadow_cmp, uv + vec2<f32>(-0.75, -0.25) * texel, depth);
    lit = lit + textureSampleCompareLevel(shadow_map, shadow_cmp, uv + vec2<f32>(0.25, -0.75) * texel, depth);
    lit = lit + textureSampleCompareLevel(shadow_map, shadow_cmp, uv + vec2<f32>(0.75, 0.25) * texel, depth);
    lit = lit + textureSampleCompareLevel(shadow_map, shadow_cmp, uv + vec2<f32>(-0.25, 0.75) * texel, depth);
    return lit * 0.25;
}

// Poids de l'ombre dynamique en `pos` : 1 près de la caméra, 0 au bord
// de la zone couverte et quand le soleil est trop bas pour la carte.
fn sun_shadow_weight(pos: vec3<f32>, cam: vec3<f32>, sun_z: f32) -> f32 {
    let d = max(abs(pos.x - cam.x), abs(pos.y - cam.y));
    return (1.0 - smoothstep(SHADOW_HALF * 0.78, SHADOW_HALF * 0.96, d)) * smoothstep(0.10, 0.24, sun_z);
}

struct VsIn {
    // xyz = position, w = ombre portée du décor [0, 1]
    @location(0) pos: vec4<f32>,
    // xyz = normale, w = tracé au sol (> 0 route, < 0 rivière)
    @location(1) normal: vec4<f32>,
    @location(2) splat: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) splat: vec4<f32>,
    @location(3) view_dist: f32,
    // Profondeur d'eau au-dessus du fond (> 0 = immergé, < 0 = à sec).
    @location(4) depth: f32,
    // x = ombre du décor, y = tracé route/rivière.
    @location(5) overlay: vec2<f32>,
};

// **Océan sans géométrie ni passe supplémentaire** : tout sommet du fond
// marin est remonté au niveau de l'eau. La surface de la mer EST donc le
// maillage du terrain (zéro overdraw, zéro draw call en plus) et la
// profondeur réelle du fond voyage en varying pour colorer l'eau.
@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let water_level = tparams.fog_params.w;
    var pos = in.pos.xyz;
    var n = normalize(in.normal.xyz);
    out.overlay = vec2<f32>(in.pos.w, in.normal.w);
    out.depth = water_level - in.pos.z;
    if (out.depth > 0.0) {
        pos.z = water_level;
        n = vec3<f32>(0.0, 0.0, 1.0);
        // **Vagues en relief** autour de la caméra : la surface se
        // soulève vraiment. Limité au niveau de maillage le plus fin
        // (au-delà, les raccords entre niveaux s'ouvriraient) et nul au
        // rivage, pour que l'eau reste collée au sable.
        let reach = 1.0 - smoothstep(300.0, 540.0, distance(pos.xy, camera.view_pos.xy));
        if (reach > 0.0) {
            let t = camera.time_info.x;
            let lift = (wave_height(pos.xy, t) - 0.5) * 5.0
                     + (vnoise(pos.xy * 0.0021 + vec2<f32>(t * 0.085, t * 0.052)) - 0.5) * 8.0;
            pos.z = water_level + lift * reach * smoothstep(1.0, 22.0, out.depth);
        }
    }
    out.clip_pos = camera.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos;
    out.normal = n;
    out.splat = in.splat;
    out.view_dist = length(pos - camera.view_pos.xyz);
    return out;
}

// ─── Procedural noise helpers ──────────────────────────────────────
// Hash 2D simple — déterministe, bon enough pour le détail visuel.
fn hash2(p: vec2<f32>) -> f32 {
    // Hachage entier, stable d'une cellule à l'autre (cf. atmo.wgsl).
    return atmo_hash(p);
}

// Value noise interpolé — 1 octave.
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    let u = f * f * (3.0 - 2.0 * f); // smoothstep
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// FBM 3 octaves — donne un grain de surface satisfaisant.
fn fbm(p: vec2<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i = 0; i < 3; i = i + 1) {
        sum = sum + vnoise(p * freq) * amp;
        amp = amp * 0.5;
        freq = freq * 2.0;
    }
    return sum;
}

// ─── Couleurs de biome canoniques pour la Réunion ───────────────────
// 2 nuances par biome → la zone n'est pas un aplat, mais un bruit
// entre les deux (fbm mod sur les coords monde).
// Albédos en espace LINÉAIRE (la chaîne HDR applique exposition + ACES
// + sRGB derrière) : des valeurs « écran » ici donnent un rendu délavé.
// Île volcanique : roche = basalte sombre, sable corallien clair.
const ROCK_DARK:  vec3<f32> = vec3<f32>(0.030, 0.027, 0.027);
const ROCK_LIGHT: vec3<f32> = vec3<f32>(0.150, 0.132, 0.120);
const SAND_DARK:  vec3<f32> = vec3<f32>(0.46, 0.37, 0.22);
const SAND_LIGHT: vec3<f32> = vec3<f32>(0.78, 0.68, 0.46);
const VEG_DARK:   vec3<f32> = vec3<f32>(0.016, 0.075, 0.010);
const VEG_LIGHT:  vec3<f32> = vec3<f32>(0.095, 0.250, 0.032);
// Landes d'altitude (branles, herbes sèches) au-dessus de la forêt.
const VEG_HIGH:   vec3<f32> = vec3<f32>(0.23, 0.23, 0.07);
// Canopée vue de loin, là où les arbres ne sont plus dessinés.
const FOREST:     vec3<f32> = vec3<f32>(0.015, 0.066, 0.012);

// ─── Océan ─────────────────────────────────────────────────────────
const SEA_SHALLOW: vec3<f32> = vec3<f32>(0.16, 0.80, 0.72);
const SEA_MID:     vec3<f32> = vec3<f32>(0.03, 0.40, 0.60);
const SEA_DEEP:    vec3<f32> = vec3<f32>(0.01, 0.12, 0.30);

// Hauteur des vaguelettes en `p` (deux couches qui se croisent).
fn wave_height(p: vec2<f32>, t: f32) -> f32 {
    return vnoise(p * 0.011 + vec2<f32>(t * 0.55, t * 0.31)) * 0.6
         + vnoise(p * 0.034 - vec2<f32>(t * 0.47, -t * 0.40)) * 0.4;
}

// Couleur de la mer (avant fog). `depth` = hauteur d'eau au-dessus du fond.
fn shade_water(in: VsOut, sand: vec3<f32>) -> vec3<f32> {
    let t = camera.time_info.x;
    let p = in.world_pos.xy;
    let l = atmo_sun(camera.time_info, tparams.sun_dir.xyz);
    let amb = atmo_ambient(l.z);
    let sun_col = atmo_sun_color(l.z) * atmo_cloud_shade(p, t, tparams.fog_color.a) * (1.0 - 0.65 * camera.view_pos.w);
    let v = normalize(camera.view_pos.xyz - in.world_pos);

    // Normale des vaguelettes par différences finies — uniquement de
    // près : au loin elles sont sous-pixel, on économise 16 hash/pixel.
    var n = vec3<f32>(0.0, 0.0, 1.0);
    let near = 1.0 - smoothstep(2500.0, 7000.0, in.view_dist);
    if (near > 0.0) {
        let h0 = wave_height(p, t);
        let hx = wave_height(p + vec2<f32>(7.0, 0.0), t);
        let hy = wave_height(p + vec2<f32>(0.0, 7.0), t);
        n = vec3<f32>((h0 - hx) * near, (h0 - hy) * near, 0.42);
        // **Clapotis** : rides fines poussées par le vent, tout près —
        // c'est lui qui fait scintiller le soleil et frémir les reflets.
        let close = 1.0 - smoothstep(500.0, 1300.0, in.view_dist);
        if (close > 0.0) {
            let rq = p * 0.13 + vec2<f32>(t * 1.3, t * 0.7);
            let r0 = vnoise(rq);
            n = n + vec3<f32>(r0 - vnoise(rq + vec2<f32>(0.45, 0.0)), r0 - vnoise(rq + vec2<f32>(0.0, 0.45)), 0.0) * 0.55 * close;
        }
        n = normalize(n);
    }
    // Houle du large : longues ondulations qui inclinent la surface.
    let swell_fade = 1.0 - smoothstep(9000.0, 26000.0, in.view_dist);
    let sw = p * 0.0021 + vec2<f32>(t * 0.085, t * 0.052);
    let swell = vnoise(sw);
    if (swell_fade > 0.0) {
        let sx = vnoise(sw + vec2<f32>(0.08, 0.0)) - swell;
        let sy = vnoise(sw + vec2<f32>(0.0, 0.08)) - swell;
        n = normalize(n + vec3<f32>(-sx, -sy, 0.0) * 1.6 * swell_fade * smoothstep(6.0, 40.0, in.depth));
    }

    // Corps de l'eau : turquoise sur le lagon, bleu nuit au large.
    let d = in.depth;
    // **Transparence** : le fond est vu à travers l'eau, décalé par les
    // vaguelettes (réfraction), puis éteint couleur par couleur — le
    // rouge d'abord, d'où le turquoise du lagon et le bleu du large.
    let bp = p + n.xy * min(d, 30.0) * 2.5;
    var bottom = sand * (0.80 + 0.25 * vnoise(bp * 0.05));
    // Patates de corail et herbiers : taches sombres sur le sable.
    let reef = smoothstep(0.58, 0.72, vnoise(bp * 0.012 + vec2<f32>(31.0, 7.0))) * smoothstep(2.0, 6.0, d);
    bottom = mix(bottom, vec3<f32>(0.09, 0.12, 0.08), reef * 0.7);
    let absorb = exp(-d * vec3<f32>(0.16, 0.035, 0.028));
    let body = mix(SEA_MID, SEA_DEEP, 1.0 - exp(-d / 70.0));
    var col = bottom * absorb + body * (1.0 - exp(-d * 0.05));
    // **Caustiques** : filets de lumière qui dansent sur les fonds clairs.
    if (near > 0.0 && d < 40.0) {
        // Deux nappes de crêtes qui se croisent : la lumière ne se
        // concentre qu'à leurs rencontres (réseau brisé et mouvant, pas
        // des lignes de niveau continues). Elles sont vues à travers les
        // vaguelettes, donc décalées comme le fond.
        let cp = bp * 0.085;
        let ca = 1.0 - abs(2.0 * vnoise(cp + vec2<f32>(t * 0.34, t * 0.09)) - 1.0);
        let cb = 1.0 - abs(2.0 * vnoise(cp * 1.31 - vec2<f32>(t * 0.11, t * 0.29) + vec2<f32>(4.0, 9.0)) - 1.0);
        let web = ca * cb;
        let net = web * web * web * 2.6 + smoothstep(0.80, 0.97, max(ca, cb)) * 0.22;
        col = col + vec3<f32>(0.42, 0.52, 0.36) * net * exp(-d / 11.0) * near * smoothstep(0.3, 2.5, d);
    }
    col = col * (amb * 0.50 + sun_col * 0.50 * max(dot(n, l), 0.0)) * tparams.sun_dir.w;

    // Reflet du ciel (Fresnel de Schlick) + éclat du soleil.
    let fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
    let refl = reflect(-v, n);
    // Même dégradé que le ciel (cf. sky.wgsl) ; au couchant, le côté du
    // soleil rougit.
    let ember = atmo_dusk(l.z) * pow(max(dot(normalize(refl.xy + vec2<f32>(0.0001, 0.0)), normalize(l.xy + vec2<f32>(0.0001, 0.0))), 0.0), 2.0);
    let sky = atmo_sky(
        mix(
            mix(vec3<f32>(0.44, 0.66, 0.88), vec3<f32>(1.0, 0.46, 0.16), ember * 0.7),
            vec3<f32>(0.10, 0.28, 0.66),
            clamp(refl.z * 1.4, 0.0, 1.0),
        ),
        l.z,
    );
    // **Reflet du décor** : marche du rayon réfléchi dans l'image
    // précédente, à pas croissants (arbres proches comme relief lointain).
    var mirror = sky;
    if (refl.z > 0.02 && fresnel > 0.05 && in.view_dist < 14000.0) {
        let dims = vec2<f32>(textureDimensions(prev_depth));
        var stride = 14.0 + in.view_dist * 0.02;
        var mp = in.world_pos + vec3<f32>(0.0, 0.0, 1.0);
        for (var i = 0; i < 18; i = i + 1) {
            mp = mp + refl * stride;
            stride = stride * 1.4;
            let clip = camera.view_proj * vec4<f32>(mp, 1.0);
            if (clip.w <= 0.0) { break; }
            let ndc = clip.xyz / clip.w;
            if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0) { break; }
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            let sd = textureLoad(prev_depth, vec2<i32>(uv * (dims - 1.0)), 0);
            // Touché : le décor est devant le rayon, sans être un objet
            // de premier plan (arme, tronc) loin devant lui.
            if (sd < 1.0 && ndc.z > sd && (1.0 - ndc.z) > 0.6 * (1.0 - sd)) {
                let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
                let seen = textureSampleLevel(prev_hdr, prev_samp, uv, 0.0).rgb;
                mirror = mix(sky, seen, smoothstep(0.0, 0.08, edge));
                break;
            }
        }
    }
    col = mix(col, mirror, fresnel * 0.9);
    // Éclat du soleil : étincelles de près, longue traînée au large.
    let rl = max(dot(refl, l), 0.0);
    col = col + sun_col * (pow(rl, 220.0) * 2.6 * near + pow(rl, 160.0) * 0.50 * (1.0 - 0.6 * near));
    // Lampes, phares et explosions s'y mirent.
    col = col + local_glint(in.world_pos, refl, 60.0) * 0.8 + bottom * local_light(in.world_pos, n, 0.3) * 0.5;
    // Lumière qui traverse le dos des vagues quand on regarde vers le soleil.
    let back = pow(max(dot(-v, vec3<f32>(l.x, l.y, 0.0)), 0.0), 3.0) * (1.0 - n.z) * 6.0;
    col = col + SEA_SHALLOW * sun_col * back * 0.35 * exp(-d / 90.0) * tparams.sun_dir.w;
    let white = vec3<f32>(0.96, 0.98, 1.0) * (amb * 0.55 + sun_col * 0.45);

    // Moutons : crêtes blanches au large, là où la houle culmine.
    let chop = vnoise(p * 0.021 + vec2<f32>(t * 0.33, t * 0.21));
    let caps = smoothstep(0.76, 0.90, chop * 0.55 + swell * 0.45)
             * smoothstep(25.0, 90.0, d) * swell_fade;
    col = mix(col, white, caps * 0.65);

    // Rouleaux : lignes d'écume qui avancent vers le rivage sur les
    // hauts-fonds.
    // Sur le fond plat du lagon la profondeur ne varie presque pas : la
    // phase y est portée par le bruit (lignes fines et sinueuses), et un
    // second bruit morcelle l'écume pour éviter les aplats blancs.
    let roll_phase = d * 0.30 + t * 1.4 + vnoise(p * 0.004) * 16.0 + vnoise(p * 0.03) * 3.0;
    let broken = smoothstep(0.40, 0.75, vnoise(p * 0.09 + vec2<f32>(t * 0.5, -t * 0.3)));
    let roll = smoothstep(0.90, 1.0, sin(roll_phase)) * broken
             * smoothstep(1.5, 5.0, d) * (1.0 - smoothstep(12.0, 36.0, d)) * near;
    col = mix(col, white, roll * 0.40);

    // Écume : liseré animé sur le rivage et sur la barrière de corail
    // (partout où le fond affleure).
    let churn = vnoise(p * 0.07 + vec2<f32>(t * 0.9, -t * 0.6));
    let surge = sin(t * 1.1 + vnoise(p * 0.004) * 12.0) * 0.9;
    let foam = (1.0 - smoothstep(0.0, 3.2, d + surge + (churn - 0.5) * 3.0))
             * (0.55 + 0.45 * churn);
    return mix(col, white, clamp(foam, 0.0, 1.0) * 0.85);
}

// Atmosphère commune à la terre et à la mer (cf. atmo.wgsl).
fn apply_fog(color: vec3<f32>, pos: vec3<f32>) -> vec3<f32> {
    let sun = atmo_sun(camera.time_info, tparams.sun_dir.xyz);
    let veil = atmo_veil(
        camera.view_pos.xyz, pos, camera.time_info.x, sun,
        tparams.fog_color, tparams.fog_params,
        tparams.mist[0], tparams.mist[1], tparams.mist[2],
    );
    return color * veil.a + veil.rgb;
}
const URBAN_DARK: vec3<f32> = vec3<f32>(0.20, 0.18, 0.16);
const URBAN_LIGHT:vec3<f32> = vec3<f32>(0.44, 0.42, 0.39);

// ─── Matières du sol, vues de près ─────────────────────────────────
// Aucune texture : chaque matière est un motif procédural, fondu vers
// l'aplat du biome à mesure qu'on s'éloigne (`near` : 1 sous les pieds,
// 0 au-delà de ~2 500u), donc gratuit sur l'essentiel de l'écran.

// Herbe : touffes claires et sombres, plaques sèches, terre nue par endroits.
fn mat_grass(base: vec3<f32>, p: vec2<f32>, near: f32) -> vec3<f32> {
    let tuft = vnoise(p * 0.21) * 0.6 + vnoise(p * 0.83) * 0.4;
    let dry = smoothstep(0.55, 0.80, vnoise(p * 0.013 + vec2<f32>(40.0, 7.0)));
    let bare = smoothstep(0.66, 0.78, vnoise(p * 0.031 + vec2<f32>(3.0, 90.0)) * 0.7 + tuft * 0.3);
    var col = base * (0.62 + 0.80 * tuft);
    col = mix(col, col * vec3<f32>(1.9, 1.45, 0.55), dry * 0.45);
    col = mix(col, vec3<f32>(0.085, 0.052, 0.028) * (0.7 + 0.6 * tuft), bare * 0.75);
    return mix(base, col, near);
}

// Basalte : strates horizontales sur les parois, fissures, lichens.
fn mat_rock(base: vec3<f32>, pos: vec3<f32>, slope: f32, near: f32) -> vec3<f32> {
    let p = pos.xy;
    let warp = vnoise(p * 0.012) * 9.0;
    let strata = vnoise(vec2<f32>(pos.z * 0.085 + warp, 3.0)) * smoothstep(0.25, 0.6, slope);
    let grain = vnoise(p * 0.45) * 0.5 + vnoise(p * 1.7) * 0.5;
    // Fissure = ligne de niveau fine d'un bruit lent.
    let crack = 1.0 - smoothstep(0.0, 0.035, abs(vnoise(p * 0.055 + vec2<f32>(17.0, 5.0)) - 0.5));
    let lichen = smoothstep(0.70, 0.85, vnoise(p * 0.09 + vec2<f32>(60.0, 21.0))) * (1.0 - slope);
    var col = base * (0.70 + 0.55 * grain) * (0.80 + 0.45 * strata);
    col = mix(col, base * 0.25, crack * 0.75);
    col = mix(col, vec3<f32>(0.11, 0.13, 0.07), lichen * 0.45);
    return mix(base, col, near);
}

// Sable : rides du vent, grains clairs, débris de corail.
fn mat_sand(base: vec3<f32>, p: vec2<f32>, near: f32) -> vec3<f32> {
    let bend = vnoise(p * 0.02) * 6.0;
    let ripple = 0.5 + 0.5 * sin((p.x * 0.8 + p.y * 0.35) * 0.9 + bend);
    let grain = vnoise(p * 2.3);
    let speck = step(0.93, vnoise(p * 0.9 + vec2<f32>(8.0, 2.0)));
    var col = base * (0.86 + 0.16 * ripple + 0.10 * grain);
    col = mix(col, vec3<f32>(0.92, 0.88, 0.78), speck * 0.5);
    return mix(base, col, near);
}

// Relief de surface : hauteur fictive dont la pente incline la normale
// (les matières accrochent la lumière au lieu d'être des aplats).
fn mat_height(p: vec2<f32>, rockiness: f32) -> f32 {
    return vnoise(p * 0.33) * mix(0.35, 1.0, rockiness) + vnoise(p * 1.1) * 0.25;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);

    // **Slope-based override** : si la pente est forte (n.z petit), on
    // bascule vers la couleur roche peu importe le splat. Donne des
    // falaises grises naturelles au flanc des collines vertes.
    let slope = 1.0 - clamp(n.z, 0.0, 1.0); // 0 = sol plat, 1 = mur
    let cliff_factor = smoothstep(0.30, 0.55, slope);

    // **Macro variation** : un fbm basse fréquence sur la position
    // monde donne des "patches" de couleur plus claire/sombre par
    // zone — la végétation n'est plus un aplat.
    let macro_variation = fbm(in.world_pos.xy * 0.0008);
    // **Detail noise** : un grain haute fréquence pour le rendu de
    // près. À grande distance ça moyenne en uniforme grâce au fog.
    let detail = fbm(in.world_pos.xy * 0.05);

    // Mix dark↔light par biome basé sur macro+detail.
    let t = clamp(macro_variation * 0.7 + detail * 0.3, 0.0, 1.0);
    let rock  = mix(ROCK_DARK,  ROCK_LIGHT,  t);
    let sand  = mix(SAND_DARK,  SAND_LIGHT,  t);
    if (in.depth > 0.0) {
        let sea = shade_water(in, sand);
        return vec4<f32>(apply_fog(sea, in.world_pos), 1.0);
    }
    let veg_low = mix(VEG_DARK, VEG_LIGHT, t);
    var veg = mix(veg_low, VEG_HIGH, smoothstep(620.0, 980.0, in.world_pos.z / tparams.fog_color.a + detail * 120.0));
    let urban = mix(URBAN_DARK, URBAN_LIGHT, t);
    // Matières détaillées près de la caméra.
    let near = 1.0 - smoothstep(500.0, 2500.0, in.view_dist);
    var rock_mat = rock;
    var sand_mat = sand;
    if (tparams.fog_color.a > 1.5 && (in.splat.x + cliff_factor) > 0.15) {
        // **Remparts vus de loin** : coulées empilées (strates), ravines
        // qui dévalent la pente et basalte oxydé brun-rouge par plages —
        // une paroi n'est plus un aplat gris.
        let p = in.world_pos.xy;
        let warp = vnoise(p * 0.00035) * 5.0;
        let strata = vnoise(vec2<f32>(in.world_pos.z * 0.0042 + warp, 7.0));
        let down = in.normal.xy / max(length(in.normal.xy), 0.05);
        let across = dot(p, vec2<f32>(-down.y, down.x));
        let gully = vnoise(vec2<f32>(across * 0.0032, in.world_pos.z * 0.00035 + 3.0));
        let rust = smoothstep(0.45, 0.75, vnoise(p * 0.00021 + vec2<f32>(13.0, 41.0)));
        var far_rock = rock * (0.55 + 0.75 * strata) * (0.62 + 0.70 * smoothstep(0.25, 0.70, gully));
        far_rock = mix(far_rock, far_rock * vec3<f32>(2.1, 1.15, 0.70), rust * 0.6);
        // Végétation accrochée aux replats des parois.
        let ledge = smoothstep(0.62, 0.78, strata) * (1.0 - smoothstep(0.45, 0.80, slope));
        far_rock = mix(far_rock, VEG_DARK * 2.2, ledge * 0.55);
        rock_mat = far_rock;
    }
    let rock_base = rock_mat;
    if (near > 0.0) {
        let p = in.world_pos.xy;
        veg = mat_grass(veg, p, near);
        if (tparams.fog_color.a > 1.5 && in.splat.w > 0.05) {
            // **Sous-bois** : litière de feuilles mortes et terre humide
            // sous le couvert, par plaques, à la place de l'herbe rase.
            let leaf = vnoise(p * 0.9);
            let litter = smoothstep(0.35, 0.65, vnoise(p * 0.017 + vec2<f32>(5.0, 71.0)) * 0.6 + leaf * 0.4);
            let dead = mix(vec3<f32>(0.050, 0.030, 0.014), vec3<f32>(0.230, 0.120, 0.040), leaf);
            veg = mix(veg, dead, litter * clamp(in.splat.w * 1.6, 0.0, 1.0) * near * 0.80);
        }
        rock_mat = mat_rock(rock_base, in.world_pos, slope, near);
        sand_mat = mat_sand(sand, p, near);
        // Micro-relief : pente de la hauteur fictive par différences finies.
        let rockiness = clamp(in.splat.x + cliff_factor, 0.0, 1.0);
        let h0 = mat_height(p, rockiness);
        let hx = mat_height(p + vec2<f32>(1.5, 0.0), rockiness);
        let hy = mat_height(p + vec2<f32>(0.0, 1.5), rockiness);
        let bump = near * mix(0.55, 1.6, rockiness) * (1.0 - smoothstep(0.2, 0.6, in.splat.y));
        n = normalize(n + vec3<f32>(h0 - hx, h0 - hy, 0.0) * bump);
    }

    // Splat blend 4-canaux sommés à 1.0 (CPU garantit).
    var albedo =
        in.splat.x * rock_mat
      + in.splat.y * sand_mat
      + in.splat.z * veg;
    // Sol mouillé par l'averse : plus sombre, plus saturé.
    albedo = albedo * (1.0 - 0.32 * camera.view_pos.w);
    if (tparams.fog_color.a > 1.5) {
        // **Forêts lointaines** : sur l'île procédurale, `splat.w` est le
        // couvert forestier. Au-delà de la portée des arbres, on peint
        // leur canopée sur le sol — par bouquets là où le bois est
        // clairsemé, en nappe continue au cœur des massifs.
        let far = smoothstep(6000.0, 10500.0, in.view_dist);
        if (far > 0.0 && in.splat.w > 0.0) {
            let p = in.world_pos.xy;
            let grain = vnoise(p * 0.0046) * 0.6 + vnoise(p * 0.0131) * 0.4;
            // Très loin les bouquets sont sous-pixel : on prend leur moyenne.
            let clump = mix(smoothstep(0.34, 0.60, grain), 0.5, smoothstep(22000.0, 60000.0, in.view_dist));
            let cover = clamp(in.splat.w * 1.7, 0.0, 1.0) * mix(clump, 1.0, in.splat.w * in.splat.w);
            albedo = mix(albedo, FOREST * (0.70 + 0.75 * grain), cover * far * 0.92);
        }
    } else {
        albedo = albedo + in.splat.w * urban;
    }

    // Slope override : injecte du rock proportionnel au cliff_factor.
    albedo = mix(albedo, rock_mat, cliff_factor);
    // **Routes** : ruban d'asphalte peint sur le sol.
    let road = smoothstep(0.22, 0.55, in.overlay.y);
    albedo = mix(albedo, vec3<f32>(0.030, 0.030, 0.034) * (0.8 + 0.5 * detail), road);
    // **Rivières** : ruban d'eau vive qui descend les ravines.
    let river = smoothstep(0.22, 0.55, -in.overlay.y);
    let tw = camera.time_info.x;
    // Le courant suit la pente : deux couches de bruit advectées vers
    // l'aval, fondues en alternance pour ne jamais s'étirer.
    let down = -in.normal.xy / max(length(in.normal.xy), 0.02);
    let f1 = fract(tw * 0.35);
    let f2 = fract(tw * 0.35 + 0.5);
    let rp = in.world_pos.xy * 0.045;
    let flow = mix(
        vnoise(rp - down * f1 * 5.0),
        vnoise(rp + vec2<f32>(7.3, 2.1) - down * f2 * 5.0),
        abs(1.0 - 2.0 * f1),
    );
    let river_col = mix(vec3<f32>(0.010, 0.085, 0.130), vec3<f32>(0.035, 0.210, 0.260), flow);
    albedo = mix(albedo, river_col, river);
    // **Cascades et rapides** : l'eau blanchit dès que le lit s'incline,
    // en filets qui dévalent la pente.
    let rapid = river * smoothstep(0.07, 0.26, slope);
    let streak = mix(
        vnoise(rp * 1.6 - down * f1 * 14.0),
        vnoise(rp * 1.6 + vec2<f32>(3.7, 9.2) - down * f2 * 14.0),
        abs(1.0 - 2.0 * f1),
    );
    albedo = mix(albedo, vec3<f32>(0.80, 0.88, 0.92), rapid * (0.40 + 0.60 * streak));
    // Sable mouillé : plus sombre sur les 5 unités au-dessus de l'eau.
    albedo = albedo * (0.72 + 0.28 * smoothstep(0.0, 5.0, -in.depth));

    // **Lighting** : Lambert + ambient hemisphère + rim léger.
    let l = atmo_sun(camera.time_info, tparams.sun_dir.xyz);
    let amb = atmo_ambient(l.z);
    let sun_col = atmo_sun_color(l.z);
    let n_dot_l = max(dot(n, l), 0.0);
    // Hémisphère ambient : sky-up bleu pâle, ground-down marron — donne
    // un ambient occlusion gratuit pour les faces vers le bas.
    let sky_amb = vec3<f32>(0.40, 0.55, 0.70);
    let ground_amb = vec3<f32>(0.18, 0.14, 0.10);
    let hemi = mix(ground_amb, sky_amb, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
    // Ombre portée du décor : coupe surtout le soleil direct. Cuite
    // pour un soleil haut, elle s'efface quand il descend.
    let baked = in.overlay.x * smoothstep(0.15, 0.50, l.z);
    // Près de la caméra, l'ombre réelle du décor (elle suit le soleil et
    // le vent) remplace l'ombre cuite.
    let dyn_w = sun_shadow_weight(in.world_pos, camera.view_pos.xyz, l.z);
    var shade = baked;
    if (dyn_w > 0.0) {
        shade = mix(baked, 1.0 - sun_visibility(in.world_pos, 5.0), dyn_w);
    }
    var lit = albedo
            * (hemi * amb * 0.45 * (1.0 - 0.30 * shade)
               + sun_col * n_dot_l * 0.85 * (1.0 - 0.85 * shade)
                 * atmo_cloud_shade(in.world_pos.xy, camera.time_info.x, tparams.fog_color.a)
                 * (1.0 - 0.65 * camera.view_pos.w)
               + atmo_moon(l, n) + local_light(in.world_pos, n, 0.0))
            * tparams.sun_dir.w;

    // **Rim light** — fresnel grand angle qui souligne les crêtes
    // contre le ciel. Plus visible quand on regarde un sommet à
    // contre-jour.
    let to_view = normalize(camera.view_pos.xyz - in.world_pos);
    let fresnel = pow(1.0 - max(dot(n, to_view), 0.0), 3.0);
    let rim_col = vec3<f32>(1.0, 0.85, 0.55) * 0.25 * fresnel * atmo_day(l.z);
    lit = lit + rim_col;

    // **Specular subtil sur rock** — un highlight Blinn-Phong étroit
    // pour faire briller les surfaces de roche humides ou polies.
    let half_v = normalize(l + to_view);
    let spec = pow(max(dot(n, half_v), 0.0), 32.0);
    // Reflets : discrets sur la roche, vifs sur l'eau des rivières.
    let spec_strength = (in.splat.x + cliff_factor) * 0.03 * (1.0 - river) + river * 0.25;
    lit = lit + sun_col * spec * spec_strength;

    let final_color = apply_fog(lit, in.world_pos);

    return vec4<f32>(final_color, 1.0);
}
