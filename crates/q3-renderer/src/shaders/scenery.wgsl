// Décor statique instancié (végétation, rochers, cases) — pipeline léger.
//
// Aucun sampler, aucune texture : couleur par sommet × teinte d'instance,
// éclairage hémisphère + soleil en demi-Lambert, même fog que le terrain.
// Les instances vivent dans un buffer GPU écrit UNE fois au chargement ;
// le vent et le fondu de distance sont calculés ici, dans le vertex shader.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec4<f32>,
    inv_view_proj_rot: mat4x4<f32>,
    time_info: vec4<f32>,
};
@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct SceneryParams {
    sun_dir: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>, // x=near y=far z=densité
    mist: array<vec4<f32>, 3>, // cuvettes à brume (cf. atmo.wgsl)
};
@group(1) @binding(0) var<uniform> params: SceneryParams;
// Bruit raccordable des matières : 4 canaux indépendants, 16 cellules par
// tuile (cf. `noise_mips` côté Rust).
@group(1) @binding(1) var noise_tex: texture_2d<f32>;
@group(1) @binding(2) var noise_samp: sampler;


// ─── Ombres dynamiques du décor ────────────────────────────────────
// Carte de profondeur vue du soleil, centrée sur la caméra (cf.
// `Renderer::render`, passe « scenery-shadow »).
struct SunShadow {
    view_proj: mat4x4<f32>,
};
@group(2) @binding(0) var<uniform> sun_shadow: SunShadow;
@group(2) @binding(1) var shadow_map: texture_depth_2d;
@group(2) @binding(2) var shadow_cmp: sampler_comparison;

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
    // Sommet : position locale (Z vers le haut) + amplitude de vent.
    @location(0) pos_sway: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    // Instance.
    @location(3) origin_scale: vec4<f32>,
    // x=cos(yaw) y=sin(yaw) z=phase du vent w=distance max d'affichage
    @location(4) rot_phase_dist: vec4<f32>,
    @location(5) tint: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    // Voile atmosphérique, calculé par sommet (cf. atmo.wgsl::atmo_veil).
    @location(2) veil: vec4<f32>,
    // Part de soleil reçue (ombres dynamiques), calculée par sommet :
    // l'herbe se recouvre trop pour payer un filtrage par pixel.
    @location(3) sunlit: f32,
    // Lumière qui traverse le feuillage quand on regarde vers le soleil.
    @location(4) glow: f32,
    // Position dans l'objet (avant le vent), décalée par instance : les
    // motifs de matière y sont accrochés, donc ils ne glissent pas.
    @location(5) local: vec3<f32>,
    // x = matière (alpha de la couleur de sommet), y = distance à la caméra.
    @location(6) info: vec2<f32>,
    @location(7) world: vec3<f32>,
    // Normale horizontale dans le repère de l'objet : sur une palme, elle
    // pointe de la nervure vers le bord (nulle sur la nervure).
    @location(8) side: vec2<f32>,
    @location(9) nz: f32,
    // Lampes et explosions proches (par sommet ; au pixel sur les murs).
    @location(10) lamps: vec3<f32>,
};

// Lumières locales reçues par le fragment en cours.
var<private> lamps: vec3<f32>;

// Position monde d'un sommet : échelle (avec fondu de distance),
// rotation de l'instance, puis vent.
fn scenery_world(in: VsIn) -> vec3<f32> {
    let origin = in.origin_scale.xyz;
    let c = in.rot_phase_dist.x;
    let s = in.rot_phase_dist.y;
    let phase = in.rot_phase_dist.z;
    let max_dist = in.rot_phase_dist.w;

    // Fondu de distance : l'instance rétrécit jusqu'à disparaître sur les
    // derniers 18 % de sa portée — pas de « pop » à l'apparition.
    let inst_dist = length(origin - camera.view_pos.xyz);
    let fade = 1.0 - smoothstep(max_dist * 0.82, max_dist, inst_dist);
    let scale = in.origin_scale.w * fade;

    let lp = in.pos_sway.xyz * scale;
    var world = origin + vec3<f32>(lp.x * c - lp.y * s, lp.x * s + lp.y * c, lp.z);

    // Vent : balancement lent + rafale, proportionnel au poids du sommet.
    let t = camera.time_info.x;
    let sway = in.pos_sway.w * scale;
    let wave = sin(t * 1.25 + phase + origin.x * 0.004)
             + 0.45 * sin(t * 2.9 + phase * 1.7 + origin.y * 0.006);
    return world + vec3<f32>(0.80, 0.55, 0.0) * (wave * sway);
}

// Passe d'ombre : profondeur vue du soleil, sans fragment shader.
@vertex
fn vs_shadow(in: VsIn) -> @builtin(position) vec4<f32> {
    return sun_shadow.view_proj * vec4<f32>(scenery_world(in), 1.0);
}

// Sommet complet, commun aux trois niveaux de rendu.
fn scenery_vertex(in: VsIn) -> VsOut {
    var out: VsOut;
    let c = in.rot_phase_dist.x;
    let s = in.rot_phase_dist.y;
    let world = scenery_world(in);

    out.clip_pos = camera.view_proj * vec4<f32>(world, 1.0);
    out.local = in.pos_sway.xyz * in.origin_scale.w + vec3<f32>(in.rot_phase_dist.z * 37.0, in.rot_phase_dist.z * 11.0, 0.0);
    out.world = world;
    out.side = in.normal.xy;
    out.nz = in.normal.z;
    out.info = vec2<f32>(in.color.a, distance(world, camera.view_pos.xyz));
    out.normal = vec3<f32>(
        in.normal.x * c - in.normal.y * s,
        in.normal.x * s + in.normal.y * c,
        in.normal.z,
    );
    // Couleurs de sommet et teintes sont saisies en valeurs « écran »
    // (sRGB) ; l'éclairage se fait en linéaire.
    // (Bâtiments : seul l'enduit prend la teinte de la maison.)
    let built = in.color.a < 0.36;
    let tint = select(in.tint.rgb * 2.0, vec3<f32>(1.0), built && in.color.a < 0.31);
    out.color = pow(in.color.rgb * tint, vec3<f32>(2.2));
    let sun = atmo_sun(camera.time_info, params.sun_dir.xyz);
    // Ombre des arbres voisins (et de l'objet sur lui-même), près de la
    // caméra seulement.
    out.sunlit = 1.0;
    let dyn_w = sun_shadow_weight(world, camera.view_pos.xyz, sun.z);
    // (Grands murs : l'ombre se calcule au pixel, dans `fs_main`.)
    if (dyn_w > 0.0 && !built) {
        let sc = sun_shadow.view_proj * vec4<f32>(world + out.normal * 6.0, 1.0);
        let vis = textureSampleCompareLevel(
            shadow_map, shadow_cmp, sc.xy * vec2<f32>(0.5, -0.5) + 0.5, sc.z - 14.0 / 60000.0,
        );
        out.sunlit = mix(1.0, vis, dyn_w * 0.85);
    }
    out.sunlit = out.sunlit * atmo_cloud_shade(world.xy, camera.time_info.x, params.fog_color.a)
               * (1.0 - 0.65 * camera.view_pos.w);
    // Translucidité : seuls les sommets souples (feuilles, brins) laissent
    // passer la lumière ; troncs et rochers ont un vent nul ou faible.
    let leaf = smoothstep(0.8, 2.0, in.pos_sway.w);
    let toward_sun = clamp(dot(normalize(world - camera.view_pos.xyz), sun), 0.0, 1.0);
    out.glow = leaf * toward_sun * toward_sun * toward_sun * smoothstep(0.0, 0.15, sun.z);
    out.lamps = vec3<f32>(0.0);
    if (!built) {
        out.lamps = local_light(world, out.normal, 0.7);
    }
    out.veil = atmo_veil(
        camera.view_pos.xyz, world, camera.time_info.x, sun,
        params.fog_color, params.fog_params,
        params.mist[0], params.mist[1], params.mist[2],
    );
    return out;
}

// Bruit des matières « en volume » : deux coupes croisées de la texture
// (une seule s'étire en traînées sur les faces qui lui sont parallèles).
// `cell` = taille d'une cellule de bruit en unités monde ; le niveau de
// mip est choisi d'après la distance (les motifs trop fins pour l'écran
// se fondent d'eux-mêmes en gris moyen, sans scintiller).
fn mat_tex(p: vec3<f32>, cell: f32, dist: f32) -> vec4<f32> {
    let s = 1.0 / (cell * 16.0);
    // Un pixel couvre ~0,0012 × distance unités ; un texel, cell / 16.
    let lod = log2(max(dist * 0.0012 * 16.0 / cell, 1.0));
    let a = textureSampleLevel(noise_tex, noise_samp, (p.xy + p.z * vec2<f32>(0.37, 0.71)) * s, lod);
    let b = textureSampleLevel(noise_tex, noise_samp, (p.yz * 1.13 + p.x * vec2<f32>(0.53, 0.29)) * s + vec2<f32>(0.37, 0.61), lod);
    return 0.5 * (a + b.gbar);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    return scenery_vertex(in);
}

// ─── Niveau léger : herbe, fleurs, canne ───────────────────────────
// Ces objets n'ont ni matière ni découpe : moins de données par sommet,
// et pas de `discard`, donc le test de profondeur précoce reste actif
// (l'herbe se recouvre beaucoup).
struct VsPlain {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) veil: vec4<f32>,
    @location(3) sunlit: f32,
    @location(4) glow: f32,
    @location(5) lamps: vec3<f32>,
};

@vertex
fn vs_plain(in: VsIn) -> VsPlain {
    let full = scenery_vertex(in);
    var out: VsPlain;
    out.clip_pos = full.clip_pos;
    out.normal = full.normal;
    out.color = full.color;
    out.veil = full.veil;
    out.sunlit = full.sunlit;
    out.glow = full.glow;
    out.lamps = full.lamps;
    return out;
}

// Décor végétal : le sol et les feuilles voisines renvoient une lumière
// verte et chaude sur les troncs et le dessous des houppiers.
// Éclairage commun : hémisphère + soleil en demi-Lambert + contre-jour.
// `spec` = reflet du soleil déjà calculé (0 si la matière n'en a pas).
fn scenery_light(albedo: vec3<f32>, n: vec3<f32>, occl: f32, sunlit: f32, glow: f32, spec: f32) -> vec3<f32> {
    return scenery_light_over(vec3<f32>(0.26, 0.30, 0.14), albedo, n, occl, sunlit, glow, spec);
}

// `ground_amb` = lumière renvoyée d'en dessous.
fn scenery_light_over(ground_amb: vec3<f32>, albedo: vec3<f32>, n: vec3<f32>, occl: f32, sunlit: f32, glow: f32, spec: f32) -> vec3<f32> {
    let l = atmo_sun(camera.time_info, params.sun_dir.xyz);
    // Demi-Lambert : le feuillage à contre-jour ne tombe pas au noir.
    let wrap = clamp((dot(n, l) + 0.35) / 1.35, 0.0, 1.0);
    let sky_amb = vec3<f32>(0.40, 0.55, 0.70);
    let hemi = mix(ground_amb, sky_amb, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
    let sun_col = atmo_sun_color(l.z);
    let lit = albedo * (hemi * atmo_ambient(l.z) * 0.95 * occl + sun_col * wrap * 0.85 * sunlit * (0.6 + 0.4 * occl))
            + sun_col * spec * sunlit;
    // Contre-jour : la face à l'ombre s'allume d'un vert-jaune chaud.
    let through = albedo * vec3<f32>(1.35, 1.30, 0.45) * sun_col * (glow * (1.0 - wrap) * sunlit * 0.9);
    return (lit + through + albedo * (lamps + atmo_moon(l, n)) * occl) * params.sun_dir.w;
}

@fragment
fn fs_plain(in: VsPlain, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    lamps = in.lamps;
    let col = scenery_light(in.color, n, 1.0, in.sunlit, in.glow, 0.0);
    return vec4<f32>(col * in.veil.a + in.veil.rgb, 1.0);
}

// ─── Bâtiments ─────────────────────────────────────────────────────
// Matières sous 0,36 (cf. `q3-engine/src/buildings.rs`) : enduit 84,
// peinture 74, tôle 64, bois 54, verre 44, béton 34, lampe 24 (sur 255).
// `n` est la normale monde, `in.side` la normale dans le repère du bâtiment.
fn building_color(in: VsOut, n0: vec3<f32>, front: bool) -> vec3<f32> {
    let code = in.info.x * 255.0;
    let dist = in.info.y;
    let p = in.local;
    let sun = atmo_sun(camera.time_info, params.sun_dir.xyz);
    let night = 1.0 - smoothstep(-0.04, 0.16, sun.z);
    let v = normalize(camera.view_pos.xyz - in.world);
    var n = n0;
    var ln = vec3<f32>(in.side, in.nz);
    if (!front) { ln = -ln; }
    let fine = 1.0 - smoothstep(700.0, 2000.0, dist);
    var albedo = in.color;
    var occl = 1.0;
    var gloss = 0.0;
    var power = 24.0;
    var emit = vec3<f32>(0.0);
    // Abscisse le long du mur, pour les motifs verticaux.
    let along = select(p.x, p.y, abs(ln.x) > abs(ln.y));

    if (code > 79.0) {
        // ── Enduit : taloché, coulures sous les bords, pied humide.
        let big = mat_tex(p, 46.0, dist);
        let grain = mat_tex(p, 2.4, dist);
        albedo = albedo * (0.86 + 0.28 * big.r) * mix(1.0, 0.90 + 0.20 * grain.r, fine);
        let drip = textureSampleLevel(noise_tex, noise_samp, vec2<f32>(along * 0.019, p.z * 0.0016), log2(max(dist * 0.0012 * 4.9, 1.0)));
        albedo = albedo * (1.0 - 0.17 * smoothstep(0.58, 0.86, drip.g) * (1.0 - abs(ln.z)));
        let foot = (1.0 - smoothstep(0.0, 34.0, p.z + (big.g - 0.5) * 30.0)) * (1.0 - abs(ln.z));
        albedo = mix(albedo, albedo * vec3<f32>(0.52, 0.47, 0.38), foot * 0.6);
        n = normalize(n + (grain.gba - 0.5) * 0.22 * fine);
    } else if (code > 69.0) {
        // ── Peinture : lisse, à peine usée.
        let wear = mat_tex(p, 18.0, dist);
        albedo = albedo * (0.90 + 0.20 * wear.r);
        gloss = 0.10;
    } else if (code > 59.0) {
        // ── Tôle ondulée : ondes dans le sens de la pente, rouille, joints.
        var across = select(p.y, p.x, abs(ln.y) > abs(ln.x));
        var dir = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(ln.y) > abs(ln.x));
        let wave = across / 7.0 * 6.2831853;
        let ribs = 1.0 - smoothstep(500.0, 1500.0, dist);
        // Direction monde des ondes : rotation de l'instance, retrouvée
        // par les dérivées de la position.
        let slope = cos(wave) * 0.55 * ribs;
        let dx = dpdx(in.world); let dy = dpdy(in.world);
        let ax = dpdx(dot(p, dir)); let ay = dpdy(dot(p, dir));
        let t = (dx * ax + dy * ay) / max(ax * ax + ay * ay, 1e-6);
        let tang = t - n * dot(t, n);
        if (dot(tang, tang) > 1e-6) { n = normalize(n - normalize(tang) * slope); }
        occl = 1.0 - 0.28 * ribs * (0.5 - 0.5 * sin(wave));
        let rust = mat_tex(p, 26.0, dist);
        let spots = smoothstep(0.58, 0.78, rust.r * 0.7 + rust.g * 0.3);
        albedo = albedo * (0.82 + 0.36 * rust.b);
        albedo = mix(albedo, vec3<f32>(0.17, 0.065, 0.025), spots * 0.65);
        gloss = 0.30 * (1.0 - spots);
        power = 32.0;
    } else if (code > 49.0) {
        // ── Bois : planches et veines.
        let w = select(p.z, along, abs(ln.z) > 0.5) / 11.0;
        let board = abs(fract(w) - 0.5) * 2.0;
        let id = atmo_hash(vec2<f32>(floor(w), 3.0));
        let vein = textureSampleLevel(noise_tex, noise_samp, vec2<f32>((p.x + p.y) * 0.004 + id, w * 0.35), 0.0);
        albedo = albedo * mix(1.0, (0.78 + 0.30 * id) * (0.78 + 0.44 * vein.r), fine);
        let joint = smoothstep(0.90, 0.99, board) * fine;
        albedo = albedo * (1.0 - 0.6 * joint);
        occl = 1.0 - 0.4 * joint;
    } else if (code > 39.0) {
        // ── Verre : reflet du ciel ; la nuit, une pièce sur deux est allumée.
        let r = reflect(-v, n);
        let sky = mix(vec3<f32>(0.20, 0.24, 0.20), vec3<f32>(0.42, 0.62, 0.86), smoothstep(-0.1, 0.5, r.z));
        let fresnel = 0.16 + 0.84 * pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 4.0);
        albedo = albedo * 0.16;
        emit = sky * fresnel * atmo_ambient(sun.z) * 0.9;
        let room = atmo_hash(floor(in.world.xy / 90.0) + floor(in.world.z / 124.0) * 7.0);
        emit = emit + vec3<f32>(1.0, 0.62, 0.26) * (night * step(0.48, room) * (0.45 + 0.5 * room));
        gloss = 1.2;
        power = 180.0;
    } else if (code > 29.0) {
        // ── Béton : nuages, grain, mousse sur les dessus.
        let big = mat_tex(p, 34.0, dist);
        let grain = mat_tex(p, 1.9, dist);
        albedo = albedo * (0.76 + 0.48 * big.r) * mix(1.0, 0.84 + 0.32 * grain.r, fine);
        albedo = mix(albedo, vec3<f32>(0.10, 0.12, 0.06), smoothstep(0.62, 0.82, big.g) * 0.35);
    } else {
        // ── Lampe : éteinte en plein jour.
        emit = albedo * (0.10 + 3.2 * night);
    }

    var sunlit = in.sunlit;
    let dyn_w = sun_shadow_weight(in.world, camera.view_pos.xyz, sun.z);
    if (dyn_w > 0.0) {
        sunlit = sunlit * mix(1.0, sun_visibility(in.world + n0 * 3.0, 5.0), dyn_w);
    }
    // Sous un toit, le ciel n'éclaire presque plus les plafonds.
    occl = occl * mix(1.0, 0.72, smoothstep(0.4, 1.0, -n0.z));
    var spec = 0.0;
    if (gloss > 0.0) {
        spec = pow(max(dot(n, normalize(sun + v)), 0.0), power) * gloss;
    }
    // La nuit, les façades claires ne doivent pas luire d'elles-mêmes : moins
    // de lumière du ciel, mais celle des lampes reste entière.
    let dim = mix(0.50, 1.0, atmo_day(sun.z));
    occl = occl * dim;
    lamps = local_light(in.world, n, 0.0) / dim;
    // (Planchers et murs renvoient une lumière neutre, pas celle de l'herbe.)
    let col = scenery_light_over(vec3<f32>(0.40, 0.37, 0.32), albedo, n, occl, sunlit, 0.0, spec) + emit;
    return col * in.veil.a + in.veil.rgb;
}

// ─── Matières ──────────────────────────────────────────────────────
// Partie **grossière** d'une matière : ce qui se voit encore de loin
// (masses claires et sombres, sillons, mousse). Aucune découpe.
struct Surf {
    albedo: vec3<f32>,
    occl: f32,
    // Bruit à grande échelle de la matière, réutilisé par le détail fin.
    big: vec4<f32>,
};

fn surf_coarse(in: VsOut, n: vec3<f32>, front: bool) -> Surf {
    var s: Surf;
    s.albedo = in.color;
    s.occl = 1.0;
    s.big = vec4<f32>(0.5);
    let mat = in.info.x;
    let dist = in.info.y;
    let p = in.local;
    if (mat >= 0.88 && mat < 0.95) {
        // Palme : nervure centrale, plus jaune.
        let across = clamp(length(in.side) / 0.514, 0.0, 1.0);
        s.albedo = mix(s.albedo, vec3<f32>(0.42, 0.44, 0.14), (1.0 - smoothstep(0.03, 0.10, across)) * 0.7);
    } else if (mat > 0.70 && mat < 0.81) {
        // Masse de feuillage : bouquets clairs et sombres.
        s.big = mat_tex(p, 30.0, dist);
        let clump = s.big.r;
        s.albedo = s.albedo * (0.50 + 0.85 * clump);
        // Jeunes feuilles plus jaunes sur les bouquets clairs, vieilles
        // feuilles plus bleues dans les creux.
        s.albedo = mix(s.albedo, s.albedo * vec3<f32>(1.50, 1.25, 0.50), smoothstep(0.55, 0.85, s.big.g) * 0.50);
        s.albedo = mix(s.albedo, s.albedo * vec3<f32>(0.70, 0.95, 0.95), smoothstep(0.55, 0.85, s.big.b) * 0.35);
        // Creux entre les bouquets : plus sombres.
        s.occl = 0.45 + 0.55 * smoothstep(0.25, 0.65, clump);
        // Intérieur du houppier : dans l'ombre.
        if (!front) {
            s.occl = s.occl * 0.5;
        }
    } else if (mat > 0.50 && mat <= 0.70) {
        // Écorce : sillons verticaux, plaques, mousse au pied.
        let lod = log2(max(dist * 0.0012 * 16.0 / 1.8, 1.0));
        s.big = textureSampleLevel(noise_tex, noise_samp, vec2<f32>((p.x + p.y) * 0.035, p.z * 0.0028), lod);
        let groove = s.big.r * 0.65 + s.big.g * 0.35;
        s.albedo = s.albedo * (0.45 + 1.05 * groove) * (0.85 + 0.30 * s.big.b);
        let moss = smoothstep(0.55, 0.75, s.big.a) * (1.0 - smoothstep(20.0, 150.0, abs(p.z)));
        s.albedo = mix(s.albedo, vec3<f32>(0.035, 0.085, 0.020), moss * 0.55);
        s.occl = 0.60 + 0.40 * groove;
    } else if (mat <= 0.50) {
        // Roche : masses claires et sombres, mousse sur le dessus.
        s.big = mat_tex(p, 14.0, dist);
        let mass = s.big.r;
        s.albedo = s.albedo * (0.65 + 0.70 * mass);
        s.occl = 0.55 + 0.45 * smoothstep(0.30, 0.60, mass);
        let top = smoothstep(0.35, 0.85, n.z);
        s.albedo = mix(s.albedo, vec3<f32>(0.030, 0.090, 0.022) * (0.7 + 0.6 * mass), top * smoothstep(0.50, 0.68, s.big.a) * 0.75);
    }
    return s;
}

// ─── Niveau lointain : matières grossières, sans découpe ───────────
@fragment
fn fs_far(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    if (in.info.x < 0.36) {
        return vec4<f32>(building_color(in, n, front), 1.0);
    }
    lamps = in.lamps;
    let s = surf_coarse(in, n, front);
    let col = scenery_light(s.albedo, n, s.occl, in.sunlit, in.glow, 0.0);
    return vec4<f32>(col * in.veil.a + in.veil.rgb, 1.0);
}

// ─── Niveau complet : détail fin et découpe des feuilles ───────────
@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    let mat = in.info.x;
    let dist = in.info.y;
    let p = in.local;
    lamps = in.lamps;
    let tuft = mat >= 0.81 && mat < 0.88;
    if (tuft) {
        // ── Touffe de feuilles. Sa normale porte l'éclairage de la masse
        // (elle ne se retourne donc pas au dos du carré) ; sa longueur
        // donne la distance au centre de la touffe : 0 au cœur, 1 au bord
        // du cercle inscrit, 2 aux coins.
        let rr = (dot(in.normal, in.normal) * 1.5 - 1.0) * 4.0;
        let f = mat_tex(p, 6.0, dist);
        // Bord déchiqueté et trous entre les feuilles.
        if (rr + (0.5 - f.r) * 1.5 > 0.78) {
            discard;
        }
        let leaf = smoothstep(0.30, 0.62, f.g);
        var albedo = in.color * (0.50 + 0.75 * leaf) * mix(0.80, 1.12, clamp(rr, 0.0, 1.0));
        // Jeunes pousses plus jaunes, par touches.
        albedo = mix(albedo, albedo * vec3<f32>(1.45, 1.22, 0.55), smoothstep(0.60, 0.85, f.b) * 0.45);
        n = normalize(n + (f.gba - 0.5) * 1.5);
        let occl = (0.50 + 0.50 * clamp(rr, 0.0, 1.0)) * (0.60 + 0.40 * leaf);
        let l = atmo_sun(camera.time_info, params.sun_dir.xyz);
        let v = normalize(camera.view_pos.xyz - in.world);
        let spec = pow(max(dot(n, normalize(l + v)), 0.0), 24.0) * 0.12 * leaf;
        let col = scenery_light(albedo, n, occl, in.sunlit, in.glow, spec);
        return vec4<f32>(col * in.veil.a + in.veil.rgb, 1.0);
    }
    // Feuilles et brins sont à double face.
    if (!front) {
        n = -n;
    }
    if (mat < 0.36) {
        return vec4<f32>(building_color(in, n, front), 1.0);
    }
    let s = surf_coarse(in, n, front);
    var albedo = s.albedo;
    var occl = s.occl;
    var sheen = 0.0; // reflet du soleil
    // Détail fin : plein sous 900u, éteint à 2 200u.
    let fine = 1.0 - smoothstep(900.0, 2200.0, dist);

    if (fine > 0.0) {
        if (mat >= 0.88 && mat < 0.95) {
            // ── Palme / fronde : folioles séparées.
            let reach = length(in.side);
            let across = clamp(reach / 0.514, 0.0, 1.0); // 0 = nervure, 1 = bord
            let sd = in.side / max(reach, 0.0001);
            // Abscisse le long de la nervure (les folioles lui sont perpendiculaires).
            let along = (dot(p.xy, vec2<f32>(-sd.y, sd.x)) + p.z * 0.35) / 9.0;
            let gap = abs(fract(along) - 0.5) * 2.0; // 0 = axe de la foliole, 1 = interstice
            // Les folioles s'affinent et s'écartent vers le bord.
            if (across > 0.10 && gap > mix(1.2, mix(0.95, 0.50, smoothstep(0.10, 1.0, across)), fine)) {
                discard;
            }
            // Chaque foliole est pliée en gouttière : claire sur l'axe, sombre au pli.
            let fold = mix(1.0, 0.70 + 0.45 * (1.0 - gap), fine);
            let tone = 0.85 + 0.30 * atmo_hash(vec2<f32>(floor(along), floor(p.z * 0.02)));
            albedo = albedo * fold * mix(1.0, tone, fine);
            occl = 1.0 - 0.30 * gap * fine;
            sheen = 0.22 * fine;
        } else if (mat > 0.70 && mat < 0.81) {
            // ── Masse de feuillage : la boule lisse devient un amas de feuilles.
            let f = mat_tex(p, 5.0, dist);
            // Silhouette déchiquetée : plus on regarde la masse de biais,
            // plus elle est trouée ; de face elle reste presque pleine.
            let v = normalize(camera.view_pos.xyz - in.world);
            let rim = 1.0 - abs(dot(n, v));
            if (f.r < mix(0.30, 0.60, rim) * fine) {
                discard;
            }
            // Feuilles nettes : taches claires séparées par des ombres.
            let leaf = smoothstep(0.38, 0.58, f.r);
            albedo = albedo * mix(1.0, 0.40 + 1.00 * leaf, fine);
            occl = occl * mix(1.0, 0.55 + 0.45 * leaf, fine);
            // Chaque feuille a son orientation : la lumière accroche par touches.
            n = normalize(n + (f.gba - 0.5) * 2.4 * fine);
            sheen = 0.14 * fine * leaf;
        } else if (mat > 0.50 && mat <= 0.70) {
            // ── Écorce : le relief des sillons accroche la lumière.
            let groove = s.big.r * 0.65 + s.big.g * 0.35;
            n = normalize(n + vec3<f32>(n.y, -n.x, 0.0) * (groove - 0.5) * 1.6 * fine);
        } else if (mat <= 0.50) {
            // ── Roche : grain, fissures, lichen.
            let f = mat_tex(p, 2.2, dist);
            let crack = (1.0 - smoothstep(0.0, 0.035, abs(s.big.g - 0.5))) * fine;
            albedo = albedo * mix(1.0, 0.66 + 0.68 * f.r, fine);
            albedo = mix(albedo, albedo * 0.22, crack * 0.8);
            // Lichen clair par plaques.
            albedo = mix(albedo, vec3<f32>(0.32, 0.33, 0.20), smoothstep(0.62, 0.74, s.big.b) * 0.40 * fine);
            // Micro-relief : la normale suit le grain.
            n = normalize(n + vec3<f32>(f.g - 0.5, f.b - 0.5, 0.0) * 1.8 * fine);
            occl = occl * (1.0 - 0.5 * crack);
            sheen = 0.05 * fine;
        }
    }

    // Reflet du soleil sur les feuilles vernies et la roche.
    var spec = 0.0;
    if (sheen > 0.0) {
        let l = atmo_sun(camera.time_info, params.sun_dir.xyz);
        let v = normalize(camera.view_pos.xyz - in.world);
        spec = pow(max(dot(n, normalize(l + v)), 0.0), 24.0) * sheen;
    }
    let col = scenery_light(albedo, n, occl, in.sunlit, in.glow, spec);
    return vec4<f32>(col * in.veil.a + in.veil.rgb, 1.0);
}
