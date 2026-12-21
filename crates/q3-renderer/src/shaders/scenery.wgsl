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
};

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

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let c = in.rot_phase_dist.x;
    let s = in.rot_phase_dist.y;
    let world = scenery_world(in);

    out.clip_pos = camera.view_proj * vec4<f32>(world, 1.0);
    out.normal = vec3<f32>(
        in.normal.x * c - in.normal.y * s,
        in.normal.x * s + in.normal.y * c,
        in.normal.z,
    );
    // Couleurs de sommet et teintes sont saisies en valeurs « écran »
    // (sRGB) ; l'éclairage se fait en linéaire.
    out.color = pow(in.color.rgb * in.tint.rgb * 2.0, vec3<f32>(2.2));
    let sun = atmo_sun(camera.time_info, params.sun_dir.xyz);
    // Ombre des arbres voisins (et de l'objet sur lui-même), près de la
    // caméra seulement.
    out.sunlit = 1.0;
    let dyn_w = sun_shadow_weight(world, camera.view_pos.xyz, sun.z);
    if (dyn_w > 0.0) {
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
    out.veil = atmo_veil(
        camera.view_pos.xyz, world, camera.time_info.x, sun.z,
        params.fog_color, params.fog_params,
        params.mist[0], params.mist[1], params.mist[2],
    );
    return out;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    // Feuilles et brins sont à double face.
    if (!front) {
        n = -n;
    }
    let l = atmo_sun(camera.time_info, params.sun_dir.xyz);
    // Demi-Lambert : le feuillage à contre-jour ne tombe pas au noir.
    let wrap = clamp((dot(n, l) + 0.35) / 1.35, 0.0, 1.0);
    let sky_amb = vec3<f32>(0.40, 0.55, 0.70);
    let ground_amb = vec3<f32>(0.20, 0.17, 0.11);
    let hemi = mix(ground_amb, sky_amb, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
    let sunlit = in.sunlit;
    let lit = in.color * (hemi * atmo_ambient(l.z) * 0.70 + atmo_sun_color(l.z) * wrap * 0.80 * sunlit)
            * params.sun_dir.w;

    // Contre-jour : la face à l'ombre s'allume d'un vert-jaune chaud.
    let through = in.color * vec3<f32>(1.35, 1.30, 0.45) * atmo_sun_color(l.z)
                * (in.glow * (1.0 - wrap) * sunlit * 0.9 * params.sun_dir.w);

    return vec4<f32>((lit + through) * in.veil.a + in.veil.rgb, 1.0);
}
