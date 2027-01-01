// Personnages (bots, joueurs distants) et armes qu'ils tiennent.
//
// Les modèles d'origine ont quelques centaines de triangles et des textures
// sans relief. Ici :
//   * chaque triangle est subdivisé à la volée en surface courbe (triangles
//     PN), d'autant plus finement que le personnage est proche ;
//   * le relief, le métal, le tissu et la peau sont déduits de la texture ;
//   * la lumière est celle du lieu : soleil, ciel, ombres et brume sur les
//     cartes terrain, lightgrid de la map dans les arènes.
//
// Précédé de `atmo.wgsl` (cf. `concat!` côté Rust).

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec4<f32>, // w = pluie (0..1)
    inv_view_proj_rot: mat4x4<f32>,
    time_info: vec4<f32>,
};
@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct Env {
    sun_dir: vec4<f32>,
    fog_color: vec4<f32>,
    fog_params: vec4<f32>,
    mist: array<vec4<f32>, 3>,
    // x = 1 sur une carte terrain, 0 dans une arène.
    mode: vec4<f32>,
};
@group(1) @binding(0) var<uniform> env: Env;
@group(1) @binding(1) var noise_tex: texture_2d<f32>;
@group(1) @binding(2) var noise_samp: sampler;

struct SunShadow {
    view_proj: mat4x4<f32>,
};
@group(2) @binding(0) var<uniform> sun_shadow: SunShadow;
@group(2) @binding(1) var shadow_map: texture_depth_2d;
@group(2) @binding(2) var shadow_cmp: sampler_comparison;

struct Instance {
    model: mat4x4<f32>,
    color: vec4<f32>,
    // Lightgrid : ambiante (w = 1 si fournie), dirigée, direction.
    ambient: vec4<f32>,
    directed: vec4<f32>,
    light_dir: vec4<f32>,
    // x = mélange des deux images d'animation, y/z = ces images,
    // w = subdivisions par arête.
    anim: vec4<f32>,
};
@group(3) @binding(0) var<uniform> inst: Instance;

// Sommets de toutes les images : xy|z (entiers MD3), normale de forme,
// normale d'éclairage.
@group(4) @binding(0) var<storage, read> frames: array<vec4<u32>>;
// [0] = (nb de sommets, nb d'images) ; puis par sommet : uv, occlusion, rondeur.
@group(4) @binding(1) var<storage, read> verts: array<vec4<f32>>;
@group(4) @binding(2) var<storage, read> tris: array<u32>;

@group(5) @binding(0) var diffuse_tex: texture_2d<f32>;
@group(5) @binding(1) var diffuse_smp: sampler;

struct Corner {
    pos: vec3<f32>,
    shape_n: vec3<f32>,
    light_n: vec3<f32>,
    data: vec4<f32>,
};

fn unpack_normal(p: u32) -> vec3<f32> {
    let e = unpack2x16snorm(p);
    var n = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
        n = vec3<f32>((1.0 - abs(n.yx)) * s, n.z);
    }
    return normalize(n);
}

fn unpack_position(v: vec4<u32>) -> vec3<f32> {
    let x = f32(bitcast<i32>(v.x << 16u) >> 16u);
    let y = f32(bitcast<i32>(v.x) >> 16u);
    let z = f32(bitcast<i32>(v.y << 16u) >> 16u);
    return vec3<f32>(x, y, z) / 64.0;
}

fn corner(index: u32) -> Corner {
    let count = u32(verts[0].x);
    let last = u32(verts[0].y) - 1u;
    let a = frames[min(u32(inst.anim.y), last) * count + index];
    let b = frames[min(u32(inst.anim.z), last) * count + index];
    let t = inst.anim.x;
    var c: Corner;
    c.pos = mix(unpack_position(a), unpack_position(b), t);
    c.shape_n = normalize(mix(unpack_normal(a.z), unpack_normal(b.z), t) + vec3<f32>(0.0, 0.0, 1e-5));
    c.light_n = normalize(mix(unpack_normal(a.w), unpack_normal(b.w), t) + vec3<f32>(0.0, 0.0, 1e-5));
    c.data = verts[index + 1u];
    return c;
}

// Point de contrôle au tiers de l'arête i → j. La rondeur du sommet (0 sur
// une arête vive) est la même pour tous les triangles qui le partagent : les
// surfaces voisines restent jointives.
fn edge_point(i: Corner, j: Corner) -> vec3<f32> {
    let w = dot(j.pos - i.pos, i.shape_n) * i.data.w;
    return (2.0 * i.pos + j.pos - w * i.shape_n) / 3.0;
}

struct Surface {
    pos: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    occl: f32,
};

fn surface(vid: u32, tri: u32) -> Surface {
    let a = corner(tris[tri * 3u]);
    let b = corner(tris[tri * 3u + 1u]);
    let c = corner(tris[tri * 3u + 2u]);
    // Petit triangle numéro `t` d'une grille de n × n : rangée, puis rang.
    let n = inst.anim.w;
    let t = vid / 3u;
    let row = u32(floor(sqrt(f32(t)) + 0.0005));
    let k = t - row * row;
    let j = k / 2u;
    let corner_id = vid % 3u;
    var i_row = row;
    var i_col = j;
    if (k % 2u == 0u) {
        if (corner_id == 1u) { i_row = row + 1u; }
        if (corner_id == 2u) { i_row = row + 1u; i_col = j + 1u; }
    } else {
        if (corner_id == 1u) { i_row = row + 1u; i_col = j + 1u; }
        if (corner_id == 2u) { i_col = j + 1u; }
    }
    let v = f32(i_row - i_col) / n;
    let w = f32(i_col) / n;
    let u = f32(u32(n) - i_row) / n;

    var s: Surface;
    if (n < 1.5) {
        s.pos = a.pos * u + b.pos * v + c.pos * w;
    } else {
        // Triangle de Bézier cubique.
        let ab = edge_point(a, b);
        let ba = edge_point(b, a);
        let bc = edge_point(b, c);
        let cb = edge_point(c, b);
        let ca = edge_point(c, a);
        let ac = edge_point(a, c);
        let e = (ab + ba + bc + cb + ca + ac) / 6.0;
        let mid = e + (e - (a.pos + b.pos + c.pos) / 3.0) * 0.5;
        s.pos = a.pos * u * u * u + b.pos * v * v * v + c.pos * w * w * w
              + 3.0 * (ab * u * u * v + ba * u * v * v
                     + bc * v * v * w + cb * v * w * w
                     + ca * w * w * u + ac * w * u * u)
              + 6.0 * mid * u * v * w;
    }
    s.normal = a.light_n * u + b.light_n * v + c.light_n * w;
    let d = a.data * u + b.data * v + c.data * w;
    s.uv = d.xy;
    s.occl = d.z;
    return s;
}

struct VOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) world: vec3<f32>,
    @location(3) occl: f32,
    @location(4) veil: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) tri: u32) -> VOut {
    let s = surface(vid, tri);
    var out: VOut;
    let world = (inst.model * vec4<f32>(s.pos, 1.0)).xyz;
    out.clip_pos = camera.view_proj * vec4<f32>(world, 1.0);
    out.normal = (inst.model * vec4<f32>(s.normal, 0.0)).xyz;
    out.uv = s.uv;
    out.world = world;
    out.occl = s.occl;
    out.veil = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (env.mode.x > 0.5) {
        out.veil = atmo_veil(
            camera.view_pos.xyz, world, camera.time_info.x,
            atmo_sun(camera.time_info, env.sun_dir.xyz),
            env.fog_color, env.fog_params, env.mist[0], env.mist[1], env.mist[2],
        );
    }
    return out;
}

@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) tri: u32) -> @builtin(position) vec4<f32> {
    return sun_shadow.view_proj * (inst.model * vec4<f32>(surface(vid, tri).pos, 1.0));
}

// Identique à `SCENERY_SHADOW_HALF` côté Rust.
const SHADOW_HALF: f32 = 2200.0;

fn sun_visibility(pos: vec3<f32>, n: vec3<f32>, sun: vec3<f32>) -> f32 {
    let d = max(abs(pos.x - camera.view_pos.x), abs(pos.y - camera.view_pos.y));
    let weight = (1.0 - smoothstep(SHADOW_HALF * 0.78, SHADOW_HALF * 0.96, d)) * smoothstep(0.10, 0.24, sun.z);
    // Décalage vers le soleil : un texel de la carte fait 2 unités.
    let c = sun_shadow.view_proj * vec4<f32>(pos + n * 3.0 + sun * 4.0, 1.0);
    let uv = c.xy * vec2<f32>(0.5, -0.5) + 0.5;
    let texel = 1.0 / 2048.0;
    var lit = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            lit = lit + textureSampleCompareLevel(
                shadow_map, shadow_cmp, uv + vec2<f32>(f32(x), f32(y)) * texel, c.z - 2.0 / 60000.0);
        }
    }
    return mix(1.0, lit / 9.0, weight);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let n0 = normalize(in.normal);
    let v = normalize(camera.view_pos.xyz - in.world);
    let dist = distance(camera.view_pos.xyz, in.world);
    let texel = textureSample(diffuse_tex, diffuse_smp, in.uv);

    // ── Relief : les creux peints de la texture deviennent de vrais creux.
    // Deux échelles : gravures fines, puis plaques et plis.
    let px = 1.0 / vec2<f32>(textureDimensions(diffuse_tex));
    let fx = vec2<f32>(px.x * 1.5, 0.0);
    let fy = vec2<f32>(0.0, px.y * 1.5);
    let h_fine = vec2<f32>(
        sqrt(luma(textureSample(diffuse_tex, diffuse_smp, in.uv + fx).rgb)) - sqrt(luma(textureSample(diffuse_tex, diffuse_smp, in.uv - fx).rgb)),
        sqrt(luma(textureSample(diffuse_tex, diffuse_smp, in.uv + fy).rgb)) - sqrt(luma(textureSample(diffuse_tex, diffuse_smp, in.uv - fy).rgb)),
    );
    let h_wide = vec2<f32>(
        sqrt(luma(textureSampleBias(diffuse_tex, diffuse_smp, in.uv + fx * 4.0, 2.0).rgb)) - sqrt(luma(textureSampleBias(diffuse_tex, diffuse_smp, in.uv - fx * 4.0, 2.0).rgb)),
        sqrt(luma(textureSampleBias(diffuse_tex, diffuse_smp, in.uv + fy * 4.0, 2.0).rgb)) - sqrt(luma(textureSampleBias(diffuse_tex, diffuse_smp, in.uv - fy * 4.0, 2.0).rgb)),
    );
    // Grain de matière, visible de près seulement.
    let near = 1.0 - smoothstep(90.0, 320.0, dist);
    let grain = textureSample(noise_tex, noise_samp, in.uv * 9.0);
    let wear = textureSample(noise_tex, noise_samp, in.uv * 1.7).g;

    // ── Matière, devinée à la couleur.
    let base = texel.rgb;
    let hi = max(base.r, max(base.g, base.b));
    let lo = min(base.r, min(base.g, base.b));
    let sat = (hi - lo) / max(hi, 0.001);
    let lum = luma(base);
    let metal = (1.0 - smoothstep(0.25, 0.60, sat)) * smoothstep(0.015, 0.07, lum);
    // Peau : orangée, ni grise ni saturée, assez claire.
    let skin = smoothstep(0.25, 0.40, sat) * (1.0 - smoothstep(0.75, 0.90, sat))
             * step(base.g, base.r) * step(base.b, base.g) * smoothstep(0.10, 0.22, lum) * (1.0 - metal);

    // ── Repère tangent reconstruit à partir de l'écran.
    let dp1 = dpdx(in.world);
    let dp2 = dpdy(in.world);
    let du1 = dpdx(in.uv);
    let du2 = dpdy(in.uv);
    let p2 = cross(dp2, n0);
    let p1 = cross(n0, dp1);
    let tang = p2 * du1.x + p1 * du2.x;
    let bita = p2 * du1.y + p1 * du2.y;
    let inv = inverseSqrt(max(max(dot(tang, tang), dot(bita, bita)), 1e-20));
    var slope = h_fine * 1.5 + h_wide * 2.4;
    slope = slope + (grain.rg - 0.5) * near * mix(0.30, 0.12, metal) * (1.0 - 0.5 * skin);
    // Détail fin calculé ici, sans texture : pores de la peau, rayures du
    // métal. Même taille quelle que soit la texture ; s'efface avec la distance.
    let close = 1.0 - smoothstep(45.0, 150.0, dist);
    let guv = in.uv / (px * 1024.0);
    let pores = textureSample(noise_tex, noise_samp, guv * 27.0);
    let scratch = textureSample(noise_tex, noise_samp, guv * vec2<f32>(3.0, 46.0) + guv.yx * vec2<f32>(0.7, 2.0));
    let cloth = (1.0 - metal) * (1.0 - skin);
    // Armure peinte : couleur franche, verte ou bleue (le rouge et l'orange
    // sont aussi bien du cuir ou de la chair).
    let paint = cloth * smoothstep(0.45, 0.70, sat) * smoothstep(0.0, 0.04, max(base.g, base.b) - base.r);
    slope = slope + close * ((pores.rg - 0.5) * (0.42 * skin + 0.20 * cloth)
                           + vec2<f32>(0.10, 0.65) * (scratch.g - 0.5) * metal);
    slope = slope / max(1.0, length(slope) / 1.1);
    let n = normalize(n0 - (tang * slope.x + bita * slope.y) * inv);

    // ── Lumière du lieu.
    let outdoor = env.mode.x > 0.5;
    var l = normalize(vec3<f32>(0.35, 0.55, 0.85));
    var key = vec3<f32>(0.75, 0.72, 0.66);
    var sky = vec3<f32>(0.46, 0.48, 0.52);
    var ground = vec3<f32>(0.30, 0.28, 0.26);
    var gain = 1.0;
    let rain = clamp(camera.view_pos.w, 0.0, 1.0) * env.mode.x;
    if (outdoor) {
        l = atmo_sun(camera.time_info, env.sun_dir.xyz);
        let lit = sun_visibility(in.world, n0, l)
                * atmo_cloud_shade(in.world.xy, camera.time_info.x, env.fog_color.a) * (1.0 - 0.65 * rain);
        key = atmo_sun_color(l.z) * 1.25 * lit;
        let amb = atmo_ambient(l.z);
        sky = vec3<f32>(0.44, 0.56, 0.70) * amb;
        ground = vec3<f32>(0.27, 0.30, 0.16) * amb;
        gain = env.sun_dir.w;
    } else if (inst.ambient.w > 0.5) {
        l = normalize(inst.light_dir.xyz);
        key = inst.directed.rgb * 1.15;
        sky = inst.ambient.rgb * 1.10;
        ground = inst.ambient.rgb * 0.75;
    }

    // Creux : sommets enfouis (calculés au chargement) et fonds de gravure.
    let cavity = clamp(0.55 + 1.6 * sqrt(lum), 0.55, 1.0);
    let occl = in.occl * cavity;
    let albedo = base * inst.color.rgb * (0.90 + 0.20 * wear);

    // Les rebords peints portent une petite ombre dans les gravures.
    let l_uv = vec2<f32>(dot(l, tang), dot(l, bita)) * inv;
    let gx = dpdx(in.uv);
    let gy = dpdy(in.uv);
    let h0 = sqrt(lum);
    var over = 0.0;
    for (var i = 1; i <= 4; i = i + 1) {
        let s = f32(i);
        let p = textureSampleGrad(diffuse_tex, diffuse_smp, in.uv + l_uv * px * 2.2 * s, gx, gy).rgb;
        over = max(over, sqrt(luma(p)) - h0 - 0.05 * s * (0.4 + max(dot(n0, l), 0.0)));
    }
    key = key * (1.0 - clamp(over * 1.9, 0.0, 0.60) * near);

    let ndl = dot(n, l);
    let ndv = clamp(dot(n, v), 0.02, 1.0);
    let h = normalize(l + v);
    let ndh = clamp(dot(n, h), 0.0, 1.0);
    let vdh = clamp(dot(v, h), 0.0, 1.0);

    // Diffus. La peau laisse passer la lumière : terminateur doux et rouge.
    let soft = clamp((ndl + 0.15) / 1.15, 0.0, 1.0);
    let scatter = clamp((vec3<f32>(ndl) + vec3<f32>(0.50, 0.22, 0.14)) / vec3<f32>(1.50, 1.22, 1.14), vec3<f32>(0.0), vec3<f32>(1.0));
    let wrap = mix(vec3<f32>(soft), scatter, skin);
    let hemi = mix(ground, sky, n.z * 0.5 + 0.5);
    var near_light = local_light(in.world, n, 0.15);
    if (outdoor) {
        near_light = near_light + atmo_moon(l, n);
    }
    let diffuse = albedo * (1.0 - 0.55 * metal) * (hemi * occl + key * wrap * (0.6 + 0.4 * occl) + near_light * occl);

    // Reflet : GGX pour la source, ciel et sol réfléchis pour le reste.
    var rough = mix(0.66, 0.34, metal) + (wear - 0.5) * 0.22 + (grain.b - 0.5) * 0.12 * near;
    rough = mix(mix(rough, 0.46, skin * 0.8), 0.36, paint) + close * ((scratch.r - 0.5) * 0.30 * metal + (pores.b - 0.5) * 0.25 * skin);
    rough = clamp(rough - 0.25 * rain, 0.16, 0.95);
    // Relief plus fin qu'un pixel : reflet élargi plutôt que scintillant.
    let nx = dpdx(n);
    let ny = dpdy(n);
    rough = clamp(sqrt(sqrt(rough * rough * rough * rough + min(0.5 * (dot(nx, nx) + dot(ny, ny)), 0.18))), 0.16, 0.95);
    let f0 = mix(vec3<f32>(0.04), min(albedo * 1.6 + 0.05, vec3<f32>(0.95)), metal);
    let a2 = rough * rough * rough * rough;
    let dd = ndh * ndh * (a2 - 1.0) + 1.0;
    let ndl_c = clamp(ndl, 0.0, 1.0);
    let kk = (rough + 1.0) * (rough + 1.0) * 0.125;
    let vis = 0.25 / ((ndl_c * (1.0 - kk) + kk) * (ndv * (1.0 - kk) + kk));
    let fres = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
    let spec = key * fres * min(a2 / (dd * dd) * vis * 0.3183, 12.0) * ndl_c * 2.2;

    let r = reflect(-v, n);
    let horizon = smoothstep(-0.30 - 0.5 * rough, 0.25 + 0.5 * rough, r.z);
    // Silhouettes des arbres et nuages, très flous : le métal « vit ».
    let scene = textureSampleLevel(noise_tex, noise_samp, vec2<f32>(atan2(r.y, r.x) * 0.0796, r.z * 0.18), 1.0 + rough * 4.0).r;
    let mirror = mix(ground, sky * 1.35, horizon) * (0.55 + 0.90 * scene);
    let edge = f0 + (max(vec3<f32>(1.0 - rough) * 0.6, f0) - f0) * pow(1.0 - ndv, 5.0);
    let reflected = (mirror * edge + local_glint(in.world, r, 24.0) * f0 * 1.5) * occl;

    // Liseré de ciel : le personnage se détache du décor.
    let rim = pow(1.0 - clamp(dot(n0, v), 0.0, 1.0), 4.0) * (sky * 0.16 + key * 0.16 * clamp(dot(n0, l) + 0.5, 0.0, 1.0));

    let col = (diffuse + spec + reflected + rim * (0.12 + albedo)) * gain;
    return vec4<f32>(col * in.veil.a + in.veil.rgb, max(texel.a, inst.color.a));
}
