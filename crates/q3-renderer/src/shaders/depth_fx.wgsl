// Occlusion ambiante et halos des lumières locales, d'après la profondeur
// du monde (avant l'arme tenue en main, qui efface cette profondeur).
//
//   1. `fs_gather` (demi-résolution) : rgb = lumière diffusée par l'air vers
//      l'œil, a = part de lumière ambiante conservée.
//   2. `fs_apply` (pleine résolution) : lissage qui respecte les arêtes,
//      puis `image × a + rgb` par le mélange du pipeline.
//
// Précédé de `lights.wgsl`.

struct View {
    eye: vec4<f32>,
    // Axes de la caméra ; `right.w`, `up.w` = tangentes des demi-champs.
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    // x, y = décalage anticrénelage (NDC), z = plan proche, w = plan lointain.
    lens: vec4<f32>,
    // x = numéro d'image (bruit), y = force de l'occlusion, z = halos.
    misc: vec4<f32>,
};
@group(1) @binding(0) var<uniform> view: View;
@group(1) @binding(1) var depth_tex: texture_depth_2d;
@group(2) @binding(0) var gathered: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((vid & 1u) << 2u) - 1.0, f32((vid & 2u) << 1u) - 1.0, 0.0, 1.0);
}

fn load_depth(p: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(depth_tex));
    return textureLoad(depth_tex, clamp(p, vec2<i32>(0), dims - 1), 0);
}

// Distance le long de l'axe de visée.
fn linear_depth(d: f32) -> f32 {
    return view.lens.z * view.lens.w / max(view.lens.w - d * (view.lens.w - view.lens.z), 1e-6);
}

// Position dans le repère de la caméra : x à droite, y en haut, z devant.
fn view_pos(p: vec2<i32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(depth_tex));
    let uv = (vec2<f32>(p) + 0.5) / dims;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - view.lens.xy;
    let z = linear_depth(load_depth(p));
    return vec3<f32>(ndc.x * view.right.w * z, ndc.y * view.up.w * z, z);
}

const REACH: f32 = 72.0; // rayon de recherche (unités monde)
const TAPS: i32 = 12;

fn occlusion(c: vec2<i32>, p: vec3<f32>, frag: vec2<f32>) -> f32 {
    let fade = 1.0 - smoothstep(2200.0, 5200.0, p.z);
    if (fade <= 0.0) {
        return 1.0;
    }
    // Normale reconstruite du côté où la profondeur varie le moins : les
    // arêtes ne bavent pas.
    let px = view_pos(c + vec2<i32>(1, 0)) - p;
    let mx = p - view_pos(c - vec2<i32>(1, 0));
    let py = view_pos(c + vec2<i32>(0, 1)) - p;
    let my = p - view_pos(c - vec2<i32>(0, 1));
    let dx = select(mx, px, abs(px.z) < abs(mx.z));
    let dy = select(my, py, abs(py.z) < abs(my.z));
    var n = normalize(cross(dx, dy));
    if (dot(n, p) > 0.0) {
        n = -n;
    }
    let dims = vec2<f32>(textureDimensions(depth_tex));
    let reach_px = min(REACH * dims.y * 0.5 / (view.up.w * p.z), dims.y * 0.16);
    // Bruit entrelacé, décalé à chaque image : l'anticrénelage temporel
    // fond le grain.
    let noise = fract(52.9829189 * fract(dot(frag + view.misc.x * 5.588238, vec2<f32>(0.06711056, 0.00583715))));
    var sum = 0.0;
    for (var i = 0; i < TAPS; i = i + 1) {
        let a = (f32(i) + noise) / f32(TAPS);
        let ang = f32(i) * 2.3999632 + noise * 6.2831853;
        let off = vec2<f32>(cos(ang), sin(ang)) * (1.5 + a * reach_px);
        let v = view_pos(c + vec2<i32>(off)) - p;
        let vv = dot(v, v);
        let near = max(1.0 - vv / (REACH * REACH), 0.0);
        sum = sum + near * max(dot(v, n) - 0.6 - p.z * 0.0025, 0.0) / sqrt(vv + 1.0);
    }
    let ao = clamp(1.0 - sum * 2.6 / f32(TAPS), 0.0, 1.0);
    return mix(1.0, ao, fade * view.misc.y);
}

// Lumière diffusée par l'air le long du regard, jusqu'à `reach` : intégrale
// exacte de 1/d² autour de chaque lumière.
fn halos(dir: vec3<f32>, reach: f32) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < local_lights.count.x; i = i + 1u) {
        let light = local_lights.lights[i];
        if (light.color.a <= 0.0) {
            continue;
        }
        let to = light.pos_radius.xyz - view.eye.xyz;
        let b = dot(to, dir);
        let h2 = max(dot(to, to) - b * b, 0.0);
        let r2 = light.pos_radius.w * light.pos_radius.w;
        if (h2 >= r2) {
            continue;
        }
        let h = sqrt(h2 + 30.0);
        let path = (atan((reach - b) / h) + atan(b / h)) / h;
        // Point du regard le plus proche de la lumière : dans le cône ?
        let near = dir * clamp(b, 0.0, reach) - to;
        let c = dot(near, light.cone.xyz) / max(length(near), 0.001);
        let lit = smoothstep(light.cone.w, light.cone.w + 0.30 * (1.0 - light.cone.w), c + 0.10);
        let edge = 1.0 - h2 / r2;
        // De près, le halo entourerait l'œil et voilerait tout l'écran.
        let away = smoothstep(120.0, 700.0, length(to));
        sum = sum + light.color.rgb * (light.color.a * path * edge * edge * lit * away);
    }
    return sum;
}

@fragment
fn fs_gather(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let c = vec2<i32>(frag.xy) * 2;
    let d = load_depth(c);
    let p = view_pos(c);
    var ao = 1.0;
    if (d < 1.0) {
        ao = occlusion(c, p, floor(frag.xy));
    }
    var glow = vec3<f32>(0.0);
    if (local_lights.count.x > 0u && view.misc.z > 0.0) {
        let reach = select(length(p), 60000.0, d >= 1.0);
        let dir = normalize(view.right.xyz * p.x + view.up.xyz * p.y + view.forward.xyz * p.z);
        glow = halos(dir, reach) * view.misc.z;
    }
    return vec4<f32>(glow, ao);
}

@fragment
fn fs_apply(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let c = vec2<i32>(frag.xy);
    let z = linear_depth(load_depth(c));
    let dims = vec2<i32>(textureDimensions(gathered));
    let base = vec2<i32>(floor(frag.xy * 0.5 - 0.5));
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var y = -1; y <= 2; y = y + 1) {
        for (var x = -1; x <= 2; x = x + 1) {
            let q = clamp(base + vec2<i32>(x, y), vec2<i32>(0), dims - 1);
            let dz = abs(linear_depth(load_depth(q * 2)) - z);
            let w = 1.0 / (0.02 + dz / (z * 0.012 + 1.0));
            sum = sum + textureLoad(gathered, q, 0) * w;
            total = total + w;
        }
    }
    return sum / total;
}
