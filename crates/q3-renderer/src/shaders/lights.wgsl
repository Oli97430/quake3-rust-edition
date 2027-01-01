// Lumières locales : lampadaires, phares, explosions, tirs.
//
// Fichier **préfixé** aux shaders qui s'en servent (cf. `concat!` côté
// Rust). Le tampon voyage dans le groupe de la caméra : tout pipeline qui
// la reçoit peut donc éclairer ses surfaces (cf. `local_light.rs`).

struct LocalLight {
    pos_radius: vec4<f32>, // xyz = centre monde, w = portée
    color: vec4<f32>,      // rgb = couleur × intensité, a = part de halo
    cone: vec4<f32>,       // xyz = axe, w = cosinus du bord (-2 = tous azimuts)
};
struct LocalLights {
    count: vec4<u32>,
    lights: array<LocalLight, 48>, // = `MAX_LOCAL_LIGHTS` côté Rust
};
@group(0) @binding(1) var<uniform> local_lights: LocalLights;

// Éclat de la lumière `i` dans la direction `to` (non normalisée, du point
// vers la lumière), sans la surface.
fn local_falloff(i: u32, to: vec3<f32>) -> f32 {
    let r = local_lights.lights[i].pos_radius.w;
    let d2 = dot(to, to);
    let x = d2 / (r * r);
    if (x >= 1.0) {
        return 0.0;
    }
    let window = (1.0 - x) * (1.0 - x);
    let cone = local_lights.lights[i].cone;
    let c = dot(-to, cone.xyz) / max(sqrt(d2), 0.001);
    if (cone.w < -1.0) {
        return window / (1.0 + 16.0 * x);
    }
    // Faisceau plein au centre, éteint en douceur vers le bord.
    return window / (1.0 + 16.0 * x) * smoothstep(cone.w, cone.w + 0.80 * (1.0 - cone.w), c);
}

// Lumière reçue en `pos`. `wrap` : 0 = surface dure, 1 = feuillage, qui
// laisse passer la lumière.
fn local_light(pos: vec3<f32>, n: vec3<f32>, wrap: f32) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < local_lights.count.x; i = i + 1u) {
        let to = local_lights.lights[i].pos_radius.xyz - pos;
        let k = local_falloff(i, to);
        if (k > 0.0) {
            let ndl = (dot(n, to) / max(length(to), 0.001) + wrap) / (1.0 + wrap);
            sum = sum + local_lights.lights[i].color.rgb * (k * max(ndl, 0.0));
        }
    }
    return sum;
}

// Reflets des lumières locales dans la direction réfléchie `r`.
fn local_glint(pos: vec3<f32>, r: vec3<f32>, power: f32) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < local_lights.count.x; i = i + 1u) {
        let to = local_lights.lights[i].pos_radius.xyz - pos;
        let k = local_falloff(i, to);
        if (k > 0.0) {
            sum = sum + local_lights.lights[i].color.rgb * (k * pow(max(dot(r, normalize(to)), 0.0), power));
        }
    }
    return sum;
}
