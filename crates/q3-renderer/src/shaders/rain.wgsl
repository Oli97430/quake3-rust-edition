// Pluie tropicale — traits de pluie entièrement procéduraux.
//
// Aucun tampon : chaque instance tire sa place d'un hachage de son
// numéro, dans une boîte qui suit la caméra (repliée par `fract`), et
// tombe avec le temps. Le nombre d'instances dessinées règle la densité.
// Préfixé par `atmo.wgsl` (hachage entier, couleurs du ciel).

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec4<f32>, // w = intensité de la pluie [0, 1]
    inv_view_proj_rot: mat4x4<f32>,
    time_info: vec4<f32>,
};
@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
    @location(2) light: vec3<f32>,
};

// Boîte de pluie autour de la caméra (unités monde).
const BOX: vec3<f32> = vec3<f32>(1100.0, 1100.0, 800.0);

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    var out: VsOut;
    let i = f32(ii);
    let h = vec3<f32>(
        atmo_hash(vec2<f32>(i, 1.7)),
        atmo_hash(vec2<f32>(i, 9.2)),
        atmo_hash(vec2<f32>(i, 23.1)),
    );
    let t = camera.time_info.x;
    let speed = 1150.0 + 350.0 * h.x;
    // L'alizé couche la pluie.
    let vel = vec3<f32>(170.0, 90.0, -speed);
    let cam = camera.view_pos.xyz;
    let p = h * BOX + vel * t;
    let rel = (fract((p - cam) / BOX + 0.5) - 0.5) * BOX;
    let center = cam + rel;

    let dir = normalize(vel);
    let to_cam = normalize(cam - center);
    let side = normalize(cross(dir, to_cam));
    // Quad : 2 triangles, coin (x ∈ {-1, 1}, y ∈ {0, 1}).
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let c = corners[vi];
    let dist = length(rel);
    // Trait plus large au loin pour rester visible (au moins ~1 pixel).
    let width = 0.30 + dist * 0.0011;
    let len = 30.0 + 22.0 * h.y;
    let world = center + side * (c.x * width) - dir * (c.y * len);
    out.clip_pos = camera.view_proj * vec4<f32>(world, 1.0);
    out.uv = c;
    // S'efface au bord de la boîte (pas de mur de pluie) et tout près
    // de l'œil (pas de trait géant en travers de l'écran).
    let edge = 1.0 - smoothstep(0.36, 0.5, max(abs(rel.x), abs(rel.y)) / BOX.x);
    out.alpha = edge * smoothstep(25.0, 90.0, dist) * (0.20 + 0.25 * h.z);
    let sun = atmo_sun(camera.time_info, vec3<f32>(0.0, 0.0, 1.0));
    out.light = vec3<f32>(0.78, 0.84, 0.92) * (atmo_ambient(sun.z) * 0.9 + atmo_sun_color(sun.z) * 0.25);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Goutte : pleine en tête, effilée en queue, douce sur les bords.
    let across = 1.0 - abs(in.uv.x);
    let along = 1.0 - in.uv.y;
    return vec4<f32>(in.light, in.alpha * across * (0.25 + 0.75 * along));
}
