// Interface 2D : texte, icônes et panneaux, tous vectoriels.
//
// Chaque fragment calcule sa distance au bord de la forme ; la transition
// fait toujours un pixel, quelle que soit la taille à l'écran.

struct Vertex {
    @location(0) position: vec2<f32>,
    // Signe : case de l'atlas. Forme : pixels depuis son centre.
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>,
    @location(4) kind: u32,
};

struct Fragment {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) params: vec4<f32>,
    @location(3) @interpolate(flat) kind: u32,
};

// Mêmes valeurs que `mod kind` côté Rust.
const GLYPH: u32 = 1u;
const BOX: u32 = 2u;
const BEVEL: u32 = 3u;
const ARC: u32 = 4u;
const SOFT: u32 = 5u;

@vertex
fn vs_main(v: Vertex) -> Fragment {
    var out: Fragment;
    out.clip_pos = vec4<f32>(v.position, 0.0, 1.0);
    out.uv = v.uv;
    out.color = v.color;
    out.params = v.params;
    out.kind = v.kind;
    return out;
}

@group(0) @binding(0) var atlas_tex: texture_2d<f32>;
@group(0) @binding(1) var atlas_smp: sampler;

fn rounded(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half + r;
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_main(in: Fragment) -> @location(0) vec4<f32> {
    let d = textureSample(atlas_tex, atlas_smp, in.uv).r;
    let aa = max(fwidth(d), 0.001);
    if (in.kind == GLYPH) {
        // x = graisse, y = force du contour sombre.
        let edge = 0.5 - in.params.x;
        let ink = smoothstep(edge - aa, edge + aa, d);
        let halo = smoothstep(edge - 0.22 - aa, edge - 0.02, d) * in.params.y * (1.0 - ink);
        let a = ink + halo;
        return vec4<f32>(in.color.rgb * ink / max(a, 0.001), a * in.color.a);
    }
    if (in.kind == BOX || in.kind == BEVEL || in.kind == SOFT) {
        // xy = demi-taille, z = rayon (ou biseau), w = bordure (ou flou).
        var s = rounded(in.uv, in.params.xy, select(in.params.z, 0.0, in.kind == BEVEL));
        if (in.kind == BEVEL) {
            // Coins haut-gauche et bas-droit coupés à 45°.
            let cut = (abs(in.uv.x + in.uv.y) - (in.params.x + in.params.y - in.params.z)) * 0.7071;
            s = max(s, cut);
        }
        if (in.kind == SOFT) {
            let t = clamp(1.0 - s / max(in.params.w, 0.001), 0.0, 1.0);
            return vec4<f32>(in.color.rgb, in.color.a * t * t);
        }
        if (in.params.w > 0.0) {
            s = max(s, -s - in.params.w);
        }
        return vec4<f32>(in.color.rgb, in.color.a * clamp(0.5 - s, 0.0, 1.0));
    }
    if (in.kind == ARC) {
        // x = rayon, y = demi-épaisseur, z = direction, w = demi-ouverture.
        let turn = vec2<f32>(cos(in.params.z), sin(in.params.z));
        let p = vec2<f32>(dot(in.uv, turn), abs(in.uv.y * turn.x - in.uv.x * turn.y));
        let tip = vec2<f32>(cos(in.params.w), sin(in.params.w));
        var s = abs(length(p) - in.params.x);
        if (p.x * tip.y < p.y * tip.x && in.params.w < 3.14) {
            s = length(p - tip * in.params.x);
        }
        return vec4<f32>(in.color.rgb, in.color.a * clamp(in.params.y + 0.5 - s, 0.0, 1.0));
    }
    return in.color;
}
