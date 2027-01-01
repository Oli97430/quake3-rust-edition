"""Textures vectorielles : une image devient un maillage de triangles dont les
couleurs fondent d'un sommet à l'autre. Les dégradés restent lisses, les
contours nets, et le fichier (`.q3v`) est bien plus léger qu'un JPEG.

Lecteur : `crates/q3-image/src/vector.rs`. Les deux doivent calculer
exactement le même maillage ; seuls les sommets sont enregistrés.

Format : "Q3V1", largeur, hauteur (u16), nb de sommets (u32), nb de canaux (u8),
puis, compressés par deflate : écarts entre sommets dans l'ordre de lecture,
puis un plan par canal (Y, Cb, Cr, alpha) en écart à la prédiction.
"""
import struct
import zlib

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import cg
from scipy.spatial import Delaunay

STEP = np.array([3.0, 5.0, 5.0, 6.0])  # pas de Y, Cb, Cr, alpha
CELL = 16


def positions(idx, w, h):
    """Sommets en 64es de pixel, décalés d'au plus un quart de pixel par un
    hachage : jamais quatre points sur un même cercle, donc un seul maillage
    de Delaunay possible, le même ici et dans le jeu."""
    x, y = (idx % w).astype(np.int64), (idx // w).astype(np.int64)
    k = (x * 73856093 ^ y * 19349663) & 0xFFFFFFFF
    k = ((k ^ (k >> 13)) * 1274126177) & 0xFFFFFFFF
    k ^= k >> 16
    jx = np.where((x == 0) | (x == w - 1), 0, (k & 31) - 16)
    jy = np.where((y == 0) | (y == h - 1), 0, ((k >> 8) & 31) - 16)
    return np.stack([x * 64 + jx, y * 64 + jy], 1)


def locate(idx, w, h):
    mesh = Delaunay(positions(idx, w, h) / 64.0)
    yy, xx = np.mgrid[0:h, 0:w]
    q = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
    tri = mesh.find_simplex(q, tol=1e-9)
    m = mesh.transform[tri]
    b = np.einsum("nij,nj->ni", m[:, :2], q - m[:, 2])
    return mesh.simplices, tri, np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1)


@njit(cache=True)
def spread(order, score, w, h, free, limit):
    """Points par intérêt décroissant, à distance minimale les uns des autres."""
    out = []
    for p in order:
        if len(out) >= limit:
            break
        x, y = p % w, p // w
        ok = True
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                u, v = x + dx, y + dy
                if dx * dx + dy * dy <= 5 and 0 <= u < w and 0 <= v < h and not free[v * w + u]:
                    ok = False
        if ok:
            free[p] = False
            out.append(p)
    return out


@njit(cache=True)
def predict(idx, q, w, h):
    """Écart de chaque sommet à la moyenne de ses trois plus proches voisins
    déjà lus (même règle que le lecteur)."""
    cw, ch = w // CELL + 1, h // CELL + 1
    head = np.full(cw * ch, -1, np.int64)
    nxt = np.full(len(idx), -1, np.int64)
    res = np.zeros_like(q)
    for i in range(len(idx)):
        x, y = idx[i] % w, idx[i] // w
        cx, cy = x // CELL, y // CELL
        bd = [1 << 60, 1 << 60, 1 << 60]
        bi = [-1, -1, -1]
        for v in range(max(cy - 1, 0), cy + 1):
            for u in range(max(cx - 1, 0), min(cx + 2, cw)):
                j = head[v * cw + u]
                while j >= 0:
                    d = ((idx[j] % w - x) ** 2 + (idx[j] // w - y) ** 2 << 24) + j
                    if d < bd[2]:
                        k = 2
                        while k > 0 and bd[k - 1] > d:
                            bd[k], bi[k] = bd[k - 1], bi[k - 1]
                            k -= 1
                        bd[k], bi[k] = d, j
                    j = nxt[j]
        n = sum([1 for b in bi if b >= 0])
        for c in range(q.shape[1]):
            if n:
                s = 0
                for k in range(n):
                    s += q[bi[k], c]
                p = (2 * s + n) // (2 * n)
            else:
                p = q[i - 1, c] if i else 0
            res[i, c] = q[i, c] - p
        nxt[i] = head[cy * cw + cx]
        head[cy * cw + cx] = i
    return res


def encode(img, density=0.034, rounds=9):
    """`img` : RGB ou RGBA 8 bits. Rend (fichier, image redessinée)."""
    h, w, nc = img.shape
    px = img.reshape(-1, nc).astype(float)
    target = max(int(h * w * density), 400)
    weight = np.array([0.5, 0.7, 0.3, 0.4])[:nc]
    free = np.ones(h * w, bool)
    gx = np.linspace(0, w - 1, 17).round().astype(int)
    gy = np.linspace(0, h - 1, 17).round().astype(int)
    free[(gy[:, None] * w + gx[None]).ravel()] = False
    # Courbure de l'image : maximale juste de part et d'autre d'un contour.
    f = img.astype(float)
    curve = np.stack([gaussian_filter(f[..., c], 0.8) - gaussian_filter(f[..., c], 2.0) for c in range(nc)], 2)
    score = np.sqrt(((curve * weight) ** 2).sum(2)).ravel()
    order = np.argsort(-score, kind="stable")
    order = order[score[order] > 3.0]
    spread(order, score, w, h, free, int(target * 0.45))
    while True:
        idx = np.flatnonzero(~free)
        tris, tri, b = locate(idx, w, h)
        v = tris[tri]
        if len(idx) >= target or rounds == 0:
            break
        rounds -= 1
        err = (((px - (px[idx][v] * b[..., None]).sum(1)) * weight) ** 2).sum(1)
        total = np.bincount(tri, err, len(tris))
        rank = np.lexsort((err, tri))
        last = np.r_[np.flatnonzero(np.diff(tri[rank])), len(tri) - 1]
        worst = rank[last]
        k = min(max((target - len(idx)) // max(rounds, 1), 200), target - len(idx))
        free[worst[np.argsort(-total[tri[worst]])[:k]]] = False
    # Couleurs des sommets : moindres carrés sur toute l'image.
    n = len(idx)
    a = coo_matrix((b.ravel(), (np.repeat(np.arange(h * w), 3), v.ravel())), (h * w, n)).tocsr()
    m = (a.T @ a + 0.02 * identity(n)).tocsr()
    col = np.stack([cg(m, a.T @ px[:, c] + 0.02 * px[idx, c], x0=px[idx, c], maxiter=60)[0] for c in range(nc)], 1)
    col = col.clip(0, 255)
    r, g, bl = col[:, 0], col[:, 1], col[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * bl
    planes = [y, (bl - y) * 0.564, (r - y) * 0.713] + ([col[:, 3]] if nc == 4 else [])
    q = np.round(np.stack(planes, 1) / STEP[:nc]).astype(np.int64)
    res = predict(idx, q, w, h)
    gaps = bytearray()
    for d in np.diff(np.r_[-1, idx]).tolist():
        gaps += b"\xff" * (d // 255)
        gaps.append(d % 255)
    zig = ((res << 1) ^ (res >> 63)).astype(np.uint8)
    body = bytes(gaps) + b"".join(zig[:, c].tobytes() for c in range(nc))
    data = b"Q3V1" + struct.pack("<HHIB", w, h, n, nc) + zlib.compress(body, 9)
    back = q * STEP[:nc]
    rgb = [back[:, 0] + back[:, 2] / 0.713, None, back[:, 0] + back[:, 1] / 0.564]
    rgb[1] = (back[:, 0] - 0.299 * rgb[0] - 0.114 * rgb[2]) / 0.587
    out = np.stack(rgb + ([back[:, 3]] if nc == 4 else []), 1)
    return data, (a @ out).clip(0, 255).round().astype(np.uint8).reshape(img.shape)
