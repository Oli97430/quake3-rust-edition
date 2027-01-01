"""Remplace les images embarquées des `.glb` par des textures vectorielles
(`vector_texture.py`). Le moteur les lit ; les autres logiciels 3D, non : pour
retoucher un modèle, repartir de la version d'avant dans git.

    python tools/vectorize_models.py <dossier source> <dossier destination> [nom.glb ...]
"""
import glob
import io
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from vector_texture import encode

MIME = "image/x-q3v"
# Rôle : (côté maximal, sommets par pixel). Les reflets varient lentement.
BUDGET = {"base": (2048, 0.024), "normal": (1024, 0.06), "other": (1024, 0.045)}


def trace(job):
    name, role, raw = job
    img = Image.open(io.BytesIO(raw))
    alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
    img = img.convert("RGBA" if alpha else "RGB")
    if alpha and img.getextrema()[3][0] == 255:
        img = img.convert("RGB")
    side, density = BUDGET[role]
    if max(img.size) > side:
        k = side / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    src = np.asarray(img)
    data, back = encode(src, density if max(img.size) > 1024 else max(density, 0.025), rounds=5)
    psnr = 10 * np.log10(65025 / max(np.mean((src.astype(float) - back) ** 2), 1e-9))
    return data, f"{name} {role} {img.size[0]} : {len(raw) // 1024} -> {len(data) // 1024} Ko, {psnr:.1f} dB"


def read(path):
    with open(path, "rb") as f:
        b = f.read()
    n, = struct.unpack_from("<I", b, 12)
    return json.loads(b[20:20 + n]), b[28 + n:]


def roles(doc):
    out = {}
    source = lambda t: doc["textures"][t["index"]]["source"]
    for m in doc.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        for role, t in (("other", m.get("occlusionTexture")), ("other", m.get("emissiveTexture")),
                        ("other", pbr.get("metallicRoughnessTexture")), ("normal", m.get("normalTexture")),
                        ("base", pbr.get("baseColorTexture"))):
            if t:
                out[source(t)] = role
    return out


def write(path, doc, body, images):
    """Recopie le modèle, chaque image remplacée par sa version vectorielle."""
    views = doc["bufferViews"]
    swap = {img["bufferView"]: data for img, data in images}
    blob = bytearray()
    for i, v in enumerate(views):
        start = v.get("byteOffset", 0)
        part = swap.get(i) or body[start:start + v["byteLength"]]
        blob += b"\0" * (-len(blob) % 4)
        v["byteOffset"], v["byteLength"] = len(blob), len(part)
        blob += part
    for img, _ in images:
        img["mimeType"] = MIME
    blob += b"\0" * (-len(blob) % 4)
    doc["buffers"][0]["byteLength"] = len(blob)
    head = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    head += b" " * (-len(head) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)))
        f.write(struct.pack("<I4s", len(head), b"JSON") + head)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def main():
    src, dst = sys.argv[1:3]
    os.makedirs(dst, exist_ok=True)
    paths = [os.path.join(src, n) for n in sys.argv[3:]] or sorted(glob.glob(os.path.join(src, "*.glb")))
    with ProcessPoolExecutor(6) as pool:
        models = []
        for p in paths:
            doc, body = read(p)
            role = roles(doc)
            todo = []
            for i, img in enumerate(doc.get("images", [])):
                if "bufferView" not in img or img.get("mimeType") == MIME:
                    continue
                v = doc["bufferViews"][img["bufferView"]]
                raw = body[v.get("byteOffset", 0):][:v["byteLength"]]
                todo.append((img, len(raw), pool.submit(trace, (os.path.basename(p), role.get(i, "other"), raw))))
            models.append((p, doc, body, todo))
        for p, doc, body, todo in models:
            done = []
            for img, size, future in todo:
                data, line = future.result()
                print(line, flush=True)
                if len(data) < size:  # jamais plus lourd que l'original
                    done.append((img, data))
            if done:
                write(os.path.join(dst, os.path.basename(p)), doc, body, done)


if __name__ == "__main__":
    main()
