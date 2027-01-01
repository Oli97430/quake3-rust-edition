"""Agrandit ×4 les textures des personnages et des armes de Quake III avec
Real-ESRGAN, sur la machine du joueur, à partir de ses propres pk3, puis les
rend vectorielles (`vector_texture.py`) : plus légères qu'un JPEG.

Le résultat va dans `assets/hd/` (ignoré par git : ce sont des dérivés des
fichiers du jeu, chacun régénère les siens). Le moteur s'en sert s'il existe,
sinon il garde les textures d'origine. Seules les textures que le moteur affiche
sont traitées : apparence par défaut des personnages jouables, et armes.

    python tools/upscale_characters.py <dossier baseq3> <RealESRGAN_x4plus.pth>
"""
import glob
import io
import os
import re
import struct
import sys
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

from vector_texture import encode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "hd")
ENGINE = os.path.join(ROOT, "crates", "q3-engine", "src", "app.rs")
PREFIXES = ("models/players/", "models/weapons2/")
# Sommets par pixel. Les visages en ont plus : c'est là que l'œil se pose.
DENSITY, FACE_DENSITY = 0.034, 0.05


def stem_of(name):
    return re.sub(r"\.(tga|jpg|jpeg)$", "", name.strip().lower().replace("\\", "/"))


def used_textures(files, engine_src):
    """Textures réellement affichées, sans extension."""
    players = set(re.findall(r'"(models/players/\w+)"', engine_src))
    used = set()
    for name, data in files.items():
        if name.endswith("_default.skin") and name.rsplit("/", 1)[0] in players:
            for line in data.decode("latin1").splitlines():
                used.add(stem_of(line.partition(",")[2]))
        elif name.startswith("models/weapons2/") and name.endswith(".md3"):
            count, = struct.unpack_from("<i", data, 84)
            at, = struct.unpack_from("<i", data, 100)
            for _ in range(count):
                n_shaders, = struct.unpack_from("<i", data, at + 76)
                shaders, = struct.unpack_from("<i", data, at + 92)
                for k in range(n_shaders):
                    raw = data[at + shaders + 68 * k:][:64]
                    used.add(stem_of(raw.split(b"\0")[0].decode("latin1")))
                at += struct.unpack_from("<i", data, at + 104)[0]
    # Un shader peut remplacer la texture par d'autres.
    for name, data in files.items():
        if name.startswith("scripts/") and name.endswith(".shader"):
            text = re.sub(r"//.*", "", data.decode("latin1").lower())
            for m in re.finditer(r"([^\s{}]+)\s*\{((?:[^{}]|\{[^{}]*\})*)\}", text):
                if stem_of(m[1]) in used:
                    for images in re.findall(r"(?:clampmap|animmap|map)\s+([^\n]+)", m[2]):
                        used.update(stem_of(w) for w in images.split())
    return used


class Dense(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i + 1}", nn.Conv2d(nf + i * gc, gc if i < 4 else nf, 3, 1, 1))

    def forward(self, x):
        feats = [x]
        for i in range(4):
            feats.append(F.leaky_relu(getattr(self, f"conv{i + 1}")(torch.cat(feats, 1)), 0.2))
        return self.conv5(torch.cat(feats, 1)) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB() for _ in range(23)])
        for n in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
            setattr(self, n, nn.Conv2d(64, 64, 3, 1, 1))
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        f = self.conv_first(x)
        f = f + self.conv_body(self.body(f))
        for up in (self.conv_up1, self.conv_up2):
            f = F.leaky_relu(up(F.interpolate(f, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(f), 0.2))


def write(job):
    dst, img, density = job
    data, _ = encode(img, density)
    with open(dst, "wb") as f:
        f.write(data)
    return len(data)


def main():
    base, weights = sys.argv[1:3]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = RRDBNet()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["params_ema"])
    net = net.eval().to(dev)

    @torch.no_grad()
    def x4(rgb):
        # Bord répété : les textures de modèle se raccordent souvent.
        t = torch.from_numpy(np.pad(rgb, ((8, 8), (8, 8), (0, 0)), mode="wrap")).to(dev)
        t = t.permute(2, 0, 1)[None].float() / 255
        # Moyenne des huit orientations : moins d'artefacts, contours plus sûrs.
        y = 0
        for k in range(4):
            r = torch.rot90(t, k, (2, 3))
            y = y + torch.rot90(net(r), -k, (2, 3))
            y = y + torch.rot90(net(r.flip(3)).flip(3), -k, (2, 3))
        y = (y / 8)[0, :, 32:-32, 32:-32].clamp(0, 1)
        # L'IA lisse ; on lui rend un peu du grain et des couleurs d'origine.
        raw = F.interpolate(t, scale_factor=4, mode="bicubic")[0, :, 32:-32, 32:-32].clamp(0, 1)
        y = (y * 0.85 + raw * 0.15).clamp(0, 1)
        return (y.permute(1, 2, 0) * 255).round().byte().cpu().numpy()

    # Le dernier pk3 (ordre alphabétique) a le dernier mot, comme dans le jeu.
    found = {}
    for pk3 in sorted(glob.glob(os.path.join(base, "*.pk3"))):
        with zipfile.ZipFile(pk3) as z:
            for name in z.namelist():
                low = name.lower()
                if low.startswith(PREFIXES + ("scripts/",)) and not low.endswith("/") and ".." not in low:
                    found[low] = z.read(name)
    with open(ENGINE, encoding="utf8") as f:
        used = used_textures(found, f.read())
    faces = set()
    for name, data in found.items():
        if name.endswith("/head_default.skin"):
            faces.update(stem_of(l.partition(",")[2]) for l in data.decode("latin1").splitlines())
    jobs = []
    for name, data in sorted(found.items()):
        stem, _, ext = name.rpartition(".")
        if ext not in ("tga", "jpg") or stem not in used or not stem.startswith(PREFIXES):
            continue
        if ext == "jpg" and stem + ".tga" in found:
            continue  # même ordre de préférence que le moteur
        img = Image.open(io.BytesIO(data))
        if min(img.size) < 32 or max(img.size) > 512 or "icon" in stem.rsplit("/", 1)[-1]:
            continue
        alpha = np.asarray(img.convert("RGBA"))[..., 3]
        rgb = x4(np.asarray(img.convert("RGB")))
        dst = os.path.join(OUT, *stem.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        # Le rendu des personnages ignore la transparence de leurs textures.
        if alpha.min() < 255 and stem.startswith("models/weapons2/"):
            a = x4(np.repeat(alpha[..., None], 3, 2))[..., :1]
            rgb = np.concatenate([rgb, a], 2)
        jobs.append((dst + ".q3v", rgb, FACE_DENSITY if stem in faces else DENSITY))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        sizes = list(pool.map(write, jobs))
    print(f"{len(sizes)} textures dans {OUT} ({sum(sizes) / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
