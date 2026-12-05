"""Doğrusal FLAME katmanı: V = T + S·β + E·ψ  (poz/LBS yok, kanonik poz).

flame.npz anahtarları: v_template (5023,3), shapedirs (5023,3,400), f (9976,3).
FLAME 2023: shapedirs'in ilk 300 bileşeni şekil, sonraki 100'ü ifade.
Birim: metre.
"""
from pathlib import Path

import numpy as np
import torch

N_SHAPE = 300
N_EXPR = 100
DEFAULT_NPZ = Path(__file__).resolve().parents[1] / "assets" / "flame" / "flame.npz"


class FlameLinear(torch.nn.Module):
    def __init__(self, npz_path=DEFAULT_NPZ, device=None):
        super().__init__()
        d = np.load(npz_path)
        t = torch.from_numpy(d["v_template"]).float()
        sd = torch.from_numpy(d["shapedirs"]).float()
        self.register_buffer("template", t)                    # (V,3)
        self.register_buffer("shape_dirs", sd[:, :, :N_SHAPE])  # (V,3,300)
        self.register_buffer("expr_dirs", sd[:, :, N_SHAPE:N_SHAPE + N_EXPR])
        self.faces = d["f"].astype(np.int64)
        self.n_verts = t.shape[0]
        if device is not None:
            self.to(device)

    def forward(self, beta=None, psi=None):
        """beta: (B,<=300), psi: (B,<=100) -> (B,V,3)."""
        B = 1
        for x in (beta, psi):
            if x is not None:
                B = x.shape[0]
        v = self.template.expand(B, -1, -1)
        if beta is not None:
            n = beta.shape[1]
            v = v + torch.einsum("vcn,bn->bvc", self.shape_dirs[:, :, :n], beta)
        if psi is not None:
            n = psi.shape[1]
            v = v + torch.einsum("vcn,bn->bvc", self.expr_dirs[:, :, :n], psi)
        return v


def write_obj(path, verts, faces):
    with open(path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")
