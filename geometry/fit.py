"""Çok görünümlü FLAME oturtma. K1 -> K2 arayüzü: FitResult.

Kamera sözleşmesi (K2 bunu kullanır), her görünüm için zayıf perspektif:
    X: FLAME köşesi (metre, kanonik poz)    c = R @ X
    u = s * c[0] + t[0]        (piksel, sağa artar)
    v = -s * c[1] + t[1]       (piksel, aşağı artar)
    c[2] kameraya doğru artar (büyük z = kameraya yakın) -> görünürlük/derinlik için
R (3x3), s piksel/metre, t = (tx, ty, 0). Piksel koordinatları images[view] görüntüsünündür.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .flame import FlameLinear
from .landmarks import Embedded, similarity_fit

N_BETA = 100
N_PSI = 20
NOSE_W = 3.0
LAMBDA_BETA = 2e-3
LAMBDA_PSI = 2e-3


@dataclass
class FitResult:
    verts: np.ndarray                      # float32 (5023,3) metre, kanonik poz
    cams: list                             # [{view, R(3,3), t(3), s, img_wh}]
    images: dict                           # view -> RGB uint8 (yalnız bellekte)
    beta: np.ndarray = None
    psi: np.ndarray = None
    reproj_px: dict = field(default_factory=dict)   # view -> {"all":..., "nose":...}
    seconds: float = 0.0
    warnings: list = field(default_factory=list)


class Fitter:
    """FLAME ve eşleme bir kez yüklenir (sunucu süreç başında)."""

    def __init__(self, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.flame = FlameLinear(device=self.dev)
        self.emb = Embedded(self.flame.faces, device=self.dev)
        self._lm_index = {int(m): i for i, m in enumerate(self.emb.mp_idx)}

    # -- gözlem seçimi -------------------------------------------------------
    def _obs(self, det):
        """Dedektör çıktısından 105 nokta için 2D hedef ve 3D (ilk kamera için)."""
        ii = self.emb.mp_idx
        return det["lm2d"][ii], det["lm3d"][ii]

    def _init_cam(self, P0, lm3d):
        R, s, tq = similarity_fit(P0, lm3d)
        return R, s, np.array([tq[0], -tq[1]])

    # -- ana işlev -----------------------------------------------------------
    def fit_observations(self, obs, images=None, steps_a=150, steps_b=300):
        """obs: {view: dict(lm2d (478,2), lm3d (478,3), wh)} -> FitResult"""
        t0 = time.time()
        dev = self.dev
        views = list(obs)
        with torch.no_grad():
            V0 = self.flame()                                   # (1,V,3)
            P0 = self.emb.points(V0)[0].cpu().numpy().astype(np.float64)

        target, rv, ls, tt = [], [], [], []
        for v in views:
            t2d, t3d = self._obs(obs[v])
            R, s, t = self._init_cam(P0, t3d)
            target.append(torch.as_tensor(t2d, dtype=torch.float32))
            rv.append(Rotation.from_matrix(R).as_rotvec())
            ls.append(np.log(s))
            tt.append(t)
        target = torch.stack(target).to(dev)                    # (K,105,2)
        rvec = torch.tensor(np.array(rv), dtype=torch.float32, device=dev, requires_grad=True)
        logs = torch.tensor(np.array(ls), dtype=torch.float32, device=dev, requires_grad=True)
        trans = torch.tensor(np.array(tt), dtype=torch.float32, device=dev, requires_grad=True)
        beta = torch.zeros(1, N_BETA, device=dev, requires_grad=True)
        psi = torch.zeros(1, N_PSI, device=dev, requires_grad=True)
        nose_w = torch.where(self.emb.nose, NOSE_W, 1.0).to(dev)
        px_scale = 10.0                                          # 10 px hata ≈ 1 birim

        def rot(rvec):
            # Rodrigues (torch)
            th = rvec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            k = rvec / th
            K = torch.zeros(rvec.shape[0], 3, 3, device=dev)
            K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
            K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
            K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
            th = th[..., None]
            I = torch.eye(3, device=dev)
            return I + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)

        def project(P, R, s, t):
            c = torch.einsum("kij,pj->kpi", R, P)               # (K,105,3)
            u = s[:, None] * c[..., 0] + t[:, 0:1]
            v = -s[:, None] * c[..., 1] + t[:, 1:2]
            return torch.stack([u, v], -1), c

        def loss_fn(use_shape):
            V = self.flame(beta if use_shape else None, psi if use_shape else None)
            P = self.emb.points(V)[0]
            R = rot(rvec)
            uv, c = project(P, R, logs.exp(), trans)
            n = self.emb.normals(V)[0]
            nz = torch.einsum("kij,pj->kpi", R, n)[..., 2]       # kameraya bakan bileşen
            vis = (0.3 + nz).clamp(0.0, 1.0).detach()            # arka taraf noktaları az ağırlık
            w = vis * nose_w[None]
            err = ((uv - target) / px_scale).pow(2).sum(-1)      # (K,105)
            loss = (w * err).sum() / w.sum()
            if use_shape:
                loss = loss + LAMBDA_BETA * beta.pow(2).sum() + LAMBDA_PSI * psi.pow(2).sum()
            return loss, uv

        opt = torch.optim.Adam([
            dict(params=[rvec], lr=0.01), dict(params=[logs], lr=0.01), dict(params=[trans], lr=1.0)])
        for _ in range(steps_a):
            opt.zero_grad()
            l, _ = loss_fn(False)
            l.backward()
            opt.step()

        opt = torch.optim.Adam([
            dict(params=[rvec], lr=0.005), dict(params=[logs], lr=0.005), dict(params=[trans], lr=0.5),
            dict(params=[beta], lr=0.05), dict(params=[psi], lr=0.05)])
        for _ in range(steps_b):
            opt.zero_grad()
            l, _ = loss_fn(True)
            l.backward()
            opt.step()

        with torch.no_grad():
            l, uv = loss_fn(True)
            V = self.flame(beta, psi)[0]
            R = rot(rvec).cpu().numpy()
            s = logs.exp().cpu().numpy()
            t = trans.cpu().numpy()
            e = (uv - target).norm(dim=-1)                       # (K,105) px
            nm = self.emb.nose
            rep = {v: {"all": float(e[k].mean()), "nose": float(e[k][nm].mean())}
                   for k, v in enumerate(views)}

        cams = [dict(view=v, R=R[k].astype(np.float64), t=np.array([t[k, 0], t[k, 1], 0.0]),
                     s=float(s[k]), img_wh=tuple(obs[v]["wh"])) for k, v in enumerate(views)]
        return FitResult(
            verts=V.cpu().numpy().astype(np.float32), cams=cams, images=images or {},
            beta=beta.detach().cpu().numpy()[0], psi=psi.detach().cpu().numpy()[0],
            reproj_px=rep, seconds=time.time() - t0)

    def fit(self, images, detector):
        """images: {view: RGB uint8}. Yüz bulunamazsa ValueError (sade Türkçe)."""
        obs = {}
        for v, im in images.items():
            d = detector.detect(im)
            if d is None:
                raise ValueError(f"Yüz bulunamadı ({v})")
            obs[v] = d
        return self.fit_observations(obs, images)


_default = None


def fit(images, detector):
    global _default
    if _default is None:
        _default = Fitter()
    return _default.fit(images, detector)
