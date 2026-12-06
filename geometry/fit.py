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
from .landmarks import DenseNoseEmbedded, Embedded, TASK_PATH, similarity_fit, yaw_deg

N_BETA = 100
N_PSI = 20
NOSE_W = 3.0
LAMBDA_BETA = 2e-3
LAMBDA_PSI = 2e-3
IRIS_DIAM_MM = 11.7
IRIS_PAIRS = ((469, 471), (470, 472), (474, 476), (475, 477))
IRIS_SCALE_CLAMP = (0.93, 1.07)


def _iris_scale_factor(obs, cams):
    """Ön görünümdeki iris çapından (≈11,7 mm) metrik ölçek düzeltme katsayısı k döner.
    İris noktaları yoksa (ör. sentetik test) veya ön görünüm yoksa 1.0 döner."""
    if not cams:
        return 1.0
    front_cam = min(cams, key=lambda c: abs(yaw_deg(c["R"])))
    if abs(yaw_deg(front_cam["R"])) > 15.0:
        return 1.0
    det = obs.get(front_cam["view"])
    if not det or "lm2d" not in det:
        return 1.0
    lm2d = np.asarray(det["lm2d"], dtype=np.float64)
    if lm2d.shape[0] < 478:
        return 1.0
    ds = [float(np.linalg.norm(lm2d[a] - lm2d[b])) for a, b in IRIS_PAIRS]
    if not all(np.isfinite(ds)) or min(ds) < 4.0 or (max(ds) / min(ds)) > 1.6:
        return 1.0
    d_mm_est = (float(np.mean(ds)) / front_cam["s"]) * 1000.0
    if d_mm_est <= 0:
        return 1.0
    return float(np.clip(IRIS_DIAM_MM / d_mm_est, IRIS_SCALE_CLAMP[0], IRIS_SCALE_CLAMP[1]))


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
    scale_k: float = 1.0


class Fitter:
    """FLAME ve eşleme bir kez yüklenir (sunucu süreç başında)."""

    def __init__(self, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.flame = FlameLinear(device=self.dev)
        with torch.no_grad():
            t_v = self.flame.template
            y_min, y_max = t_v[:, 1].min(), t_v[:, 1].max()
            z_min, z_max = t_v[:, 2].min(), t_v[:, 2].max()
            y_r = (t_v[:, 1] - y_min) / (y_max - y_min).clamp_min(1e-6)
            z_r = (t_v[:, 2] - z_min) / (z_max - z_min).clamp_min(1e-6)
            x_head = t_v[y_r > 0.45, 0].abs().max().clamp_min(1e-6)
            x_h = t_v[:, 0].abs() / x_head
            self._ear_z_idx = torch.nonzero(
                (x_h >= 0.82) & (y_r >= 0.48) & (y_r <= 0.65) & (z_r >= 0.35) & (z_r <= 0.48),
                as_tuple=False,
            ).squeeze(1)
            self._face_z_idx = torch.nonzero(
                (x_h <= 0.45) & (y_r >= 0.45) & (y_r <= 0.68) & (z_r >= 0.72),
                as_tuple=False,
            ).squeeze(1)
            self._t_dz_ear = (t_v[self._face_z_idx, 2].mean() - t_v[self._ear_z_idx, 2].mean()).detach()
        self.emb = Embedded(self.flame.faces, device=self.dev)
        self._lm_index = {int(m): i for i, m in enumerate(self.emb.mp_idx)}
        self.nose_emb = None
        if TASK_PATH.is_file():
            try:
                self.nose_emb = DenseNoseEmbedded(
                    self.flame.template.detach().cpu().numpy(),
                    self.flame.faces,
                    self.emb,
                    task_path=TASK_PATH,
                    device=self.dev,
                )
            except Exception:
                self.nose_emb = None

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
        beta_w = torch.ones(N_BETA, device=dev)
        beta_w[20:] = 3.0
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
            vis = (nz + 0.05).clamp(0.0, 1.0).detach()           # arka taraf kapalı noktaları dışla
            w = vis * nose_w[None]
            err = ((uv - target) / px_scale).pow(2).sum(-1)      # (K,105)
            loss = (w * err).sum() / w.sum().clamp_min(1e-6)
            if use_shape:
                reg_beta = LAMBDA_BETA * (beta_w * beta.pow(2)).sum()
                reg_psi = LAMBDA_PSI * psi.pow(2).sum()
                dz_ear = V[0, self._face_z_idx, 2].mean() - V[0, self._ear_z_idx, 2].mean()
                reg_depth = 0.12 * ((dz_ear - self._t_dz_ear) / 0.010).pow(2)
                loss = loss + reg_beta + reg_psi + reg_depth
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
        scale_k = _iris_scale_factor(obs, cams)
        verts = (V.cpu().numpy() * scale_k).astype(np.float32)
        if scale_k != 1.0:
            for c in cams:
                c["s"] = float(c["s"] / scale_k)
        return FitResult(
            verts=verts, cams=cams, images=images or {},
            beta=beta.detach().cpu().numpy()[0], psi=psi.detach().cpu().numpy()[0],
            reproj_px=rep, seconds=time.time() - t0, scale_k=scale_k)

    def fit_camera_for_view(self, verts, view, det, steps=180):
        """Sabit 3D kafa (verts) için ek yan profil kamerasını (R, s, t) oturtur; beta/psi bozulmaz."""
        dev = self.dev
        V = torch.as_tensor(verts, dtype=torch.float32, device=dev)
        with torch.no_grad():
            P = self.emb.points(V)
            n = self.emb.normals(V)
            P_np = P.cpu().numpy().astype(np.float64)

        t2d, t3d = self._obs(det)
        R0, s0, t0_xy = self._init_cam(P_np, t3d)
        target = torch.as_tensor(t2d, dtype=torch.float32, device=dev)
        rvec = torch.tensor(Rotation.from_matrix(R0).as_rotvec(), dtype=torch.float32, device=dev, requires_grad=True)
        logs = torch.tensor(float(np.log(max(s0, 1e-3))), dtype=torch.float32, device=dev, requires_grad=True)
        trans = torch.tensor(t0_xy, dtype=torch.float32, device=dev, requires_grad=True)
        nose_w = torch.where(self.emb.nose, NOSE_W, 1.0).to(dev)
        px_scale = 10.0

        def rot_single(rv):
            th = rv.norm().clamp_min(1e-8)
            k = rv / th
            K = torch.zeros(3, 3, device=dev)
            K[0, 1], K[0, 2] = -k[2], k[1]
            K[1, 0], K[1, 2] = k[2], -k[0]
            K[2, 0], K[2, 1] = -k[1], k[0]
            I = torch.eye(3, device=dev)
            return I + torch.sin(th) * K + (1.0 - torch.cos(th)) * (K @ K)

        opt = torch.optim.Adam([
            dict(params=[rvec], lr=0.01),
            dict(params=[logs], lr=0.01),
            dict(params=[trans], lr=1.0),
        ])
        for _ in range(steps):
            opt.zero_grad()
            R = rot_single(rvec)
            s = logs.exp()
            c = P @ R.T
            uv = torch.stack([s * c[:, 0] + trans[0], -s * c[:, 1] + trans[1]], -1)
            nz = (n @ R.T)[:, 2]
            vis = (nz + 0.08).clamp(0.0, 1.0).detach()
            w = vis * nose_w
            sq = ((uv - target) / px_scale).pow(2).sum(-1)
            d_norm = sq.clamp_min(1e-12).sqrt()
            err = torch.where(d_norm <= 1.0, sq, 2.0 * d_norm - 1.0)
            loss = (w * err).sum() / w.sum().clamp_min(1e-6)
            loss.backward()
            opt.step()

        with torch.no_grad():
            R = rot_single(rvec)
            s = logs.exp()
            c = P @ R.T
            uv = torch.stack([s * c[:, 0] + trans[0], -s * c[:, 1] + trans[1]], -1)
            e = (uv - target).norm(dim=-1)
            rep = {"all": float(e.mean()), "nose": float(e[self.emb.nose].mean())}
            cam = dict(
                view=view,
                R=R.cpu().numpy().astype(np.float64),
                t=np.array([float(trans[0]), float(trans[1]), 0.0]),
                s=float(s),
                img_wh=tuple(det["wh"]),
            )
        return cam, rep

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
