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
MAX_INV_TZ = 2.2   # en yakın kararlı kamera mesafesi ≈ 45 cm (aşırı perspektif bozulmasını önler)


def project_points_np(verts, cam):
    """Exact pinhole perspective projection (inv_tz=0 -> weak perspective).
    Returns (u, v, c_z) for verts (..., 3)."""
    R = cam["R"]
    s = float(cam["s"])
    t = cam["t"]
    inv_tz = float(cam.get("inv_tz", 0.0))
    c = verts @ R.T
    if inv_tz > 1e-6:
        pp = cam.get("pp")
        if pp is None:
            w, h = cam["img_wh"]
            pp = (w * 0.5, h * 0.5)
        denom = np.maximum(1.0 - inv_tz * c[..., 2], 0.25)
        u = pp[0] + (s * c[..., 0] + (t[0] - pp[0])) / denom
        v = pp[1] + (-s * c[..., 1] + (t[1] - pp[1])) / denom
    else:
        u = s * c[..., 0] + t[0]
        v = -s * c[..., 1] + t[1]
    return u, v, c[..., 2]


def _iris_scale_factor(obs, cams, eye_z_m=0.035):
    """Ön görünümdeki iris çapından (≈11,7 mm) metrik ölçek düzeltme katsayısı k döner.
    Perspektif derinliğini (göz düzlemi z≈3,5 cm) dikkate alır."""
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
    inv_tz = float(front_cam.get("inv_tz", 0.0))
    s_eye = front_cam["s"] / max(1.0 - inv_tz * eye_z_m, 0.25)
    d_mm_est = (float(np.mean(ds)) / s_eye) * 1000.0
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

        target, rv, ls, tt, pps = [], [], [], [], []
        for v in views:
            t2d, t3d = self._obs(obs[v])
            R, s, t = self._init_cam(P0, t3d)
            w_im, h_im = obs[v]["wh"]
            target.append(torch.as_tensor(t2d, dtype=torch.float32))
            rv.append(Rotation.from_matrix(R).as_rotvec())
            ls.append(np.log(s))
            tt.append(t)
            pps.append([w_im * 0.5, h_im * 0.5])
        target = torch.stack(target).to(dev)                    # (K,105,2)
        pp_t = torch.tensor(np.array(pps), dtype=torch.float32, device=dev)   # (K,2)
        rvec = torch.tensor(np.array(rv), dtype=torch.float32, device=dev, requires_grad=True)
        logs = torch.tensor(np.array(ls), dtype=torch.float32, device=dev, requires_grad=True)
        trans = torch.tensor(np.array(tt), dtype=torch.float32, device=dev, requires_grad=True)
        # Ters kamera derinliği inv_tz = 1/tz (m^-1): 0 = zayıf perspektif, ~2.0 = 50 cm telefon çekimi
        # Aşama A'da 0.5 (2 m) ile başlayıp Aşama A+B'de fotoğraftaki gerçek perspektife oturur
        raw_invz = torch.full((len(views),), -1.5, dtype=torch.float32, device=dev, requires_grad=True)
        beta = torch.zeros(1, N_BETA, device=dev, requires_grad=True)
        psi = torch.zeros(1, N_PSI, device=dev, requires_grad=True)
        nose_w = torch.where(self.emb.nose, NOSE_W, 1.0).to(dev)
        px_scale = 10.0                                          # 10 px hata ≈ 1 birim

        def get_invz():
            return MAX_INV_TZ * torch.sigmoid(raw_invz)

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

        def project(P, R, s, t, invz):
            c = torch.einsum("kij,pj->kpi", R, P)               # (K,105,3)
            denom = (1.0 - invz[:, None] * c[..., 2]).clamp_min(0.25)
            u = pp_t[:, 0:1] + (s[:, None] * c[..., 0] + (t[:, 0:1] - pp_t[:, 0:1])) / denom
            v = pp_t[:, 1:2] + (-s[:, None] * c[..., 1] + (t[:, 1:2] - pp_t[:, 1:2])) / denom
            return torch.stack([u, v], -1), c

        def loss_fn(use_shape):
            V = self.flame(beta if use_shape else None, psi if use_shape else None)
            P = self.emb.points(V)[0]
            R = rot(rvec)
            invz = get_invz()
            uv, c = project(P, R, logs.exp(), trans, invz)
            n = self.emb.normals(V)[0]
            nz = torch.einsum("kij,pj->kpi", R, n)[..., 2]       # kameraya bakan bileşen
            vis = (0.3 + nz).clamp(0.0, 1.0).detach()            # arka taraf noktaları az ağırlık
            w = vis * nose_w[None]
            err = ((uv - target) / px_scale).pow(2).sum(-1)      # (K,105)
            loss = (w * err).sum() / w.sum()
            # Görünümler arası tutarlı perspektif derinliği (tek görünümde aşırı kaçmayı önler)
            if len(views) > 1:
                loss = loss + 0.03 * (invz - invz.mean()).pow(2).mean()
            if use_shape:
                loss = loss + LAMBDA_BETA * beta.pow(2).sum() + LAMBDA_PSI * psi.pow(2).sum()
            return loss, uv

        opt = torch.optim.Adam([
            dict(params=[rvec], lr=0.01), dict(params=[logs], lr=0.01),
            dict(params=[trans], lr=1.0), dict(params=[raw_invz], lr=0.05)])
        for _ in range(steps_a):
            opt.zero_grad()
            l, _ = loss_fn(False)
            l.backward()
            opt.step()

        opt = torch.optim.Adam([
            dict(params=[rvec], lr=0.005), dict(params=[logs], lr=0.005),
            dict(params=[trans], lr=0.5), dict(params=[raw_invz], lr=0.02),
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
            invz_np = get_invz().cpu().numpy()
            # Çok küçük inv_tz (< 0.05 -> >20m) pratikte ortografiktir, temiz sıfırla
            invz_np = np.where(invz_np < 0.05, 0.0, invz_np)
            e = (uv - target).norm(dim=-1)                       # (K,105) px
            nm = self.emb.nose
            rep = {v: {"all": float(e[k].mean()), "nose": float(e[k][nm].mean())}
                   for k, v in enumerate(views)}

        cams = [dict(
            view=v,
            R=R[k].astype(np.float64),
            t=np.array([t[k, 0], t[k, 1], 0.0]),
            s=float(s[k]),
            inv_tz=float(invz_np[k]),
            pp=[float(pps[k][0]), float(pps[k][1])],
            img_wh=tuple(obs[v]["wh"]),
        ) for k, v in enumerate(views)]
        scale_k = _iris_scale_factor(obs, cams)
        verts = (V.cpu().numpy() * scale_k).astype(np.float32)
        if scale_k != 1.0:
            for c in cams:
                c["s"] = float(c["s"] / scale_k)
                c["inv_tz"] = float(c["inv_tz"] / scale_k)
        return FitResult(
            verts=verts, cams=cams, images=images or {},
            beta=beta.detach().cpu().numpy()[0], psi=psi.detach().cpu().numpy()[0],
            reproj_px=rep, seconds=time.time() - t0, scale_k=scale_k)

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
