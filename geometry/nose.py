"""Burun ince ayarı (PLAN 1.3): burun bölgesinde serbest köşe ofsetleri.

V' = V + m ⊙ D   (m: kenarda 0'a inen maske ağırlığı, D: ofset, mm cinsinden optimize edilir)
Kayıp: burun noktalarının (52 yoğun dış-burun noktası) izdüşüm hatası (kameralar sabit)
       + λL·||L(V') − L(V)||²  (Laplacian: pürüzsüz, dikiş yok)  + λD·||D||²
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

REPO = Path(__file__).resolve().parents[1]
NOSE_JSON = REPO / "contract" / "nose_regions.json"

LAMBDA_L = 0.05
LAMBDA_D = 0.01
PX_SCALE = 10.0


def _smoothstep(d, r):
    t = np.clip(d / r, 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _dist_seg(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / float(ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def nose_mask(V0, anchors=None, r_dorsum=0.018, r_alar=0.011):
    """Şablondan burun maskesi: (idx, m). m kenarda 0, merkezde 1. Dudak ve yanak dışarıda."""
    if anchors is None:
        with open(NOSE_JSON, encoding="utf-8") as f:
            anchors = json.load(f)["anchors"]
    A = {k: V0[i] for k, i in anchors.items()}
    d = _dist_seg(V0, A["nasion"], A["pronasale"]) / r_dorsum
    d = np.minimum(d, np.linalg.norm(V0 - A["alar_l"], axis=1) / r_alar)
    d = np.minimum(d, np.linalg.norm(V0 - A["alar_r"], axis=1) / r_alar)
    ok = (V0[:, 2] > A["subnasale"][2] - 0.012) & (V0[:, 1] > A["subnasale"][1] + 0.002)
    m = np.where(ok, _smoothstep(d, 1.0), 0.0)
    idx = np.where(m > 0)[0]
    return idx, m[idx].astype(np.float32)


def _laplacian(faces, n):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    return sp.diags(np.ones(n)) - sp.diags(1.0 / deg) @ A


def refine_nose(fitter, result, obs, steps=200, lam_l=LAMBDA_L, lam_d=LAMBDA_D):
    """FitResult'taki verts'ün burnunu ince ayarlar (kameralar sabit). Yeni FitResult döndürür.

    obs: {view: dict(lm2d (478,2), ...)}  (fit_observations'a verilenle aynı)
    """
    dev = fitter.dev
    V0 = result.verts.astype(np.float64)
    idx, m = nose_mask(V0)
    n = V0.shape[0]
    L = _laplacian(fitter.flame.faces, n).tocoo()
    Lt = torch.sparse_coo_tensor(np.vstack([L.row, L.col]), L.data.astype(np.float32), (n, n)).to(dev)
    # Laplacian cezası: maske + 1 halka (kenarda dikiş olmasın)
    ring = np.zeros(n, bool)
    ring[idx] = True
    ring |= (sp.csr_matrix(L) != 0).astype(int).dot(ring.astype(int)) > 0
    ring_t = torch.as_tensor(np.where(ring)[0], device=dev)

    V = torch.as_tensor(result.verts, dtype=torch.float32, device=dev)
    idx_t = torch.as_tensor(idx, device=dev)
    m_t = torch.as_tensor(m, device=dev)[:, None]
    D = torch.zeros(len(idx), 3, device=dev, requires_grad=True)   # mm
    views = [c["view"] for c in result.cams]
    # Yoğun 52 noktalı burun eşlemesi hazırsa ve gözlemlerde tüm noktalar doluysa onu kullan;
    # sentetik testlerde yalnız 105 nokta doluysa resmi emb'ye zarifçe geri dön.
    emb = fitter.emb
    dense = getattr(fitter, "nose_emb", None)
    if dense is not None and all(
        np.linalg.norm(obs[v]["lm2d"][dense.mp_idx], axis=1).min() > 1e-3 for v in views
    ):
        emb = dense
    nose = emb.nose
    Rs = torch.tensor(np.stack([c["R"] for c in result.cams]), dtype=torch.float32, device=dev)
    s = torch.tensor([c["s"] for c in result.cams], dtype=torch.float32, device=dev)
    t = torch.tensor(np.stack([c["t"] for c in result.cams]), dtype=torch.float32, device=dev)
    target = torch.as_tensor(np.stack([obs[v]["lm2d"][emb.mp_idx] for v in views]),
                             dtype=torch.float32, device=dev)
    LV0 = torch.sparse.mm(Lt, V)[ring_t].detach()

    def build(Dv):
        return V.index_add(0, idx_t, m_t * Dv * 1e-3)

    def loss_fn():
        Vn = build(D)
        P = emb.points(Vn)
        c = torch.einsum("kij,pj->kpi", Rs, P)
        u = s[:, None] * c[..., 0] + t[:, 0:1]
        v = -s[:, None] * c[..., 1] + t[:, 1:2]
        nrm = emb.normals(Vn)
        nz = torch.einsum("kij,pj->kpi", Rs, nrm)[..., 2]
        w = (0.3 + nz).clamp(0, 1).detach() * nose[None]
        err = (((torch.stack([u, v], -1) - target) / PX_SCALE) ** 2).sum(-1)
        data = (w * err).sum() / w.sum()
        lap = ((torch.sparse.mm(Lt, Vn)[ring_t] - LV0) * 1e3).pow(2).sum(-1).mean()
        reg = D.pow(2).sum(-1).mean()
        return data + lam_l * lap + lam_d * reg, data

    opt = torch.optim.Adam([D], lr=0.2)
    for _ in range(steps):
        opt.zero_grad()
        l, _ = loss_fn()
        l.backward()
        opt.step()

    with torch.no_grad():
        Vn = build(D)
        rep_emb = fitter.emb
        rep_target = torch.as_tensor(np.stack([obs[v]["lm2d"][rep_emb.mp_idx] for v in views]),
                                     dtype=torch.float32, device=dev)
        P_rep = rep_emb.points(Vn)
        c_rep = torch.einsum("kij,pj->kpi", Rs, P_rep)
        uv = torch.stack([s[:, None] * c_rep[..., 0] + t[:, 0:1], -s[:, None] * c_rep[..., 1] + t[:, 1:2]], -1)
        e = (uv - rep_target).norm(dim=-1)
        rep = {v: {"all": float(e[k].mean()), "nose": float(e[k][rep_emb.nose].mean())} for k, v in enumerate(views)}
        move = (m_t * D).norm(dim=-1) if len(idx) else torch.zeros(1)
    out = replace(result, verts=Vn.cpu().numpy().astype(np.float32), reproj_px=rep)
    out.nose_info = dict(
        n_verts=int(len(idx)),
        n_landmarks=int(nose.sum()),
        max_move_mm=float(move.max()),
        mean_move_mm=float(move.mean()),
    )
    return out
