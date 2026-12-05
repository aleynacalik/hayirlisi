"""Burun ince ayarı (PLAN 1.3): burun bölgesinde serbest köşe ofsetleri + profil silüeti.

V' = V + m ⊙ D   (m: kenarda 0'a inen maske ağırlığı, D: ofset, mm cinsinden optimize edilir)
Kayıp: 52 yoğun dış-burun noktasının izdüşüm hatası (yan görünümler profil için ağırlıklı)
       + λS·silüet kaybı (45°/yan fotoğraflardaki gerçek burun profil kenarı)
       + λL·||L(V') − L(V)||²  (Laplacian: pürüzsüz, dikiş yok)  + λD·||D||²
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from .landmarks import yaw_deg

REPO = Path(__file__).resolve().parents[1]
NOSE_JSON = REPO / "contract" / "nose_regions.json"

LAMBDA_L = 0.55
LAMBDA_D = 0.012
LAMBDA_SIL = 0.15
PX_SCALE = 10.0


def _load_anchors():
    with open(NOSE_JSON, encoding="utf-8") as f:
        return json.load(f)["anchors"]


def _smoothstep(d, r):
    t = np.clip(d / r, 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _dist_seg(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / float(ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def nose_mask(V0, anchors=None, r_dorsum=0.020, r_alar=0.012):
    """Şablondan burun maskesi: (idx, m). m kenarda 0, merkezde 1. Dudak ve yanak dışarıda."""
    if anchors is None:
        anchors = _load_anchors()
    A = {k: V0[i] for k, i in anchors.items()}
    d = _dist_seg(V0, A["nasion"], A["pronasale"]) / r_dorsum
    d = np.minimum(d, np.linalg.norm(V0 - A["alar_l"], axis=1) / r_alar)
    d = np.minimum(d, np.linalg.norm(V0 - A["alar_r"], axis=1) / r_alar)
    # Kolumella ve burun ucu alt eğimi de serbest kalsın; üst dudak (subnasale - 2 mm altı) sabit
    ok = (V0[:, 2] > A["subnasale"][2] - 0.012) & (V0[:, 1] > A["subnasale"][1] - 0.002)
    m = np.where(ok, _smoothstep(d, 1.0), 0.0)
    idx = np.where(m > 0)[0]
    return idx, m[idx].astype(np.float32)


def _laplacian(faces, n):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    return sp.diags(np.ones(n)) - sp.diags(1.0 / deg) @ A


def _extract_nose_silhouette_targets(V0, idx_nose, cams, sil_masks, anchors):
    """45°/yan fotoğraflardaki ön-plan maskesinden gerçek burun profil kenarını çıkarır.

    MediaPipe noktaları kemer ve uç çıkıklığını düzleştirebilir; gerçek burun-arka plan
    sınırı (GrabCut silüet maskesi) kemer ve uç profilini kişiye oturtur.
    Döner: [(cam_idx, band_vert_indices_np, dir_sign, u_target_px), ...]
    """
    if not sil_masks:
        return []
    targets = []
    p_nas = V0[anchors["nasion"]]
    p_tip = V0[anchors["pronasale"]]
    p_sub = V0[anchors["subnasale"]]
    V_nose = V0[idx_nose]
    non_nose = np.ones(len(V0), dtype=bool)
    non_nose[idx_nose] = False
    V_other = V0[non_nose]

    for k, cam in enumerate(cams):
        view = cam["view"]
        mask = sil_masks.get(view)
        if mask is None:
            continue
        R, s, t = np.asarray(cam["R"], dtype=np.float64), float(cam["s"]), np.asarray(cam["t"], dtype=np.float64)
        yaw = yaw_deg(R)
        if abs(yaw) < 28.0:
            continue
        dir_sign = 1.0 if yaw > 0 else -1.0
        H, W = mask.shape[:2]

        def proj(P):
            c = P @ R.T
            return s * c[..., 0] + t[0], -s * c[..., 1] + t[1]

        _, v_nas = proj(p_nas)
        _, v_tip = proj(p_tip)
        _, v_sub = proj(p_sub)
        if v_tip <= v_nas + 5.0:
            continue
        # Burun kökünün hemen altından burun ucu altına kadar (kemer + supratip + uç)
        v_top = v_nas + 0.12 * (v_tip - v_nas)
        v_bot = v_tip + 0.22 * max(v_sub - v_tip, 0.01 * s)
        v_rows = np.linspace(v_top, v_bot, 18)

        u_nose, v_nose = proj(V_nose)
        u_other, v_other = proj(V_other)
        band_px = max(3.0, 0.0028 * s)
        cor_in = max(5.0, 0.006 * s)
        cor_out = max(6.0, 0.007 * s)

        raw_rows = []
        for vj in v_rows:
            vi = int(round(vj))
            if vi < 2 or vi >= H - 2:
                continue
            in_band = np.flatnonzero(np.abs(v_nose - vj) <= band_px)
            if len(in_band) < 2:
                continue
            u_init = float(u_nose[in_band[np.argmax(dir_sign * u_nose[in_band])]])
            oth_band = np.flatnonzero(np.abs(v_other - vj) <= band_px * 1.5)
            u_oth_max = float((dir_sign * u_other[oth_band]).max()) if len(oth_band) else -1e9
            n_steps = int(round(cor_in + cor_out)) + 1
            us = u_init + dir_sign * np.linspace(-cor_in, cor_out, n_steps)
            ui = np.rint(us).astype(np.int32)
            valid = (ui >= 2) & (ui < W - 2)
            if valid.sum() < 6:
                continue
            vals = mask[vi, ui[valid]] > 0
            # İç taraf kesin ön-plan, dış taraf kesin arka-plan olmalı (temiz burun-hava sınırı)
            if not vals[:3].all() or vals[-2:].any():
                continue
            fg_pos = np.flatnonzero(vals)
            if len(fg_pos) == 0:
                continue
            u_tgt = float(us[valid][fg_pos[-1]])
            # Silüet sınırı gerçekten karşı yanak/kaş çıkıntısının önünde olmalı
            if dir_sign * u_tgt <= u_oth_max + 2.0:
                continue
            if abs(u_tgt - u_init) <= cor_out:
                raw_rows.append((in_band, u_tgt))

        if len(raw_rows) >= 3:
            us_raw = np.array([r[1] for r in raw_rows], dtype=np.float64)
            us_med = us_raw.copy()
            for i in range(1, len(us_raw) - 1):
                us_med[i] = float(np.median(us_raw[i - 1 : i + 2]))
            for (in_band, _), u_clean in zip(raw_rows, us_med):
                targets.append((k, idx_nose[in_band], dir_sign, float(u_clean)))
    return targets


def refine_nose(fitter, result, obs, steps=220, lam_l=LAMBDA_L, lam_d=LAMBDA_D,
                sil_masks=None, lam_sil=LAMBDA_SIL):
    """FitResult'taki verts'ün burnunu ince ayarlar (kameralar sabit). Yeni FitResult döndürür.

    obs: {view: dict(lm2d (478,2), ...)}  (fit_observations'a verilenle aynı)
    sil_masks: opsiyonel {view: uint8 (H,W)} ön-plan maskeleri (45°/yan burun silüeti için)
    """
    dev = fitter.dev
    anchors = _load_anchors()
    V0 = result.verts.astype(np.float64)
    idx, m = nose_mask(V0, anchors=anchors)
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

    # Profil derinliğini (kemer, çıkıklık, uç açısı) asıl gören yan görünümlere 2x ağırlık ver
    view_w_np = np.array(
        [2.0 if abs(yaw_deg(c["R"])) >= 20.0 else 1.0 for c in result.cams],
        dtype=np.float32,
    )
    view_w = torch.as_tensor(view_w_np, device=dev)[:, None]

    # İsteğe bağlı yan profil silüet hedefleri
    sil_cam_t = sil_dir_t = sil_tgt_t = sil_idx_t = sil_pad_t = None
    n_sil_pts = 0
    if sil_masks and lam_sil > 0:
        raw_sil = _extract_nose_silhouette_targets(V0, idx, result.cams, sil_masks, anchors)
        n_sil_pts = len(raw_sil)
        if n_sil_pts:
            max_b = max(len(r[1]) for r in raw_sil)
            sil_idx_np = np.zeros((n_sil_pts, max_b), dtype=np.int64)
            sil_pad_np = np.full((n_sil_pts, max_b), -1e9, dtype=np.float32)
            for j, (_, b_idx, _, _) in enumerate(raw_sil):
                sil_idx_np[j, : len(b_idx)] = b_idx
                sil_pad_np[j, : len(b_idx)] = 0.0
            sil_cam_t = torch.tensor([r[0] for r in raw_sil], dtype=torch.int64, device=dev)
            sil_dir_t = torch.tensor([r[2] for r in raw_sil], dtype=torch.float32, device=dev)
            sil_tgt_t = torch.tensor([r[3] for r in raw_sil], dtype=torch.float32, device=dev)
            sil_idx_t = torch.as_tensor(sil_idx_np, device=dev)
            sil_pad_t = torch.as_tensor(sil_pad_np, device=dev)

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
        w = (0.35 + nz).clamp(0.0, 1.0).detach() * nose[None] * view_w
        err = (((torch.stack([u, v], -1) - target) / PX_SCALE) ** 2).sum(-1)
        data = (w * err).sum() / w.sum().clamp_min(1e-6)
        lap = ((torch.sparse.mm(Lt, Vn)[ring_t] - LV0) * 1e3).pow(2).sum(-1).mean()
        reg = D.pow(2).sum(-1).mean()
        loss = data + lam_l * lap + lam_d * reg
        if n_sil_pts:
            # Genişlik (X) ön/52 noktayla korunur; yan silüet profil derinliğini (Y, Z) çeker.
            # Huber kaybı ile GrabCut maskesindeki olası aykırı piksellerin sivri çıkıntı yapması engellenir.
            Vn_sil = torch.cat([Vn[:, :1].detach(), Vn[:, 1:]], dim=1)
            c_all = torch.einsum("kij,vj->kvi", Rs, Vn_sil)
            u_all = s[:, None] * c_all[..., 0] + t[:, 0:1]
            ub = u_all[sil_cam_t[:, None], sil_idx_t]
            best = torch.argmax(sil_dir_t[:, None] * ub + sil_pad_t, dim=1, keepdim=True).detach()
            u_sil = ub.gather(1, best).squeeze(1)
            sil_err = torch.nn.functional.huber_loss(
                u_sil / PX_SCALE, sil_tgt_t / PX_SCALE, delta=0.5, reduction="mean"
            )
            loss = loss + lam_sil * sil_err
        return loss, data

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
        n_sil_pts=int(n_sil_pts),
        max_move_mm=float(move.max()),
        mean_move_mm=float(move.mean()),
    )
    return out
