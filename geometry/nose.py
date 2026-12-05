"""Burun ince ayarı (PLAN 1.3) ve saçlı deri hacim uyumu: 5023 FLAME köşesi korunur.

refine_nose:
    V' = V + m ⊙ D   (m: kenarda 0'a inen burun maskesi, D: ofset mm)
    Kayıp: 52 dış-burun noktasının izdüşüm hatası
           + λS·silüet kaybı (45°/90° fotoğraflardaki gerçek burun profil kenarı)
           + λL·||L(V') − L(V)||²  + λD·||D||²

refine_scalp:
    Yalnız kaş/kulak üstündeki saçlı deri köşelerini (yüz ve burun 0,0000 mm sabit)
    fotoğraflardaki saç silüetine göre dışa doğru pürüzsüz kabartır.
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from .fit import project_points_np
from .landmarks import yaw_deg

REPO = Path(__file__).resolve().parents[1]
NOSE_JSON = REPO / "contract" / "nose_regions.json"

LAMBDA_L = 0.05
LAMBDA_D = 0.01
LAMBDA_SIL = 0.6
PX_SCALE = 10.0


def _smoothstep(d, r):
    t = np.clip(d / r, 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _dist_seg(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / float(ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def _load_anchors():
    with open(NOSE_JSON, encoding="utf-8") as f:
        return json.load(f)["anchors"]


def nose_mask(V0, anchors=None, r_dorsum=0.018, r_alar=0.011):
    """Şablondan burun maskesi: (idx, m). m kenarda 0, merkezde 1. Dudak ve yanak dışarıda."""
    if anchors is None:
        anchors = _load_anchors()
    A = {k: V0[i] for k, i in anchors.items()}
    d = _dist_seg(V0, A["nasion"], A["pronasale"]) / r_dorsum
    d = np.minimum(d, np.linalg.norm(V0 - A["alar_l"], axis=1) / r_alar)
    d = np.minimum(d, np.linalg.norm(V0 - A["alar_r"], axis=1) / r_alar)
    ok = (V0[:, 2] > A["subnasale"][2] - 0.012) & (V0[:, 1] > A["subnasale"][1] + 0.002)
    m = np.where(ok, _smoothstep(d, 1.0), 0.0)
    idx = np.where(m > 0)[0]
    return idx, m[idx].astype(np.float32)


def scalp_mask(V0):
    """Yalnız kaş/kulak tepesinin (y>54 mm) üstündeki saçlı deri maskesi: (idx, m).
    Yüz, göz, burun, kulaklar (y<=49.3 mm, z∈[-95,-19]) ve boyun kesinlikle 0,0000 mm sabit."""
    x_abs = np.abs(V0[:, 0])
    y = V0[:, 1]
    z = V0[:, 2]
    # Kulak üstü güvenli sınırı: alın saç çizgisinde +58mm, kulak üstünde +54mm, tam arka kafa (z<-100mm) +32mm
    y_back = np.where(z < -0.095, 0.054 + 0.45 * (z + 0.095), 0.054)
    y_thresh = np.maximum(y_back, 0.054 + 0.20 * np.maximum(z, 0.0))
    margin = np.clip((y - y_thresh) / 0.045, 0.0, 1.0)
    m = margin * margin * (3.0 - 2.0 * margin)
    # Ekstra kulak bölgesi koruması (|x|>62mm, y<58mm, z∈[-102,-12]mm kesin 0)
    ear_guard = (x_abs > 0.062) & (y < 0.058) & (z > -0.102) & (z < -0.012)
    m = np.where(ear_guard | (y < 0.025), 0.0, m)
    idx = np.where(m > 1e-3)[0]
    return idx, m[idx].astype(np.float32)


def _laplacian(faces, n):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    return sp.diags(np.ones(n)) - sp.diags(1.0 / deg) @ A


def _extract_nose_silhouette_targets(V0, idx_nose, cams, sil_masks, anchors):
    """45°/90° yan fotoğraflardaki ön-plan maskesinden burun profil silüet hedeflerini çıkarır.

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
        R, s, t = cam["R"], float(cam["s"]), cam["t"]
        yaw = yaw_deg(R)
        if abs(yaw) < 30.0:
            continue
        dir_sign = 1.0 if yaw > 0 else -1.0
        H, W = mask.shape[:2]

        def proj(P):
            u_, v_, _ = project_points_np(P, cam)
            return u_, v_

        _, v_nas = proj(p_nas)
        _, v_tip = proj(p_tip)
        _, v_sub = proj(p_sub)
        if v_tip <= v_nas + 5.0:
            continue
        # Kirpiklerin altından (nasion→uç %15'i) burun ucu altına kadar (hump + supratip + uç)
        v_top = v_nas + 0.15 * (v_tip - v_nas)
        v_bot = v_tip + 0.18 * max(v_sub - v_tip, 0.01 * s)
        v_rows = np.linspace(v_top, v_bot, 16)

        u_nose, v_nose = proj(V_nose)
        u_other, v_other = proj(V_other)
        band_px = max(3.0, 0.0028 * s)
        cor_in = max(6.0, 0.007 * s)
        cor_out = max(7.0, 0.009 * s)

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
            # Koridor boyunca içten dışa tara: ön-plan (1) → arka-plan (0) geçişini bul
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
            # Son ön-plan pikseli
            fg_pos = np.flatnonzero(vals)
            if len(fg_pos) == 0:
                continue
            u_tgt = float(us[valid][fg_pos[-1]])
            # Fotoğraftaki silüet sınırı gerçekten karşı yanak/kaş çıkıntısının ÖNÜNDE olmalı!
            if dir_sign * u_tgt <= u_oth_max + 2.0:
                continue
            if abs(u_tgt - u_init) <= cor_out:
                raw_rows.append((in_band, u_tgt))

        if len(raw_rows) >= 3:
            # 3 noktalı medyan filtresi ile tek piksellik maske gürültüsünü temizle
            us_raw = np.array([r[1] for r in raw_rows], dtype=np.float64)
            us_med = us_raw.copy()
            for i in range(1, len(us_raw) - 1):
                us_med[i] = float(np.median(us_raw[i - 1:i + 2]))
            for (in_band, _), u_clean in zip(raw_rows, us_med):
                targets.append((k, idx_nose[in_band], dir_sign, float(u_clean)))
    return targets


def refine_nose(fitter, result, obs, steps=200, lam_l=LAMBDA_L, lam_d=LAMBDA_D,
                sil_masks=None, lam_sil=LAMBDA_SIL):
    """FitResult'taki verts'ün burnunu ince ayarlar (kameralar sabit). Yeni FitResult döndürür.

    obs: {view: dict(lm2d (478,2), ...)}  (fit_observations'a verilenle aynı)
    sil_masks: opsiyonel {view: uint8 (H,W)} ön-plan maskeleri (45°/90° burun silüeti için)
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
    invz = torch.tensor([float(c.get("inv_tz", 0.0)) for c in result.cams], dtype=torch.float32, device=dev)
    pp = torch.tensor(
        [c["pp"] if "pp" in c else [c["img_wh"][0] * 0.5, c["img_wh"][1] * 0.5] for c in result.cams],
        dtype=torch.float32, device=dev,
    )
    target = torch.as_tensor(np.stack([obs[v]["lm2d"][emb.mp_idx] for v in views]),
                             dtype=torch.float32, device=dev)
    LV0 = torch.sparse.mm(Lt, V)[ring_t].detach()

    def proj_t(P_in):
        c = torch.einsum("kij,pj->kpi", Rs, P_in)
        denom = (1.0 - invz[:, None] * c[..., 2]).clamp_min(0.25)
        u = pp[:, 0:1] + (s[:, None] * c[..., 0] + (t[:, 0:1] - pp[:, 0:1])) / denom
        v = pp[:, 1:2] + (-s[:, None] * c[..., 1] + (t[:, 1:2] - pp[:, 1:2])) / denom
        return u, v

    # Silüet hedeflerini vektörel padded tensörlere paketle (step başına tek matmul -> ~0,1 sn ek süre)
    sil_cam_t = sil_dir_t = sil_tgt_t = sil_idx_t = sil_pad_t = None
    n_sil_pts = 0
    if sil_masks:
        raw_sil = _extract_nose_silhouette_targets(V0, idx, result.cams, sil_masks, anchors)
        n_sil_pts = len(raw_sil)
        if n_sil_pts:
            max_b = max(len(r[1]) for r in raw_sil)
            sil_idx_np = np.zeros((n_sil_pts, max_b), dtype=np.int64)
            sil_pad_np = np.full((n_sil_pts, max_b), -1e9, dtype=np.float32)
            for j, (_, b_idx, _, _) in enumerate(raw_sil):
                sil_idx_np[j, :len(b_idx)] = b_idx
                sil_pad_np[j, :len(b_idx)] = 0.0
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
        u, v = proj_t(P)
        nrm = emb.normals(Vn)
        nz = torch.einsum("kij,pj->kpi", Rs, nrm)[..., 2]
        w = (0.3 + nz).clamp(0, 1).detach() * nose[None]
        err = (((torch.stack([u, v], -1) - target) / PX_SCALE) ** 2).sum(-1)
        data = (w * err).sum() / w.sum()
        lap = ((torch.sparse.mm(Lt, Vn)[ring_t] - LV0) * 1e3).pow(2).sum(-1).mean()
        reg = D.pow(2).sum(-1).mean()
        loss = data + lam_l * lap + lam_d * reg
        if n_sil_pts:
            # Genişlik (X) ön fotodan 52 noktayla belirlenir; yan silüet yalnız profil derinliğini (Y, Z) çeksin
            Vn_sil = torch.cat([Vn[:, :1].detach(), Vn[:, 1:]], dim=1)
            u_all, _ = proj_t(Vn_sil)                                                         # (K, V)
            ub = u_all[sil_cam_t[:, None], sil_idx_t]                                         # (S, B)
            best = torch.argmax(sil_dir_t[:, None] * ub + sil_pad_t, dim=1, keepdim=True).detach()
            u_sil = ub.gather(1, best).squeeze(1)
            loss = loss + lam_sil * ((u_sil - sil_tgt_t) / PX_SCALE).pow(2).mean()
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
        u_r, v_r = proj_t(P_rep)
        uv = torch.stack([u_r, v_r], -1)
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


def refine_scalp(fitter, result, sil_masks, steps=120, lam_l=2.0, max_grow_mm=10.0):
    """Üst saçlı deri köşelerini fotoğraflardaki saç silüetine göre dışa doğru pürüzsüz kabartır.

    Yüz, gözler, burun, kulaklar ve boyun 0,0000 mm sabit kalır; 5023 FLAME köşesi değişmez.
    """
    if not sil_masks:
        return result
    dev = fitter.dev
    V0 = result.verts.astype(np.float64)
    idx, m = scalp_mask(V0)
    if len(idx) == 0:
        return result

    # Kafa içi merkezinden dışa doğru radyal yönler
    center3d = np.array([0.0, 0.035, -0.045], dtype=np.float64)
    n_out = V0[idx] - center3d[None, :]
    n_out /= np.linalg.norm(n_out, axis=1, keepdims=True) + 1e-12

    # Her görünümde üst kafa kemeri boyunca 28 radyal ışınla saç dış sınırını çıkar
    rays = []
    angles = np.linspace(-82.0, 82.0, 28)  # 0° = tam yukarı (-v), ±82° = şakaklar
    V_scalp = V0[idx]
    for k, cam in enumerate(result.cams):
        mask = sil_masks.get(cam["view"])
        if mask is None:
            continue
        R, s, t = cam["R"], float(cam["s"]), cam["t"]
        H, W = mask.shape[:2]
        u0, v0, _ = project_points_np(center3d, cam)
        u0, v0 = float(u0), float(v0)
        us, vs, _ = project_points_np(V_scalp, cam)
        du, dv = us - u0, -(vs - v0)  # +dv = yukarı
        ang_v = np.degrees(np.arctan2(du, dv))
        rad_v = np.hypot(du, dv)
        max_grow_px = max_grow_mm * 1e-3 * s

        cam_rays = []
        for th in angles:
            in_sec = np.flatnonzero(np.abs(ang_v - th) <= 5.5)
            if len(in_sec) < 2:
                continue
            r_init = float(rad_v[in_sec].max())
            if r_init < 20.0:
                continue
            rad_th = np.radians(th)
            dx, dy = np.sin(rad_th), -np.cos(rad_th)
            # r_init*0.85'ten r_init + max_grow_px + 6 px'e kadar maske sınırını tara
            r_start = max(4.0, r_init * 0.85)
            r_end = r_init + max_grow_px + 6.0
            n_st = int(round(r_end - r_start)) + 1
            rs = np.linspace(r_start, r_end, n_st)
            xs = np.rint(u0 + dx * rs).astype(np.int32)
            ys = np.rint(v0 + dy * rs).astype(np.int32)
            # Baş tepesi kadrajdan kesilmişse bu ışını atla
            if (xs < 3).any() or (xs >= W - 3).any() or (ys < 3).any() or (ys >= H - 3).any():
                continue
            vals = mask[ys, xs] > 0
            if not vals[:3].any() or vals[-2:].any():
                continue
            fg = np.flatnonzero(vals)
            r_tgt = float(rs[fg[-1]])
            # Yalnız dışa kabarma (saç hacmi) — kafatasını içeri çökertme
            r_tgt = float(np.clip(r_tgt, r_init, r_init + max_grow_px))
            cam_rays.append((in_sec, r_tgt))

        if len(cam_rays) >= 4:
            rt_raw = np.array([r[1] for r in cam_rays], dtype=np.float64)
            rt_med = rt_raw.copy()
            for i in range(1, len(rt_raw) - 1):
                rt_med[i] = float(np.median(rt_raw[i - 1:i + 2]))
            for (in_sec, _), r_clean in zip(cam_rays, rt_med):
                rays.append((k, idx[in_sec], float(u0), float(v0), float(r_clean)))

    if not rays:
        return result

    n = V0.shape[0]
    L = _laplacian(fitter.flame.faces, n).tocoo()
    Lt = torch.sparse_coo_tensor(np.vstack([L.row, L.col]), L.data.astype(np.float32), (n, n)).to(dev)
    ring = np.zeros(n, bool)
    ring[idx] = True
    ring |= (sp.csr_matrix(L) != 0).astype(int).dot(ring.astype(int)) > 0
    ring_t = torch.as_tensor(np.where(ring)[0], device=dev)

    V = torch.as_tensor(result.verts, dtype=torch.float32, device=dev)
    idx_t = torch.as_tensor(idx, device=dev)
    m_t = torch.as_tensor(m, device=dev)[:, None]
    n_out_t = torch.as_tensor(n_out, dtype=torch.float32, device=dev)
    # Sigmoid parametrizasyonu: (0, max_grow_mm) arasında her yerde sıfırdan farklı gradyan
    raw = torch.full((len(idx), 1), -4.0, device=dev, requires_grad=True)
    Rs = torch.tensor(np.stack([c["R"] for c in result.cams]), dtype=torch.float32, device=dev)
    s_t = torch.tensor([c["s"] for c in result.cams], dtype=torch.float32, device=dev)
    t_t = torch.tensor(np.stack([c["t"] for c in result.cams]), dtype=torch.float32, device=dev)
    invz_t = torch.tensor([float(c.get("inv_tz", 0.0)) for c in result.cams], dtype=torch.float32, device=dev)
    pp_t = torch.tensor(
        [c["pp"] if "pp" in c else [c["img_wh"][0] * 0.5, c["img_wh"][1] * 0.5] for c in result.cams],
        dtype=torch.float32, device=dev,
    )
    LV0 = torch.sparse.mm(Lt, V)[ring_t].detach()

    # Tüm ışınları tek vektörel tensöre paketle
    n_rays = len(rays)
    max_r = max(len(r[1]) for r in rays)
    ray_idx_np = np.zeros((n_rays, max_r), dtype=np.int64)
    ray_pad_np = np.full((n_rays, max_r), -1e9, dtype=np.float32)
    for j, (_, r_idx, _, _, _) in enumerate(rays):
        ray_idx_np[j, :len(r_idx)] = r_idx
        ray_pad_np[j, :len(r_idx)] = 0.0
    ray_cam_t = torch.tensor([r[0] for r in rays], dtype=torch.int64, device=dev)
    ray_u0_t = torch.tensor([r[2] for r in rays], dtype=torch.float32, device=dev)[:, None]
    ray_v0_t = torch.tensor([r[3] for r in rays], dtype=torch.float32, device=dev)[:, None]
    ray_tgt_t = torch.tensor([r[4] for r in rays], dtype=torch.float32, device=dev)
    ray_idx_t = torch.as_tensor(ray_idx_np, device=dev)
    ray_pad_t = torch.as_tensor(ray_pad_np, device=dev)

    def grow_mm(rv):
        return float(max_grow_mm) * torch.sigmoid(rv)

    def build(rv):
        return V.index_add(0, idx_t, m_t * (grow_mm(rv) * 1e-3) * n_out_t)

    opt = torch.optim.Adam([raw], lr=0.15)
    for _ in range(steps):
        opt.zero_grad()
        Vn = build(raw)
        c_all = torch.einsum("kij,pj->kpi", Rs, Vn)                                       # (K, V, 3)
        denom = (1.0 - invz_t[:, None] * c_all[..., 2]).clamp_min(0.25)
        u_all = pp_t[:, 0:1] + (s_t[:, None] * c_all[..., 0] + (t_t[:, 0:1] - pp_t[:, 0:1])) / denom
        v_all = pp_t[:, 1:2] + (-s_t[:, None] * c_all[..., 1] + (t_t[:, 1:2] - pp_t[:, 1:2])) / denom
        ur = u_all[ray_cam_t[:, None], ray_idx_t]
        vr = v_all[ray_cam_t[:, None], ray_idx_t]
        rr = torch.sqrt((ur - ray_u0_t).pow(2) + (vr - ray_v0_t).pow(2) + 1e-6)
        best = torch.argmax(rr + ray_pad_t, dim=1, keepdim=True).detach()
        r_sil = rr.gather(1, best).squeeze(1)
        sil_loss = ((r_sil - ray_tgt_t) / PX_SCALE).pow(2).mean()
        lap = ((torch.sparse.mm(Lt, Vn)[ring_t] - LV0) * 1e3).pow(2).sum(-1).mean()
        reg = grow_mm(raw).pow(2).mean()
        loss = sil_loss + lam_l * lap + 0.002 * reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        Vn = build(raw)
        grown = (m_t * grow_mm(raw)).squeeze(-1)
    out = replace(result, verts=Vn.cpu().numpy().astype(np.float32))
    if hasattr(result, "nose_info"):
        out.nose_info = result.nose_info
    out.scalp_info = dict(
        n_verts=int(len(idx)),
        n_rays=int(len(rays)),
        max_grow_mm=float(grown.max()),
        mean_grow_mm=float(grown.mean()),
    )
    return out
