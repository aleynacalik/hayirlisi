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
from scipy.spatial import cKDTree
import torch

from .landmarks import yaw_deg

REPO = Path(__file__).resolve().parents[1]
NOSE_JSON = REPO / "contract" / "nose_regions.json"

LAMBDA_L = 0.40
LAMBDA_D = 0.012
LAMBDA_SIL = 1.25
PX_SCALE = 10.0

# Yan optik profil silüeti varken MediaPipe'ın kemeri düzleştiren burun sırtı ve üst yan duvar noktaları.
# Ön görünümde (|yaw| < 20°) tam ağırlıkta kalırlar; yan görünümlerde gerçek fotoğraf silüetinin önüne geçmesinler.
DORSAL_BRIDGE_MP = {
    6, 197, 195, 5, 4, 1,
    122, 351, 196, 419, 3, 248, 51, 281,
}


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


def _mesh_edges(faces):
    """Yönsüz benzersiz üçgen kenarları: (M, 2) int64."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def _extract_nose_silhouette_targets(V0, faces, idx_nose, cams, sil_masks, anchors, images=None):
    """Yan fotoğraflardaki ön-plan maskesi + tam çözünürlüklü RGB kenardan gerçek burun profilini çıkarır.

    Önemli: kalın yatay bant yerine tam tarama çizgisi - üçgen kenarı kesişimi (u_cross) kullanılır;
    böylece burun sırtı eğiminden doğan 2-3 px sapma sıfırlanır ve kemer milimetrik yakalanır.
    Döner: ([(cam_idx, edge_a_np, edge_b_np, vj_float, dir_sign, u_target_px), ...], set_of_sil_cam_indices)
    """
    if not sil_masks:
        return [], set()
    targets = []
    sil_cams = set()
    p_nas = V0[anchors["nasion"]]
    p_tip = V0[anchors["pronasale"]]
    p_sub = V0[anchors["subnasale"]]

    edges = _mesh_edges(faces)
    in_nose = np.zeros(len(V0), dtype=bool)
    in_nose[idx_nose] = True
    is_nose_edge = in_nose[edges[:, 0]] | in_nose[edges[:, 1]]
    E_nose = edges[is_nose_edge]
    E_other = edges[~is_nose_edge]

    for k, cam in enumerate(cams):
        view = cam["view"]
        mask = sil_masks.get(view)
        if mask is None:
            continue
        rgb = images.get(view) if images else None
        R, s, t = np.asarray(cam["R"], dtype=np.float64), float(cam["s"]), np.asarray(cam["t"], dtype=np.float64)
        yaw = yaw_deg(R)
        if abs(yaw) < 25.0:
            continue
        dir_sign = 1.0 if yaw > 0 else -1.0
        H, W = mask.shape[:2]

        c_all = V0 @ R.T
        u_all = s * c_all[:, 0] + t[0]
        v_all = -s * c_all[:, 1] + t[1]

        v_nas = float(v_all[anchors["nasion"]])
        v_tip = float(v_all[anchors["pronasale"]])
        v_sub = float(v_all[anchors["subnasale"]])
        if v_tip <= v_nas + 5.0:
            continue
        # Burun kökünün hemen altından (%16) burun ucuna kadar 22 yoğun tarama çizgisi
        # (kaş/göz çukuru basamağı ve alt burun deliği büzülmesinden uzak durur)
        v_top = v_nas + 0.16 * (v_tip - v_nas)
        v_bot = v_tip + 0.04 * max(v_sub - v_tip, 0.01 * s)
        v_rows = np.linspace(v_top, v_bot, 22)

        vn0, vn1 = v_all[E_nose[:, 0]], v_all[E_nose[:, 1]]
        un0, un1 = u_all[E_nose[:, 0]], u_all[E_nose[:, 1]]
        vo0, vo1 = v_all[E_other[:, 0]], v_all[E_other[:, 1]]
        uo0, uo1 = u_all[E_other[:, 0]], u_all[E_other[:, 1]]

        cor_in = max(6.0, 0.008 * s)
        cor_out = max(10.0, 0.010 * s)
        cheek_margin = max(3.5, 0.0030 * s)

        raw_rows = []
        for vj in v_rows:
            vi = int(round(vj))
            if vi < 2 or vi >= H - 2:
                continue
            # Tarama çizgisini (vj) tam kesen burun kenarları
            cross_n = ((vn0 <= vj) & (vn1 >= vj)) | ((vn1 <= vj) & (vn0 >= vj))
            en_idx = np.flatnonzero(cross_n)
            if len(en_idx) < 2:
                continue
            dvn = vn1[en_idx] - vn0[en_idx]
            al_n = np.where(np.abs(dvn) > 1e-6, (vj - vn0[en_idx]) / np.where(np.abs(dvn) > 1e-6, dvn, 1.0), 0.5)
            al_n = np.clip(al_n, 0.0, 1.0)
            u_cross_n = (1.0 - al_n) * un0[en_idx] + al_n * un1[en_idx]
            u_init = float(u_cross_n[np.argmax(dir_sign * u_cross_n)])

            # Aynı tarama çizgisindeki burun-dışı yüz kenarları (karşı yanak/kaş çıkıntısı)
            cross_o = ((vo0 <= vj) & (vo1 >= vj)) | ((vo1 <= vj) & (vo0 >= vj))
            eo_idx = np.flatnonzero(cross_o)
            if len(eo_idx):
                dvo = vo1[eo_idx] - vo0[eo_idx]
                al_o = np.where(np.abs(dvo) > 1e-6, (vj - vo0[eo_idx]) / np.where(np.abs(dvo) > 1e-6, dvo, 1.0), 0.5)
                al_o = np.clip(al_o, 0.0, 1.0)
                u_cross_o = (1.0 - al_o) * uo0[eo_idx] + al_o * uo1[eo_idx]
                u_oth_max = float((dir_sign * u_cross_o).max())
            else:
                u_oth_max = -1e9

            # Başlangıç burun profili karşı yanağın çok arkasındaysa bu satır gerçek silüet değildir
            if dir_sign * u_init < u_oth_max - max(5.0, 0.0045 * s):
                continue

            n_steps = int(round(cor_in + cor_out)) + 1
            us = u_init + dir_sign * np.linspace(-cor_in, cor_out, n_steps)
            ui = np.rint(us).astype(np.int32)
            valid = (ui >= 2) & (ui < W - 2)
            if valid.sum() < 8:
                continue
            u_valid = us[valid]
            ui_valid = ui[valid]
            vals = mask[vi, ui_valid] > 0
            # İç taraf kesin ön-plan, dış taraf kesin arka-plan olmalı (temiz burun-hava sınırı)
            if not vals[:3].all() or vals[-2:].any():
                continue
            fg_pos = np.flatnonzero(vals)
            if len(fg_pos) == 0:
                continue
            u_tgt = float(u_valid[fg_pos[-1]])

            # Tam çözünürlüklü RGB dıştan-içe kenar iyileştirmesi:
            # 256px GrabCut'ın traşladığı 2-4 mm kemeri geri kazanır; burun sırtı parlamasından etkilenmez.
            if rgb is not None and rgb.shape[:2] == (H, W):
                strip = rgb[vi - 1 : vi + 2, ui_valid].mean(axis=0).astype(np.float32)  # (L, 3)
                skin_ref = np.median(strip[:4], axis=0)
                bg_ref = np.median(strip[-4:], axis=0)
                contrast = float(np.linalg.norm(skin_ref - bg_ref))
                if contrast >= 22.0:
                    d_bg = np.linalg.norm(strip - bg_ref[None, :], axis=1)
                    d_skin = np.linalg.norm(strip - skin_ref[None, :], axis=1)
                    bg_noise = float(np.median(d_bg[-5:]))
                    bg_thresh = max(16.0, 3.0 * bg_noise, 0.48 * contrast)
                    # Dıştan (arka plandan) içe doğru yürüyerek %50 gerçek ten/burun sınırını bul
                    is_not_bg = (d_bg > bg_thresh) & ((d_skin < d_bg) | (d_bg > 0.58 * contrast))
                    if is_not_bg[:2].all() and not is_not_bg[-2:].any():
                        fg_rgb = np.flatnonzero(is_not_bg)
                        if len(fg_rgb):
                            u_rgb = float(u_valid[fg_rgb[-1]])
                            # GrabCut'tan makul aralıktaysa (<= 7 mm fark) keskin RGB sınırını kullan
                            if abs(u_rgb - u_tgt) <= max(7.0, 0.007 * s):
                                u_tgt = u_rgb

            # Silüet sınırı gerçekten karşı yanak/kaş çıkıntısının belirgin biçimde önünde olmalı
            if dir_sign * u_tgt <= u_oth_max + cheek_margin:
                continue
            if abs(u_tgt - u_init) <= cor_out:
                # Optimizasyon sırasında köşeler az oynasa da kesişimi kaçırmamak için ±1.5 px komşu kenarları ekle
                near_n = (np.minimum(vn0, vn1) <= vj + 1.5) & (np.maximum(vn0, vn1) >= vj - 1.5)
                e_sub = E_nose[np.flatnonzero(near_n)]
                t_norm = float(np.clip((vj - v_nas) / max(v_tip - v_nas, 1e-6), 0.0, 1.2))
                raw_rows.append((e_sub[:, 0], e_sub[:, 1], float(vj), u_init, u_tgt, t_norm))

        if len(raw_rows) >= 8:
            t_arr = np.array([r[5] for r in raw_rows], dtype=np.float64)
            # Profil kemerini güvenilir ölçebilmek için hem üst köprü hem burun ucu görünmeli
            if float(t_arr.max() - t_arr.min()) < 0.45:
                continue
            u_inits = np.array([r[3] for r in raw_rows], dtype=np.float64)
            u_tgts = np.array([r[4] for r in raw_rows], dtype=np.float64)
            # 1) 3 noktalı medyan ile tek satırlık kenar sıçramalarını temizle
            u_med = u_tgts.copy()
            for i in range(1, len(u_tgts) - 1):
                u_med[i] = float(np.median(u_tgts[i - 1 : i + 2]))

            # 2) KİRİŞ DÜZELTMESİ (chord-detrending):
            # Kamera kayması, açı/perspektif sapması veya maskenin birkaç piksel genişlemesi
            # tüm profili doğrusal kaydırır; başlangıç-bitiş kirişinden sapmayı (gerçek eğrilik)
            # ölçmek sahte kemer oluşumunu tamamen engeller!
            t0, t1 = float(t_arr[0]), float(t_arr[-1])
            frac = (t_arr - t0) / max(t1 - t0, 1e-6)
            chord_photo = (1.0 - frac) * u_med[0] + frac * u_med[-1]
            chord_mesh = (1.0 - frac) * u_inits[0] + frac * u_inits[-1]
            arch_photo = dir_sign * (u_med - chord_photo)
            arch_mesh = dir_sign * (u_inits - chord_mesh)
            delta_arch = arch_photo - arch_mesh

            # 3) Pürüzsüz 3. derece anatomik eğriye oturt; gürültülü kenar (RMS > 2.4 px) varsa atla
            deg = min(3, len(t_arr) - 1)
            poly = np.poly1d(np.polyfit(t_arr, delta_arch, deg))
            du_smooth = poly(t_arr)
            fit_rms = float(np.sqrt(np.mean((delta_arch - du_smooth) ** 2)))
            if fit_rms > max(2.4, 0.0022 * s):
                continue

            # Kiriş düzeltmesi uçları zaten 0'a çeker; yalnızca hafif uç yumuşatması uygula
            end_taper = np.sin(np.pi * np.clip(frac, 0.0, 1.0)) ** 0.30
            max_arch = max(5.0, 0.0045 * s)
            du_clean = np.clip(du_smooth * end_taper, -max_arch, max_arch)
            sil_cams.add(k)
            u_cleans = u_inits + dir_sign * du_clean
            for (ea, eb, vj, _, _, _), u_clean in zip(raw_rows, u_cleans):
                targets.append((k, ea, eb, vj, dir_sign, float(u_clean)))
    return targets, sil_cams


def refine_nose(fitter, result, obs, steps=260, lam_l=LAMBDA_L, lam_d=LAMBDA_D,
                sil_masks=None, lam_sil=LAMBDA_SIL, images=None):
    """FitResult'taki verts'ün burnunu ince ayarlar (kameralar sabit). Yeni FitResult döndürür.

    obs: {view: dict(lm2d (478,2), ...)}  (fit_observations'a verilenle aynı)
    sil_masks: opsiyonel {view: uint8 (H,W)} ön-plan maskeleri (yan burun profil silüeti için)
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

    # Başlangıç burun izdüşüm hatası çok yüksek olan (bozuk hizalanmış 90° vb.) görünümleri silüetten hariç tut
    with torch.no_grad():
        P0_chk = emb.points(V)
        c0_chk = torch.einsum("kij,pj->kpi", Rs, P0_chk)
        uv0_chk = torch.stack([s[:, None] * c0_chk[..., 0] + t[:, 0:1], -s[:, None] * c0_chk[..., 1] + t[:, 1:2]], -1)
        init_nose_err = (uv0_chk - target).norm(dim=-1)[:, nose].mean(dim=1).cpu().numpy()

    # Profil derinliğini (kemer, çıkıklık, uç açısı) asıl gören yan görünümlere 2x ağırlık ver;
    # kamerası bozuk hizalanmış bir ek açı varsa ağırlığını otomatik düşür.
    yaws_abs = [abs(yaw_deg(c["R"])) for c in result.cams]
    view_w_np = np.array(
        [
            (0.25 if init_nose_err[k] > 8.5 else (2.0 if y >= 20.0 else 1.0))
            for k, y in enumerate(yaws_abs)
        ],
        dtype=np.float32,
    )
    view_w = torch.as_tensor(view_w_np, device=dev)[:, None]

    # İsteğe bağlı yan profil silüet hedefleri (kiriş düzeltmeli gerçek kemer eğriliği)
    sil_cam_t = sil_dir_t = sil_tgt_t = sil_vj_t = sil_ea_t = sil_eb_t = sil_pad_t = None
    sil_cams = set()
    n_sil_pts = 0
    if sil_masks and lam_sil > 0:
        src_imgs = images if images is not None else getattr(result, "images", None)
        good_sil_masks = {
            c["view"]: sil_masks[c["view"]]
            for k, c in enumerate(result.cams)
            if c["view"] in sil_masks and init_nose_err[k] <= 6.5
        }
        raw_sil, sil_cams = _extract_nose_silhouette_targets(
            V0, fitter.flame.faces, idx, result.cams, good_sil_masks, anchors, images=src_imgs
        )
        n_sil_pts = len(raw_sil)
        if n_sil_pts:
            max_e = max(len(r[1]) for r in raw_sil)
            sil_ea_np = np.zeros((n_sil_pts, max_e), dtype=np.int64)
            sil_eb_np = np.zeros((n_sil_pts, max_e), dtype=np.int64)
            sil_pad_np = np.full((n_sil_pts, max_e), -1e9, dtype=np.float32)
            for j, (_, ea, eb, _, _, _) in enumerate(raw_sil):
                sil_ea_np[j, : len(ea)] = ea
                sil_eb_np[j, : len(eb)] = eb
                sil_pad_np[j, : len(ea)] = 0.0
            sil_cam_t = torch.tensor([r[0] for r in raw_sil], dtype=torch.int64, device=dev)
            sil_vj_t = torch.tensor([r[3] for r in raw_sil], dtype=torch.float32, device=dev)
            sil_dir_t = torch.tensor([r[4] for r in raw_sil], dtype=torch.float32, device=dev)
            sil_tgt_t = torch.tensor([r[5] for r in raw_sil], dtype=torch.float32, device=dev)
            sil_ea_t = torch.as_tensor(sil_ea_np, device=dev)
            sil_eb_t = torch.as_tensor(sil_eb_np, device=dev)
            sil_pad_t = torch.as_tensor(sil_pad_np, device=dev)

    # Temiz optik profil silüeti yakalandığında yan görünümlerde MediaPipe'ın kemeri düzleştiren
    # sırt noktalarının ağırlığını orta düzeyde azalt; abartıyı önlemek için tamamen kapatma.
    is_bridge = torch.as_tensor([int(m_id) in DORSAL_BRIDGE_MP for m_id in emb.mp_idx], device=dev)
    lm_w = torch.ones((len(views), len(emb.mp_idx)), dtype=torch.float32, device=dev)
    if n_sil_pts >= 8:
        for k, y_abs in enumerate(yaws_abs):
            if y_abs >= 20.0:
                lm_w[k, is_bridge] = 0.30

    # Tek yan profilden çekilen silüetin yalnız bir yanak tarafını çekip burnu asimetrik
    # yapmaması için (D_y, D_z) üzerinde hafif simetri düzenleyicisi (D_x serbest kalır).
    Vn0 = V0[idx]
    x_mid = float(np.median(Vn0[:, 0]))
    Vm0 = Vn0.copy()
    Vm0[:, 0] = 2.0 * x_mid - Vm0[:, 0]
    sym_d, sym_nn = cKDTree(Vn0).query(Vm0)
    sym_ok = np.flatnonzero((sym_d < 0.002) & (sym_nn > np.arange(len(idx))))
    sym_a_t = torch.as_tensor(sym_ok, dtype=torch.int64, device=dev)
    sym_b_t = torch.as_tensor(sym_nn[sym_ok], dtype=torch.int64, device=dev)

    def smooth_offset(Dv):
        """Ofseti ağ üzerinde 4 tur Laplacian difüzyondan geçir: dalga, basamak veya çentik oluşmaz."""
        full = torch.zeros_like(V)
        full = full.index_add(0, idx_t, m_t * Dv)
        for _ in range(4):
            full = full - 0.45 * torch.sparse.mm(Lt, full)
        return m_t * full[idx_t]

    def build(Dv):
        D_eff = smooth_offset(Dv)
        return V.index_add(0, idx_t, D_eff * 1e-3), D_eff

    def loss_fn():
        Vn, D_eff = build(D)
        P = emb.points(Vn)
        c = torch.einsum("kij,pj->kpi", Rs, P)
        u = s[:, None] * c[..., 0] + t[:, 0:1]
        v = -s[:, None] * c[..., 1] + t[:, 1:2]
        nrm = emb.normals(Vn)
        nz = torch.einsum("kij,pj->kpi", Rs, nrm)[..., 2]
        w = (0.35 + nz).clamp(0.0, 1.0).detach() * nose[None] * view_w * lm_w
        err = (((torch.stack([u, v], -1) - target) / PX_SCALE) ** 2).sum(-1)
        data = (w * err).sum() / w.sum().clamp_min(1e-6)
        lap = ((torch.sparse.mm(Lt, Vn)[ring_t] - LV0) * 1e3).pow(2).sum(-1).mean()
        reg = D_eff.pow(2).sum(-1).mean() + 0.05 * D.pow(2).sum(-1).mean()
        loss = data + lam_l * lap + lam_d * reg
        if n_sil_pts:
            # Genişlik (X) ön/52 noktayla korunur; yan silüet profil derinliğini (Y, Z) çeker.
            Vn_sil = torch.cat([Vn[:, :1].detach(), Vn[:, 1:]], dim=1)
            c_all = torch.einsum("kij,vj->kvi", Rs, Vn_sil)
            u_all = s[:, None] * c_all[..., 0] + t[:, 0:1]
            v_all = -s[:, None] * c_all[..., 1] + t[:, 1:2]
            ua = u_all[sil_cam_t[:, None], sil_ea_t]
            ub = u_all[sil_cam_t[:, None], sil_eb_t]
            va = v_all[sil_cam_t[:, None], sil_ea_t]
            vb = v_all[sil_cam_t[:, None], sil_eb_t]
            vj = sil_vj_t[:, None]
            # Sadece tarama çizgisini gerçekten kesen kenarları aday yap (sıfır eğim sapması)
            straddle = ((va <= vj) & (vb >= vj)) | ((vb <= vj) & (va >= vj))
            dv = vb - va
            safe_dv = torch.where(dv.abs() > 1e-4, dv, torch.ones_like(dv))
            alpha = ((vj - va) / safe_dv).clamp(0.0, 1.0).detach()
            u_cross = (1.0 - alpha) * ua + alpha * ub
            valid_pad = torch.where(straddle, sil_pad_t, torch.full_like(sil_pad_t, -1e9))
            best = torch.argmax(sil_dir_t[:, None] * u_cross + valid_pad, dim=1, keepdim=True).detach()
            u_sil = u_cross.gather(1, best).squeeze(1)
            sil_err = torch.nn.functional.huber_loss(
                u_sil / PX_SCALE, sil_tgt_t / PX_SCALE, delta=1.0, reduction="mean"
            )
            loss = loss + lam_sil * sil_err
            if len(sym_a_t):
                sym_err = (D_eff[sym_a_t, 1:] - D_eff[sym_b_t, 1:]).pow(2).sum(-1).mean()
                loss = loss + 0.25 * sym_err
        return loss, data

    opt = torch.optim.Adam([D], lr=0.25)
    for _ in range(steps):
        opt.zero_grad()
        l, _ = loss_fn()
        l.backward()
        opt.step()

    with torch.no_grad():
        Vn, D_eff = build(D)
        rep_emb = fitter.emb
        rep_target = torch.as_tensor(np.stack([obs[v]["lm2d"][rep_emb.mp_idx] for v in views]),
                                     dtype=torch.float32, device=dev)
        P_rep = rep_emb.points(Vn)
        c_rep = torch.einsum("kij,pj->kpi", Rs, P_rep)
        uv = torch.stack([s[:, None] * c_rep[..., 0] + t[:, 0:1], -s[:, None] * c_rep[..., 1] + t[:, 1:2]], -1)
        e = (uv - rep_target).norm(dim=-1)
        rep = {v: {"all": float(e[k].mean()), "nose": float(e[k][rep_emb.nose].mean())} for k, v in enumerate(views)}
        move = D_eff.norm(dim=-1) if len(idx) else torch.zeros(1)
    out = replace(result, verts=Vn.cpu().numpy().astype(np.float32), reproj_px=rep)
    out.nose_info = dict(
        n_verts=int(len(idx)),
        n_landmarks=int(nose.sum()),
        n_sil_pts=int(n_sil_pts),
        max_move_mm=float(move.max()),
        mean_move_mm=float(move.mean()),
    )
    return out
