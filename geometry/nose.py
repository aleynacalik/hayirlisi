"""Burun ince ayarı (PLAN 1.3): 1:1 Viterbi yan profil konturu + pürüzsüz 3D difüzyon.

V' = V + m ⊙ S³(D)   (m: kenarda 0'a inen maske ağırlığı, S³: 3 turlu Laplacian difüzyon)
Yan profil fotoğrafı (|yaw| >= 48°) varsa tam çözünürlüklü Lab uzayında dinamik programlama
(Viterbi) ile alın -> burun kökü -> burun sırtı -> burun ucu -> üst dudak hattı çıkarılır;
alın ve üst dudak çapa noktalarına kilitlenerek kamera kayması sıfırlanır ve fotoğraftaki
burun profili (düz, kemerli, kavisli, kalkık veya uzun) 1'e 1 modele aktarılır.
"""
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import torch

from .landmarks import yaw_deg

REPO = Path(__file__).resolve().parents[1]
NOSE_JSON = REPO / "contract" / "nose_regions.json"

LAMBDA_L = 0.46
LAMBDA_D = 0.010
LAMBDA_SIL = 1.35
PX_SCALE = 10.0

# Temiz 1:1 optik profil konturu varken yan görünümlerde silüetle çelişmemesi için
# ağırlığı düşürülen MediaPipe burun sırtı / uç profil noktaları (ön görünümde 1.0 kalırlar).
DORSAL_PROFILE_MP = {
    168, 6, 197, 195, 5, 4, 1, 19, 94,
    122, 351, 196, 419, 3, 248, 51, 281, 45, 275,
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


def nose_mask(V0, anchors=None, r_dorsum=0.022, r_alar=0.013):
    """Şablondan burun maskesi: (idx, m). m kenarda 0, merkezde 1. Dudak ve yanak dışarıda."""
    if anchors is None:
        anchors = _load_anchors()
    A = {k: V0[i] for k, i in anchors.items()}
    d = _dist_seg(V0, A["nasion"], A["pronasale"]) / r_dorsum
    d = np.minimum(d, np.linalg.norm(V0 - A["alar_l"], axis=1) / r_alar)
    d = np.minimum(d, np.linalg.norm(V0 - A["alar_r"], axis=1) / r_alar)
    # Burun ucu ve kolumella serbest kalsın; üst dudak (subnasale - 2 mm altı) sabit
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


def _scanline_extremum(u0, u1, v0, v1, vj, dir_sign):
    """Tarama çizgisini (vj) kesen kenarların dir_sign yönündeki en dış u kesişimini döner."""
    cross = ((v0 <= vj) & (v1 >= vj)) | ((v1 <= vj) & (v0 >= vj))
    ei = np.flatnonzero(cross)
    if not len(ei):
        return None
    dv = v1[ei] - v0[ei]
    safe = np.where(np.abs(dv) > 1e-6, dv, 1.0)
    al = np.where(np.abs(dv) > 1e-6, (vj - v0[ei]) / safe, 0.5)
    al = np.clip(al, 0.0, 1.0)
    u_c = (1.0 - al) * u0[ei] + al * u1[ei]
    return float(u_c[np.argmax(dir_sign * u_c)])


def _viterbi_profile_contour(lab_grid, valid_row, skin_lab, bg_lab, half_w):
    """Lab koridorunda alın->burun->üst dudak fiziksel sınırını dinamik programlama (Viterbi) ile izler.

    lab_grid: (M, K, 3) float32, K = 2*half_w + 1 (k=0 iç taraf, k=K-1 dış arka plan)
    Döner: (u_offset_px (M,), row_grad (M,), row_contrast (M,))
    """
    M, K, _ = lab_grid.shape
    diff_sb = skin_lab[None, :] - bg_lab  # (M, 3)
    contrast = np.linalg.norm(diff_sb, axis=1)  # (M,)
    unit_sb = diff_sb / np.maximum(contrast[:, None], 1e-6)

    # Her aday sınır k için yönlü Lab kenar sıçraması + bölge uyumu
    score = np.full((M, K), -1e3, dtype=np.float64)
    grad_map = np.zeros((M, K), dtype=np.float64)
    for k in range(2, K - 2):
        in_c = 0.5 * (lab_grid[:, k - 1] + lab_grid[:, k])
        out_c = 0.5 * (lab_grid[:, k + 1] + lab_grid[:, k + 2])
        # Yalnız ten -> arka plan yönündeki geçiş pozitif puan alır (parlama/gölge içi kenarları eler)
        dir_grad = np.sum((in_c - out_c) * unit_sb, axis=1)
        # Bölge uyumu: iç piksel tene, dış piksel arka plana yakın olmalı
        d_in_skin = np.linalg.norm(in_c - skin_lab[None, :], axis=1)
        d_in_bg = np.linalg.norm(in_c - bg_lab, axis=1)
        d_out_skin = np.linalg.norm(out_c - skin_lab[None, :], axis=1)
        d_out_bg = np.linalg.norm(out_c - bg_lab, axis=1)
        region = 0.20 * ((d_in_bg - d_in_skin) + (d_out_skin - d_out_bg))
        ok = valid_row & (contrast >= 16.0)
        grad_map[:, k] = np.where(ok, np.maximum(dir_grad, 0.0), 0.0)
        score[:, k] = np.where(ok, dir_grad + region, 0.0)

    # Viterbi ileri geçiş: komşu satırlar arasında yumuşak ofset değişimi (dk^2 cezası)
    dp = np.full((M, K), -1e9, dtype=np.float64)
    back = np.zeros((M, K), dtype=np.int32)
    dp[0, 2 : K - 2] = score[0, 2 : K - 2]
    max_step = 4
    step_pen = 2.0
    for j in range(1, M):
        prev = dp[j - 1]
        for k in range(2, K - 2):
            lo = max(2, k - max_step)
            hi = min(K - 2, k + max_step + 1)
            ks = np.arange(lo, hi)
            cand = prev[lo:hi] - step_pen * ((k - ks) ** 2)
            bi = int(np.argmax(cand))
            dp[j, k] = score[j, k] + cand[bi]
            back[j, k] = lo + bi

    # Geri izleme + alt-piksel parabolik iyileştirme
    k_opt = np.zeros(M, dtype=np.int32)
    k_opt[M - 1] = int(np.argmax(dp[M - 1, 2 : K - 2])) + 2
    for j in range(M - 2, -1, -1):
        k_opt[j] = back[j + 1, k_opt[j + 1]]

    k_sub = k_opt.astype(np.float64)
    row_grad = np.zeros(M, dtype=np.float64)
    for j in range(M):
        kc = k_opt[j]
        row_grad[j] = grad_map[j, kc]
        if 2 < kc < K - 3:
            s_l, s_c, s_r = score[j, kc - 1], score[j, kc], score[j, kc + 1]
            denom = s_l - 2.0 * s_c + s_r
            if denom < -1e-4:
                k_sub[j] = kc + np.clip(0.5 * (s_l - s_r) / denom, -0.5, 0.5)
    # Sınır k ve k+1 ortasında (+0.5 px) yer alır
    return (k_sub + 0.5) - half_w, row_grad, contrast


def _extract_nose_silhouette_targets(V0, faces, idx_nose, cams, images, anchors, max_err_by_cam=None):
    """Tam çözünürlüklü yan fotoğraflardan alın+üst dudak kilitli 1:1 Viterbi burun profili çıkarır.

    Döner: (targets, sil_cams, tip_du_mm, round_w)
      targets: [(cam_idx, edge_a_np, edge_b_np, vj_float, dir_sign, u_target_px), ...]
      tip_du_mm: fotoğraftaki burun ucu çıkıklığı farkı (mm; - = kısa/basık, + = uzun/sivri)
      round_w: 0..1 (0 = sivri/normal uç, 1 = yuvarlak/küt/basık uç)
    """
    if not images:
        return [], set(), 0.0, 0.0
    targets = []
    sil_cams = set()
    tip_du_samples = []
    round_samples = []

    edges = _mesh_edges(faces)
    in_nose = np.zeros(len(V0), dtype=bool)
    in_nose[idx_nose] = True
    is_nose_edge = in_nose[edges[:, 0]] | in_nose[edges[:, 1]]
    E_nose = edges[is_nose_edge]
    E_other = edges[~is_nose_edge]

    for k, cam in enumerate(cams):
        view = cam["view"]
        rgb = images.get(view)
        if rgb is None:
            continue
        if max_err_by_cam is not None and max_err_by_cam[k] > 12.5:
            continue
        R, s, t = np.asarray(cam["R"], dtype=np.float64), float(cam["s"]), np.asarray(cam["t"], dtype=np.float64)
        yaw = yaw_deg(R)
        # 56° altında alın/üst dudak silüetinde karşı kaş ve yanak öne çıkarak sahte kayma üretir
        if abs(yaw) < 56.0:
            continue
        dir_sign = 1.0 if yaw > 0 else -1.0
        H, W = rgb.shape[:2]

        c_all = V0 @ R.T
        u_all = s * c_all[:, 0] + t[0]
        v_all = -s * c_all[:, 1] + t[1]

        v_nas = float(v_all[anchors["nasion"]])
        v_tip = float(v_all[anchors["pronasale"]])
        v_sub = float(v_all[anchors["subnasale"]])
        h_nose = v_tip - v_nas
        if h_nose < 14.0:
            continue

        # Alın/glabella (%32 üst) -> burun kökü -> sırt -> uç -> üst dudak (subnasale altı)
        v_start = v_nas - 0.32 * h_nose
        v_end = v_sub + 0.16 * h_nose
        M = 60
        v_rows = np.linspace(v_start, v_end, M)

        va0, va1 = v_all[edges[:, 0]], v_all[edges[:, 1]]
        ua0, ua1 = u_all[edges[:, 0]], u_all[edges[:, 1]]
        vn0, vn1 = v_all[E_nose[:, 0]], v_all[E_nose[:, 1]]
        un0, un1 = u_all[E_nose[:, 0]], u_all[E_nose[:, 1]]
        vo0, vo1 = v_all[E_other[:, 0]], v_all[E_other[:, 1]]
        uo0, uo1 = u_all[E_other[:, 0]], u_all[E_other[:, 1]]

        half_w = int(np.clip(round(0.014 * s), 14, 42))
        K = 2 * half_w + 1
        offs = np.arange(-half_w, half_w + 1, dtype=np.float64)

        lab_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_grid = np.zeros((M, K, 3), dtype=np.float32)
        u_mesh = np.full(M, np.nan, dtype=np.float64)
        u_nose_arr = np.full(M, np.nan, dtype=np.float64)
        u_oth_arr = np.full(M, np.nan, dtype=np.float64)
        valid_row = np.zeros(M, dtype=bool)

        for j, vj in enumerate(v_rows):
            vi = int(round(vj))
            if vi < 2 or vi >= H - 2:
                continue
            um = _scanline_extremum(ua0, ua1, va0, va1, vj, dir_sign)
            if um is None:
                continue
            un = _scanline_extremum(un0, un1, vn0, vn1, vj, dir_sign)
            uo = _scanline_extremum(uo0, uo1, vo0, vo1, vj, dir_sign)
            u_mesh[j] = um
            if un is not None:
                u_nose_arr[j] = un
            if uo is not None:
                u_oth_arr[j] = uo
            us = um + dir_sign * offs
            ui = np.rint(us).astype(np.int32)
            if ui.min() < 2 or ui.max() >= W - 2:
                continue
            lab_grid[j] = lab_img[vi - 1 : vi + 2, ui].mean(axis=0)
            valid_row[j] = True

        # Temiz burun silüeti satırları: burun profili karşı yanağın/kaşın belirgin önünde
        cheek_margin = max(2.2, 0.0018 * s)
        is_nose_row = (
            valid_row
            & (v_rows >= v_nas + 0.05 * h_nose)
            & (v_rows <= v_sub - 0.05 * max(v_sub - v_tip, 4.0))
            & np.isfinite(u_nose_arr)
            & (~np.isfinite(u_oth_arr) | (dir_sign * (u_nose_arr - u_oth_arr) >= cheek_margin))
        )
        if is_nose_row.sum() < 12:
            continue

        # Sağlam ten rengi (tüm burun içi medyanı) ve satır bazlı dış arka plan rengi
        skin_samples = lab_grid[is_nose_row, :5].reshape(-1, 3)
        skin_lab = np.median(skin_samples, axis=0).astype(np.float32)
        bg_lab = np.median(lab_grid[:, -5:], axis=1).astype(np.float32)

        offset_px, row_grad, row_contrast = _viterbi_profile_contour(
            lab_grid, valid_row, skin_lab, bg_lab, half_w
        )

        # Kontur kalite kontrolü: burun boyunca gerçekten keskin ten-arka plan sınırı olmalı
        nose_grads = row_grad[is_nose_row]
        nose_offs = offset_px[is_nose_row]
        if float(np.median(nose_grads)) < 12.0:
            continue
        if float(np.mean(np.abs(nose_offs) >= half_w - 2.5)) > 0.25:
            continue

        # ALIN (nasion üstü) ve ÜST DUDAK (subnasale altı) çapa noktalarına rijit hizalama:
        # Kamera kaymasını (tx) ve küçük açı/perspektif eğimini tamamen sıfırlar;
        # burun kökü derinliği, kemer/kavis ve uç çıkıklığı %100 korunur!
        good_edge = valid_row & (row_contrast >= 16.0) & (row_grad >= 8.0) & (np.abs(offset_px) < half_w - 2.5)
        upper_anc = good_edge & (v_rows <= v_nas - 0.05 * h_nose)
        lower_anc = good_edge & (v_rows >= v_sub + 0.02 * h_nose)

        if upper_anc.sum() >= 3 and lower_anc.sum() >= 3:
            v_u = float(np.median(v_rows[upper_anc]))
            o_u = float(np.median(offset_px[upper_anc]))
            v_l = float(np.median(v_rows[lower_anc]))
            o_l = float(np.median(offset_px[lower_anc]))
            slope = float(np.clip((o_l - o_u) / max(v_l - v_u, 1e-6), -0.09, 0.09))
            shift_line = o_u + slope * (v_rows - v_u)
        elif (upper_anc | lower_anc).sum() >= 3:
            shift_line = np.full(M, float(np.median(offset_px[upper_anc | lower_anc])), dtype=np.float64)
        else:
            # Çapa yoksa burun profilini körlemesine kaydırma
            continue

        # 56°–68° ara yan açılarda alın/üst dudak kenarına karşı kaş/yanak karışabileceği için
        # shift_line'ı ±2.0 mm ile sınırla (sahte +5 mm uç uzamasını tamamen engeller!).
        if abs(yaw) < 68.0:
            max_sh = max(2.5, 0.0020 * s)
            shift_line = np.clip(shift_line, -max_sh, max_sh)

        du_raw = offset_px - shift_line

        # Önce burun ucu çıkıklık farkını ve fotoğrafın kendi kütlük/yuvarlaklık oranını ölç
        use_rows = np.flatnonzero(
            is_nose_row
            & (v_rows <= v_tip + 0.14 * max(v_sub - v_tip, 4.0))
            & (row_contrast >= 16.0)
            & (row_grad >= 8.0)
        )
        if len(use_rows) < 9:
            continue

        tip_meas = use_rows[v_rows[use_rows] >= v_tip - 0.18 * h_nose]
        cur_tip_du = float(np.median(du_raw[tip_meas])) * 1000.0 / max(s, 1e-6) if len(tip_meas) else 0.0
        tip_du_samples.append(cur_tip_du)

        r_curv = 0.0
        tip_win = (
            valid_row
            & (v_rows >= v_tip - 0.40 * h_nose)
            & (v_rows <= v_sub)
            & np.isfinite(u_mesh)
        )
        if tip_win.sum() >= 6:
            tw_v = v_rows[tip_win]
            u_p_curve = dir_sign * (u_mesh[tip_win] + dir_sign * gaussian_filter1d(du_raw, sigma=1.2, mode="nearest")[tip_win])
            u_m_curve = dir_sign * u_mesh[tip_win]
            jp = int(np.argmax(u_p_curve))
            jm = int(np.argmax(u_m_curve))
            vp, vm = float(tw_v[jp]), float(tw_v[jm])
            d_up, d_dn = 0.0045 * s, 0.0035 * s
            if vp - d_up >= tw_v[0] and vp + d_dn <= tw_v[-1] and vm - d_up >= tw_v[0] and vm + d_dn <= tw_v[-1]:
                sp_drop = 0.5 * ((u_p_curve[jp] - float(np.interp(vp - d_up, tw_v, u_p_curve)))
                                 + (u_p_curve[jp] - float(np.interp(vp + d_dn, tw_v, u_p_curve))))
                sm_drop = 0.5 * ((u_m_curve[jm] - float(np.interp(vm - d_up, tw_v, u_m_curve)))
                                 + (u_m_curve[jm] - float(np.interp(vm + d_dn, tw_v, u_m_curve))))
                if sm_drop > 1.5:
                    blunt_ratio = sp_drop / sm_drop
                    r_curv = float(np.clip((0.88 - blunt_ratio) / 0.32, 0.0, 1.0))
        r_du = float(np.clip((-cur_tip_du - 0.20) / 2.0, 0.0, 1.0))
        cur_round = max(r_curv, r_du)
        round_samples.append(cur_round)

        # Burun sırtı birebir korunur (sigma=2.2, *0.66).
        # Uç tepesinde: sigma=1.75; uç yuvarlak/küt ölçüldüyse (cur_round > 0) dışa sivriltme baskılanır,
        # içeri basılma tam açılır (*0.98); sivri burunlarda (cur_round = 0) 0.80 aynen korunur.
        du_bridge = gaussian_filter1d(du_raw, sigma=2.2, mode="nearest") * 0.66
        du_tip_g = gaussian_filter1d(du_raw, sigma=1.75, mode="nearest")
        pos_scale = 1.05 * (1.0 - 0.55 * cur_round)
        du_tip = np.where(du_tip_g < 0.0, du_tip_g * 0.98, du_tip_g * pos_scale)
        w_tip = np.clip((v_rows - (v_tip - 0.20 * h_nose)) / max(0.20 * h_nose, 1e-6), 0.0, 1.0)
        w_tip = w_tip * w_tip * (3.0 - 2.0 * w_tip)
        du_smooth = (1.0 - w_tip) * du_bridge + w_tip * du_tip
        max_du = max(7.5, 0.0075 * s)
        du_clean = np.clip(du_smooth, -max_du, max_du)

        sil_cams.add(k)
        for j in use_rows:
            vj = float(v_rows[j])
            u_tgt = float(u_nose_arr[j] + dir_sign * du_clean[j])
            near_n = (np.minimum(vn0, vn1) <= vj + 1.8) & (np.maximum(vn0, vn1) >= vj - 1.8)
            e_sub = E_nose[np.flatnonzero(near_n)]
            if len(e_sub) >= 2:
                targets.append((k, e_sub[:, 0], e_sub[:, 1], vj, dir_sign, u_tgt))

    tip_du_mm = float(np.mean(tip_du_samples)) if tip_du_samples else 0.0
    round_w = float(np.mean(round_samples)) if round_samples else 0.0
    return targets, sil_cams, tip_du_mm, round_w


def refine_nose(fitter, result, obs, steps=260, lam_l=LAMBDA_L, lam_d=LAMBDA_D,
                sil_masks=None, lam_sil=LAMBDA_SIL, images=None):
    """FitResult'taki verts'ün burnunu ince ayarlar (kameralar sabit). Yeni FitResult döndürür.

    obs: {view: dict(lm2d (478,2), ...)}  (fit_observations'a verilenle aynı)
    sil_masks: geriye uyumluluk için tutulur; 1:1 Viterbi profil doğrudan tam çözünürlüklü images'dan çıkarılır.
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

    # Başlangıç burun izdüşüm hatası: kamerası bozuk hizalanmış ek açıları koruma altına al
    with torch.no_grad():
        P0_chk = emb.points(V)
        c0_chk = torch.einsum("kij,pj->kpi", Rs, P0_chk)
        uv0_chk = torch.stack([s[:, None] * c0_chk[..., 0] + t[:, 0:1], -s[:, None] * c0_chk[..., 1] + t[:, 1:2]], -1)
        init_nose_err = (uv0_chk - target).norm(dim=-1)[:, nose].mean(dim=1).cpu().numpy()

    yaws_abs = [abs(yaw_deg(c["R"])) for c in result.cams]

    # Tam çözünürlüklü yan fotoğraflardan 1:1 Viterbi profil konturu çıkar
    sil_cam_t = sil_dir_t = sil_tgt_t = sil_vj_t = sil_ea_t = sil_eb_t = sil_pad_t = None
    sil_cams = set()
    n_sil_pts = 0
    tip_du_mm = 0.0
    round_w = 0.0
    src_imgs = images if images is not None else getattr(result, "images", None)
    if src_imgs and lam_sil > 0:
        raw_sil, sil_cams, tip_du_mm, round_w = _extract_nose_silhouette_targets(
            V0, fitter.flame.faces, idx, result.cams, src_imgs, anchors, max_err_by_cam=init_nose_err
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

    # 1:1 optik profil konturu varsa yan görünümlerdeki MediaPipe sırt/uç noktaları silüetle savaşmasın;
    # yoksa (yalnız ön + 45°) konservatif pürüzsüzleştirmeyle S-eğrisi/bozulma yapmasın.
    eff_lam_l = lam_l if n_sil_pts >= 10 else max(lam_l, 0.55)
    eff_lam_d = lam_d if n_sil_pts >= 10 else max(lam_d, 0.012)
    view_w_np = np.array(
        [
            (0.20 if init_nose_err[k] > 8.5 else (1.5 if y >= 20.0 else 1.2))
            for k, y in enumerate(yaws_abs)
        ],
        dtype=np.float32,
    )
    view_w = torch.as_tensor(view_w_np, device=dev)[:, None]

    is_profile_lm = torch.as_tensor([int(m_id) in DORSAL_PROFILE_MP for m_id in emb.mp_idx], device=dev)
    lm_w = torch.ones((len(views), len(emb.mp_idx)), dtype=torch.float32, device=dev)
    if n_sil_pts >= 10:
        for k, y_abs in enumerate(yaws_abs):
            if y_abs >= 20.0:
                lm_w[k, is_profile_lm] = 0.22

    # Tek yan profilden çekilen konturun burnu asimetrik yapmaması için (D_y, D_z) simetrisi (D_x serbest)
    Vn0 = V0[idx]
    x_mid = float(np.median(Vn0[:, 0]))
    Vm0 = Vn0.copy()
    Vm0[:, 0] = 2.0 * x_mid - Vm0[:, 0]
    sym_d, sym_nn = cKDTree(Vn0).query(Vm0)
    sym_ok = np.flatnonzero((sym_d < 0.002) & (sym_nn > np.arange(len(idx))))
    sym_a_t = torch.as_tensor(sym_ok, dtype=torch.int64, device=dev)
    sym_b_t = torch.as_tensor(sym_nn[sym_ok], dtype=torch.int64, device=dev)

    # Fotoğraftaki burun ucu şablondan daha yuvarlak/küt/basık ölçüldüyse (round_w > 0):
    # 1) Yalnız burun ucu kubbesinde FLAME'in sivri uç eğrilik hafızasını (LV0) %82'ye kadar gevşet,
    # 2) Uç tepesini sivri tutmaya çalışan MediaPipe yan uç noktalarını yumuşat,
    # 3) Sivri/normal burunlarda round_w = 0 olduğu için sivri buruna SIFIR etki eder!
    if n_sil_pts < 9:
        round_w = 0.0
    if round_w > 0.0:
        ring_idx_np = np.where(ring)[0]
        p_tip_3d = V0[anchors["pronasale"]]
        d_tip_3d = np.linalg.norm(V0[ring_idx_np] - p_tip_3d[None, :], axis=1)
        tip_zone = np.exp(-0.5 * (d_tip_3d / 0.011) ** 2).astype(np.float32)
        curv_scale = torch.as_tensor(1.0 - 0.82 * round_w * tip_zone, device=dev)[:, None]
        LV0_target = LV0 * curv_scale
        # Yuvarlak/basık uçta ön+yan uç noktaları sivri şablona çekmesin; uç hafifçe yuvarlansın
        tip_mp_only = torch.as_tensor([int(m_id) in {4, 1, 45, 275} for m_id in emb.mp_idx], device=dev)
        for k, y_abs in enumerate(yaws_abs):
            if y_abs >= 20.0:
                lm_w[k, tip_mp_only] = float(max(0.06, 0.22 * (1.0 - 0.75 * round_w)))
    else:
        LV0_target = LV0

    def smooth_offset(Dv):
        """Ofseti ağ üzerinde 5 tur Laplacian difüzyondan geçir: boyutu koruyup keskin hatları organik yumuşatır."""
        full = torch.zeros_like(V)
        full = full.index_add(0, idx_t, m_t * Dv)
        for _ in range(5):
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
        lap = ((torch.sparse.mm(Lt, Vn)[ring_t] - LV0_target) * 1e3).pow(2).sum(-1).mean()
        reg = D_eff.pow(2).sum(-1).mean() + 0.03 * D.pow(2).sum(-1).mean()
        loss = data + eff_lam_l * lap + eff_lam_d * reg
        if n_sil_pts:
            # Genişlik (X) ön görünümle korunur; 1:1 yan profil derinlik ve eğimi (Y, Z) tam kopyalar.
            Vn_sil = torch.cat([Vn[:, :1].detach(), Vn[:, 1:]], dim=1)
            c_all = torch.einsum("kij,vj->kvi", Rs, Vn_sil)
            u_all = s[:, None] * c_all[..., 0] + t[:, 0:1]
            v_all = -s[:, None] * c_all[..., 1] + t[:, 1:2]
            ua = u_all[sil_cam_t[:, None], sil_ea_t]
            ub = u_all[sil_cam_t[:, None], sil_eb_t]
            va = v_all[sil_cam_t[:, None], sil_ea_t]
            vb = v_all[sil_cam_t[:, None], sil_eb_t]
            vj = sil_vj_t[:, None]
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
                loss = loss + 0.35 * sym_err
        return loss, data

    opt = torch.optim.Adam([D], lr=0.28)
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
        tip_du_mm=round(float(tip_du_mm), 2),
        round_w=round(float(round_w), 2),
        max_move_mm=float(move.max()),
        mean_move_mm=float(move.mean()),
    )
    return out
