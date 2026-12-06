"""
contract/make_nose_regions.py  –  FLAME şablonu üzerinde burun aracı ağırlıkları.

FLAME şablon mesh'i (5023 köşe, üçgen topolojisi) üzerinde Bounded Biharmonic Weights
(BBW — kotanjant Laplacian ince-levha enerjisi, [0, 1] sınırlı, C1 pürüzsüz) hesaplar;
contract/nose_regions.json'ı günceller.

Neden BBW?
- Önceki Öklid küresi + sert z_min/y_min kesimi üst burun köprüsünde (w: 0.997 -> 0) ve
  üst dudakta (w: 0.93 -> 0) basamak/kırılma oluşturuyordu.
- Küçük yarıçaplı tip_projection/tip_rotation, burun sırtı ve kolumellayı geride bırakıp
  uçta yapay çıkıntı yapıyordu.
- Genişlik araçları orta hatta w=1 verdiği için orta hat yana kayıyor / katlanıyordu.
- BBW ile her araç, anatomik sınırlarda (nasion, göz pınarı, yanak oluğu, üst dudak)
  sıfır eğimle 0'a iner; bağlı dokular (burun sırtı, kanatlar, kolumella) kaydırıcıyla
  birlikte doğal akış halinde hareket eder. Genişlik araçlarında orta hat w=0 sabitlenir.

Kullanım:
    python contract/make_nose_regions.py assets/flame/flame.npz
"""

import json
import pathlib
import sys

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

REPO = pathlib.Path(__file__).parent.parent
JSON_PATH = REPO / "contract" / "nose_regions.json"


# ── Mesh operatörleri (kotanjant Laplacian + BBW) ────────────────────────────

def build_biharmonic_operators(verts: np.ndarray, faces: np.ndarray):
    """Simetrik PSD kotanjant Laplacian L ve normalize biharmonic enerji Q = L^T M^-1 L."""
    n = len(verts)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0, v1, v2 = verts[i0], verts[i1], verts[i2]

    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    area = 0.5 * dbl_area

    cot0 = np.clip(np.einsum("ij,ij->i", v1 - v0, v2 - v0) / (dbl_area + 1e-12), 0.0, 1e3)
    cot1 = np.clip(np.einsum("ij,ij->i", v2 - v1, v0 - v1) / (dbl_area + 1e-12), 0.0, 1e3)
    cot2 = np.clip(np.einsum("ij,ij->i", v0 - v2, v1 - v2) / (dbl_area + 1e-12), 0.0, 1e3)

    # Geniş açılı üçgenlerde kararlılık için küçük uniform taban
    w_floor = 0.05
    w01 = 0.5 * cot2 + w_floor
    w12 = 0.5 * cot0 + w_floor
    w20 = 0.5 * cot1 + w_floor

    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    vals = np.concatenate([w01, w01, w12, w12, w20, w20])

    W = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sp.diags(deg) - W

    M_diag = np.zeros(n, dtype=np.float64)
    np.add.at(M_diag, i0, area / 3.0)
    np.add.at(M_diag, i1, area / 3.0)
    np.add.at(M_diag, i2, area / 3.0)
    M_diag = np.maximum(M_diag, 1e-12)
    M_inv = sp.diags(1.0 / M_diag)

    Q = (L.T @ M_inv @ L).tocsr()
    Q = Q / float(Q.diagonal().mean())
    L_norm = L / float(L.diagonal().mean())
    return Q, L_norm


def compute_mirror_map(verts: np.ndarray) -> np.ndarray:
    """Her köşe için X=0 aynasındaki en yakın FLAME köşesi (check_mm.py ile aynı metrik)."""
    n = len(verts)
    mirror = np.arange(n, dtype=np.int64)
    m = verts * np.array([-1.0, 1.0, 1.0])
    for c in range(0, n, 256):
        d2 = ((m[c:c + 256, None, :] - verts[None, :, :]) ** 2).sum(-1)
        mirror[c:c + 256] = d2.argmin(1)
    return mirror


def solve_bbw(Q, L_norm, handle_mask: np.ndarray, zero_mask: np.ndarray, alpha_harm: float = 0.01) -> np.ndarray:
    """
    Bounded Biharmonic Weights:
      min 0.5 * w^T (Q + alpha_harm * L_norm) w
      kısıtlar: w[handle] = 1, w[zero] = 0, 0 <= w[free] <= 1
    """
    n = Q.shape[0]
    handle_mask = np.asarray(handle_mask, dtype=bool)
    zero_mask = np.asarray(zero_mask, dtype=bool) & (~handle_mask)
    free_mask = (~handle_mask) & (~zero_mask)

    A = (Q + alpha_harm * L_norm).tocsr()
    w = np.zeros(n, dtype=np.float64)
    w[handle_mask] = 1.0

    free_idx = np.flatnonzero(free_mask)
    if len(free_idx) == 0:
        return w

    fixed_idx = np.flatnonzero(~free_mask)
    A_ff = A[free_idx][:, free_idx].tocsr()
    b = A[free_idx][:, fixed_idx] @ w[fixed_idx]
    w0 = np.clip(sp.linalg.spsolve(A_ff, -b), 0.0, 1.0)

    def fun_and_grad(x):
        Ax = A_ff @ x
        return 0.5 * float(x @ Ax) + float(x @ b), Ax + b

    res = minimize(
        fun_and_grad,
        w0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * len(free_idx),
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 800},
    )
    w[free_idx] = np.clip(res.x, 0.0, 1.0)
    return w


def finalize_weights(w: np.ndarray, mirror: np.ndarray, midline: np.ndarray | None = None,
                     zero_midline: bool = False, min_w: float = 1e-3):
    """X-simetrisini zorla, gürültüyü temizle, maks=1 normalize et, azalan sırada (idx, w) dön."""
    w = 0.5 * (w + w[mirror])
    if zero_midline and midline is not None:
        w[midline] = 0.0
    w[w < min_w] = 0.0
    wmax = float(w.max())
    if wmax > 0:
        w = w / wmax
    idx = np.flatnonzero(w > 0)
    order = np.argsort(-w[idx])
    idx = idx[order].astype(int)
    vals = np.round(w[idx], 4)
    # Yuvarlama sonrası en büyük ağırlığın kesin 1.0 olmasını garanti et
    if len(vals) > 0 and vals[0] > 0:
        vals = np.minimum(1.0, vals)
        vals[vals == vals.max()] = 1.0
    return idx.tolist(), vals.tolist()


def _nearest_on_mask(pts_mm: np.ndarray, target_mm: np.ndarray, mask: np.ndarray, k: int = 1) -> np.ndarray:
    cand = np.flatnonzero(mask)
    d = np.linalg.norm(pts_mm[cand] - target_mm[None, :], axis=1)
    return cand[np.argsort(d)[:k]]


# ── Ana fonksiyon ────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        sys.exit("Kullanım: python contract/make_nose_regions.py assets/flame/flame.npz")

    npz = np.load(sys.argv[1])
    verts = npz["v_template"].astype(np.float64)   # (5023, 3) metre
    faces = npz["f"].astype(np.int64)              # (9976, 3)
    print(f"FLAME şablonu yüklendi: {verts.shape[0]} köşe, {faces.shape[0]} üçgen")

    with open(JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)

    Q, L_norm = build_biharmonic_operators(verts, faces)
    mirror = compute_mirror_map(verts)
    midline = mirror == np.arange(len(verts))

    # Simetrileştirilmiş koordinatlar (mm) — maske sınırları tam simetrik olsun
    Vs = 0.5 * (verts + verts[mirror] * np.array([-1.0, 1.0, 1.0]))
    Vs_mm = Vs * 1000.0
    x_abs = np.abs(Vs_mm[:, 0])
    y = Vs_mm[:, 1]
    z = Vs_mm[:, 2]

    anc_idx = {k: int(v) for k, v in data["anchors"].items()}
    anc = {k: Vs_mm[i] for k, i in anc_idx.items()}

    # Göz pınarları ve orbita kenarı (koruma bölgesi — göz hiç kaymasın)
    d_eye = np.sqrt((x_abs - 20.5) ** 2 + (y - 20.0) ** 2 + (z - 35.5) ** 2)
    near_eye = d_eye < 11.0
    back = z < 34.0
    lip = y < -26.5

    def nose_half_width(y_mm, extra=0.0):
        """Yukarıdan aşağıya genişleyen doğal burun-yanak oluğu (nasofacial groove) sınırı."""
        t = np.clip((26.0 - y_mm) / 42.0, 0.0, 1.0)
        return 12.0 + 12.0 * t + extra

    # Anatomik orta hat ve bölge referans köşeleri (çapa interpolasyonlarıyla)
    mid_front = midline & (z > 45.0)
    # 1-halka komşuluk (genişlik araçlarında orta hat komşusu 1.0 olup basamak yapmasın)
    adj_tmp = [set() for _ in range(len(verts))]
    for a, b, c in faces:
        adj_tmp[a].update((b, c))
        adj_tmp[b].update((a, c))
        adj_tmp[c].update((a, b))
    mid_ring1 = midline.copy()
    for i in np.flatnonzero(midline):
        for j in adj_tmp[i]:
            mid_ring1[j] = True

    # Burun sırtı kemeri: üst kemik + orta kıkırdak kemer hattı (rhinion'dan üst kemik sırtına kadar: y=+5.6..+16.5 mm)
    dorsum_mid = mid_front & (y <= anc["rhinion"][1] + 11.0) & (y >= anc["rhinion"][1] - 0.5)
    # Burun ucu kubbesi (lobule): tek köşe konisi yerine yuvarlak burun ucu kıkırdak kubbesi
    tip_dome = (z > 72.8) & (y >= anc["pronasale"][1] - 3.5) & (y <= anc["pronasale"][1] + 1.5) & (x_abs < 4.8)
    # Gerçek supratip kırılımı: burun ucunun hemen üstü (3526, y ≈ -6.3 mm)
    supratip_pt = _nearest_on_mask(Vs_mm, 0.25 * anc["rhinion"] + 0.75 * anc["pronasale"], mid_front, k=1)
    # Gerçek kolumella orta şeridi (burun delikleri arasındaki dar orta sütun)
    columella_pts = _nearest_on_mask(Vs_mm, 0.45 * anc["pronasale"] + 0.55 * anc["subnasale"], mid_front, k=2)
    # Burun kökü (radix): nasion + hemen üst/alt geçişi
    radix_mid = mid_front & (y >= anc["nasion"][1] - 3.5) & (y <= anc["nasion"][1] + 3.2)

    def make_handle(indices, bilateral_mirror=False, exclude_midline=False):
        h = np.zeros(len(verts), dtype=bool)
        h[indices] = True
        if bilateral_mirror:
            h |= h[mirror]
        if exclude_midline:
            h &= ~midline
        return h

    # ── 12 araç için Bounded Biharmonic ağırlık tanımları ────────────────────

    computed = {}

    # 1. dorsum: burun sırtı çizgisine hizalı pürüzsüz elipsoid çan eğrisi (merkez y=+11.2 mm,
    # hem orta kemer hem yüksek kemik kemer + yan duvarları çökme/iz yapmadan sırt yüzeyine dik törpüler)
    p_nas = Vs_mm[anc_idx["nasion"]]
    p_tip = Vs_mm[anc_idx["pronasale"]]
    t_hat = (p_tip - p_nas) / np.linalg.norm(p_tip - p_nas)
    n_hat = np.array([0.0, -t_hat[2], t_hat[1]])
    if n_hat[2] < 0:
        n_hat = -n_hat
    hump_lo = _nearest_on_mask(Vs_mm, 0.20 * anc["nasion"] + 0.80 * anc["rhinion"], mid_front, k=1)[0]
    hump_hi = _nearest_on_mask(Vs_mm, 0.35 * anc["nasion"] + 0.65 * anc["rhinion"], mid_front, k=1)[0]
    c_hump = 0.5 * (Vs_mm[hump_lo] + Vs_mm[hump_hi])
    rel_h = Vs_mm - c_hump[None, :]
    du_h = rel_h @ t_hat
    dn_h = rel_h @ n_hat
    u_norm = np.where(du_h < 0.0, du_h / 23.0, du_h / 24.0)
    d_in = np.minimum(dn_h, 0.0) / 30.0
    r_hump = np.sqrt(u_norm ** 2 + (x_abs / 17.5) ** 2 + d_in ** 2)
    t_hump = np.clip(1.0 - r_hump, 0.0, 1.0)
    eye_fade = np.clip((d_eye - 10.5) / 5.5, 0.0, 1.0)
    eye_fade = eye_fade * eye_fade * (3.0 - 2.0 * eye_fade)
    w_dorsum = (t_hump * t_hump * (3.0 - 2.0 * t_hump)) * eye_fade * (z > 39.0)
    computed["dorsum"] = finalize_weights(w_dorsum, mirror)

    # 2. tip_projection: yuvarlak burun ucu kubbesi birlikte ileri/geri gider; üst kemik sırt sabit, alt sırt ve kolumella akıcı
    computed["tip_projection"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(np.flatnonzero(tip_dome), bilateral_mirror=True),
            zero_mask=~((~back) & (~near_eye) & (y < 18.0) & (y > -25.5) & (x_abs < nose_half_width(y, 2.5)) & (z > 42.0)),
            alpha_harm=0.008,
        ),
        mirror,
    )

    # 3. tip_rotation: uç kalkıklığı; pivot alar_l (uç arkasında, aynı yükseklik -> kemik sırtı çökertmeden saf kalkıklık/düşüklük)
    # Üst kemik sırt tamamen sabit kalır; alt sırt pürüzsüz sıfıra erir, kıkırdak uç kubbesi + kolumella döner.
    computed["tip_rotation"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(np.flatnonzero(tip_dome), bilateral_mirror=True),
            zero_mask=~((~back) & (~near_eye) & (y < 11.5) & (y > -26.0) & (x_abs < nose_half_width(y, 2.0)) & (z > 43.0)),
            alpha_harm=0.008,
        ),
        mirror,
    )

    # 4. tip_width: orta hat 0 sabit, orta hat 1-halka komşusu yumuşak geçiş, gerçek burun ucu yan kubbeleri (domes) 1.0
    tw_mask = (~mid_ring1) & (x_abs >= 5.5) & (x_abs <= 8.5) & (y >= -13.5) & (y <= -7.2) & (z >= 70.0)
    tw_handles = np.flatnonzero(tw_mask)
    computed["tip_width"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(tw_handles, bilateral_mirror=True, exclude_midline=True),
            zero_mask=~((~back) & (~near_eye) & (~midline) & (y < 5.0) & (y > -21.5) & (x_abs < 20.0) & (z > 51.0)),
            alpha_harm=0.015,
        ),
        mirror, midline, zero_midline=True,
    )

    # 5. alar_base: orta hat 0 sabit, kanat tabanı (alar_l/r + alt kanat kökü) 1.0, üst dudak ve orta sırt korunur
    d_ab = np.sqrt((x_abs - 17.0) ** 2 + (y + 15.5) ** 2 + (z - 52.0) ** 2)
    ab_handles = np.concatenate([[anc_idx["alar_l"], anc_idx["alar_r"]], np.argsort(d_ab)[:2]])
    computed["alar_base"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(ab_handles, bilateral_mirror=True, exclude_midline=True),
            zero_mask=~((~back) & (~near_eye) & (~midline) & (~lip) & (y < 4.0) & (y > -26.5) & (x_abs < 28.5) & (z > 38.0)),
            alpha_harm=0.014,
        ),
        mirror, midline, zero_midline=True,
    )

    # 6. dorsum_width: orta hat 0 sabit, 1-halka geçişli burun sırtı estetik yan çizgileri (osteotomi hattı) 1.0
    dw_mask = (~mid_ring1) & (x_abs >= 5.8) & (x_abs <= 8.5) & (y >= -1.0) & (y <= 15.5) & (z >= 56.5)
    dw_handles = np.flatnonzero(dw_mask)
    computed["dorsum_width"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(dw_handles, bilateral_mirror=True, exclude_midline=True),
            zero_mask=~((~back) & (~near_eye) & (~midline) & (y < 25.5) & (y > -12.0) & (x_abs < 22.0) & (z > 39.0)),
            alpha_harm=0.015,
        ),
        mirror, midline, zero_midline=True,
    )

    # 7. radix: nasion + yakın kök bölgesi, gözler korunarak kaş arası ve üst burun sırtına yumuşak geçiş
    computed["radix"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(np.flatnonzero(radix_mid)),
            zero_mask=~((~back) & (~near_eye) & (y < 44.0) & (y > 4.0) & (x_abs < 16.5) & (z > 37.0)),
            alpha_harm=0.012,
        ),
        mirror,
    )

    # 8. length: doğal burun sırtı ekseni boyunca ([0, -0.8944, 0.4472]) uzatma/kısaltma -> sahte kemer veya çökme olmaz
    computed["length"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(np.flatnonzero(tip_dome), bilateral_mirror=True),
            zero_mask=~((~back) & (~near_eye) & (y < 27.5) & (y > -26.0) & (x_abs < nose_half_width(y, 2.5)) & (z > 40.0)),
            alpha_harm=0.010,
        ),
        mirror,
    )

    # 9. columella: yalnız burun delikleri arasındaki orta kolumella sütunu (x < 10 mm); kanat kenarları ve uç sabit kalır
    computed["columella"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(columella_pts),
            zero_mask=~((~back) & (~near_eye) & (~lip) & (y < -11.0) & (y > -26.5) & (x_abs < 10.0) & (z > 52.0)),
            alpha_harm=0.015,
        ),
        mirror,
    )

    # 10. alar_flare: orta hat 0 sabit, kanat dış yan bombesi (alar_base'ten daha üst ve önde) 1.0
    d_af = np.sqrt((x_abs - 14.8) ** 2 + (y + 12.2) ** 2 + (z - 60.0) ** 2)
    computed["alar_flare"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(np.argsort(d_af)[:4], bilateral_mirror=True, exclude_midline=True),
            zero_mask=~((~back) & (~near_eye) & (~midline) & (y < 3.0) & (y > -21.5) & (x_abs < 24.5) & (z > 45.0)),
            alpha_harm=0.015,
        ),
        mirror, midline, zero_midline=True,
    )

    # 11. deviation: burun piramidi sırt şeridi birlikte yana kayar (sırt bükülmez), nasion ve üst dudak sabit
    dev_strip = (z > 61.5) & (y <= anc["rhinion"][1] + 1.0) & (y >= anc["pronasale"][1] - 1.0) & (x_abs < 4.5)
    computed["deviation"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(np.flatnonzero(dev_strip), bilateral_mirror=True),
            zero_mask=~((~back) & (~near_eye) & (y < 27.5) & (y > -25.5) & (x_abs < nose_half_width(y, 4.0)) & (z > 39.0)),
            alpha_harm=0.012,
        ),
        mirror,
    )

    # 12. supratip: gerçek uç üstü kırılımı (pronasale'in hemen üstü), yumuşak geçişle burun sırtı ve uç tepesine erir
    computed["supratip"] = finalize_weights(
        solve_bbw(
            Q, L_norm,
            handle_mask=make_handle(supratip_pt),
            zero_mask=~((~back) & (~near_eye) & (y < 14.5) & (y > -13.5) & (x_abs < 18.0) & (z > 48.0)),
            alpha_harm=0.012,
        ),
        mirror,
    )

    # Komşuluk (süreklilik raporu için)
    adj = [set() for _ in range(len(verts))]
    for a, b, c in faces:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))

    # Tıbbi rinoplasti klinik aralıkları (min, max): aşırı/karikatür deformasyonu önler
    CLINICAL_RANGES = {
        "dorsum":         (-6.0,  3.0),
        "tip_projection": (-3.5,  3.5),
        "tip_rotation":   (-10.0, 12.0),
        "tip_width":      (-2.5,  2.0),
        "alar_base":      (-3.5,  2.0),
        "dorsum_width":   (-2.5,  2.0),
        "radix":          (-2.5,  2.5),
        "length":         (-3.5,  3.5),
        "columella":      (-2.0,  2.0),
        "alar_flare":     (-2.5,  2.5),
        "deviation":      (-3.5,  3.5),
        "supratip":       (-1.5,  2.5),
    }

    # Anatomik eksen ve pivot güncellemeleri
    if "dorsum" in data["tools"]:
        # Burun sırtı yüzeyine dik eksen: kemeri dümdüz içeri değil, sırt çizgisine dik törpüler
        data["tools"]["dorsum"]["axis"] = [0, 0.5, 0.866]
    if "columella" in data["tools"]:
        data["tools"]["columella"]["axis"] = [0, -1, 0]
    if "length" in data["tools"]:
        # Doğal burun sırtı ekseni: aşağı + hafif ileri (kısaltınca sahte kemer, uzatınca sırt çökmesi olmaz)
        data["tools"]["length"]["axis"] = [0, -0.8944, 0.4472]
    if "tip_rotation" in data["tools"]:
        # Alar tabanı hizasında (burun ucunun arkasında) pivot: kemik sırtı çökertmeden saf uç kalkıklığı
        data["tools"]["tip_rotation"]["pivot"] = "alar_l"

    for name, (idx, w) in computed.items():
        if name not in data["tools"]:
            print(f"  ⚠  '{name}' JSON'da yok, atlandı")
            continue
        if name in CLINICAL_RANGES:
            lo, hi = CLINICAL_RANGES[name]
            data["tools"][name]["min"] = int(lo) if lo.is_integer() else lo
            data["tools"][name]["max"] = int(hi) if hi.is_integer() else hi
        data["tools"][name]["idx"] = idx
        data["tools"][name]["w"] = w

        w_full = np.zeros(len(verts))
        w_full[idx] = w
        max_dw = max((abs(w_full[i] - w_full[j]) for i in idx for j in adj[i]), default=0.0)
        max_cliff = max((w_full[i] for i in idx for j in adj[i] if w_full[j] == 0.0), default=0.0)
        print(f"  {name:18s}: {len(idx):4d} köşe  w=[{min(w):.4f}…{max(w):.4f}]  max_dw={max_dw:.3f}  cliff={max_cliff:.3f}")

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n✓ {JSON_PATH} güncellendi.")


if __name__ == "__main__":
    main()
