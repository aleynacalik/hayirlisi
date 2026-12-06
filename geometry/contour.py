"""Yüz çevresi (kontur) düzeltmesi.

FLAME oturtma yalnız 105 iç yüz noktası kullanır (göz, kaş, burun, ağız); yanak ve çene hattında
nokta yoktur, bu yüzden yüz genişliği ortalama yüze çekilir (dolgun/geniş yüzler dar çıkar).
Burada MediaPipe yüz çevresi noktalarından ön fotoğrafta her yükseklikte gerçek yüz genişliği ölçülür,
modelin aynı yükseklikteki ön yüz silüetiyle karşılaştırılır ve yanak/çene hattı yana açılır.
Yüzün ortası (|x| < 25 mm: burun, ağız) değişmez; kafanın arkasına doğru etki söner.

Test: python -m unittest geometry.test_contour (yapay geometri, gerçek yüz yok)
"""
from __future__ import annotations

import numpy as np

# MediaPipe FaceMesh yüz çevresi: simetrik (sol, sağ) çiftler, şakaktan çeneye
OVAL_PAIRS = ((162, 389), (127, 356), (234, 454), (93, 323), (132, 361),
              (58, 288), (172, 397), (136, 365), (150, 379))
CENTER_HALF_M = 0.025          # bu yarı genişliğin içi (burun, ağız) hiç hareket etmez
RATIO_CLAMP = (0.92, 1.25)


def _smooth(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def width_ratios(verts, cam, lm2d, front_region):
    """Ön kamera ile her yüz çevresi çifti için (kanonik y, foto genişliği / model genişliği).

    verts: (N,3) FLAME köşeleri (metre, kanonik). front_region: (N,) bool, silüete aday ön yüz köşeleri
    (kulak ve kafa arkası hariç). -> [(y_m, oran, model yarı genişliği_m), ...]
    """
    R, s, t = np.asarray(cam["R"], float), float(cam["s"]), np.asarray(cam["t"], float)
    P = (np.asarray(verts, float) @ R.T)[:, :2] * [s, -s] + t[:2]
    cand = P[np.asarray(front_region, bool)]
    lm = np.asarray(lm2d, float)
    band = max(3.0, 0.004 * s)                     # ~4 mm yükseklik bandı (piksel)
    out = []
    for a, b in OVAL_PAIRS:
        if max(a, b) >= len(lm):
            continue
        ua, va = lm[a]
        ub, vb = lm[b]
        v = 0.5 * (va + vb)
        row = cand[np.abs(cand[:, 1] - v) < band]
        if len(row) < 6:
            continue
        model_w = float(row[:, 0].max() - row[:, 0].min())
        photo_w = float(abs(ub - ua))
        if model_w <= 1e-6 or photo_w <= 1e-6:
            continue
        y = float((t[1] - v) / s)                      # kanonik y (küçük baş eğikliği yok sayılır)
        out.append((y, photo_w / model_w, model_w / (2.0 * s)))
    return out


def widen_face(verts, nasion, samples, *, clamp=RATIO_CLAMP):
    """Yükseklikle değişen yatay ölçekle yanak/çene hattını açar (FLAME sırası korunur).

    samples: width_ratios() çıktısı. Yüz ortası (|x| < CENTER_HALF_M) sabit kaldığından silüetin tam `oran`
    kadar açılması için kazanç yarı genişliğe göre ayarlanır: W' = W + (g−1)(W−x0) = oran·W.
    Ölçülen aralığın üstü/altı ve kafa arkasına doğru etki yumuşakça söner. -> (yeni köşeler, oranlar)
    """
    V = np.asarray(verts, np.float64).copy()
    if len(samples) < 4:
        return V.astype(np.float32), []
    ys, rs, hw = map(np.asarray, zip(*sorted(samples)))
    rs = np.clip(rs, *clamp)
    # Komşu ölçümleri hafifçe yumuşat (tek bir hatalı nokta kontur kırmasın)
    if len(rs) >= 3:
        rs = np.convolve(np.pad(rs, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    gains = 1.0 + (rs - 1.0) * hw / np.maximum(hw - CENTER_HALF_M, 0.01)
    n = np.asarray(nasion, np.float64)
    k = np.interp(V[:, 1], ys, gains)
    # Ölçülen yükseklik aralığının 2 cm dışında etki biter (boyun/alın)
    inside = _smooth(V[:, 1], ys.min() - 0.02, ys.min()) * (1.0 - _smooth(V[:, 1], ys.max(), ys.max() + 0.02))
    # Kafanın arkasına doğru söner: ön/yan tam, nasion'un 16 cm gerisi sıfır
    front = _smooth(V[:, 2] - n[2], -0.16, -0.06)
    gain = 1.0 + (k - 1.0) * inside * front
    ax = np.abs(V[:, 0] - n[0])
    V[:, 0] = n[0] + np.sign(V[:, 0] - n[0]) * (ax + (gain - 1.0) * np.maximum(ax - CENTER_HALF_M, 0.0))
    return V.astype(np.float32), [float(r) for r in rs]


def front_silhouette_region(template_verts, nasion_index, ear_mask):
    """Ön görünüm silüetine aday köşeler: kulak ve nasion'un 9 cm gerisindeki kafa hariç."""
    V = np.asarray(template_verts, float)
    dz = V[:, 2] - V[nasion_index, 2]
    return (~np.asarray(ear_mask, bool)) & (dz > -0.09)
