"""
contract/make_nose_regions.py  –  K3 tarafından çalıştırılır.

FLAME şablonundaki geometriden burun araçlarının vertex indeks ve
ağırlıklarını hesaplar; contract/nose_regions.json'ı günceller.

Kullanım:
    python contract/make_nose_regions.py assets/flame/flame.npz

flame.npz'de beklenen anahtarlar: v_template (5023, 3), f (tris)
"""

import sys
import json
import pathlib
import numpy as np

REPO      = pathlib.Path(__file__).parent.parent
JSON_PATH = REPO / "contract" / "nose_regions.json"


# ── Yardımcı fonksiyonlar ────────────────────────────────────────────────────

def _smoothstep(d, r):
    """d mesafesi 0'da 1.0, r'de 0.0 döner."""
    t = np.clip(d / r, 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _dist_to_seg(pts, a, b):
    """Her noktanın a-b doğru parçasına mesafesi (vektörel)."""
    ab  = b - a
    dab = float(ab @ ab)
    if dab < 1e-12:
        return np.linalg.norm(pts - a, axis=1)
    t    = np.clip(((pts - a) @ ab) / dab, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


def build_region(verts, centers, radius,
                 use_seg=False, z_min=None, x_min=None, y_min=None,
                 symmetric=False):
    """
    verts     : (N, 3) float32  tüm FLAME köşeleri, metre
    centers   : list of (3,) arrays  anatomik merkezler
    radius    : float  seçim yarıçapı, metre
    use_seg   : True ise centers[0]→centers[-1] kapsül seçimi
    z_min     : None veya float  yalnız z > z_min köşeleri
    x_min     : None veya float  yalnız |x| > x_min köşeleri (bilateral)
    y_min     : None veya float  yalnız y > y_min köşeleri
    symmetric : True ise seçilen her köşenin x=-x aynasını da ekle
    Returns   : (idx: list[int], w: list[float])  ağırlığa göre azalan sırada
    """
    if use_seg and len(centers) >= 2:
        dists = _dist_to_seg(verts, centers[0], centers[-1])
    else:
        dists = np.min(
            np.stack([np.linalg.norm(verts - c, axis=1) for c in centers]),
            axis=0,
        )

    mask = dists < radius
    if z_min is not None:
        mask &= verts[:, 2] > z_min
    if x_min is not None:
        mask &= np.abs(verts[:, 0]) > x_min
    if y_min is not None:
        mask &= verts[:, 1] > y_min

    idx = np.where(mask)[0]
    if len(idx) == 0:
        return [], []

    w = _smoothstep(dists[idx], radius)
    if w.max() > 0:
        w = w / w.max()

    if symmetric:
        # Her köşe için x=-x aynasını bul ve aynı ağırlıkla ekle
        mirrored = verts[idx].copy()
        mirrored[:, 0] *= -1
        mirror_idx = []
        mirror_w   = []
        for i, (mv, mw) in enumerate(zip(mirrored, w)):
            d = np.linalg.norm(verts - mv, axis=1)
            nearest = int(np.argmin(d))
            if nearest not in idx and nearest not in mirror_idx:
                mirror_idx.append(nearest)
                mirror_w.append(float(mw))
        all_idx = np.concatenate([idx, mirror_idx])
        all_w   = np.concatenate([w, mirror_w])
    else:
        all_idx = idx
        all_w   = w

    order = np.argsort(-all_w)
    return all_idx[order].tolist(), all_w[order].round(4).tolist()


# ── Ana fonksiyon ────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        sys.exit("Kullanım: python contract/make_nose_regions.py assets/flame/flame.npz")

    npz   = np.load(sys.argv[1])
    verts = npz["v_template"].astype(np.float32)      # (5023, 3)  metre
    print(f"FLAME şablonu yüklendi: {verts.shape[0]} köşe")

    with open(JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)

    # Anchor indeksleri → 3D konumlar
    anc = {k: verts[v] for k, v in data["anchors"].items()}

    # z referansı: subnasale'nin z değerinden biraz geride
    z_ref = float(anc["subnasale"][2]) - 0.004

    # ── Araç bölgesi tanımları ───────────────────────────────────────────────
    # subnasale'nin y değeri: length/columella üst dudağa kaymasın
    y_sub = float(anc["subnasale"][1])

    REGIONS = {
        # 6 temel araç
        "dorsum": dict(
            centers=[anc["nasion"], anc["rhinion"], anc["pronasale"]],
            radius=0.023, use_seg=True, z_min=z_ref, symmetric=True,
        ),
        "tip_projection": dict(
            centers=[anc["pronasale"]],
            radius=0.015, z_min=z_ref, symmetric=True,
        ),
        "tip_rotation": dict(
            centers=[anc["pronasale"]],
            radius=0.018, z_min=z_ref, symmetric=True,
        ),
        "tip_width": dict(
            centers=[anc["pronasale"]],
            radius=0.013, z_min=z_ref, symmetric=True,
        ),
        "alar_base": dict(
            centers=[anc["alar_l"], anc["alar_r"]],
            radius=0.012, symmetric=True,
        ),
        "dorsum_width": dict(
            centers=[anc["rhinion"]],
            radius=0.017, z_min=z_ref, symmetric=True,
        ),
        # F14 ek araçlar
        "radix": dict(
            # z_min yok: nasion köprünün üst kısmında, z_ref onu keser
            centers=[anc["nasion"]],
            radius=0.016, symmetric=True,
        ),
        "length": dict(
            centers=[anc["pronasale"], anc["subnasale"]],
            radius=0.016, use_seg=True, z_min=z_ref,
            y_min=y_sub - 0.003,   # üst dudağa kaymasın
            symmetric=True,
        ),
        "columella": dict(
            centers=[anc["subnasale"], anc["pronasale"]],
            radius=0.010, use_seg=True, z_min=z_ref,
            y_min=y_sub - 0.003,   # üst dudağa kaymasın
            symmetric=True,
        ),
        "alar_flare": dict(
            centers=[anc["alar_l"], anc["alar_r"]],
            radius=0.013, x_min=0.004, symmetric=True,
        ),
        "deviation": dict(
            centers=[anc["rhinion"], anc["pronasale"]],
            radius=0.020, use_seg=True, z_min=z_ref, symmetric=True,
        ),
        "supratip": dict(
            centers=[(anc["rhinion"] + anc["pronasale"]) / 2],
            radius=0.011, z_min=z_ref, symmetric=True,
        ),
    }

    for name, cfg in REGIONS.items():
        if name not in data["tools"]:
            print(f"  ⚠  '{name}' JSON'da yok, atlandı")
            continue
        idx, w = build_region(verts, **cfg)
        data["tools"][name]["idx"] = idx
        data["tools"][name]["w"]   = w
        rng = f"w=[{min(w):.3f}…{max(w):.3f}]" if w else "BOŞ"
        print(f"  {name:20s}: {len(idx):4d} köşe  {rng}")

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n✓ {JSON_PATH} güncellendi.")


if __name__ == "__main__":
    main()
