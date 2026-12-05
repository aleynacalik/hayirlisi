"""FLAME gelene kadar test GLB'si: UV dikisi cogaltilmis kure + damali desen.

Gercek kafayla ayni sozlesmeyi dener: metre, CCW, dikiste kopya koseler,
`_FLAME_IDX`. Yuz yok, gizlilik kurali etkilenmez.

Calistir (repo kokunden):
    .venv\\Scripts\\python -m texture.make_test_glb [--out yol.glb]
    .venv\\Scripts\\python -m texture.make_test_glb --projected [--texel-map texel_map.npz]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from texture.glb import read_glb, write_glb
from texture.project import build_texel_map, project_texture

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "texture" / "sample" / "sphere_checker.glb"
PROJECTED_OUT = REPO / "outputs" / "texture-demo" / "sphere_projected.glb"


def make_uv_sphere(radius: float = 0.09, n_lat: int = 48, n_lon: int = 64):
    """Kure. Dikis arkada (-Z), u=0.5 tam onde (+Z); kutuplar sutun basina cogaltilir.

    Donus: verts (N,3), faces (M,3), uv (N,2) [v yukari dogru degil asagi dogru, sol ust
    baslangic], flame_idx (N,) = benzersiz geometrik kose numarasi.
    """
    i = np.arange(n_lat + 1)[:, None]
    j = np.arange(n_lon + 1)[None, :]
    theta = np.pi * i / n_lat
    phi = 2 * np.pi * j / n_lon - np.pi          # j=0 arka, j=n_lon/2 on
    x = radius * np.sin(theta) * np.sin(phi)
    y = radius * np.cos(theta) + 0 * phi
    z = radius * np.sin(theta) * np.cos(phi)
    verts = np.stack(np.broadcast_arrays(x, y, z), axis=-1).reshape(-1, 3).astype(np.float32)

    u = (j / n_lon) + 0 * i
    v = (i / n_lat) + 0 * j
    uv = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)

    ids = 2 + (i - 1) * n_lon + (j % n_lon) + 0 * i      # asil (dikissiz) kose numarasi
    ids[0, :] = 0                                        # kuzey kutbu
    ids[n_lat, :] = 1                                    # guney kutbu
    flame_idx = ids.reshape(-1).astype(np.int64)

    ii, jj = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    g = lambda a, b: a * (n_lon + 1) + b
    v00, v01, v10, v11 = g(ii, jj), g(ii, jj + 1), g(ii + 1, jj), g(ii + 1, jj + 1)
    # Disaridan bakinca CCW. Kutuplarda sifir alanli ucgenleri at.
    t1 = np.stack([v00, v10, v01], -1).reshape(-1, 3)[(ii != 0).reshape(-1)]
    t2 = np.stack([v01, v10, v11], -1).reshape(-1, 3)[(ii != n_lat - 1).reshape(-1)]
    faces = np.concatenate([t1, t2]).astype(np.int64)
    return verts, faces, uv, flame_idx


def make_checker(size: int = 2048, cell: int = 128, *, labels: bool = True) -> np.ndarray:
    """RGB uint8 damalı desen. Yön etiketleri yalnızca kürenin UV düzenine uyar."""
    yy, xx = np.mgrid[0:size, 0:size]
    odd = ((yy // cell) + (xx // cell)) % 2
    img = np.where(odd[..., None] == 0, np.array([235, 235, 235]), np.array([70, 110, 160]))
    img = img.astype(np.uint8)
    if not labels:
        return img

    font = cv2.FONT_HERSHEY_SIMPLEX

    def label(text, u, v, color):
        (w, h), _ = cv2.getTextSize(text, font, 3.0, 10)
        org = (int(u * size - w / 2), int(v * size + h / 2))
        cv2.putText(img, text, org, font, 3.0, color, 10, cv2.LINE_AA)

    label("FRONT", 0.50, 0.50, (200, 30, 30))   # +Z
    label("L +X", 0.75, 0.50, (30, 140, 40))    # kisinin solu
    label("R -X", 0.25, 0.50, (30, 140, 40))    # kisinin sagi
    label("BACK", 0.06, 0.50, (120, 30, 160))   # dikis burada
    label("BACK", 0.94, 0.50, (120, 30, 160))
    label("UP", 0.50, 0.14, (220, 120, 0))
    return img


def verify(path: Path, verts, faces, uv, flame_idx, tex) -> dict:
    """Yazilan dosyayi bagimsiz okuyup sozlesmeyi sayilarla dogrular."""
    d = read_glb(path)
    r = {}
    assert d["verts"].shape == verts.shape and np.allclose(d["verts"], verts, atol=1e-7), "konumlar"
    assert np.array_equal(d["faces"], faces), "ucgenler"
    assert np.array_equal(d["flame_idx"], flame_idx), "_FLAME_IDX"
    assert np.allclose(d["uv"], uv, atol=1e-6), "uv"
    assert d["texture"].shape == tex.shape, "doku boyutu"
    r["doku_ort_hata"] = float(np.abs(d["texture"].astype(float) - tex).mean())
    assert r["doku_ort_hata"] < 6.0, f"JPEG hatasi buyuk: {r['doku_ort_hata']:.2f}"

    # CCW: her ucgenin normali kuredeki merkezden disari bakmali
    p = d["verts"].astype(np.float64)
    tri = p[d["faces"]]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    r["ccw_disari_oran"] = float(((fn * tri.mean(1)).sum(1) > 0).mean())
    assert r["ccw_disari_oran"] == 1.0, "ucgen sirasi ters"

    # dikis: ayni FLAME numarali kopyalar ayni konumda ve ayni normalde
    order = np.argsort(d["flame_idx"], kind="stable")
    fi = d["flame_idx"][order]
    same = fi[1:] == fi[:-1]
    a, b = order[:-1][same], order[1:][same]
    r["kopya_kose"] = int(len(d["verts"]) - len(np.unique(d["flame_idx"])))
    r["dikis_konum_fark"] = float(np.abs(p[a] - p[b]).max())
    r["dikis_normal_fark"] = float(np.abs(d["normals"][a] - d["normals"][b]).max())
    assert r["kopya_kose"] > 0, "dikis kopyasi olusmamis, test anlamsiz"
    assert r["dikis_konum_fark"] < 1e-7 and r["dikis_normal_fark"] < 1e-5, "dikiste kopyalar ayrisiyor"

    # normaller kuredeki gibi disari bakar
    cosv = (d["normals"] * (p / np.linalg.norm(p, axis=1, keepdims=True))).sum(1)
    r["normal_min_cos"] = float(cosv.min())
    assert r["normal_min_cos"] > 0.99, "normaller disari bakmiyor"

    # JSON: ozel oznitelik ve POSITION min/max
    prim = d["gltf"]["meshes"][0]["primitives"][0]
    assert "_FLAME_IDX" in prim["attributes"], "_FLAME_IDX JSON'da yok"
    pos = d["gltf"]["accessors"][prim["attributes"]["POSITION"]]
    assert np.allclose(pos["min"], p.min(0)) and np.allclose(pos["max"], p.max(0)), "POSITION min/max"
    return r


def build(out: Path = DEFAULT_OUT) -> dict:
    verts, faces, uv, flame_idx = make_uv_sphere()
    tex = make_checker()
    t0 = time.perf_counter()
    write_glb(out, verts, faces, uv, tex, flame_idx)
    sure = time.perf_counter() - t0
    r = verify(out, verts, faces, uv, flame_idx, tex)
    r.update(koseler=len(verts), ucgenler=len(faces), asil_kose=int(len(np.unique(flame_idx))),
             boyut_kb=round(out.stat().st_size / 1024, 1), yazma_sn=round(sure, 3))
    return r


def build_projected(out: Path, atlas_path: Path | None = None) -> dict:
    """Yapay görüntüyü küreye yansıtır, yönü ve arka yüzü GLB üzerinden kontrol eder."""
    verts, faces, uv, flame_idx = make_uv_sphere()
    upper_left, upper_right = (220, 45, 25), (35, 175, 70)
    lower_left, lower_right = (45, 90, 210), (205, 140, 50)
    image = np.empty((512, 512, 3), dtype=np.uint8)
    image[:256, :256] = upper_left
    image[:256, 256:] = upper_right
    image[256:, :256] = lower_left
    image[256:, 256:] = lower_right
    fallback = (128, 128, 128)

    start = time.perf_counter()
    atlas = build_texel_map(faces, uv)
    atlas_seconds = time.perf_counter() - start
    start = time.perf_counter()
    texture, visible = project_texture(
        verts, faces, atlas, image, rotation=np.eye(3), scale=2300,
        offset=(255.5, 255.5), flame_idx=flame_idx, fallback_color=fallback,
    )
    projection_seconds = time.perf_counter() - start
    write_glb(out, verts, faces, uv, texture, flame_idx)
    stats = verify(out, verts, faces, uv, flame_idx, texture)
    stored_texture = read_glb(out)["texture"]
    size = visible.shape[0]
    for u, v, color in ((0.375, 0.375, upper_left), (0.625, 0.375, upper_right),
                        (0.375, 0.625, lower_left), (0.625, 0.625, lower_right)):
        y, x = int(v * size), int(u * size)
        assert visible[y, x], f"Ön yüzde teksel görünmüyor: {u}, {v}"
        assert np.max(np.abs(stored_texture[y, x].astype(int) - color)) <= 5, (
            f"Ön yüzde renk veya yön hatası: {u}, {v}"
        )

    # Kürenin dikişi arkada. Silüet sınırından uzaktaki arka bölgeler gri kalır.
    for columns in (slice(0, size // 8), slice(7 * size // 8, size)):
        rear = np.s_[size // 4:3 * size // 4, columns]
        assert not visible[rear].any(), "Doku arka yüze taşmış"
        assert np.all(stored_texture[rear] == fallback), "Arka yüz rengi değişmiş"

    if atlas_path is not None:
        atlas_path.parent.mkdir(parents=True, exist_ok=True)
        with atlas_path.open("wb") as file:
            np.savez_compressed(file, triangle=atlas.triangle, barycentric=atlas.barycentric)

    stats.update(atlas_sn=round(atlas_seconds, 3), izdusum_sn=round(projection_seconds, 3),
                 renklenen_teksel=int(visible.sum()))
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--projected", action="store_true", help="Yapay bir görüntüyü küreye yansıt")
    ap.add_argument("--texel-map", type=Path, help="--projected ile UV eşlemesini NPZ olarak yaz")
    args = ap.parse_args()
    if args.texel_map is not None and not args.projected:
        ap.error("--texel-map için --projected gerekli")
    out = args.out or (PROJECTED_OUT if args.projected else DEFAULT_OUT)
    try:
        r = build_projected(out, args.texel_map) if args.projected else build(out)
    except AssertionError as e:
        print(f"HATA: dogrulama basarisiz: {e}")
        return 1
    print(f"yazildi: {out}")
    for k, v in r.items():
        print(f"  {k}: {v}")
    print("TAMAM")
    return 0


if __name__ == "__main__":
    sys.exit(main())
