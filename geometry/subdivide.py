"""Loop alt bölme (IYILESTIRME.md K1-1): seyrek FLAME mesh'ini pürüzsüz yoğunlaştırır.

UV dikişi nedeniyle çoğaltılmış köşelerde yarık açılmaması için geometrik komşuluk
`flame_idx` üzerinden birleştirilir; dikiş kopyaları birebir aynı 3D konumu ve aynı
yeni `flame_idx` kimliğini alır, UV koordinatları ise kendi UV adasında doğrusal
ara değerlenir.

Kullanım:
    from geometry.subdivide import loop_subdivide, subdivide_weights

    verts2, faces2, uv2, fidx2 = loop_subdivide(verts, faces, uv, flame_idx, iterations=1)

Şablon doğrulaması (gerçek yüz yok):
    python -m geometry.subdivide
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np


def _pack_edges(u: np.ndarray, v: np.ndarray, stride: int) -> np.ndarray:
    a = np.minimum(u, v).astype(np.int64)
    b = np.maximum(u, v).astype(np.int64)
    return a * stride + b


def _loop_step(
    verts: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray | None,
    flame_idx: np.ndarray,
):
    """Tek bir Loop alt bölme adımı (tüm köşe/üçgen işlemleri vektörel NumPy)."""
    n_glb = len(verts)
    verts64 = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    flame_idx = np.asarray(flame_idx, dtype=np.int64)

    # 1) Geometrik köşeleri flame_idx üzerinden birleştir (UV dikişleri kaynaklı).
    uniq_fidx, glb_to_geo = np.unique(flame_idx, return_inverse=True)
    n_geo = len(uniq_fidx)
    geo_counts = np.bincount(glb_to_geo, minlength=n_geo).astype(np.float64)
    geo_verts = np.zeros((n_geo, 3), dtype=np.float64)
    np.add.at(geo_verts, glb_to_geo, verts64)
    geo_verts /= geo_counts[:, None]

    geo_faces = glb_to_geo[faces]  # (F, 3)

    # 2) Geometrik kenarlar ve her kenarın karşısındaki köşe.
    g0, g1, g2 = geo_faces[:, 0], geo_faces[:, 1], geo_faces[:, 2]
    eu = np.concatenate([g0, g1, g2])
    ev = np.concatenate([g1, g2, g0])
    eopp = np.concatenate([g2, g0, g1])

    geo_keys = _pack_edges(eu, ev, n_geo)
    order = np.argsort(geo_keys, kind="mergesort")
    sorted_keys = geo_keys[order]
    sorted_opp = eopp[order]

    uniq_geo_keys, first_idx, counts = np.unique(
        sorted_keys, return_index=True, return_counts=True
    )
    n_geo_edges = len(uniq_geo_keys)
    edge_u = uniq_geo_keys // n_geo
    edge_v = uniq_geo_keys % n_geo

    # Odd (yeni kenar ortası) konumları: iç kenar = 3/8*(u+v) + 1/8*(opp1+opp2), sınır = 1/2*(u+v)
    interior = counts == 2
    odd_geo = 0.5 * (geo_verts[edge_u] + geo_verts[edge_v])
    if np.any(interior):
        idx_int = first_idx[interior]
        opp1 = sorted_opp[idx_int]
        opp2 = sorted_opp[idx_int + 1]
        odd_geo[interior] = (
            0.375 * (geo_verts[edge_u[interior]] + geo_verts[edge_v[interior]])
            + 0.125 * (geo_verts[opp1] + geo_verts[opp2])
        )

    # 3) Even (eski) köşe konumları: Loop iç / sınır ağırlıkları.
    nbr_sum = np.zeros((n_geo, 3), dtype=np.float64)
    valence = np.zeros(n_geo, dtype=np.int64)
    np.add.at(nbr_sum, edge_u, geo_verts[edge_v])
    np.add.at(nbr_sum, edge_v, geo_verts[edge_u])
    np.add.at(valence, edge_u, 1)
    np.add.at(valence, edge_v, 1)

    # İç köşe ağırlığı: beta = (1/n) * (5/8 - (3/8 + 1/4 * cos(2*pi/n))^2)
    safe_n = np.maximum(valence, 1).astype(np.float64)
    beta = (0.625 - (0.375 + 0.25 * np.cos(2.0 * np.pi / safe_n)) ** 2) / safe_n
    beta = np.where(valence >= 3, beta, 0.0)
    even_geo = (1.0 - valence[:, None] * beta[:, None]) * geo_verts + beta[:, None] * nbr_sum

    # Gerçek geometrik sınır kenarları (yalnız 1 üçgene ait kenarlar).
    boundary_edges = counts == 1
    if np.any(boundary_edges):
        bu = edge_u[boundary_edges]
        bv = edge_v[boundary_edges]
        bnd_count = np.zeros(n_geo, dtype=np.int64)
        bnd_sum = np.zeros((n_geo, 3), dtype=np.float64)
        np.add.at(bnd_count, bu, 1)
        np.add.at(bnd_count, bv, 1)
        np.add.at(bnd_sum, bu, geo_verts[bv])
        np.add.at(bnd_sum, bv, geo_verts[bu])

        reg_bnd = bnd_count == 2
        if np.any(reg_bnd):
            even_geo[reg_bnd] = 0.75 * geo_verts[reg_bnd] + 0.125 * bnd_sum[reg_bnd]
        # Köşe / düzensiz sınır noktaları sabit kalır.
        irreg_bnd = (bnd_count > 0) & (~reg_bnd)
        if np.any(irreg_bnd):
            even_geo[irreg_bnd] = geo_verts[irreg_bnd]

    # 4) GLB kenarlarını oluştur: dikişin iki yanında ayrı UV, ama aynı 3D konum ve flame_idx.
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    fu = np.concatenate([f0, f1, f2])
    fv = np.concatenate([f1, f2, f0])
    glb_keys = _pack_edges(fu, fv, n_glb)
    uniq_glb_keys, glb_edge_inv = np.unique(glb_keys, return_inverse=True)

    ge_u = uniq_glb_keys // n_glb
    ge_v = uniq_glb_keys % n_glb
    mapped_geo_keys = _pack_edges(glb_to_geo[ge_u], glb_to_geo[ge_v], n_geo)
    geo_edge_id = np.searchsorted(uniq_geo_keys, mapped_geo_keys)

    # Yeni köşelerin dizileri
    odd_verts_glb = odd_geo[geo_edge_id]
    new_verts = np.vstack([even_geo[glb_to_geo], odd_verts_glb]).astype(np.float32)

    if uv is not None:
        uv64 = np.asarray(uv, dtype=np.float64)
        odd_uv = 0.5 * (uv64[ge_u] + uv64[ge_v])
        new_uv = np.vstack([uv64, odd_uv]).astype(np.float32)
    else:
        new_uv = None

    next_fidx_start = int(uniq_fidx.max()) + 1 if len(uniq_fidx) else 0
    odd_geo_fidx = next_fidx_start + np.arange(n_geo_edges, dtype=np.int64)
    new_flame_idx = np.concatenate([flame_idx, odd_geo_fidx[geo_edge_id]])

    # 5) Her üçgeni 4 CCW alt üçgene böl.
    n_faces = len(faces)
    e01 = n_glb + glb_edge_inv[:n_faces]
    e12 = n_glb + glb_edge_inv[n_faces : 2 * n_faces]
    e20 = n_glb + glb_edge_inv[2 * n_faces :]

    new_faces = np.empty((4 * n_faces, 3), dtype=np.int64)
    new_faces[0::4] = np.column_stack([f0, e01, e20])
    new_faces[1::4] = np.column_stack([e01, f1, e12])
    new_faces[2::4] = np.column_stack([e20, e12, f2])
    new_faces[3::4] = np.column_stack([e01, e12, e20])

    # Araç ağırlığı aktarımı için yeni flame_idx -> ebeveyn flame_idx çiftleri.
    edge_parents = (uniq_fidx[edge_u], uniq_fidx[edge_v], odd_geo_fidx)
    return new_verts, new_faces, new_uv, new_flame_idx, edge_parents


def loop_subdivide(
    verts: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray | None = None,
    flame_idx: np.ndarray | None = None,
    iterations: int = 1,
    *,
    return_parents: bool = False,
):
    """Loop alt bölme uygular.

    Parametreler:
        verts       (N, 3) köşe konumları (metre)
        faces       (F, 3) üçgen indeksleri (CCW)
        uv          (N, 2) veya None; UV koordinatları [0, 1]
        flame_idx   (N,) veya None; her köşenin kaynak FLAME kimliği
        iterations  alt bölme tekrar sayısı (genelde 1 veya 2)
        return_parents True ise 5. değer olarak ağırlık aktarım adımları listesi döner

    Dönen:
        (verts, faces, uv, flame_idx)  [veya return_parents=True ise + (parents,)]
    """
    if iterations < 0:
        raise ValueError("iterations negatif olamaz")

    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v):
        raise ValueError(f"verts (N, 3) olmalı, gelen {v.shape}")
    if f.ndim != 2 or f.shape[1] != 3 or not len(f):
        raise ValueError(f"faces (F, 3) olmalı, gelen {f.shape}")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("faces köşe aralığı dışında indeks içeriyor")

    u = None if uv is None else np.asarray(uv, dtype=np.float32)
    if u is not None and u.shape != (len(v), 2):
        raise ValueError(f"uv ({len(v)}, 2) olmalı, gelen {u.shape}")

    fidx = np.arange(len(v), dtype=np.int64) if flame_idx is None else np.asarray(flame_idx, dtype=np.int64)
    if fidx.shape != (len(v),):
        raise ValueError(f"flame_idx ({len(v)},) olmalı, gelen {fidx.shape}")

    history = []
    for _ in range(iterations):
        v, f, u, fidx, parents = _loop_step(v, f, u, fidx)
        history.append(parents)

    if return_parents:
        return v, f, u, fidx, history
    return v, f, u, fidx


def vertex_parents(flame_idx: np.ndarray, history: list) -> tuple[np.ndarray, np.ndarray]:
    """Her GLB köşesi için (ebeveyn A, ebeveyn B) `flame_idx` çifti.

    Orijinal FLAME köşelerinde ikisi de kendi numarasıdır. Alt bölmeyle doğan köşede
    kenarın iki ucunun numarası; bunlar önceki turun köşesi olabilir (numara her zaman
    ebeveynlerinden büyüktür). Ağırlık: w[çocuk] = 0.5 * (w[A] + w[B]), küçükten büyüğe.
    """
    fidx = np.asarray(flame_idx, dtype=np.int64)
    top = int(fidx.max()) if len(fidx) else -1
    for _, _, child in history:
        if len(child):
            top = max(top, int(child.max()))
    lut_a = np.arange(top + 1, dtype=np.int64)
    lut_b = lut_a.copy()
    for parent_u, parent_v, child in history:
        lut_a[child] = parent_u
        lut_b[child] = parent_v
    return lut_a[fidx], lut_b[fidx]


def subdivide_weights(weights: np.ndarray, parents: list, *, base_size: int | None = None) -> np.ndarray:
    """Orijinal FLAME köşe ağırlıklarını alt bölünmüş `flame_idx` uzayına taşır.

    Eski köşeler ağırlıklarını aynen korur (w=1 olan yerde 1, 0 olan yerde 0 kalır);
    her yeni kenar köşesi iki ucunun ortalamasını alır.
    """
    w = np.asarray(weights, dtype=np.float64)
    if base_size is not None and len(w) < base_size:
        padded = np.zeros(base_size, dtype=np.float64)
        padded[: len(w)] = w
        w = padded

    for parent_u, parent_v, child_id in parents:
        need = int(child_id.max()) + 1 if len(child_id) else len(w)
        if need > len(w):
            nxt = np.zeros(need, dtype=np.float64)
            nxt[: len(w)] = w
            w = nxt
        w[child_id] = 0.5 * (w[parent_u] + w[parent_v])
    return w


# ── Şablon doğrulaması (yalnız yapay / şablon mesh, gerçek yüz yok) ───────────

def _read_glb_minimal(path: Path) -> dict:
    """pygltflib gerektirmeden temel GLB özniteliklerini okur."""
    comp = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    raw = path.read_bytes()
    pos, doc, blob = 12, None, b""
    while pos < len(raw):
        length, ctype = struct.unpack_from("<I4s", raw, pos)
        chunk = raw[pos + 8 : pos + 8 + length]
        if ctype == b"JSON":
            doc = json.loads(chunk)
        elif ctype == b"BIN\x00":
            blob = chunk
        pos += 8 + length

    def acc(i):
        a = doc["accessors"][i]
        bv = doc["bufferViews"][a["bufferView"]]
        k = ncomp[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.frombuffer(blob, dtype=comp[a["componentType"]], count=a["count"] * k, offset=off)
        return arr.reshape(a["count"], k) if k > 1 else arr

    prim = doc["meshes"][0]["primitives"][0]
    at = prim["attributes"]
    return {
        "verts": acc(at["POSITION"]).copy(),
        "uv": acc(at["TEXCOORD_0"]).copy(),
        "flame_idx": np.rint(acc(at["_FLAME_IDX"])).astype(np.int64),
        "faces": acc(prim["indices"]).reshape(-1, 3).astype(np.int64),
    }


def _max_seam_gap_mm(verts: np.ndarray, flame_idx: np.ndarray) -> float:
    uniq, inv = np.unique(flame_idx, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    means = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(means, inv, verts.astype(np.float64))
    means /= counts[:, None]
    return float(np.linalg.norm(verts - means[inv], axis=1).max()) * 1000.0


def _self_test() -> None:
    repo = Path(__file__).resolve().parents[1]
    flame_npz = repo / "assets" / "flame" / "flame.npz"
    sample_glb = repo / "web" / "public" / "sample" / "template.glb"

    cases = []
    if sample_glb.is_file():
        m = _read_glb_minimal(sample_glb)
        cases.append(("web/public/sample/template.glb", m["verts"], m["faces"], m["uv"], m["flame_idx"]))
    if flame_npz.is_file():
        with np.load(flame_npz, allow_pickle=False) as d:
            v = d["v_template"].astype(np.float32)
            f = d["f"].astype(np.int64)
            cases.append(("assets/flame/flame.npz", v, f, None, np.arange(len(v), dtype=np.int64)))

    assert cases, "Test için şablon dosyası bulunamadı"

    for label, verts, faces, uv, fidx in cases:
        print(f"Şablon: {label}  ({len(verts)} köşe, {len(faces)} üçgen, {len(np.unique(fidx))} benzersiz)")
        for iters in (1, 2):
            t0 = time.perf_counter()
            v2, f2, u2, fi2, parents = loop_subdivide(verts, faces, uv, fidx, iterations=iters, return_parents=True)
            dt = time.perf_counter() - t0
            seam_mm = _max_seam_gap_mm(v2, fi2)
            assert len(f2) == len(faces) * (4 ** iters), "üçgen sayısı 4^k olmalı"
            assert np.isfinite(v2).all(), "köşelerde NaN/inf"
            assert seam_mm < 1e-4, f"dikiş açıldı: {seam_mm:.6f} mm"
            assert f2.min() >= 0 and f2.max() < len(v2), "yüz indeksi aralık dışı"
            if u2 is not None:
                assert u2.shape == (len(v2), 2) and np.isfinite(u2).all()
                assert u2.min() >= -1e-6 and u2.max() <= 1.0 + 1e-6

            # Ağırlık aktarımı: orijinal köşelerde tam 1 ve 0 korunmalı
            w0 = np.zeros(int(fidx.max()) + 1, dtype=np.float64)
            w0[fidx[0]] = 1.0
            w2 = subdivide_weights(w0, parents)
            assert abs(w2[fidx[0]] - 1.0) < 1e-12
            assert w2.min() >= 0.0 and w2.max() <= 1.0

            print(f"  iter={iters}: {len(v2):6d} köşe, {len(f2):6d} üçgen, dikiş={seam_mm:.6f} mm, süre={dt*1000:.1f} ms")
            assert dt < 3.0, f"süre bütçesi (3 sn) aşıldı: {dt:.2f} sn"

    print("GEÇTİ: Loop alt bölme tüm şablon testlerini geçti.")


if __name__ == "__main__":
    _self_test()
