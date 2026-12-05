"""GLB `_FLAME_PA/_FLAME_PB` (alt bölme ebeveynleri) testi. Gerçek yüz yok, yalnızca FLAME şablonu.

    python -m texture.test_glb_parents
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from geometry.subdivide import loop_subdivide, subdivide_weights, vertex_parents
from texture.glb import read_glb, write_glb

REPO = Path(__file__).resolve().parents[1]


def _template():
    for path in (REPO / "outputs" / "flame" / "template.glb", REPO / "web" / "public" / "sample" / "template.glb"):
        if path.is_file():
            m = read_glb(path)
            return m["verts"].copy(), m["faces"], m["uv"].copy(), m["flame_idx"], m["texture"]
    raise SystemExit("şablon GLB bulunamadı")


def _weights_like_web(fidx, pa, pb, base_w):
    """web/src/deform.js'in yapacağı hesap: kimlik -> (pa, pb) haritası, küçükten büyüğe."""
    table = {int(i): (int(a), int(b)) for i, a, b in zip(fidx, pa, pb)}
    w = dict(base_w)
    for ident in sorted(table):
        if ident not in w:
            a, b = table[ident]
            w[ident] = 0.5 * (w[a] + w[b])
    return w


def main():
    verts, faces, uv, fidx, tex = _template()
    base_ids = np.unique(fidx)
    rng = np.random.default_rng(0)
    base_w = {int(i): float(x) for i, x in zip(base_ids, rng.random(len(base_ids)))}
    w0 = np.zeros(int(base_ids.max()) + 1)
    for i, x in base_w.items():
        w0[i] = x

    with tempfile.TemporaryDirectory() as tmp:
        for iters in (1, 2):
            v2, f2, u2, fi2, hist = loop_subdivide(verts, faces, uv, fidx, iterations=iters, return_parents=True)
            pa, pb = vertex_parents(fi2, hist)
            out = Path(tmp) / f"s{iters}.glb"
            write_glb(out, v2, f2, u2, tex, fi2, parents=(pa, pb))
            m = read_glb(out)
            assert np.array_equal(m["flame_pa"], pa) and np.array_equal(m["flame_pb"], pb), "ebeveynler dosyada bozuldu"
            assert np.array_equal(m["flame_idx"], fi2)

            # Eski köşelerde ebeveyn = kendisi
            old = np.isin(fi2, base_ids)
            assert (pa[old] == fi2[old]).all() and (pb[old] == fi2[old]).all()
            # Ebeveyn numarası her zaman çocuktan küçük
            new = ~old
            assert (pa[new] < fi2[new]).all() and (pb[new] < fi2[new]).all()

            # Web'in yeniden türettiği ağırlık == subdivide_weights
            expected = subdivide_weights(w0, hist)
            got = _weights_like_web(m["flame_idx"], m["flame_pa"], m["flame_pb"], base_w)
            err = max(abs(got[int(i)] - expected[int(i)]) for i in np.unique(fi2))
            assert err < 1e-12, f"ağırlık farkı {err}"
            print(f"  iter={iters}: {len(v2)} köşe, {len(np.unique(fi2))} benzersiz numara, ağırlık farkı {err:.1e}")

        # Ebeveynsiz GLB hâlâ yazılır/okunur ve öznitelik taşımaz
        plain = Path(tmp) / "plain.glb"
        write_glb(plain, verts, faces, uv, tex, fidx)
        m = read_glb(plain)
        assert "flame_pa" not in m
    print("GEÇTİ: GLB ebeveyn öznitelikleri doğru yazılıp okunuyor.")


if __name__ == "__main__":
    main()
