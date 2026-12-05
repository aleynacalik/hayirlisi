#!/usr/bin/env python
"""Alt bölünmüş mesh'te arayüzün araç ağırlıklarını doğrular (web/src/deform.js, K3). Gerçek yüz yok, FLAME şablonu.

Soru: sunucu mesh'i Loop ile yoğunlaştırınca (_FLAME_IDX >= 5023 + _FLAME_PA/_FLAME_PB), deform.js yeni köşelere
w = 0.5 * (w[pa] + w[pb]) ağırlığı veriyor mu? Beklenen değer geometry/subdivide.py'deki subdivide_weights'ten gelir.

Kullanım (repo kökünden, .venv ile):
  python tests/ui_subdivide_check.py            # 1 ve 2 tur
Çıkış kodu: 0 geçti, 1 kaldı, 2 hazırlık hatası.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from geometry.subdivide import loop_subdivide, subdivide_weights, vertex_parents  # noqa: E402
from texture.make_flame_template import unwrap_template  # noqa: E402

REGIONS = REPO / "contract" / "nose_regions.json"
RUNNER = REPO / "tests" / "ui_bind_runner.mjs"


def run_bind(node, td, flame_idx, pa, pb):
    job = {"regions": str(REGIONS), "flame_idx": flame_idx.tolist(),
           "flame_pa": None if pa is None else pa.tolist(), "flame_pb": None if pb is None else pb.tolist()}
    (td / "in.json").write_text(json.dumps(job), encoding="utf-8")
    r = subprocess.run([node, str(RUNNER), str(td / "in.json"), str(td / "out.json")],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout)[-800:])
    return json.loads((td / "out.json").read_text(encoding="utf-8"))["tools"]


def dense(entry, n):
    out = np.zeros(n)
    np.add.at(out, np.asarray(entry["idx"], dtype=np.int64), np.asarray(entry["w"], dtype=np.float64))
    return out


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    node = shutil.which("node")
    flame = REPO / "assets" / "flame" / "flame.npz"
    if not node or not flame.is_file() or not REGIONS.is_file():
        print("Node, assets/flame/flame.npz veya contract/nose_regions.json yok.")
        return 2

    with np.load(flame, allow_pickle=False) as d:
        U, f = d["v_template"].astype(np.float32), d["f"].astype(np.int64)
    fidx, seam_faces, uv = unwrap_template(U, f)
    verts = U[fidx]
    regions = json.loads(REGIONS.read_text(encoding="utf-8"))["tools"]

    bad = 0
    with tempfile.TemporaryDirectory(prefix="ui_sub_") as td:
        td = Path(td)
        # 0 tur: ebeveynsiz eski yol, ağırlık = sözleşmedeki w
        tools0 = run_bind(node, td, fidx, None, None)
        for name, t in regions.items():
            w0 = np.zeros(len(U))
            w0[t["idx"]] = t["w"]
            err = np.abs(dense(tools0[name], len(fidx)) - w0[fidx]).max()
            bad += err > 1e-6
        print(f"0 tur (öznitelik yok): {len(fidx)} köşe, eski davranış {'korundu' if not bad else 'BOZULDU'}")

        for iters in (1, 2):
            v2, f2, u2, fi2, hist = loop_subdivide(verts, seam_faces, uv, fidx, iterations=iters, return_parents=True)
            pa, pb = vertex_parents(fi2, hist)
            tools = run_bind(node, td, fi2, pa, pb)
            worst, missing, covered = 0.0, 0, 0
            for name, t in regions.items():
                w0 = np.zeros(len(U))
                w0[t["idx"]] = t["w"]
                expected = subdivide_weights(w0, hist)[fi2]
                got = dense(tools[name], len(fi2))
                err = float(np.abs(got - expected).max())
                worst = max(worst, err)
                missing += int(((expected > 1e-9) & (got == 0)).sum())
                covered += int((got > 0).sum())
                if err > 1e-5:
                    bad += 1
                    print(f"  KALDI {name}: en büyük ağırlık farkı {err:.2e}")
            ok = worst <= 1e-5 and missing == 0
            print(f"{iters} tur: {len(fi2)} köşe, en büyük ağırlık farkı {worst:.1e}, eksik köşe {missing}, "
                  f"araçlarda toplam {covered} ağırlıklı köşe -> {'GEÇTİ' if ok else 'KALDI'}")
            if not ok:
                bad += 1
    print("SONUÇ:", "GEÇTİ" if not bad else "KALDI")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
