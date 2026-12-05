#!/usr/bin/env python
"""Arayüzün gerçek deformasyon kodunu (web/src/deform.js) mm doğrulamasından geçirir (K4).

Neden: arayüz yalnız ORİJİNAL GLB'yi dışa aktarıyor (web/src/export.js), düzenlenmiş GLB yok. Bu betik,
K3'ün deform.js'ini Node ile (tarayıcısız) çalıştırıp çıkan konumlarla düzenlenmiş GLB üretir ve
tests/check_mm.py'ye ölçtürür: kaydırıcı değeri = gerçek yer değiştirme mi?

Kullanım (repo kökünden):
  python tests/ui_deform_check.py                      # 5023 köşeli yapay şablon (FLAME değil, gerçek yüz yok)
  python tests/ui_deform_check.py --template flame     # gerçek assets/flame/flame.npz (varsa)
  python tests/ui_deform_check.py -v                   # ayrıntılı tablo

Önemli sınır: yapay şablonda köşe numaraları anatomik değildir (nose_regions.json gerçek FLAME köşelerini
gösterir). Ölçüm "kod doğru mu" sorusunu yanıtlar (yön, işaret, simetri, ağırlık = 1), "burun doğru yerde mi"
sorusunu yanıtlamaz; onu gerçek şablon (--template flame) ve gözle kontrol yanıtlar.

Çıkış kodu: 0 = hepsi geçti, 1 = en az biri kaldı, 2 = hazırlık hatası (Node yok, vb.).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
import check_mm  # noqa: E402

REGIONS = REPO / "contract" / "nose_regions.json"
RUNNER = REPO / "tests" / "ui_deform_runner.mjs"


def build_template(kind: str):
    """-> (U (N,3) benzersiz köşeler, flame_idx (M,) GLB köşesi->FLAME). Yapay şablonda orta hatta köşe eklenir."""
    import e2e
    from texture.make_flame_template import unwrap_template
    if kind == "flame":
        p = REPO / "assets" / "flame" / "flame.npz"
        if not p.is_file():
            raise FileNotFoundError("assets/flame/flame.npz yok (README kurulum bölümü)")
        with np.load(p, allow_pickle=False) as d:
            U, f = d["v_template"].astype(np.float32), d["f"].astype(np.int64)
        return U, unwrap_template(U, f)[0]
    U, f = e2e.fake_flame_template()
    regions = json.loads(REGIONS.read_text(encoding="utf-8"))
    # Genişlik araçlarının bölgesinde her 9 köşeden birini orta hatta (x=0) çek: deform.js orta hattı kaydırırsa yakalansın.
    wide = sorted({i for t in regions["tools"].values() if t["type"] == "width" for i in t["idx"]})
    U = U.copy()
    U[wide[::9], 0] = 0.0
    return U, unwrap_template(U, f)[0]


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--template", choices=("fake5023", "flame"), default="fake5023")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    node = shutil.which("node")
    if not node:
        print("Node bulunamadı (node.js gerekli).")
        return 2
    if not REGIONS.is_file():
        print("contract/nose_regions.json yok.")
        return 2

    try:
        U, flame_idx = build_template(a.template)
    except (FileNotFoundError, ValueError) as e:
        print(f"Şablon hazırlanamadı: {e}")
        return 2
    regions = json.loads(REGIONS.read_text(encoding="utf-8"))
    tools = check_mm.load_regions(REGIONS)
    base = U[flame_idx].astype(np.float32)                                     # GLB köşe sırası
    anchors = {k: U[int(v)].tolist() for k, v in regions["anchors"].items()}   # sunucunun verdiği gibi (fit.verts[index])

    cases, labels = [], []
    for n, t in tools.items():
        for v in (t.vmin, t.vmax):
            cases.append({n: v})
            labels.append(f"{n} = {v:+g} {t.unit}")
    cases.append({n: (t.vmin + t.vmax) / 2 for n, t in tools.items()})
    labels.append("tüm araçlar birlikte (orta değerler)")

    with tempfile.TemporaryDirectory(prefix="ui_deform_") as td:
        td = Path(td)
        (td / "in.json").write_text(json.dumps({
            "regions": str(REGIONS), "base": base.reshape(-1).tolist(), "flame_idx": flame_idx.tolist(),
            "anchors": anchors, "cases": cases}), encoding="utf-8")
        r = subprocess.run([node, str(RUNNER), str(td / "in.json"), str(td / "out.json")],
                           capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            print("Node köprüsü hata verdi:\n" + (r.stderr or r.stdout)[-800:])
            return 2
        outs = json.loads((td / "out.json").read_text(encoding="utf-8"))["out"]
        print(f"Şablon: {a.template} ({len(U)} köşe, GLB {len(base)} köşe). Node: {r.stdout.strip()}")

        base_p = td / "base.glb"
        check_mm._write_glb(base_p, U, flame_idx)
        bad = 0
        print(f"\n{'durum':<46}{'sonuç':>8}  not")
        print("-" * 100)
        for i, (case, label) in enumerate(zip(cases, labels)):
            edited = np.asarray(outs[i], dtype=np.float32).reshape(-1, 3)
            ed_p = td / f"ed_{i}.glb"
            check_mm._write_glb(ed_p, U, flame_idx, extra=edited - base)
            ch_p = td / f"ch_{i}.json"
            ch_p.write_text(json.dumps({"tools": [
                {"name": n, "label": n, "value": v, "unit": tools[n].unit} for n, v in case.items()]}), encoding="utf-8")
            rep = check_mm.run_check(base_p, ed_p, ch_p, REGIONS)
            fails = [x for x in rep["tools"] if x["status"] == check_mm.KAL and x["name"] in case]
            gen_fail = [g for g in rep["general"] if g["status"] == check_mm.KAL]
            ok = not fails and not gen_fail
            bad += (not ok)
            note = "; ".join(f"{f['name']}: " + " | ".join(m for m in f["notes"] if not m.startswith("örtüşen"))
                             for f in fails)
            if gen_fail:
                note += (" " if note else "") + ", ".join(f"{g['name']} {g['value_mm']:.2f} mm" for g in gen_fail)
            if not ok or a.verbose:
                print(f"{label:<46}{check_mm.GEC if ok else check_mm.KAL:>8}  {note[:150]}")
        total = len(cases)
        print(f"\nSONUÇ: {check_mm.GEC if not bad else check_mm.KAL}  ({total - bad}/{total} durum, K3'ün deform.js'i)")
        if bad:
            print("NOT: KALDI = arayüzün gerçekten uyguladığı yer değiştirme PLAN 1.6 ile uyuşmuyor. "
                  "Ayrıntı için -v.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
