#!/usr/bin/env python
"""FLAME kurulum yardımcısı (K4). İki dosyayı elle indirdikten sonra gerisini tek komutla yapar.

SİZİN İNDİRMENİZ GEREKEN (hesap ve lisans onayı gerektirdiği için otomatik indirilmez):
  https://flame.is.tue.mpg.de  ->  kayıt/giriş  ->  Downloads:
    1) FLAME 2023 Open modeli (zip, içinde .pkl)
    2) MediaPipe landmark embedding (zip, içinde .npz)
  İkisini de Downloads klasörüne bırakmanız yeter (açmanıza gerek yok).

Kullanım (repo kökünden):
  python tests/setup_flame.py                       # Downloads içindeki son 7 günün flame/embedding dosyalarını bulur
  python tests/setup_flame.py --src C:\\yol\\flame.zip C:\\yol\\emb.zip   # dosyaları kendiniz gösterin (zip, klasör, .pkl, .npz)
  python tests/setup_flame.py --check               # yalnız durumu gösterir, hiçbir şey yazmaz

Üretir: assets/flame/flame.npz, assets/flame/mediapipe_landmark_embedding.npz, contract/mp2flame.npz (hepsi gitignore'da).
Güvenlik: .pkl dosyaları açılırken kod çalıştırabilir; yalnız resmi FLAME sitesinden indirdiğiniz dosyayı verin.
Çıkış kodu: 0 = kurulum tamam, 1 = eksik/hatalı dosya, 2 = kullanım hatası.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
EMB_KEYS = {"landmark_indices", "lmk_face_idx", "lmk_b_coords"}
N_FLAME = 5023


def safe_extract(zpath: Path, dest: Path) -> int:
    """Zip-slip korumalı açma. -> açılan dosya sayısı."""
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if dest.resolve() not in target.parents and target != dest.resolve():
                raise ValueError(f"güvensiz zip girdisi: {m.filename}")
            if m.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def default_sources(downloads: Path, days: int) -> list[Path]:
    """Downloads içinde son `days` günde değişmiş flame/embedding/mediapipe adlı zip, pkl, npz dosyaları."""
    if not downloads.is_dir():
        return []
    cutoff = time.time() - days * 86400
    out = []
    for p in downloads.iterdir():
        if p.is_file() and p.suffix.lower() in (".zip", ".pkl", ".npz") and p.stat().st_mtime >= cutoff \
                and re.search(r"flame|embedding|mediapipe|landmark", p.name, re.I):
            out.append(p)
    return sorted(out, key=lambda p: p.stat().st_mtime, reverse=True)


def collect(sources: list[Path], work: Path) -> tuple[list[Path], list[Path], list[str]]:
    """Kaynakları aç/tara. -> (pkl adayları, embedding .npz adayları, notlar)"""
    notes, files = [], []
    for s in sources:
        if s.is_dir():
            files += [p for p in s.rglob("*") if p.is_file()]
        elif s.suffix.lower() == ".zip":
            d = work / re.sub(r"\W+", "_", s.stem)
            try:
                notes.append(f"{s.name}: {safe_extract(s, d)} dosya açıldı")
            except (zipfile.BadZipFile, ValueError) as e:
                notes.append(f"{s.name}: açılamadı ({e})")
                continue
            files += [p for p in d.rglob("*") if p.is_file()]
        elif s.is_file():
            files.append(s)
    pkls, embs = [], []
    for p in files:
        if "__MACOSX" in p.parts or p.name.startswith("._"):      # Mac'ten gelen kaynak çatalı çöpü
            continue
        low = p.name.lower()
        if low.endswith(".pkl") and "flame" in low and not re.search(r"mask|texture|embedding", low):
            pkls.append(p)
        elif low.endswith(".npz"):
            try:
                with np.load(p, allow_pickle=False) as d:
                    if EMB_KEYS <= set(d.files):
                        embs.append(p)
            except Exception:  # noqa: BLE001 - bozuk/alakasız npz'yi atla
                pass

    def rank(p: Path) -> tuple:       # flame2023.pkl, sonra diğerleri, en son *_no_jaw
        n = p.name.lower()
        return ("no_jaw" in n, "2023" not in n, n)
    return sorted(pkls, key=rank), embs, notes


def convert(pkl: Path, dst: Path) -> tuple[bool, str]:
    from geometry import convert_flame
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            convert_flame.main(str(pkl), str(dst))
        with np.load(dst, allow_pickle=False) as d:
            miss = [k for k in ("v_template", "shapedirs", "f") if k not in d.files]
            if miss:
                return False, f"anahtar yok: {miss}"
            vt, sd, f = d["v_template"].shape, d["shapedirs"].shape, d["f"].shape
        if vt != (N_FLAME, 3) or len(sd) != 3 or sd[0] != N_FLAME or sd[2] < 300:
            return False, f"beklenmeyen boyut: v_template {vt}, shapedirs {sd}, f {f} (beklenen (5023,3), (5023,3,>=300))"
        return True, f"v_template {vt}, shapedirs {sd}, f {f}"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e)[:120]}"


def status(assets: Path, contract: Path) -> dict:
    items = {"flame.npz": assets / "flame.npz", "mp2flame.npz": contract,
             "face_landmarker.task": REPO / "assets" / "face_landmarker.task"}
    return {k: p.is_file() for k, p in items.items()}


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", nargs="+", type=Path, help="zip, klasör, .pkl veya .npz (verilmezse Downloads taranır)")
    ap.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, default=REPO / "assets" / "flame", help=argparse.SUPPRESS)
    ap.add_argument("--contract-out", type=Path, default=REPO / "contract" / "mp2flame.npz", help=argparse.SUPPRESS)
    ap.add_argument("--force", action="store_true", help="var olan dosyaların üzerine yaz")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)

    st = status(a.out_dir, a.contract_out)
    print("Mevcut durum: " + ", ".join(f"{k} {'VAR' if v else 'YOK'}" for k, v in st.items()))
    if a.check:
        return 0 if all(st.values()) else 1
    if st["flame.npz"] and st["mp2flame.npz"] and not a.force:
        print("flame.npz ve mp2flame.npz zaten var. Yeniden kurmak için --force verin.")
        return 0

    sources = a.src or default_sources(a.downloads, a.days)
    if not sources:
        print(f"\nKaynak bulunamadı ({a.downloads}, son {a.days} gün; adında flame/embedding/mediapipe geçen zip, pkl, npz).")
        print("\nİndirmeniz gereken (hesap ve lisans onayı gerektirdiği için otomatik indirilemez):\n"
              "  https://flame.is.tue.mpg.de -> kayıt/giriş -> Downloads:\n"
              "    1) FLAME 2023 Open modeli (zip)   2) MediaPipe landmark embedding (zip)\n"
              "  İkisini Downloads klasörüne bırakıp bu komutu tekrar çalıştırın (veya --src ile yol verin).")
        return 1
    print("Kaynaklar: " + ", ".join(p.name for p in sources))

    with tempfile.TemporaryDirectory(prefix="setup_flame_") as td:
        work = Path(td)
        pkls, embs, notes = collect(sources, work)
        for n in notes:
            print("  " + n)
        print(f"Bulunan: {len(pkls)} FLAME .pkl adayı, {len(embs)} MediaPipe embedding .npz")
        problems = []
        if not pkls:
            problems.append("FLAME 2023 Open .pkl bulunamadı (zip içinde flame2023.pkl beklenir)")
        if not embs:
            problems.append("MediaPipe landmark embedding .npz bulunamadı (anahtarlar: " + ", ".join(sorted(EMB_KEYS)) + ")")
        if problems:
            print("\nEKSİK:\n  - " + "\n  - ".join(problems))
            return 1

        flame_tmp = work / "flame.npz"
        chosen = None
        for p in pkls:
            ok, msg = convert(p, flame_tmp)
            print(f"  {p.name}: {'tamam' if ok else 'REDDEDİLDİ'} ({msg})")
            if ok:
                chosen = p
                break
        if not chosen:
            print("\nHiçbir .pkl beklenen FLAME 2023 biçiminde değil.")
            return 1

        out_mp = work / "mp2flame.npz"
        r = subprocess.run([sys.executable, str(REPO / "geometry" / "make_mp2flame.py"), str(embs[0]),
                            str(flame_tmp), str(out_mp)], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if r.returncode != 0:
            print("\nmp2flame üretilemedi:\n" + (r.stderr or r.stdout)[-400:])
            return 1
        print("  mp2flame: " + " | ".join(l.strip() for l in r.stdout.splitlines()[:5]))
        warn = []
        m4x = re.search(r"mp4 x.*?:\s*(-?[\d.]+)\s*mm", r.stdout)
        hgt = re.search(r"burun yüksekliği.*?:\s*(-?[\d.]+)\s*mm", r.stdout)
        if m4x and abs(float(m4x.group(1))) > 5:
            warn.append(f"burun ucu orta hattan {m4x.group(1)} mm uzakta (≈0 beklenir)")
        if hgt and not (10 <= float(hgt.group(1)) <= 50):
            warn.append(f"burun yüksekliği {hgt.group(1)} mm (10-50 beklenir)")

        a.out_dir.mkdir(parents=True, exist_ok=True)
        for src, dst in ((flame_tmp, a.out_dir / "flame.npz"), (embs[0], a.out_dir / "mediapipe_landmark_embedding.npz"),
                         (out_mp, a.contract_out)):
            if dst.exists() and not a.force:
                print(f"  atlandı (zaten var): {dst.name}")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    print("\nSağlama uyarıları: " + ("; ".join(warn) if warn else "yok"))
    st = status(a.out_dir, a.contract_out)
    print("Sonuç: " + ", ".join(f"{k} {'VAR' if v else 'YOK'}" for k, v in st.items()))
    if a.out_dir == REPO / "assets" / "flame":
        print("Sıradaki: python geometry/test_flame.py   (şablon OBJ'si üretir), sonra tests/start_live.ps1")
    return 0 if all(st.values()) and not warn else (0 if all(st.values()) else 1)


if __name__ == "__main__":
    sys.exit(main())
