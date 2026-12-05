#!/usr/bin/env python
"""Fotoğraf seti kontrolü (K4). docs/foto_seti.md sözleşmesine uyuyor mu?

Kullanım: python tests/check_photo_set.py C:\\hack_data\\photos [--min-people 4]

GİZLİLİK: dosyalar AÇILMAZ, okunmaz, çözülmez. Yalnız klasör/dosya adı, uzantı ve boyut (os.stat) kullanılır.
Ekrana yalnız yuva adı, uzantı ve KB yazılır. Çıkış kodu: 0 = set hazır, 1 = eksik/sorun var, 2 = klasör yok.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REQUIRED = ("front", "right45", "left45")
OPTIONAL = ("right90", "left90")
EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".heic")   # .jfif = JPEG (Windows/WhatsApp kaydı)
MIN_KB, MAX_MB = 30, 25
NAME_OK = re.compile(r"^[a-z0-9_-]+$")
REPO = Path(__file__).resolve().parents[1]


def scan_person(d: Path):
    found, issues = {}, []
    extra = []
    for p in sorted(d.iterdir()):
        if p.is_dir():
            extra.append(p.name + "/")
            continue
        stem, ext = p.stem.lower(), p.suffix.lower()
        if stem in REQUIRED + OPTIONAL and ext in EXTS:
            if stem in found:
                issues.append(f"{stem} birden fazla dosya ({found[stem][0].name}, {p.name})")
            else:
                found[stem] = (p, p.stat().st_size)
        else:
            extra.append(p.name)
    for slot, (p, size) in found.items():
        if size < MIN_KB * 1024:
            issues.append(f"{slot}: çok küçük ({size / 1024:.0f} KB), bozuk veya küçük resim olabilir")
        if size > MAX_MB * 1024 * 1024:
            issues.append(f"{slot}: çok büyük ({size / 1e6:.0f} MB)")
    missing = [s for s in REQUIRED if s not in found]
    return found, missing, extra, issues


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", type=Path, help="kişi klasörlerini içeren klasör (repo dışında)")
    ap.add_argument("--min-people", type=int, default=4)
    a = ap.parse_args(argv)

    root = a.root.resolve()
    if not root.is_dir():
        print(f"Klasör yok: {root}\nOluşturmak için: mkdir {root}")
        return 2
    if root == REPO or REPO in root.parents:
        print("UYARI: klasör repo içinde. Gizlilik kuralı: fotoğraflar repo dışında durur.")
        return 2

    people = sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower() != "bad")
    if not people:
        print(f"{root} içinde kişi klasörü yok. Beklenen: {root}\\<kisi>\\front.jpg ...")
        return 1

    ready = 0
    print(f"{'kişi':<12}{'ön':>10}{'sağ45':>10}{'sol45':>10}{'sağ90':>10}{'sol90':>10}   durum")
    print("-" * 74)
    for d in people:
        found, missing, extra, issues = scan_person(d)
        if not NAME_OK.match(d.name):
            issues.append("klasör adı küçük harf/rakam/_/- olmalı (Türkçe karakter ve boşluk yok)")
        cells = []
        for s in REQUIRED + OPTIONAL:
            cells.append("-" if s not in found else f"{found[s][1] / 1024:.0f}KB{found[s][0].suffix.lower()[1:]}")
        ok = not missing and not issues
        ready += ok
        print(f"{d.name:<12}" + "".join(f"{c:>10}" for c in cells) + f"   {'HAZIR' if ok else 'EKSİK'}")
        if missing:
            print(f"{'':<12}- eksik zorunlu yuva: {', '.join(missing)}")
        for i in issues:
            print(f"{'':<12}- {i}")
        if extra:
            print(f"{'':<12}- tanınmayan dosya (yok sayıldı): {', '.join(extra[:5])}")
    has_90 = sum(1 for d in people if all(s in scan_person(d)[0] for s in OPTIONAL))
    print(f"\n{ready}/{len(people)} kişi hazır (hedef ≥ {a.min_people}); profil (90°) tam olan: {has_90}")
    if ready < a.min_people:
        print(f"Henüz {a.min_people - ready} kişi eksik.")
    heic = any(f[0].suffix.lower() == ".heic" for d in people for f in scan_person(d)[0].values())
    print("HEIC örneği: " + ("var" if heic else "YOK (iPhone'dan en az bir kişi .heic bırakın, pillow-heif yolunu sınar)"))
    bad = root / "bad"
    print(f"Kötü girdi klasörü (bad/): {'var' if bad.is_dir() else 'yok (03.00 işi)'}")
    return 0 if ready >= a.min_people else 1


if __name__ == "__main__":
    sys.exit(main())
