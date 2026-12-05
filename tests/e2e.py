#!/usr/bin/env python
"""Uçtan uca test (K4): FastAPI sunucusunun PLAN.md bölüm 3 sözleşmesine uyduğunu sınar.

Kullanım (repo kökünden):
  python tests/e2e.py --spawn                      # sunucuyu kendisi açar, sınar, kapatır (sahte yanıt dönse de çalışır)
  python tests/e2e.py --url http://127.0.0.1:8000  # çalışan sunucuyu sınar
  python tests/e2e.py --spawn --photos C:\\hack_data\\ali   # ayrıca gerçek set: front/right45/left45 (.jpg/.jpeg/.heic/.png)

İki aşama (--stage http|pipeline|all, varsayılan all):
  http      sunucu sözleşmesi (yukarıdaki komutlar)
  pipeline  FitResult -> doku -> GLB, sunucusuz. K2'nin gerçek texture.* koduyla çalışır.
    python tests/e2e.py --stage pipeline                       # hızlı: küre şablonu, yapay kameralar
    python tests/e2e.py --stage pipeline --template fake5023   # 5023 köşeli yapay FLAME benzeri şablon
    python tests/e2e.py --stage pipeline --template flame      # gerçek assets/flame/flame.npz
    python tests/e2e.py --stage pipeline --template flame --fit geometry.fit:fit --photos C:\\hack_data\\photos\\ali
      --fit modül:fonksiyon  fonksiyon(images: dict[yuva, RGB uint8 dizi]) -> FitResult benzeri nesne
                             (.verts, .cams, .images). K1'in oturtması hazır olunca buraya bağlanır.

Çıkış kodu: 0 = hepsi geçti, 1 = en az biri kaldı, 2 = sunucuya ulaşılamadı.

Gizlilik (CLAUDE.md): varsayılan testler yapay görüntü kullanır, gerçek yüz yok.
--photos verilirse dosyalar yalnız sunucuya bayt olarak gönderilir; açılmaz, gösterilmez.
Ekrana yalnız sayı ve uyarı metni basılır. Sunucuyu --spawn ile açarken üretilen modeller
geçici klasöre (HACK_DATA_DIR) yazılır ve test sonunda silinir.

Bağımlılık: yalnız standart kütüphane + numpy + opencv (yapay görüntü için). Sunucu için K2'nin gereksinimleri.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np
from dataclasses import dataclass, field
import importlib
import inspect

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))                    # texture.* ve geometry.* için
sys.path.insert(0, str(REPO / "tests"))          # check_mm
SLOTS = ("front", "right45", "left45", "right90", "left90")
REQUIRED = ("front", "right45", "left45")
ANCHORS = ("nasion", "rhinion", "pronasale", "subnasale", "alar_l", "alar_r")
SECONDS = ("check", "fit", "nose", "texture", "glb", "total")
GEC, KAL, ATL = "GEÇTİ", "KALDI", "ATLANDI"
LIMIT_HARD_S = 600     # PLAN: 10 dakikayı aşan model puan kaybettirir
LIMIT_GOAL_S = 60      # PLAN M3 hedefi


# --------------------------------------------------------------------------- HTTP (yalnız stdlib)

def multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    """fields: {ad: str}, files: {ad: (dosyaadı, bayt, tür)} -> (gövde, content-type)."""
    b = uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (fn, data, ct) in files.items():
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
                   f'Content-Type: {ct}\r\n\r\n'.encode() + data + b"\r\n")
    out.append(f"--{b}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={b}"


def request(url: str, fields=None, files=None, timeout=660):
    """-> (durum_kodu, gövde_bayt, süre_sn). Bağlantı hatasında ConnectionError."""
    data = headers = None
    if fields is not None or files is not None:
        data, ctype = multipart(fields or {}, files or {})
        headers = {"Content-Type": ctype}
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read(), time.perf_counter() - t0
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        raise ConnectionError(str(e)) from e


def as_json(body: bytes):
    try:
        return json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


# --------------------------------------------------------------------------- yapay görüntüler

def synthetic_jpg(seed: int, size=(900, 700), kind="pattern") -> bytes:
    """Yüz içermeyen yapay görüntü: renk geçişi + daireler + gürültü."""
    rng = np.random.default_rng(seed)
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([(xx / w * 255), (yy / h * 255), ((xx + yy) / (w + h) * 255)], -1).astype(np.uint8)
    for _ in range(12):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(img, c, int(rng.integers(20, 120)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    if kind == "dark":
        img = (img * 0.05).astype(np.uint8)
    elif kind == "blur":
        img = cv2.GaussianBlur(img, (0, 0), 25)
    elif kind == "noise":
        img = np.clip(img + rng.normal(0, 40, img.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return enc.tobytes()


# --------------------------------------------------------------------------- sınama çerçevesi

class Runner:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.rows: list[tuple[str, str, str]] = []
        self.mock = False
        self.timings: dict = {}

    def record(self, name: str, ok: bool | None, detail: str = ""):
        status = ATL if ok is None else (GEC if ok else KAL)
        self.rows.append((name, status, detail))
        print(f"  [{status:<8}] {name}" + (f"  — {detail}" if detail else ""))

    def case(self, name: str, fn):
        """fn() -> (ok, detail). İstisna = KALDI (test çökmez, sonraki teste geçer)."""
        try:
            ok, detail = fn()
        except ConnectionError as e:
            ok, detail = False, f"bağlantı koptu: {e}"
        except Exception as e:  # noqa: BLE001 - test betiği hiçbir durumda çökmemeli
            ok, detail = False, f"beklenmeyen hata: {type(e).__name__}: {e}"
        self.record(name, ok, detail)

    def post(self, path, fields=None, files=None):
        return request(self.base + path, fields or {}, files or {})


def check_schema(j) -> list[str]:
    errs = []
    if not isinstance(j, dict):
        return ["yanıt JSON nesnesi değil"]
    if not isinstance(j.get("ok"), bool):
        errs.append("ok bool değil")
    w = j.get("warnings")
    if not isinstance(w, list) or not all(isinstance(x, str) for x in w):
        errs.append("warnings metin listesi değil")
    if j.get("ok") is False:
        # Yüz bulunamadı gibi durumlarda yuva/yaw bilinmez (null); ama kullanıcıya neden gösterilmeli.
        if j.get("slot_detected") not in SLOTS + (None,):
            errs.append(f"slot_detected geçersiz: {j.get('slot_detected')!r}")
        if j.get("yaw") is not None and not isinstance(j.get("yaw"), (int, float)):
            errs.append("yaw sayı veya null olmalı")
        if not w:
            errs.append("ok=false iken warnings boş (kullanıcıya neden gösterilemez)")
    else:
        if j.get("slot_detected") not in SLOTS:
            errs.append(f"slot_detected geçersiz: {j.get('slot_detected')!r}")
        if not isinstance(j.get("yaw"), (int, float)):
            errs.append("yaw sayı değil")
    return errs


def reconstruct_schema(j) -> list[str]:
    if not isinstance(j, dict):
        return ["yanıt JSON nesnesi değil"]
    errs = []
    if not isinstance(j.get("model_url"), str) or not j["model_url"].endswith(".glb"):
        errs.append("model_url .glb ile bitmeli")
    a = j.get("anchors")
    if not isinstance(a, dict) or set(a) != set(ANCHORS):
        errs.append(f"anchors anahtarları {sorted(ANCHORS)} olmalı")
    else:
        for k, v in a.items():
            if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)):
                errs.append(f"anchors.{k} 3 sayı olmalı")
    s = j.get("seconds")
    if not isinstance(s, dict) or set(s) != set(SECONDS):
        errs.append(f"seconds anahtarları {sorted(SECONDS)} olmalı")
    elif not all(isinstance(v, (int, float)) and v >= 0 for v in s.values()):
        errs.append("seconds değerleri negatif olmayan sayı olmalı")
    w = j.get("warnings")
    if not isinstance(w, list) or not all(isinstance(x, str) for x in w):
        errs.append("warnings metin listesi değil")
    return errs


def flame5023_summary(blob: bytes):
    """GLB tam 5023 FLAME köşesi taşıyorsa check_mm ile okur (dikiş farkı 0 olmalı). -> (ok, metin) veya None."""
    import check_mm
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.glb"
        p.write_bytes(blob)
        try:
            m = check_mm.load_flame_verts(p)
        except check_mm.InputError:
            return None                                   # küre/yapay model: 5023 köşe yok
        return m.seam_mm <= 0.01, f"check_mm okudu: 5023 FLAME köşesi, {m.n_glb} GLB köşesi, dikiş {m.seam_mm:.3f} mm"


def glb_summary(blob: bytes) -> tuple[bool, str]:
    """GLB sihirli sayı + _FLAME_IDX özniteliği. Geçici dosya üzerinden pygltflib."""
    if blob[:4] != b"glTF":
        return False, "GLB başlığı yok"
    import pygltflib
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.glb"
        p.write_bytes(blob)
        g = pygltflib.GLTF2().load(str(p))
    prims = [pr for m in g.meshes for pr in m.primitives]
    if not prims:
        return False, "mesh yok"
    a = prims[0].attributes
    miss = [n for n in ("POSITION", "NORMAL", "TEXCOORD_0") if getattr(a, n, None) is None]
    if getattr(a, "_FLAME_IDX", None) is None:
        miss.append("_FLAME_IDX")
    n = g.accessors[a.POSITION].count
    return (not miss), (f"{n} köşe" + (f", eksik: {', '.join(miss)}" if miss else ""))


# --------------------------------------------------------------------------- testler

def run_all(r: Runner, photos: Path | None) -> None:
    print("\nSözleşme testleri (yapay görüntü, gerçek yüz yok)")
    img = synthetic_jpg(1)

    def t_check_schema():
        outs = []
        for s in SLOTS:
            st, body, _ = r.post("/api/check", {"slot": s}, {"image": ("a.jpg", img, "image/jpeg")})
            j = as_json(body)
            errs = [f"{s}: HTTP {st}"] if st != 200 else [f"{s}: {e}" for e in check_schema(j)]
            outs += errs
            if j and any("Sahte" in w for w in j.get("warnings", [])):
                r.mock = True
        return (not outs), "; ".join(outs) or "5 yuva için şema doğru"
    r.case("/api/check şeması (5 yuva)", t_check_schema)

    def t_check_bad_slot():
        st, body, _ = r.post("/api/check", {"slot": "tavan"}, {"image": ("a.jpg", img, "image/jpeg")})
        return (400 <= st < 500), f"HTTP {st}"
    r.case("/api/check geçersiz yuva -> 4xx", t_check_bad_slot)

    def t_check_empty():
        st, body, _ = r.post("/api/check", {"slot": "front"}, {"image": ("a.jpg", b"", "image/jpeg")})
        j = as_json(body)
        ok = st < 500 and j is not None
        return ok, f"HTTP {st}" + ("" if j is not None else ", JSON değil")
    r.case("/api/check boş dosya -> 500 değil, JSON", t_check_empty)

    def t_check_garbage():
        st, body, _ = r.post("/api/check", {"slot": "front"},
                             {"image": ("a.jpg", b"bu bir fotograf degil\n" * 50, "image/jpeg")})
        j = as_json(body)
        return (st < 500 and j is not None), f"HTTP {st}" + ("" if j is not None else ", JSON değil")
    r.case("/api/check fotoğraf olmayan dosya -> 500 değil, JSON", t_check_garbage)

    def t_check_noface():
        st, body, _ = r.post("/api/check", {"slot": "front"}, {"image": ("a.jpg", img, "image/jpeg")})
        j = as_json(body) or {}
        if r.mock:
            return None, "sahte sunucu: yüz denetimi henüz yok"
        ok = st == 200 and j.get("ok") is False and bool(j.get("warnings"))
        return ok, f"ok={j.get('ok')}, uyarı={j.get('warnings')}"
    r.case("/api/check yüzsüz görüntü -> ok=false + uyarı", t_check_noface)

    rec: dict = {}

    def t_reconstruct():
        files = {s: (f"{s}.jpg", synthetic_jpg(10 + i), "image/jpeg") for i, s in enumerate(REQUIRED)}
        st, body, sec = r.post("/api/reconstruct", {}, files)
        j = as_json(body)
        if st == 422 and not r.mock:
            # Gerçek sunucu yüzsüz yapay görüntüyü reddeder (doğru davranış); model testleri --photos ile yapılır.
            detail = (j or {}).get("detail", "") if isinstance(j, dict) else ""
            return True, f"gerçek sunucu yüzsüz görüntüyü 422 ile reddetti (beklenen): {detail[:60]}"
        if st != 200:
            return False, f"HTTP {st}: {body[:120]!r}"
        errs = reconstruct_schema(j)
        rec["json"], rec["wall"] = j, sec
        return (not errs), "; ".join(errs) or f"istemci süresi {sec:.2f} sn"
    r.case("/api/reconstruct şeması (3 zorunlu fotoğraf)", t_reconstruct)

    def t_missing():
        st, body, _ = r.post("/api/reconstruct", {}, {"front": ("f.jpg", img, "image/jpeg")})
        return (400 <= st < 500), f"HTTP {st}"
    r.case("/api/reconstruct eksik yuvalar -> 4xx", t_missing)

    def t_garbage_reconstruct():
        files = {s: (f"{s}.jpg", b"x" * 100, "image/jpeg") for s in REQUIRED}
        st, body, _ = r.post("/api/reconstruct", {}, files)
        return st < 500, f"HTTP {st}"
    r.case("/api/reconstruct bozuk dosyalar -> 500 değil", t_garbage_reconstruct)

    def model_checks(j, tag=""):
        """Üretilen modeli indirir ve doğrular; yapay görüntü (sahte sunucu) ve gerçek fotoğraf (gerçek sunucu) için ortak."""
        def t_model_download():
            if not j:
                return None, "reconstruct başarısız olduğu için atlandı"
            st, blob, _ = request(r.base + j["model_url"])
            if st != 200:
                return False, f"HTTP {st}"
            ok, d = glb_summary(blob)
            extra = flame5023_summary(blob)
            if extra:
                ok = ok and extra[0]
                d += "; " + extra[1]
            return ok, f"{len(blob) / 1e6:.2f} MB, {d}"
        r.case("model_url indirilir ve GLB (konum, normal, UV, _FLAME_IDX)" + tag, t_model_download)

        def t_time():
            if not j:
                return None, "reconstruct başarısız olduğu için atlandı"
            total = j["seconds"]["total"]
            r.timings["total"] = total
            if total > LIMIT_HARD_S:
                return False, f"total {total:.1f} sn > {LIMIT_HARD_S} sn (10 dk kuralı)"
            note = "" if total <= LIMIT_GOAL_S else f" (hedef {LIMIT_GOAL_S} sn'nin üstünde)"
            return True, f"total {total:.2f} sn{note}"
        r.case("süre: total < 10 dk (hedef < 60 sn)" + tag, t_time)

    model_checks(rec.get("json"))

    if photos:
        print(f"\nGerçek set: {photos.name}  (dosyalar yalnız gönderilir, açılmaz)")
        run_photos(r, photos, model_checks)
    else:
        r.record("gerçek fotoğraf seti", None, "--photos verilmedi")


def find_photo(d: Path, slot: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".JPG", ".jfif", ".JFIF", ".heic", ".HEIC", ".png"):
        p = d / f"{slot}{ext}"
        if p.is_file():
            return p
    return None


def run_photos(r: Runner, d: Path, model_checks=None) -> None:
    ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".jfif": "image/jpeg", ".png": "image/png", ".heic": "image/heic"}
    found = {s: find_photo(d, s) for s in SLOTS}
    miss = [s for s in REQUIRED if not found[s]]
    if miss:
        r.record("gerçek set: zorunlu dosyalar", False, f"eksik: {', '.join(miss)}")
        return

    def payload(s):
        p = found[s]
        return (p.name, p.read_bytes(), ctype.get(p.suffix.lower(), "application/octet-stream"))

    def t_checks():
        outs, bad = [], 0
        for s in SLOTS:
            if not found[s]:
                continue
            st, body, sec = r.post("/api/check", {"slot": s}, {"image": payload(s)})
            j = as_json(body) or {}
            bad += st != 200 or bool(check_schema(j))
            outs.append(f"{s}: ok={j.get('ok')} slot={j.get('slot_detected')} yaw={j.get('yaw')} "
                        f"uyarı={len(j.get('warnings', []))} {sec:.1f}sn")
        print("      " + "\n      ".join(outs))
        return bad == 0, f"{len(outs)} yuva denendi"
    r.case("gerçek set: /api/check", t_checks)

    photo: dict = {}

    def t_rec():
        files = {s: payload(s) for s in SLOTS if found[s]}
        st, body, sec = r.post("/api/reconstruct", {}, files)
        j = as_json(body)
        if st != 200:
            return False, f"HTTP {st}"
        errs = reconstruct_schema(j)
        photo["json"] = j
        sc = j.get("seconds", {})
        print("      aşamalar (sn): " + ", ".join(f"{k}={v}" for k, v in sc.items()))
        print(f"      uyarılar: {j.get('warnings')}")
        verdict = "" if sc.get("total", 0) <= LIMIT_GOAL_S else f" — hedef {LIMIT_GOAL_S} sn aşıldı"
        return (not errs) and sc.get("total", 1e9) <= LIMIT_HARD_S, (
            "; ".join(errs) or f"total {sc.get('total')} sn, istemci {sec:.1f} sn{verdict}")
    r.case("gerçek set: /api/reconstruct", t_rec)
    if model_checks and photo.get("json"):
        model_checks(photo["json"], " (gerçek set)")


# --------------------------------------------------------------------------- FitResult hattı (sunucusuz)
# PLAN bölüm 3, K1 -> K2:  FitResult { verts float32 (5023,3) metre kanonik poz;
#                                      cams list[{view, R(3x3), t(3), s, img_wh}];  images dict[view] RGB uint8 }

PIPE_VIEWS = ("front", "right45", "left45")      # doku önceliği: ön, sonra çaprazlar
PIPE_LIMIT_S = 60


@dataclass
class FitResult:
    """PLAN'daki biçim. K1'in kendi sınıfı gelince --fit onun nesnesini de kabul eder (aynı alan adları)."""
    verts: np.ndarray
    cams: list
    images: dict = field(default_factory=dict)


def validate_fit(fit, n_expected: int | None = None) -> list[str]:
    """K1 -> K2 sözleşmesi. Boş liste = geçerli."""
    errs = []
    v = np.asarray(getattr(fit, "verts", None))
    if v.ndim != 2 or v.shape[1:] != (3,) or not v.size:
        return [f"verts (N,3) olmalı, geldi {v.shape}"]
    if n_expected and len(v) != n_expected:
        errs.append(f"verts {len(v)} köşe, beklenen {n_expected}")
    if not np.isfinite(v).all():
        errs.append("verts sonlu değil (NaN/inf)")
    else:
        ext = v.max(0) - v.min(0)
        if not (0.10 <= ext.max() <= 0.40):
            errs.append(f"verts en büyük boyut {ext.max():.3f} m; metre biriminde 0,10-0,40 beklenir "
                        "(mm veya cm olarak mı verilmiş?)")
    cams = getattr(fit, "cams", None)
    images = getattr(fit, "images", None) or {}
    if not cams:
        return errs + ["cams boş"]
    seen = set()
    for c in cams:
        view = c.get("view")
        seen.add(view)
        if view not in SLOTS:
            errs.append(f"cam view geçersiz: {view!r}")
            continue
        R = np.asarray(c.get("R", []), dtype=float)
        t = np.asarray(c.get("t", []), dtype=float)
        s = c.get("s")
        wh = c.get("img_wh")
        if R.shape != (3, 3) or not np.isfinite(R).all():
            errs.append(f"{view}: R (3,3) sonlu olmalı")
        elif np.abs(R @ R.T - np.eye(3)).max() > 1e-3 or abs(np.linalg.det(R) - 1) > 1e-3:
            errs.append(f"{view}: R dönüş matrisi değil (R·R^T != I veya det != 1)")
        if t.shape != (3,) or not np.isfinite(t).all():
            errs.append(f"{view}: t (3,) sonlu olmalı")
        if not (isinstance(s, (int, float, np.integer, np.floating)) and np.isfinite(s) and s > 0):
            errs.append(f"{view}: s pozitif sayı olmalı (piksel/metre)")
        if not (isinstance(wh, (list, tuple)) and len(wh) == 2 and all(isinstance(x, (int, np.integer)) and x > 0 for x in wh)):
            errs.append(f"{view}: img_wh (genişlik, yükseklik) pozitif tamsayı olmalı")
        elif view in images:
            h, w = np.asarray(images[view]).shape[:2]
            if (w, h) != tuple(wh):
                errs.append(f"{view}: img_wh {tuple(wh)} ama görüntü {(w, h)}")
        if (t.shape == (3,) and isinstance(wh, (list, tuple)) and len(wh) == 2 and np.isfinite(t).all()
                and not (0.1 * wh[0] <= t[0] <= 0.9 * wh[0] and 0.1 * wh[1] <= t[1] <= 0.9 * wh[1])):
            errs.append(f"{view}: t=({t[0]:.4g}, {t[1]:.4g}) görüntünün {tuple(wh)} ortasında değil; t PİKSEL olmalı "
                        "(modelin orijininin görüntüdeki konumu), metre değil")
    for view in PIPE_VIEWS:
        if view not in seen:
            errs.append(f"zorunlu görünüm yok: {view}")
        elif view not in images:
            errs.append(f"{view}: images içinde görüntü yok")
        else:
            im = np.asarray(images[view])
            if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
                errs.append(f"{view}: görüntü RGB uint8 (H,W,3) olmalı")
    return errs


def cam_to_texture_args(cam: dict) -> dict:
    """K1'in kamerası (geometry/fit.py başlığı) -> K2'nin project_texture argümanları.

    K1:  c = R @ X;  u = s·c[0] + t[0];  v = −s·c[1] + t[1]   (t = PİKSEL, t[2] = 0, kullanılmaz)
    K2:  piksel = (X @ rotation.T)[:, :2] · [scale, −scale] + offset
    Yani rotation = R, scale = s, offset = [t[0], t[1]]. İki taraf zaten aynı: dönüşüm yalnız ad değiştirir.
    (İlk sürümde t'yi metre sanmıştım; K1'in kodu okununca düzeltildi. validate_fit artık bunu yakalar.)
    """
    t = np.asarray(cam["t"], dtype=float)
    return {"rotation": np.asarray(cam["R"], dtype=np.float32), "scale": float(cam["s"]),
            "offset": np.array([t[0], t[1]], dtype=np.float32)}


def fake_flame_template(n: int = 5023, seed: int = 0):
    """FLAME ile aynı köşe sayısında yapay kafa (elipsoid); gerçek yüz/FLAME verisi değildir."""
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    faces = ConvexHull(p).simplices.copy()
    a, b, c = p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]]
    inward = (np.cross(b - a, c - a) * (a + b + c)).sum(1) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    if len(np.unique(faces)) != n:
        raise RuntimeError("yapay şablonda bazı köşeler üçgen dışında kaldı")
    return (p * np.array([0.075, 0.10, 0.09])).astype(np.float32), faces.astype(np.int64)


def load_template(kind: str):
    """-> (benzersiz köşeler U (N,3), glb_verts, seam_faces, uv, flame_idx, açıklama)"""
    if kind == "sphere":
        from texture.make_test_glb import make_uv_sphere
        gv, faces, uv, idx = make_uv_sphere(radius=0.09)
        U = np.zeros((int(idx.max()) + 1, 3), dtype=np.float32)
        U[idx] = gv
        return U, gv.astype(np.float32), faces, uv, idx, "küre (yapay, FLAME değil)"
    from texture.make_flame_template import unwrap_template
    if kind == "flame":
        p = REPO / "assets" / "flame" / "flame.npz"
        if not p.is_file():
            raise FileNotFoundError("assets/flame/flame.npz yok (K1'den alın veya README kurulum adımlarını izleyin)")
        with np.load(p, allow_pickle=False) as d:
            U, f = d["v_template"].astype(np.float32), d["f"].astype(np.int64)
        label = "gerçek FLAME şablonu"
    else:
        U, f = fake_flame_template()
        label = "yapay 5023 köşeli şablon (FLAME değil)"
    idx, seam_faces, uv = unwrap_template(U, f)
    return U, U[idx], seam_faces, uv, idx, label


def synth_images(seed: int = 0, size=(1200, 900)) -> dict:
    """Yüz içermeyen yapay görüntüler (her görünüm için farklı desen)."""
    out = {}
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    for i, view in enumerate(PIPE_VIEWS):
        rng = np.random.default_rng(seed + i)
        base = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (w + h) * 255], -1).astype(np.uint8)
        img = np.ascontiguousarray(np.roll(base, i, axis=2))
        for _ in range(10):
            cv2.circle(img, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(30, 150)),
                       tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
        out[view] = img
    return out


def synthetic_fit(U: np.ndarray, images: dict) -> FitResult:
    """Yapay oturtma sonucu: ön, ±45° yaw, zayıf perspektif; model 0,7·görüntü yüksekliğini kaplar."""
    size = max(np.ptp(U[:, k]) for k in range(3))
    cams = []
    for view, deg in (("front", 0.0), ("right45", -45.0), ("left45", 45.0)):
        a = np.radians(deg)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        h, w = images[view].shape[:2]
        cams.append({"view": view, "R": R, "t": np.array([w / 2, h / 2, 0.0]), "s": 0.7 * h / size, "img_wh": (w, h)})
    return FitResult(verts=U.copy(), cams=cams, images=images)


def load_photos(d: Path) -> dict:
    """Gerçek set: yalnız bellekte çözülür (EXIF döndürme, HEIC); hiçbir şey yazılmaz veya gösterilmez."""
    from PIL import Image, ImageOps
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    imgs = {}
    for view in PIPE_VIEWS:
        p = find_photo(d, view)
        if p is None:
            raise FileNotFoundError(f"{view} fotoğrafı yok ({d.name})")
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        im.thumbnail((1600, 1600))
        imgs[view] = np.asarray(im, dtype=np.uint8)
    return imgs


def compose_texture(glb_verts, seam_faces, atlas, flame_idx, fit):
    """Önce ön, sonra çaprazlar: her teksel görülen ilk görünümden. K2'nin gerçek harmanı gelince ona bağlanır."""
    from texture.project import project_texture
    out = np.full((*atlas.triangle.shape, 3), 128, dtype=np.uint8)
    filled = np.zeros(atlas.triangle.shape, dtype=bool)
    valid = atlas.triangle >= 0
    frac = {}
    by_view = {c["view"]: c for c in fit.cams}
    for view in PIPE_VIEWS:
        tex, vis = project_texture(glb_verts, seam_faces, atlas, np.asarray(fit.images[view]),
                                   flame_idx=flame_idx, **cam_to_texture_args(by_view[view]))
        frac[view] = float((vis & valid).sum() / max(valid.sum(), 1))
        new = vis & ~filled
        out[new] = tex[new]
        filled |= vis
    frac["union"] = float((filled & valid).sum() / max(valid.sum(), 1))
    return out, frac


def run_pipeline(r: "Runner", a) -> None:
    import time as _t
    print(f"\nFitResult hattı: şablon={a.template}, doku {a.tex_size}px" + (f", fit={a.fit}" if a.fit else ", yapay kameralar"))
    st: dict = {}
    ctx: dict = {}

    def t_template():
        t0 = _t.perf_counter()
        U, gv, sf, uv, idx, label = load_template(a.template)
        ctx.update(U=U, gv=gv, sf=sf, uv=uv, idx=idx)
        st["şablon"] = _t.perf_counter() - t0
        n_expected = 5023 if a.template in ("flame", "fake5023") else None
        ok = (n_expected is None or len(U) == n_expected) and len(np.unique(idx)) == len(U)
        return ok, f"{label}: {len(U)} köşe, GLB {len(gv)} köşe (dikiş +{len(gv) - len(U)}), {len(sf)} üçgen, {st['şablon']:.1f} sn"
    r.case("şablon yüklenir ve UV açılır (xatlas)", t_template)
    if "U" not in ctx:
        return

    def t_fit():
        t0 = _t.perf_counter()
        if a.fit:
            mod, _, fn = a.fit.partition(":")
            images = load_photos(a.photos) if a.photos else synth_images()
            func = getattr(importlib.import_module(mod), fn)
            if "detector" in inspect.signature(func).parameters:      # K1: fit(images, detector)
                from geometry.landmarks import Detector
                fit = func(images, Detector())
            else:
                fit = func(images)
            if not hasattr(fit, "images") or not getattr(fit, "images"):
                fit.images = images
        else:
            fit = synthetic_fit(ctx["U"], synth_images())
        st["fit"] = _t.perf_counter() - t0
        ctx["fit"] = fit
        errs = validate_fit(fit, n_expected=len(ctx["U"]))
        return (not errs), "; ".join(errs) or f"{len(fit.cams)} kamera, {len(fit.verts)} köşe"
    r.case("FitResult sözleşmesi (PLAN bölüm 3: verts, cams, images)", t_fit)
    if "fit" not in ctx or validate_fit(ctx["fit"], n_expected=len(ctx["U"])):
        return
    fit = ctx["fit"]
    gv = np.asarray(fit.verts, dtype=np.float32)[ctx["idx"]]

    def t_texture():
        from texture.project import build_texel_map
        t0 = _t.perf_counter()
        atlas = build_texel_map(ctx["sf"], ctx["uv"], size=a.tex_size)
        tex, frac = compose_texture(gv, ctx["sf"], atlas, ctx["idx"], fit)
        st["doku"] = _t.perf_counter() - t0
        ctx["tex"], ctx["frac"] = tex, frac
        problems = []
        if not (0.02 < frac["front"] < 0.98):
            problems.append(f"ön görünüm kapsaması {frac['front']:.0%} (0-%100 dışı bekleniyor)")
        if frac["union"] < frac["front"] + 0.02:
            problems.append("çapraz görünümler kapsamayı artırmıyor: kamera dönüşleri (R) yanlış veya hepsi aynı olabilir")
        return (not problems), "; ".join(problems) or (
            "kapsama: " + ", ".join(f"{k} {v:.0%}" for k, v in frac.items()) + f", {st['doku']:.1f} sn")
    r.case("doku: üç görünümden kapsama artıyor", t_texture)
    if "tex" not in ctx:
        return

    def t_glb():
        from texture.glb import write_glb
        t0 = _t.perf_counter()
        with tempfile.TemporaryDirectory(prefix="e2e_pipe_") as td:
            p = write_glb(Path(td) / "model.glb", gv, ctx["sf"], ctx["uv"], ctx["tex"], ctx["idx"])
            st["glb"] = _t.perf_counter() - t0
            ok, d = glb_summary(Path(p).read_bytes())
            if not ok:
                return False, d
            import check_mm
            msg = [d, f"{Path(p).stat().st_size / 1e6:.2f} MB"]
            if a.template in ("flame", "fake5023"):
                m = check_mm.load_flame_verts(Path(p))            # 5023 köşenin hepsi, dikiş farkı 0
                err = float(np.abs(m.verts - np.asarray(fit.verts, dtype=np.float32)).max()) * 1000
                msg.append(f"check_mm okudu: {m.n_glb} GLB köşesi, dikiş {m.seam_mm:.3f} mm, FitResult'tan sapma {err:.4f} mm")
                ok = m.seam_mm <= 0.01 and err <= 0.01
            return ok, "; ".join(msg)
    r.case("GLB yazılır, geri okunur, FitResult ile örtüşür", t_glb)

    def t_time():
        total = sum(st.values())
        r.timings["pipeline"] = total
        return total <= PIPE_LIMIT_S, ", ".join(f"{k} {v:.1f}" for k, v in st.items()) + f"; toplam {total:.1f} sn (sınır {PIPE_LIMIT_S})"
    r.case("hat süresi (şablon dahil)", t_time)


# --------------------------------------------------------------------------- sunucu başlatma

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--url", help="çalışan sunucu, örn. http://127.0.0.1:8000")
    g.add_argument("--spawn", action="store_true", help="sunucuyu geçici veri klasörüyle kendisi başlatır")
    ap.add_argument("--photos", type=Path, help="front/right45/left45(.jpg/.heic) içeren klasör (repo dışında)")
    ap.add_argument("--wait", type=int, default=60, help="--spawn: sunucu hazır olana kadar bekleme (sn)")
    ap.add_argument("--stage", choices=("http", "pipeline", "all"), default="all")
    ap.add_argument("--template", choices=("sphere", "fake5023", "flame"), default="sphere",
                    help="pipeline şablonu: sphere (hızlı), fake5023 (yapay 5023 köşe), flame (assets/flame/flame.npz)")
    ap.add_argument("--fit", help="modül:fonksiyon  (K1'in oturtması); verilmezse yapay kameralar")
    ap.add_argument("--tex-size", type=int, default=1024, help="pipeline doku boyutu (K2 varsayılanı 2048)")
    a = ap.parse_args(argv)
    if a.stage != "pipeline" and not (a.url or a.spawn):
        ap.error("--url veya --spawn gerekli (sunucusuz çalışmak için --stage pipeline)")
    if a.fit and a.template != "flame":
        ap.error("--fit gerçek FLAME şablonu ister: --template flame")
    if a.photos:
        try:
            if REPO in a.photos.resolve().parents or a.photos.resolve() == REPO:
                print("UYARI: --photos klasörü repo içinde. Gizlilik kuralı: fotoğraflar repo dışında durur.", file=sys.stderr)
                return 2
        except OSError:
            pass

    proc = tmp = None
    base = a.url
    try:
        if a.spawn and a.stage != "pipeline":
            port = free_port()
            tmp = Path(tempfile.mkdtemp(prefix="e2e_data_"))
            env = dict(os.environ, HACK_DATA_DIR=str(tmp), PYTHONIOENCODING="utf-8")
            log = open(tmp / "server.log", "wb")
            proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "server.main:app",
                                     "--host", "127.0.0.1", "--port", str(port)],
                                    cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            base = f"http://127.0.0.1:{port}"
            print(f"Sunucu başlatılıyor: {base}")
            t0 = time.time()
            while time.time() - t0 < a.wait:
                if proc.poll() is not None:
                    print(f"Sunucu kapandı (kod {proc.returncode}). Günlüğün son satırları:")
                    log.flush()
                    print((tmp / "server.log").read_text(errors="replace")[-1200:])
                    return 2
                try:
                    if request(base + "/openapi.json", timeout=2)[0] == 200:
                        break
                except ConnectionError:
                    time.sleep(0.5)
            else:
                print(f"Sunucu {a.wait} sn içinde hazır olmadı.")
                return 2
            print(f"Hazır ({time.time() - t0:.1f} sn).")
        elif a.stage != "pipeline":
            try:
                request(base + "/openapi.json", timeout=5)
            except ConnectionError as e:
                print(f"Sunucuya ulaşılamadı ({base}): {e}")
                return 2

        r = Runner(base or "")
        if a.stage in ("http", "all"):
            run_all(r, a.photos)
        if a.stage in ("pipeline", "all"):
            run_pipeline(r, a)
        n_ok = sum(s == GEC for _, s, _ in r.rows)
        n_bad = sum(s == KAL for _, s, _ in r.rows)
        n_skip = sum(s == ATL for _, s, _ in r.rows)
        print(f"\nSONUÇ: {GEC if not n_bad else KAL}  ({n_ok} geçti, {n_bad} kaldı, {n_skip} atlandı)")
        if r.mock:
            print("NOT: sunucu SAHTE yanıt dönüyor; gerçek analiz bağlanınca bu testi yeniden çalıştırın.")
        return 1 if n_bad else 0
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
