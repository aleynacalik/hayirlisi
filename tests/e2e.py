#!/usr/bin/env python
"""Uçtan uca test (K4): FastAPI sunucusunun PLAN.md bölüm 3 sözleşmesine uyduğunu sınar.

Kullanım (repo kökünden):
  python tests/e2e.py --spawn                      # sunucuyu kendisi açar, sınar, kapatır (sahte yanıt dönse de çalışır)
  python tests/e2e.py --url http://127.0.0.1:8000  # çalışan sunucuyu sınar
  python tests/e2e.py --spawn --photos C:\\hack_data\\ali   # ayrıca gerçek set: front/right45/left45 (.jpg/.jpeg/.heic/.png)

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

REPO = Path(__file__).resolve().parents[1]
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
    if j.get("slot_detected") not in SLOTS:
        errs.append(f"slot_detected geçersiz: {j.get('slot_detected')!r}")
    if not isinstance(j.get("yaw"), (int, float)):
        errs.append("yaw sayı değil")
    w = j.get("warnings")
    if not isinstance(w, list) or not all(isinstance(x, str) for x in w):
        errs.append("warnings metin listesi değil")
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

    def t_model_download():
        j = rec.get("json")
        if not j:
            return None, "reconstruct başarısız olduğu için atlandı"
        st, blob, _ = request(r.base + j["model_url"])
        if st != 200:
            return False, f"HTTP {st}"
        ok, d = glb_summary(blob)
        return ok, f"{len(blob) / 1e6:.2f} MB, {d}"
    r.case("model_url indirilir ve GLB (konum, normal, UV, _FLAME_IDX)", t_model_download)

    def t_time():
        j = rec.get("json")
        if not j:
            return None, "reconstruct başarısız olduğu için atlandı"
        total = j["seconds"]["total"]
        r.timings["total"] = total
        if total > LIMIT_HARD_S:
            return False, f"total {total:.1f} sn > {LIMIT_HARD_S} sn (10 dk kuralı)"
        note = "" if total <= LIMIT_GOAL_S else f" (hedef {LIMIT_GOAL_S} sn'nin üstünde)"
        return True, f"total {total:.2f} sn{note}"
    r.case("süre: total < 10 dk (hedef < 60 sn)", t_time)

    if photos:
        print(f"\nGerçek set: {photos.name}  (dosyalar yalnız gönderilir, açılmaz)")
        run_photos(r, photos)
    else:
        r.record("gerçek fotoğraf seti", None, "--photos verilmedi")


def find_photo(d: Path, slot: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".JPG", ".heic", ".HEIC", ".png"):
        p = d / f"{slot}{ext}"
        if p.is_file():
            return p
    return None


def run_photos(r: Runner, d: Path) -> None:
    ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".heic": "image/heic"}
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

    def t_rec():
        files = {s: payload(s) for s in SLOTS if found[s]}
        st, body, sec = r.post("/api/reconstruct", {}, files)
        j = as_json(body)
        if st != 200:
            return False, f"HTTP {st}"
        errs = reconstruct_schema(j)
        sc = j.get("seconds", {})
        print("      aşamalar (sn): " + ", ".join(f"{k}={v}" for k, v in sc.items()))
        print(f"      uyarılar: {j.get('warnings')}")
        verdict = "" if sc.get("total", 0) <= LIMIT_GOAL_S else f" — hedef {LIMIT_GOAL_S} sn aşıldı"
        return (not errs) and sc.get("total", 1e9) <= LIMIT_HARD_S, (
            "; ".join(errs) or f"total {sc.get('total')} sn, istemci {sec:.1f} sn{verdict}")
    r.case("gerçek set: /api/reconstruct", t_rec)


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
    a = ap.parse_args(argv)
    if not (a.url or a.spawn):
        ap.error("--url veya --spawn gerekli")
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
        if a.spawn:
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
        else:
            try:
                request(base + "/openapi.json", timeout=5)
            except ConnectionError as e:
                print(f"Sunucuya ulaşılamadı ({base}): {e}")
                return 2

        r = Runner(base)
        run_all(r, a.photos)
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
