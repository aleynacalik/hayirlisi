#!/usr/bin/env python
"""mm doğrulama betiği (K4).

Düzenlenmemiş GLB + tarayıcıdan dışa aktarılan düzenlenmiş GLB + değişiklik JSON'u alır,
contract/nose_regions.json'daki her araç için gerçek yer değiştirmeyi ölçer ve
kaydırıcı değeriyle karşılaştırır (PLAN.md bölüm 1.6, 2, 3).

Kullanım:
  python tests/check_mm.py --base model.glb --edited edited.glb --changes changes.json
                           [--regions contract/nose_regions.json] [--tol-mm 0.2] [--tol-deg 0.2]
                           [--json rapor.json]
  python tests/check_mm.py --self-test [-v]

Çıkış kodu: 0 = hepsi geçti, 1 = en az bir kontrol kaldı, 2 = girdi hatası.

Ölçüm (her araç için, ağırlığı 1 olan köşelerde):
  translate : eksen yönündeki yer değiştirme (mm)
  width     : X'e göre simetrik; köşe başına 2·Δx·sign(x) = toplam genişlik değişimi (mm)
  rotate    : pivot etrafında, eksen etrafındaki işaretli açı (sağ el kuralı, derece)
Aynı anda birden çok araç kullanılmışsa diğer araçların beklenen katkısı çıkarılarak ölçülür
(PLAN 1.6: pos = base + Σ araç). Kesin sonuç için araçları tek tek test edin.

Gizlilik: yalnız köşe konumları okunur; doku/görüntü açılmaz, yalnız sayısal özet basılır.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygltflib

N_FLAME = 5023
FULL_W = 1.0 - 1e-6          # "tam ağırlık" eşiği
MIDLINE_M = 5e-4             # |x| < 0,5 mm: orta hat, width ölçümüne girmez
MIDLINE_TOL_MM = 0.05        # orta hat köşelerinin X'te izin verilen kayması
SEAM_TOL_MM = 0.01           # dikişte çoğaltılmış köşeler arası izin verilen fark
OUTSIDE_TOL_MM = 0.01        # bölge dışı köşelerde izin verilen hareket
SYM_TOL_W = 0.05             # ağırlık simetrisi uyarı eşiği
MIRROR_TOL_M = 1e-3          # ayna köşe eşleşmesi için en büyük uzaklık
REPO = Path(__file__).resolve().parents[1]
DEFAULT_REGIONS = REPO / "contract" / "nose_regions.json"

GEC, KAL, UYR = "GEÇTİ", "KALDI", "UYARI"


class InputError(Exception):
    pass


# --------------------------------------------------------------------------- GLB okuma

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
         5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_accessor(gltf: pygltflib.GLTF2, blob: bytes, index: int) -> np.ndarray:
    acc = gltf.accessors[index]
    if acc.sparse is not None:
        raise InputError("sparse accessor desteklenmiyor")
    if acc.bufferView is None:
        raise InputError("bufferView'sız accessor desteklenmiyor")
    bv = gltf.bufferViews[acc.bufferView]
    buf = gltf.buffers[bv.buffer]
    if bv.buffer != 0 or buf.uri:
        raise InputError("harici buffer desteklenmiyor (GLB içine gömülü olmalı)")
    dt = np.dtype(_COMP[acc.componentType])
    n = _NCOMP[acc.type]
    start = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = bv.byteStride or dt.itemsize * n
    arr = np.ndarray(shape=(acc.count, n), dtype=dt, buffer=blob, offset=start,
                     strides=(stride, dt.itemsize))
    return arr.astype(np.float64)


@dataclass
class Mesh:
    verts: np.ndarray      # (5023, 3) metre, FLAME sırası
    n_glb: int             # GLB'deki köşe sayısı (dikiş çoğaltmaları dahil)
    seam_mm: float         # aynı FLAME köşesinin kopyaları arasındaki en büyük fark
    warnings: list


def load_flame_verts(path: Path) -> Mesh:
    if not path.is_file():
        raise InputError(f"dosya yok: {path.name}")
    gltf = pygltflib.GLTF2().load(str(path))
    blob = gltf.binary_blob()
    if blob is None:
        raise InputError(f"{path.name}: GLB ikili bölümü yok")
    warnings = []

    for node in gltf.nodes or []:
        if node.mesh is None:
            continue
        moved = (node.matrix not in (None, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
                 or node.translation not in (None, [0, 0, 0])
                 or node.rotation not in (None, [0, 0, 0, 1])
                 or node.scale not in (None, [1, 1, 1]))
        if moved:
            warnings.append(f"{path.name}: mesh düğümünde dönüşüm var; konumlar yerel uzayda okunuyor")

    pos_parts, idx_parts, plain = [], [], []
    for mesh in gltf.meshes or []:
        for prim in mesh.primitives:
            a = prim.attributes
            if a.POSITION is None:
                continue
            pos = _read_accessor(gltf, blob, a.POSITION)
            fi = getattr(a, "_FLAME_IDX", None)
            if fi is None:
                plain.append(pos)
                continue
            pos_parts.append(pos)
            idx_parts.append(_read_accessor(gltf, blob, fi)[:, 0])

    if not pos_parts:
        if len(plain) == 1 and len(plain[0]) == N_FLAME:
            warnings.append(f"{path.name}: _FLAME_IDX yok; 5023 köşe FLAME sırasında varsayıldı")
            return Mesh(plain[0], N_FLAME, 0.0, warnings)
        raise InputError(f"{path.name}: _FLAME_IDX özniteliği bulunamadı")
    if plain:
        warnings.append(f"{path.name}: _FLAME_IDX'siz {len(plain)} primitive yok sayıldı")

    pos = np.concatenate(pos_parts)
    fidx = np.concatenate(idx_parts)
    idx = np.rint(fidx).astype(np.int64)
    if np.abs(fidx - idx).max() > 1e-3:
        raise InputError(f"{path.name}: _FLAME_IDX tam sayı değil")
    if idx.min() < 0:
        raise InputError(f"{path.name}: _FLAME_IDX aralık dışı ({idx.min()}..{idx.max()})")
    if idx.max() >= N_FLAME:
        # Sunucu Loop alt bölme yaptıysa yeni köşelerin numarası 5023'ün üstündedir (_FLAME_PA/_FLAME_PB taşır).
        # Ölçüm yalnız asıl 5023 FLAME köşesi üzerinden yapılır.
        keep = idx < N_FLAME
        warnings.append(f"{path.name}: alt bölmeyle doğan {int((~keep).sum())} köşe atlandı, "
                        f"yalnız {int(keep.sum())} FLAME köşesi ölçüldü")
        pos, idx = pos[keep], idx[keep]
    counts = np.bincount(idx, minlength=N_FLAME)
    missing = int((counts == 0).sum())
    if missing:
        raise InputError(f"{path.name}: {missing} FLAME köşesi GLB'de yok")

    sums = np.zeros((N_FLAME, 3))
    np.add.at(sums, idx, pos)
    verts = sums / counts[:, None]
    seam = float(np.linalg.norm(pos - verts[idx], axis=1).max()) * 1000.0
    return Mesh(verts, len(pos), seam, warnings)


# --------------------------------------------------------------------------- bölgeler ve değişiklikler

@dataclass
class Tool:
    name: str
    type: str
    unit: str
    vmin: float
    vmax: float
    axis: np.ndarray
    W: np.ndarray          # (5023,) ağırlık
    pivot: int | None
    problems: list         # doğrulama hataları (KALDI)


def load_regions(path: Path) -> dict[str, Tool]:
    if not path.is_file():
        raise InputError(f"{path} yok. contract/nose_regions.json K3 tarafından üretilecek; "
                         "şimdilik --self-test ile sahte veriyle deneyin")
    d = json.loads(path.read_text(encoding="utf-8"))
    anchors = d.get("anchors", {})
    tools = {}
    for name, t in d.get("tools", {}).items():
        problems = []
        typ = t.get("type", "?")
        if typ not in ("translate", "rotate", "width"):
            problems.append(f"bilinmeyen tip '{typ}'")
        idx = np.asarray(t.get("idx", []), dtype=np.int64)
        w = np.asarray(t.get("w", []), dtype=np.float64)
        W = np.zeros(N_FLAME)
        if len(idx) != len(w):
            problems.append(f"idx ({len(idx)}) ve w ({len(w)}) uzunlukları farklı")
        elif len(idx) == 0:
            problems.append("idx boş")
        elif idx.min() < 0 or idx.max() >= N_FLAME:
            problems.append("idx aralık dışı")
        else:
            if len(np.unique(idx)) != len(idx):
                problems.append("idx'te tekrar eden köşe var")
            if w.min() < 0 or w.max() > 1 + 1e-9:
                problems.append(f"ağırlık [0,1] dışında ({w.min():.3f}..{w.max():.3f})")
            if abs(w.max() - 1.0) > 1e-6:
                problems.append(f"en büyük ağırlık 1 değil ({w.max():.3f}); kaydırıcı = gerçek yer değiştirme olmaz")
            W[idx] = w
        axis = np.asarray(t.get("axis", [1, 0, 0]), dtype=np.float64)
        if typ == "width":
            axis = np.array([1.0, 0.0, 0.0])
        nrm = np.linalg.norm(axis)
        if nrm == 0:
            problems.append("eksen sıfır")
            nrm = 1.0
        pivot = None
        if typ == "rotate":
            pname = t.get("pivot")
            if pname not in anchors:
                problems.append(f"pivot '{pname}' anchors içinde yok")
            else:
                pivot = int(anchors[pname])
        tools[name] = Tool(name, typ, t.get("unit", "mm"), float(t.get("min", -np.inf)),
                           float(t.get("max", np.inf)), axis / nrm, W, pivot, problems)
    if not tools:
        raise InputError(f"{path.name}: hiç araç yok")
    return tools


def load_changes(path: Path, tools: dict[str, Tool]) -> tuple[dict, dict, list]:
    """-> (değerler, birimler, uyarılar). Listede olmayan araçların değeri 0."""
    if not path.is_file():
        raise InputError(f"dosya yok: {path.name}")
    d = json.loads(path.read_text(encoding="utf-8"))
    values = {n: 0.0 for n in tools}
    units, warnings = {}, []
    for t in d.get("tools", []):
        name = t.get("name")
        if name not in tools:
            warnings.append(f"değişiklik JSON'unda bilinmeyen araç '{name}' yok sayıldı")
            continue
        values[name] = float(t.get("value", 0.0))
        units[name] = t.get("unit")
        tl = tools[name]
        if not (tl.vmin - 1e-9 <= values[name] <= tl.vmax + 1e-9):
            warnings.append(f"{name}: değer {values[name]} aralık dışı [{tl.vmin}, {tl.vmax}]")
    return values, units, warnings


# --------------------------------------------------------------------------- referans deformasyon

def _rotate(r: np.ndarray, k: np.ndarray, theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    return r * c + np.cross(k, r) * s + np.outer(r @ k, k) * (1 - c)


def _side(base: np.ndarray) -> np.ndarray:
    s = np.sign(base[:, 0])
    s[np.abs(base[:, 0]) < MIDLINE_M] = 0.0
    return s


def _rsign(name: str) -> float:
    """tip_rotation yönü. Sağ el kuralında (X ekseni) pozitif açı burun ucunu AŞAĞI indirir.
    TIP_ROTATION_SIGN=-1 (varsayılan): kaydırıcı +15 = uç KALKAR ("kalkıklık" etiketine uygun); arayüz
                                       açıyı tersine uygular (web/src/deform.js:87, karar A).
    TIP_ROTATION_SIGN=1                : kaydırıcı +15 = sağ el kuralı (eski arayüz, uç iner; karar B)."""
    return float(os.environ.get("TIP_ROTATION_SIGN", "-1")) if name == "tip_rotation" else 1.0


def ref_offset(tool: Tool, value: float, base: np.ndarray) -> np.ndarray:
    """PLAN 1.6'daki araç tanımı: köşe başına beklenen yer değiştirme (metre)."""
    off = np.zeros_like(base)
    if value == 0 or tool.problems and tool.type not in ("translate", "rotate", "width"):
        return off
    if tool.type == "translate":
        off = (value / 1000.0) * tool.W[:, None] * tool.axis
    elif tool.type == "width":
        off[:, 0] = _side(base) * (value / 2000.0) * tool.W
    elif tool.type == "rotate" and tool.pivot is not None:
        m = tool.W > 0
        p = base[tool.pivot]
        r = base[m] - p
        off[m] = _rotate(r, tool.axis, np.radians(value * _rsign(tool.name)) * tool.W[m]) - r
    return off


def _signed_angle(r0, r1, k):
    a = r0 - np.outer(r0 @ k, k)
    b = r1 - np.outer(r1 @ k, k)
    return np.degrees(np.arctan2(np.cross(a, b) @ k, np.einsum("ij,ij->i", a, b)))


def _mirror_map(base: np.ndarray, which: np.ndarray) -> np.ndarray:
    """which'teki her köşe için X'e göre ayna köşesi (yoksa -1)."""
    out = np.full(len(which), -1, dtype=np.int64)
    m = base[which] * np.array([-1.0, 1.0, 1.0])
    for c in range(0, len(which), 256):
        d2 = ((m[c:c + 256, None, :] - base[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        ok = d2[np.arange(len(j)), j] < MIRROR_TOL_M ** 2
        out[c:c + 256] = np.where(ok, j, -1)
    return out


# --------------------------------------------------------------------------- kontrol

def run_check(base_p: Path, edited_p: Path, changes_p: Path, regions_p: Path,
              tol_mm: float = 0.2, tol_deg: float = 0.2) -> dict:
    tools = load_regions(regions_p)
    values, units, warnings = load_changes(changes_p, tools)
    bm = load_flame_verts(base_p)
    em = load_flame_verts(edited_p)
    warnings += bm.warnings + em.warnings
    if bm.n_glb != em.n_glb:
        warnings.append(f"GLB köşe sayıları farklı: base {bm.n_glb}, edited {em.n_glb}")
    base, D = bm.verts, em.verts - bm.verts

    offs = {n: ref_offset(t, values[n], base) for n, t in tools.items()}
    active = [n for n in tools if values[n] != 0]
    # orta hattaki köşeler width araçlarında belirsiz: artık hesabından çıkar
    trusted = np.ones(N_FLAME, bool)
    for n in active:
        if tools[n].type == "width":
            trusted &= ~((tools[n].W > 0) & (_side(base) == 0))

    rows = []
    for n, t in tools.items():
        v = values[n]
        tol = tol_deg if t.unit == "deg" else tol_mm
        row = {"name": n, "type": t.type, "unit": t.unit, "value": v, "measured": None,
               "max_err": None, "region_resid_mm": None, "n_full": int((t.W >= FULL_W).sum()),
               "sym_dw": None, "status": GEC, "notes": list(t.problems)}
        if n in units and units[n] not in (None, t.unit):
            row["notes"].append(f"birim uyuşmuyor: JSON '{units[n]}', sözleşme '{t.unit}'")
        others = [o for o in active if o != n and (tools[o].W * t.W).any()]
        if others:
            row["notes"].append("örtüşen araçlar çıkarılarak ölçüldü: " + ", ".join(others))
        DT = D - sum((offs[o] for o in others), np.zeros_like(D))

        full = np.flatnonzero(t.W >= FULL_W)
        per = None
        if t.type == "translate" and len(full):
            per = DT[full] @ t.axis * 1000.0
        elif t.type == "width":
            m = full[_side(base)[full] != 0]
            if len(m):
                per = 2.0 * DT[m, 0] * _side(base)[m] * 1000.0
        elif t.type == "rotate" and t.pivot is not None and len(full):
            p = base[t.pivot]
            r0 = base[full] - p
            planar = np.linalg.norm(r0 - np.outer(r0 @ t.axis, t.axis), axis=1)
            m = planar > 1e-3
            if m.any():
                per = _signed_angle(r0[m], r0[m] + DT[full][m], t.axis)
        if per is None or not len(per):
            row["notes"].append("ölçülebilecek tam ağırlıklı köşe yok")
        else:
            sg = _rsign(n)                       # ölçülen açı = sg · kaydırıcı (yalnız tip_rotation için -1 olabilir)
            row["measured"] = float(per.mean() * sg)
            row["max_err"] = float(np.abs(per - v * sg).max())
            if row["max_err"] > tol:
                row["notes"].append(f"kaydırıcı ile ölçülen arasında fark > {tol} {t.unit}")

        if t.type == "width":
            # PLAN 1.6: "X'e göre simetrik". Orta hattaki (x≈0) köşeler hiçbir yöne kaymamalı; aksi hâlde
            # burnun orta hattı yana itilir (ör. işareti `x >= 0 ? 1 : -1` yazılırsa x=0 köşeler +X'e gider).
            mid = (t.W > 0) & (_side(base) == 0)
            if mid.any():
                row["midline_mm"] = float(np.abs(DT[mid, 0]).max() * 1000.0)
                if row["midline_mm"] > MIDLINE_TOL_MM:
                    row["notes"].append(f"orta hat köşeleri X'te {row['midline_mm']:.2f} mm kaymış "
                                        f"({int(mid.sum())} köşe); simetri bozuluyor")

        reg = (t.W > 0) & trusted
        if reg.any():
            row["region_resid_mm"] = float(np.linalg.norm((DT - offs[n])[reg], axis=1).max() * 1000.0)
            if row["region_resid_mm"] > tol_mm:
                row["notes"].append(f"bölgede beklenen şekilden sapma > {tol_mm} mm "
                                    "(düşüş/ağırlık/eksen farklı uygulanmış)")

        reg_idx = np.flatnonzero(t.W > 0)
        if len(reg_idx):
            mir = _mirror_map(base, reg_idx)
            ok = mir >= 0
            if ok.any():
                row["sym_dw"] = float(np.abs(t.W[reg_idx[ok]] - t.W[mir[ok]]).max())

        failing = [x for x in row["notes"] if not x.startswith("örtüşen")]
        if failing:
            row["status"] = KAL
        elif row["sym_dw"] is not None and row["sym_dw"] > SYM_TOL_W:
            row["status"] = UYR
            row["notes"].append(f"ağırlıklar simetrik değil (fark {row['sym_dw']:.3f})")
        rows.append(row)

    general = []
    act_w = np.zeros(N_FLAME)
    for n in active:
        act_w = np.maximum(act_w, tools[n].W)
    outside = act_w == 0
    out_mm = float(np.linalg.norm(D[outside], axis=1).max() * 1000.0) if outside.any() else 0.0
    general.append({"name": "bölge dışı hareket", "value_mm": out_mm, "limit_mm": OUTSIDE_TOL_MM,
                    "status": GEC if out_mm <= OUTSIDE_TOL_MM else KAL})
    total = D - sum(offs.values(), np.zeros_like(D))
    tot_mm = float(np.linalg.norm(total[trusted], axis=1).max() * 1000.0)
    general.append({"name": "toplam artık (tüm araçlar)", "value_mm": tot_mm, "limit_mm": tol_mm,
                    "status": GEC if tot_mm <= tol_mm else KAL})
    for label, mesh in (("dikiş farkı (base)", bm), ("dikiş farkı (edited)", em)):
        general.append({"name": label, "value_mm": mesh.seam_mm, "limit_mm": SEAM_TOL_MM,
                        "status": GEC if mesh.seam_mm <= SEAM_TOL_MM else KAL})

    ok = all(r["status"] != KAL for r in rows) and all(g["status"] == GEC for g in general)
    return {"base": base_p.name, "edited": edited_p.name, "n_glb": [bm.n_glb, em.n_glb],
            "tol_mm": tol_mm, "tol_deg": tol_deg, "tools": rows, "general": general,
            "warnings": warnings, "ok": ok}


def _f(x, unit=""):
    return "-" if x is None else f"{x:+.2f} {unit}".rstrip()


def print_report(rep: dict) -> None:
    print(f"mm doğrulama  base={rep['base']}  edited={rep['edited']}  "
          f"(GLB köşe: {rep['n_glb'][0]}/{rep['n_glb'][1]}, FLAME: {N_FLAME})")
    print(f"tolerans: {rep['tol_mm']} mm, {rep['tol_deg']} derece\n")
    hdr = f"{'araç':<16}{'tip':<10}{'kaydırıcı':>11}{'ölçülen':>11}{'maks.hata':>11}{'bölge art.':>12}{'tam ağ.':>8}  sonuç"
    print(hdr)
    print("-" * len(hdr))
    for r in rep["tools"]:
        u = r["unit"]
        err = "-" if r["max_err"] is None else f"{r['max_err']:.2f} {u}"
        res = "-" if r["region_resid_mm"] is None else f"{r['region_resid_mm']:.2f} mm"
        print(f"{r['name']:<16}{r['type']:<10}{_f(r['value'], u):>11}{_f(r['measured'], u):>11}"
              f"{err:>11}{res:>12}{r['n_full']:>8}  {r['status']}")
        for note in r["notes"]:
            print(f"{'':<16}- {note}")
    print("\nGenel kontroller:")
    for g in rep["general"]:
        print(f"  {g['name']:<28}{g['value_mm']:.3f} mm (sınır {g['limit_mm']})  {g['status']}")
    if rep["warnings"]:
        print("\nUyarılar:")
        for w in rep["warnings"]:
            print(f"  - {w}")
    n_ok = sum(r["status"] != KAL for r in rep["tools"])
    g_ok = sum(g["status"] == GEC for g in rep["general"])
    print(f"\nSONUÇ: {GEC if rep['ok'] else KAL}  "
          f"({n_ok}/{len(rep['tools'])} araç, {g_ok}/{len(rep['general'])} genel kontrol)")


# --------------------------------------------------------------------------- sahte veri (self-test)
# Gerçek yüz yok: X'e göre simetrik yapay nokta bulutu + sahte nose_regions.json.

_SAMPLE_TOOLS = {  # ad: (etiket, tip, eksen, birim, min, maks, görünüm, merkez(m), r_iç, r_dış)
    "dorsum":         ("Burun sırtı kemeri", "translate", [0, 0, 1], "mm", -4, 2, "right90", (0, 0.005, 0.105), .008, .016),
    "tip_projection": ("Burun ucu çıkıklığı", "translate", [0, 0, 1], "mm", -4, 4, "right90", (0, -0.012, 0.115), .006, .014),
    "tip_rotation":   ("Burun ucu kalkıklığı", "rotate", [1, 0, 0], "deg", -15, 15, "right90", (0, -0.012, 0.115), .006, .014),
    "tip_width":      ("Burun ucu genişliği", "width", [1, 0, 0], "mm", -3, 1, "front", (0.006, -0.014, 0.110), .004, .010),
    "alar_base":      ("Kanat tabanı genişliği", "width", [1, 0, 0], "mm", -4, 2, "front", (0.015, -0.028, 0.098), .005, .012),
    "dorsum_width":   ("Burun sırtı genişliği", "width", [1, 0, 0], "mm", -2, 2, "front", (0.006, 0.005, 0.100), .004, .010),
}


def _synthetic_mesh(rng) -> tuple[np.ndarray, dict]:
    def half_head(n):
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u[:, 0] = np.abs(u[:, 0])
        p = u * np.array([0.075, 0.10, 0.09])
        p[:, 0] = np.maximum(p[:, 0], 0.001)
        return p

    nose = np.column_stack([rng.uniform(0.001, 0.020, 1009),
                            rng.uniform(-0.035, 0.015, 1009),
                            rng.uniform(0.092, 0.118, 1009)])
    half = np.vstack([half_head(1500), nose])                      # 2509
    # Son üçü çapa (nasion, pronasale, subnasale); öndeki ikisi genişlik araçlarının bölgesinde orta hat köşesi
    mid = np.array([[0, -0.014, 0.110], [0, 0.005, 0.100],
                    [0, 0.025, 0.098], [0, -0.010, 0.120], [0, -0.030, 0.100]])
    verts = np.vstack([half, half * [-1, 1, 1], mid])              # 5023
    perm = rng.permutation(N_FLAME)
    verts = verts[perm]
    inv = np.argsort(perm)
    anchors = {"nasion": int(inv[5020]), "pronasale": int(inv[5021]), "subnasale": int(inv[5022])}
    return verts, anchors


def _synthetic_regions(verts, anchors) -> dict:
    tools = {}
    q = np.column_stack([np.abs(verts[:, 0]), verts[:, 1:]])
    for name, (label, typ, axis, unit, lo, hi, view, c, r_in, r_out) in _SAMPLE_TOOLS.items():
        d = np.linalg.norm(q - np.array(c), axis=1)
        x = np.clip((r_out - d) / (r_out - r_in), 0, 1)
        w = x * x * (3 - 2 * x)                                    # smoothstep
        idx = np.flatnonzero(w > 0)
        t = {"label": label, "type": typ, "axis": axis, "unit": unit, "min": lo, "max": hi,
             "view": view, "idx": idx.tolist(), "w": np.round(w[idx], 6).tolist()}
        if typ == "rotate":
            t["pivot"] = "subnasale"
        tools[name] = t
    return {"version": 1, "anchors": anchors, "tools": tools}


def _write_glb(path: Path, verts: np.ndarray, glb_order: np.ndarray, extra=None) -> None:
    """glb_order: her GLB köşesinin FLAME indeksi (dikiş çoğaltmaları dahil)."""
    pos = verts[glb_order].astype(np.float32)
    if extra is not None:
        pos = pos + extra.astype(np.float32)
    fidx = glb_order.astype(np.float32)
    pb, ib = pos.tobytes(), fidx.tobytes()
    g = pygltflib.GLTF2(
        scene=0, scenes=[pygltflib.Scene(nodes=[0])], nodes=[pygltflib.Node(mesh=0)],
        buffers=[pygltflib.Buffer(byteLength=len(pb) + len(ib))],
        bufferViews=[pygltflib.BufferView(buffer=0, byteOffset=0, byteLength=len(pb)),
                     pygltflib.BufferView(buffer=0, byteOffset=len(pb), byteLength=len(ib))],
        accessors=[pygltflib.Accessor(bufferView=0, componentType=5126, count=len(pos), type="VEC3",
                                      min=pos.min(0).tolist(), max=pos.max(0).tolist()),
                   pygltflib.Accessor(bufferView=1, componentType=5126, count=len(fidx), type="SCALAR")],
    )
    attrs = pygltflib.Attributes(POSITION=0)
    attrs._FLAME_IDX = 1
    g.meshes = [pygltflib.Mesh(primitives=[pygltflib.Primitive(attributes=attrs, mode=0)])]
    g.set_binary_blob(pb + ib)
    g.save_binary(str(path))


def self_test(verbose: bool = False) -> int:
    rng = np.random.default_rng(6122026)
    base, anchors = _synthetic_mesh(rng)
    regions = _synthetic_regions(base, anchors)
    tools = {}
    with tempfile.TemporaryDirectory(prefix="check_mm_") as td:
        td = Path(td)
        reg_p = td / "nose_regions.json"
        reg_p.write_text(json.dumps(regions, ensure_ascii=False), encoding="utf-8")
        tools = load_regions(reg_p)
        for t in tools.values():
            assert (t.W >= FULL_W).sum() >= 1, f"sahte veri: {t.name} tam ağırlıklı köşe yok"

        # UV dikişi taklidi: 300 köşe çoğaltılır, sıra karıştırılır
        order = rng.permutation(np.concatenate([np.arange(N_FLAME), rng.choice(N_FLAME, 300, replace=False)]))
        base_p = td / "model.glb"
        _write_glb(base_p, base, order)

        def case(label, values, expect_ok, scale=None, tweak=None, reg_override=None):
            ch = {"model": "model.glb", "created": "2026-12-06T12:41:00+03:00",
                  "units": {"length": "mm", "angle": "deg"},
                  "tools": [{"name": n, "label": regions["tools"][n]["label"], "value": v,
                             "unit": regions["tools"][n]["unit"]} for n, v in values.items()]}
            ch_p = td / "changes.json"
            ch_p.write_text(json.dumps(ch, ensure_ascii=False), encoding="utf-8")
            # "tarayıcının" uyguladığı deformasyon (scale: hatalı uygulama taklidi)
            off = np.zeros_like(base)
            for n, v in values.items():
                off += ref_offset(tools[n], v * (scale or {}).get(n, 1.0), base)
            if tweak:
                off = tweak(off)
            extra = None
            if label.startswith("dikiş"):
                dup = np.flatnonzero(np.bincount(order, minlength=N_FLAME) > 1)
                far = dup[np.argmin(base[dup, 2])]          # burundan uzak, çoğaltılmış köşe
                extra = np.zeros((len(order), 3))
                extra[np.flatnonzero(order == far)[0], 2] = 0.001
            ed_p = td / "edited.glb"
            _write_glb(ed_p, base + off, order, extra)
            rp = reg_p
            if reg_override:
                rp = td / "regions_bad.json"
                rp.write_text(json.dumps(reg_override(json.loads(reg_p.read_text(encoding="utf-8"))),
                                         ensure_ascii=False), encoding="utf-8")
            rep = run_check(base_p, ed_p, ch_p, rp)
            good = rep["ok"] == expect_ok
            print(f"  [{'ok' if good else 'HATA'}] {label:<52} beklenen {GEC if expect_ok else KAL:<6} "
                  f"çıkan {GEC if rep['ok'] else KAL}")
            if verbose or not good:
                print()
                print_report(rep)
                print()
            return good

        results = []
        print("Self-test (sahte veri, gerçek yüz yok)\nDoğru uygulamalar:")
        for n, t in tools.items():
            for v in (t.vmin, t.vmax):
                results.append(case(f"{n} = {v:+g} {t.unit}", {n: v}, True))
        results.append(case("6 araç birlikte (örtüşen bölgeler)",
                            {"dorsum": -1.5, "tip_projection": 2.0, "tip_rotation": 8.0,
                             "tip_width": -2.0, "alar_base": -3.0, "dorsum_width": 1.0}, True))
        results.append(case("hiç değişiklik yok", {}, True))

        print("Bilerek bozulmuş uygulamalar:")
        results.append(case("tip_projection ağırlığın %80'i uygulanmış",
                            {"tip_projection": 3.0}, False, scale={"tip_projection": 0.8}))
        results.append(case("tip_rotation işareti ters", {"tip_rotation": 10.0}, False,
                            scale={"tip_rotation": -1.0}))
        results.append(case("alar_base her tarafa tam değer uygulanmış (2x)", {"alar_base": -3.0}, False,
                            scale={"alar_base": 2.0}))

        def far_move(off):
            off = off.copy()
            off[int(np.argmin(base[:, 2])), 1] += 0.001
            return off
        results.append(case("dorsum + bölge dışı bir köşe 1 mm kaymış", {"dorsum": -2.0}, False, tweak=far_move))
        results.append(case("dikiş: bir köşenin kopyası ayrı kaymış", {"dorsum": -2.0}, False))

        def midline_bug(off):
            """K3'ün olası hatası: işaret `x >= 0 ? 1 : -1` -> x=0 köşeler +X'e gider."""
            off = off.copy()
            t = tools["tip_width"]
            mid = (t.W > 0) & (np.abs(base[:, 0]) < MIDLINE_M)
            assert mid.any(), "sahte ağda tip_width bölgesinde orta hat köşesi olmalı"
            off[mid, 0] += (-2.0 / 2000.0) * t.W[mid]
            return off
        results.append(case("width orta hat köşeleri kaymış (x>=0 ? +1 hatası)", {"tip_width": -2.0}, False,
                            tweak=midline_bug))

        def weak_max(r):
            r["tools"]["dorsum"]["w"] = [w * 0.9 for w in r["tools"]["dorsum"]["w"]]
            return r
        results.append(case("nose_regions: dorsum en büyük ağırlık 0,9", {"dorsum": -2.0}, False,
                            reg_override=weak_max))

        def unit_mm(r):
            r["tools"]["tip_rotation"]["unit"] = "mm"
            return r
        results.append(case("birim uyuşmazlığı (sözleşme mm, JSON deg)", {"tip_rotation": 5.0}, False,
                            reg_override=unit_mm))

    passed = sum(results)
    print(f"\nSelf-test: {passed}/{len(results)} durum beklendiği gibi.")
    return 0 if passed == len(results) else 1


# --------------------------------------------------------------------------- giriş

def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, help="düzenlenmemiş model.glb")
    ap.add_argument("--edited", type=Path, help="tarayıcıdan dışa aktarılan düzenlenmiş GLB")
    ap.add_argument("--changes", type=Path, help="değişiklik JSON'u")
    ap.add_argument("--regions", type=Path, default=DEFAULT_REGIONS)
    ap.add_argument("--tol-mm", type=float, default=0.2)
    ap.add_argument("--tol-deg", type=float, default=0.2)
    ap.add_argument("--json", type=Path, help="raporu ayrıca JSON olarak yaz")
    ap.add_argument("--self-test", action="store_true", help="sahte veriyle kendini sına")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    if a.self_test:
        return self_test(a.verbose)
    if not (a.base and a.edited and a.changes):
        ap.error("--base, --edited ve --changes gerekli (ya da --self-test)")
    try:
        rep = run_check(a.base, a.edited, a.changes, a.regions, a.tol_mm, a.tol_deg)
    except (InputError, json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"GİRDİ HATASI: {e}", file=sys.stderr)
        return 2
    print_report(rep)
    if a.json:
        a.json.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
