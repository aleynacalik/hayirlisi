"""FLAME kalıp modelinin boyun altı ve omuz bölgesine sabit siyah bisiklet yaka tişört uygular.

Tişört kesimi her zaman FLAME'in kanonik şablon 3D koordinatlarında hesaplandığı için
kişinin yüz şekli, kafa boyutu veya fotoğraf açısından bağımsız olarak her modelde
birebir aynı yaka hattında sabit kalır; boyun/omuz bölgesindeki renk dalgalanmalarını
ve fotoğraf yaka sızmalarını tamamen örter.

Kullanım:
    from texture.tshirt import TShirtOverlay, apply_tshirt

    overlay = TShirtOverlay.build(atlas, faces, canon_verts)
    texture = overlay.apply(texture)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt


def _smoothstep(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-12:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


@dataclass(frozen=True)
class TShirtOverlay:
    """Önceden hesaplanmış 2D UV katmanı (her modelde ~15 ms içinde uygulanır)."""

    shape: tuple[int, int]
    sy: np.ndarray
    sx: np.ndarray
    shirt_alpha: np.ndarray     # float32 (N,) [0, 1]
    shirt_rgb: np.ndarray       # float32 (N, 3) [0, 255]
    shadow_factor: np.ndarray   # float32 (N,) [0.78, 1.0] yaka üstü hafif temas gölgesi
    pad_dy: np.ndarray | None
    pad_dx: np.ndarray | None
    pad_sy: np.ndarray | None
    pad_sx: np.ndarray | None

    @classmethod
    def build(cls, atlas, faces: np.ndarray, canon_verts: np.ndarray) -> "TShirtOverlay":
        """FLAME kanonik 3D koordinatlarından dikişsiz siyah bisiklet yaka tişört katmanı üretir.

        canon_verts: GLB köşe düzeninde (len(flame_idx), 3) kanonik FLAME şablon köşeleri (metre).
        """
        tri = np.asarray(atlas.triangle)
        bary = np.asarray(atlas.barycentric, dtype=np.float32)
        h, w = tri.shape
        surface = tri >= 0
        sy, sx = np.nonzero(surface)
        if not len(sy):
            return cls(
                shape=(h, w),
                sy=sy,
                sx=sx,
                shirt_alpha=np.empty(0, dtype=np.float32),
                shirt_rgb=np.empty((0, 3), dtype=np.float32),
                shadow_factor=np.empty(0, dtype=np.float32),
                pad_dy=None,
                pad_dx=None,
                pad_sy=None,
                pad_sx=None,
            )

        v_canon = np.asarray(canon_verts, dtype=np.float32)
        corners = np.asarray(faces, dtype=np.int64)[tri[sy, sx]]
        pos = (bary[sy, sx, :, None] * v_canon[corners]).sum(axis=1).astype(np.float32)
        px, py, pz = pos[:, 0], pos[:, 1], pos[:, 2]
        y_min = float(v_canon[:, 1].min())

        # Anatomik bisiklet yaka (crew-neck) hattı — FLAME kanonik metre uzayında sabit:
        #   - Ense arkası (z ≈ -0.115 m): y = -0.105 m (saç ense çizgisinin altında, temiz boyun boşluğu)
        #   - Boyun yanları / trapez üstü: y ≈ -0.110 m (omuz geçişini ve yan boyun dalgalanmasını örter)
        #   - Ön göğüs ortası (x = 0, z ≈ 0): y = -0.125 m (doğal kapalı bisiklet yaka U-kavisi)
        frontness = _smoothstep(pz, -0.095, 0.002)
        center_u = np.exp(-0.5 * (px / 0.050) ** 2).astype(np.float32)
        y_collar = -0.105 - 0.005 * frontness - 0.015 * frontness * center_u

        # Çene / alt çene koruması (z > +14 mm ön çene altı kesinlikle dokunulmaz)
        chin_guard = 1.0 - _smoothstep(pz, 0.014, 0.026)
        sd = (y_collar - py) * chin_guard - (1.0 - chin_guard) * 0.05

        # Yalnız tişört veya 6 mm temas gölgesi bölgesindeki texelleri sakla (hızlı uygulama için)
        active = sd > -0.0065
        sy = sy[active]
        sx = sx[active]
        px, py, pz, sd = px[active], py[active], pz[active], sd[active]

        # 1) Yakanın boyun derisine düşürdüğü yumuşak temas gölgesi (~5 mm)
        shadow_w = (1.0 - _smoothstep(-sd, 0.0, 0.0050)) * (sd < 0.0).astype(np.float32)
        shadow_factor = (1.0 - 0.22 * shadow_w).astype(np.float32)

        # 2) Pürüzsüz anti-aliased yaka kenarı (~1.4 mm yumuşak geçiş)
        shirt_alpha = _smoothstep(sd, -0.0007, 0.0007)

        # 3) 13.5 mm bisiklet yaka ribanası (ince dikey örgü + hafif kabartma + dikiş oluğu)
        theta = np.arctan2(px, pz + 0.058).astype(np.float32)
        rib_band = _smoothstep(sd, 0.0, 0.0014) * (1.0 - _smoothstep(sd, 0.0124, 0.0144))
        rib_pat = np.sin(96.0 * theta) * 2.6
        rib_raise = 3.0 * np.sin(np.clip(sd / 0.0134, 0.0, 1.0) * np.pi) * rib_band
        seam_groove = np.exp(-0.5 * ((sd - 0.0138) / 0.0011) ** 2) * (-5.2)

        # 4) Tişört gövdesinde dikişsiz 3D mat pamuk penye dokusu
        weave = (
            np.sin(540.0 * px + 140.0 * py) * np.cos(540.0 * pz - 140.0 * py) * 1.3
            + np.sin(880.0 * py + 220.0 * px) * 0.8
        ).astype(np.float32)
        bottom_shade = (0.88 + 0.12 * _smoothstep(py, y_min, y_min + 0.055)).astype(np.float32)

        detail = rib_band * rib_pat + rib_raise + seam_groove + (1.0 - rib_band) * weave
        shirt_rgb = np.empty((len(sd), 3), dtype=np.float32)
        # Mat antrasit-siyah pamuk (ışık altında omuz 3D formunu korur, renk dalgalanması yapmaz)
        shirt_rgb[:, 0] = (22.5 + detail) * bottom_shade
        shirt_rgb[:, 1] = (23.5 + detail) * bottom_shade
        shirt_rgb[:, 2] = (26.0 + detail) * bottom_shade
        shirt_rgb = np.clip(shirt_rgb, 8.0, 46.0).astype(np.float32)

        # Yalnız tişört UV adalarına komşu boş arka plan piksellerini doldur (mipmap sızmasını sıfırlar)
        pad_dy = pad_dx = pad_sy = pad_sx = None
        if surface.any() and not surface.all():
            active_grid = np.zeros((h, w), dtype=bool)
            active_grid[sy, sx] = True
            nearest = distance_transform_edt(~surface, return_distances=False, return_indices=True)
            bg_y, bg_x = np.nonzero(~surface)
            src_y = nearest[0][bg_y, bg_x]
            src_x = nearest[1][bg_y, bg_x]
            near_shirt = active_grid[src_y, src_x]
            if near_shirt.any():
                pad_dy = bg_y[near_shirt].astype(np.int32)
                pad_dx = bg_x[near_shirt].astype(np.int32)
                pad_sy = src_y[near_shirt].astype(np.int32)
                pad_sx = src_x[near_shirt].astype(np.int32)

        return cls(
            shape=(h, w),
            sy=sy.astype(np.int32),
            sx=sx.astype(np.int32),
            shirt_alpha=shirt_alpha,
            shirt_rgb=shirt_rgb,
            shadow_factor=shadow_factor,
            pad_dy=pad_dy,
            pad_dx=pad_dx,
            pad_sy=pad_sy,
            pad_sx=pad_sx,
        )

    def apply(self, texture: np.ndarray) -> np.ndarray:
        """Verilen (H, W, 3) uint8 RGB dokuya sabit siyah tişörtü uygular (yeni kopya döner)."""
        tex = np.asarray(texture)
        if tex.dtype != np.uint8 or tex.ndim != 3 or tex.shape[2] != 3:
            raise ValueError(f"doku uint8 (H, W, 3) RGB olmalı, gelen: {tex.dtype} {tex.shape}")
        if tex.shape[:2] != self.shape:
            raise ValueError(f"doku boyutu {tex.shape[:2]} katman boyutuyla {self.shape} uyuşmuyor")

        out = tex.copy()
        if not len(self.sy):
            return out

        base = out[self.sy, self.sx].astype(np.float32) * self.shadow_factor[:, None]
        a = self.shirt_alpha[:, None]
        blended = (1.0 - a) * base + a * self.shirt_rgb
        out[self.sy, self.sx] = np.rint(np.clip(blended, 0.0, 255.0)).astype(np.uint8)

        if self.pad_dy is not None:
            out[self.pad_dy, self.pad_dx] = out[self.pad_sy, self.pad_sx]
        return out


def apply_tshirt(texture: np.ndarray, atlas, faces: np.ndarray, canon_verts: np.ndarray) -> np.ndarray:
    """Tek seferlik kullanım için siyah tişört uygular."""
    return TShirtOverlay.build(atlas, faces, canon_verts).apply(texture)


if __name__ == "__main__":
    import time
    from pathlib import Path
    from geometry.flame import FlameLinear
    from texture.glb import read_glb
    from texture.project import TexelMap

    repo = Path(__file__).resolve().parents[1]
    mesh = read_glb(repo / "outputs" / "flame" / "template.glb")
    with np.load(repo / "outputs" / "flame" / "texel_map.npz", allow_pickle=False) as d:
        atlas_ = TexelMap(d["triangle"], d["barycentric"])
    fl = FlameLinear(device="cpu")
    v_canon_ = fl.template.detach().cpu().numpy().astype(np.float32)[mesh["flame_idx"]]

    t0 = time.perf_counter()
    ov = TShirtOverlay.build(atlas_, mesh["faces"], v_canon_)
    t1 = time.perf_counter()
    dummy = np.full((*atlas_.triangle.shape, 3), [196, 156, 134], dtype=np.uint8)
    res = ov.apply(dummy)
    t2 = time.perf_counter()
    print(f"TShirtOverlay.build: {(t1 - t0)*1000:.1f} ms | apply: {(t2 - t1)*1000:.1f} ms | texels: {len(ov.sy)}")
    shirt_px = res[ov.sy[ov.shirt_alpha > 0.99], ov.sx[ov.shirt_alpha > 0.99]]
    print(f"Tişört RGB ort: {shirt_px.mean(0).round(1)} min/max: {shirt_px.min()}/{shirt_px.max()}")
