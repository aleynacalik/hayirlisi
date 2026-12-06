"""FLAME kanonik 3B kulak geometrisiyle birebir uyumlu, yerel yanak teni + sıcak 3B AO/eğrilik kulak sentezi.

Neden?
- MediaPipe yüz noktalarında kulak yoktur; FLAME kulağı sabit ortalama konumdadır.
- 90°/45° fotoğraftan doğrudan yansıtılan kulak dokusu 5–20 px kamera/geometri kaymasıyla
  3B kulak çıkıntılarının üzerinde çift gölge, siyah saç yaması ve kopuk kenar üretir.
- Bu modül kişinin kulak önü yanağındaki gerçek ten rengini (sakal/saç ayıklanarak Lab'da)
  örnekler, FLAME'in gerçek 3B kulak geometrisi üzerinde Möller-Trumbore ışın izlemeli sıcak
  alt-yüzey ortam gölgesi (subsurface AO) + işaretli ortalama eğrilik (helix/antihelix/tragus
  vurgusu ve concha/scapha kıvrım gölgesi) uygular ve yanak/saç sınırına C2 yumuşak Lab
  geçişiyle harmanlar.

Kullanım:
    from texture.ear import EarSynthesizer

    ear_synth = EarSynthesizer.build(atlas, faces, canon_verts_glb, flame_verts_5023, flame_faces)
    texture = ear_synth.apply(texture, visible, fit_verts_5023, flame_idx)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt

from texture.glb import compute_normals
from texture.occlusion import vertex_openness


def _smootherstep(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-12:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * t * (t * (t * 6.0 - 15.0) + 10.0)).astype(np.float32)


def _rgb_to_lab_flat(rgb: np.ndarray) -> np.ndarray:
    n = len(rgb)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    u8 = np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(0, n, 16384):
        sl = slice(i, min(i + 16384, n))
        out[sl] = cv2.cvtColor(u8[sl, None, :], cv2.COLOR_RGB2LAB)[:, 0, :]
    return out


def _lab_to_rgb_flat(lab: np.ndarray) -> np.ndarray:
    n = len(lab)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    u8 = np.rint(np.clip(lab, 0.0, 255.0)).astype(np.uint8)
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(0, n, 16384):
        sl = slice(i, min(i + 16384, n))
        out[sl] = cv2.cvtColor(u8[sl, None, :], cv2.COLOR_LAB2RGB)[:, 0, :]
    return out


@dataclass(frozen=True)
class EarSynthesizer:
    """Sunucu açılışında bir kez kurulan kanonik 3B kulak sentezi katmanı (~40 ms / model)."""

    shape: tuple[int, int]

    # Etkilenen kulak + temas gölgesi tekselleri (sol/sağ ayrı, önceden hesaplı AO/eğrilik ile)
    sides: tuple[dict, dict]        # (left +X, right -X)

    # Global orta yüz ten referansı tekselleri
    face_ref_y: np.ndarray
    face_ref_x: np.ndarray

    # UV ada kenarı dolgusu (mipmap sızmasını sıfırlar)
    pad_dy: np.ndarray | None
    pad_dx: np.ndarray | None
    pad_sy: np.ndarray | None
    pad_sx: np.ndarray | None

    @classmethod
    def build(
        cls,
        atlas,
        faces: np.ndarray,
        canon_verts_glb: np.ndarray,
        flame_verts_5023: np.ndarray,
        flame_faces: np.ndarray,
        flame_idx: np.ndarray | None = None,
    ) -> "EarSynthesizer":
        tri = np.asarray(atlas.triangle)
        bary = np.asarray(atlas.barycentric, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        flame_faces = np.asarray(flame_faces, dtype=np.int64)
        V_c = np.asarray(flame_verts_5023, dtype=np.float32)
        v_glb = np.asarray(canon_verts_glb, dtype=np.float32)
        h, w = tri.shape

        # Kanonik kafa koordinat normalizasyonu (beta/psi/refine_nose'tan tamamen bağımsız)
        y_min, y_max = float(V_c[:, 1].min()), float(V_c[:, 1].max())
        z_min, z_max = float(V_c[:, 2].min()), float(V_c[:, 2].max())
        y_span = max(y_max - y_min, 1e-6)
        z_span = max(z_max - z_min, 1e-6)
        head_v = (V_c[:, 1] - y_min) / y_span > 0.45
        x_head = max(abs(float(V_c[head_v, 0].min())), abs(float(V_c[head_v, 0].max())), 1e-6)

        # 5023 FLAME köşelerinde sıcak 3B AO + işaretli ortalama eğrilik (bir kez hesaplanır!)
        x_hv = np.abs(V_c[:, 0]) / x_head
        y_rv = (V_c[:, 1] - y_min) / y_span
        z_rv = (V_c[:, 2] - z_min) / z_span
        ear_ao_region = (x_hv >= 0.60) & (y_rv >= 0.43) & (y_rv <= 0.71) & (z_rv >= 0.305) & (z_rv <= 0.525)
        ao_env = (
            _smootherstep(x_hv, 0.60, 0.645)
            * _smootherstep(y_rv, 0.43, 0.455) * (1.0 - _smootherstep(y_rv, 0.685, 0.71))
            * _smootherstep(z_rv, 0.305, 0.330) * (1.0 - _smootherstep(z_rv, 0.500, 0.525))
        ).astype(np.float32)

        openness = vertex_openness(V_c, flame_faces, ear_ao_region, rays=64, reach=0.028)
        t_ao = np.clip((openness - 0.18) / (0.86 - 0.18), 0.0, 1.0)
        s_ao = t_ao * t_ao * (3.0 - 2.0 * t_ao)
        occ = ((1.0 - s_ao) * ao_env).astype(np.float32)
        ear_dark_rgb = np.array([0.58, 0.45, 0.41], dtype=np.float32)
        ao_v5 = (1.0 - occ[:, None] * (1.0 - ear_dark_rgb[None, :])).astype(np.float32)

        n5 = len(V_c)
        edges = np.concatenate([flame_faces[:, [0, 1]], flame_faces[:, [1, 2]], flame_faces[:, [2, 0]]])
        adj = sp.coo_matrix((np.ones(len(edges), dtype=np.float32), (edges[:, 0], edges[:, 1])), shape=(n5, n5)).tocsr()
        adj = ((adj + adj.T) > 0).astype(np.float32)
        adj.setdiag(0.0)
        adj.eliminate_zeros()
        deg = np.maximum(np.asarray(adj.sum(1)).ravel(), 1.0).astype(np.float32)
        smooth_a = (adj + sp.eye(n5, dtype=np.float32)).tocsr()
        smooth_deg = np.maximum(np.asarray(smooth_a.sum(1)).ravel(), 1.0).astype(np.float32)
        smooth_mat = sp.diags(1.0 / smooth_deg) @ smooth_a

        normals = compute_normals(V_c, flame_faces)
        avg_v = (adj @ V_c) / deg[:, None]
        signed_curv = ((V_c - avg_v) * normals).sum(axis=1).astype(np.float32)
        signed_curv = (smooth_mat @ signed_curv).astype(np.float32)
        c_norm = (np.tanh(signed_curv / 0.00085) * ao_env).astype(np.float32)
        ridge_mult = 1.0 + np.maximum(c_norm, 0.0)[:, None] * np.array([0.055, 0.032, 0.025], dtype=np.float32)
        crease_mult = 1.0 + np.minimum(c_norm, 0.0)[:, None] * np.array([0.080, 0.110, 0.120], dtype=np.float32)
        shade_v5 = np.clip(ao_v5 * ridge_mult * crease_mult, 0.35, 1.08).astype(np.float32)

        if flame_idx is None:
            # v_glb konumlarından FLAME indeksini çıkar
            from scipy.spatial import cKDTree
            _, fidx = cKDTree(V_c).query(v_glb)
        else:
            fidx = np.asarray(flame_idx, dtype=np.int64)
        ao_glb = ao_v5[fidx]
        shade_glb = shade_v5[fidx]

        surface = tri >= 0
        sy, sx = np.nonzero(surface)
        corners = faces[tri[sy, sx]]
        bw = bary[sy, sx]
        pos = (bw[:, :, None] * v_glb[corners]).sum(axis=1).astype(np.float32)

        x_s = pos[:, 0] / x_head
        x_h = np.abs(x_s)
        y_r = (pos[:, 1] - y_min) / y_span
        z_r = (pos[:, 2] - z_min) / z_span

        fref = (x_h <= 0.55) & (y_r >= 0.48) & (y_r <= 0.68) & (z_r >= 0.62)
        face_ref_y = sy[fref][::2].astype(np.int32)
        face_ref_x = sx[fref][::2].astype(np.int32)

        # Sıkı 3B kulak karışım ağırlığı: çıkıntılı kulak kepçesi + en derin concha/kulak kanalı (x_h>=0.644);
        # kulağın arkasındaki/üstündeki kafatası saçına ve boyun altına kesinlikle taşmaz.
        w_x_pinna = _smootherstep(x_h, 0.815, 0.865)
        w_x_concha = (
            _smootherstep(x_h, 0.600, 0.640)
            * _smootherstep(z_r, 0.382, 0.410)
            * _smootherstep(y_r, 0.496, 0.522)
            * (1.0 - _smootherstep(y_r, 0.616, 0.642))
        )
        w_x = np.maximum(w_x_pinna, w_x_concha)
        w_y = _smootherstep(y_r, 0.468, 0.495) * (1.0 - _smootherstep(y_r, 0.648, 0.672))
        w_zf = 1.0 - _smootherstep(z_r, 0.460, 0.488)
        w_zb = _smootherstep(z_r, 0.365, 0.395)
        pinna_back = _smootherstep(x_h, 0.840, 0.880) * _smootherstep(z_r, 0.342, 0.368)
        w_ear_all = np.clip(w_x * w_y * np.maximum(w_zb, pinna_back) * w_zf, 0.0, 1.0).astype(np.float32)

        in_box_all = (x_h >= 0.60) & (y_r >= 0.43) & (y_r <= 0.71) & (z_r >= 0.305) & (z_r <= 0.525)
        active_grid = np.zeros((h, w), dtype=bool)

        def _grain_3d(pts: np.ndarray) -> np.ndarray:
            p_mm = pts * 1000.0
            g1 = np.sin(2.4 * p_mm[:, 0] + 1.9 * p_mm[:, 1] + 2.1 * p_mm[:, 2]) * np.cos(
                2.1 * p_mm[:, 1] - 2.3 * p_mm[:, 2] + 1.4 * p_mm[:, 0]
            )
            g2 = np.sin(5.1 * p_mm[:, 0] - 4.7 * p_mm[:, 1] + 3.9 * p_mm[:, 2]) * np.cos(
                4.8 * p_mm[:, 2] + 5.3 * p_mm[:, 0] - 3.6 * p_mm[:, 1]
            )
            return (0.55 * g1 + 0.45 * g2).astype(np.float32)

        sides = []
        for sign in (1.0, -1.0):
            m = in_box_all & (sign * x_s > 0.0)
            s_y = sy[m].astype(np.int32)
            s_x = sx[m].astype(np.int32)
            active_grid[s_y, s_x] = True
            grain = _grain_3d(pos[m])
            sc = corners[m]
            sb = bw[m][:, :, None]
            tex_ao = (sb * ao_glb[sc]).sum(axis=1).astype(np.float32)
            tex_shade = (sb * shade_glb[sc]).sum(axis=1).astype(np.float32)

            # Öne kaymış 2B fotoğraf kulağı etkilenmesin diye yanak örneklemesi z_r >= 0.585'te yapılır
            pre = (
                (sign * x_s >= 0.48) & (sign * x_s <= 0.80)
                & (y_r >= 0.48) & (y_r <= 0.64)
                & (z_r >= 0.585) & (z_r <= 0.700)
            )
            # Kulak önü (preauricular) 2B düz kulak izi temizleme bandı ve ön yanak referans şeridi
            clean_box = (
                (sign * x_s >= 0.66)
                & (y_r >= 0.455) & (y_r <= 0.668)
                & (z_r >= 0.455) & (z_r <= 0.605)
            )
            cy = sy[clean_box].astype(np.int32)
            cx = sx[clean_box].astype(np.int32)
            active_grid[cy, cx] = True
            ant_box = (
                (sign * x_s >= 0.50) & (sign * x_s <= 0.84)
                & (y_r >= 0.450) & (y_r <= 0.670)
                & (z_r >= 0.590) & (z_r <= 0.685)
            )
            sides.append(
                dict(
                    sy=s_y,
                    sx=s_x,
                    tex_ao=tex_ao,
                    tex_shade=tex_shade,
                    w_ear=w_ear_all[m].astype(np.float32),
                    cartilage_w=_smootherstep(x_h[m], 0.78, 0.92).astype(np.float32),
                    grain=grain,
                    pre_y=sy[pre][::2].astype(np.int32),
                    pre_x=sx[pre][::2].astype(np.int32),
                    cy=cy,
                    cx=cx,
                    c_xh=x_h[clean_box].astype(np.float32),
                    c_yr=y_r[clean_box].astype(np.float32),
                    c_zr=z_r[clean_box].astype(np.float32),
                    c_grain=_grain_3d(pos[clean_box]),
                    ay=sy[ant_box][::2].astype(np.int32),
                    ax=sx[ant_box][::2].astype(np.int32),
                    a_yr=y_r[ant_box][::2].astype(np.float32),
                )
            )

        pad_dy = pad_dx = pad_sy = pad_sx = None
        if surface.any() and not surface.all() and active_grid.any():
            nearest = distance_transform_edt(~surface, return_distances=False, return_indices=True)
            bg_y, bg_x = np.nonzero(~surface)
            src_y = nearest[0][bg_y, bg_x]
            src_x = nearest[1][bg_y, bg_x]
            near_ear = active_grid[src_y, src_x]
            if near_ear.any():
                pad_dy = bg_y[near_ear].astype(np.int32)
                pad_dx = bg_x[near_ear].astype(np.int32)
                pad_sy = src_y[near_ear].astype(np.int32)
                pad_sx = src_x[near_ear].astype(np.int32)

        return cls(
            shape=(h, w),
            sides=(sides[0], sides[1]),
            face_ref_y=face_ref_y,
            face_ref_x=face_ref_x,
            pad_dy=pad_dy,
            pad_dx=pad_dx,
            pad_sy=pad_sy,
            pad_sx=pad_sx,
        )

    def apply(
        self,
        texture: np.ndarray,
        visible: np.ndarray,
        fit_verts_5023: np.ndarray | None = None,
        flame_idx: np.ndarray | None = None,
        hair_mask: np.ndarray | None = None,
        hair_prob: np.ndarray | None = None,
        ear_shift: list[tuple[float | None, float]] | None = None,
    ) -> np.ndarray:
        """Dokuya her iki kulak için kulak-önü çift-kulak temizliği + 3B AO/eğrilikli dikişsiz kulak sentezi uygular."""
        tex = np.asarray(texture)
        vis = np.asarray(visible, dtype=bool)
        if tex.shape[:2] != self.shape:
            raise ValueError(f"doku boyutu {tex.shape[:2]} katman boyutuyla {self.shape} uyuşmuyor")

        out = tex.copy()

        # Global orta yüz temiz ten referansı (Lab)
        fref_ok = vis[self.face_ref_y, self.face_ref_x]
        if hair_prob is not None:
            fref_ok = fref_ok & (hair_prob[self.face_ref_y, self.face_ref_x] < 0.25)
        elif hair_mask is not None:
            fref_ok = fref_ok & (~hair_mask[self.face_ref_y, self.face_ref_x])
        if fref_ok.sum() >= 32:
            ref_rgb = tex[self.face_ref_y[fref_ok], self.face_ref_x[fref_ok]]
        elif vis.any():
            ref_rgb = tex[vis][::max(1, int(vis.sum()) // 2048)]
        else:
            return out
        ref_labs = _rgb_to_lab_flat(ref_rgb)
        lo_r, hi_r = np.percentile(ref_labs[:, 0], [45.0, 80.0])
        mid_r = (ref_labs[:, 0] >= lo_r) & (ref_labs[:, 0] <= hi_r)
        ref_lab = np.median(ref_labs[mid_r] if mid_r.sum() >= 16 else ref_labs, axis=0).astype(np.float32)

        n_ybins = 16
        y_lo_b, y_hi_b = 0.450, 0.670
        bin_edges = np.linspace(y_lo_b, y_hi_b, n_ybins + 1, dtype=np.float32)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        for side_idx, side in enumerate(self.sides):
            sy, sx = side["sy"], side["sx"]
            if not len(sy):
                continue

            pre_y, pre_x = side["pre_y"], side["pre_x"]
            pre_ok = vis[pre_y, pre_x]
            if hair_prob is not None:
                pre_ok = pre_ok & (hair_prob[pre_y, pre_x] < 0.25)
            elif hair_mask is not None:
                pre_ok = pre_ok & (~hair_mask[pre_y, pre_x])

            base_lab = ref_lab.copy()
            skin_l_std = 2.0
            if pre_ok.sum() >= 24:
                pre_labs = _rgb_to_lab_flat(tex[pre_y[pre_ok], pre_x[pre_ok]])
                chroma_d = np.hypot(pre_labs[:, 1] - ref_lab[1], pre_labs[:, 2] - ref_lab[2])
                clean = (
                    (pre_labs[:, 0] >= ref_lab[0] - 28.0)
                    & (pre_labs[:, 0] <= ref_lab[0] + 22.0)
                    & (chroma_d <= 18.0)
                )
                n_clean = int(clean.sum())
                if n_clean >= 16:
                    c_labs = pre_labs[clean]
                    p30, p75 = np.percentile(c_labs[:, 0], [30.0, 75.0])
                    mid = (c_labs[:, 0] >= p30) & (c_labs[:, 0] <= p75)
                    loc_slice = c_labs[mid] if mid.sum() >= 12 else c_labs
                    local_lab = np.median(loc_slice, axis=0).astype(np.float32)
                    alpha_loc = float(np.clip(n_clean / 160.0, 0.0, 1.0))
                    base_lab = (alpha_loc * local_lab + (1.0 - alpha_loc) * ref_lab).astype(np.float32)
                    skin_l_std = float(np.clip(c_labs[:, 0].std() * 0.22, 1.2, 3.2))

            # 1) Kulak önü düz 2B fotoğraf kulağı temizliği (yalnız o yanda öne kayma/kulak kıvrımı varsa!)
            cy, cx = side["cy"], side["cx"]
            if len(cy) > 0:
                ay, ax, a_yr = side["ay"], side["ax"], side["a_yr"]
                ant_ok = vis[ay, ax]
                if hair_prob is not None:
                    ant_ok = ant_ok & (hair_prob[ay, ax] < 0.25)
                elif hair_mask is not None:
                    ant_ok = ant_ok & (~hair_mask[ay, ax])

                cheek_med = np.broadcast_to(base_lab, (n_ybins, 3)).copy()
                skin_bins = np.broadcast_to(base_lab, (n_ybins, 3)).copy()
                ant_spreads: list[float] = []
                if ant_ok.sum() >= 32:
                    a_labs = _rgb_to_lab_flat(out[ay[ant_ok], ax[ant_ok]])
                    a_yb = np.clip(
                        ((a_yr[ant_ok] - y_lo_b) / (y_hi_b - y_lo_b) * n_ybins).astype(np.int32),
                        0, n_ybins - 1,
                    )
                    a_cd = np.hypot(a_labs[:, 1] - ref_lab[1], a_labs[:, 2] - ref_lab[2])
                    a_clean = (
                        (a_labs[:, 0] >= ref_lab[0] - 28.0)
                        & (a_labs[:, 0] <= ref_lab[0] + 22.0)
                        & (a_cd <= 18.0)
                    )
                    for b in range(n_ybins):
                        mb = a_yb == b
                        if mb.sum() >= 12:
                            bl = a_labs[mb]
                            cheek_med[b] = np.median(bl, axis=0)
                            p10, p90 = np.percentile(bl[:, 0], [10.0, 90.0])
                            ant_spreads.append(float(p90 - p10))
                            mb_c = mb & a_clean
                            if mb_c.sum() >= 10:
                                skin_bins[b] = np.median(a_labs[mb_c], axis=0)
                            else:
                                skin_bins[b] = 0.35 * cheek_med[b] + 0.65 * base_lab
                # Yükseklik boyunca [0.25, 0.5, 0.25] pürüzsüzleştir
                for arr in (cheek_med, skin_bins):
                    for ch in range(3):
                        arr[:, ch] = np.convolve(np.pad(arr[:, ch], 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

                s_geo, z_geo = 0.0, 0.0
                if ear_shift is not None and side_idx < len(ear_shift):
                    z_back, behind_hair = ear_shift[side_idx]
                    if z_back is not None and z_back > 0.388 and not (behind_hair > 0.60 and z_back > 0.49):
                        delta_z = float(z_back - 0.378)
                        z_geo = float(np.clip(0.480 + delta_z + 0.022, 0.510, 0.598))
                        s_geo = float(_smootherstep(np.array([delta_z], dtype=np.float32), 0.012, 0.036)[0])

                s_lab, z_lab = 0.0, 0.0
                c_yr, c_zr, c_xh = side["c_yr"], side["c_zr"], side["c_xh"]
                mid_c = (
                    vis[cy, cx]
                    & (c_yr >= 0.490) & (c_yr <= 0.625)
                    & (c_zr >= 0.475) & (c_zr <= 0.580)
                    & (c_xh >= 0.70)
                )
                if hair_prob is not None:
                    mid_c &= hair_prob[cy, cx] < 0.22
                elif hair_mask is not None:
                    mid_c &= ~hair_mask[cy, cx]
                if mid_c.sum() >= 64:
                    pre_c_labs = _rgb_to_lab_flat(out[cy[mid_c], cx[mid_c]])
                    exp_L = np.interp(c_yr[mid_c], bin_centers, cheek_med[:, 0])
                    dark_ex = exp_L - pre_c_labs[:, 0]
                    d85 = float(np.percentile(dark_ex, 85.0))
                    p10_c, p90_c = np.percentile(pre_c_labs[:, 0], [10.0, 90.0])
                    pre_sp = float(p90_c - p10_c)
                    ant_sp = float(np.median(ant_spreads)) if ant_spreads else 12.0
                    if (d85 > 12.5 and pre_sp > ant_sp + 7.0) or (d85 > 22.0):
                        z_anom_max = 0.505
                        z_mid = c_zr[mid_c]
                        for z0 in np.linspace(0.475, 0.565, 10):
                            zb = (z_mid >= z0) & (z_mid < z0 + 0.015)
                            if zb.sum() >= 12 and float(np.percentile(dark_ex[zb], 85.0)) > 9.0:
                                z_anom_max = float(z0 + 0.015)
                        z_lab = float(np.clip(z_anom_max + 0.028, 0.525, 0.595))
                        s_lab = float(np.clip((d85 - 11.5) / 9.5, 0.0, 1.0))

                clean_strength = max(s_geo, s_lab)
                z_clean_end = max(z_geo if s_geo > 0.0 else 0.0, z_lab if s_lab > 0.0 else 0.0)
                if clean_strength > 0.02 and z_clean_end > 0.495:
                    w_cz = 1.0 - _smootherstep(c_zr, z_clean_end - 0.038, z_clean_end)
                    w_cy = _smootherstep(c_yr, 0.456, 0.486) * (1.0 - _smootherstep(c_yr, 0.635, 0.665))
                    w_cx = _smootherstep(c_xh, 0.675, 0.735)
                    if hair_prob is not None:
                        hair_keep = _smootherstep(hair_prob[cy, cx], 0.16, 0.42)
                    elif hair_mask is not None:
                        hair_keep = hair_mask[cy, cx].astype(np.float32)
                    else:
                        hair_keep = 0.0
                    w_clean = (clean_strength * w_cz * w_cy * w_cx * (1.0 - hair_keep)).astype(np.float32)
                    act = w_clean > 1e-3
                    if act.any():
                        ac_y, ac_x = cy[act], cx[act]
                        ac_yr = c_yr[act]
                        ac_gr = side["c_grain"][act]
                        tgt_lab = np.empty((int(act.sum()), 3), dtype=np.float32)
                        for ch in range(3):
                            tgt_lab[:, ch] = np.interp(ac_yr, bin_centers, skin_bins[:, ch])
                        tgt_lab[:, 0] = np.clip(tgt_lab[:, 0] + ac_gr * skin_l_std, 0.0, 255.0)
                        tgt_lab[:, 1] = np.clip(tgt_lab[:, 1] + ac_gr * (0.28 * skin_l_std), 0.0, 255.0)
                        orig_c_lab = _rgb_to_lab_flat(out[ac_y, ac_x])
                        wa = w_clean[act][:, None]
                        out[ac_y, ac_x] = np.rint(
                            np.clip(_lab_to_rgb_flat((1.0 - wa) * orig_c_lab + wa * tgt_lab), 0.0, 255.0)
                        ).astype(np.uint8)

            # 2) 3B FLAME kulak geometrisiyle birebir uyumlu sıcak alt-yüzey AO + eğrilik kulak sentezi
            cw = side["cartilage_w"]
            blush_scale = float(np.clip((base_lab[0] - 60.0) / 140.0, 0.35, 1.0))
            ear_lab = np.broadcast_to(base_lab, (len(sy), 3)).copy()
            ear_lab[:, 0] = np.clip(ear_lab[:, 0] - 1.5 * cw + side["grain"] * skin_l_std, 0.0, 255.0)
            ear_lab[:, 1] = np.clip(ear_lab[:, 1] + 2.4 * blush_scale * cw + side["grain"] * (0.28 * skin_l_std), 0.0, 255.0)
            ear_lab[:, 2] = np.clip(ear_lab[:, 2] + 0.8 * blush_scale * cw, 0.0, 255.0)

            tex_ao = side["tex_ao"]
            tex_shade = side["tex_shade"]
            ear_shaded_rgb = np.clip(_lab_to_rgb_flat(ear_lab) * tex_shade, 0.0, 255.0)

            w_ear = side["w_ear"][:, None]
            orig_rgb = out[sy, sx].astype(np.float32)
            orig_shadowed = orig_rgb * (1.0 - 0.65 * (1.0 - w_ear) * (1.0 - tex_ao))
            final_lab = (1.0 - w_ear) * _rgb_to_lab_flat(orig_shadowed) + w_ear * _rgb_to_lab_flat(ear_shaded_rgb)
            out[sy, sx] = np.rint(np.clip(_lab_to_rgb_flat(final_lab), 0.0, 255.0)).astype(np.uint8)

        if self.pad_dy is not None:
            out[self.pad_dy, self.pad_dx] = out[self.pad_sy, self.pad_sx]
        return out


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
    v5 = fl.template.detach().cpu().numpy().astype(np.float32)
    v_glb_ = v5[mesh["flame_idx"]]

    t0 = time.perf_counter()
    synth = EarSynthesizer.build(atlas_, mesh["faces"], v_glb_, v5, fl.faces)
    t1 = time.perf_counter()
    dummy = np.full((*atlas_.triangle.shape, 3), [196, 158, 136], dtype=np.uint8)
    vis_ = atlas_.triangle >= 0
    res = synth.apply(dummy, vis_, v5, mesh["flame_idx"])
    t2 = time.perf_counter()
    print(f"EarSynthesizer.build: {(t1-t0)*1000:.1f} ms | apply: {(t2-t1)*1000:.1f} ms")
    for idx, side in enumerate(synth.sides):
        vals = res[side["sy"], side["sx"]]
        print(f"  side {idx}: texels={len(vals)}  rgb_min={vals.min(0)}  rgb_mean={vals.mean(0).round(1)}  rgb_max={vals.max(0)}")
