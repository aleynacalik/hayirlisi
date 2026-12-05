"""Yapay test (gerçek yüz yok): FLAME'in üretemeyeceği burun deformasyonunu refine_nose geri bulabiliyor mu?
Kullanım: python -m geometry.test_nose_synth"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .fit import Fitter
from .nose import nose_mask, refine_nose

rng = np.random.default_rng(2)
F = Fitter(); dev = F.dev
b = np.zeros(100, np.float32); b[:30] = rng.normal(0, 1.0, 30)
with torch.no_grad():
    Vt = F.flame(torch.tensor(b, device=dev)[None])[0].cpu().numpy().astype(np.float64)
V0 = F.flame()[0].cpu().numpy().astype(np.float64)
idx, m = nose_mask(Vt)
print("burun maskesi köşe sayısı:", len(idx))
# FLAME dışı deformasyon: uç +4 mm (z), sırt 2 mm kemer
tip, rh = Vt[3564], Vt[3521]
d_tip = 0.004 * np.exp(-((Vt - tip) ** 2).sum(1) / (2 * 0.008 ** 2))
d_rh = 0.002 * np.exp(-((Vt - rh) ** 2).sum(1) / (2 * 0.006 ** 2))
Vt2 = Vt.copy(); Vt2[:, 2] += d_tip + d_rh
Vt2[:, 2] += 0  # sadece z
with torch.no_grad():
    Pt = F.emb.points(torch.tensor(Vt2, dtype=torch.float32, device=dev)).cpu().numpy().astype(np.float64)

obs = {}
for view, yaw in (("front", 0), ("right45", 40), ("left45", -40)):
    R = Rotation.from_euler("yxz", [yaw + rng.normal(0, 2), rng.normal(0, 3), rng.normal(0, 2)], degrees=True).as_matrix()
    s = rng.uniform(2800, 3400); t = np.array([800.0, 800.0])
    c = Pt @ R.T
    u = s * c[:, 0] + t[0] + rng.normal(0, 0.7, len(Pt)); v = -s * c[:, 1] + t[1] + rng.normal(0, 0.7, len(Pt))
    lm2d = np.zeros((478, 2)); lm3d = np.zeros((478, 3)); ii = F.emb.mp_idx
    lm2d[ii] = np.stack([u, v], 1); lm3d[ii] = np.stack([u, -v, s * c[:, 2] + rng.normal(0, 15, len(Pt))], 1)
    obs[view] = dict(lm2d=lm2d, lm3d=lm3d, wh=(1600, 1600))

res = F.fit_observations(obs)
res2 = refine_nose(F, res, obs)
tipd = np.linalg.norm(Vt2 - tip, axis=1)
nose = tipd < 0.03
rms = lambda V: np.sqrt(((V[nose] - Vt2[nose]) ** 2).sum(1).mean()) * 1000
print(f"burun RMS (mm): şablon {rms(V0):.2f} -> oturtma {rms(res.verts):.2f} -> ince ayar {rms(res2.verts):.2f}")
print(f"uç yüksekliği z (mm): gerçek {Vt2[3564,2]*1000:.1f}  oturtma {res.verts[3564,2]*1000:.1f}  ince ayar {res2.verts[3564,2]*1000:.1f}")
print(f"sırt kemeri z (mm): gerçek {Vt2[3521,2]*1000:.1f}  oturtma {res.verts[3521,2]*1000:.1f}  ince ayar {res2.verts[3521,2]*1000:.1f}")
print("burun izdüşüm hatası px:", {k: round(v['nose'], 2) for k, v in res2.reproj_px.items()})
print("ofset:", res2.nose_info)
# dikiş: maske kenarı komşu köşe farkı
d = np.linalg.norm(res2.verts - res.verts, axis=1)
print(f"maske dışı en büyük değişim (mm): {np.delete(d, idx).max()*1000:.4f}")
