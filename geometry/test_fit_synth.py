"""Yapay test (gerçek yüz yok): bilinen β, ψ ve kameralarla 105 nokta üret, oturtma geri bulabiliyor mu?
Kullanım: python -m geometry.test_fit_synth"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .fit import Fitter

rng = np.random.default_rng(1)
F = Fitter()
dev = F.dev
beta_true = np.zeros(100, np.float32); beta_true[:30] = rng.normal(0, 1.0, 30)
psi_true = np.zeros(20, np.float32); psi_true[:5] = rng.normal(0, 0.4, 5)
with torch.no_grad():
    Vt = F.flame(torch.tensor(beta_true, device=dev)[None], torch.tensor(psi_true, device=dev)[None])
    Pt = F.emb.points(Vt)[0].cpu().numpy().astype(np.float64)
Vt = Vt[0].cpu().numpy()

W = H = 1600
obs = {}
for view, yaw in (("front", 0), ("right45", 40), ("left45", -40)):
    R = Rotation.from_euler("yxz", [yaw + rng.normal(0, 2), rng.normal(0, 3), rng.normal(0, 2)], degrees=True).as_matrix()
    s = rng.uniform(2800, 3400)
    t = np.array([800 + rng.normal(0, 30), 800 + rng.normal(0, 30)])
    c = Pt @ R.T
    u = s * c[:, 0] + t[0] + rng.normal(0, 0.7, len(Pt))
    v = -s * c[:, 1] + t[1] + rng.normal(0, 0.7, len(Pt))
    lm2d = np.zeros((478, 2)); lm3d = np.zeros((478, 3))
    ii = F.emb.mp_idx
    lm2d[ii] = np.stack([u, v], 1)
    lm3d[ii] = np.stack([u, -v, s * c[:, 2] + rng.normal(0, 15, len(Pt))], 1)
    obs[view] = dict(lm2d=lm2d, lm3d=lm3d, wh=(W, H))

res = F.fit_observations(obs)
tip = Vt[3564]
nose = np.linalg.norm(Vt - tip, axis=1) < 0.03
face = np.linalg.norm(Vt - tip, axis=1) < 0.10
base = F.flame()[0].cpu().numpy()
rms = lambda a, m: np.sqrt(((a[m] - Vt[m]) ** 2).sum(1).mean()) * 1000
print(f"süre: {res.seconds:.1f} sn  cihaz: {dev}")
for v, e in res.reproj_px.items():
    print(f"  {v:8s} izdüşüm hatası: tüm {e['all']:.2f} px, burun {e['nose']:.2f} px")
print(f"yüz bölgesi RMS (mm): şablon {rms(base, face):.2f} -> oturtma {rms(res.verts, face):.2f}")
print(f"burun bölgesi RMS (mm): şablon {rms(base, nose):.2f} -> oturtma {rms(res.verts, nose):.2f}")
