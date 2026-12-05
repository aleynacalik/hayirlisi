"""FLAME'in resmi MediaPipe embedding'inden contract/mp2flame.npz üretir ve şablonda sağlamasını yapar.
Kullanım: python geometry/make_mp2flame.py <mediapipe_landmark_embedding.npz> <flame.npz> <cikti.npz>"""
import sys
import numpy as np

emb, flame, out = sys.argv[1:4]
e, f = np.load(emb), np.load(flame)
mp = e["landmark_indices"].astype(np.int32)
tri = e["lmk_face_idx"].astype(np.int32)
bary = e["lmk_b_coords"].astype(np.float32)
order = np.argsort(mp)
mp, tri, bary = mp[order], tri[order], bary[order]
V, F = f["v_template"], f["f"].astype(np.int64)
P = (V[F[tri]] * bary[:, :, None]).sum(1)          # şablon üzerindeki konumlar
np.savez(out, mp_idx=mp, tri=tri, bary=bary)
pos = dict(zip(mp.tolist(), P))
print("nokta sayısı:", len(mp))
print("burun ucu (mp4) z:", round(float(pos[4][2]), 4), "| en öndeki eşleme z:", round(float(P[:, 2].max()), 4))
print("mp4 x (sıfıra yakın olmalı):", round(float(pos[4][0]) * 1000, 2), "mm")
print("göz: mp33 x:", round(float(pos[33][0]) * 1000, 1), " mp263 x:", round(float(pos[263][0]) * 1000, 1), "mm")
print("burun yüksekliği (mp168-mp4 y):", round(float(pos[168][1] - pos[4][1]) * 1000, 1), "mm")
print("subnasale-benzeri mp2 y:", round(float(pos[2][1]) * 1000, 1), " mp4 y:", round(float(pos[4][1]) * 1000, 1))
