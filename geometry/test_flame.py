"""Rastgele β ile FLAME mesh'i üret, OBJ yaz. Kullanım: python geometry/test_flame.py [cikti_klasoru]"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flame import FlameLinear, write_obj  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "outputs"
out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = FlameLinear(device=dev)
torch.manual_seed(0)
beta = torch.randn(1, 100, device=dev)
V = m(beta=beta, psi=torch.zeros(1, 20, device=dev))[0].cpu().numpy()
V0 = m()[0].cpu().numpy()
write_obj(out / "flame_template.obj", V0, m.faces)
write_obj(out / "flame_random_beta.obj", V, m.faces)
print("device:", dev)
print("köşe sayısı:", V.shape[0], "(beklenen 5023)", "OK" if V.shape[0] == 5023 else "HATA")
print("üçgen sayısı:", m.faces.shape[0])
print("şablon boyu (y, mm): %.0f" % ((V0[:, 1].max() - V0[:, 1].min()) * 1000))
print("rastgele β ort. kayma (mm): %.1f" % (abs(V - V0).mean() * 1000))
