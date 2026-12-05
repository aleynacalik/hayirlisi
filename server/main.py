"""FastAPI iskeleti (K2). Uc noktalar SAHTE yanit doner, PLAN.md bolum 3 bicimiyle.

Calistir (repo kokunden):
    .venv\\Scripts\\python -m uvicorn server.main:app --host 0.0.0.0 --port 8000

  --host 0.0.0.0: ayni agdaki MacBook (K3) baglanabilsin. Windows guvenlik duvari sorarsa "ozel ag"a izin ver.

Gizlilik (CLAUDE.md): uretilen modeller repo disinda durur. Klasor HACK_DATA_DIR ortam
degiskeniyle verilir, yoksa ~/hack_data. Yuklenen fotograflar diske yazilmaz, sahte
yanit onlari acmaz.
"""
import os
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from texture.glb import write_glb
from texture.make_test_glb import make_checker, make_uv_sphere

DATA_DIR = Path(os.environ.get("HACK_DATA_DIR", Path.home() / "hack_data"))
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)   # StaticFiles klasor yoksa acilista patlar
MOCK_GLB = MODELS_DIR / "_mock" / "model.glb"

SLOTS = ("front", "right45", "left45", "right90", "left90")
# Ornek yanittaki isaret: sol capraz negatif (PLAN 3). Sag pozitif.
SLOT_YAW = {"front": 0.0, "right45": 45.0, "left45": -45.0, "right90": 90.0, "left90": -90.0}
MOCK_WARNING = "Sahte yanıt: gerçek analiz henüz bağlı değil"

MOCK_RADIUS = 0.09  # metre


def _on_sphere(x: float, y: float) -> list:
    """Kurenin onunde (+Z) x, y konumundaki nokta, metre."""
    return [x, y, round(float(np.sqrt(MOCK_RADIUS**2 - x**2 - y**2)), 5)]


# +X kisinin solu, bu yuzden alar_l pozitif x.
MOCK_ANCHORS = {
    "nasion": _on_sphere(0.0, 0.025),
    "rhinion": _on_sphere(0.0, 0.012),
    "pronasale": _on_sphere(0.0, -0.005),
    "subnasale": _on_sphere(0.0, -0.022),
    "alar_l": _on_sphere(0.018, -0.012),
    "alar_r": _on_sphere(-0.018, -0.012),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Gercek surumde MediaPipe, FLAME ve texel_map de burada bir kez yuklenecek (PLAN 1.5).
    verts, faces, uv, flame_idx = make_uv_sphere(radius=MOCK_RADIUS)
    write_glb(MOCK_GLB, verts, faces, uv, make_checker(), flame_idx)
    yield


app = FastAPI(title="Fotoğraftan 3D Burun Simülasyonu", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/models", StaticFiles(directory=MODELS_DIR), name="models")


@app.post("/api/check")
async def check(image: UploadFile = File(...), slot: str = Form(...)):
    """Her fotoğraf yüklenir yüklenmez çağrılır (F2). multipart: image, slot."""
    if slot not in SLOTS:
        raise HTTPException(status_code=422, detail=f"slot şunlardan biri olmalı: {', '.join(SLOTS)}")
    if not image.size:
        return {"ok": False, "slot_detected": slot, "yaw": 0.0, "warnings": ["Dosya boş görünüyor"]}
    return {"ok": True, "slot_detected": slot, "yaw": SLOT_YAW[slot], "warnings": [MOCK_WARNING]}


@app.post("/api/reconstruct")
def reconstruct(
    front: UploadFile = File(...),
    right45: UploadFile = File(...),
    left45: UploadFile = File(...),
    right90: UploadFile | None = File(None),
    left90: UploadFile | None = File(None),
    video: UploadFile | None = File(None),
):
    """Üç zorunlu fotoğraftan model üretir. Şimdilik hazır kürenin kopyasını döner."""
    t0 = time.perf_counter()
    model_id = uuid.uuid4().hex[:12]
    dest = MODELS_DIR / model_id / "model.glb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MOCK_GLB, dest)
    glb_s = time.perf_counter() - t0
    return {
        "model_url": f"/models/{model_id}/model.glb",
        "anchors": MOCK_ANCHORS,
        "seconds": {"check": 0.0, "fit": 0.0, "nose": 0.0, "texture": 0.0,
                    "glb": round(glb_s, 3), "total": round(time.perf_counter() - t0, 3)},
        "warnings": [MOCK_WARNING],
    }
