r"""FastAPI sunucusu (K2), PLAN.md bölüm 3 biçimiyle.

Calistir (repo kokunden):
    .venv\Scripts\python -m uvicorn server.main:app --host 127.0.0.1 --port 8000

FLAME modeli, yüz eşlemesi ve Face Landmarker varsa kişiye özel GLB üretilir.
HACK_PREVIEW_GLB ile bir FLAME şablonu önizlenebilir. Model dosyaları eksikse
test küresi önizlemesi kullanılır.

Önizleme yüklenen fotoğrafları işlemez. Çıktı klasörü HACK_DATA_DIR ile verilir,
varsayılanı ~/hack_data'dır.
"""
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, FiniteFloat
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from server.reconstruction import BadPhoto, REGIONS_PATH, REQUIRED_ASSETS, Reconstructor
from texture.glb import read_glb, write_glb
from texture.make_test_glb import make_checker, make_uv_sphere

DATA_DIR = Path(os.environ.get("HACK_DATA_DIR", Path.home() / "hack_data"))
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)   # StaticFiles klasor yoksa acilista patlar
MOCK_GLB = MODELS_DIR / "_mock" / "model.glb"

SLOTS = ("front", "right45", "left45", "right90", "left90", "right_side", "left_side", "back")
# Ornek yanittaki isaret: sol capraz negatif (PLAN 3). Sag pozitif.
SLOT_YAW = {
    "front": 0.0, "right45": 45.0, "left45": -45.0,
    "right90": 90.0, "left90": -90.0,
    "right_side": 90.0, "left_side": -90.0, "back": 180.0,
}
MOCK_WARNING = "Sahte yanıt: gerçek analiz henüz bağlı değil"
TEMPLATE_WARNING = "Önizleme: FLAME kafa şablonu gösteriliyor."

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


@dataclass(frozen=True)
class PreviewModel:
    glb: bytes
    anchors: dict[str, list[float]]
    warning: str


def load_template_preview(path: Path) -> PreviewModel:
    glb = path.read_bytes()
    model = read_glb(glb)
    anchors = {}
    regions = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))
    for name, index in regions["anchors"].items():
        matches = np.flatnonzero(model["flame_idx"] == index)
        if not matches.size:
            raise ValueError(f"FLAME şablonunda {name} için gereken {index} numaralı köşe bulunamadı")
        anchors[name] = model["verts"][matches[0]].tolist()
    return PreviewModel(glb, anchors, TEMPLATE_WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    template_path = os.environ.get("HACK_PREVIEW_GLB")
    app.state.reconstructor = None
    if template_path:
        app.state.preview = load_template_preview(Path(template_path))
    elif all(path.is_file() for path in REQUIRED_ASSETS):
        app.state.reconstructor = Reconstructor()
    else:
        verts, faces, uv, flame_idx = make_uv_sphere(radius=MOCK_RADIUS)
        write_glb(MOCK_GLB, verts, faces, uv, make_checker(), flame_idx)
        app.state.preview = PreviewModel(MOCK_GLB.read_bytes(), MOCK_ANCHORS, MOCK_WARNING)
    yield


app = FastAPI(title="Fotoğraftan 3D Burun Simülasyonu", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/models", StaticFiles(directory=MODELS_DIR), name="models")


class EditedMesh(BaseModel):
    positions_m: list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]] = Field(min_length=1, max_length=262144)  # alt bölünmüş GLB (2 tur) ~86 bin köşe


@app.post("/api/models/{model_id}/difference")
def difference(model_id: str, mesh: EditedMesh):
    """F16: GLB POSITION sırasındaki düzenlenmiş [x,y,z] metre -> aynı sırada uzaklık (model mm)."""
    if not re.fullmatch(r"[0-9a-f]{12}", model_id):
        raise HTTPException(404, "Model bulunamadı.")
    path = MODELS_DIR / model_id / "model.glb"
    if not path.is_file():
        raise HTTPException(404, "Model bulunamadı.")
    base = read_glb(path, include_texture=False)["verts"]
    if len(mesh.positions_m) != len(base):
        raise HTTPException(422, "Köşe sayısı seçilen modelle uyuşmuyor.")
    with np.errstate(over="ignore"):
        mm = np.linalg.norm(np.asarray(mesh.positions_m) - base, axis=1) * 1000
    if not np.isfinite(mm).all():
        raise HTTPException(422, "Köşe konumları geçersiz.")
    return {"unit": "mm", "distance_mm": mm.tolist(), "max_mm": float(mm.max())}


MODEL_ID = re.compile(r"[0-9a-f]{12}")


def _model_dir(model_id: str) -> Path:
    """Doğrulanmış model klasörü; geçersiz numara ya da GLB'siz klasör 404."""
    if not MODEL_ID.fullmatch(model_id) or not (MODELS_DIR / model_id / "model.glb").is_file():
        raise HTTPException(404, "Model bulunamadı.")
    return MODELS_DIR / model_id


class SavedModel(BaseModel):
    # Kişisel veri: tam ad yerine kısa etiket ("Hasta 3", baş harfler) önerilir.
    label: str = Field(min_length=1, max_length=60)
    values: dict[str, FiniteFloat] = Field(default_factory=dict, max_length=64)


@app.post("/api/models/{model_id}/save")
def save_model(model_id: str, body: SavedModel):
    """Etiketi ve araç değerlerini modelin yanına meta.json olarak yazar (HACK_DATA_DIR içinde)."""
    folder = _model_dir(model_id)
    meta = {"label": body.label.strip() or "Adsız", "values": body.values,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return {"id": model_id, **meta}


@app.get("/api/models")
def list_models():
    """Kaydedilmiş (meta.json'u olan) modeller, en yeni önce."""
    items = []
    for meta_path in MODELS_DIR.glob("*/meta.json"):
        if not MODEL_ID.fullmatch(meta_path.parent.name):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        items.append({"id": meta_path.parent.name, "label": meta.get("label", "Adsız"),
                      "saved_at": meta.get("saved_at", "")})
    return sorted(items, key=lambda item: item["saved_at"], reverse=True)


@app.get("/api/models/{model_id}")
def open_model(model_id: str):
    """Kayıtlı modeli açmak için /api/reconstruct biçiminde yanıt + etiket ve araç değerleri."""
    folder = _model_dir(model_id)
    result, meta = {}, {}
    for name, target in (("result.json", result), ("meta.json", meta)):
        if (folder / name).is_file():
            target.update(json.loads((folder / name).read_text(encoding="utf-8")))
    return {"id": model_id, "model_url": f"/models/{model_id}/model.glb",
            "anchors": result.get("anchors", {}), "warnings": [],
            "label": meta.get("label", ""), "values": meta.get("values", {})}


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str):
    """Modeli ve kaydını diskten siler (yalnız bilinen dosyalar)."""
    folder = _model_dir(model_id)
    for name in ("model.glb", "result.json", "meta.json"):
        (folder / name).unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        pass   # klasörde başka dosya varsa klasör kalır, model yine silinmiştir
    return {"deleted": model_id}


@app.post("/api/check")
def check(request: Request, image: UploadFile = File(...), slot: str = Form(...)):
    """Her fotoğraf yüklenir yüklenmez çağrılır (F2). multipart: image, slot."""
    if slot not in SLOTS:
        raise HTTPException(status_code=422, detail=f"slot şunlardan biri olmalı: {', '.join(SLOTS)}")
    if not image.size:
        return {"ok": False, "slot_detected": slot, "yaw": 0.0, "warnings": ["Dosya boş görünüyor"]}
    pipeline = request.app.state.reconstructor
    if pipeline is not None:
        try:
            return pipeline.check(image.file, slot)
        except BadPhoto as error:
            return {"ok": False, "slot_detected": None, "yaw": None, "warnings": [str(error)]}
    return {"ok": True, "slot_detected": slot, "yaw": SLOT_YAW[slot], "warnings": [MOCK_WARNING]}


@app.post("/api/reconstruct")
def reconstruct(
    request: Request,
    front: UploadFile | None = File(None),
    right45: UploadFile | None = File(None),
    left45: UploadFile | None = File(None),
    right90: UploadFile | None = File(None),
    left90: UploadFile | None = File(None),
    right_side: UploadFile | None = File(None),
    left_side: UploadFile | None = File(None),
    back: UploadFile | None = File(None),
    up: UploadFile | None = File(None),
    down: UploadFile | None = File(None),
    video: UploadFile | None = File(None),
):
    """Yüklenen fotoğraflardan dokulu bir GLB üretir veya önizleme döndürür.

    Üç zorunlu fotoğraf (front, right45, left45) ya da yalnız video verilir. Yalnız video verilirse
    zorunlu açılar videodan seçilir; fotoğraflar verilirse video yalnız ek açı sağlar.
    """
    photos = [front, right45, left45]
    if any(p is None for p in photos) and not (video is not None and all(p is None for p in photos)):
        raise HTTPException(status_code=422,
                            detail="Üç zorunlu fotoğrafı (ön, sağ çapraz, sol çapraz) ya da yalnız bir video yükleyin.")
    t0 = time.perf_counter()
    model_id = uuid.uuid4().hex[:12]
    dest = MODELS_DIR / model_id / "model.glb"
    pipeline = request.app.state.reconstructor
    if pipeline is None:
        preview = request.app.state.preview
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(preview.glb)
        result = {
            "anchors": preview.anchors, "warnings": [preview.warning],
            "seconds": {"check": 0.0, "fit": 0.0, "nose": 0.0, "texture": 0.0,
                        "glb": time.perf_counter() - t0},
        }
    else:
        uploads = {"front": front, "right45": right45, "left45": left45,
                   "right90": right90, "left90": left90,
                   "right_side": right_side, "left_side": left_side, "back": back,
                   "up": up, "down": down}
        try:
            result = pipeline.reconstruct(
                {view: upload.file for view, upload in uploads.items() if upload is not None}, dest,
                video=video.file if video is not None else None,
            )
        except BadPhoto as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    result["model_url"] = f"/models/{model_id}/model.glb"
    result["seconds"]["total"] = time.perf_counter() - t0
    result["seconds"] = {stage: round(seconds, 3) for stage, seconds in result["seconds"].items()}
    # Kayıtlı modeli sonradan açabilmek için çapaları modelin yanında tut.
    (dest.parent / "result.json").write_text(json.dumps({"anchors": result.get("anchors", {})}), encoding="utf-8")
    return result
