r"""K1'in flame.npz dosyasından UV açıp şablon GLB ve teksel haritası üretir.

Repo kökünden: .venv\Scripts\python -m texture.make_flame_template
Varsayılan çıktı: outputs/flame/template.glb ve outputs/flame/texel_map.npz.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xatlas

from texture.glb import write_glb
from texture.make_test_glb import make_checker
from texture.project import build_texel_map

REPO = Path(__file__).resolve().parents[1]
DEFAULT_FLAME = REPO / "assets" / "flame" / "flame.npz"
DEFAULT_OUTPUT = REPO / "outputs" / "flame"
TEXTURE_SIZE = 2048


def unwrap_template(verts, faces) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orijinal köşe numaralarını, dikişli üçgenleri ve glTF UV'lerini döndürür."""
    verts = np.ascontiguousarray(verts, dtype=np.float32)
    faces = np.asarray(faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or not verts.size or not np.isfinite(verts).all():
        raise ValueError("v_template boş olmayan, sonlu bir (N, 3) dizi olmalı")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not faces.size
            or faces.dtype.kind not in "iu" or np.any(faces < 0) or np.any(faces >= len(verts))):
        raise ValueError("f, geçerli köşe numaralarını içeren bir (M, 3) tamsayı dizisi olmalı")

    atlas = xatlas.Atlas()
    atlas.add_mesh(verts, np.ascontiguousarray(faces, dtype=np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = TEXTURE_SIZE
    pack.padding = 8
    atlas.generate(pack_options=pack)
    if atlas.atlas_count != 1 or min(atlas.width, atlas.height) == 0:
        raise ValueError("Şablon tek bir UV atlasına yerleştirilemedi")

    flame_idx, seam_faces, uv = atlas[0]
    if not np.array_equal(flame_idx[seam_faces], faces):
        raise ValueError("UV açma sırasında FLAME üçgen sırası veya köşe numaraları değişti")

    # xatlas dikdörtgen bir alan döndürebilir. Kare dokuda adaların oranını koru.
    aspect = np.array([atlas.width, atlas.height], dtype=np.float32) / max(atlas.width, atlas.height)
    uv = uv * aspect + (1 - aspect) / 2
    return flame_idx, seam_faces, uv


def build_template(source: Path, output_dir: Path) -> tuple[Path, Path]:
    with np.load(source, allow_pickle=False) as data:
        verts = data["v_template"]
        faces = data["f"]

    flame_idx, seam_faces, uv = unwrap_template(verts, faces)
    texels = build_texel_map(seam_faces, uv, size=TEXTURE_SIZE)
    texture = make_checker(size=TEXTURE_SIZE, labels=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    glb_path = output_dir / "template.glb"
    map_path = output_dir / "texel_map.npz"
    with TemporaryDirectory(prefix=".template-", dir=output_dir) as staging:
        staging = Path(staging)
        staged_glb = write_glb(staging / glb_path.name, verts[flame_idx], seam_faces, uv, texture, flame_idx)
        staged_map = staging / map_path.name
        np.savez_compressed(staged_map, triangle=texels.triangle, barycentric=texels.barycentric)
        staged_map.replace(map_path)
        staged_glb.replace(glb_path)
    return glb_path, map_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flame", type=Path, default=DEFAULT_FLAME, help="Girdi flame.npz dosyası")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT, help="GLB ve NPZ çıktı klasörü")
    args = parser.parse_args()
    try:
        paths = build_template(args.flame, args.out_dir)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Şablon üretilemedi. {error}\n")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
