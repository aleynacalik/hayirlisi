"""Tek mesh, dokulu GLB yazici (PLAN 1.5).

Sozlesme (CLAUDE.md):
  * Uzay metre. +X kisinin solu, +Y yukari, +Z one (glTF ile ayni elden).
  * Uclu sira saat yonunun tersi (CCW), disaridan bakinca.
  * UV dikisi yuzunden bir FLAME kosesi GLB'de birden fazla satir olabilir;
    her satir `_FLAME_IDX` ile asil FLAME kose numarasini tasir. Burun araclari
    agirliklari FLAME numarasiyla bulur, kopyalarin hepsini ayni oynatir.

Three.js notu: GLTFLoader ozel ozniteligi kucuk harfe cevirir,
`geometry.attributes._flame_idx` olarak okunur.
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
import pygltflib as gl
from PIL import Image

FLAME_IDX_ATTR = "_FLAME_IDX"
# Alt bölmeyle doğan köşenin iki ebeveyn numarası (yoksa dosyada hiç bulunmaz).
FLAME_PARENT_ATTRS = ("_FLAME_PA", "_FLAME_PB")


def compute_normals(verts, faces, weld=None) -> np.ndarray:
    """Alan agirlikli kose normalleri.

    `weld` (genelde flame_idx) verilirse ayni numarali kopya koseler tek kose
    sayilir. Boylece UV dikisinde normal kopmaz, isik cizgisi olusmaz.
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    key = np.arange(len(v)) if weld is None else np.asarray(weld, dtype=np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    acc = np.zeros((int(key.max()) + 1, 3))
    for k in range(3):
        np.add.at(acc, key[f[:, k]], fn)
    n = acc[key]
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(length > 1e-20, n / np.maximum(length, 1e-20), [0.0, 0.0, 1.0])
    return n.astype(np.float32)


def _texture_to_jpeg(texture, quality: int) -> bytes:
    if isinstance(texture, Image.Image):
        img = texture.convert("RGB")
    else:
        arr = np.asarray(texture)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"doku uint8 (H, W, 3) RGB olmali, gelen: {arr.dtype} {arr.shape}. "
                "OpenCV goruntusu BGR'dir: cv2.cvtColor(img, cv2.COLOR_BGR2RGB) ile cevir."
            )
        img = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _pad4(b: bytes) -> bytes:
    return b + b"\x00" * (-len(b) % 4)


def write_glb(
    path,
    verts,
    faces,
    uv,
    texture,
    flame_idx,
    *,
    normals=None,
    parents=None,
    uv_origin: str = "top",
    jpeg_quality: int = 90,
) -> Path:
    """GLB yaz ve yolunu dondur.

    verts      (N, 3) metre
    faces      (M, 3) kose numaralari, 0..N-1, CCW
    uv         (N, 2) her GLB kosesi icin, [0, 1] araliginda (normalize)
    texture    PIL.Image ya da uint8 (H, W, 3) RGB dizi
    flame_idx  (N,) her GLB kosesinin asil FLAME kose numarasi
    normals    (N, 3) verilmezse flame_idx ile birlestirilerek hesaplanir
    parents    (pa, pb) her biri (N,): alt bolmeyle dogan kosenin ebeveyn FLAME numaralari.
               Verilirse _FLAME_PA / _FLAME_PB olarak yazilir; web arac agirligini
               w[kose] = 0.5 * (w[pa] + w[pb]) ile turetir (bkz. geometry/subdivide.py).
    uv_origin  "top": (0,0) doku resminin sol ustu (glTF kurali, varsayilan).
               "bottom": OpenGL kurali, v ters cevrilir.
    """
    verts = np.ascontiguousarray(verts, dtype="<f4")
    faces = np.asarray(faces)
    uv = np.array(uv, dtype="<f4")
    n = len(verts)

    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise ValueError(f"verts (N, 3) ve sonlu olmali, gelen {verts.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces (M, 3) olmali, gelen {faces.shape}")
    if faces.size and (faces.min() < 0 or faces.max() >= n):
        raise ValueError(f"faces 0..{n - 1} disinda numara iceriyor")
    if uv.shape != (n, 2) or not np.isfinite(uv).all():
        raise ValueError(f"uv ({n}, 2) ve sonlu olmali, gelen {uv.shape}")
    if uv_origin not in ("top", "bottom"):
        raise ValueError("uv_origin 'top' ya da 'bottom' olmali")
    if uv.min() < -1e-4 or uv.max() > 1 + 1e-4:
        raise ValueError(
            f"uv [0, 1] disinda ({uv.min():.3f}..{uv.max():.3f}); piksel birimi mi geldi? "
            "Atlas boyutuna bolup normalize et."
        )
    uv = np.clip(uv, 0.0, 1.0)
    if uv_origin == "bottom":
        uv[:, 1] = 1.0 - uv[:, 1]

    fidx = np.asarray(flame_idx)
    if fidx.shape != (n,) or fidx.min() < 0 or fidx.max() >= 2**24:
        raise ValueError(f"flame_idx ({n},) ve 0..2^24 araliginda olmali, gelen {fidx.shape}")
    flame_f = np.ascontiguousarray(fidx, dtype="<f4")

    if normals is None:
        nrm = compute_normals(verts, faces, weld=fidx)
    else:
        nrm = np.asarray(normals, dtype=np.float32)
        if nrm.shape != (n, 3):
            raise ValueError(f"normals ({n}, 3) olmali, gelen {nrm.shape}")
    nrm = np.ascontiguousarray(nrm, dtype="<f4")

    parent_f = []
    if parents is not None:
        for p in parents:
            p = np.asarray(p)
            if p.shape != (n,) or p.min() < 0 or p.max() >= 2**24:
                raise ValueError(f"parents ({n},) ve 0..2^24 araliginda olmali, gelen {p.shape}")
            parent_f.append(np.ascontiguousarray(p, dtype="<f4"))
        if len(parent_f) != 2:
            raise ValueError("parents (pa, pb) ikilisi olmali")

    idx_dtype, idx_comp = ("<u2", gl.UNSIGNED_SHORT) if n <= 65535 else ("<u4", gl.UNSIGNED_INT)
    indices = np.ascontiguousarray(faces.reshape(-1), dtype=idx_dtype)
    jpeg = _texture_to_jpeg(texture, jpeg_quality)

    # --- ikili tampon: her parca 4 bayta hizali ---
    # Sira degismez: 0-3 oznitelikler, 4 indeks, 5 doku, 6-7 (varsa) ebeveyn numaralari.
    parts = [verts.tobytes(), nrm.tobytes(), uv.tobytes(), flame_f.tobytes(), indices.tobytes(), jpeg]
    parts += [p.tobytes() for p in parent_f]
    blob = bytearray()
    views = []
    targets = [gl.ARRAY_BUFFER] * 4 + [gl.ELEMENT_ARRAY_BUFFER, None] + [gl.ARRAY_BUFFER] * len(parent_f)
    for data, target in zip(parts, targets):
        views.append(gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target))
        blob += _pad4(data)

    accessors = [
        gl.Accessor(bufferView=0, componentType=gl.FLOAT, count=n, type=gl.VEC3,
                    min=verts.min(axis=0).tolist(), max=verts.max(axis=0).tolist()),
        gl.Accessor(bufferView=1, componentType=gl.FLOAT, count=n, type=gl.VEC3),
        gl.Accessor(bufferView=2, componentType=gl.FLOAT, count=n, type=gl.VEC2),
        gl.Accessor(bufferView=3, componentType=gl.FLOAT, count=n, type=gl.SCALAR),
        gl.Accessor(bufferView=4, componentType=idx_comp, count=int(indices.size), type=gl.SCALAR),
    ]
    for k in range(len(parent_f)):
        accessors.append(gl.Accessor(bufferView=6 + k, componentType=gl.FLOAT, count=n, type=gl.SCALAR))

    attrs = gl.Attributes(POSITION=0, NORMAL=1, TEXCOORD_0=2)
    setattr(attrs, FLAME_IDX_ATTR, 3)
    for k, name in enumerate(FLAME_PARENT_ATTRS[:len(parent_f)]):
        setattr(attrs, name, 5 + k)

    g = gl.GLTF2(
        asset=gl.Asset(version="2.0", generator="hayirlisi texture/glb.py"),
        scene=0,
        scenes=[gl.Scene(nodes=[0])],
        nodes=[gl.Node(mesh=0, name="head")],
        meshes=[gl.Mesh(name="head", primitives=[
            gl.Primitive(attributes=attrs, indices=4, material=0, mode=gl.TRIANGLES)])],
        materials=[gl.Material(
            name="skin", doubleSided=False,
            pbrMetallicRoughness=gl.PbrMetallicRoughness(
                baseColorTexture=gl.TextureInfo(index=0), metallicFactor=0.0, roughnessFactor=0.9))],
        textures=[gl.Texture(source=0, sampler=0)],
        # kenarda yineleme yok: UV adasi disina tasan ornekleme karsi kenardan renk almasin
        samplers=[gl.Sampler(magFilter=gl.LINEAR, minFilter=gl.LINEAR_MIPMAP_LINEAR,
                             wrapS=gl.CLAMP_TO_EDGE, wrapT=gl.CLAMP_TO_EDGE)],
        images=[gl.Image(bufferView=5, mimeType="image/jpeg")],
        bufferViews=views,
        accessors=accessors,
        buffers=[gl.Buffer(byteLength=len(blob))],
    )
    g.set_binary_blob(bytes(blob))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    g.save_binary(str(tmp))
    tmp.replace(path)  # sunucu yarim yazilmis dosya gormesin
    return path


_COMP = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path, *, include_texture=True) -> dict:
    """GLB'yi pygltflib'den bagimsiz okur (dogrulama ve olcum betikleri icin).

    Girdi bir dosya yolu veya GLB baytlari olabilir.
    Donen sozluk: verts, normals, uv, flame_idx, faces, texture (RGB uint8), gltf (json).
    Sikica paketlenmis (byteStride yok) tamponlari varsayar; write_glb oyle yazar.
    """
    raw = path if isinstance(path, bytes) else Path(path).read_bytes()
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2 or total != len(raw):
        raise ValueError("gecerli bir GLB 2.0 degil")
    pos, doc, blob = 12, None, b""
    while pos < total:
        length, ctype = struct.unpack_from("<I4s", raw, pos)
        chunk = raw[pos + 8: pos + 8 + length]
        if ctype == b"JSON":
            doc = json.loads(chunk)
        elif ctype == b"BIN\x00":
            blob = chunk
        pos += 8 + length

    def accessor(i):
        a = doc["accessors"][i]
        bv = doc["bufferViews"][a["bufferView"]]
        ncomp = _NCOMP[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.frombuffer(blob, dtype=_COMP[a["componentType"]], count=a["count"] * ncomp, offset=start)
        return arr.reshape(a["count"], ncomp) if ncomp > 1 else arr

    prim = doc["meshes"][0]["primitives"][0]
    at = prim["attributes"]
    result = {
        "verts": accessor(at["POSITION"]),
        "normals": accessor(at["NORMAL"]),
        "uv": accessor(at["TEXCOORD_0"]),
        "flame_idx": accessor(at[FLAME_IDX_ATTR]).astype(np.int64),
        "faces": accessor(prim["indices"]).reshape(-1, 3).astype(np.int64),
        "gltf": doc,
    }
    if all(name in at for name in FLAME_PARENT_ATTRS):
        result["flame_pa"], result["flame_pb"] = (accessor(at[name]).astype(np.int64) for name in FLAME_PARENT_ATTRS)
    if include_texture:
        img = doc["images"][0]
        ibv = doc["bufferViews"][img["bufferView"]]
        jpeg = blob[ibv["byteOffset"]: ibv["byteOffset"] + ibv["byteLength"]]
        result["texture"] = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    return result
