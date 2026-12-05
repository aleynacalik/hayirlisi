"""FLAME pkl -> flame.npz (chumpy gerektirmez).

Kullanım: python geometry/convert_flame.py <flame2023_Open.pkl> <cikti.npz>
Not: pkl güvenilir kaynaktan (resmi FLAME) gelmelidir; stub sınıflarla açılır.
"""
import pickle
import sys
import types

import numpy as np
import scipy.sparse as sp


class _Stub:
    """chumpy.Ch yerine geçer; pickle durumunu __dict__'e alır."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_state"] = state


def _install_stubs():
    for name in ("chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.utils"):
        m = types.ModuleType(name)
        m.__dict__["__getattr__"] = lambda attr: _Stub
        sys.modules[name] = m
    sys.modules["chumpy"].Ch = _Stub
    sys.modules["chumpy.ch"].Ch = _Stub


def _arr(x):
    if isinstance(x, _Stub):
        for k in ("x", "r", "_value"):
            if k in x.__dict__:
                return np.asarray(x.__dict__[k])
        raise ValueError(f"chumpy nesnesi çözülemedi: {list(x.__dict__)}")
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def main(src, dst):
    _install_stubs()
    with open(src, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    out = {}
    for k, v in d.items():
        try:
            a = _arr(v)
        except Exception:
            continue
        if a.dtype == object:
            continue
        out[k] = a.astype(np.float32) if a.dtype.kind == "f" else a
    # FLAME 2023: shapedirs (5023,3,400) = 300 şekil + 100 ifade
    sd = out["shapedirs"]
    out["shapedirs"] = sd
    np.savez_compressed(dst, **out)
    for k, v in out.items():
        print(f"{k:20s} {v.shape} {v.dtype}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
