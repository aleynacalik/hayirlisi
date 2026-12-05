"""Etkinlik sonrası, sunucu durmuşken: python -m server.cleanup_models --delete"""
import argparse
import os
from pathlib import Path
import re


def cleanup(models: Path, delete: bool) -> int:
    count = 0
    if not models.exists():
        return count
    root = models.resolve(strict=True)
    for entry in root.iterdir():
        if not re.fullmatch(r"[0-9a-f]{12}", entry.name) or not entry.is_dir():
            continue
        path = entry / "model.glb"
        if not path.is_file() or path.resolve(strict=True) != root / entry.name / "model.glb":
            continue
        if delete:
            path.unlink()
            if not any(entry.iterdir()):
                entry.rmdir()
        count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=os.getenv("HACK_DATA_DIR", Path.home() / "hack_data"))
    parser.add_argument("--delete", action="store_true", help="Üretilen kişisel model.glb dosyalarını sil")
    args = parser.parse_args()
    total = cleanup(args.data_dir / "models", args.delete)
    print(f"{total} model {'silindi' if args.delete else 'bulundu (yalnızca sayım)'}.")
