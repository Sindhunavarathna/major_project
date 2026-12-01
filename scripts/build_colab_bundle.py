"""Build a compact (<100 MB) colab_bundle.zip for training CRNN recognizers on Google Colab."""

import os
from pathlib import Path
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.recognizer.charsets import (
    build_arabic_charset,
    build_german_charset,
    build_indic_charset,
)

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "runs",
    "debug",
    "scratch",
    "tessdata",
    "collected",
}

EXCLUDED_EXTS = {".pyc", ".pyo", ".pth", ".pt", ".bin", ".safetensors", ".pkl", ".traineddata", ".zip"}


def ensure_charset_files() -> None:
    """Generate and persist all 3 recognizer charset JSON files under models/recognizers/."""
    out_dir = PROJECT_ROOT / "models" / "recognizers"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_indic_charset().save(out_dir / "indic_charset.json")
    build_arabic_charset().save(out_dir / "arabic_charset.json")
    build_german_charset().save(out_dir / "german_charset.json")


def build_colab_bundle(output_zip: Path = PROJECT_ROOT / "colab_bundle.zip") -> Path:
    """Package src, configs, scripts, config.py, requirements.txt, charsets, and real_test into colab_bundle.zip."""
    ensure_charset_files()

    include_files = [
        "config.py",
        "config.yaml",
        "requirements.txt",
        "models/recognizers/indic_charset.json",
        "models/recognizers/arabic_charset.json",
        "models/recognizers/german_charset.json",
    ]
    include_dirs = [
        "src",
        "configs",
        "scripts",
        "data/real_test",
    ]

    added = []
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_files:
            fp = PROJECT_ROOT / rel
            if fp.exists() and fp.is_file():
                zf.write(fp, arcname=rel)
                added.append(rel)

        for rel_dir in include_dirs:
            base = PROJECT_ROOT / rel_dir
            if not base.exists():
                continue
            for root, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
                for fname in files:
                    fpath = Path(root) / fname
                    if fpath.suffix.lower() in EXCLUDED_EXTS:
                        continue
                    arc = fpath.relative_to(PROJECT_ROOT).as_posix()
                    zf.write(fpath, arcname=arc)
                    added.append(arc)

    size_mb = output_zip.stat().st_size / (1024.0 * 1024.0)
    print(f"Created {output_zip.name}: {len(added)} files, {size_mb:.2f} MB")
    assert size_mb < 100.0, f"Bundle exceeded 100 MB limit: {size_mb:.2f} MB"
    return output_zip


if __name__ == "__main__":
    build_colab_bundle()
