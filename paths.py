"""Shared path definitions. Import these instead of hard-coding paths.

- Colab (``/content`` exists): DRIVE_ROOT = /content/drive/MyDrive/ewhacv
- Local: DRIVE_ROOT comes from the EWHACV_DRIVE environment variable,
  e.g. on Windows: G:/.shortcut-targets-by-id/<id>/ewhacv
"""
import os
from pathlib import Path

if Path("/content").exists():
    DRIVE_ROOT = Path("/content/drive/MyDrive/ewhacv")
else:
    _drive = os.environ.get("EWHACV_DRIVE")
    if not _drive:
        raise RuntimeError(
            "EWHACV_DRIVE is not set. Point it at the shared ewhacv Drive folder, "
            "e.g. EWHACV_DRIVE='G:/.shortcut-targets-by-id/<id>/ewhacv'."
        )
    DRIVE_ROOT = Path(_drive)

DATA_DIR = DRIVE_ROOT / "datasets"   # e.g. DATA_DIR / "MPDD"
OUT_DIR = DRIVE_ROOT / "results"     # write runs into a new subfolder per experiment
