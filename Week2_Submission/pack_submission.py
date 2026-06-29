#!/usr/bin/env python
"""
pack_submission.py
==================
Pack the Week2_Submission directory into a ZIP file for submission.
Excludes data, __pycache__, .pyc, and experiment log files > 1 MB.

Usage:  python pack_submission.py
"""

import os
import zipfile
from pathlib import Path

WEEK2_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WEEK2_ROOT.parent
OUTPUT_ZIP = PROJECT_ROOT / "Week2_Submission.zip"

# Directories/patterns to exclude from the ZIP
EXCLUDE_DIRS = {"__pycache__", ".git", "data", ".ipynb_checkpoints"}
EXCLUDE_EXTENSIONS = {".pyc", ".pyo"}
MAX_LOG_SIZE_MB = 1  # skip log files larger than this


def should_include(filepath: Path, relpath: str) -> bool:
    """Decide whether to include a file in the ZIP."""
    parts = filepath.parts
    # Skip excluded directories
    for part in parts:
        if part in EXCLUDE_DIRS:
            return False
    # Skip compiled Python files
    if filepath.suffix in EXCLUDE_EXTENSIONS:
        return False
    # Skip oversized log files
    if filepath.suffix == ".log" and filepath.stat().st_size > MAX_LOG_SIZE_MB * 1024 * 1024:
        print(f"  ⚠ Skipping large log: {relpath} ({filepath.stat().st_size / 1024 / 1024:.1f} MB)")
        return False
    return True


def main():
    print(f"Packing Week2_Submission into {OUTPUT_ZIP} ...")
    file_count = 0
    with zipfile.ZipFile(str(OUTPUT_ZIP), "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(str(WEEK2_ROOT)):
            # Prune excluded directories in-place
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]

            for fname in sorted(files):
                filepath = Path(root) / fname
                relpath = filepath.relative_to(PROJECT_ROOT)
                arcname = str(relpath).replace("\\", "/")

                if should_include(filepath, arcname):
                    zf.write(str(filepath), arcname)
                    file_count += 1
                    print(f"  + {arcname}")

    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"\n✅ Created {OUTPUT_ZIP}")
    print(f"   Files: {file_count}")
    print(f"   Size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
