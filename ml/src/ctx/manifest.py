"""Shared-data manifest (sha256 per file) so both computers hold the same thing.

- `make manifest` writes `data/manifest.csv` with the recordings present in `data/`.
- `make check-data` verifies they are all there, with the same size and hash.

Not included in the manifest: `data/interim/` (regenerated), `data/raw/shl/` (each computer
downloads it with `make shl`), nor the CSVs already tracked in git (`sessions.csv`, `label_fixes.csv`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

from ctx.paths import data_dir

EXCLUDED_DIRS = ("interim", "raw/shl")
EXCLUDED_FILES = ("manifest.csv", "sessions.csv", "label_fixes.csv")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def data_files(root: Path) -> list[Path]:
    out = []
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root).as_posix()
        if not f.is_file() or f.name.startswith("."):
            continue
        if rel in EXCLUDED_FILES or any(rel == d or rel.startswith(d + "/") for d in EXCLUDED_DIRS):
            continue
        out.append(f)
    return out


def write_manifest(root: Path) -> Path:
    path = root / "manifest.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes", "sha256"])
        for file in data_files(root):
            w.writerow([file.relative_to(root).as_posix(), file.stat().st_size, sha256(file)])
    return path


def check_manifest(root: Path) -> int:
    path = root / "manifest.csv"
    if not path.is_file():
        print(f"FAIL   {path} does not exist: run 'make manifest' on the computer that has the data")
        return 1
    with path.open(newline="") as f:
        expected = {row["path"]: row for row in csv.DictReader(f)}
    problems = 0
    for rel, row in expected.items():
        file = root / rel
        if not file.is_file():
            print(f"FAIL   {rel} is missing")
            problems += 1
        elif file.stat().st_size != int(row["bytes"]) or sha256(file) != row["sha256"]:
            print(f"FAIL   {rel} differs (size or sha256)")
            problems += 1
    extra = sorted({p.relative_to(root).as_posix() for p in data_files(root)} - set(expected))
    for rel in extra:
        print(f"WARN   {rel} is not in the manifest (if new: make manifest and commit)")
    ok = len(expected) - problems
    print(f"{ok}/{len(expected)} files match data/manifest.csv")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shared-data manifest")
    ap.add_argument("action", choices=["write", "check"])
    args = ap.parse_args(argv)
    root = data_dir()
    if args.action == "write":
        path = write_manifest(root)
        print(f"Wrote {path} ({len(data_files(root))} files)")
        return 0
    return check_manifest(root)


if __name__ == "__main__":
    sys.exit(main())
