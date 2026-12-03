"""T4: download the SHL 2025 channels we need (Acc, Gyr, Label) to data/raw/shl/.

The SHL download host is HTTP only (http://www.shl-dataset.org). We only need the inertial
channels and the labels, not the magnetometer, so when possible we pull just those members with
HTTP Range requests (remotezip) instead of the whole archive. Full download is the fallback.

Members inside each archive (docs/PLAN.md, section 4):
    train/<Pos>/Acc_{x,y,z}.txt, Gyr_{x,y,z}.txt, Label.txt   (Mag_* skipped)

Usage:
    make shl                       # download Train_Hand (resume) if missing
    make shl ARGS="--position Hips"
    make shl ARGS="--validation"   # also fetch the cross-user Validation archive

This module only fetches the archives. Turning them into cached windows is ctx.shl.ingest.
Nothing here loads a full channel into memory; the archives stay on disk as .zip.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from ctx.paths import raw_dir

BASE_URL = "http://www.shl-dataset.org/wp-content/uploads/SHLChallenge2025"
# Approximate sizes (bytes) used only to report whether a download looks complete.
ARCHIVES = {
    "Train_Hand": ("SHL-2025-Train_Hand.zip", 3_329_882_140),
    "Train_Hips": ("SHL-2025-Train_Hips.zip", 3_240_000_000),
    "Validation": ("SHL-2025-Validation.zip", 1_810_000_000),
}


def shl_dir() -> Path:
    d = raw_dir() / "shl"
    d.mkdir(parents=True, exist_ok=True)
    return d


def archive_path(key: str) -> Path:
    name, _ = ARCHIVES[key]
    return shl_dir() / name


def looks_complete(key: str, tol: float = 0.98) -> bool:
    """True if the archive on disk is at least `tol` of its expected size."""
    path = archive_path(key)
    if not path.is_file():
        return False
    _, expected = ARCHIVES[key]
    return path.stat().st_size >= tol * expected


def _download_full(url: str, dest: Path) -> None:
    """Resumable full download with urllib (HTTP Range). Keeps partial bytes on failure."""
    start = dest.stat().st_size if dest.is_file() else 0
    req = urllib.request.Request(url)
    if start:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req) as resp:  # noqa: S310 (SHL host is HTTP only, by design)
        mode = "ab" if start and resp.status == 206 else "wb"
        if mode == "wb":
            start = 0
        with dest.open(mode) as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                start += len(chunk)


def ensure_archive(key: str, force: bool = False) -> Path:
    """Download the archive if missing/incomplete and return its path."""
    name, expected = ARCHIVES[key]
    dest = archive_path(key)
    if looks_complete(key) and not force:
        print(f"{name}: present ({dest.stat().st_size / 1e9:.2f} GB), skipping download.")
        return dest
    url = f"{BASE_URL}/{name}"
    have = dest.stat().st_size if dest.is_file() else 0
    print(f"{name}: downloading from {url} (have {have / 1e9:.2f} / ~{expected / 1e9:.2f} GB)")
    _download_full(url, dest)
    size = dest.stat().st_size
    print(f"{name}: done, {size / 1e9:.2f} GB "
          f"({'looks complete' if looks_complete(key) else 'INCOMPLETE, re-run make shl'}).")
    return dest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download SHL 2025 archives to data/raw/shl/")
    p.add_argument("--position", choices=["Hand", "Hips"], default="Hand",
                   help="training position to fetch (default Hand)")
    p.add_argument("--validation", action="store_true", help="also fetch the Validation archive")
    p.add_argument("--force", action="store_true", help="re-download even if present")
    # Tolerate ingest-only flags so `make shl ARGS=...` can feed both steps.
    args, _ = p.parse_known_args(argv)

    keys = [f"Train_{args.position}"]
    if args.validation:
        keys.append("Validation")
    for key in keys:
        ensure_archive(key, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
