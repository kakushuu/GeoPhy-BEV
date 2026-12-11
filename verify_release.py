#!/usr/bin/env python3
"""Zero-dependency integrity verifier for the GeoPhy-BEV v1.0.0 release.

Verifies:
  1. Repository metadata (`manifest.csv` and `release-index.json`).
  2. Downloaded Release v1.0.0 `.tar.gz` archive SHA-256 digests (when `--shards-dir` is given).
  3. Extracted pretrained checkpoint SHA-256 hashes against the 13 pre-registered digests
     (when `--checkpoints-dir` is given or `./checkpoints` exists).
  4. Extracted anonymized geographically blind evaluation subset schema
     (when `--repro-dir` is given or `./repro_eval` exists).

Requires Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_repo_metadata() -> dict:
    idx_path = ROOT / "release-index.json"
    man_path = ROOT / "manifest.csv"
    require(idx_path.exists(), f"Missing {idx_path}")
    require(man_path.exists(), f"Missing {man_path}")

    index = json.loads(idx_path.read_text(encoding="utf-8"))
    require(index.get("release_tag") == "v1.0.0", "Unexpected release_tag")
    require(len(index.get("archives", [])) == 2, "Expected 2 release archives")
    require(len(index.get("checkpoints", [])) == 13, "Expected 13 pre-registered checkpoints")

    with man_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    counts = Counter(r["lighting"] for r in rows)
    require(len(rows) == 81, f"Expected 81 blind val frames in manifest.csv, got {len(rows)}")
    require(counts["day"] == 27 and counts["night"] == 54, f"Unexpected lighting counts: {dict(counts)}")
    for i, r in enumerate(rows):
        require(int(r["sample_idx"]) == i, f"Non-contiguous sample_idx at row {i}")
        require(r["spatial_split"] == "geographically_blind_val_60m_buffer", f"Unexpected split at row {i}")

    print(f"[OK] Repo metadata verified: 81 blind eval frames (27 Val-Day + 54 Val-Night), 13 registered checkpoints.")
    return index


def check_shards(index: dict, shards_dir: Path) -> None:
    checked = 0
    for arc in index["archives"]:
        p = shards_dir / arc["name"]
        if not p.exists():
            continue
        require(p.stat().st_size == arc["size_bytes"], f"Size mismatch for {p.name}")
        got = sha256_file(p)
        require(got == arc["sha256"], f"SHA-256 mismatch for {p.name}: got {got}, expected {arc['sha256']}")
        print(f"[OK] Archive verified: {p.name} ({arc['size_mib']} MiB, sha256={got[:16]}...)")
        checked += 1
    if checked == 0:
        print(f"[INFO] No release tarballs found in {shards_dir} (skipping archive verification).")


def check_checkpoints(index: dict, ckpt_dir: Path) -> None:
    if not ckpt_dir.exists():
        print(f"[INFO] {ckpt_dir} not found (download & extract geophy-bev-checkpoints-v1.0.0.tar.gz to verify weights).")
        return
    verified = 0
    for item in index["checkpoints"]:
        p = ckpt_dir / Path(item["file"]).name
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        require(p.stat().st_size == item["size_bytes"], f"Size mismatch for {p.name}")
        got = sha256_file(p)
        require(got == item["sha256"], f"SHA-256 mismatch for {p.name}: got {got}, expected {item['sha256']}")
        require(got.startswith(item["sha256_preregistered_prefix16"]), f"Pre-registered prefix mismatch for {p.name}")
        verified += 1
    print(f"[OK] All {verified}/13 pretrained checkpoints verified bit-for-bit against pre-registered SHA-256 hashes!")


def check_repro_subset(repro_dir: Path) -> None:
    if not repro_dir.exists():
        print(f"[INFO] {repro_dir} not found (download & extract geophy-bev-repro-eval-v1.0.0.tar.gz to verify eval subset).")
        return
    req = [
        repro_dir / "blind_val_81.npz",
        repro_dir / "blind_val_81_dinov2_vitb14_fp16.npy",
        repro_dir / "manifest.json",
    ]
    for p in req:
        require(p.exists(), f"Missing reproducibility file: {p}")
    rgb_files = list((repro_dir / "rgb").glob("blind_*.jpg"))
    require(len(rgb_files) == 81, f"Expected 81 anonymized RGB images, found {len(rgb_files)}")
    print(f"[OK] Reproducibility eval subset verified: 81 RGB frames + blind_val_81.npz + fp16 DINOv2 ViT-B/14 features.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify GeoPhy-BEV v1.0.0 release metadata, archives, and checkpoints.")
    ap.add_argument("--shards-dir", type=Path, default=ROOT / "shards")
    ap.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--repro-dir", type=Path, default=ROOT / "repro_eval")
    args = ap.parse_args()

    index = check_repo_metadata()
    if args.shards_dir.exists():
        check_shards(index, args.shards_dir)
    check_checkpoints(index, args.checkpoints_dir)
    check_repro_subset(args.repro_dir)


if __name__ == "__main__":
    main()
