#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast in-place longitudinal footprint densification for already-extracted Phase 1 bags.

Re-runs ONLY build_footprint_bev_targets using the saved traj10_physics.npz & keyframes_bev.npz
so high-speed trajectories (v > 2.5 m/s) have zero 1-cell striping gaps in pos_mask / phys_valid_mask,
without re-reading any raw MCAP bags (~20 seconds total across all 33 bags).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.traversability.physics_supervision import build_footprint_bev_targets

DEFAULT_PHASE1_ROOT = Path("./data/agri_trav_phase1")


def densify_one_bag(bag_dir: Path) -> dict:
    t0 = time.time()
    bag = bag_dir.name
    tz = np.load(bag_dir / "traj10_physics.npz")
    kz_path = bag_dir / "keyframes_bev.npz"
    with np.load(kz_path) as kz_in:
        data = {k: kz_in[k].copy() for k in kz_in.files}

    traj10_ts = tz["ts_ns"]
    traj10_pos = tz["pos"]
    traj10_yaw = tz["yaw_rad"]
    traj10_bp = tz["roughness_bp_norm"]
    traj10_gy = tz["stability_gyro_norm"]
    traj10_fl = tz["roughness_full_norm"]
    traj10_tl = tz["tilt_deg"]
    traj10_ok = tz["valid"] & tz["is_moving"]

    kf_ts = data["ts_ns"]
    kf_utm = data["utm_xyz"]
    kf_quat = data["quat_fixed"]
    n_kf = len(kf_ts)

    old_pos_mean = float(data["pos_mask"].sum(axis=(1, 2)).mean()) if n_kf else 0.0
    pos_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
    wheel_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
    phys_valid_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
    rough_bp_maps = np.empty((n_kf, 128, 128), dtype=np.float16)
    gyro_maps = np.empty((n_kf, 128, 128), dtype=np.float16)
    full_rms_maps = np.empty((n_kf, 128, 128), dtype=np.float16)
    tilt_maps = np.empty((n_kf, 128, 128), dtype=np.float16)

    old_hard_neg = data["hard_neg_mask"].astype(bool)
    cam_fov = data["cam_fov_mask"].astype(bool)
    hard_neg_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)
    unlabeled_masks = np.empty((n_kf, 128, 128), dtype=np.uint8)

    for k in range(n_kf):
        r_ts = int(kf_ts[k])
        ref_pos = kf_utm[k]
        ref_R = Rotation.from_quat(kf_quat[k]).as_matrix()

        j0 = int(np.searchsorted(traj10_ts, r_ts, side="left"))
        j1 = int(np.searchsorted(traj10_ts, r_ts + int(22e9), side="right"))
        if j1 - j0 >= 2:
            t_sl = traj10_ts[j0:j1]
            gaps = np.flatnonzero(np.diff(t_sl) > int(5e8))
            if len(gaps):
                j1 = j0 + int(gaps[0]) + 1

        fp = build_footprint_bev_targets(
            ref_pos,
            ref_R,
            traj10_pos[j0:j1],
            traj10_yaw[j0:j1],
            traj10_bp[j0:j1],
            traj10_gy[j0:j1],
            traj10_fl[j0:j1],
            traj10_tl[j0:j1],
            traj10_ok[j0:j1],
        )
        pm = fp["pos_mask"]
        pos_b = pm.astype(bool)
        hn_b = old_hard_neg[k] & (~pos_b)
        ul_b = cam_fov[k] & (~pos_b) & (~hn_b)

        pos_masks[k] = pm
        wheel_masks[k] = fp["wheel_mask"]
        phys_valid_masks[k] = fp["phys_valid_mask"]
        rough_bp_maps[k] = fp["rough_bp_map"].astype(np.float16)
        gyro_maps[k] = fp["gyro_map"].astype(np.float16)
        full_rms_maps[k] = fp["full_rms_map"].astype(np.float16)
        tilt_maps[k] = fp["tilt_map"].astype(np.float16)
        hard_neg_masks[k] = hn_b.astype(np.uint8)
        unlabeled_masks[k] = ul_b.astype(np.uint8)

    data["pos_mask"] = pos_masks
    data["wheel_mask"] = wheel_masks
    data["hard_neg_mask"] = hard_neg_masks
    data["unlabeled_mask"] = unlabeled_masks
    data["phys_valid_mask"] = phys_valid_masks
    data["rough_bp_map"] = rough_bp_maps
    data["gyro_map"] = gyro_maps
    data["full_rms_map"] = full_rms_maps
    data["tilt_map"] = tilt_maps

    tmp_path = bag_dir / "keyframes_bev_tmp.npz"
    np.savez_compressed(tmp_path, **data)
    tmp_path.replace(kz_path)

    new_pos_mean = float(pos_masks.sum(axis=(1, 2)).mean()) if n_kf else 0.0
    # Update summary.json if present
    sum_path = bag_dir / "summary.json"
    if sum_path.exists():
        s = json.loads(sum_path.read_text())
        s["mean_pos_cells"] = round(new_pos_mean, 1)
        s["mean_hard_neg_cells"] = round(float(hard_neg_masks.sum(axis=(1, 2)).mean()), 1) if n_kf else 0.0
        s["mean_unlabeled_cells"] = round(float(unlabeled_masks.sum(axis=(1, 2)).mean()), 1) if n_kf else 0.0
        s["footprint_longitudinally_densified"] = True
        sum_path.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "bag": bag,
        "n_kf": n_kf,
        "old_pos_mean": round(old_pos_mean, 1),
        "new_pos_mean": round(new_pos_mean, 1),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-root", default=str(DEFAULT_PHASE1_ROOT))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    p1 = Path(args.phase1_root)
    manifest_path = p1 / "phase1_extraction_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    bag_dirs = [p1 / "bags" / b["bag"] for b in manifest["bags"] if b.get("status") == "OK"]
    t0 = time.time()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(densify_one_bag, bd) for bd in bag_dirs]
        for f in concurrent.futures.as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"[DENSIFY] {r['bag']} | kf={r['n_kf']} | pos: {r['old_pos_mean']} -> {r['new_pos_mean']} | {r['elapsed_s']}s", flush=True)

    by_bag = {r["bag"]: r for r in results}
    for b in manifest["bags"]:
        if b["bag"] in by_bag:
            s = json.loads((p1 / "bags" / b["bag"] / "summary.json").read_text())
            b.update(s)
    manifest["footprint_longitudinally_densified"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done densifying {len(results)} bags in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
