#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 Builder: Frozen Zero-Annotation CVAT Eval Benchmark + Strictly Train-Only Day-Night BEV Pair Index.

Safety & Leakage Invariants:
  1. STRICTLY READ-ONLY on CVAT (HTTP GET only); NEVER queries project 14 / test split.
  2. Extracts exact causal raw /frontairy_points scans at each CVAT frame timestamp (dt = 0ms RGB match,
     identical LiDAR BEV pipeline to Phase 1 training).
  3. Applies the EXACT frozen Phase 1 spatial split (X_cut = 571916.3 m, 60 m buffer) to every CVAT frame.
  4. Day-Night BEV pairing uses STRICTLY spatial_split == 'train' frames (ZERO Val/Buffer/Test leakage!).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.source import IndexedReader, load_index
from src.traversability.physics_supervision import (
    BEV_H,
    BEV_W,
    BEV_X_MAX,
    BEV_X_MIN,
    BEV_Y_MAX,
    BEV_Y_MIN,
    rasterize_front_lidar_bev_and_negatives,
)
from src.traversability.vfm_bev_utils import (
    DEFAULT_MOUNT_PITCH_DEG,
    DEFAULT_MOUNT_ROLL_DEG,
    HOOD_EXCLUSION_X_M,
    compute_day_to_night_bev_warp,
    lift_image_mask_to_bev,
    rasterize_polygons_to_image_mask,
    warp_numpy_bev_bilinear,
)

DEFAULT_PHASE1_ROOT = Path("./data/agri_trav_phase1")
CVAT_BASE = "http://127.0.0.1:8088/api"
CVAT_PW_PATH = Path("./configs/cvat_password.txt")


def _causal_or_nearest_lidar(t_rgb: int, lid_stamps: np.ndarray, max_gap_ms: float = 100.0):
    max_gap_ns = int(max_gap_ms * 1e6)
    pos = int(np.searchsorted(lid_stamps, t_rgb, side="right")) - 1
    if pos >= 0 and (t_rgb - int(lid_stamps[pos])) <= max_gap_ns:
        return pos, float(int(lid_stamps[pos]) - t_rgb) / 1e6, True
    nxt = pos + 1
    if nxt < len(lid_stamps) and (int(lid_stamps[nxt]) - t_rgb) <= max_gap_ns:
        return nxt, float(int(lid_stamps[nxt]) - t_rgb) / 1e6, False
    return None, None, False


def fetch_human_cvat_road_surface_tasks() -> list[dict]:
    """Read-only GET of all human-annotated road_surface polygons in CVAT projects 12 & 13 (NEVER test/14)."""
    sess = requests.Session()
    sess.auth = ("admin", CVAT_PW_PATH.read_text().strip())
    sess.headers["Host"] = "localhost"

    st = json.loads((ROOT / "outputs/cvat_pilot3000_20261026/status.json").read_text())
    sel = json.loads((ROOT / "outputs/cvat_pilot3000_20261026/selection.json").read_text())
    sel_by_bag = {b["bag"]: b for b in sel["bags"]}

    non_test_tasks = [t for t in st["results"] if t["split"] != "test" and t["project_id"] in (12, 13)]
    for t in non_test_tasks:
        assert t["split"] != "test" and t["project_id"] in (12, 13), "Test task guard triggered!"

    lab_by_proj = {}
    for pid in (12, 13):
        r = sess.get(CVAT_BASE + "/labels", params={"project_id": pid, "page_size": 100}, timeout=30)
        r.raise_for_status()
        lab_by_proj[pid] = {x["id"]: x["name"] for x in r.json()["results"]}

    out_tasks = []
    for t in non_test_tasks:
        tid, pid, bag = t["task_id"], t["project_id"], t["bag"]
        r = sess.get(CVAT_BASE + f"/tasks/{tid}/annotations/", timeout=60)
        r.raise_for_status()
        ann = r.json()
        lmap = lab_by_proj[pid]

        frame_polys: dict[int, list[list[float]]] = defaultdict(list)
        frame_sources: dict[int, set[str]] = defaultdict(set)

        for sh in ann.get("shapes", []):
            if lmap.get(sh["label_id"]) != "road_surface":
                continue
            src = sh.get("source", "")
            if src == "auto" or sh.get("type") != "polygon":
                continue
            pts = sh.get("points", [])
            if len(pts) >= 6:
                frame_polys[int(sh["frame"])].append(pts)
                frame_sources[int(sh["frame"])].add(src)

        for tr in ann.get("tracks", []):
            if lmap.get(tr["label_id"]) != "road_surface":
                continue
            src = tr.get("source", "")
            if src == "auto":
                continue
            for sh in tr.get("shapes", []):
                if sh.get("outside") or sh.get("type") != "polygon":
                    continue
                pts = sh.get("points", [])
                if len(pts) >= 6:
                    frame_polys[int(sh["frame"])].append(pts)
                    frame_sources[int(sh["frame"])].add(f"track:{src}")

        if not frame_polys:
            continue

        selected_frames = sel_by_bag[bag]["selected"]
        frames_list = []
        for f_idx in sorted(frame_polys.keys()):
            if f_idx >= len(selected_frames):
                continue
            sf = selected_frames[f_idx]
            frames_list.append({
                "cvat_task_id": tid,
                "cvat_frame_idx": f_idx,
                "bag": bag,
                "timestamp_ns": int(sf["timestamp_ns"]),
                "image_path": sf["image"],
                "image_sha256": sf.get("image_sha256"),
                "sources": sorted(frame_sources[f_idx]),
                "polygons_flat": frame_polys[f_idx],
            })
        out_tasks.append({"task_id": tid, "bag": bag, "frames": frames_list})
        print(f"[CVAT-RO] task={tid:3d} bag={bag:28s} | human road_surface frames={len(frames_list)}", flush=True)

    return out_tasks


def _assign_frozen_split(utm_x: float, utm_y: float, split_cfg: dict) -> str:
    val = utm_x if split_cfg["axis"] == 0 else utm_y
    cut = float(split_cfg["cut_utm_m"])
    half = float(split_cfg["buffer_m"]) / 2.0
    if abs(val - cut) <= half:
        return "buffer"
    if split_cfg["val_side"] == "high":
        return "val" if val > cut + half else "train"
    return "val" if val < cut - half else "train"


def process_one_eval_bag(
    bag: str,
    frames: list[dict],
    row: dict,
    src_cfg: dict,
    cal_params: dict,
    phase1_root: Path,
    eval_rgb_dir: Path,
    split_cfg: dict,
    bag_meta: dict,
) -> list[dict]:
    """Read exact causal front LiDAR for CVAT frames in one bag, lift masks to BEV, copy rectified RGB."""
    t0 = time.time()
    idx = load_index(src_cfg, row)
    lid_entries = idx.get("/frontairy_points", [])
    lid_stamps = np.array([int(x[0]) for x in lid_entries], dtype=np.int64)

    # Load bag's Phase 1 10Hz trajectory (Exp-1 corrected poses!) and K_out
    tz = np.load(phase1_root / "bags" / bag / "traj10_physics.npz")
    kz = np.load(phase1_root / "bags" / bag / "keyframes_bev.npz")
    traj_ts = tz["ts_ns"]
    traj_pos = tz["pos"]
    traj_quat = tz["quat_fixed"]
    K_out = kz["K_out"].astype(np.float64)
    T_rtk_lidar = np.array(cal_params["T_rtk_lidar"], dtype=np.float64)
    cam2ego_raw = np.array(cal_params["cam2ego"], dtype=np.float64)

    # Schedule monotonic byte-offset read of causal LiDAR scans ONLY for annotated CVAT timestamps
    schedule = []
    frame_lid_meta = {}
    for i, fr in enumerate(frames):
        li, dt_ms, causal = _causal_or_nearest_lidar(fr["timestamp_ns"], lid_stamps, max_gap_ms=100.0)
        if li is None:
            continue
        frame_lid_meta[i] = (li, dt_ms, causal)
        el = lid_entries[li]
        schedule.append((el[6], el[2], i, el))
    schedule.sort(key=lambda x: (x[0], x[1]))

    clouds = {}
    with IndexedReader(src_cfg, row) as rd:
        for _, _, i, el in schedule:
            msg, _ = rd.read(el)
            clouds[i] = rd.xyz(rd.pc(msg)).astype(np.float32)

    records = []
    for i, fr in enumerate(frames):
        if i not in clouds:
            continue
        img_src = Path(fr["image_path"])
        if not img_src.exists():
            continue

        ts = fr["timestamp_ns"]
        jp = int(np.clip(np.searchsorted(traj_ts, ts), 0, len(traj_ts) - 1))
        if jp > 0 and abs(int(traj_ts[jp - 1]) - ts) < abs(int(traj_ts[jp]) - ts):
            jp -= 1
        pose_dt_ms = abs(int(traj_ts[jp]) - ts) / 1e6
        if pose_dt_ms > 200.0:
            continue

        utm_xyz = traj_pos[jp].astype(np.float64)
        quat = traj_quat[jp].astype(np.float32)
        sp = _assign_frozen_split(float(utm_xyz[0]), float(utm_xyz[1]), split_cfg)

        # Copy exact rectified 960x768 image into self-contained eval_benchmark/rgb/
        rgb_name = f"{bag}__{ts}.jpg"
        rgb_dst = eval_rgb_dir / rgb_name
        if not rgb_dst.exists():
            shutil.copy2(img_src, rgb_dst)

        # Rasterize human road_surface polygons in 960x768 image space
        polys = [np.array(p, dtype=np.float64).reshape(-1, 2) for p in fr["polygons_flat"]]
        img_mask = rasterize_polygons_to_image_mask(polys, img_w=960, img_h=768)

        # Build identical 8-ch front-LiDAR BEV + local ground plane
        dummy_pos = np.zeros((BEV_H, BEV_W), dtype=np.uint8)
        lid = rasterize_front_lidar_bev_and_negatives(
            clouds[i],
            T_rtk_lidar,
            cam2ego_raw,
            K_out,
            dummy_pos,
            mount_pitch_deg=DEFAULT_MOUNT_PITCH_DEG,
            mount_roll_deg=DEFAULT_MOUNT_ROLL_DEG,
        )

        lifted = lift_image_mask_to_bev(
            img_mask,
            K_out=K_out,
            cam2ego_raw=cam2ego_raw,
            plane_n=lid["ground_plane_normal"],
            plane_c=lid["ground_plane_center"],
            hood_excl_x_m=HOOD_EXCLUSION_X_M,
            mount_pitch_deg=DEFAULT_MOUNT_PITCH_DEG,
            mount_roll_deg=DEFAULT_MOUNT_ROLL_DEG,
        )

        # Downsample 2D image mask 4x -> (192, 240) for fast image-space evaluation alongside full-res polygons
        img_mask_q = (cv2.resize(img_mask, (240, 192), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        _, lid_dt_ms, lid_causal = frame_lid_meta[i]

        records.append({
            "meta": {
                "bag": bag,
                "cvat_task_id": fr["cvat_task_id"],
                "cvat_frame_idx": fr["cvat_frame_idx"],
                "timestamp_ns": ts,
                "rgb_filename": rgb_name,
                "lighting": bag_meta["lighting"],
                "folder_tags": bag_meta["folder_tags"],
                "spatial_split": sp,
                "utm_x": float(utm_xyz[0]),
                "utm_y": float(utm_xyz[1]),
                "utm_z": float(utm_xyz[2]),
                "pose_dt_ms": round(pose_dt_ms, 2),
                "lidar_minus_rgb_ms": round(lid_dt_ms, 2),
                "lidar_causal_past": bool(lid_causal),
                "sources": fr["sources"],
                "road_img_pos_frac": round(float(img_mask.mean()), 4),
                "road_bev_pos_frac": round(float(lifted["road_bev_mask"][lifted["eval_valid_mask"] > 0].mean()), 4),
                "polygons_flat": fr["polygons_flat"],
            },
            "lidar_bev_feats": lid["lidar_bev_feats"],
            "road_bev_mask": lifted["road_bev_mask"],
            "eval_valid_bev_mask": lifted["eval_valid_mask"],
            "cam_fov_mask": lifted["cam_fov_mask"],
            "road_img_mask_q": img_mask_q,
            "ground_plane_normal": lid["ground_plane_normal"],
            "ground_plane_center": lid["ground_plane_center"],
            "utm_xyz": utm_xyz,
            "quat_fixed": quat,
        })

    print(f"[EVAL-BAG] {bag:28s} | built={len(records):3d}/{len(frames):3d} | {time.time()-t0:.1f}s", flush=True)
    return records


def build_train_day_night_pairs(phase1_root: Path, min_overlap: float = 0.25, top_k: int = 3) -> dict:
    """Find strictly Train-only geo-paired Day teachers for every Train Night keyframe via BEV frustum overlap!"""
    kfs = json.loads((phase1_root / "phase1_keyframe_index.json").read_text())

    # Load per-bag keyframes_bev metadata (utm_xyz, quat_fixed, cam_fov_mask)
    bag_cache = {}
    needed_bags = sorted({r["bag"] for r in kfs if r["spatial_split"] == "train" and r["lighting"] in ("day", "night")})
    for b in needed_bags:
        kz = np.load(phase1_root / "bags" / b / "keyframes_bev.npz")
        bag_cache[b] = {
            "utm_xyz": kz["utm_xyz"],
            "quat_fixed": kz["quat_fixed"],
            "cam_fov_mask": kz["cam_fov_mask"],
            "ts_ns": kz["ts_ns"],
        }

    train_day = []
    train_night = []
    for g_idx, r in enumerate(kfs):
        if r["spatial_split"] != "train":
            continue
        if r["lighting"] not in ("day", "night"):
            continue
        assert r["spatial_split"] == "train", "Strict zero-leakage guard: non-train frame in pairing!"
        bc = bag_cache[r["bag"]]
        k = int(r["kf_idx"])
        pos = bc["utm_xyz"][k]
        quat = bc["quat_fixed"][k]
        R = Rotation.from_quat(quat).as_matrix()
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        # Frustum center 14m ahead along heading -> matches BOTH same-dir AND 180-deg opposite-dir passes!
        fc = pos[:2] + 14.0 * np.array([np.cos(yaw), np.sin(yaw)])
        item = {
            "global_idx": g_idx,
            "bag": r["bag"],
            "kf_idx": k,
            "ts_ns": int(r["ts_ns"]),
            "pos": pos,
            "quat": quat,
            "yaw": yaw,
            "frustum_xy": fc,
            "cam_fov": bc["cam_fov_mask"][k],
        }
        if r["lighting"] == "day":
            train_day.append(item)
        else:
            train_night.append(item)

    day_fc = np.array([d["frustum_xy"] for d in train_day], dtype=np.float64)
    tree = cKDTree(day_fc)

    pairs = []
    n_paired = 0
    n_same_dir = 0
    n_opp_dir = 0
    best_overlaps = []

    for nf in train_night:
        cand_ids = tree.query_ball_point(nf["frustum_xy"], r=24.0)
        scored = []
        for ci in cand_ids:
            df = train_day[ci]
            w = compute_day_to_night_bev_warp(
                df["pos"], df["quat"], nf["pos"], nf["quat"],
                day_cam_fov=df["cam_fov"], night_cam_fov=nf["cam_fov"],
            )
            if w["overlap_frac"] >= min_overlap:
                scored.append((w["overlap_frac"], ci, w))
        scored.sort(key=lambda x: -x[0])

        # Select up to top_k temporally diverse daytime teachers (>= 2s apart if same bag)
        chosen = []
        for ov, ci, w in scored:
            df = train_day[ci]
            if any(c["day_bag"] == df["bag"] and abs(c["day_ts_ns"] - df["ts_ns"]) < int(2e9) for c in chosen):
                continue
            chosen.append({
                "day_global_idx": df["global_idx"],
                "day_bag": df["bag"],
                "day_kf_idx": df["kf_idx"],
                "day_ts_ns": df["ts_ns"],
                "overlap_frac": round(float(ov), 4),
                "heading_diff_deg": round(float(w["heading_diff_deg"]), 2),
                "ego_dist_m": round(float(w["ego_dist_m"]), 2),
                "direction_type": "same" if w["heading_diff_deg"] < 60.0 else ("opposite" if w["heading_diff_deg"] > 120.0 else "cross"),
            })
            if len(chosen) >= top_k:
                break

        if chosen:
            n_paired += 1
            best_overlaps.append(chosen[0]["overlap_frac"])
            if chosen[0]["direction_type"] == "same":
                n_same_dir += 1
            elif chosen[0]["direction_type"] == "opposite":
                n_opp_dir += 1
            pairs.append({
                "night_global_idx": nf["global_idx"],
                "night_bag": nf["bag"],
                "night_kf_idx": nf["kf_idx"],
                "night_ts_ns": nf["ts_ns"],
                "day_teachers": chosen,
            })

    summary = {
        "strictly_train_only": True,
        "min_overlap_threshold": min_overlap,
        "total_train_night_keyframes": len(train_night),
        "total_train_day_keyframes": len(train_day),
        "paired_train_night_keyframes": n_paired,
        "paired_frac": round(n_paired / max(len(train_night), 1), 4),
        "best_teacher_same_dir_count": n_same_dir,
        "best_teacher_opposite_dir_count": n_opp_dir,
        "best_teacher_cross_dir_count": n_paired - n_same_dir - n_opp_dir,
        "median_best_bev_overlap": round(float(np.median(best_overlaps)), 4) if best_overlaps else 0.0,
        "p90_best_bev_overlap": round(float(np.percentile(best_overlaps, 90)), 4) if best_overlaps else 0.0,
        "pairs": pairs,
    }
    return summary


def render_qa_visuals(phase1_root: Path, eval_dir: Path, eval_records: list[dict], pair_summary: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    extent = [-16, 16, 0, 32]

    # 1. CVAT Eval QA: pick 3 Spatial-Val Day + 3 Spatial-Val Night frames evenly spaced
    val_day = [i for i, r in enumerate(eval_records) if r["meta"]["spatial_split"] == "val" and r["meta"]["lighting"] == "day"]
    val_night = [i for i, r in enumerate(eval_records) if r["meta"]["spatial_split"] == "val" and r["meta"]["lighting"] == "night"]
    picks = []
    for arr, tag in ((val_day, "Val-Day"), (val_night, "Val-Night")):
        if arr:
            idxs = np.linspace(0, len(arr) - 1, min(3, len(arr)), dtype=int)
            for j in idxs:
                picks.append((arr[int(j)], tag))

    if picks:
        fig, axs = plt.subplots(len(picks), 3, figsize=(13.5, 2.75 * len(picks)), layout="constrained")
        if len(picks) == 1:
            axs = axs[None, :]
        for r_i, (idx, tag) in enumerate(picks):
            rec = eval_records[idx]
            m = rec["meta"]
            bgr = cv2.imread(str(eval_dir / "rgb" / m["rgb_filename"]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            polys = [np.array(p, dtype=np.float64).reshape(-1, 2) for p in m["polygons_flat"]]
            img_mask = rasterize_polygons_to_image_mask(polys, 960, 768)

            # Overlay green translucent road_surface on RGB
            ov = rgb.copy()
            ov[img_mask > 0] = (0.62 * ov[img_mask > 0] + 0.38 * np.array([34, 197, 94])).astype(np.uint8)
            cnts, _ = cv2.findContours(img_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cnts, -1, (34, 255, 110), 2)

            ax = axs[r_i, 0]
            ax.imshow(ov)
            ax.set(xlim=(0, 960), ylim=(768, 260), xticks=[], yticks=[])
            ax.set_ylabel(f"{tag}\n{m['bag'][-8:]}\nf={m['cvat_frame_idx']}\nroad={m['road_bev_pos_frac']*100:.1f}%", fontsize=8.5, fontweight="bold")
            if r_i == 0:
                ax.set_title("1. Human CVAT road_surface (0ms Exact RGB)", fontsize=10, fontweight="bold")

            ax = axs[r_i, 1]
            feats = rec["lidar_bev_feats"].astype(np.float32)
            zmax = np.where(feats[0] > 0.5, feats[3], np.nan)
            ax.imshow(zmax, origin="lower", extent=extent, cmap="viridis", vmin=-0.4, vmax=1.8, interpolation="nearest")
            ax.set(xlim=(-16, 16), ylim=(0, 32), xticks=[-10, 0, 10], yticks=[0, 10, 20, 30])
            ax.set_facecolor("#111827")
            ax.grid(alpha=0.2, color="white")
            if r_i == 0:
                ax.set_title("2. Causal Front LiDAR BEV (z_max_rel)", fontsize=10, fontweight="bold")

            ax = axs[r_i, 2]
            canvas = np.full((BEV_H, BEV_W, 3), [17, 24, 39], dtype=np.uint8)
            fov = rec["cam_fov_mask"] > 0
            ev = rec["eval_valid_bev_mask"] > 0
            rd = rec["road_bev_mask"] > 0
            canvas[fov] = [51, 65, 85]             # hood exclusion / in-FOV dark slate
            canvas[ev] = [71, 85, 105]             # eval-valid non-road (x>=4.5m)
            canvas[ev & rd] = [34, 197, 94]        # eval-valid human road_surface GT!
            ax.imshow(canvas, origin="lower", extent=extent, interpolation="nearest")
            ax.axhline(HOOD_EXCLUSION_X_M, color="#f59e0b", ls="--", lw=1.0, alpha=0.8)
            ax.set(xlim=(-16, 16), ylim=(0, 32), xticks=[-10, 0, 10], yticks=[0, 10, 20, 30])
            ax.grid(alpha=0.2, color="white")
            if r_i == 0:
                ax.set_title("3. Lifted BEV Road GT (x>=4.5m Eval Mask)", fontsize=10, fontweight="bold")

        fig.savefig(out_dir / "phase2_cvat_eval_qa.png", dpi=170)
        plt.close(fig)

    # 2. Geo-Paired Train Night <-> Train Day BEV Warping QA (pick 2 same-dir + 2 opposite-dir / high-overlap!)
    all_pairs = pair_summary["pairs"]
    same_p = [p for p in all_pairs if p["day_teachers"][0]["direction_type"] == "same"]
    opp_p = [p for p in all_pairs if p["day_teachers"][0]["direction_type"] == "opposite"]
    chosen_p = []
    if same_p:
        same_p.sort(key=lambda x: -x["day_teachers"][0]["overlap_frac"])
        chosen_p.append(same_p[len(same_p) // 6])
        if len(same_p) > 20:
            chosen_p.append(same_p[len(same_p) // 2])
    if opp_p:
        opp_p.sort(key=lambda x: -x["day_teachers"][0]["overlap_frac"])
        chosen_p.append(opp_p[len(opp_p) // 6])
        if len(opp_p) > 10:
            chosen_p.append(opp_p[len(opp_p) // 2])
    chosen_p = chosen_p[:4]

    if chosen_p:
        fig, axs = plt.subplots(len(chosen_p), 4, figsize=(16.5, 3.0 * len(chosen_p)), layout="constrained")
        if len(chosen_p) == 1:
            axs = axs[None, :]
        bag_npz_cache = {}
        for r_i, pr in enumerate(chosen_p):
            dt = pr["day_teachers"][0]
            nb, nk, nts = pr["night_bag"], pr["night_kf_idx"], pr["night_ts_ns"]
            db, dk, dts = dt["day_bag"], dt["day_kf_idx"], dt["day_ts_ns"]
            for b in (nb, db):
                if b not in bag_npz_cache:
                    bag_npz_cache[b] = np.load(phase1_root / "bags" / b / "keyframes_bev.npz")
            kn, kd = bag_npz_cache[nb], bag_npz_cache[db]

            n_rgb = cv2.cvtColor(cv2.imread(str(phase1_root / "bags" / nb / "rgb" / f"{nts}.jpg")), cv2.COLOR_BGR2RGB)
            d_rgb = cv2.cvtColor(cv2.imread(str(phase1_root / "bags" / db / "rgb" / f"{dts}.jpg")), cv2.COLOR_BGR2RGB)

            w = compute_day_to_night_bev_warp(
                kd["utm_xyz"][dk], kd["quat_fixed"][dk],
                kn["utm_xyz"][nk], kn["quat_fixed"][nk],
                day_cam_fov=kd["cam_fov_mask"][dk], night_cam_fov=kn["cam_fov_mask"][nk],
            )
            # Warp Day LiDAR obstacle height (z_max_rel > 0.35m) into Night ego BEV!
            n_feat = kn["lidar_bev_feats"][nk].astype(np.float32)
            d_feat = kd["lidar_bev_feats"][dk].astype(np.float32)
            n_obs = np.clip((n_feat[3] - 0.15) / 1.5, 0.0, 1.0) * (n_feat[0] > 0.5)
            d_obs = np.clip((d_feat[3] - 0.15) / 1.5, 0.0, 1.0) * (d_feat[0] > 0.5)
            d_obs_warped = warp_numpy_bev_bilinear(d_obs, w["grid_norm"])

            # Red = Night obstacles, Cyan (G+B) = Warped Day obstacles -> WHITE where perfectly aligned!
            overlay = np.zeros((BEV_H, BEV_W, 3), dtype=np.float32)
            overlay[w["valid_mask"]] = [0.10, 0.14, 0.22]
            overlay[:, :, 0] = np.clip(overlay[:, :, 0] + n_obs * 1.2, 0, 1)
            overlay[:, :, 1] = np.clip(overlay[:, :, 1] + d_obs_warped * 1.2, 0, 1)
            overlay[:, :, 2] = np.clip(overlay[:, :, 2] + d_obs_warped * 1.2, 0, 1)

            ax = axs[r_i, 0]
            ax.imshow(n_rgb)
            ax.set(xlim=(0, 960), ylim=(768, 240), xticks=[], yticks=[])
            ax.set_ylabel(f"{dt['direction_type'].upper()}\nΔyaw={dt['heading_diff_deg']:.0f}°\nd={dt['ego_dist_m']:.1f}m\nov={dt['overlap_frac']*100:.0f}%", fontsize=8.5, fontweight="bold")
            if r_i == 0:
                ax.set_title("1. Train Night Student RGB", fontsize=10, fontweight="bold")

            ax = axs[r_i, 1]
            ax.imshow(d_rgb)
            ax.set(xlim=(0, 960), ylim=(768, 240), xticks=[], yticks=[])
            if r_i == 0:
                ax.set_title("2. Geo-Paired Train Day Teacher RGB", fontsize=10, fontweight="bold")

            ax = axs[r_i, 2]
            n_zmax = np.where(n_feat[0] > 0.5, n_feat[3], np.nan)
            ax.imshow(n_zmax, origin="lower", extent=extent, cmap="viridis", vmin=-0.4, vmax=1.8, interpolation="nearest")
            ax.set(xlim=(-16, 16), ylim=(0, 32), xticks=[-10, 0, 10], yticks=[0, 10, 20, 30])
            ax.set_facecolor("#111827")
            ax.grid(alpha=0.2, color="white")
            if r_i == 0:
                ax.set_title("3. Night LiDAR BEV", fontsize=10, fontweight="bold")

            ax = axs[r_i, 3]
            ax.imshow(overlay, origin="lower", extent=extent, interpolation="nearest")
            ax.set(xlim=(-16, 16), ylim=(0, 32), xticks=[-10, 0, 10], yticks=[0, 10, 20, 30])
            ax.grid(alpha=0.2, color="white")
            if r_i == 0:
                ax.set_title("4. Align Proof (Red=Night, Cyan=Warped Day, White=Match)", fontsize=9.5, fontweight="bold")

        fig.savefig(out_dir / "phase2_day_night_pair_qa.png", dpi=170)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-root", default=str(DEFAULT_PHASE1_ROOT))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    p1 = Path(args.phase1_root)
    eval_dir = p1 / "eval_benchmark"
    eval_rgb_dir = eval_dir / "rgb"
    eval_rgb_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = p1 / "phase2_report"
    qa_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen Phase 1 validation report & manifest
    p1_rep = json.loads((p1 / "validation_report/phase1_validation_report.json").read_text())
    p1_man = json.loads((p1 / "phase1_extraction_manifest.json").read_text())
    bag_meta_map = {b["bag"]: b for b in p1_man["bags"] if b.get("status") == "OK"}
    split_cfg = p1_rep["spatial_split"]

    # Load bag inventory & calibration
    src_cfg = yaml.safe_load((ROOT / "configs/data_sources.example.yaml").read_text())
    inv_rows = json.loads(Path(src_cfg["inventory"]).read_text())["rows"]
    inv_by_bag = {r["bag"]: r for r in inv_rows}
    ad = json.loads((ROOT / "outputs/reports/audit_details.json").read_text())
    cal_params = next(x["calibration"]["parameters"] for x in ad if x.get("calibration", {}).get("parameters"))

    print("=== STEP A: Fetch Non-Test Human CVAT road_surface Annotations (Read-Only) ===", flush=True)
    cvat_tasks = fetch_human_cvat_road_surface_tasks()

    all_records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for t in cvat_tasks:
            bag = t["bag"]
            if bag not in bag_meta_map:
                continue
            futs.append(ex.submit(
                process_one_eval_bag,
                bag,
                t["frames"],
                inv_by_bag[bag],
                src_cfg,
                cal_params,
                p1,
                eval_rgb_dir,
                split_cfg,
                bag_meta_map[bag],
            ))
        for f in concurrent.futures.as_completed(futs):
            all_records.extend(f.result())

    all_records.sort(key=lambda r: (r["meta"]["bag"], r["meta"]["timestamp_ns"]))
    n_eval = len(all_records)
    print(f"Total frozen human CVAT road_surface eval frames built: {n_eval}", flush=True)

    # Save frozen CVAT eval dataset (.npz + index .json)
    np.savez_compressed(
        eval_dir / "cvat_eval_dataset.npz",
        lidar_bev_feats=np.stack([r["lidar_bev_feats"] for r in all_records], axis=0),
        road_bev_mask=np.stack([r["road_bev_mask"] for r in all_records], axis=0),
        eval_valid_bev_mask=np.stack([r["eval_valid_bev_mask"] for r in all_records], axis=0),
        cam_fov_mask=np.stack([r["cam_fov_mask"] for r in all_records], axis=0),
        road_img_mask_q=np.stack([r["road_img_mask_q"] for r in all_records], axis=0),
        ground_plane_normal=np.stack([r["ground_plane_normal"] for r in all_records], axis=0),
        ground_plane_center=np.stack([r["ground_plane_center"] for r in all_records], axis=0),
        utm_xyz=np.stack([r["utm_xyz"] for r in all_records], axis=0),
        quat_fixed=np.stack([r["quat_fixed"] for r in all_records], axis=0),
    )
    eval_metas = [r["meta"] for r in all_records]
    for i, m in enumerate(eval_metas):
        m["eval_idx"] = i

    split_light_counts = defaultdict(int)
    for m in eval_metas:
        split_light_counts[f"{m['spatial_split']}_{m['lighting']}"] += 1

    eval_summary = {
        "total_eval_frames": n_eval,
        "n_bags": len({m["bag"] for m in eval_metas}),
        "split_lighting_counts": dict(sorted(split_light_counts.items())),
        "causal_past_lidar_frac": round(float(np.mean([m["lidar_causal_past"] for m in eval_metas])), 4),
        "median_pose_dt_ms": round(float(np.median([m["pose_dt_ms"] for m in eval_metas])), 2),
        "hood_exclusion_x_m": HOOD_EXCLUSION_X_M,
        "test_accessed": False,
        "CVAT_modified": False,
        "training_uses_cvat_labels": False,
    }
    (eval_dir / "cvat_eval_index.json").write_text(json.dumps({"summary": eval_summary, "frames": eval_metas}, ensure_ascii=False), encoding="utf-8")

    print("\n=== STEP B: Build Strictly Train-Only Geo-Paired Day-Night BEV Index ===", flush=True)
    pair_summary = build_train_day_night_pairs(p1, min_overlap=0.25, top_k=3)
    (p1 / "train_day_night_pairs.json").write_text(json.dumps(pair_summary, ensure_ascii=False), encoding="utf-8")

    print("\n=== STEP C: Render Phase 2 Benchmark & Day-Night Alignment QA Visuals ===", flush=True)
    render_qa_visuals(p1, eval_dir, all_records, pair_summary, qa_dir)

    pair_stats_only = {k: v for k, v in pair_summary.items() if k != "pairs"}
    report = {
        "phase": "Phase2_Benchmark_And_Pairing",
        "cvat_eval_summary": eval_summary,
        "train_day_night_pairing": pair_stats_only,
    }
    (qa_dir / "phase2_benchmark_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PHASE 2 BENCHMARK & PAIRING SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
