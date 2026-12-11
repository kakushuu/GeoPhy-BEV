#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ONE-SHOT LOCKED Sealed-Test Evaluator (Phase 4 Step 3).

IMPORTANT SCIENTIFIC INTEGRITY PROTOCOL:
  - Run ONLY ONCE after ALL model architectures, hyperparameters, and checkpoints are 100% locked!
  - Extracts the 5 sealed test bags (09_50_34, 10_21_58, 13_49_55, 15_56_17, 16_07_01) into an isolated
    directory `./data/agri_trav_phase1/sealed_test_eval/` (NEVER mixed into train/val).
  - NEVER accesses CVAT project 14.
  - Audits each sealed-test frame's exact UTM distance to all 9,275 Train frames and reports BOTH:
      (a) All Sealed Test Frames across the 5 held-out bags
      (b) Strictly Geographically Disjoint Sealed Test Frames (dist_to_train >= 60 m)
  - Records exact SHA-256 hashes of every evaluated locked checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.extract_phase1_traversability import discover_scene_tags, process_single_bag
from scripts.extract_phase2_dinov2_cache import extract_to_memmap
from scripts.validate_phase1_traversability import primary_terrain_class
from src.traversability.geophy_bev import GeoPhyBEVNet, build_lidar_guided_image_grids_gpu
from src.traversability.physics_supervision import static_mounting_matrix
from src.traversability.vfm_bev_utils import (
    DEFAULT_MOUNT_PITCH_DEG,
    DEFAULT_MOUNT_ROLL_DEG,
    evaluate_physics_regression,
)

DEFAULT_PHASE1_ROOT = Path("./data/agri_trav_phase1")


def enforce_allowed_gpu_rule():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.strip():
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be explicitly set within {2,3,4,5,6}!")
    devs = [int(x.strip()) for x in vis.split(",") if x.strip()]
    if not devs or any(d not in (2, 3, 4, 5, 6) for d in devs):
        raise RuntimeError(f"Forbidden physical GPU in CUDA_VISIBLE_DEVICES={vis!r}! Allowed: 2..6 only.")
    return devs


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def eval_model_on_sealed_test(
    ckpt_path: Path,
    modality: str,
    hdif_mode: str,
    test_records: list[dict],
    bag_data: dict[str, dict[str, np.ndarray]],
    vfm_mm: np.ndarray,
    K_t: torch.Tensor,
    C_eff_t: torch.Tensor,
    norm_bounds: dict,
    device: torch.device,
) -> dict:
    model = GeoPhyBEVNet(modality=modality, vfm_in_dim=768, vfm_proj_dim=96, lidar_in_ch=8, lidar_proj_dim=64, emb_dim=96).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    scale_lo = norm_bounds["raw_fl_p05"] if hdif_mode == "raw_mps2" else (norm_bounds["fl_p05"] if hdif_mode == "norm_full" else norm_bounds["bp_p05"])
    scale_hi = norm_bounds["raw_fl_p95"] if hdif_mode == "raw_mps2" else (norm_bounds["fl_p95"] if hdif_mode == "norm_full" else norm_bounds["bp_p95"])

    n = len(test_records)
    bs = 32

    buckets_y = {"all": [], "geo60": []}
    buckets_p = {"all": [], "geo60": []}
    bp_pr = {"all": [], "geo60": []}
    bp_gt = {"all": [], "geo60": []}
    gy_pr = {"all": [], "geo60": []}
    gy_gt = {"all": [], "geo60": []}
    terrain_preds = {"all": {}, "geo60": {}}

    for s in range(0, n, bs):
        e = min(s + bs, n)
        vfm = torch.from_numpy(np.array(vfm_mm[s:e], dtype=np.float32, copy=True)).to(device)
        lid_l, fov_l, pos_l, hn_l, pv_l, bp_l, gy_l = [], [], [], [], [], [], []
        for idx in range(s, e):
            rec = test_records[idx]
            bd = bag_data[rec["bag"]]
            k = rec["kf_idx"]
            lid_l.append(bd["lidar_bev_feats"][k].astype(np.float32))
            fov_l.append(bd["cam_fov_mask"][k].astype(np.float32))
            pos_l.append(bd["pos_mask"][k] > 0)
            hn_l.append(bd["hard_neg_mask"][k] > 0)
            pv_l.append(bd["phys_valid_mask"][k] > 0)
            bp_l.append(bd["rough_bp_map"][k].astype(np.float32))
            gy_l.append(bd["gyro_map"][k].astype(np.float32))

        lid = torch.from_numpy(np.stack(lid_l, axis=0)).to(device)
        fov = torch.from_numpy(np.stack(fov_l, axis=0)).unsqueeze(1).to(device)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            grid_g, grid_min, grid_max, _ = build_lidar_guided_image_grids_gpu(lid, K_t, C_eff_t)
            vfm_bev = model.lift_vfm_to_bev(vfm, grid_g, grid_min, grid_max, fov) if modality != "lidar_only" else None
            out = model.forward_from_bev(vfm_bev, lid if modality != "rgb_only" else None, fov)

        prob = out["trav_prob"][:, 0].float().cpu().numpy()
        p_c0 = scale_lo + out["phys_mean"][:, 0].float().cpu().numpy() * (scale_hi - scale_lo)
        p_c1 = norm_bounds["gy_p05"] + out["phys_mean"][:, 1].float().cpu().numpy() * (norm_bounds["gy_p95"] - norm_bounds["gy_p05"])

        for bi in range(e - s):
            rec = test_records[s + bi]
            bks = ["all"] + (["geo60"] if rec["geo_disjoint_60m"] else [])
            tc = rec["terrain_class"]

            pp = prob[bi][pos_l[bi]]
            pn = prob[bi][hn_l[bi]]
            if len(pp) > 0 and len(pn) > 0:
                sp = pp[::max(1, len(pp) // 128)]
                sn = pn[::max(1, len(pn) // 128)]
                yy = np.concatenate([np.ones(len(sp), dtype=np.uint8), np.zeros(len(sn), dtype=np.uint8)])
                pr = np.concatenate([sp, sn])
                for bk in bks:
                    buckets_y[bk].append(yy)
                    buckets_p[bk].append(pr)

            ok_bp = pv_l[bi] & np.isfinite(bp_l[bi])
            if ok_bp.sum() >= 20:
                sub_p = p_c0[bi][ok_bp][::max(1, int(ok_bp.sum()) // 128)]
                sub_g = bp_l[bi][ok_bp][::max(1, int(ok_bp.sum()) // 128)]
                med_p = float(np.median(p_c0[bi][ok_bp]))
                for bk in bks:
                    bp_pr[bk].append(sub_p)
                    bp_gt[bk].append(sub_g)
                    terrain_preds[bk].setdefault(tc, []).append(med_p)

            ok_gy = pv_l[bi] & np.isfinite(gy_l[bi])
            if ok_gy.sum() >= 20:
                sub_p = p_c1[bi][ok_gy][::max(1, int(ok_gy.sum()) // 128)]
                sub_g = gy_l[bi][ok_gy][::max(1, int(ok_gy.sum()) // 128)]
                for bk in bks:
                    gy_pr[bk].append(sub_p)
                    gy_gt[bk].append(sub_g)

    out_m = {"checkpoint_sha256": file_sha256(ckpt_path)[:16]}
    for bk in ("all", "geo60"):
        sub_m = {}
        if buckets_y[bk]:
            yy = np.concatenate(buckets_y[bk])
            pp = np.concatenate(buckets_p[bk])
            sub_m["pos_hneg_auroc"] = round(float(roc_auc_score(yy, pp)), 4)
            sub_m["pos_hneg_auprc"] = round(float(average_precision_score(yy, pp)), 4)
        if bp_pr[bk]:
            sub_m["roughness_bp"] = evaluate_physics_regression(
                np.concatenate(bp_pr[bk]), np.concatenate(bp_gt[bk]), np.ones(sum(len(x) for x in bp_pr[bk]), dtype=bool)
            )
        if gy_pr[bk]:
            sub_m["stability_gyro"] = evaluate_physics_regression(
                np.concatenate(gy_pr[bk]), np.concatenate(gy_gt[bk]), np.ones(sum(len(x) for x in gy_pr[bk]), dtype=bool)
            )
        # Cross-terrain ranking AUROC if both rough & smooth classes exist
        tp = terrain_preds[bk]
        t_auc = {}
        if "FTT" in tp:
            ftt = np.array(tp["FTT"])
            for k_sm in ("NH", "RH", "VR", "BR", "TLFR"):
                if k_sm in tp and len(tp[k_sm]) >= 10:
                    sm = np.array(tp[k_sm])
                    t_auc[f"FTT_vs_{k_sm}"] = round(float(roc_auc_score(
                        np.concatenate([np.ones(len(ftt)), np.zeros(len(sm))]),
                        np.concatenate([ftt, sm]),
                    )), 4)
        sub_m["terrain_ranking_auroc"] = t_auc
        out_m[bk] = sub_m
    return out_m


def build_isolated_bag_index(args_tuple):
    """Build isolated MCAP offset index_i.json inside sealed_test_eval/index_cache without touching shared cache_root."""
    row, reader_module, idx_cache_root = args_tuple
    if reader_module not in sys.path:
        sys.path.insert(0, reader_module)
    from occ_extract import index_bag

    bag = row["bag"]
    bdir = Path(idx_cache_root) / bag
    bdir.mkdir(parents=True, exist_ok=True)
    indexed = 0
    for i, meta in enumerate(row["files"]):
        ip = bdir / f"index_{i}.json"
        if ip.exists():
            indexed += 1
            continue
        p = Path(meta["path"])
        st = p.stat()
        rows, _audit = index_bag(p, st.st_size, 0)
        ip.write_text(json.dumps(rows), encoding="utf-8")
        indexed += 1
    return bag, indexed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-root", default=str(DEFAULT_PHASE1_ROOT))
    ap.add_argument("--confirm-locked-one-shot", action="store_true", required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    devs = enforce_allowed_gpu_rule()
    device = torch.device("cuda:0")
    p1 = Path(args.phase1_root)
    st_root = p1 / "sealed_test_eval"
    st_root.mkdir(parents=True, exist_ok=True)
    idx_cache_root = st_root / "index_cache"
    idx_cache_root.mkdir(parents=True, exist_ok=True)
    rep_dir = p1 / "phase4_report"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build isolated MCAP indices for the 5 sealed test bags (ZERO mutation to shared cache_root!)
    src_cfg = yaml.safe_load((ROOT / "configs/data_sources.example.yaml").read_text())
    locked_src_cfg = {**src_cfg, "cache_root": str(idx_cache_root)}
    inv_rows = json.loads(Path(src_cfg["inventory"]).read_text())["rows"]
    test_rows = [r for r in inv_rows if r.get("split") == "test"]
    audit_details = {x["bag"]: x for x in json.loads((ROOT / "outputs/reports/audit_details.json").read_text())}
    scene_tags = discover_scene_tags()

    print(f"=== ONE-SHOT SEALED TEST INDEXING & EXTRACTION ({len(test_rows)} sealed test bags) ===", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(test_rows))) as pool:
        futs = [pool.submit(build_isolated_bag_index, (r, src_cfg["reader_module"], str(idx_cache_root))) for r in test_rows]
        for f in as_completed(futs):
            bname, nfiles = f.result()
            print(f"  [SEALED-IDX] {bname:28s} | isolated index_0..{nfiles-1}.json ready", flush=True)

    shared_cal = next(x["calibration"]["parameters"] for x in audit_details.values() if x.get("calibration", {}).get("parameters"))
    tasks = []
    for row in test_rows:
        bag = row["bag"]
        cal = audit_details.get(bag, {}).get("calibration", {}).get("parameters") or shared_cal
        # Pass isolated copy tagged 'sealed_test_locked' so extract_phase1_traversability's guard stays untouched
        locked_row = {**row, "split": "sealed_test_locked"}
        tasks.append((locked_row, locked_src_cfg, cal, scene_tags.get(bag, []), str(st_root), 1.0, False))

    ext_results = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        futs = [pool.submit(process_single_bag, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            ext_results.append(r)
            print(f"  [SEALED-EXT] {r['bag']:28s} | status={r.get('status')} | kf={r.get('n_keyframes')} | tags={r.get('folder_tags')}", flush=True)

    ok_test = sorted([r for r in ext_results if r.get("status") == "OK"], key=lambda x: x["bag"])

    # 2. Audit exact geographic UTM distance of every sealed-test keyframe to all 9,275 Train keyframes
    train_kfs = [r for r in json.loads((p1 / "phase1_keyframe_index.json").read_text()) if r["spatial_split"] == "train"]
    train_xy = np.array([[r["utm_x"], r["utm_y"]] for r in train_kfs], dtype=np.float64)
    train_tree = cKDTree(train_xy)

    test_records = []
    bag_data = {}
    rgb_paths = []
    for b in ok_test:
        bag = b["bag"]
        bdir = st_root / "bags" / bag
        with np.load(bdir / "keyframes_bev.npz") as z:
            bd = {k: z[k] for k in ("K_out", "ts_ns", "utm_xyz", "lidar_bev_feats", "pos_mask", "hard_neg_mask", "cam_fov_mask", "phys_valid_mask", "rough_bp_map", "gyro_map")}
        bag_data[bag] = bd
        tclass = primary_terrain_class(b["folder_tags"], b["lighting"])
        dists = train_tree.query(bd["utm_xyz"][:, :2])[0]
        for k in range(len(bd["ts_ns"])):
            ts = int(bd["ts_ns"][k])
            rgb_paths.append(str(bdir / "rgb" / f"{ts}.jpg"))
            test_records.append({
                "bag": bag,
                "kf_idx": k,
                "ts_ns": ts,
                "lighting": b["lighting"],
                "terrain_class": tclass,
                "dist_to_train_m": round(float(dists[k]), 2),
                "geo_disjoint_60m": bool(dists[k] >= 60.0),
            })

    n_geo60 = sum(r["geo_disjoint_60m"] for r in test_records)
    print(f"Sealed test keyframes: total={len(test_records)} across {len(ok_test)} bags | geo_disjoint>=60m={n_geo60} ({n_geo60*100/max(len(test_records),1):.1f}%)", flush=True)

    # 3. Extract frozen DINOv2 ViT-B/14 features for sealed test frames on GPU 2-6
    vfm_npy = st_root / "sealed_test_dinov2_vitb14_fp16.npy"
    need_vfm = True
    if vfm_npy.exists():
        try:
            existing_mm = np.load(str(vfm_npy), mmap_mode="r")
            if existing_mm.shape[0] == len(rgb_paths) and existing_mm.shape[0] > 0:
                need_vfm = False
        except Exception:
            need_vfm = True
    if need_vfm:
        import timm
        model_vfm = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, dynamic_img_size=True, num_classes=0).eval().cuda()
        extract_to_memmap(model_vfm, rgb_paths, vfm_npy, batch_size=48, num_workers=6)
        del model_vfm
        torch.cuda.empty_cache()

    vfm_mm = np.load(str(vfm_npy), mmap_mode="r")
    K_out = bag_data[ok_test[0]["bag"]]["K_out"].astype(np.float32)
    cal_params = next(x["calibration"]["parameters"] for x in audit_details.values() if x.get("calibration", {}).get("parameters"))
    D_mount = static_mounting_matrix(DEFAULT_MOUNT_PITCH_DEG, DEFAULT_MOUNT_ROLL_DEG)
    C_eff_np = (D_mount @ np.array(cal_params["cam2ego"], dtype=np.float64)).astype(np.float32)
    K_t = torch.from_numpy(K_out).to(device)
    C_eff_t = torch.from_numpy(C_eff_np).to(device)

    # Load strictly Train-only normalization bounds
    p1_rep = json.loads((p1 / "validation_report/phase1_validation_report.json").read_text())
    q_rep = p1_rep["train_only_norm_quantiles"]
    hb = json.loads((p1 / "hdif_raw_norm_bounds.json").read_text())["hdif_raw_full_mps2_p05_p50_p95"]
    norm_bounds = {
        "bp_p05": float(q_rep["roughness_bp_norm_p05_p50_p95"][0]),
        "bp_p95": float(q_rep["roughness_bp_norm_p05_p50_p95"][2]),
        "gy_p05": float(q_rep["stability_gyro_norm_p05_p50_p95"][0]),
        "gy_p95": float(q_rep["stability_gyro_norm_p05_p50_p95"][2]),
        "fl_p05": 0.0830,
        "fl_p95": 0.6012,
        "raw_fl_p05": float(hb[0]),
        "raw_fl_p95": float(hb[2]),
    }

    # 4. Evaluate ALL locked Phase 3/4 checkpoints ONCE on sealed test!
    p3 = p1 / "phase3_runs"
    p4 = p1 / "phase4_runs"
    candidates = [
        ("b1_rgb_s2026", p3 / "b1_rgb_wvn/best.pt", "rgb_only", "none"),
        ("b1_rgb_s2027", p4 / "b1_rgb_wvn_s2027/best.pt", "rgb_only", "none"),
        ("b1_rgb_s2028", p4 / "b1_rgb_wvn_s2028/best.pt", "rgb_only", "none"),
        ("b2_lidar_s2026", p3 / "b2_lidar_pu/best.pt", "lidar_only", "none"),
        ("b3_hdif_raw_s2026", p4 / "b3_hdif_raw_s2026/best.pt", "fusion", "raw_mps2"),
        ("b4_nodistill_s2026", p3 / "b4_ours_no_distill/best.pt", "fusion", "none"),
        ("b4_nodistill_s2027", p4 / "b4_ours_no_distill_s2027/best.pt", "fusion", "none"),
        ("b4_nodistill_s2028", p4 / "b4_ours_no_distill_s2028/best.pt", "fusion", "none"),
        ("b5_stage2_full_s2026", p4 / "b5_stage2_full_s2026/best.pt", "fusion", "none"),
        ("b5_stage2_full_s2027", p4 / "b5_stage2_full_s2027/best.pt", "fusion", "none"),
        ("b5_stage2_full_s2028", p4 / "b5_stage2_full_s2028/best.pt", "fusion", "none"),
        ("b5_stage2_no_mstatic_s2026", p4 / "b5_stage2_no_mstatic_s2026/best.pt", "fusion", "none"),
        ("b5_scratch_full_s2026", p3 / "b5_ours_full/best.pt", "fusion", "none"),
    ]

    results = {}
    for name, ckpt_p, mod, hm in candidates:
        if not ckpt_p.exists():
            print(f"  [SKIP] Missing {ckpt_p}", flush=True)
            continue
        m = eval_model_on_sealed_test(ckpt_p, mod, hm, test_records, bag_data, vfm_mm, K_t, C_eff_t, norm_bounds, device)
        results[name] = m
        a_bp = m["all"].get("roughness_bp", {}).get("spearman_r")
        a_gy = m["all"].get("stability_gyro", {}).get("spearman_r")
        a_au = m["all"].get("pos_hneg_auroc")
        g_bp = m["geo60"].get("roughness_bp", {}).get("spearman_r")
        print(f"  [SEALED-EVAL] {name:26s} | All: AU={a_au} bp_r={a_bp} gy_r={a_gy} | Geo60: bp_r={g_bp} t_auc={m['all'].get('terrain_ranking_auroc')}", flush=True)

    bag_stats = []
    for b in ok_test:
        sub = [r for r in test_records if r["bag"] == b["bag"]]
        bag_stats.append({
            "bag": b["bag"],
            "lighting": b["lighting"],
            "terrain_class": sub[0]["terrain_class"] if sub else "?",
            "n_keyframes": len(sub),
            "geo_disjoint_60m_count": sum(r["geo_disjoint_60m"] for r in sub),
            "median_dist_to_train_m": round(float(np.median([r["dist_to_train_m"] for r in sub])), 1),
        })

    out_report = {
        "phase": "Phase4_OneShot_Locked_Sealed_Test",
        "one_shot_locked": True,
        "CVAT_test_project_accessed": False,
        "physical_gpu_used": devs,
        "n_sealed_test_bags": len(ok_test),
        "total_sealed_test_keyframes": len(test_records),
        "geo_disjoint_60m_keyframes": n_geo60,
        "bag_geography_audit": bag_stats,
        "results": results,
    }
    (rep_dir / "sealed_test_one_shot_report.json").write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved locked one-shot sealed test report to {rep_dir / 'sealed_test_one_shot_report.json'}", flush=True)


if __name__ == "__main__":
    main()
