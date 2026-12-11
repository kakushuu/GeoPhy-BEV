#!/usr/bin/env python3
"""Minimal quickstart example: run GeoPhy-BEV inference on a blind-night field frame
from Release v1.0.0 and save a 3-panel visualization (Night RGB, Traversability BEV,
and Speed-Decoupled Roughness + Aleatoric Uncertainty BEV).

Usage:
    python examples/quickstart_inference.py --sample-idx 35 --out outputs/demo_blind_night.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.traversability.geophy_bev import GeoPhyBEVNet, build_lidar_guided_image_grids_gpu

TRAV_CMAP = LinearSegmentedColormap.from_list(
    "geophy_trav",
    [(0.0, "#881337"), (0.28, "#dc2626"), (0.50, "#f59e0b"), (0.72, "#84cc16"), (1.0, "#047857")],
)
TRAV_CMAP.set_bad("#0f172a")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro-dir", type=Path, default=ROOT / "repro_eval")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/b5_stage2_full_s2026.pt")
    ap.add_argument("--sample-idx", type=int, default=35, help="Frame index in [0, 80] (27..80 are Blind Val-Night)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/demo_blind_night.png")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.repro_dir / "manifest.json").read_text())
    meta = manifest["frames"][args.sample_idx]
    bounds = manifest["phys_norm_bounds"]

    with np.load(args.repro_dir / "blind_val_81.npz") as z:
        lid = torch.from_numpy(z["lidar_bev_feats"][args.sample_idx : args.sample_idx + 1].astype(np.float32)).to(device)
        fov = torch.from_numpy(z["cam_fov_mask"][args.sample_idx : args.sample_idx + 1].astype(np.float32)).unsqueeze(1).to(device)
        pn = torch.from_numpy(z["ground_plane_normal"][args.sample_idx : args.sample_idx + 1].astype(np.float32)).to(device)
        pc = torch.from_numpy(z["ground_plane_center"][args.sample_idx : args.sample_idx + 1].astype(np.float32)).to(device)
        K_t = torch.from_numpy(z["K_out"].astype(np.float32)).to(device)
        C_eff_t = torch.from_numpy(z["C_eff"].astype(np.float32)).to(device)
        fov_np = z["cam_fov_mask"][args.sample_idx] > 0

    vfm_mm = np.load(str(args.repro_dir / "blind_val_81_dinov2_vitb14_fp16.npy"), mmap_mode="r")
    vfm = torch.from_numpy(np.array(vfm_mm[args.sample_idx : args.sample_idx + 1], dtype=np.float32, copy=True)).to(device)

    model = GeoPhyBEVNet(modality="fusion", vfm_in_dim=768, vfm_proj_dim=96, lidar_in_ch=8, lidar_proj_dim=64, emb_dim=96).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    grid_g, grid_min, grid_max, _ = build_lidar_guided_image_grids_gpu(lid, K_t, C_eff_t, plane_n=pn, plane_c=pc)
    vfm_bev = model.lift_vfm_to_bev(vfm, grid_g, grid_min, grid_max, fov)
    out = model.forward_from_bev(vfm_bev, lid, fov)

    trav_p = np.where(fov_np, out["trav_prob"][0, 0].cpu().numpy(), np.nan)
    rough = bounds["bp_p05"] + out["phys_mean"][0, 0].cpu().numpy() * (bounds["bp_p95"] - bounds["bp_p05"])
    rough_m = np.where(fov_np, rough, np.nan)
    rgb = np.asarray(Image.open(args.repro_dir / meta["rgb_file"]).convert("RGB"))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=200)
    axes[0].imshow(rgb)
    axes[0].set_title(f"Input RGB ({meta['sample_id']})")
    axes[0].axis("off")

    axes[1].imshow(trav_p, origin="lower", extent=[-16, 16, 0, 32], cmap=TRAV_CMAP, vmin=0, vmax=1)
    axes[1].set_title("GeoPhy-BEV Traversability p(x, y)")
    axes[1].set_xlabel("Lateral (m)"); axes[1].set_ylabel("Forward (m)")

    turbo = plt.get_cmap("turbo").copy()
    turbo.set_bad("#0f172a")
    axes[2].imshow(rough_m, origin="lower", extent=[-16, 16, 0, 32], cmap=turbo, vmin=0.08, vmax=0.52)
    axes[2].set_title("Speed-Decoupled Roughness μ(x, y)")
    axes[2].set_xlabel("Lateral (m)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Saved GeoPhy-BEV quickstart prediction -> {args.out}")


if __name__ == "__main__":
    main()
