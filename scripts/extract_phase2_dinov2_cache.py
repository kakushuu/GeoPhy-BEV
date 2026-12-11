#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract and cache frozen DINOv2 ViT-B/14 dense spatial patch features on SCI (strictly GPU 2-6!).

Preserves exact 5:4 aspect ratio of 960x768 rectified images via 560x448 resize -> 40x32 patch grid (stride 14).
Stores flat zero-copy memory-mapped .npy arrays under ./data/agri_trav_phase1/vfm_cache/:
  - phase1_dinov2_vitb14_fp16.npy: (N_phase1, 768, 32, 40) float16  (~22.4 GB)
  - eval_cvat_dinov2_vitb14_fp16.npy: (N_eval, 768, 32, 40) float16 (~1.7 GB)
  - train_pca_basis.npz: strictly Train-only PCA basis (mean, components_128, top3_rgb_minmax) for fast vis & probes!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Enforce offline HuggingFace cache by default (SCI already caches vit_base_patch14_dinov2.lvd142m!)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_PHASE1_ROOT = Path("./data/agri_trav_phase1")
IMG_H, IMG_W = 448, 560       # Exact 5:4 ratio matching 768x960!
PATCH_H, PATCH_W = 32, 40     # 448/14 = 32, 560/14 = 40
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def enforce_allowed_gpu_rule():
    """Hard safety guard honoring SCI GPU constraint: NEVER run on physical GPU 0 or GPU 1."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.strip():
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be explicitly set to physical GPU within {2,3,4,5,6}!")
    devs = [int(x.strip()) for x in vis.split(",") if x.strip()]
    if not devs or any(d not in (2, 3, 4, 5, 6) for d in devs):
        raise RuntimeError(f"Forbidden physical GPU in CUDA_VISIBLE_DEVICES={vis!r}! Allowed: 2..6 only.")
    if len(devs) > 2:
        raise RuntimeError(f"Refusing to occupy >2 GPUs for feature extraction: {vis!r}")
    return devs


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        bgr = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing RGB image: {self.paths[idx]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        x = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return idx, torch.from_numpy(x)


def extract_to_memmap(
    model: torch.nn.Module,
    paths: list[str],
    out_npy: Path,
    batch_size: int = 32,
    num_workers: int = 6,
    device: str = "cuda:0",
) -> tuple[int, int]:
    n = len(paths)
    embed_dim = int(model.embed_dim)
    tmp_npy = out_npy.with_suffix(".tmp.npy")
    mm = np.lib.format.open_memmap(
        str(tmp_npy), mode="w+", dtype=np.float16, shape=(n, embed_dim, PATCH_H, PATCH_W)
    )

    ds = ImagePathDataset(paths)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    n_prefix = int(getattr(model, "num_prefix_tokens", 1))
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for idxs, imgs in dl:
            imgs = imgs.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                tokens = model.forward_features(imgs)  # (B, n_prefix + 1280, C)
                patch_toks = tokens[:, n_prefix:, :]   # (B, 1280, C)
                B, Np, C = patch_toks.shape
                assert Np == PATCH_H * PATCH_W, f"Expected {PATCH_H*PATCH_W} patches, got {Np}"
                fmap = patch_toks.transpose(1, 2).reshape(B, C, PATCH_H, PATCH_W)
            fmap_np = fmap.cpu().numpy().astype(np.float16)
            idx_np = idxs.numpy()
            mm[idx_np] = fmap_np
            done += len(idx_np)
            if done % (batch_size * 40) == 0 or done == n:
                elapsed = time.time() - t0
                fps = done / max(elapsed, 1e-3)
                print(f"  [{out_npy.name}] {done:5d}/{n:5d} ({done*100/n:5.1f}%) | {fps:6.1f} img/s | {elapsed:.1f}s", flush=True)

    mm.flush()
    del mm
    tmp_npy.replace(out_npy)
    return n, embed_dim


def fit_train_only_pca(
    phase1_npy: Path,
    kfs: list[dict],
    out_pca_npz: Path,
    n_components: int = 128,
    max_train_frames: int = 1500,
):
    """Fit PCA basis strictly on Spatial-Train frames (ZERO validation leakage!)."""
    t0 = time.time()
    train_idxs = [i for i, r in enumerate(kfs) if r["spatial_split"] == "train"]
    rng = np.random.default_rng(2026)
    sub = np.sort(rng.choice(train_idxs, size=min(max_train_frames, len(train_idxs)), replace=False))

    mm = np.load(str(phase1_npy), mmap_mode="r")
    # Subsample 48 spatial patches per sampled frame (bottom 2/3 ground+road+trees region + upper context)
    patches = []
    for i in sub:
        fm = mm[int(i)].astype(np.float32)  # (C, 32, 40)
        # Stride 4x5 -> 8x8 = 64 patches/frame -> 96,000 patch vectors!
        p = fm[:, ::4, ::5].reshape(fm.shape[0], -1).T
        patches.append(p)
    X = np.concatenate(patches, axis=0)  # (M, 768)
    mean = X.mean(axis=0, keepdims=True)
    Xc = X - mean
    # Fast randomized SVD via covariance eigendecomposition (768x768 is tiny & exact!)
    cov = (Xc.T @ Xc) / float(len(Xc) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    comps = eigvecs[:, :n_components].T.astype(np.float32)  # (128, 768)
    var_ratio = (eigvals / np.maximum(eigvals.sum(), 1e-12)).astype(np.float32)

    # Robust 2nd..98th percentile bounds for top-3 PCA RGB visualization
    proj3 = Xc @ comps[:3].T
    p02 = np.percentile(proj3, 2, axis=0).astype(np.float32)
    p98 = np.percentile(proj3, 98, axis=0).astype(np.float32)

    np.savez_compressed(
        out_pca_npz,
        mean=mean.squeeze(0).astype(np.float32),
        components=comps,
        explained_variance_ratio=var_ratio[:n_components],
        cumvar_3=float(var_ratio[:3].sum()),
        cumvar_32=float(var_ratio[:32].sum()),
        cumvar_64=float(var_ratio[:64].sum()),
        cumvar_128=float(var_ratio[:128].sum()),
        vis_p02=p02,
        vis_p98=p98,
    )
    print(
        f"[PCA-TRAIN] Fitted on {len(sub)} train frames ({len(X)} patches) in {time.time()-t0:.1f}s | "
        f"cumvar: top3={var_ratio[:3].sum()*100:.1f}%, top32={var_ratio[:32].sum()*100:.1f}%, "
        f"top64={var_ratio[:64].sum()*100:.1f}%, top128={var_ratio[:128].sum()*100:.1f}%",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-root", default=str(DEFAULT_PHASE1_ROOT))
    ap.add_argument("--model-name", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    devs = enforce_allowed_gpu_rule()
    print(f"Physical GPU guard passed: CUDA_VISIBLE_DEVICES={devs} | torch={torch.__version__} | device={torch.cuda.get_device_name(0)}", flush=True)

    import timm

    p1 = Path(args.phase1_root)
    cache_dir = p1 / "vfm_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = timm.create_model(args.model_name, pretrained=True, dynamic_img_size=True, num_classes=0)
    model.eval().cuda()
    print(f"Loaded frozen {args.model_name} (embed_dim={model.embed_dim}, prefix_tokens={getattr(model, 'num_prefix_tokens', 1)}) in {time.time()-t0:.1f}s", flush=True)

    # 1. Extract ALL Phase 1 keyframes (11,377 frames)
    kfs = json.loads((p1 / "phase1_keyframe_index.json").read_text())
    p1_paths = [str(p1 / "bags" / r["bag"] / "rgb" / f"{r['ts_ns']}.jpg") for r in kfs]
    p1_npy = cache_dir / "phase1_dinov2_vitb14_fp16.npy"
    if args.force or not p1_npy.exists():
        print(f"\n=== Extracting Phase 1 DINOv2 dense features ({len(p1_paths)} frames) ===", flush=True)
        n1, d1 = extract_to_memmap(model, p1_paths, p1_npy, batch_size=args.batch_size, num_workers=args.num_workers)
    else:
        mm = np.load(str(p1_npy), mmap_mode="r")
        n1, d1 = int(mm.shape[0]), int(mm.shape[1])
        print(f"Reusing existing {p1_npy} shape={mm.shape}", flush=True)

    # 2. Extract ALL Phase 2 Frozen CVAT Eval Benchmark frames (~888 frames)
    eval_idx_path = p1 / "eval_benchmark/cvat_eval_index.json"
    eval_npy = cache_dir / "eval_cvat_dinov2_vitb14_fp16.npy"
    n2 = 0
    if eval_idx_path.exists():
        ev = json.loads(eval_idx_path.read_text())
        ev_paths = [str(p1 / "eval_benchmark/rgb" / m["rgb_filename"]) for m in ev["frames"]]
        if args.force or not eval_npy.exists():
            print(f"\n=== Extracting CVAT Eval DINOv2 dense features ({len(ev_paths)} frames) ===", flush=True)
            n2, _ = extract_to_memmap(model, ev_paths, eval_npy, batch_size=args.batch_size, num_workers=args.num_workers)
        else:
            mm2 = np.load(str(eval_npy), mmap_mode="r")
            n2 = int(mm2.shape[0])
            print(f"Reusing existing {eval_npy} shape={mm2.shape}", flush=True)

    # 3. Fit strictly Train-only PCA basis (128-dim)
    pca_npz = cache_dir / "train_pca_basis.npz"
    fit_train_only_pca(p1_npy, kfs, pca_npz, n_components=128)

    meta = {
        "model_name": args.model_name,
        "input_hw": [IMG_H, IMG_W],
        "patch_hw": [PATCH_H, PATCH_W],
        "embed_dim": d1,
        "dtype": "float16",
        "phase1_n_frames": n1,
        "eval_cvat_n_frames": n2,
        "physical_gpu_used": devs,
        "phase1_npy": str(p1_npy),
        "eval_cvat_npy": str(eval_npy),
        "train_pca_npz": str(pca_npz),
        "test_accessed": False,
    }
    (cache_dir / "vfm_cache_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== VFM CACHE COMPLETE ===", flush=True)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
