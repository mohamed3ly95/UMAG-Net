#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E2 -- Reviewer 2.2: does the gate suppress low-contrast boundaries?

Three measurements, all inference-only:

1. Images are stratified into tertiles of lesion-to-background contrast
   (|mu_in - mu_out| / sd_out) and Dice / HD95 are reported per stratum.

   IMPORTANT: this script does NOT produce a valid "without C" ablation.  C was
   in the loop during training, so replacing it at inference time (with 1.0, or
   even with its per-image mean, which keeps the activation scale) collapses the
   prediction to an empty mask: measured on ACDC seed 42, Dice goes from 0.925
   to 0.000 with C = 1 and to 0.001 with C = mean(C).  The decoder depends on the
   exact pattern it was trained with.  To compare against a model without C, run
   this script twice: once with --ckpt-dir pointing at the main checkpoints and
   once at the trained ablation checkpoints (aspp_attn, i.e. ASPP + attention
   and no MAUM), then compare the two tables.
2. The mean confidence is reported inside a 2-pixel band around the reference
   boundary, in the lesion interior and in the background.
3. HD95 is reported next to Dice for the same strata, because a mechanism that
   suppresses boundary evidence degrades the distance metric first.

A gain that exists only in the high-contrast stratum, or a confidence map that
collapses on the boundary band, would support the reviewer's concern.

Usage
    python exp2_contrast_stratification.py \
        --bench ./umag_segmentation_benchmark.py \
        --dataset-root /kaggle/working/dataset \
        --ckpt-dir /kaggle/working/umag_v3/ckpts \
        --out ./exp2 --seeds 42
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np


def load_bench(path: str):
    spec = importlib.util.spec_from_file_location("umag_bench", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["umag_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


def norm(s: str) -> str:
    return s.lower().replace("-", "").replace("_", "").replace(" ", "")


def find_ckpt(ckpt_dir: Path, ds: str, model: str, seed: int) -> Path | None:
    prefix = norm(ds) + norm(model) + f"seed{seed}"
    for p in sorted(Path(ckpt_dir).glob("*best.pth")):
        if norm(p.stem).startswith(prefix):
            return p
    return None


def patch_conf(bb, mode: dict):
    import torch

    original = bb.maum.forward

    def fwd(feat, *a, **k):
        conf, fr = original(feat, *a, **k)
        if mode["m"] == "const":
            # scale-preserving control: same mean activation, no spatial detail
            conf = conf.mean(dim=(2, 3), keepdim=True).expand_as(conf)
        return conf, fr

    bb.maum.forward = fwd


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")
    from scipy.ndimage import binary_erosion, distance_transform_edt

    st = np.ones((3, 3), bool)
    p_s = pred ^ binary_erosion(pred.astype(bool), st)
    g_s = gt ^ binary_erosion(gt.astype(bool), st)
    dt_g = distance_transform_edt(~g_s)
    dt_p = distance_transform_edt(~p_s)
    d = np.concatenate([dt_g[p_s], dt_p[g_s]])
    return float(np.percentile(d, 95)) if d.size else float("nan")


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = float((pred & gt).sum())
    return float((2 * inter + 1e-5) / (pred.sum() + gt.sum() + 1e-5))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--dataset-root", default="/kaggle/working/dataset")
    ap.add_argument("--ckpt-dir", default="/kaggle/working/umag_v3/ckpts")
    ap.add_argument("--out", default="./exp2")
    ap.add_argument("--datasets", nargs="+",
                    default=["ACDC", "BUSI", "Kvasir-SEG", "Lgg-mri"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--model", default="UMAG-Net")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--no-patch", action="store_true",
                    help="report the loaded model only; use this with the "
                         "trained no-C ablation checkpoints")
    args = ap.parse_args()

    os.environ["UMAG_DATASET_ROOT"] = args.dataset_root
    import torch
    import torch.nn.functional as F
    from scipy.ndimage import binary_dilation, binary_erosion

    bench = load_bench(args.bench)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for ds in args.datasets:
        root = bench._resolve_dataset_root(ds)
        test_ds = bench.SegDataset(os.path.join(root, "test", "images"),
                                   os.path.join(root, "test", "masks"),
                                   mode=bench.DATASET_CFG[ds]["mode"], augment=False)
        n = len(test_ds) if args.max_images <= 0 else min(len(test_ds), args.max_images)
        print(f"\n=== {ds} ({n} test images) ===")

        for seed in args.seeds:
            ck = find_ckpt(Path(args.ckpt_dir), ds, args.model, seed)
            if ck is None:
                print(f"  [skip] seed {seed}: no checkpoint")
                continue
            bench.set_seed(seed)
            cls = bench.COMPARISON_MODELS[args.model][0]
            bb = cls(bench.DATASET_CFG[ds]["in_ch"]).to(bench.DEVICE)
            state = torch.load(ck, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            bb.load_state_dict(state, strict=False)
            mode = {"m": "full"}
            patch_conf(bb, mode)
            bb.eval()

            recs = []
            with torch.no_grad():
                for i in range(n):
                    img, mask = test_ds[i]
                    x = img.unsqueeze(0).to(bench.DEVICE)
                    gt = (mask.squeeze().cpu().numpy() > 0.5).astype(np.uint8)
                    if gt.sum() == 0 or gt.sum() == gt.size:
                        continue
                    im = img.squeeze().cpu().numpy()

                    mu_in = float(im[gt > 0].mean())
                    mu_out = float(im[gt == 0].mean())
                    sd_out = float(im[gt == 0].std()) + 1e-6
                    contrast = abs(mu_in - mu_out) / sd_out

                    mode["m"] = "full"
                    o = bb(x)
                    seg = torch.sigmoid(o["seg"]).squeeze().cpu().numpy()
                    conf = F.interpolate(o["conf"], size=seg.shape, mode="bilinear",
                                         align_corners=False).squeeze().cpu().numpy()
                    pred_f = (seg > 0.5).astype(np.uint8)
                    d_f, h_f = dice(pred_f, gt), hd95(pred_f, gt)

                    band = (binary_dilation(gt, iterations=2)
                            & ~binary_erosion(gt, iterations=2))
                    inner = binary_erosion(gt, iterations=3)
                    bg = ~binary_dilation(gt, iterations=3)

                    mode["m"] = "const"
                    o2 = bb(x) if not args.no_patch else o
                    seg2 = torch.sigmoid(o2["seg"]).squeeze().cpu().numpy()
                    pred_c = (seg2 > 0.5).astype(np.uint8)
                    d_c, h_c = dice(pred_c, gt), hd95(pred_c, gt)
                    mode["m"] = "full"

                    recs.append(dict(contrast=contrast, d_f=d_f, d_c=d_c,
                                     h_f=h_f, h_c=h_c,
                                     c_band=float(conf[band].mean()) if band.any() else np.nan,
                                     c_in=float(conf[inner].mean()) if inner.any() else np.nan,
                                     c_bg=float(conf[bg].mean()) if bg.any() else np.nan))

            if not recs:
                print("  no non-empty masks")
                continue

            c = np.array([r["contrast"] for r in recs])
            q1, q2 = np.quantile(c, [1 / 3, 2 / 3])
            names = ["low", "mid", "high"]
            groups = [c <= q1, (c > q1) & (c <= q2), c > q2]
            for name, g in zip(names, groups):
                sub = [r for r, keep in zip(recs, g) if keep]
                if not sub:
                    continue
                rec = {
                    "dataset": ds, "seed": seed, "stratum": name, "n": len(sub),
                    "contrast_lo": round(float(min(r["contrast"] for r in sub)), 3),
                    "contrast_hi": round(float(max(r["contrast"] for r in sub)), 3),
                    "dice_full": round(float(np.mean([r["d_f"] for r in sub])), 4),
                    "dice_noC": round(float(np.mean([r["d_c"] for r in sub])), 4),
                    "hd95_full": round(float(np.nanmean([r["h_f"] for r in sub])), 2),
                    "hd95_noC": round(float(np.nanmean([r["h_c"] for r in sub])), 2),
                    "conf_band": round(float(np.nanmean([r["c_band"] for r in sub])), 4),
                    "conf_inside": round(float(np.nanmean([r["c_in"] for r in sub])), 4),
                    "conf_bg": round(float(np.nanmean([r["c_bg"] for r in sub])), 4),
                }
                rec["delta_dice"] = round(rec["dice_full"] - rec["dice_noC"], 4)
                rec["delta_hd95"] = round(rec["hd95_full"] - rec["hd95_noC"], 2)
                rows.append(rec)
                print(f"  {name:5s} n={rec['n']:<4d} dice {rec['dice_full']:.4f} vs "
                      f"{rec['dice_noC']:.4f}  hd95 {rec['hd95_full']:.2f} vs "
                      f"{rec['hd95_noC']:.2f}  C band={rec['conf_band']:.3f} "
                      f"in={rec['conf_inside']:.3f} bg={rec['conf_bg']:.3f}")

    if not rows:
        print("no results")
        return 1
    path = out / "contrast_strata.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
