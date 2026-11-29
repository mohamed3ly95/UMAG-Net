#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyse_confidence.py — does the confidence map actually track error?
====================================================================

Reviewers 2.8 and 3.1 ask the question the paper did not answer: is the MAUM
confidence map a meaningful reliability signal, or an arbitrary gate?  This
script answers it with measurements, using only saved checkpoints (inference).

For every dataset, seed and condition it reports:

  * error-AUROC   — treat a pixel as "wrong" if the thresholded prediction
                    disagrees with the reference and ask how well 1 - C ranks
                    those pixels.  0.5 means the map carries no error
                    information.
  * error-corr    — Spearman correlation between C and pixel correctness,
                    averaged over images.
  * ECE / Brier   — calibration of the segmentation probability (15 bins).
  * Dice          — overlap, so the effect of the interventions is visible.

Conditions (3 forward passes per image, no retraining):
  full      the model as trained
  const     C replaced by 0.5 everywhere (keeps every operation)
  shuffle   C spatially flipped (keeps the statistics, removes correspondence)

Usage
-----
    python analyse_confidence.py \
        --bench ./umag_segmentation_benchmark.py \
        --dataset-root /kaggle/working/dataset \
        --ckpt-dir /kaggle/working/umag_v3/ckpts \
        --out ./confidence --datasets ACDC BUSI
"""

from __future__ import annotations

import argparse
import csv
import glob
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
    for p in sorted(ckpt_dir.glob("*best.pth")):
        if norm(p.stem).startswith(prefix):
            return p
    return None


def patch_maum(backbone, mode: str):
    """Replace the confidence output of MAUM without touching anything else."""
    if not hasattr(backbone, "maum"):
        return
    original = backbone.maum.forward

    def patched(feat, *a, **k):
        conf, fr = original(feat, *a, **k)
        if mode == "const":
            # C = 1 is the neutral element: every operation of the fusion
            # stays in place, only the modulation is removed.
            conf = torch_full_like(conf, 1.0)
        elif mode == "shuffle":
            conf = conf.flip(-1)
        return conf, fr

    backbone.maum.forward = patched


def torch_full_like(x, v):
    import torch
    return torch.full_like(x, v)


def ece_brier(prob: np.ndarray, target: np.ndarray, bins: int = 15):
    prob = prob.ravel()
    target = target.ravel()
    brier = float(np.mean((prob - target) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        ece += (m.mean()) * abs(prob[m].mean() - target[m].mean())
    return float(ece), brier


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--dataset-root", default="/kaggle/working/dataset")
    ap.add_argument("--ckpt-dir", default="/kaggle/working/umag_v3/ckpts")
    ap.add_argument("--out", default="./confidence")
    ap.add_argument("--datasets", nargs="+",
                    default=["ACDC", "BUSI", "Kvasir-SEG", "Lgg-mri"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 999])
    ap.add_argument("--model", default="UMAG-Net")
    ap.add_argument("--max-images", type=int, default=120,
                    help="cap the number of test images per dataset (speed)")
    ap.add_argument("--conditions", nargs="+", default=["full", "const", "shuffle"])
    args = ap.parse_args()

    os.environ["UMAG_DATASET_ROOT"] = args.dataset_root
    import torch
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr

    bench = load_bench(args.bench)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for ds in args.datasets:
        import os as _os
        from torch.utils.data import DataLoader as _DL
        root = bench._resolve_dataset_root(ds)
        test_ds = bench.SegDataset(
            _os.path.join(root, "test", "images"),
            _os.path.join(root, "test", "masks"),
            mode=bench.DATASET_CFG[ds]["mode"], augment=False)
        n = len(test_ds) if args.max_images <= 0 else min(len(test_ds), args.max_images)
        print(f"\n=== {ds} ({n} test images) ===")

        for seed in args.seeds:
            ck = find_ckpt(Path(args.ckpt_dir), ds, args.model, seed)
            if ck is None:
                print(f"  [skip] seed {seed}: no checkpoint")
                continue

            for cond in args.conditions:
                bench.set_seed(seed)
                cls = bench.COMPARISON_MODELS[args.model][0]
                bb = cls(bench.DATASET_CFG[ds]["in_ch"]).to(bench.DEVICE)
                state = torch.load(ck, map_location="cpu")
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                bb.load_state_dict(state, strict=False)
                if cond != "full":
                    patch_maum(bb, cond)
                bb.eval()

                dices, eces, briers, aucs, corrs = [], [], [], [], []
                blk_aucs, blk_corrs = [], []
                with torch.no_grad():
                    for i in range(n):
                        img, mask = test_ds[i]
                        x = img.unsqueeze(0).to(bench.DEVICE)
                        y = mask.unsqueeze(0).to(bench.DEVICE)
                        o = bb(x)
                        seg = torch.sigmoid(o["seg"]).squeeze().cpu().numpy()
                        conf = o["conf"]
                        conf = torch.nn.functional.interpolate(
                            conf, seg.shape, mode="bilinear",
                            align_corners=False).squeeze().cpu().numpy()
                        t = y.squeeze().cpu().numpy()

                        pred = (seg > 0.5).astype(np.uint8)
                        gt = (t > 0.5).astype(np.uint8)
                        inter = (pred & gt).sum()
                        dices.append(float((2 * inter + 1e-5) /
                                           (pred.sum() + gt.sum() + 1e-5)))

                        e, b = ece_brier(seg, t)
                        eces.append(e)
                        briers.append(b)

                        wrong = (pred != gt).astype(np.uint8)
                        if 0 < wrong.sum() < wrong.size:
                            aucs.append(roc_auc_score(wrong.ravel(),
                                                      (1.0 - conf).ravel()))
                            corr, _ = spearmanr(conf.ravel(), 1 - wrong.ravel())
                            if corr == corr:
                                corrs.append(float(corr))

                        # The confidence map is produced at the bottleneck
                        # (32x32) and upsampled, so pixel-level agreement is
                        # diluted by the interpolation.  Evaluate it at its own
                        # resolution: 8x8 blocks for a 256x256 input.
                        B = 8
                        h, w = wrong.shape
                        hb, wb = h // B, w // B
                        if hb > 1 and wb > 1:
                            err_b = (wrong[:hb * B, :wb * B]
                                     .reshape(hb, B, wb, B).mean(axis=(1, 3)) > 0.5)
                            conf_b = (conf[:hb * B, :wb * B]
                                      .reshape(hb, B, wb, B).mean(axis=(1, 3)))
                            if 0 < err_b.sum() < err_b.size:
                                blk_aucs.append(roc_auc_score(err_b.ravel(),
                                                              (1.0 - conf_b).ravel()))
                                c2, _ = spearmanr(conf_b.ravel(),
                                                  1 - err_b.ravel())
                                if c2 == c2:
                                    blk_corrs.append(float(c2))

                rec = {
                    "dataset": ds, "model": args.model, "seed": seed,
                    "condition": cond, "n_images": n,
                    "dice": round(float(np.mean(dices)), 4),
                    "error_auroc": round(float(np.mean(aucs)), 4) if aucs else "",
                    "error_corr": round(float(np.mean(corrs)), 4) if corrs else "",
                    "blk_auroc": round(float(np.mean(blk_aucs)), 4) if blk_aucs else "",
                    "blk_corr": round(float(np.mean(blk_corrs)), 4) if blk_corrs else "",
                    "ece": round(float(np.mean(eces)), 4),
                    "brier": round(float(np.mean(briers)), 4),
                }
                rows.append(rec)
                print(f"  seed {seed:<5} {cond:<8} dice={rec['dice']:.4f} "
                      f"pixAUROC={rec['error_auroc']} blkAUROC={rec['blk_auroc']} "
                      f"ECE={rec['ece']:.4f}")

    if not rows:
        print("\nno results")
        return 1
    path = out / "confidence_analysis.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
