#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E3 -- Reviewer 3.1 (alternative branch): C versus a deep-ensemble variance.

The reviewer accepted either a direct C-to-error experiment or a comparison
with Monte-Carlo dropout / ensemble variance.  MC dropout is not applicable
here (the network is trained without dropout), but the three training seeds are
an ensemble, so the comparison costs inference only.

For every image we compute

    mean, var  = mean and variance of the sigmoid output over seeds 42/123/999
    err        = error of the ensemble-mean prediction, on 8x8 blocks
    C          = mean confidence map over the three models, same blocks

and report the block-level AUROC of var and of 1-C against the *same* error
field, so the two detectors are scored on identical targets.

Usage
    python exp3_ensemble_variance.py \
        --bench ./umag_segmentation_benchmark.py \
        --dataset-root /kaggle/working/dataset \
        --ckpt-dir /kaggle/working/umag_v3/ckpts \
        --out ./exp3 --seeds 42 123 999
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


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--dataset-root", default="/kaggle/working/dataset")
    ap.add_argument("--ckpt-dir", default="/kaggle/working/umag_v3/ckpts")
    ap.add_argument("--out", default="./exp3")
    ap.add_argument("--datasets", nargs="+",
                    default=["ACDC", "BUSI", "Kvasir-SEG", "Lgg-mri"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 999])
    ap.add_argument("--model", default="UMAG-Net")
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    os.environ["UMAG_DATASET_ROOT"] = args.dataset_root
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score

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

        models = []
        for seed in args.seeds:
            ck = find_ckpt(Path(args.ckpt_dir), ds, args.model, seed)
            if ck is None:
                print(f"  [skip] seed {seed}: no checkpoint")
                break
            bench.set_seed(seed)
            cls = bench.COMPARISON_MODELS[args.model][0]
            bb = cls(bench.DATASET_CFG[ds]["in_ch"]).to(bench.DEVICE)
            state = torch.load(ck, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            bb.load_state_dict(state, strict=False)
            bb.eval()
            models.append((seed, bb))
        if len(models) < 2:
            print(f"  [skip] {ds}: need at least two seeds")
            continue

        var_auc, cmean_auc, cseed_auc = [], [], []
        dice_ens, dice_ind = [], []
        B = 8
        with torch.no_grad():
            for i in range(n):
                img, mask = test_ds[i]
                x = img.unsqueeze(0).to(bench.DEVICE)
                gt = (mask.squeeze().cpu().numpy() > 0.5).astype(np.uint8)
                probs, confs = [], []
                for seed, bb in models:
                    o = bb(x)
                    seg = torch.sigmoid(o["seg"]).squeeze().cpu().numpy()
                    conf = F.interpolate(o["conf"], size=seg.shape, mode="bilinear",
                                         align_corners=False).squeeze().cpu().numpy()
                    probs.append(seg)
                    confs.append(conf)
                    dice_ind.append(float((2 * ((seg > 0.5) & gt).sum() + 1e-5) /
                                          ((seg > 0.5).sum() + gt.sum() + 1e-5)))
                P = np.stack(probs)
                mean_p = P.mean(0)
                var_p = P.var(0)
                mean_c = np.mean(confs, axis=0)

                pred = (mean_p > 0.5).astype(np.uint8)
                dice_ens.append(float((2 * (pred & gt).sum() + 1e-5) /
                                      (pred.sum() + gt.sum() + 1e-5)))
                wrong = (pred != gt).astype(np.uint8)
                h, w = wrong.shape
                hb, wb = h // B, w // B
                err_b = (wrong[:hb * B, :wb * B]
                         .reshape(hb, B, wb, B).mean(axis=(1, 3)) > 0.5)
                if not (0 < err_b.sum() < err_b.size):
                    continue

                def blocks(m):
                    return m[:hb * B, :wb * B].reshape(hb, B, wb, B).mean(axis=(1, 3))

                var_auc.append(float(roc_auc_score(err_b.ravel(),
                                                   blocks(var_p).ravel())))
                cmean_auc.append(float(roc_auc_score(err_b.ravel(),
                                                     (1 - blocks(mean_c)).ravel())))
                cseed_auc.append(float(roc_auc_score(err_b.ravel(),
                                                     (1 - blocks(confs[0])).ravel())))

        rec = {"dataset": ds, "seeds": "+".join(str(s) for s, _ in models),
               "n_images": len(var_auc),
               "dice_ensemble": round(float(np.mean(dice_ens)), 4),
               "dice_individual": round(float(np.mean(dice_ind)), 4),
               "auroc_var": round(float(np.mean(var_auc)), 4),
               "auroc_C_mean": round(float(np.mean(cmean_auc)), 4),
               "auroc_C_seed1": round(float(np.mean(cseed_auc)), 4)}
        rows.append(rec)
        print(f"  dice ens={rec['dice_ensemble']:.4f} (single "
              f"{rec['dice_individual']:.4f}) | AUROC var={rec['auroc_var']:.3f} "
              f"C-mean={rec['auroc_C_mean']:.3f} C-s1={rec['auroc_C_seed1']:.3f}")

    if not rows:
        print("no results")
        return 1
    path = out / "ensemble_vs_confidence.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
