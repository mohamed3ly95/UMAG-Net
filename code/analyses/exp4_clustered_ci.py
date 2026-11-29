#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E4 -- Reviewer 4.7: clustered bootstrap confidence intervals for Delta-Dice.

Table 8 reports a point estimate and a p-value per comparison.  This script adds
the interval the reviewer asks for, with the resampling unit matched to the data:

    ACDC       patient   (patientNNN from the file name)
    LGG-MRI    subject   (TCGA_... identifier from the file name)
    BUSI       image     (no grouping in the release)
    Kvasir-SEG image

Delta is oriented so that a positive value means UMAG-Net is better:
Delta = Dice(UMAG) - Dice(baseline), averaged over images; the interval is a
2000-replicate cluster bootstrap.  Per-image Dice comes from the benchmark's
own evaluator, so the numbers agree with Table 8 by construction.

Usage
    python exp4_clustered_ci.py \
        --bench ./umag_segmentation_benchmark.py \
        --dataset-root /kaggle/working/dataset \
        --ckpt-dir /kaggle/working/umag_v3/ckpts \
        --out ./exp4 --seeds 42
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import re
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


def cluster_of(path: str) -> str:
    name = Path(path).name
    for pat in (r"patient\d+", r"TCGA[_-][A-Z]{2}[_-]\d+", r"subject\d+", r"case\d+"):
        m = re.search(pat, name, re.I)
        if m:
            return m.group(0).lower()
    return name


def boot_ci(delta: np.ndarray, clusters: np.ndarray, n_boot: int = 2000,
            seed: int = 0) -> tuple[float, float]:
    ids = np.unique(clusters)
    groups = [np.where(clusters == c)[0] for c in ids]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        means[b] = np.concatenate([delta[groups[j]] for j in pick]).mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--dataset-root", default="/kaggle/working/dataset")
    ap.add_argument("--ckpt-dir", default="/kaggle/working/umag_v3/ckpts")
    ap.add_argument("--out", default="./exp4")
    ap.add_argument("--datasets", nargs="+",
                    default=["ACDC", "BUSI", "Kvasir-SEG", "Lgg-mri"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--reference", default="UMAG-Net")
    ap.add_argument("--models", nargs="+",
                    default=["U-Net", "UNet++", "nnU-Net", "nnSAM",
                             "UniverSeg-v2", "VMUNet", "H-vmunet",
                             "UM-Mamba", "BAM-UNet"])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    os.environ["UMAG_DATASET_ROOT"] = args.dataset_root
    import torch
    from torch.utils.data import DataLoader

    bench = load_bench(args.bench)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for ds in args.datasets:
        print(f"\n=== {ds} ===")
        data = bench.build_datasets([ds])[ds]
        seg_test = data["seg_test"]
        loader = DataLoader(seg_test, batch_size=1, shuffle=False, num_workers=0)
        pairs = getattr(seg_test, "pairs", None)
        if pairs is not None:
            paths = [p for p, _ in pairs]
        else:  # fall back to the directory listing used by SegDataset
            import glob
            root = bench._resolve_dataset_root(ds)
            paths = sorted(glob.glob(os.path.join(root, "test", "images", "*.*")))
        clusters = np.array([cluster_of(p) for p in paths])
        unit = ("patient" if clusters[0].startswith("patient")
                else "subject" if clusters[0].startswith("tcga")
                else "image")
        print(f"  {len(clusters)} images, {len(np.unique(clusters))} {unit} units")

        per_image: dict[str, np.ndarray] = {}
        for model in [args.reference] + args.models:
            if model not in bench.COMPARISON_MODELS:
                print(f"  [skip] {model}: not in registry")
                continue
            runs = []
            ok = True
            for seed in args.seeds:
                ck = find_ckpt(Path(args.ckpt_dir), ds, model, seed)
                if ck is None:
                    print(f"  [skip] {model} seed {seed}: no checkpoint")
                    ok = False
                    break
                bench.set_seed(seed)
                cls = bench.COMPARISON_MODELS[model][0]
                bb = cls(bench.DATASET_CFG[ds]["in_ch"]).to(bench.DEVICE)
                state = torch.load(ck, map_location="cpu")
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                try:
                    bb.load_state_dict(state, strict=False)
                except Exception as exc:
                    print(f"  [warn] {model} {seed}: {exc}")

                if hasattr(bb, "set_support"):
                    bench._prepare_universeg_support(bb, data["seg_train"], seed,
                                                     support_size=64)
                    _, per = bench._evaluate_loader_promptable(bb, loader)
                else:
                    wrap = bench.SegModel(bb).to(bench.DEVICE).eval()
                    _, per = bench._evaluate_loader(wrap, loader)
                runs.append(np.array([float(p["dice"]) for p in per]))

            if ok and runs:
                vals = np.mean(np.stack(runs), axis=0)
                per_image[model] = vals
                print(f"  {model:<14} dice={vals.mean():.4f}")

        if args.reference not in per_image:
            print("  [skip] no reference model")
            continue

        ref = per_image[args.reference]
        for model, vals in per_image.items():
            if model == args.reference or vals.shape != ref.shape:
                continue
            delta = ref - vals
            lo, hi = boot_ci(delta, clusters, args.n_boot)
            rec = {"dataset": ds, "baseline": model, "unit": unit,
                   "n_images": int(len(clusters)),
                   "n_clusters": int(len(np.unique(clusters))),
                   "delta_umag_minus_baseline": round(float(delta.mean()), 4),
                   "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                   "excludes_zero": bool(lo > 0 or hi < 0)}
            rows.append(rec)
            print(f"    vs {model:<14} delta={rec['delta_umag_minus_baseline']:+.4f} "
                  f"CI=[{lo:+.4f}, {hi:+.4f}]")

    if not rows:
        print("no results")
        return 1
    path = out / "clustered_ci.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
