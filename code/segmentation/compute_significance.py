#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_significance.py — rebuild Table 8 (statistics) from the checkpoints
===========================================================================

The benchmark computes the significance table inside ``compare_all_models``,
which needs every model of a dataset in one process.  The resumable runner
instead executes one (dataset, model, seed) per subprocess, so that sheet was
never produced.

This script recovers it without retraining: it loads each saved checkpoint,
runs inference on the held-out test split, collects per-image Dice, and calls
the benchmark's own ``run_significance_tests`` so the numbers come from exactly
the same code path as before.

Cost is inference only: 12 models x 4 datasets x 3 seeds on the test splits.

    python compute_significance.py \
        --bench ./umag_segmentation_benchmark.py \
        --dataset-root /kaggle/working/dataset \
        --ckpt-dir /kaggle/working/umag_v3/ckpts \
        --out ./table8
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import sys
from pathlib import Path


def load_bench(path: str):
    spec = importlib.util.spec_from_file_location("umag_bench", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["umag_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


def _norm(s: str) -> str:
    return s.lower().replace("-", "").replace("_", "").replace(" ", "")


def find_ckpt(ckpt_dir: Path, ds: str, model: str, seed: int) -> Path | None:
    """Exact match on {dataset}_{model}_seed{seed}_best.pth.

    Substring matching would confuse "U-Net" with "U-Net-w32"/"U-Net-w40",
    so the normalised prefix must match exactly.
    """
    prefix = _norm(ds) + _norm(model) + f"seed{seed}"
    for p in sorted(ckpt_dir.glob("*best.pth")):
        if _norm(p.stem).startswith(prefix):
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
    ap.add_argument("--out", default="./table8")
    ap.add_argument("--datasets", nargs="+",
                    default=["ACDC", "BUSI", "Kvasir-SEG", "Lgg-mri"])
    ap.add_argument("--models", nargs="+",
                    default=["UMAG-Net", "U-Net", "U-Net-w32", "U-Net-w40",
                             "UNet++", "MISSFormer", "VMUNet", "H-vmunet",
                             "UM-Mamba", "BAM-UNet", "UniverSeg-v2",
                             "SAM-Med2D", "nnSAM", "nnU-Net"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 999])
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    import os
    os.environ["UMAG_DATASET_ROOT"] = args.dataset_root   # must be set before import
    bench = load_bench(args.bench)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    print(f"dataset root : {args.dataset_root}")
    print(f"checkpoints  : {ckpt_dir}")

    all_frames = []
    for ds in args.datasets:
        print(f"\n=== {ds} ===")
        data = bench.build_datasets([ds])[ds]
        te_loader = DataLoader(data["seg_test"], batch_size=1, shuffle=False,
                               num_workers=0)

        per_model: dict[str, list] = {}
        for model_name in args.models:
            if model_name not in bench.COMPARISON_MODELS:
                continue
            runs = []
            missing = False
            for seed in args.seeds:
                ck = find_ckpt(ckpt_dir, ds, model_name, seed)
                if ck is None:
                    print(f"  [skip] {model_name} seed {seed}: no checkpoint")
                    missing = True
                    break
                bench.set_seed(seed)
                cls = bench.COMPARISON_MODELS[model_name][0]
                backbone = cls(bench.DATASET_CFG[ds]["in_ch"]).to(bench.DEVICE)
                state = torch.load(ck, map_location="cpu")
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                try:
                    backbone.load_state_dict(state, strict=False)
                except Exception as exc:
                    print(f"  [warn] {model_name} seed {seed}: {exc}")

                if hasattr(backbone, "set_support"):
                    bench._prepare_universeg_support(
                        backbone, data["seg_train"], seed, support_size=64)

                model = bench.SegModel(backbone).to(bench.DEVICE).eval()
                if hasattr(backbone, "set_support"):
                    _, per_image = bench._evaluate_loader_promptable(backbone, te_loader)
                else:
                    _, per_image = bench._evaluate_loader(model, te_loader)
                runs.append(per_image)
                print(f"  {model_name:<14} seed {seed:<5} "
                      f"dice={sum(p['dice'] for p in per_image)/len(per_image):.4f}")
            if runs and not missing:
                per_model[model_name] = runs

        if "UMAG-Net" not in per_model:
            print(f"  [warn] {ds}: no UMAG-Net checkpoints, skipping significance")
            continue
        frame = bench.run_significance_tests(per_model, ds)
        if frame is not None and len(frame):
            frame.insert(0, "Dataset", ds)
            all_frames.append(frame)
            print(f"  significance rows: {len(frame)}")

    if all_frames:
        import pandas as pd
        df = pd.concat(all_frames, ignore_index=True)
        path = out / "table8_significance.csv"
        df.to_csv(path, index=False)
        print(f"\nwritten: {path}")
        with pd.option_context("display.width", 200):
            print(df.head(30).to_string(index=False))
    else:
        print("\nno significance rows produced")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
