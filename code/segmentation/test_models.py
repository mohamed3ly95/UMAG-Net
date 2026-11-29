#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dynamic smoke test: build every comparison model and run one forward pass.

For each model registered in COMPARISON_MODELS this script

  1. imports the benchmark module from disk,
  2. constructs the backbone (ic=1, grayscale),
  3. wraps it in the benchmark's own SegModel (which normalises outputs),
  4. runs a single forward pass on a dummy 1x1x256x256 tensor,
  5. reports parameter count, latency, output keys and the segmentation shape,
  6. records the failure reason instead of aborting when something breaks.

Models that need an external repository or a CUDA-only operator (H-vmunet,
VMUNet, UM-Mamba, BAM-UNet) are reported separately unless --include-external
is passed, because they would clone repositories and require mamba_ssm.

    python test_models.py                     # fast, no network
    python test_models.py --include-external  # also try the Mamba models
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import sys
import time
import traceback
from pathlib import Path

EXTERNAL = {"H-vmunet", "VMUNet", "UM-Mamba", "BAM-UNet"}


def load_benchmark(path: str):
    spec = importlib.util.spec_from_file_location("umag_bench", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["umag_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default=None,
                    help="path to the segmentation benchmark .py")
    ap.add_argument("--size", type=int, default=256, help="dummy input resolution")
    ap.add_argument("--include-external", action="store_true",
                    help="also attempt models that need a repo clone / mamba_ssm")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="model names to skip (e.g. SAM-Med2D, which downloads "
                         "a ~400 MB checkpoint on construction)")
    args = ap.parse_args()

    bench_path = args.bench or [
        p for p in glob.glob(r"umag net/code/**/*.py", recursive=True)
        if "v7" in p][0]

    import torch

    print(f"benchmark: {Path(bench_path).name}")
    print("importing ...", flush=True)
    t0 = time.time()
    try:
        bench = load_benchmark(bench_path)
    except Exception:
        print("IMPORT FAILED\n" + traceback.format_exc())
        return 2
    print(f"imported in {time.time()-t0:.1f}s  "
          f"(device={bench.DEVICE}, {len(bench.COMPARISON_MODELS)} models)\n", flush=True)

    print(f"environment: torch {torch.__version__} | "
          f"cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  gpu{i}: {torch.cuda.get_device_name(i)}")
    for pkg in ("mamba_ssm", "timm", "einops", "thop", "h5py", "openpyxl"):
        try:
            __import__(pkg)
            state = "present"
        except Exception:
            state = "MISSING"
        print(f"  package {pkg:12s} {state}")
    print(flush=True)

    rows = []
    for name, entry in bench.COMPARISON_MODELS.items():
        cls = entry[0]
        if name in args.skip:
            rows.append((name, "-", "-", "-", "skipped by request"))
            continue
        if name in EXTERNAL and not args.include_external:
            rows.append((name, "-", "-", "-", "skipped (external repo / mamba_ssm)"))
            continue

        print(f"--- {name} ({cls.__name__})", flush=True)
        t = time.time()
        try:
            backbone = cls(ic=1)
            n_params = sum(p.numel() for p in backbone.parameters())
            # UniverSeg needs an in-context support set before its first forward
            if hasattr(backbone, "set_support"):
                s_img = torch.rand(8, 1, 128, 128)
                backbone.set_support(s_img, (s_img > 0.5).float())
                print("    (support set injected for the promptable model)", flush=True)
            model = bench.SegModel(backbone).eval()
            x = torch.zeros(1, 1, args.size, args.size)
            with torch.no_grad():
                out = model(x)
            seg = out["seg"]
            keys = ",".join(sorted(out.keys()))
            ok_shape = tuple(seg.shape) == (1, 1, args.size, args.size)
            status = f"OK  seg={tuple(seg.shape)}"
            if not ok_shape:
                status = f"BAD SHAPE {tuple(seg.shape)}"
            rows.append((name, f"{n_params/1e6:.2f}M", f"{time.time()-t:.1f}s",
                         keys, status))
            print(f"    {status}  keys=[{keys}]  "
                  f"params={n_params/1e6:.2f}M  {time.time()-t:.1f}s", flush=True)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            short = msg.splitlines()[0][:110]
            rows.append((name, "-", f"{time.time()-t:.1f}s", "-", f"FAIL {short}"))
            print(f"    FAIL {short}", flush=True)

    print("\n" + "=" * 96)
    print(f"{'model':<14}{'params':>9}{'time':>8}   {'outputs':<42}status")
    print("=" * 96)
    bad = 0
    for name, params, tm, keys, status in rows:
        if status.startswith(("FAIL", "BAD")):
            bad += 1
        print(f"{name:<14}{params:>9}{tm:>8}   {keys:<42}{status}")

    print("=" * 96)
    print(f"{len(rows)} models checked, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
