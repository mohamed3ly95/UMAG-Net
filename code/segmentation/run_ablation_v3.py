#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_ablation_v3.py — Table 9 ablation for UMAG-Net v3
=====================================================

Table 9 compares five configurations:

    U-Net baseline | +Attn | +ASPP | +ASPP+Attn | UMAG-Net (full)

Two of them are already produced by the main benchmark, so they are *reused*
instead of retrained:

    U-Net baseline  -> "U-Net"     rows of master_per_seed.csv
    UMAG-Net (full) -> "UMAG-Net"  rows of master_per_seed.csv

The three remaining configurations are the same architecture with the new
UMAG_USE_ATTN / UMAG_USE_ASPP / UMAG_USE_MAUM toggles switched off, so only
3 x 4 x 1 = 12 runs are needed instead of 20, and every configuration has
exactly the same parameter count (the disabled modules stay in the model but
are not called) — which directly answers Reviewer 2's point 4 about capacity.

Usage
-----
    python run_ablation_v3.py --seg-script "UMAG-Net(v7—segmentation only).py" \
        --main /kaggle/working/umag_v3/master_per_seed.csv \
        --work-dir /kaggle/working/umag_ablation --max-hours 6

    # build the final table source from whatever has finished so far
    python run_ablation_v3.py --assemble-only --work-dir /kaggle/working/umag_ablation
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

DATASETS = ["ACDC", "BUSI", "Kvasir-SEG", "Lgg-mri"]

# Only the configurations that are not already covered by the main benchmark.
CONFIGS = {
    # all components off: the internal baseline.  The disabled modules stay in
    # the model and are simply not called, so every configuration has exactly
    # the same parameter count (10.55M) and the same topology.
    "none":      {"UMAG_USE_ATTN": "0", "UMAG_USE_ASPP": "0", "UMAG_USE_MAUM": "0"},
    "attn":      {"UMAG_USE_ATTN": "1", "UMAG_USE_ASPP": "0", "UMAG_USE_MAUM": "0"},
    "aspp":      {"UMAG_USE_ATTN": "0", "UMAG_USE_ASPP": "1", "UMAG_USE_MAUM": "0"},
    "aspp_attn": {"UMAG_USE_ATTN": "1", "UMAG_USE_ASPP": "1", "UMAG_USE_MAUM": "0"},
    # Reviewers 2.3 / 2.4 / 4.1: same architecture, same parameter count,
    # only the *information* carried by the confidence map changes.
    "no_feedback": {"UMAG_USE_ATTN": "1", "UMAG_USE_ASPP": "1",
                    "UMAG_USE_MAUM": "1", "UMAG_CONF_MODE": "no_feedback"},
    "const":       {"UMAG_USE_ATTN": "1", "UMAG_USE_ASPP": "1",
                    "UMAG_USE_MAUM": "1", "UMAG_CONF_MODE": "const"},
    "shuffled":    {"UMAG_USE_ATTN": "1", "UMAG_USE_ASPP": "1",
                    "UMAG_USE_MAUM": "1", "UMAG_CONF_MODE": "shuffle"},
    "conf_only":   {"UMAG_USE_ATTN": "0", "UMAG_USE_ASPP": "1",
                    "UMAG_USE_MAUM": "1"},
}

# Display order used in Table 9.
ORDER = ["none", "attn", "aspp", "aspp_attn",
         "no_feedback", "const", "shuffled", "conf_only", "full"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg-script", help="path to the segmentation benchmark")
    ap.add_argument("--main", default="/kaggle/working/umag_v3/master_per_seed.csv",
                    help="master_per_seed.csv produced by run_benchmark_v3.py")
    ap.add_argument("--work-dir", default="/kaggle/working/umag_ablation")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--configs", nargs="+", default=["all"],
                    choices=list(CONFIGS) + ["all"],
                    help="run only these ablation configurations")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--assemble-only", action="store_true")
    return ap.parse_args()


def load_done(state: Path) -> set[str]:
    if not state.exists():
        return set()
    out = set()
    for line in state.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") == "ok":
            out.add(rec["key"])
    return out


def append_row(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def run_job(args, cfg_name, flags, ds, seed, work: Path, env_base) -> tuple[str, float, str]:
    key = f"{cfg_name}__{ds}__s{seed}"
    run_dir = work / "runs" / key
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = work / "logs" / f"{key}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(Path(args.seg_script).resolve()),
           "--datasets", ds, "--models", "UMAG-Net", "--seeds", str(seed),
           "--epochs", str(args.epochs),
           "--ckpt-dir", str(work / "ckpts" / cfg_name),
           "--n-qual", "0"]

    env = dict(env_base)
    env.update(flags)
    print(f"\n▶ {key}  flags={flags}", flush=True)

    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        log.write(" ".join(cmd) + "\n" + str(flags) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(run_dir), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", bufsize=1)
        tail = []
        for line in proc.stdout:
            log.write(line)
            tail.append(line.rstrip())
            if len(tail) > 25:
                tail.pop(0)
            if "Ep " in line or line.strip().startswith("  ["):
                print("   " + line.strip()[:140], flush=True)
        proc.wait()
    elapsed = time.time() - t0

    if proc.returncode != 0:
        return "failed", elapsed, "\n".join(tail[-12:])
    return "ok", elapsed, ""


def job_csv(work: Path, key: str) -> Path:
    return work / "runs" / key / "results" / "comparison_table_per_seed.csv"


def merge_job(work: Path, key: str, out_csv: Path) -> int:
    src = job_csv(work, key)
    if not src.exists():
        return 0
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    if not rows:
        return 0
    cfg = key.split("__")[0]
    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if write_header:
            w.writeheader()
        for r in rows:
            r["Model"] = cfg
            w.writerow(r)
    return len(rows)


def assemble(main_csv: Path, ablation_csv: Path, out: Path) -> None:
    rows: list[dict] = []

    if main_csv.exists():
        for r in csv.DictReader(open(main_csv, encoding="utf-8")):
            if r["Model"] == "UMAG-Net":
                rows.append({**r, "Model": "full"})
            elif r["Model"] == "U-Net":
                rows.append({**r, "Model": "unet"})
    if ablation_csv.exists():
        rows += list(csv.DictReader(open(ablation_csv, encoding="utf-8")))

    if not rows:
        print("No results to assemble yet.")
        return

    agg: dict[tuple[str, str], dict[str, list[float]]] = {}
    for r in rows:
        k = (r["Dataset"], r["Model"])
        bucket = agg.setdefault(k, {"dice": [], "iou": [], "hd95": []})
        for metric in ("dice", "iou", "hd95"):
            bucket[metric].append(float(r[metric]))

    def ms(vals):
        if len(vals) == 1:
            return vals[0], 0.0
        return statistics.fmean(vals), statistics.pstdev(vals)

    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Dataset", "Configuration", "n_seeds",
                    "Dice_mean", "Dice_std", "IoU_mean", "IoU_std",
                    "HD95_mean", "HD95_std"])
        for ds in DATASETS:
            for cfg in ORDER:
                if (ds, cfg) not in agg:
                    continue
                b = agg[(ds, cfg)]
                d_m, d_s = ms(b["dice"])
                i_m, i_s = ms(b["iou"])
                h_m, h_s = ms(b["hd95"])
                w.writerow([ds, cfg, len(b["dice"]),
                            f"{d_m:.4f}", f"{d_s:.4f}",
                            f"{i_m:.4f}", f"{i_s:.4f}",
                            f"{h_m:.2f}", f"{h_s:.2f}"])
    print(f"\nTable 9 source written to {out}")
    for line in open(out, encoding="utf-8").read().splitlines():
        print("  " + line)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    args = parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    ablation_csv = work / "ablation_per_seed.csv"
    state = work / "state.jsonl"

    if args.assemble_only:
        assemble(Path(args.main), ablation_csv, work / "table9_source.csv")
        return

    if not args.seg_script:
        sys.exit("--seg-script is required unless --assemble-only is used")

    env_base = dict(os.environ)
    env_base["PYTHONUNBUFFERED"] = "1"
    env_base["OMP_NUM_THREADS"] = "2"
    env_base.setdefault("SAMMED2D_CHECKPOINT",
                        str(work / "pretrain_model" / "sam-med2d_b.pth"))
    # Share the cloned repositories (MobileSAM, VM-UNet, H-vmunet) across
    # jobs instead of re-cloning them into every per-job working directory.
    env_base.setdefault("EXTERNAL_SEG_MODELS_ROOT",
                      str(work / "external_seg_models"))

    wanted = list(CONFIGS) if "all" in args.configs else args.configs
    jobs = [(cfg, ds, seed)
            for cfg in wanted for ds in args.datasets for seed in args.seeds]
    done = load_done(state)
    todo = [j for j in jobs if f"{j[0]}__{j[1]}__s{j[2]}" not in done]

    print(f"ablation work dir : {work}")
    print(f"configurations    : {', '.join(CONFIGS)}")
    print(f"jobs total        : {len(jobs)}")
    print(f"already done      : {len(done)}")
    print(f"remaining         : {len(todo)}")
    print(f"time budget       : {args.max_hours} h\n")

    t_start = time.time()
    for cfg, ds, seed in todo:
        spent = (time.time() - t_start) / 3600.0
        if spent >= args.max_hours:
            print(f"\n⏸ time budget reached ({spent:.2f} h).")
            break

        key = f"{cfg}__{ds}__s{seed}"
        status, elapsed, tail = run_job(args, cfg, CONFIGS[cfg], ds, seed,
                                        work, env_base)
        rec = {"key": key, "config": cfg, "dataset": ds, "seed": seed,
               "status": status, "elapsed_s": round(elapsed, 1),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if status != "ok":
            rec["error_tail"] = tail
        append_row(state, rec)

        if status == "ok":
            n = merge_job(work, key, ablation_csv)
            print(f"   ✅ {key}  {elapsed/60:.1f} min  ({n} row(s))")
        else:
            print(f"   ❌ {key}\n{tail}")

    print(f"\nSession finished in {(time.time()-t_start)/3600.0:.2f} h")
    assemble(Path(args.main), ablation_csv, work / "table9_source.csv")


if __name__ == "__main__":
    main()
