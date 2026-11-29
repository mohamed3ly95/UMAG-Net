#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_benchmark_v3.py — resumable job runner for the UMAG-Net v3 benchmark
========================================================================

Kaggle gives ~30 GPU-hours/week and kills a session at 12 h (often earlier).
A single monolithic training call would therefore lose hours of work every time.
This driver runs exactly ONE (dataset, model, seed) per subprocess and records
every finished job in ``state.jsonl``.

Restarting the same command resumes where it stopped: completed jobs are
skipped, so a killed session costs at most one run (~15-25 min).

Typical use on Kaggle
---------------------
    # one 11-hour session
    !python run_benchmark_v3.py --max-hours 11

    # next session, same command — continues automatically
    !python run_benchmark_v3.py --max-hours 11

Outputs (under --work-dir, default /kaggle/working/umag_v3)
-----------------------------------------------------------
    state.jsonl                one line per finished job
    master_per_seed.csv        every successful run, ready for Table 4-7
    logs/<job>.log             full console log per job
    runs/<job>/results/        the per-job xlsx/csv produced by the benchmark
    ckpts/                     model checkpoints (shared, absolute path)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Code-side names.  Note "Lgg-mri" and "UniverSeg-v2" are how the benchmark
# script spells them internally; the manuscript calls them LGG-MRI / UniverSeg.
DATASETS = ["ACDC", "BUSI", "Kvasir-SEG", "Lgg-mri"]
# nnU-Net is NOT run here: it is a framework, not a backbone, and is executed
# with its official package by run_nnunet_official.py under its native recipe.
MODELS = ["UMAG-Net", "UMAG-Net-L", "U-Net", "U-Net-w32", "U-Net-w40",
          "UNet++", "MISSFormer", "VMUNet", "H-vmunet", "UM-Mamba", "BAM-UNet",
          "UniverSeg-v2", "SAM-Med2D", "nnSAM", "nnU-Net"]
SEEDS = [42, 123, 999]

# Models whose forward pass is run with gradient accumulation at micro-batch 1
# (see the benchmark script): each epoch costs roughly 8x a normal model.
HEAVY_MODELS = {"MISSFormer", "SAM-Med2D", "UniverSeg-v2", "nnSAM", "nnU-Net"}


def seeds_for(model: str, plan: str, seeds: list[int]) -> list[int]:
    """Which seeds this model gets under the chosen compute plan."""
    if plan == "full":
        return seeds
    # "deadline" plan: keep full repetition for the proposed model, 2 seeds for
    # the light baselines, and a single seed for the three models that are
    # ~8x more expensive per epoch.  Every table caption must state this.
    # the capacity-matched U-Net is the control for the size-vs-mechanism
    # question, so it gets the same three seeds as the proposed model
    if model in {"UMAG-Net", "UMAG-Net-L", "U-Net-w32", "U-Net-w40"}:
        return [42, 123, 999]
    if model in HEAVY_MODELS:
        return [42]
    return [42, 123]


# dataset name used by the benchmark -> folder name produced by prepare_all.py
DATASET_DIRS = {"ACDC": "acdc", "BUSI": "busi",
                "Kvasir-SEG": "kvasir_seg", "Lgg-mri": "lgg_mri"}


def resolve_data_root(explicit: str | None, datasets: list[str]) -> Path | None:
    """Find the folder that contains <ds>/test/images for every requested dataset."""
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    for pat in ("/kaggle/working/dataset", "/content/dataset",
                "/kaggle/working/*/dataset", "/kaggle/input/*/dataset",
                "/kaggle/input/*", "/kaggle/working/*"):
        cands += [Path(p) for p in glob.glob(pat)]

    seen: set[str] = set()
    for c in cands:
        if not c.is_dir():
            continue
        try:
            key = str(c.resolve())
        except OSError:
            key = str(c)
        if key in seen:
            continue
        seen.add(key)
        if all((c / DATASET_DIRS[d] / "test" / "images").is_dir() for d in datasets):
            return c
    return None


def describe_data_root(root: Path, datasets: list[str]) -> None:
    print(f"data root     : {root}")
    for d in datasets:
        p = root / DATASET_DIRS[d]
        n_tr = len(list((p / "train" / "images").glob("*.png")))
        n_te = len(list((p / "test" / "images").glob("*.png")))
        print(f"   {d:<12} train={n_tr:<5} test={n_te:<5} {p}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg-script", required=True,
                    help="path to 'UMAG-Net(v7—segmentation only).py'")
    ap.add_argument("--work-dir", default="/kaggle/working/umag_v3")
    ap.add_argument("--ckpt-dir", default="/kaggle/working/umag_v3/ckpts")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--plan", choices=["full", "deadline"], default="full",
                    help="full = 3 seeds everywhere; deadline = 3 seeds for "
                         "UMAG-Net, 2 for light baselines, 1 for the three "
                         "models that cost ~8x per epoch")
    ap.add_argument("--max-hours", type=float, default=11.0,
                    help="stop starting new jobs after this many hours "
                         "(leaves headroom inside the session limit)")
    ap.add_argument("--data-root", default=os.environ.get("UMAG_DATASET_ROOT", ""),
                    help="folder that contains acdc/ busi/ kvasir_seg/ lgg_mri/ "
                         "(auto-detected when omitted)")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--list", action="store_true", help="print the queue and exit")
    return ap.parse_args()


def build_queue(datasets, models, seeds, plan="full"):
    """UMAG-Net first: we want our own numbers as early as possible."""
    jobs = []
    for ds in datasets:
        for seed in seeds_for("UMAG-Net", plan, seeds):
            jobs.append((ds, "UMAG-Net", seed))
    for ds in datasets:
        for model in models:
            if model == "UMAG-Net":
                continue
            for seed in seeds_for(model, plan, seeds):
                jobs.append((ds, model, seed))
    return jobs


def job_key(ds, model, seed) -> str:
    return f"{ds}__{model.replace(' ', '_')}__s{seed}"


def load_state(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") == "ok":
            done.add(rec["key"])
    return done


def append_state(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def merge_results(per_seed_csv: Path, master: Path) -> int:
    """Append a finished job's per-seed rows to the master CSV."""
    if not per_seed_csv.exists():
        return 0
    rows = list(csv.DictReader(open(per_seed_csv, encoding="utf-8")))
    if not rows:
        return 0
    write_header = not master.exists()
    with open(master, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def run_one(args, ds, model, seed, run_root: Path, log_dir: Path,
            env: dict) -> tuple[str, float, str]:
    key = job_key(ds, model, seed)
    run_dir = run_root / key
    log_path = log_dir / f"{key}.log"
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(Path(args.seg_script).resolve()),
           "--datasets", ds, "--models", model, "--seeds", str(seed),
           "--epochs", str(args.epochs), "--ckpt-dir", str(Path(args.ckpt_dir).resolve()),
           "--n-qual", "0"]

    t0 = time.time()
    print(f"\n▶ {key}  (epochs={args.epochs})", flush=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(run_dir), env=env,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                errors="replace", bufsize=1)
        tail: list[str] = []
        for line in proc.stdout:
            log.write(line)
            tail.append(line.rstrip())
            if len(tail) > 25:
                tail.pop(0)
            stripped = line.strip()
            # keep the console readable: only epoch summaries and warnings
            if stripped.startswith(("  [", "  ──", "[", "▶")) or "Ep " in stripped:
                print("   " + stripped[:140], flush=True)
        proc.wait()
    elapsed = time.time() - t0

    if proc.returncode != 0:
        return "failed", elapsed, "\n".join(tail[-12:])
    return "ok", elapsed, ""


def main() -> None:
    try:  # the console on Windows defaults to cp1252; Kaggle is already UTF-8
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    args = parse_args()
    work = Path(args.work_dir)
    run_root = work / "runs"
    log_dir = work / "logs"
    for d in (work, run_root, log_dir, Path(args.ckpt_dir)):
        d.mkdir(parents=True, exist_ok=True)

    state_path = work / "state.jsonl"
    master = work / "master_per_seed.csv"

    queue = build_queue(args.datasets, args.models, args.seeds, args.plan)
    if args.list:
        for ds, model, seed in queue:
            print(job_key(ds, model, seed))
        print(f"\n{len(queue)} jobs")
        return

    done = load_state(state_path)
    todo = [j for j in queue if job_key(*j) not in done]

    data_root = resolve_data_root(args.data_root or None, args.datasets)
    if data_root is None:
        print("\n[FATAL] the prepared dataset was not found.")
        print("Searched for: " + ", ".join(
            f"<root>/{DATASET_DIRS[d]}/test/images" for d in args.datasets))
        print("Pass the correct folder explicitly, e.g. --data-root "
              "/kaggle/working/dataset")
        return

    env = dict(os.environ)
    env["UMAG_DATASET_ROOT"] = str(data_root)
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    # Share one pretrained SAM-Med2D file across jobs instead of re-downloading
    # it into every run directory.
    env.setdefault("SAMMED2D_CHECKPOINT",
                   str(work / "pretrain_model" / "sam-med2d_b.pth"))
    # Share the cloned repositories (MobileSAM, VM-UNet, H-vmunet) across
    # jobs instead of re-cloning them into every per-job working directory.
    env.setdefault("EXTERNAL_SEG_MODELS_ROOT",
                      str(work / "external_seg_models"))

    print(f"work dir      : {work}")
    print(f"checkpoints   : {args.ckpt_dir}")
    describe_data_root(data_root, args.datasets)
    print(f"jobs total    : {len(queue)}")
    print(f"already done  : {len(done)}")
    print(f"remaining     : {len(todo)}")
    if not todo:
        print("\nAll jobs are already complete.")
        return
    print(f"time budget   : {args.max_hours} h\n")

    t_start = time.time()
    ok_this_session = 0
    failed: list[tuple[str, str]] = []

    for ds, model, seed in todo:
        key = job_key(ds, model, seed)
        spent_h = (time.time() - t_start) / 3600.0
        if spent_h >= args.max_hours:
            print(f"\n⏸ time budget reached ({spent_h:.2f} h). "
                  f"{ok_this_session} job(s) finished this session.")
            print("   Re-run the same command in the next session to continue.")
            break

        attempts = 0
        status = "failed"
        while attempts <= args.retries and status != "ok":
            attempts += 1
            status, elapsed, tail = run_one(args, ds, model, seed, run_root,
                                            log_dir, env)
            rec = {"key": key, "dataset": ds, "model": model, "seed": seed,
                   "status": status, "elapsed_s": round(elapsed, 1),
                   "attempt": attempts, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if status != "ok":
                rec["error_tail"] = tail
            append_state(state_path, rec)
            if status == "ok":
                n = merge_results(run_root / key / "results"
                                  / "comparison_table_per_seed.csv", master)
                print(f"   ✅ {key}  {elapsed/60:.1f} min  ({n} row(s) merged)")
                ok_this_session += 1
            else:
                print(f"   ❌ {key} failed (attempt {attempts})\n{tail}")

        if status != "ok":
            failed.append((key, str(log_dir / f"{key}.log")))

    total_h = (time.time() - t_start) / 3600.0
    print(f"\n{'='*66}\nSession finished in {total_h:.2f} h")
    print(f"  completed this session : {ok_this_session}")
    print(f"  failed                 : {len(failed)}")
    for key, log in failed:
        print(f"    - {key}  -> {log}")
    remaining = len(queue) - len(load_state(state_path))
    print(f"  remaining overall      : {remaining}")
    print(f"  master results         : {master}")
    print("=" * 66)


if __name__ == "__main__":
    main()
