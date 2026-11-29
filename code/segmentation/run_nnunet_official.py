#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_nnunet_official.py — run the *official* nnU-Net on the benchmark splits
==========================================================================

Why this script exists
----------------------
``nnU-Net`` is a self-configuring *framework*, not a backbone that can be
dropped into a common training loop.  The previous benchmark entry named
"nnU-Net" was in fact a deeper five-stage 2D U-Net, which is not nnU-Net.

This script runs the authors' package (``nnunetv2``) with its own recipe, on
exactly the splits produced by ``prepare_all.py``, and evaluates the
predictions on the held-out test split using the same metric definitions as
the rest of the paper.  The result is reported separately, and the manuscript
states that nnU-Net is trained natively rather than under the uniform
20-epoch schedule.

What it does per dataset
------------------------
1. Converts the prepared split to the nnU-Net raw format
   (``imagesTr/<case>_0000.png``, ``labelsTr/<case>.png``, ``dataset.json``).
2. Writes ``splits_final.json`` so that fold 0 trains on *our* training split
   and validates on *our* validation split.  The test split is never included
   in ``imagesTr`` and is used only for inference.
3. Asserts that no test case appears in any fold.
4. Runs ``nnUNetv2_plan_and_preprocess``, ``nnUNetv2_train`` and
   ``nnUNetv2_predict``.
5. Evaluates the exported predictions and writes ``nnunet_official.csv``.

Usage
-----
    # one fold, native schedule (1000 epochs for 2D)
    python run_nnunet_official.py --datasets ACDC --folds 0

    # all datasets, one fold each, 250-epoch trainer for a faster comparison
    python run_nnunet_official.py --trainer nnUNetTrainer_250epochs

    # convert only, do not train (checks the format)
    python run_nnunet_official.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

# code-name -> (nnU-Net dataset id, output folder produced by prepare_all.py)
DATASETS = {
    "ACDC": (1, "acdc"),
    "BUSI": (2, "busi"),
    "Kvasir-SEG": (3, "kvasir_seg"),
    "LGG-MRI": (4, "lgg_mri"),
}


# --------------------------------------------------------------------------- #
# metrics — copied verbatim from the benchmark so the numbers are comparable
# --------------------------------------------------------------------------- #
def dice_iou(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-5):
    p = pred.astype(np.float64).ravel()
    t = gt.astype(np.float64).ravel()
    inter = float((p * t).sum())
    dice = (2 * inter + eps) / (p.sum() + t.sum() + eps)
    iou = (inter + eps) / (p.sum() + t.sum() - inter + eps)
    return dice, iou


def hd95_from_masks(pred: np.ndarray, gt: np.ndarray) -> float:
    p = pred.astype(bool)
    t = gt.astype(bool)
    if p.sum() == 0 or t.sum() == 0:
        return float("nan")
    dp = distance_transform_edt(~p)
    dt = distance_transform_edt(~t)
    return float(np.percentile(np.concatenate([dt[p], dp[t]]), 95))


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #
def write_dataset_json(folder: Path, n_train: int) -> None:
    spec = {
        "channel_names": {"0": "grayscale"},
        "labels": {"background": 0, "foreground": 1},
        "numTraining": n_train,
        "file_ending": ".png",
        "name": folder.name,
        "description": "UMAG-Net benchmark, binary foreground",
    }
    (folder / "dataset.json").write_text(json.dumps(spec, indent=2),
                                         encoding="utf-8")


def convert_dataset(name: str, src_root: Path, raw_root: Path,
                    infer_root: Path) -> dict:
    ds_id, sub = DATASETS[name]
    src = src_root / sub
    if not (src / "train" / "images").is_dir():
        raise SystemExit(f"prepared split not found: {src}")

    tag = f"Dataset{ds_id:03d}_{name.replace('-', '')}"
    dst = raw_root / tag
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "imagesTr").mkdir(parents=True)
    (dst / "labelsTr").mkdir(parents=True)

    split_map, missing = {}, []
    for split in ("train", "val", "test"):
        img_dir, msk_dir = src / split / "images", src / split / "masks"
        files = sorted(img_dir.glob("*.png"))
        cases = []
        for i, ip in enumerate(files):
            mp = msk_dir / ip.name
            if not mp.exists():
                missing.append(ip.name)
                continue
            # case ids must be globally unique across splits, otherwise a test
            # image can overwrite a training image in imagesTr.  Prefixing with
            # the split makes the leak assertion below meaningful.
            prefix = {"train": "tr", "val": "va", "test": "te"}[split]
            case = f"{prefix}{i:05d}"
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                missing.append(ip.name)
                continue
            mask = (mask > 127).astype(np.uint8)
            if split == "test":
                out_img = infer_root / name / "inputs" / f"{case}_0000.png"
                out_img.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ip, out_img)
                gt_dir = infer_root / name / "gt"
                gt_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(gt_dir / f"{case}.png"), mask * 255)
            else:
                shutil.copy2(ip, dst / "imagesTr" / f"{case}_0000.png")
                cv2.imwrite(str(dst / "labelsTr" / f"{case}.png"), mask)
            cases.append(case)
        split_map[split] = cases
        if missing:
            print(f"  [warn] {len(missing)} image(s) without a readable mask "
                  f"were skipped in {split}")

    write_dataset_json(dst, len(split_map["train"]) + len(split_map["val"]))

    # fold 0 = our train / val; the remaining folds are 4-fold CV over the same
    # pool so that no fold can ever see a test case.
    pool = split_map["train"] + split_map["val"]
    folds = [{"train": split_map["train"], "val": split_map["val"]}]
    if len(pool) >= 5:
        shuffled = list(pool)
        rng = np.random.default_rng(0)
        rng.shuffle(shuffled)
        chunks = np.array_split(np.array(shuffled, dtype=object), 5)
        for k in range(5):
            val = list(chunks[k])
            tr = [c for j, ch in enumerate(chunks) if j != k for c in ch]
            folds.append({"train": tr, "val": val})
    (dst / "splits_final.json").write_text(
        json.dumps([{"train": f["train"], "val": f["val"]} for f in folds],
                   indent=1), encoding="utf-8")

    leak = set(split_map["test"]) & {c for f in folds for c in f["train"] + f["val"]}
    assert not leak, f"test cases leaked into a training fold: {leak}"

    print(f"  [{name}] train={len(split_map['train'])} "
          f"val={len(split_map['val'])} test={len(split_map['test'])} "
          f"folds={len(folds)}  -> {tag}")
    return {"id": ds_id, "tag": tag, "counts": {k: len(v) for k, v in split_map.items()}}


# --------------------------------------------------------------------------- #
# nnU-Net CLI
# --------------------------------------------------------------------------- #
def run(cmd: list[str], env: dict, log_path: Path) -> None:
    print("   $ " + " ".join(cmd), flush=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                errors="replace", bufsize=1)
        for line in proc.stdout:
            log.write(line)
            if any(k in line for k in ("Epoch", "epoch", "error", "Error",
                                       "Traceback", "fold")):
                print("     " + line.rstrip()[:150], flush=True)
        proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}); see {log_path}")


def train_and_predict(name: str, info: dict, folds: list[int], trainer: str,
                      work: Path, env: dict) -> list[dict]:
    ds_id, tag = info["id"], info["tag"]
    results = work / "results"
    rows = []

    for fold in folds:
        ckpt = (results / f"{tag}" / "2d" / f"fold_{fold}"
                / "checkpoint_final.pth")
        if not ckpt.exists():
            run(["nnUNetv2_train", str(ds_id), "2d", str(fold), "-tr", trainer],
                env, work / "train.log")
        else:
            print(f"   [skip] fold {fold} already trained")

        pred_dir = work / "pred" / f"{name}_f{fold}"
        if pred_dir.exists():
            shutil.rmtree(pred_dir)
        run(["nnUNetv2_predict",
             "-i", str(work / "infer" / name / "inputs"),
             "-o", str(pred_dir),
             "-d", str(ds_id), "-c", "2d", "-f", str(fold),
             "-chk", "checkpoint_final.pth"],
            env, work / "predict.log")

        rows.append(evaluate(name, pred_dir, work / "infer" / name / "gt", fold))
    return rows


def evaluate(name: str, pred_dir: Path, gt_dir: Path, fold: int) -> dict:
    preds = sorted(pred_dir.glob("*.png"))
    if not preds:
        raise SystemExit(f"nnU-Net produced no predictions in {pred_dir}")

    rec = {"Dataset": name, "Model": "nnU-Net (official)", "fold": fold,
           "n_images": 0, "n_empty": 0,
           "dice": [], "iou": [], "hd95": [], "dice_fg": [], "iou_fg": [], "hd95_fg": []}
    for pp in preds:
        gp = gt_dir / pp.name
        if not gp.exists():
            continue
        pred = (cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE) > 127)
        gt = (cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE) > 127)
        d, j = dice_iou(pred, gt)
        h = hd95_from_masks(pred, gt)
        rec["dice"].append(d)
        rec["iou"].append(j)
        rec["hd95"].append(h)
        rec["n_images"] += 1
        if gt.sum() == 0:
            rec["n_empty"] += 1
        else:
            rec["dice_fg"].append(d)
            rec["iou_fg"].append(j)
            rec["hd95_fg"].append(h)

    def mean(key):
        v = [x for x in rec[key] if not (isinstance(x, float) and np.isnan(x))]
        return float(np.mean(v)) if v else float("nan")

    out = {"Dataset": name, "Model": "nnU-Net (official)", "fold": fold,
           "n_images": rec["n_images"], "n_empty": rec["n_empty"]}
    for k in ("dice", "iou", "hd95", "dice_fg", "iou_fg", "hd95_fg"):
        nd = 2 if k.startswith("hd95") else 4
        out[k] = round(mean(k), nd)
    print(f"   [{name} f{fold}] Dice={out['dice']:.4f}  Dice_fg={out['dice_fg']:.4f}  "
          f"HD95={out['hd95']:.2f}  empty={out['n_empty']}/{out['n_images']}", flush=True)
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", default=os.environ.get("UMAG_DATASET_ROOT",
                                                             "/kaggle/working/dataset"))
    ap.add_argument("--work", default="/kaggle/working/nnunet_official")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    choices=list(DATASETS) + ["all"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--trainer", default="nnUNetTrainer",
                    help="nnUNetTrainer (1000 ep), nnUNetTrainer_250epochs, "
                         "nnUNetTrainer_50epochs, ...")
    ap.add_argument("--dry-run", action="store_true",
                    help="convert and verify the splits, then stop")
    args = ap.parse_args()

    names = list(DATASETS) if "all" in args.datasets else args.datasets
    work = Path(args.work)
    raw = work / "nnUNet_raw"
    pre = work / "nnUNet_preprocessed"
    res = work / "nnUNet_results"
    for d in (raw, pre, res, work / "pred", work / "infer"):
        d.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update({"nnUNet_raw": str(raw), "nnUNet_preprocessed": str(pre),
                "nnUNet_results": str(res),
                "nnUNet_n_proc_DA": env.get("nnUNet_n_proc_DA", "4")})

    try:
        import nnunetv2  # noqa: F401
    except ImportError:
        if not args.dry_run:
            sys.exit("nnunetv2 is not installed.\n"
                     "  pip install nnunetv2\n"
                     "(use --dry-run to convert the data without it)")

    src_root = Path(args.dataset_root)
    print(f"source     : {src_root}")
    print(f"work       : {work}")
    print(f"trainer    : {args.trainer}")
    print(f"folds      : {args.folds}\n")

    infos = []
    for name in names:
        print(f"=== {name} ===")
        infos.append((name, convert_dataset(name, src_root, raw,
                                            work / "infer")))

    if args.dry_run:
        print("\ndry run complete; nothing was trained.")
        print("Inspect:", raw)
        return 0

    for name, info in infos:
        plan = pre / info["tag"] / f"{info['tag']}_2d.json"
        if not plan.exists():
            run(["nnUNetv2_plan_and_preprocess", "-d", str(info["id"]),
                 "-c", "2d", "--verify_dataset_integrity"],
                env, work / "plan.log")

    rows: list[dict] = []
    for name, info in infos:
        print(f"\n=== training {name} ===")
        rows += train_and_predict(name, info, args.folds, args.trainer, work, env)

    out_csv = work / "nnunet_official.csv"
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwritten: {out_csv}")

    print("\n" + "=" * 78)
    print(f"{'dataset':<12}{'fold':>5}{'Dice':>9}{'Dice_fg':>10}{'IoU':>9}{'HD95':>9}")
    print("=" * 78)
    for r in rows:
        print(f"{r['Dataset']:<12}{r['fold']:>5}{r['dice']:>9.4f}{r['dice_fg']:>10.4f}"
              f"{r['iou']:>9.4f}{r['hd95']:>9.2f}")
    print("=" * 78)
    print("\nReport these values as 'nnU-Net (official implementation, native "
          "recipe)' and state the trainer and number of folds in the caption.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
