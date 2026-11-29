#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clinical_acdc_patient.py — patient-level diagnosis on ACDC with REAL labels
==========================================================================

ACDC ships a clinical diagnosis for every training patient in ``Info.cfg``:

    NOR  normal
    MINF myocardial infarction
    DCM  dilated cardiomyopathy
    HCM  hypertrophic cardiomyopathy
    RV   abnormal right ventricle

20 patients per class, 100 in total.  This script turns the frozen segmentation
backbone into a patient-level classifier for that label, using the split that
the benchmark already produced, so the classification task and the segmentation
task share exactly the same patients.

What it does
------------
1. reads ``<dataset>/acdc/manifest.json`` to recover, for every prepared slice,
   its split and its patient id (the prepared filenames are anonymised, the
   manifest is not);
2. asserts that no patient appears in more than one split;
3. for every seed checkpoint of UMAG-Net, extracts the bottleneck features of
   each slice, mean+std pools them into one vector per patient;
4. fits a one-vs-rest logistic regression on the training patients and reports
   macro-AUC, balanced accuracy and per-class recall on the test patients, with
   a patient-level bootstrap confidence interval;
5. repeats the same probe with 5-fold patient-level cross-validation over all
   100 patients, which is far more stable than a 15-patient test set, and also
   reports the binary NOR-versus-pathological task.

Usage
-----
    python clinical_acdc_patient.py \
        --dataset /kaggle/working/dataset/acdc \
        --labels acdc_diagnosis_labels.csv \
        --ckpts /kaggle/working/umag_v3/ckpts \
        --bench ./umag_segmentation_benchmark.py \
        --out ./acdc_patient
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["DCM", "HCM", "MINF", "NOR", "RV"]


# --------------------------------------------------------------------------- #
def load_bench(path: str):
    spec = importlib.util.spec_from_file_location("umag_bench", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["umag_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_labels(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as fh:
        return {r["patient"]: r["group"].strip().upper()
                for r in csv.DictReader(fh)}


def read_manifest(ds: Path) -> tuple[dict[str, list[tuple[str, str]]], dict[str, str]]:
    m = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    per_patient: dict[str, list[tuple[str, str]]] = {}
    split_of: dict[str, str] = {}
    for e in m["entries"]:
        pat = str(e["group"])
        if not pat.startswith("patient"):
            pat = f"patient{int(pat):03d}" if pat.isdigit() else pat
        per_patient.setdefault(pat, []).append((e["split"], e["image"]))
        prev = split_of.setdefault(pat, e["split"])
        if prev != e["split"]:
            raise SystemExit(f"LEAK: {pat} appears in both {prev} and {e['split']}")
    return per_patient, split_of


def load_backbone(bench, ckpt: Path):
    import torch
    sd = torch.load(ckpt, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    clean = {}
    for k, v in sd.items():
        k = k.replace("module.", "")
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        clean[k] = v
    bb = bench.UMAGBackbone(ic=1)
    missing, unexpected = bb.load_state_dict(clean, strict=False)
    if len(missing) > 3 or len(unexpected) > 3:
        print(f"  [warn] checkpoint mismatch: {len(missing)} missing, "
              f"{len(unexpected)} unexpected")
    bb.eval()
    return bb


def extract_features(bench, backbone, ds: Path, per_patient, device: str,
                     batch: int = 16):
    import torch
    feats: dict[str, np.ndarray] = {}
    for pat, items in per_patient.items():
        vecs = []
        for i in range(0, len(items), batch):
            imgs = []
            for split, fname in items[i:i + batch]:
                p = ds / split / "images" / fname
                im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if im is None:
                    raise SystemExit(f"unreadable slice: {p}")
                imgs.append(im.astype(np.float32) / 255.0)
            x = torch.from_numpy(np.stack(imgs)).unsqueeze(1).to(device)
            with torch.no_grad():
                out = backbone(x)
            f = out["fr"]
            f = f.mean(dim=(2, 3)).cpu().numpy()
            vecs.append(f)
        v = np.concatenate(vecs, 0)
        feats[pat] = np.concatenate([v.mean(0), v.std(0)])
    return feats


def macro_auc(y_true, proba, n_classes=5):
    from sklearn.metrics import roc_auc_score
    try:
        return roc_auc_score(np.eye(n_classes)[y_true], proba,
                             multi_class="ovr", average="macro")
    except ValueError:
        return float("nan")


def evaluate(y_true, proba):
    from sklearn.metrics import balanced_accuracy_score, recall_score
    pred = proba.argmax(1)
    return {
        "macro_auc": macro_auc(y_true, proba),
        "balanced_acc": balanced_accuracy_score(y_true, pred),
        "recall": recall_score(y_true, pred, labels=range(5),
                               average=None, zero_division=0).tolist(),
    }


def bootstrap_ci(y_true, proba, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(macro_auc(y_true[idx], proba[idx]))
    vals = [v for v in vals if v == v]
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fit_predict(X_tr, y_tr, X_te):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000, C=1.0,
                                           class_weight="balanced"))
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)


# --------------------------------------------------------------------------- #
def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="prepared acdc folder")
    ap.add_argument("--labels", required=True, help="acdc_diagnosis_labels.csv")
    ap.add_argument("--ckpts", required=True, help="folder with acdc_UMAG-Net_seed*_best.pth")
    ap.add_argument("--bench", required=True, help="umag_segmentation_benchmark.py")
    ap.add_argument("--out", default="./acdc_patient")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 999])
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bench = load_bench(args.bench)
    ds = Path(args.dataset)
    labels = load_labels(Path(args.labels))
    per_patient, split_of = read_manifest(ds)

    patients = sorted(p for p in per_patient if p in labels)
    skipped = sorted(set(per_patient) - set(labels))
    if skipped:
        print(f"[warn] {len(skipped)} patient(s) without a diagnosis label "
              f"were skipped: {skipped[:5]}")
    y = np.array([CLASSES.index(labels[p]) for p in patients])
    split = np.array([split_of[p] for p in patients])

    print(f"patients      : {len(patients)}")
    print(f"class balance : { {c: int((y == i).sum()) for i, c in enumerate(CLASSES)} }")
    print(f"split         : train={int((split=='train').sum())} "
          f"val={int((split=='val').sum())} test={int((split=='test').sum())}")

    rows = []
    for seed in args.seeds:
        ck = Path(args.ckpts) / f"acdc_UMAG-Net_seed{seed}_best.pth"
        if not ck.exists():
            print(f"[skip] missing checkpoint {ck.name}")
            continue
        print(f"\n=== seed {seed} ===")
        bb = load_backbone(bench, ck)
        feats = extract_features(bench, bb, ds, per_patient, device)
        X = np.stack([feats[p] for p in patients])

        tr = split == "train"
        te = split == "test"
        if te.sum() == 0:
            print("  no test patients in this split; skipping held-out evaluation")
        else:
            proba = fit_predict(X[tr], y[tr], X[te])
            m = evaluate(y[te], proba)
            lo, hi = bootstrap_ci(y[te], proba)
            print(f"  held-out  macroAUC={m['macro_auc']:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]  balAcc={m['balanced_acc']:.3f}")
            rows.append({"seed": seed, "task": "5-class held-out",
                         "n": int(te.sum()), "macro_auc": round(m["macro_auc"], 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "balanced_acc": round(m["balanced_acc"], 4),
                         "recall": [round(v, 3) for v in m["recall"]]})

        # 5-fold patient-level CV over all labelled patients
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        proba_cv = np.zeros((len(patients), 5))
        for k, (a, b) in enumerate(skf.split(X, y)):
            proba_cv[b] = fit_predict(X[a], y[a], X[b])
        m = evaluate(y, proba_cv)
        lo, hi = bootstrap_ci(y, proba_cv)
        print(f"  5-fold CV macroAUC={m['macro_auc']:.3f} [{lo:.3f}, {hi:.3f}]  "
              f"balAcc={m['balanced_acc']:.3f}")
        rows.append({"seed": seed, "task": "5-class 5-fold CV", "n": len(patients),
                     "macro_auc": round(m["macro_auc"], 4),
                     "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                     "balanced_acc": round(m["balanced_acc"], 4),
                     "recall": [round(v, 3) for v in m["recall"]]})

        # binary normal vs pathological
        y_bin = (y != CLASSES.index("NOR")).astype(int)
        proba_bin = np.zeros(len(patients))
        for k, (a, b) in enumerate(skf.split(X, y_bin)):
            proba_bin[b] = fit_predict(X[a], y_bin[a], X[b])[:, 1]
        from sklearn.metrics import roc_auc_score
        auc_bin = roc_auc_score(y_bin, proba_bin)
        print(f"  binary NOR-vs-rest AUC={auc_bin:.3f}")
        rows.append({"seed": seed, "task": "binary 5-fold CV", "n": len(patients),
                     "macro_auc": round(float(auc_bin), 4),
                     "ci_low": "", "ci_high": "", "balanced_acc": "", "recall": ""})

    if not rows:
        print("\nno results produced")
        return 1

    csv_path = out / "acdc_patient_classification.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {csv_path}")

    print("\n" + "=" * 78)
    for r in rows:
        print(f"seed {r['seed']:>4}  {r['task']:<20} n={r['n']:<4} "
              f"AUC={r['macro_auc']}  [{r['ci_low']}, {r['ci_high']}]  "
              f"balAcc={r['balanced_acc']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
