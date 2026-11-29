#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UMAG-Net v3 — hardened dataset preparation
==========================================

Rewritten for the Scientific Reports major revision.

Why this script exists
----------------------
The v2 pipeline used a recursive ``rglob`` over the raw dataset root and paired
images to masks by filename stem.  When the raw folder contained a nested copy
of the dataset (a very common outcome of Kaggle/GDrive extraction), every image
was discovered twice and the split sizes silently doubled:

    Kvasir-SEG : 1000 unique images -> 2000 pairs -> 1400/300/300   (WRONG)
    LGG-MRI    : 3929 unique images -> 7858 pairs -> 5500/1178/1180 (WRONG)

Because the doubling happened *before* the split, identical images appeared in
both the training and the test set.  This script fixes the root cause:

  1. content-hash de-duplication (md5 of the file bytes, not the filename)
  2. hard assertions against the published dataset sizes
  3. group-aware (patient / subject) splitting, so slices from one subject can
     never straddle train/val/test
  4. a machine-checkable manifest.json that documents every split

Output contract is unchanged, so the existing training scripts keep working:

    <OUT>/<dataset>/<split>/images/<split>_00000.png
    <OUT>/<dataset>/<split>/masks/<split>_00000.png
    <OUT>/<dataset>/<split>/<split>_labels.csv     (BUSI only: image,class)
    <OUT>/<dataset>/manifest.json

Usage
-----
    python prepare_datasets_v3.py --dataset Kvasir-SEG \
        --root /content/raw/kvasir-seg --out /content/dataset

    python prepare_datasets_v3.py --dataset all \
        --acdc-root /content/raw/acdc --busi-root /content/raw/busi \
        --kvasir-root /content/raw/kvasir --lgg-root /content/raw/kaggle_3m \
        --out /content/dataset

    # inspect without writing anything
    python prepare_datasets_v3.py --dataset LGG-MRI --root ... --report-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Global protocol — must match the values reported in the manuscript
# --------------------------------------------------------------------------- #
IMG_SIZE = 256
SPLIT = (0.70, 0.15, 0.15)
SEED = 42

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_SUFFIXES = ("_mask", "_segmentation", "_gt", "_label", "-mask")

# Published sizes of the canonical public releases.  A mismatch means the raw
# folder is duplicated, incomplete, or the wrong release — never ignore it.
CANONICAL = {
    "ACDC": 1902,       # 100 training patients, ED + ES slices
    "BUSI": 780,        # 437 benign / 210 malignant / 133 normal
    "Kvasir-SEG": 1000,  # official Kvasir-SEG release
    "LGG-MRI": 3929,    # Buda et al. LGG segmentation (kaggle_3m)
}


@dataclass
class Item:
    image: object            # Path, or np.ndarray for h5 input
    mask: object             # Path, or np.ndarray for h5 input
    group: str               # patient / subject id used for splitting
    label: str = "unknown"   # real clinical class, BUSI only
    src: str = ""            # original path, for the manifest
    md5: str = ""            # content hash of the image


# --------------------------------------------------------------------------- #
# Hashing / de-duplication
# --------------------------------------------------------------------------- #
def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_array(arr: np.ndarray) -> str:
    h = hashlib.md5()
    h.update(np.ascontiguousarray(arr).tobytes())
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    return h.hexdigest()


def _content_hash(value: object) -> str:
    """Hash a path or in-memory array without conflating distinct masks."""
    if isinstance(value, np.ndarray):
        return md5_array(value)
    return md5_file(Path(value))


def dedupe(items: list[Item], name: str) -> tuple[list[Item], int]:
    """Remove only exact duplicate image-mask pairs, not images alone."""
    seen: dict[str, str] = {}
    unique: list[Item] = []
    removed = 0
    for it in items:
        image_hash = _content_hash(it.image)
        mask_hash = _content_hash(it.mask)
        digest = hashlib.md5(f"{image_hash}:{mask_hash}".encode()).hexdigest()
        it.md5 = digest
        if digest in seen:
            removed += 1
            continue
        seen[digest] = it.src
        unique.append(it)
    if removed:
        print(f"  [dedupe] {name}: removed {removed} exact duplicate pair(s) "
              f"({len(items)} -> {len(unique)})")
    return unique, removed


# --------------------------------------------------------------------------- #
# Pairing helpers
# --------------------------------------------------------------------------- #
MASK_DIR_HINTS = ("mask", "masks", "gt", "ground_truth", "annotations")


def is_mask(path: Path) -> bool:
    # 1) the file lives in a dedicated mask folder
    if any(part.lower() in MASK_DIR_HINTS for part in path.parts[:-1]):
        return True
    # 2) the filename itself denounces a mask
    if "mask" in path.stem.lower():
        return True
    return any(path.stem.lower().endswith(s) for s in MASK_SUFFIXES)


def norm_key(stem: str) -> str:
    key = stem.lower()
    for suffix in MASK_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)]
    if key.endswith("_segmentation"):
        return key[: -len("_segmentation")]
    return key


def pair_flat(root: Path, label: str = "unknown",
              group_re: str | None = None) -> list[Item]:
    """Pair images and masks. For Kvasir's release layout, use only the
    canonical images/ and masks/ folders; bbox/ and annotated_images/ are
    auxiliary assets and must not be counted as independent samples.
    """
    canonical_images = root / "images"
    canonical_masks = root / "masks"
    if not (canonical_images.is_dir() and canonical_masks.is_dir()):
        # Kaggle's Kvasir archive commonly has wrapper folders such as
        # Kvasir-SEG/Kvasir-SEG/images and the matching masks directory.
        candidates = [d for d in root.rglob("images")
                      if d.is_dir() and (d.parent / "masks").is_dir()]
        if candidates:
            canonical_images = sorted(candidates, key=lambda d: len(d.parts))[0]
            canonical_masks = canonical_images.parent / "masks"
    if canonical_images.is_dir() and canonical_masks.is_dir():
        mask_by_key = {p.stem: p for p in sorted(canonical_masks.iterdir())
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
        items = []
        unmatched = 0
        for img in sorted(canonical_images.iterdir()):
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                continue
            mask = mask_by_key.get(img.stem)
            if mask is None:
                unmatched += 1
                continue
            items.append(Item(image=img, mask=mask,
                              group=group_of(img, group_re), label=label,
                              src=str(img)))
        if unmatched:
            print(f"  [pair] {root.name}: {unmatched} image(s) without a mask were skipped")
        print(f"  [pair] {root.name}: canonical images/masks folders -> {len(items)} pairs")
        return items

    images, masks = [], []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS or not p.is_file():
            continue
        (masks if is_mask(p) else images).append(p)

    mask_by_key: dict[str, Path] = {}
    for m in masks:
        mask_by_key.setdefault(norm_key(m.stem), m)

    items, unmatched = [], 0
    for img in images:
        mask = mask_by_key.get(norm_key(img.stem))
        if mask is None:
            unmatched += 1
            continue
        items.append(Item(image=img, mask=mask,
                          group=group_of(img, group_re), label=label,
                          src=str(img)))
    if unmatched:
        print(f"  [pair] {root.name}: {unmatched} image(s) without a mask "
              f"were skipped")
    return items


def group_of(path: Path, pattern: str | None) -> str:
    if not pattern:
        return path.stem
    m = re.search(pattern, path.name, flags=re.IGNORECASE)
    if m:
        return m.group(1) if m.groups() else m.group(0)
    # fall back to everything left of the last underscore (e.g. patient001_frame01)
    return path.stem.rsplit("_", 1)[0]


def pair_busi(root: Path, classes: list[str]) -> list[Item]:
    """BUSI stores an image and one or more ``<stem>_mask*.png`` files in the
    same class folder. Images with several lesions have several masks, which
    are merged into a single foreground mask."""
    import numpy as np

    items = []
    for cls in classes:
        cls_dir = root / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"BUSI class folder not found: {cls_dir}")
        for img in sorted(cls_dir.glob("*.png")):
            if is_mask(img):
                continue
            stem = img.stem
            mask_files = sorted(cls_dir.glob(f"{stem}_mask*.png"))
            if not mask_files:
                continue
            if len(mask_files) == 1:
                mask = mask_files[0]
            else:
                merged = None
                for mf in mask_files:
                    arr = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
                    if arr is None:
                        continue
                    merged = arr if merged is None else np.maximum(merged, arr)
                if merged is None:
                    continue
                mask = merged          # in-memory array
            items.append(Item(image=img, mask=mask, group=stem,
                              label=cls, src=str(img)))
    return items


def pair_acdc(root: Path) -> list[Item]:
    """ACDC .h5 slices -> in-memory arrays. One binary foreground mask."""
    try:
        import h5py
    except ImportError:
        sys.exit("h5py is required for ACDC:  pip install h5py")

    slices = root / "data" / "slices"
    if not slices.exists():
        found = list(root.rglob("slices"))
        if not found:
            sys.exit(f"Could not locate an ACDC 'slices' folder under {root}")
        slices = found[0]

    files = sorted(slices.glob("*.h5"))
    if not files:
        sys.exit(f"No .h5 files in {slices}")

    items = []
    for f in files:
        with h5py.File(f, "r") as hf:
            if "image" not in hf or "label" not in hf:
                continue
            img = np.asarray(hf["image"][:], dtype=np.float32)
            mask = np.asarray(hf["label"][:])
        lo, hi = float(img.min()), float(img.max())
        img = ((img - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
        mask = (mask > 0).astype(np.uint8) * 255
        items.append(Item(image=img, mask=mask,
                          group=group_of(f, r"patient[_-]?(\d+)"),
                          src=str(f), md5=md5_array(np.asarray(img))))
    return items


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_by_group(items: list[Item], ratios=SPLIT, seed: int = SEED
                   ) -> dict[str, list[Item]]:
    """Split whole groups (patients/subjects), never individual items."""
    by_group: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_group[it.group].append(it)

    if len(by_group) < 3:
        example = "\n    ".join(sorted({str(getattr(it.image, 'name', it.image))
                                        for it in items})[:5])
        raise SystemExit(
            f"Group-aware splitting needs at least 3 distinct groups, but only "
            f"found {len(by_group)}.\nThe group pattern did not match the item "
            f"names. Example items:\n    {example}\n"
            f"Fix the --group-regex for this dataset before splitting: falling "
            f"back to slice-level splitting would leak the same patient across "
            f"train and test.\n")

    keys = sorted(by_group)
    random.Random(seed).shuffle(keys)

    n = len(keys)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    # guarantee every split is non-empty
    n_train = max(1, min(n_train, n - 2))
    n_val = max(1, min(n_val, n - n_train - 1))

    train_k = keys[:n_train]
    val_k = keys[n_train:n_train + n_val]
    test_k = keys[n_train + n_val:]

    splits = {
        "train": [it for k in train_k for it in by_group[k]],
        "val": [it for k in val_k for it in by_group[k]],
        "test": [it for k in test_k for it in by_group[k]],
    }
    leak = (set(train_k) & set(val_k)) | (set(train_k) & set(test_k)) | \
           (set(val_k) & set(test_k))
    assert not leak, f"group leakage detected: {leak}"
    return splits


def split_stratified(items: list[Item], ratios=SPLIT, seed: int = SEED
                     ) -> dict[str, list[Item]]:
    """Per-item stratified split, used when a real class label exists (BUSI).

    Implemented without scikit-learn so the pipeline has no extra dependency:
    items are allocated per class in the 70/15/15 ratio, which keeps the
    normal/benign/malignant proportions stable across the three splits.
    """
    rng = random.Random(seed)
    by_label: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_label[it.label].append(it)

    splits: dict[str, list[Item]] = {"train": [], "val": [], "test": []}
    for label in sorted(by_label):
        group = by_label[label][:]
        rng.shuffle(group)
        n = len(group)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_val = max(1, min(n_val, n - n_train - 1))
        splits["train"] += group[:n_train]
        splits["val"] += group[n_train:n_train + n_val]
        splits["test"] += group[n_train + n_val:]

    for split in splits:
        rng.shuffle(splits[split])
    return splits


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def load_pair(it: Item) -> tuple[np.ndarray | None, np.ndarray | None]:
    # the image and the mask are resolved independently, because a pair may mix
    # a file on disk with an in-memory array (merged BUSI masks, ACDC slices)
    img = it.image if isinstance(it.image, np.ndarray) else \
        cv2.imread(str(it.image), cv2.IMREAD_GRAYSCALE)
    mask = it.mask if isinstance(it.mask, np.ndarray) else \
        cv2.imread(str(it.mask), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        return None, None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE),
                      interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.uint8) * 255
    return img, mask


def write_dataset(splits: dict[str, list[Item]], out: Path, name: str,
                  meta: dict) -> None:
    if out.exists():
        shutil.rmtree(out)

    entries, counts, groups, empty_masks = [], {}, {}, {}
    for split, items in splits.items():
        img_dir = out / split / "images"
        mask_dir = out / split / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        rows, kept, empty = [], 0, 0
        for it in items:
            img, mask = load_pair(it)
            if img is None:
                print(f"  [warn] unreadable pair skipped: {it.src}")
                continue
            fname = f"{split}_{kept:05d}.png"
            cv2.imwrite(str(img_dir / fname), img)
            cv2.imwrite(str(mask_dir / fname), mask)
            if int((mask > 127).sum()) == 0:
                empty += 1
            rows.append({"image": fname, "class": it.label})
            entries.append({"split": split, "image": fname, "group": it.group,
                            "md5": it.md5, "source": it.src,
                            "empty_mask": int(int((mask > 127).sum()) == 0)})
            kept += 1

        counts[split] = kept
        empty_masks[split] = empty
        groups[split] = sorted({it.group for it in items})

        if name == "BUSI":
            import pandas as pd
            pd.DataFrame(rows).to_csv(out / split / f"{split}_labels.csv",
                                      index=False)

    manifest = {**meta, "dataset": name, "counts": counts,
                "empty_masks": empty_masks,
                "empty_mask_fraction": {
                    k: round(empty_masks[k] / counts[k], 4) if counts[k] else 0.0
                    for k in counts},
                "n_groups": {k: len(v) for k, v in groups.items()},
                "groups": groups, "entries": entries}
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8")

    print(f"  [ok] {name}: " + ", ".join(f"{k}={v}" for k, v in counts.items())
          + f"  (total {sum(counts.values())})"
          + f"  empty masks={sum(empty_masks.values())}")
    return manifest


# --------------------------------------------------------------------------- #
# Dataset registry
# --------------------------------------------------------------------------- #
SPECS = {
    "ACDC": dict(kind="acdc", mode="gray", group_re=r"patient[_-]?(\d+)"),
    "BUSI": dict(kind="busi", mode="gray", classes=["normal", "benign",
                                                    "malignant"]),
    "Kvasir-SEG": dict(kind="flat", mode="gray", group_re=None),
    "LGG-MRI": dict(kind="flat", mode="gray",
                    group_re=r"^(TCGA_[A-Z]{2}_\d+)"),
}


def prepare(name: str, root: Path, out_root: Path, strict: bool = True,
            report_only: bool = False, seed: int = SEED) -> dict:
    spec = SPECS[name]
    print(f"\n=== {name} ===  root={root}")

    if spec["kind"] == "acdc":
        items = pair_acdc(root)
    elif spec["kind"] == "busi":
        items = pair_busi(root, spec["classes"])
    else:
        items = pair_flat(root, group_re=spec.get("group_re"))

    found = len(items)
    items, removed = dedupe(items, name)

    expected = CANONICAL[name]
    status = "ok" if len(items) == expected else "MISMATCH"
    print(f"  [count] unique={len(items)}  expected={expected}  -> {status}")
    if strict and len(items) != expected:
        raise SystemExit(
            f"\nRefusing to continue: {name} has {len(items)} unique samples "
            f"but the canonical release has {expected}.\n"
            f"Check the raw folder for missing or extra copies, or pass "
            f"--allow-count-mismatch if you intentionally use a subset.\n")

    if report_only:
        groups = {it.group for it in items}
        print(f"  [report] {len(groups)} unique group(s)")
        return {"dataset": name, "unique": len(items),
                "duplicates_removed": removed, "groups": len(groups)}

    splits = (split_stratified(items, seed=seed) if name == "BUSI"
              else split_by_group(items, seed=seed))

    meta = {"seed": seed, "img_size": IMG_SIZE, "split_ratio": list(SPLIT),
            "canonical_expected": expected, "unique_pairs": len(items),
            "duplicates_removed": removed, "label_scheme":
            "real clinical class" if name == "BUSI" else "none (segmentation only)"}
    return write_dataset(splits, out_root / name.lower().replace("-", "_"),
                         name, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True,
                    help="ACDC | BUSI | Kvasir-SEG | LGG-MRI | all")
    ap.add_argument("--root", help="raw root for a single dataset")
    ap.add_argument("--acdc-root"), ap.add_argument("--busi-root")
    ap.add_argument("--kvasir-root"), ap.add_argument("--lgg-root")
    ap.add_argument("--out", default="/content/dataset")
    ap.add_argument("--allow-count-mismatch", action="store_true",
                    help="do not abort when the unique count differs from the "
                         "canonical release size")
    ap.add_argument("--report-only", action="store_true",
                    help="count and de-duplicate, but write nothing")
    args = ap.parse_args()

    out_root = Path(args.out)
    roots = {
        "ACDC": args.acdc_root or (args.root if args.dataset == "ACDC" else None),
        "BUSI": args.busi_root or (args.root if args.dataset == "BUSI" else None),
        "Kvasir-SEG": args.kvasir_root or (args.root if args.dataset == "Kvasir-SEG" else None),
        "LGG-MRI": args.lgg_root or (args.root if args.dataset == "LGG-MRI" else None),
    }

    names = list(SPECS) if args.dataset.lower() == "all" else [args.dataset]
    for name in names:
        if name not in SPECS:
            sys.exit(f"Unknown dataset '{name}'. Choose from {list(SPECS)}")
        if not roots.get(name):
            sys.exit(f"No raw root given for {name} (use --{name.split('-')[0].lower()}-root)")
        prepare(name, Path(roots[name]), out_root,
                strict=not args.allow_count_mismatch,
                report_only=args.report_only)


if __name__ == "__main__":
    main()
