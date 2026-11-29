#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_all.py — download, prepare and split all four UMAG-Net benchmarks
=========================================================================

One command from an empty runtime to four ready-to-train datasets:

    python prepare_all.py --out /content/dataset

What it does, per dataset
-------------------------
1. **Locate** an existing copy (Kaggle input mount, /content/raw, ./raw).
2. **Download** it only if no copy is found (Kaggle API or gdown), and unzip.
3. **Pair** images with masks and verify the layout.
4. **De-duplicate** by content hash (MD5 of the file bytes).
5. **Assert** the number of unique samples against the published release size.
6. **Split** 70/15/15 at the correct level (patient / subject / stratified image).
7. **Write** the dataset plus a manifest that records split, subject and hash.

Nothing is silently skipped: if a dataset cannot be located, downloaded or does not
match its published size, that dataset is reported as failed and the others continue.
The exit code is non-zero if any dataset failed.

Typical runtimes
----------------
    # Kaggle notebook: datasets are usually already under /kaggle/input
    !python prepare_all.py --out /kaggle/working/dataset

    # Colab: needs Kaggle credentials for the three Kaggle datasets
    !python prepare_all.py --out /content/dataset --install-missing

    # offline: point at the raw folders yourself
    !python prepare_all.py --out /content/dataset --no-download \
        --acdc-root /content/raw/acdc --busi-root /content/raw/busi \
        --kvasir-root /content/raw/kvasir --lgg-root /content/raw/kaggle_3m

    # check what would happen, write nothing
    !python prepare_all.py --out /content/dataset --dry-run

Output
------
    <out>/acdc/{train,val,test}/{images,masks}
    <out>/busi/{train,val,test}/{images,masks} + <split>_labels.csv
    <out>/kvasir_seg/...
    <out>/lgg_mri/...
    <out>/<dataset>/manifest.json      per-sample audit trail
    <out>/dataset_report.json          summary of the whole run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prepare_datasets_v3 as core  # noqa: E402

# Local Kaggle credentials, if the user keeps them in kaggle_auth.py.
# That file is excluded from the public archive; see its header.
try:
    import kaggle_auth  # noqa: F401  (importing it sets the env vars)
except ImportError:
    pass

# --------------------------------------------------------------------------- #
# Dataset registry
# --------------------------------------------------------------------------- #
DATASETS = {
    "ACDC": {
        "kaggle": None,
        # Google Drive id used by the original pipeline (ACDC .h5 slices).
        "gdown_id": "1F3JzBSIURtFJkfcExBcT6Hu7Ar5_f8uv",
        "subdirs": ["ACDC", "acdc", "ACDC_training_slices", "."],
        "kind": "acdc",
        "expected": core.CANONICAL["ACDC"],
    },
    "BUSI": {
        "kaggle": "aryashah2k/breast-ultrasound-images-dataset",
        "gdown_id": None,
        "subdirs": ["Dataset_BUSI_with_GT", "BUSI", "busi", "."],
        "kind": "busi",
        "classes": ["normal", "benign", "malignant"],
        "expected": core.CANONICAL["BUSI"],
    },
    "Kvasir-SEG": {
        "kaggle": "debeshjha1/kvasirseg",
        "gdown_id": None,
        "subdirs": ["Kvasir-SEG", "Kvasir_SEG", "kvasir-seg", "kvasir_seg", "."],
        "kind": "flat",
        "expected": core.CANONICAL["Kvasir-SEG"],
    },
    "LGG-MRI": {
        "kaggle": "mateuszbuda/lgg-mri-segmentation",
        "gdown_id": None,
        "subdirs": ["kaggle_3m", "LGG MRI Segmentation", "lgg-mri-segmentation", "."],
        "kind": "flat",
        "group_re": r"^(TCGA_[A-Z]{2}_\d+)",
        "expected": core.CANONICAL["LGG-MRI"],
    },
}

OUT_NAME = {"ACDC": "acdc", "BUSI": "busi",
            "Kvasir-SEG": "kvasir_seg", "LGG-MRI": "lgg_mri"}

SEARCH_BASES = ["/kaggle/input", "/content/raw", "./raw", "./data"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def log(msg: str = "") -> None:
    print(msg, flush=True)


def have_module(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


def ensure(pkg: str, install: bool) -> bool:
    if have_module(pkg):
        return True
    if not install:
        return False
    log(f"  [install] {pkg}")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", pkg],
        check=False,
    )
    return result.returncode == 0 and have_module(pkg)


def find_cli(executable: str) -> str | None:
    """Find a pip-installed console script, including the active Python scripts dir."""
    found = shutil.which(executable)
    if found:
        return found

    # In notebook environments, pip's scripts directory is not always on PATH.
    try:
        import sysconfig
        candidate = Path(sysconfig.get_path("scripts")) / executable
        if candidate.is_file():
            return str(candidate)
    except (KeyError, TypeError):
        pass

    # Common Kaggle/Colab locations; harmless if they do not exist.
    for candidate in (Path("/usr/local/bin") / executable,
                      Path.home() / ".local" / "bin" / executable):
        if candidate.is_file():
            return str(candidate)
    return None


def ensure_kaggle_cli(install: bool) -> str | None:
    """Ensure the Kaggle CLI command exists; the package has no reliable -m entrypoint."""
    cli = find_cli("kaggle")
    if cli:
        return cli
    if not install:
        return None

    log("  [install] upgrading Kaggle CLI")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "kaggle"],
        check=False,
    )
    if result.returncode != 0:
        log("  [error] pip could not install/upgrade the kaggle package")
        return None
    return find_cli("kaggle")


def kaggle_credentials_present() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract a zip, refusing entries that escape the destination."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest)):
                raise RuntimeError(f"unsafe zip entry: {member.filename}")
        zf.extractall(dest)


def unzip_all(folder: Path, keep_zip: bool = True) -> int:
    n = 0
    for zp in sorted(folder.glob("*.zip")):
        log(f"  [unzip] {zp.name}")
        safe_extract(zp, folder)
        n += 1
        if not keep_zip:
            zp.unlink()
    return n


def as_dataset_root(kind: str, p: Path) -> Path | None:
    """Return the folder that *directly* contains the dataset, or None.

    A Kaggle archive almost always unpacks into a wrapper folder, so both the
    candidate and its immediate children are considered.
    """
    if not p.is_dir():
        return None

    def flat_ok(q: Path) -> bool:
        imgs = masks = 0
        for f in q.rglob("*"):
            if f.suffix.lower() in core.IMAGE_EXTS and f.is_file():
                if core.is_mask(f):
                    masks += 1
                else:
                    imgs += 1
                if imgs > 4 and masks > 4:
                    return True
        return imgs > 4 and masks > 4

    if kind == "acdc":
        if any(p.rglob("*.h5")):
            return p
        for d in p.iterdir():
            if d.is_dir() and any(d.rglob("*.h5")):
                return d
        return None

    if kind == "busi":
        classes = DATASETS["BUSI"]["classes"]
        if any((p / c).is_dir() for c in classes):
            return p
        for d in p.iterdir():
            if d.is_dir() and any((d / c).is_dir() for c in classes):
                return d
        return None

    if flat_ok(p):
        return p
    for d in p.iterdir():
        if d.is_dir() and flat_ok(d):
            return d
    return None


def find_root(name: str, cfg: dict, extra: str | None) -> Path | None:
    """Look for an already-present copy before trying to download."""
    kind = cfg["kind"]
    seeds: list[Path] = []
    if extra:
        seeds.append(Path(extra))
    for base in SEARCH_BASES:
        b = Path(base)
        seeds += [b / name, b / OUT_NAME[name], b]

    seen: set[str] = set()
    for s in seeds:
        try:
            key = str(s.resolve())
        except OSError:
            key = str(s)
        if key in seen:
            continue
        seen.add(key)
        root = as_dataset_root(kind, s)
        if root is not None:
            return root
    return None


def download(name: str, cfg: dict, raw_root: Path, install: bool) -> Path | None:
    target = raw_root / OUT_NAME[name]
    target.mkdir(parents=True, exist_ok=True)

    if cfg["kaggle"]:
        kaggle_exe = ensure_kaggle_cli(install)
        if not kaggle_exe:
            log("  [error] Kaggle CLI executable not found. "
                "Run with --install-missing or install kaggle in this Python environment.")
            return None
        if not kaggle_credentials_present():
            log("  [error] no Kaggle credentials found "
                "(set KAGGLE_USERNAME/KAGGLE_KEY or place kaggle.json in ~/.kaggle)")
            return None
        log(f"  [download] kaggle dataset {cfg['kaggle']}")
        cmd = [kaggle_exe, "datasets", "download",
               "-d", cfg["kaggle"], "-p", str(target)]
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            log(f"  [error] Kaggle CLI exited with status {result.returncode}")
            return None

    elif cfg["gdown_id"]:
        if not ensure("gdown", install):
            log("  [error] the 'gdown' package is required for this download")
            return None
        log(f"  [download] gdrive id {cfg['gdown_id']}")
        # the id may point either to a folder or to a single archive
        subprocess.run([sys.executable, "-m", "gdown", "--folder",
                        cfg["gdown_id"], "-O", str(target)], check=False)
        if not any(target.iterdir()):
            subprocess.run([sys.executable, "-m", "gdown",
                            cfg["gdown_id"], "-O",
                            str(target / "acdc_download")], check=False)

    if not any(target.iterdir()):
        log("  [error] download produced no files")
        return None

    unzip_all(target)
    return target


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/content/dataset", help="output root")
    ap.add_argument("--raw-root", default=None,
                    help="where downloads are stored (default: <out>/_raw)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    choices=list(DATASETS) + ["all"])
    ap.add_argument("--acdc-root"), ap.add_argument("--busi-root")
    ap.add_argument("--kvasir-root"), ap.add_argument("--lgg-root")
    ap.add_argument("--no-download", action="store_true",
                    help="only use data already on disk")
    ap.add_argument("--install-missing", action="store_true",
                    help="pip install kaggle/gdown/h5py when missing")
    ap.add_argument("--force", action="store_true",
                    help="rebuild even if a prepared dataset already exists")
    ap.add_argument("--allow-count-mismatch", action="store_true",
                    help="do not abort when the unique count differs from the "
                         "published release size (use for subsets only)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be done, write nothing")
    ap.add_argument("--seed", type=int, default=core.SEED)
    args = ap.parse_args()

    names = list(DATASETS) if "all" in args.datasets else args.datasets
    out_root = Path(args.out)
    raw_root = Path(args.raw_root) if args.raw_root else out_root / "_raw"
    explicit = {
        "ACDC": args.acdc_root,
        "BUSI": args.busi_root,
        "Kvasir-SEG": args.kvasir_root,
        "LGG-MRI": args.lgg_root,
    }

    out_root.mkdir(parents=True, exist_ok=True)
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "out_root": str(out_root), "seed": args.seed,
              "datasets": {}}
    failed: list[str] = []

    for name in names:
        cfg = DATASETS[name]
        log("")
        log("=" * 74)
        log(f"{name}  (published size: {cfg['expected']} samples)")
        log("=" * 74)

        dest = out_root / OUT_NAME[name]
        if dest.joinpath("manifest.json").exists() and not args.force:
            log(f"  [skip] already prepared at {dest} (use --force to rebuild)")
            try:
                m = json.loads(dest.joinpath("manifest.json").read_text(encoding="utf-8"))
                report["datasets"][name] = {"status": "existing",
                                            "counts": m.get("counts"),
                                            "out": str(dest)}
            except json.JSONDecodeError:
                report["datasets"][name] = {"status": "existing", "out": str(dest)}
            continue

        root = find_root(name, cfg, explicit.get(name))
        if root is None and not args.no_download:
            log("  [locate] no local copy found")
            root = download(name, cfg, raw_root, args.install_missing)
            if root is not None:
                # the download may have unpacked into a nested folder
                root = find_root(name, cfg, str(root)) or root
        if root is None:
            log("  [FAILED] dataset not available "
                "(use --no-download with --*-root to point at a local copy)")
            failed.append(name)
            report["datasets"][name] = {"status": "missing"}
            continue

        log(f"  [locate] raw data: {root}")
        if args.dry_run:
            n_img = n_mask = 0
            for p in root.rglob("*"):
                if p.suffix.lower() in core.IMAGE_EXTS and p.is_file():
                    if core.is_mask(p):
                        n_mask += 1
                    else:
                        n_img += 1
            log(f"  [dry-run] found {n_img} image(s) and {n_mask} mask(s)")
            report["datasets"][name] = {"status": "dry-run",
                                        "raw_images": n_img, "raw_masks": n_mask}
            continue

        if cfg["kind"] == "acdc" and not ensure("h5py", args.install_missing):
            log("  [FAILED] h5py is required for ACDC")
            failed.append(name)
            report["datasets"][name] = {"status": "missing-dependency"}
            continue

        t0 = time.time()
        try:
            manifest = core.prepare(
                name, root, out_root,
                strict=not args.allow_count_mismatch,
                report_only=False, seed=args.seed)
        except SystemExit as exc:            # count assertion tripped
            log(f"  [FAILED] {exc}")
            failed.append(name)
            report["datasets"][name] = {"status": "count-mismatch",
                                        "detail": str(exc)}
            continue

        report["datasets"][name] = {
            "status": "ok",
            "out": str(dest),
            "seconds": round(time.time() - t0, 1),
            "counts": manifest.get("counts"),
            "unique_pairs": manifest.get("unique_pairs"),
            "duplicates_removed": manifest.get("duplicates_removed"),
            "n_groups": manifest.get("n_groups"),
        }

    report["failed"] = failed
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if not args.dry_run:
        rp = out_root / "dataset_report.json"
        rp.write_text(json.dumps(report, indent=1), encoding="utf-8")

    log("")
    log("=" * 74)
    log("SUMMARY")
    log("=" * 74)
    for name in names:
        rec = report["datasets"].get(name, {})
        if rec.get("status") in ("ok", "existing"):
            c = rec.get("counts") or {}
            total = sum(c.values()) if c else "?"
            dup = rec.get("duplicates_removed")
            log(f"  {name:<12} OK    {c}  total={total}"
                + (f"  duplicates removed={dup}" if dup is not None else ""))
        else:
            log(f"  {name:<12} {rec.get('status', 'unknown').upper()}")
    if failed:
        log("")
        log(f"  {len(failed)} dataset(s) failed: {', '.join(failed)}")
    log("")
    log(f"  report: {out_root / 'dataset_report.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
