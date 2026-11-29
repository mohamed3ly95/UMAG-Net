#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E1 -- Reviewer 2.1: are the attention map and the confidence map redundant?

For every test image we extract three maps at their native bottleneck
resolution (32x32 for a 256x256 input):

    sp    MAUM spatial attention        (inside the module, before C)
    conf  MAUM confidence map           (what the fusion actually uses)
    gate  skip attention gate (ag3)     (the "attention gate" of Eq. 18)

and ask:

  * how collinear are sp and conf?           Pearson r, Spearman rho, normalised MI
  * does sp alone detect error as well as C? AUROC of 1-sp vs 1-conf
  * does the skip gate correlate with C?     Spearman rho(gate, conf)

A near-collinear pair (|r| > 0.9) supports "second attention gate"; a low
correlation together with a large AUROC gap supports "complementary signal".

Usage
    python exp1_attention_vs_confidence.py \
        --bench ./umag_segmentation_benchmark.py \
        --dataset-root /kaggle/working/dataset \
        --ckpt-dir /kaggle/working/umag_v3/ckpts \
        --out ./exp1 --seeds 42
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


def patch_maps(bb):
    """Expose MAUM's spatial attention and the ag3 gate without changing maths."""
    import torch
    import torch.nn.functional as F

    maum = bb.maum
    original = maum.forward

    def fwd(feat, *a, **k):
        conf, fr = original(feat, *a, **k)
        # recompute the spatial attention of the same forward pass
        B, C, H, W = feat.shape
        ch = torch.sigmoid(maum.ch_avg(feat) + maum.ch_max(feat)).view(B, C, 1, 1)
        fc = feat * ch
        sp_in = torch.cat([fc.mean(1, True), fc.amax(1, True)], 1)
        maum._sp = maum.spatial(sp_in)
        return conf, fr

    maum.forward = fwd

    ag = bb.ag3
    ag_original = ag.forward

    def ag_fwd(g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, x.shape[2:], mode="bilinear", align_corners=False)
        gate = ag.ps(F.relu(ag.Wg(g) + ag.Wx(x)))
        ag._gate = gate
        return x * gate

    ag.forward = ag_fwd
    return maum, ag


def nmi(a: np.ndarray, b: np.ndarray, bins: int = 24) -> float:
    from scipy.stats import entropy
    from sklearn.metrics import mutual_info_score

    edges = np.linspace(0.0, 1.0, bins + 1)
    ia = np.digitize(np.clip(a.ravel(), 0, 1), edges[1:-1])
    ib = np.digitize(np.clip(b.ravel(), 0, 1), edges[1:-1])
    mi = mutual_info_score(ia, ib)
    denom = 0.5 * (entropy(ia) + entropy(ib))
    return float(mi / denom) if denom > 1e-12 else 0.0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--dataset-root", default="/kaggle/working/dataset")
    ap.add_argument("--ckpt-dir", default="/kaggle/working/umag_v3/ckpts")
    ap.add_argument("--out", default="./exp1")
    ap.add_argument("--datasets", nargs="+",
                    default=["ACDC", "BUSI", "Kvasir-SEG", "Lgg-mri"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--model", default="UMAG-Net")
    ap.add_argument("--max-images", type=int, default=0, help="0 = every test image")
    ap.add_argument("--figure", action="store_true", help="save four example overlays")
    args = ap.parse_args()

    os.environ["UMAG_DATASET_ROOT"] = args.dataset_root
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    from scipy.stats import pearsonr, spearmanr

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

        for seed in args.seeds:
            ck = find_ckpt(Path(args.ckpt_dir), ds, args.model, seed)
            if ck is None:
                print(f"  [skip] seed {seed}: no checkpoint")
                continue
            bench.set_seed(seed)
            cls = bench.COMPARISON_MODELS[args.model][0]
            bb = cls(bench.DATASET_CFG[ds]["in_ch"]).to(bench.DEVICE)
            state = torch.load(ck, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            bb.load_state_dict(state, strict=False)
            maum, ag = patch_maps(bb)
            bb.eval()

            acc = {k: [] for k in ["r_ac", "rho_ac", "nmi_ac", "auroc_sp",
                                   "auroc_conf", "rho_sp_err", "rho_conf_err",
                                   "rho_gate_conf", "mean_sp", "mean_conf"]}
            saved = 0
            with torch.no_grad():
                for i in range(n):
                    img, mask = test_ds[i]
                    x = img.unsqueeze(0).to(bench.DEVICE)
                    y = mask.unsqueeze(0).to(bench.DEVICE)
                    o = bb(x)
                    size = o["conf"].shape[2:]
                    sp = maum._sp
                    gate = ag._gate
                    if gate.shape[2:] != size:
                        gate = F.interpolate(gate, size=size, mode="bilinear",
                                             align_corners=False)
                    if sp.shape[2:] != size:
                        sp = F.interpolate(sp, size=size, mode="bilinear",
                                           align_corners=False)

                    conf = o["conf"].squeeze().cpu().numpy()
                    sp = sp.squeeze().cpu().numpy()
                    gate = gate.squeeze().cpu().numpy()

                    seg = torch.sigmoid(o["seg"]).squeeze().cpu().numpy()
                    pred = (seg > 0.5).astype(np.uint8)
                    gt = (y.squeeze().cpu().numpy() > 0.5).astype(np.uint8)
                    wrong = (pred != gt).astype(np.uint8)

                    B = 8
                    h, w = wrong.shape
                    hb, wb = h // B, w // B
                    err_b = (wrong[:hb * B, :wb * B]
                             .reshape(hb, B, wb, B).mean(axis=(1, 3)) > 0.5)
                    if not (0 < err_b.sum() < err_b.size):
                        continue

                    # maps are already at the 32x32 grid of the error blocks
                    def blocks(m):
                        return (m[:hb * B, :wb * B]
                                .reshape(hb, B, wb, B).mean(axis=(1, 3)))

                    conf_b, sp_b, gate_b = blocks(conf), blocks(sp), blocks(gate)

                    acc["r_ac"].append(float(pearsonr(sp_b.ravel(), conf_b.ravel())[0]))
                    acc["rho_ac"].append(float(spearmanr(sp_b.ravel(), conf_b.ravel())[0]))
                    acc["nmi_ac"].append(nmi(sp_b, conf_b))
                    acc["auroc_sp"].append(float(roc_auc_score(err_b.ravel(),
                                                               (1 - sp_b).ravel())))
                    acc["auroc_conf"].append(float(roc_auc_score(err_b.ravel(),
                                                                 (1 - conf_b).ravel())))
                    acc["rho_sp_err"].append(float(spearmanr(sp_b.ravel(),
                                                             1 - err_b.ravel())[0]))
                    acc["rho_conf_err"].append(float(spearmanr(conf_b.ravel(),
                                                               1 - err_b.ravel())[0]))
                    acc["rho_gate_conf"].append(float(spearmanr(gate_b.ravel(),
                                                                conf_b.ravel())[0]))
                    acc["mean_sp"].append(float(sp.mean()))
                    acc["mean_conf"].append(float(conf.mean()))

                    if args.figure and saved < 4:
                        import matplotlib
                        matplotlib.use("Agg")
                        import matplotlib.pyplot as plt
                        fig, ax = plt.subplots(1, 4, figsize=(11, 3))
                        ax[0].imshow(img.squeeze(), cmap="gray"); ax[0].set_title("image")
                        ax[1].imshow(sp, cmap="magma"); ax[1].set_title("spatial attention")
                        ax[2].imshow(conf, cmap="magma"); ax[2].set_title("confidence C")
                        ax[3].imshow(wrong, cmap="gray_r"); ax[3].set_title("error")
                        for a in ax:
                            a.axis("off")
                        fig.tight_layout()
                        fig.savefig(out / f"{ds}_{saved + 1}.png", dpi=170)
                        plt.close(fig)
                        saved += 1

            rec = {"dataset": ds, "seed": seed, "n_images": len(acc["r_ac"]),
                   **{k: round(float(np.mean(v)), 4) for k, v in acc.items()}}
            rows.append(rec)
            print(f"  seed {seed}: r={rec['r_ac']:.3f} rho={rec['rho_ac']:.3f} "
                  f"nMI={rec['nmi_ac']:.3f} | AUROC sp={rec['auroc_sp']:.3f} "
                  f"C={rec['auroc_conf']:.3f} | rho(gate,C)={rec['rho_gate_conf']:.3f}")

    if not rows:
        print("no results")
        return 1
    path = out / "attention_vs_confidence.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
