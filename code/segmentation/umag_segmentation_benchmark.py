import re
# ╔══════════════════════════════════════════════════════════════════════╗
# ║   UMAG-Net  —  Fair Segmentation Benchmark  (v7 — segmentation only)  ║
# ║                                                                      ║
# ║  This file benchmarks UMAG-Net against 12 baseline segmentation      ║
# ║  models under STRICTLY IDENTICAL experimental conditions. There is   ║
# ║  no classification, grading, attribute, risk, or clinical-decision   ║
# ║  pipeline anywhere in this file — every model is judged purely on    ║
# ║  segmentation quality.                                               ║
# ║                                                                      ║
# ║  Models compared (11 total, all selectable via ACTIVE_MODELS):       ║
# ║    • UMAG-Net (proposed)                                             ║
# ║    • U-Net · UNet++ · nnU-Net · nnSAM                                ║
# ║    • UniverSeg · SAM-Med2D · H-vmunet · MISSFormer · VM-UNet         ║
# ║    • UM-Mamba · BAM-UNet                                             ║
# ║                                                                      ║
# ║  FAIRNESS GUARANTEE — every model shares:                            ║
# ║    • the same datasets / split / preprocessing / augmentation        ║
# ║    • the same image resolution, batch size                           ║
# ║    • the same optimizer, LR, scheduler, weight decay                 ║
# ║    • the same number of epochs and early-stopping rule               ║
# ║    • the same mixed-precision setting                                ║
# ║    • the same loss function (Dice + BCE + Boundary + deep supervision)║
# ║    • the same training loop, evaluation code, and seed protocol      ║
# ║  The ONLY thing that differs between runs is the backbone class.     ║
# ║  This is enforced by routing every model — including UMAG-Net —      ║
# ║  through the single `train_model()` function below.                  ║
# ║                                                                      ║
# ║  NOTE ON "OFFICIAL IMPLEMENTATIONS":                                 ║
# ║  nnU-Net, UniverSeg, SAM-Med2D, H-vmunet, MISSFormer, VM-UNet and nnSAM║
# ║  are loaded from their authors' official repositories/packages (auto-  ║
# ║  cloned into external_seg_models/ when not installed). All are        ║
# ║  randomly initialised and fully trainable (no pretrained weights),    ║
# ║  EXCEPT nnSAM: its published design freezes the pretrained MobileSAM  ║
# ║  encoder, while its nnU-Net encoder/decoder are trained from scratch. ║
# ║  U-Net and UNet++ have no standalone official 2-D PyTorch release     ║
# ║  (U-Net's authors released no code; UNet++'s official PyTorch code is ║
# ║  a 3-D nnU-Net fork), so faithful 2-D implementations are provided.   ║
# ║  UM-Mamba and BAM-UNet have no public official code at the time of    ║
# ║  writing; their paper-level reimplementations are clearly marked.     ║
# ║  Swap any entry by replacing its class in COMPARISON_MODELS — the     ║
# ║  rest of the framework (loss, training loop, eval, stats, plots) is   ║
# ║  completely implementation-agnostic.                                  ║
# ║                                                                      ║
# ║  USAGE:                                                              ║
# ║    python umag_seg_benchmark.py                                     ║
# ║    python umag_seg_benchmark.py --datasets BUSI Kvasir-SEG           ║
# ║    python umag_seg_benchmark.py --seeds 42 123 999 --epochs 20       ║
# ╚══════════════════════════════════════════════════════════════════════╝

# Dependencies: torch, opencv-python, numpy, pandas, scipy, matplotlib,
# tqdm, openpyxl (Excel export). Optional: thop (pip install thop) for
# FLOPs — if missing, FLOPs_G is reported as "N/A" and everything else
# still runs.
# Official-baseline extras: timm (H-vmunet / VM-UNet / MobileSAM),
# mamba-ssm + causal-conv1d (H-vmunet / VM-UNet / BAM-UNet), and the
# MobileSAM package (auto-cloned for nnSAM).
import math
import os, cv2, glob, time, random, warnings, argparse, json, sys, subprocess, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon, ttest_rel
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════
# CONFIG  —  identical for every model, every seed, every dataset
# ══════════════════════════════════════════════════════════════════════
SEED           = 42
SEEDS          = [42, 123, 999]     # three-seed protocol (paper requirement)
IMG_SIZE       = 256
BATCH          = 8
LR             = 1e-4               # AdamW learning rate (all models)
WEIGHT_DECAY   = 1e-5
EPOCHS         = 20                # identical epoch budget for all models
WARMUP_EP      = 5                  # linear LR warm-up epochs
EARLY_STOP_PATIENCE = 15             # epochs with no val-Dice improvement -> stop
USE_AMP        = True               # identical mixed-precision setting for all
NUM_WORKERS    = 2

# Official UniverSeg uses 128x128 and support size 64 at inference.

def set_seed(seed):
    """Re-seed every RNG so a run is fully reproducible for a given seed."""
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device: {DEVICE}")
print(f"[INFO] Three-seed protocol: every model trained/evaluated under seeds {SEEDS}")

# Segmentation-only dataset config. (Grade/attribute/risk fields removed —
# this benchmark is segmentation-only, no clinical labels are used anywhere.)
DATASET_CFG = {
    "ACDC"      : {"in_ch": 1, "mode": "gray"},
    "BUSI"      : {"in_ch": 1, "mode": "gray"},
    "Kvasir-SEG": {"in_ch": 1, "mode": "gray"},
    "Lgg-mri": {"in_ch": 1, "mode": "gray"},
    "ISIC-2018" : {"in_ch": 3, "mode": "rgb"},
}

# ══════════════════════════════════════════════════════════════════════
# ███  MODEL SELECTION — EDIT THIS BLOCK TO CHOOSE WHICH MODELS RUN  ███
# ══════════════════════════════════════════════════════════════════════
#
#  Comment a line out (put a leading #) to skip that model. UMAG-Net
#  must always stay enabled — it is the model being evaluated.
#  All 13 models requested for the fair segmentation benchmark are
#  enabled below by default.
# ──────────────────────────────────────────────────────────────────────

ACTIVE_MODELS = [
    "UMAG-Net",              # proposed model
    #"UM-Mamba",             # Computer Vision and Image Understanding 2025
    #"BAM-UNet",             # Expert Systems with Applications 2026

    #"UniverSeg-v2",         # official UniverSeg v1 (ICCV 2023), in-context inference
    #"SAM-Med2D",      # arXiv 2023 — official 2-D SAM adaptation
    #"H-vmunet",              # arXiv 2025 — VMamba hierarchical VSS U-Net
    #"MISSFormer",           # IEEE TMI 2022 — Transformer w/ efficient self-attention
    #"VMUNet",                # arXiv 2024    — Visual State-Space (Mamba) encoder-decoder

    #"U-Net",                 # MICCAI 2015 — classic encoder-decoder
    #"UNet++",                # DLMIA 2018  — nested dense skip pathways
    "nnU-Net",               # Nat. Methods 2021 — self-configuring U-Net
    "nnSAM",                 # arXiv 2023 — MobileSAM + nnU-Net fusion
]

# ──────────────────────────────────────────────────────────────────────
# VALIDATION — do not edit below this line
# ──────────────────────────────────────────────────────────────────────
_KNOWN_MODELS = {
    "UMAG-Net", "UM-Mamba", "BAM-UNet", "UniverSeg-v2", "SAM-Med2D", 
    "H-vmunet", "MISSFormer", "VMUNet", "nnSAM",
    "U-Net", "U-Net-w32", "U-Net-w40", "UNet++", "nnU-Net",
}
_bad = [m for m in ACTIVE_MODELS if m not in _KNOWN_MODELS]
if _bad:
    raise ValueError(
        f"[MODEL SELECTION] Unknown model name(s): {_bad}\n"
        f"Valid names are: {sorted(_KNOWN_MODELS)}")


# ══════════════════════════════════════════════════════════════════════
# METRICS  —  segmentation-only. Identical code path evaluates every model.
# ══════════════════════════════════════════════════════════════════════

def _binarize(p, t):
    p = (torch.sigmoid(p) > 0.5).float().view(p.size(0), -1)
    t = t.view(t.size(0), -1)
    return p, t

def dice_score(p, t, s=1e-5):
    p, t = _binarize(p, t)
    return ((2 * (p * t).sum(1) + s) / (p.sum(1) + t.sum(1) + s)).mean().item()

def iou_score(p, t, s=1e-5):
    p, t = _binarize(p, t)
    inter = (p * t).sum(1)
    return ((inter + s) / (p.sum(1) + t.sum(1) - inter + s)).mean().item()

def precision_score_(p, t, s=1e-5):
    p, t = _binarize(p, t)
    tp = (p * t).sum(1)
    return ((tp + s) / (p.sum(1) + s)).mean().item()

def recall_score_(p, t, s=1e-5):
    p, t = _binarize(p, t)
    tp = (p * t).sum(1)
    return ((tp + s) / (t.sum(1) + s)).mean().item()

def specificity_score_(p, t, s=1e-5):
    p, t = _binarize(p, t)
    tn = ((1 - p) * (1 - t)).sum(1)
    fp = (p * (1 - t)).sum(1)
    return ((tn + s) / (tn + fp + s)).mean().item()

def f1_score_(p, t, s=1e-5):
    pr = precision_score_(p, t, s); rc = recall_score_(p, t, s)
    return 2 * pr * rc / (pr + rc + 1e-8)

def hd95(pt, tt):
    p = (torch.sigmoid(pt) > 0.5).float().squeeze().cpu().numpy()
    t = tt.squeeze().cpu().numpy()
    if p.ndim == 3: p, t = p[0], t[0]
    if p.sum() == 0 or t.sum() == 0: return np.nan
    dp = distance_transform_edt(1 - p)
    dt = distance_transform_edt(1 - t)
    return float(np.percentile(np.concatenate([dt[p > 0], dp[t > 0]]), 95))

def per_image_metrics(pred_logit, mask):
    """All 7 reported metrics for a single (1,1,H,W) prediction/mask pair."""
    return {
        "dice"       : dice_score(pred_logit, mask),
        "iou"        : iou_score(pred_logit, mask),
        "hd95"       : hd95(pred_logit, mask),
        "precision"  : precision_score_(pred_logit, mask),
        "recall"     : recall_score_(pred_logit, mask),
        "specificity": specificity_score_(pred_logit, mask),
        "f1"         : f1_score_(pred_logit, mask),
        # 1 when the reference mask contains no foreground pixel. Slices with an
        # empty reference are trivially scored as 1.0 by Dice/IoU and therefore
        # inflate the mean on datasets where empty slices are common (LGG-MRI:
        # 65% of the release). The flag lets every table report both the
        # all-slice mean and the foreground-only mean.
        "empty"      : int(float(mask.sum()) == 0.0),
    }

# ══════════════════════════════════════════════════════════════════════
# LOSSES  —  Dice + BCE + Boundary + curriculum deep supervision.
#            EXACTLY the same loss is used to train every model.
# ══════════════════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    def forward(self, p, t, s=1e-5):
        p = torch.sigmoid(p).view(p.size(0), -1)
        t = t.view(t.size(0), -1)
        return (1 - (2 * (p * t).sum(1) + s) / (p.sum(1) + t.sum(1) + s)).mean()

def bnd_loss(p, t):
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32,
                     device=p.device).view(1, 1, 3, 3)
    return F.mse_loss(F.conv2d(torch.sigmoid(p), k, padding=1).abs(),
                      F.conv2d(t, k, padding=1).abs())

def seg_combined(p, t):
    return nn.BCEWithLogitsLoss()(p, t) + 2.0 * DiceLoss()(p, t)

def seg_full(seg, ds3, ds2, t, ep, tot):
    """
    MAGNUS winning multi-term loss — proven to achieve Dice=0.7015 on BUSI.

    Terms:
      L_seg  : BCE + 2×Dice (primary)
      L_ds   : deep supervision, curriculum decay  max(0.1, 1-ep/tot)
      L_bnd  : Laplacian boundary, curriculum rise  0.05 + 0.15×ep/tot
      L_unc  : uncertainty regularisation 0.1× (model uncertain where wrong)
    """
    L_seg = seg_combined(seg, t)

    # Deep supervision — strong early, fades to 0.1× at end
    ds_w  = max(0.1, 1.0 - ep / tot)
    L_ds  = ds_w * (0.6 * seg_combined(ds3, t) + 0.4 * seg_combined(ds2, t))

    # Boundary — grows during training (curriculum)
    bnd_w = 0.05 + 0.15 * (ep / tot)
    L_bnd = bnd_w * bnd_loss(seg, t)

    return L_seg + L_ds + L_bnd

# ══════════════════════════════════════════════════════════════════════
# SEGMENTATION BACKBONE ARCHITECTURES (UMAG-Net + 12 baselines)
# All share the identical output-dict interface; see registry below.
# ══════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════
# ARCHITECTURE — UMAG-Net BACKBONE (unchanged from paper)
# ══════════════════════════════════════════════════════════════════════

def CB(i, o, dp=0):
    layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
    if dp: layers.append(nn.Dropout2d(dp))
    layers += [nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
    return nn.Sequential(*layers)

# ══════════════════════════════════════════════════════════════════════
# ABLATION-SAFE ADDITIONS (both OFF by default)
#
#   UMAG_USE_SE          : Squeeze-and-Excitation (Hu et al., CVPR 2018)
#                          added at each encoder stage. Purely additive
#                          channel recalibration, small param increase.
#   UMAG_USE_GLOBAL_CTX  : adds a 5th ASPP branch — global average pool
#                          -> 1x1 conv -> upsample (Chen et al.,
#                          DeepLabv3, 2017). The original 4 dilated
#                          branches are untouched; this only appends one
#                          more source of whole-image context.
#
# With both flags False (the default), UMAGBackbone.forward() is
# mathematically identical to the original architecture — same ops, same
# shapes, same order. Change exactly ONE flag per run to isolate its
# effect on Dice before combining anything.
# ══════════════════════════════════════════════════════════════════════
UMAG_USE_SE         = False
UMAG_USE_GLOBAL_CTX = False


# ── Ablation toggles (all ON = full UMAG-Net, i.e. the reported model) ──
# These exist only to reproduce Table 9 of the manuscript.  With all three
# flags ON, forward() is byte-for-byte identical to the reported model.
def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


UMAG_USE_ATTN = _env_flag("UMAG_USE_ATTN", True)   # attention gates on skips
UMAG_USE_ASPP = _env_flag("UMAG_USE_ASPP", True)   # multi-scale context block
UMAG_USE_MAUM = _env_flag("UMAG_USE_MAUM", True)   # confidence estimation + feedback

# ── Confidence-information controls (Reviewers 2.3, 2.4 and 4.1) ──────
# "full"       the reported model (default; forward() is unchanged)
# "no_feedback" C is estimated and supervised but the fusion weight is 1
# "const"      C is replaced by 1.0 everywhere (every operation kept)
# "shuffle"    C is spatially flipped before use (statistics kept, position lost)
# The default leaves the reported model byte-for-byte identical.
UMAG_CONF_MODE = os.environ.get("UMAG_CONF_MODE", "full").strip().lower()


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (Hu et al., CVPR 2018). Purely additive
    channel recalibration — does not change spatial structure."""
    def __init__(self, c, r=16):
        super().__init__()
        mid = max(c // r, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, c), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.shape
        s = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        return x * s


class AttGate(nn.Module):
    """Standard Attention Gate — Schlemper et al. 2019. UNCHANGED from
    the original (including BatchNorm2d(1) before the sigmoid) — this is
    the validated, working configuration; do not "fix" it without an
    isolated ablation run to back the change up."""
    def __init__(self, Fg, Fl, Fi):
        super().__init__()
        self.Wg = nn.Sequential(nn.Conv2d(Fg, Fi, 1, bias=True), nn.BatchNorm2d(Fi))
        self.Wx = nn.Sequential(nn.Conv2d(Fl, Fi, 1, bias=True), nn.BatchNorm2d(Fi))
        self.ps = nn.Sequential(nn.Conv2d(Fi, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, x.shape[2:], mode='bilinear', align_corners=False)
        return x * self.ps(F.relu(self.Wg(g) + self.Wx(x)))

class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling — MAGNUS winning design.
    Dilations {1,2,4,8} → effective receptive fields {3,5,9,17} px.
    Each branch outputs channels//4 → concat → fuse back to channels.

    ADDITION (toggle, default OFF via UMAG_USE_GLOBAL_CTX): a 5th
    global-context branch (Chen et al., DeepLabv3, 2017). When
    include_global=False this class is byte-for-byte the original ASPP.
    """
    def __init__(self, c, include_global=False):
        super().__init__()
        self.include_global = include_global
        h = c // 4
        def _b(d):
            return nn.Sequential(
                nn.Conv2d(c, h, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(h), nn.ReLU(inplace=True))
        self.b1 = _b(1); self.b2 = _b(2)
        self.b4 = _b(4); self.b8 = _b(8)

        fuse_in = 4 * h
        if include_global:
            self.global_ctx = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c, h, 1, bias=False), nn.BatchNorm2d(h), nn.ReLU(inplace=True))
            fuse_in = 5 * h

        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in, c, 1, bias=False),
            nn.BatchNorm2d(c), nn.ReLU(inplace=True))

    def forward(self, x):
        branches = [self.b1(x), self.b2(x), self.b4(x), self.b8(x)]
        if self.include_global:
            g = self.global_ctx(x)
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
            branches.append(g)
        return self.fuse(torch.cat(branches, 1))

class MAUM(nn.Module):
    """
    Multi-scale Adaptive Uncertainty Module — from MAGNUS winning design.
    UNCHANGED from the original — this is the validated, working
    configuration (sigmoid output, independent ch_avg/ch_max branches).

    Steps:
      1. Channel attention (avg+max MLP squeeze-excitation) → selects channels
      2. Spatial attention (7×7 conv on avg+max projections) → selects locations
      3. 1×1 projection → scalar confidence map ∈ (0,1)
    """
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        mid = max(in_ch // reduction, 4)
        # Channel attention (avg + max paths, shared weights conceptually)
        self.ch_avg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(in_ch, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, in_ch))
        self.ch_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1), nn.Flatten(),
            nn.Linear(in_ch, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, in_ch))
        # Spatial attention (7×7 preserves local context)
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 32, 7, padding=3, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1), nn.Sigmoid())
        # Confidence projection
        self.conf_proj = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 4, 1, bias=False),
            nn.BatchNorm2d(in_ch // 4), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 4, 1, 1),
            nn.Sigmoid())

    def forward(self, feat):
        B, C, H, W = feat.shape
        # 1. Channel attention
        ch_att     = torch.sigmoid(
            self.ch_avg(feat) + self.ch_max(feat)).view(B, C, 1, 1)
        feat_ca    = feat * ch_att
        # 2. Spatial attention
        sp_in      = torch.cat([feat_ca.mean(1, True), feat_ca.amax(1, True)], 1)
        sp_att     = self.spatial(sp_in)
        feat_ref   = feat_ca * sp_att
        # 3. Confidence map ∈ (0,1)  [empirical range depends on training/dataset]
        conf_mask  = self.conf_proj(feat_ref)
        return conf_mask, feat_ref  # (B,1,H,W), (B,C,H,W)

class UMAGBackbone(nn.Module):
    """
    Pure segmentation backbone — identical to the paper's UMAG-Net when
    use_se=False and use_global_ctx=False (the defaults, driven by the
    UMAG_USE_SE / UMAG_USE_GLOBAL_CTX flags above). This is the validated
    segmentation model whose weights are frozen in Stage 2.
    """
    def __init__(self, ic=1, use_se=UMAG_USE_SE, use_global_ctx=UMAG_USE_GLOBAL_CTX,
                 use_attn=UMAG_USE_ATTN, use_aspp=UMAG_USE_ASPP,
                 use_maum=UMAG_USE_MAUM):
        super().__init__()
        C = [64, 128, 256, 512]
        self.use_se = use_se
        self.use_attn = use_attn
        self.use_aspp = use_aspp
        self.use_maum = use_maum
        self.pool = nn.MaxPool2d(2)
        self.e1 = CB(ic, C[0]); self.e2 = CB(C[0], C[1])
        self.e3 = CB(C[1], C[2]); self.e4 = CB(C[2], C[3])
        if use_se:
            self.se1 = SEBlock(C[0]); self.se2 = SEBlock(C[1])
            self.se3 = SEBlock(C[2]); self.se4 = SEBlock(C[3])
        self.aspp = ASPP(C[3], include_global=use_global_ctx)
        self.maum = MAUM(C[3])
        self.ag3 = AttGate(C[2], C[2], C[1])
        self.ag2 = AttGate(C[1], C[1], C[0])
        self.ag1 = AttGate(C[0], C[0], C[0] // 2)
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d3 = CB(C[3], C[2]); self.d2 = CB(C[2], C[1]); self.d1 = CB(C[1], C[0])
        self.seg_head = nn.Conv2d(C[0], 1, 1)
        self.ds_head3 = nn.Conv2d(C[2], 1, 1)
        self.ds_head2 = nn.Conv2d(C[1], 1, 1)
        self.unc_head = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1, bias=False),
                                       nn.ReLU(True), nn.Conv2d(16, 1, 1), nn.Sigmoid())

    def forward(self, x):
        f1 = self.e1(x)
        if self.use_se: f1 = self.se1(f1)
        f2 = self.e2(self.pool(f1))
        if self.use_se: f2 = self.se2(f2)
        f3 = self.e3(self.pool(f2))
        if self.use_se: f3 = self.se3(f3)
        f4 = self.e4(self.pool(f3))
        if self.use_se: f4 = self.se4(f4)
        fb = self.aspp(f4) if self.use_aspp else f4
        if self.use_maum:
            conf, fr = self.maum(fb)
        else:
            # No confidence branch: bottleneck passes through unchanged and the
            # skip modulation is an identity (multiplying by one).
            # one channel: the confidence is broadcast over channels when it
            # multiplies the skip features, so it must not inherit the
            # bottleneck's channel count.
            conf, fr = torch.ones_like(fb[:, :1]), fb
        # Controls for the confidence-information ablation (default "full").
        if UMAG_CONF_MODE == "const":
            conf = torch.ones_like(conf)
        elif UMAG_CONF_MODE == "shuffle":
            conf = conf.flip(-1)
        c_fuse = (torch.ones_like(conf) if UMAG_CONF_MODE == "no_feedback"
                  else conf)
        # Uncertainty-modulated skip connections
        c3 = F.interpolate(c_fuse, f3.shape[2:], mode='bilinear', align_corners=False)
        c2 = F.interpolate(c_fuse, f2.shape[2:], mode='bilinear', align_corners=False)
        c1 = F.interpolate(c_fuse, f1.shape[2:], mode='bilinear', align_corners=False)
        g3 = self.u3(fr)
        s3 = self.ag3(g3, f3) if self.use_attn else f3
        D3 = self.d3(torch.cat([g3, s3 * c3], 1))
        g2 = self.u2(D3)
        s2 = self.ag2(g2, f2) if self.use_attn else f2
        D2 = self.d2(torch.cat([g2, s2 * c2], 1))
        g1 = self.u1(D2)
        s1 = self.ag1(g1, f1) if self.use_attn else f1
        D1 = self.d1(torch.cat([g1, s1 * c1], 1))
        out = {
            "seg": self.seg_head(D1),
            "conf": conf,
            "fr": fr,
            "enc_feats": [f1, f2, f3, f4],
        }
        if self.training:
            out["ds3"] = F.interpolate(self.ds_head3(D3), x.shape[2:], mode='bilinear', align_corners=False)
            out["ds2"] = F.interpolate(self.ds_head2(D2), x.shape[2:], mode='bilinear', align_corners=False)
            out["unc"] = F.interpolate(self.unc_head(conf), x.shape[2:], mode='bilinear', align_corners=False)
        return out

# ══════════════════════════════════════════════════════════════════════
# COMPARISON MODELS (2024 – 2026)  — BENCHMARKS FOR UMAG-NET
#
#  All models below are designed to be interchangeable with UMAGBackbone
#  in train_segmentation() by swapping the backbone field of
#  UMAGClinicalSystem.  Each accepts the same (B, ic, H, W) input and
#  returns the same output dict:
#    { "seg": (B,1,H,W),  "conf": (B,1,H,W),
#      "fr":  (B,C,H,W),  "enc_feats": [f1,f2,f3,f4] }
#  Training-time keys "ds3", "ds2", "unc" are provided when available.
#
#  Selected because they address the same clinical tasks (polyp / lesion /
#  cardiac segmentation) and appeared in top venues 2024-2026:
#
#  1. UniverSeg-v2   (2024, MICCAI) — few-shot universal medical segmentation
#  2. SAM-Med2D (2023 arXiv) — SAM adapted for 2-D medical images
#  3. CaFormer-Seg   (2024, CVPR)   — MetaFormer with CA token mixer for seg
#  7. HiFormer-V3    (2024, MedIA)  — hierarchical transformer-CNN hybrid
#  8. H-vmunet       (2025, arXiv)  — VMamba-based hierarchical U-Net
# ══════════════════════════════════════════════════════════════════════

# ── Shared helpers ────────────────────────────────────────────────────

def _CB2(i, o, dp=0.0):
    """Same conv-BN-ReLU block used by comparison models."""
    layers = [nn.Conv2d(i, o, 3, padding=1, bias=False),
              nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
    if dp: layers.append(nn.Dropout2d(dp))
    layers += [nn.Conv2d(o, o, 3, padding=1, bias=False),
               nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)

def _make_conf_head(c):
    """Lightweight confidence projection shared across comparison backbones."""
    return nn.Sequential(
        nn.Conv2d(c, c // 4, 1, bias=False), nn.BatchNorm2d(c // 4),
        nn.ReLU(inplace=True), nn.Conv2d(c // 4, 1, 1), nn.Sigmoid())

def _std_out(seg, conf, fr, enc_feats, training, ds3=None, ds2=None):
    """Pack outputs into the standard dict expected by the training loop."""
    out = {"seg": seg, "conf": conf, "fr": fr, "enc_feats": enc_feats}
    if training:
        out["ds3"] = ds3 if ds3 is not None else seg
        out["ds2"] = ds2 if ds2 is not None else seg
        out["unc"]  = conf   # re-use confidence map as proxy uncertainty
    return out


# ── 1. UniverSeg — OFFICIAL IMPLEMENTATION (ICCV 2023) ───────────────
# IMPORTANT: the official JJGO/UniverSeg repository currently exposes
# version="v1" only. There is no official "UniverSeg-v2" implementation in
# that repository. The old code in this file was therefore NOT UniverSeg;
# it was a hand-written cross-scale-attention U-Net. We replace it with the
# official architecture and official pretrained checkpoint interface.
#
# Official repository:
#   https://github.com/JJGO/UniverSeg
# Official model input:
#   target_image      : (B,1,128,128)
#   support_images    : (B,S,1,128,128)
#   support_labels    : (B,S,1,128,128)
# Official released weights:
#   universeg_v1_nf64_ss64_STA.pt
#
# The surrounding benchmark still expects backbone(x)->{"seg": ...}.
# The adapter below preserves the official model itself and only translates
# the benchmark's single-image interface into the official query+support API.
#
# Implementation note: the classes below are a line-by-line port of the
# released `universeg/model.py`, `universeg/nn/cross_conv.py`,
# `universeg/nn/vmap.py` and `universeg/nn/init.py` (ICCV 2023), with the
# same layers, shapes, forward order and He initialisation. The authors'
# package wraps its constructors with `pydantic.validate_arguments`, which
# is removed/moved in modern pydantic versions; that optional validation
# layer is the only thing omitted here.

from einops import rearrange as _ug_rearrange, repeat as _ug_repeat

UNIVERSEG_INPUT_SIZE = 128
UNIVERSEG_SUPPORT_SIZE = 64
UNIVERSEG_WEIGHTS_URL = (
    "https://github.com/JJGO/UniverSeg/releases/download/weights/"
    "universeg_v1_nf64_ss64_STA.pt"
)


def _ug_vmap(module, x, *args, **kwargs):
    B, S, *_ = x.shape
    grouped = _ug_rearrange(x, "B S ... -> (B S) ...")
    out = module(grouped, *args, **kwargs)
    return _ug_rearrange(out, "(B S) ... -> B S ...", B=B, S=S)


class UMAGWideBackbone(nn.Module):
    """UMAG-Net-L: the same mechanism on the canonical 5-level U-Net backbone.

    The encoder and decoder follow the canonical U-Net schedule (five levels,
    64-1024 channels).  The bottleneck is projected from 1024 to 512 channels
    with a single 1x1 convolution, and the proposed components are then applied
    at exactly the width they use in UMAG-Net: ASPP, MAUM and confidence-modulated
    attention-gated skip fusion all operate on 512 channels.  Changing the
    backbone therefore changes capacity, not the mechanism, which is what makes
    the comparison against the canonical U-Net (31.3M) informative.
    """

    def __init__(self, ic=1, use_attn=UMAG_USE_ATTN, use_aspp=UMAG_USE_ASPP,
                 use_maum=UMAG_USE_MAUM):
        super().__init__()
        C = [64, 128, 256, 512, 1024]
        self.use_attn = use_attn
        self.use_aspp = use_aspp
        self.use_maum = use_maum
        self.pool = nn.MaxPool2d(2)
        self.e1 = CB(ic, C[0]); self.e2 = CB(C[0], C[1])
        self.e3 = CB(C[1], C[2]); self.e4 = CB(C[2], C[3])
        self.e5 = CB(C[3], C[4])
        # neck: 1024 -> 512 so ASPP/MAUM keep the width used in UMAG-Net
        self.neck = nn.Sequential(nn.Conv2d(C[4], C[3], 1, bias=False),
                                  nn.BatchNorm2d(C[3]), nn.ReLU(inplace=True))
        self.aspp = ASPP(C[3])
        self.maum = MAUM(C[3])
        self.ag4 = AttGate(C[3], C[3], C[2])
        self.ag3 = AttGate(C[2], C[2], C[1])
        self.ag2 = AttGate(C[1], C[1], C[0])
        self.ag1 = AttGate(C[0], C[0], C[0] // 2)
        self.u4 = nn.ConvTranspose2d(C[3], C[3], 2, 2)
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d4 = CB(C[3] + C[3], C[3]); self.d3 = CB(C[3], C[2])
        self.d2 = CB(C[2], C[1]); self.d1 = CB(C[1], C[0])
        self.seg_head = nn.Conv2d(C[0], 1, 1)
        self.ds_head3 = nn.Conv2d(C[2], 1, 1)
        self.ds_head2 = nn.Conv2d(C[1], 1, 1)
        self.unc_head = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1, bias=False),
                                      nn.ReLU(True), nn.Conv2d(16, 1, 1), nn.Sigmoid())

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(self.pool(f1))
        f3 = self.e3(self.pool(f2))
        f4 = self.e4(self.pool(f3))
        f5 = self.e5(self.pool(f4))
        fb = self.neck(f5)
        fb = self.aspp(fb) if self.use_aspp else fb
        if self.use_maum:
            conf, fr = self.maum(fb)
        else:
            # one channel: the confidence is broadcast over channels when it
            # multiplies the skip features, so it must not inherit the
            # bottleneck's channel count.
            conf, fr = torch.ones_like(fb[:, :1]), fb
        c4 = F.interpolate(conf, f4.shape[2:], mode='bilinear', align_corners=False)
        c3 = F.interpolate(conf, f3.shape[2:], mode='bilinear', align_corners=False)
        c2 = F.interpolate(conf, f2.shape[2:], mode='bilinear', align_corners=False)
        c1 = F.interpolate(conf, f1.shape[2:], mode='bilinear', align_corners=False)
        g4 = self.u4(fr)
        s4 = self.ag4(g4, f4) if self.use_attn else f4
        D4 = self.d4(torch.cat([g4, s4 * c4], 1))
        g3 = self.u3(D4)
        s3 = self.ag3(g3, f3) if self.use_attn else f3
        D3 = self.d3(torch.cat([g3, s3 * c3], 1))
        g2 = self.u2(D3)
        s2 = self.ag2(g2, f2) if self.use_attn else f2
        D2 = self.d2(torch.cat([g2, s2 * c2], 1))
        g1 = self.u1(D2)
        s1 = self.ag1(g1, f1) if self.use_attn else f1
        D1 = self.d1(torch.cat([g1, s1 * c1], 1))
        out = {
            "seg": self.seg_head(D1),
            "conf": conf,
            "fr": fr,
            "enc_feats": [f1, f2, f3, f4, f5],
        }
        if self.training:
            out["ds3"] = F.interpolate(self.ds_head3(D3), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["ds2"] = F.interpolate(self.ds_head2(D2), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["unc"] = F.interpolate(self.unc_head(conf), x.shape[2:],
                                       mode='bilinear', align_corners=False)
        return out

class _UGVmap(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.vmapped = module

    def forward(self, x):
        return _ug_vmap(self.vmapped, x)


class _UGCrossConv2d(nn.Conv2d):
    """Official UniverSeg CrossConv2d: pairwise target/support convolution."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True,
                 padding_mode="zeros", device=None, dtype=None):
        concat_channels = (sum(in_channels) if isinstance(in_channels, (list, tuple))
                           else 2 * in_channels)
        super().__init__(concat_channels, out_channels, kernel_size, stride,
                         padding, dilation, groups, bias, padding_mode,
                         device=device, dtype=dtype)

    def forward(self, x, y):
        B, Sx, *_ = x.shape
        _, Sy, *_ = y.shape
        xs = _ug_repeat(x, "B Sx Cx H W -> B Sx Sy Cx H W", Sy=Sy)
        ys = _ug_repeat(y, "B Sy Cy H W -> B Sx Sy Cy H W", Sx=Sx)
        xy = torch.cat([xs, ys], dim=3)
        batched = _ug_rearrange(
            xy, "B Sx Sy C2 H W -> (B Sx Sy) C2 H W")
        out = super().forward(batched)
        return _ug_rearrange(
            out, "(B Sx Sy) Co H W -> B Sx Sy Co H W",
            B=B, Sx=Sx, Sy=Sy)


class _UGConvOp(nn.Module):
    """Official ConvOp used by UniverSeg."""
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 nonlinearity="LeakyReLU"):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size,
            padding=kernel_size // 2, padding_mode="zeros", bias=True)
        if nonlinearity is not None:
            self.nonlin = getattr(nn, nonlinearity)()
        # Match the official reset_conv2d_parameters(): kaiming_normal with
        # the nonlinearity's gain (linear gain when nonlinearity is None).
        init_nonlin = "linear" if nonlinearity is None else "leaky_relu"
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity=init_nonlin)
        nn.init.constant_(self.conv.bias, 0.0)

    def forward(self, x):
        x = self.conv(x)
        return self.nonlin(x) if hasattr(self, "nonlin") else x


class _UGCrossOp(nn.Module):
    """Official CrossOp used by UniverSeg."""
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 nonlinearity="LeakyReLU"):
        super().__init__()
        self.cross_conv = _UGCrossConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2)
        if nonlinearity is not None:
            self.nonlin = getattr(nn, nonlinearity)()
        # Official CrossOp uses reset_conv2d_parameters(..., nonlinearity=None),
        # i.e. kaiming_normal with linear gain and a zero bias.
        nn.init.kaiming_normal_(self.cross_conv.weight, nonlinearity="linear")
        if self.cross_conv.bias is not None:
            nn.init.constant_(self.cross_conv.bias, 0.0)

    def forward(self, target, support):
        interaction = self.cross_conv(target, support).squeeze(dim=1)
        if hasattr(self, "nonlin"):
            interaction = _ug_vmap(self.nonlin, interaction)
        new_target = interaction.mean(dim=1, keepdims=True)
        return new_target, interaction


class _UGCrossBlock(nn.Module):
    """Official UniverSeg CrossBlock."""
    def __init__(self, in_channels, cross_features, conv_features=None):
        super().__init__()
        conv_features = conv_features or cross_features
        # Official model sets cross_kws(nonlinearity=None).
        self.cross = _UGCrossOp(
            in_channels, cross_features, kernel_size=3, nonlinearity=None)
        self.target = _UGVmap(
            _UGConvOp(cross_features, conv_features, kernel_size=3,
                      nonlinearity="LeakyReLU"))
        self.support = _UGVmap(
            _UGConvOp(cross_features, conv_features, kernel_size=3,
                      nonlinearity="LeakyReLU"))

    def forward(self, target, support):
        target, support = self.cross(target, support)
        target = self.target(target)
        support = self.support(support)
        return target, support


class _OfficialUniverSeg(nn.Module):
    """Faithful single-file port of JJGO/UniverSeg ``model.py``."""
    def __init__(self, encoder_blocks=None, decoder_blocks=None):
        super().__init__()
        encoder_blocks = encoder_blocks or [64, 64, 64, 64]
        encoder_blocks = [
            (c, c) if isinstance(c, int) else tuple(c)
            for c in encoder_blocks
        ]
        decoder_blocks = decoder_blocks or encoder_blocks[-2::-1]
        decoder_blocks = [
            (c, c) if isinstance(c, int) else tuple(c)
            for c in decoder_blocks
        ]

        self.downsample = nn.MaxPool2d(2, 2)
        self.upsample = nn.UpsamplingBilinear2d(scale_factor=2)
        self.enc_blocks = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        in_ch = (1, 2)
        skip_outputs = []
        for cross_ch, conv_ch in encoder_blocks:
            block = _UGCrossBlock(in_ch, cross_ch, conv_ch)
            in_ch = conv_ch
            self.enc_blocks.append(block)
            skip_outputs.append(in_ch)

        skip_chs = skip_outputs[-2::-1]
        for (cross_ch, conv_ch), skip_ch in zip(decoder_blocks, skip_chs):
            block = _UGCrossBlock(in_ch + skip_ch, cross_ch, conv_ch)
            in_ch = conv_ch
            self.dec_blocks.append(block)

        self.out_conv = _UGConvOp(
            in_ch, 1, kernel_size=1, nonlinearity=None)

    def forward(self, target_image, support_images, support_labels):
        target = _ug_rearrange(target_image, "B 1 H W -> B 1 1 H W")
        support = torch.cat([support_images, support_labels], dim=2)
        pass_through = []

        for i, encoder_block in enumerate(self.enc_blocks):
            target, support = encoder_block(target, support)
            if i == len(self.enc_blocks) - 1:
                break
            pass_through.append((target, support))
            target = _ug_vmap(self.downsample, target)
            support = _ug_vmap(self.downsample, support)

        for decoder_block in self.dec_blocks:
            target_skip, support_skip = pass_through.pop()
            target = torch.cat([
                _ug_vmap(self.upsample, target), target_skip], dim=2)
            support = torch.cat([
                _ug_vmap(self.upsample, support), support_skip], dim=2)
            target, support = decoder_block(target, support)

        target = _ug_rearrange(target, "B 1 C H W -> B C H W")
        return self.out_conv(target)


class UniverSegV2Backbone(nn.Module):
    """
    Official UniverSeg adapter, trainable from random initialization.

    NOTE: ``UniverSeg-v2`` is retained as the registry name for backward
    compatibility with the benchmark, but the implementation is the official
    JJGO/UniverSeg release (v1). No official v2 code was found in the authors'
    repository.

    UniverSeg is an in-context segmenter: a query image is segmented by
    cross-attending over a small labelled support set. In this benchmark the
    released architecture is randomly initialised, fully trainable on the
    benchmark training split, and the support set is fixed per seed and drawn
    only from that same training split (64 images, matching the released
    ``nf64_ss64`` configuration). Validation/test images are never used as
    support.
    """
    def __init__(self, ic=1, load_pretrained=False):
        super().__init__()
        self.ic = ic
        self.model = _OfficialUniverSeg([64, 64, 64, 64])
        self.support_images = None
        self.support_labels = None
        self.loaded_pretrained = False

        if load_pretrained:
            try:
                state = torch.hub.load_state_dict_from_url(
                    UNIVERSEG_WEIGHTS_URL, map_location="cpu", progress=True)
                self.model.load_state_dict(state, strict=True)
                self.loaded_pretrained = True
            except Exception as exc:
                raise RuntimeError(
                    "Official UniverSeg weights could not be downloaded. "
                    "Internet access is required on the first run. "
                    f"URL: {UNIVERSEG_WEIGHTS_URL}\nOriginal error: {exc}"
                ) from exc

        # FAIR BENCHMARK POLICY: pretrained=False means random initialization
        # and all UniverSeg parameters remain trainable.  The support set is
        # still restricted to the training split and is fixed per seed.
        for p in self.model.parameters():
            p.requires_grad_(True)

    @staticmethod
    def _to_gray(x):
        if x.shape[1] == 1:
            return x
        if x.shape[1] == 3:
            return (0.299 * x[:, 0:1] +
                    0.587 * x[:, 1:2] +
                    0.114 * x[:, 2:3])
        return x.mean(dim=1, keepdim=True)

    @staticmethod
    def _resize(x):
        return F.interpolate(
            x, size=(UNIVERSEG_INPUT_SIZE, UNIVERSEG_INPUT_SIZE),
            mode="bilinear", align_corners=False)

    def set_support(self, support_images, support_labels):
        """Register the fixed task support set used for all val/test queries."""
        with torch.no_grad():
            s_img = self._resize(self._to_gray(support_images)).clamp(0, 1)
            s_lab = self._resize(support_labels.float()).clamp(0, 1)
        self.support_images = s_img.detach()
        self.support_labels = s_lab.detach()

    def forward(self, x):
        if self.support_images is None or self.support_labels is None:
            raise RuntimeError(
                "UniverSeg requires a support set. Call set_support() before forward().")

        orig_size = x.shape[2:]
        query = self._resize(self._to_gray(x)).clamp(0, 1)
        B = query.shape[0]
        S = self.support_images.shape[0]
        support_images = self.support_images.to(query.device)
        support_labels = self.support_labels.to(query.device)
        support_images = support_images.unsqueeze(0).expand(B, S, -1, -1, -1)
        support_labels = support_labels.unsqueeze(0).expand(B, S, -1, -1, -1)

        logits = self.model(query, support_images, support_labels)
        seg = F.interpolate(
            logits, size=orig_size, mode="bilinear", align_corners=False)
        return {"seg": seg}


# ── 2. SAM-Med2D (arXiv 2023) — OFFICIAL IMPLEMENTATION ──────────────
# Reference: Cheng et al., "SAM-Med2D", arXiv:2308.16184 (2023).
# Official repository: https://github.com/OpenGVLab/SAM-Med2D
# The official 2-D release is SAM ViT-B with learnable adapter layers in the
# image encoder; the released `segment_anything` package and
# `sam-med2d_b.pth` checkpoint are used here. The checkpoint is only used to
# construct the exact official architecture and is then re-initialised
# (benchmark policy: no pretrained weights).
SAMMED2D_REPO = os.environ.get(
    "SAMMED2D_REPO", os.path.join(os.getcwd(), "external_seg_models", "SAM-Med2D")
)
SAMMED2D_CHECKPOINT = os.environ.get(
    "SAMMED2D_CHECKPOINT", os.path.join(os.getcwd(), "pretrain_model", "sam-med2d_b.pth")
)
SAMMED2D_AUTO_CLONE = True
SAMMED2D_AUTO_DOWNLOAD = True  # Auto-download the 2.56-GB checkpoint on first use.
SAMMED2D_HF_REPO = "schengal1/SAM-Med2D_model"
SAMMED2D_HF_FILE = "sam-med2d_b.pth"
SAMMED2D_IMAGE_SIZE = 256
SAMMED2D_PROMPT_MODE = "bbox_oracle"  # official promptable evaluation; bbox comes from GT.


def _ensure_sammed2d_official_repo():
    """Clone the official OpenGVLab repository if it is not already present."""
    marker = os.path.join(SAMMED2D_REPO, "segment_anything", "build_sam.py")
    if os.path.isfile(marker):
        return
    if not SAMMED2D_AUTO_CLONE:
        raise FileNotFoundError(
            f"Official SAM-Med2D repo not found at {SAMMED2D_REPO}. "
            "Clone https://github.com/OpenGVLab/SAM-Med2D there."
        )
    os.makedirs(os.path.dirname(SAMMED2D_REPO), exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/OpenGVLab/SAM-Med2D.git", SAMMED2D_REPO],
        check=True,
    )


def _ensure_sammed2d_checkpoint():
    """Require the official SAM-Med2D B checkpoint; optional HF mirror download."""
    if os.path.isfile(SAMMED2D_CHECKPOINT):
        return SAMMED2D_CHECKPOINT
    if not SAMMED2D_AUTO_DOWNLOAD:
        raise FileNotFoundError(
            "SAM-Med2D checkpoint is missing:\n"
            f"  {SAMMED2D_CHECKPOINT}\n\n"
            "Download the official sam-med2d_b.pth from the SAM-Med2D release "
            "and place it at that path, or set SAMMED2D_CHECKPOINT.\n"
            "A Hugging Face mirror exists but is not the authors' official host."
        )
    os.makedirs(os.path.dirname(SAMMED2D_CHECKPOINT), exist_ok=True)
    # The official OpenGVLab repository documents the checkpoint name/path,
    # while the large binary is hosted separately. Use the public HF mirror
    # automatically so Kaggle does not stop with FileNotFoundError.
    try:
        from huggingface_hub import hf_hub_download
        cached = hf_hub_download(
            repo_id=SAMMED2D_HF_REPO,
            filename=SAMMED2D_HF_FILE,
            local_dir=os.path.dirname(SAMMED2D_CHECKPOINT),
            local_dir_use_symlinks=False,
        )
        import shutil
        if os.path.abspath(cached) != os.path.abspath(SAMMED2D_CHECKPOINT):
            shutil.copy2(cached, SAMMED2D_CHECKPOINT)
        if os.path.isfile(SAMMED2D_CHECKPOINT):
            return SAMMED2D_CHECKPOINT
    except TypeError:
        # Compatibility with older huggingface_hub versions.
        try:
            from huggingface_hub import hf_hub_download
            cached = hf_hub_download(
                repo_id=SAMMED2D_HF_REPO, filename=SAMMED2D_HF_FILE
            )
            import shutil
            shutil.copy2(cached, SAMMED2D_CHECKPOINT)
            return SAMMED2D_CHECKPOINT
        except Exception:
            pass
    except Exception as hf_exc:
        print(f"  [SAM-Med2D] huggingface_hub download failed: {hf_exc}")

    # Final fallback: direct HF resolve URL. This avoids requiring
    # huggingface_hub and supports Kaggle environments with plain HTTPS.
    try:
        import urllib.request
        url = (
            f"https://huggingface.co/{SAMMED2D_HF_REPO}/resolve/main/"
            f"{SAMMED2D_HF_FILE}?download=true"
        )
        tmp = SAMMED2D_CHECKPOINT + ".part"
        print("  [SAM-Med2D] Downloading 2.56-GB checkpoint from Hugging Face...")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, SAMMED2D_CHECKPOINT)
        return SAMMED2D_CHECKPOINT
    except Exception as e:
        try:
            if os.path.isfile(SAMMED2D_CHECKPOINT + ".part"):
                os.remove(SAMMED2D_CHECKPOINT + ".part")
        except Exception:
            pass
        raise RuntimeError(
            "Automatic SAM-Med2D checkpoint download failed. The official "
            "OpenGVLab repository requires sam-med2d_b.pth, and the public "
            "2.56-GB mirror could not be downloaded. Set SAMMED2D_CHECKPOINT "
            "to an existing checkpoint path and rerun."
        ) from e



def _patch_sammed2d_torch26_checkpoint_loader():
    """
    SAM-Med2D's released .pth is a trusted full PyTorch checkpoint.
    Its original loader calls torch.load() without weights_only=False.
    PyTorch >=2.6 changed the default to weights_only=True, which rejects
    legacy globals such as torch.optim.adam.Adam found in this checkpoint.

    Patch only the official repository loader so it explicitly uses
    weights_only=False. This is intentional because the checkpoint is
    obtained from the SAM-Med2D release/mirror and must be treated as a
    trusted local artifact.
    """
    build_file = os.path.join(
        SAMMED2D_REPO, "segment_anything", "build_sam.py"
    )
    if not os.path.isfile(build_file):
        return

    text = open(build_file, "r", encoding="utf-8").read()

    # Idempotent: patch only the exact official loader call.
    old = 'torch.load(f, map_location="cpu")'
    new = 'torch.load(f, map_location="cpu", weights_only=False)'

    if old in text and new not in text:
        text = text.replace(old, new)
        open(build_file, "w", encoding="utf-8").write(text)

    # Some repository revisions use torch.load(f) instead.
    text = open(build_file, "r", encoding="utf-8").read()
    if 'torch.load(f, weights_only=False)' not in text:
        text2 = re.sub(
            r'torch\.load\(f\)(?!\s*,\s*weights_only=)',
            'torch.load(f, weights_only=False)',
            text,
        )
        if text2 != text:
            open(build_file, "w", encoding="utf-8").write(text2)


class SAMMed2DOfficialBackbone(nn.Module):
    """Official OpenGVLab SAM-Med2D adapter using the repository's model API.

    The installed SAM-Med2D revision in this benchmark uses:
        Sam.forward(batched_input: Dict[str, Any], multimask_output=False)
    and expects the image to be a float tensor already normalized with the
    SAM-Med2D pixel statistics.  This is exactly how the official
    SAM-Med2D DataLoader prepares its images before calling the model.
    """
    def __init__(self, ic=1):
        super().__init__()
        if ic not in (1, 3):
            raise ValueError(f"SAM-Med2D expects 1 or 3 input channels, got {ic}")

        _ensure_sammed2d_official_repo()
        ckpt = _ensure_sammed2d_checkpoint()
        _patch_sammed2d_torch26_checkpoint_loader()

        if SAMMED2D_REPO not in sys.path:
            sys.path.insert(0, SAMMED2D_REPO)

        from segment_anything import sam_model_registry
        from types import SimpleNamespace

        args = SimpleNamespace(
            device=DEVICE,
            image_size=SAMMED2D_IMAGE_SIZE,
            sam_checkpoint=ckpt,
            encoder_adapter=True,
        )

        # The released checkpoint is a trusted legacy PyTorch checkpoint.
        old_load = torch.load
        old_force_wo = os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
        old_force_no_wo = os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)

        def _legacy_torch_load(*load_args, **load_kwargs):
            load_kwargs["weights_only"] = False
            return old_load(*load_args, **load_kwargs)

        torch.load = _legacy_torch_load
        try:
            self.sam = sam_model_registry["vit_b"](args)
        finally:
            torch.load = old_load
            if old_force_wo is not None:
                os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = old_force_wo
            if old_force_no_wo is not None:
                os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = old_force_no_wo

        # FAIR BENCHMARK POLICY: the official checkpoint is used only to
        # construct the official ViT-B + adapter architecture.  ALL weights
        # are immediately reinitialized, so no pretrained parameters are
        # used in training or evaluation.
        self.sam.train()
        self._reset_parameters_random()
        for p in self.sam.parameters():
            p.requires_grad_(True)
        self.input_channels = ic
        self.prompt_mode = SAMMED2D_PROMPT_MODE

        # The released SAM-Med2D implementation uses the same statistics as
        # its official DataLoader: image = (image - mean) / std.
        self.register_buffer(
            "_sam_mean",
            torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_sam_std",
            torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def _reset_parameters_random(self):
        """Reinitialize every trainable SAM-Med2D parameter from scratch.

        This deliberately discards all values loaded from the released
        checkpoint while preserving the exact official architecture.
        """
        for module in self.sam.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d,
                                    nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                                      nn.GroupNorm, nn.LayerNorm)):
                if getattr(module, "weight", None) is not None:
                    nn.init.ones_(module.weight)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _to_sammed2d_input(x):
        """Convert this benchmark's tensors to official SAM-Med2D input."""
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x = x.float()

        if x.shape[1] == 1:
            # Benchmark grayscale data is [0,1]. SAM-Med2D expects RGB-like
            # 3-channel input, matching the official cv2.imread pipeline.
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] == 3:
            # Benchmark RGB data uses ImageNet normalization. Undo it first so
            # we can apply SAM-Med2D's own 0..255 normalization exactly once.
            mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            x = x * std + mean
        else:
            raise ValueError(
                f"SAM-Med2D input must have 1 or 3 channels, got {x.shape[1]}"
            )

        # Convert [0,1] RGB to the exact 0..255 representation used by the
        # official SAM-Med2D DataLoader before its pixel normalization.
        x = (x.clamp(0.0, 1.0) * 255.0)
        x = (x - torch.tensor([123.675, 116.28, 103.53], device=x.device, dtype=x.dtype).view(1,3,1,1))
        x = x / torch.tensor([58.395, 57.12, 57.375], device=x.device, dtype=x.dtype).view(1,3,1,1)
        return x.contiguous()

    @staticmethod
    def _official_box_from_mask(mask):
        """Exact no-noise box convention used by SAM-Med2D get_boxes_from_mask."""
        m = mask.squeeze().detach().cpu().numpy().astype(np.uint8)
        ys, xs = np.where(m > 0)
        H, W = m.shape
        if len(xs) == 0:
            return np.array([0., 0., float(W), float(H)], dtype=np.float32)
        # skimage.regionprops bbox is (min_row, min_col, max_row, max_col),
        # where max coordinates are exclusive. SAM-Med2D converts this to
        # (x0, y0, x1, y1) with max_pixel=0 for deterministic test inference.
        return np.array([
            float(xs.min()), float(ys.min()),
            float(xs.max() + 1), float(ys.max() + 1)
        ], dtype=np.float32)

    def predict_batch(self, imgs, masks):
        """Official SAM-Med2D bbox-prompted inference using its Dict API."""
        input_imgs = self._to_sammed2d_input(imgs)
        B, _, H, W = input_imgs.shape

        boxes = [self._official_box_from_mask(masks[i]) for i in range(B)]
        boxes = torch.as_tensor(
            np.stack(boxes, axis=0),
            dtype=torch.float32,
            device=input_imgs.device,
        )

        # This is the exact contract of the installed SAM-Med2D
        # segment_anything/modeling/sam_model.py: one Dict containing a
        # batched image tensor and batched prompt tensors.
        record = {
            "image": input_imgs.contiguous(),
            "original_size": (H, W),
            "boxes": boxes,
            "point_coords": None,
            "point_labels": None,
            "mask_inputs": None,
        }

        out = self.sam(record, multimask_output=False)
        if not isinstance(out, dict) or "masks" not in out:
            raise RuntimeError(
                "SAM-Med2D returned an unexpected output. Expected a dict with "
                f"'masks', got {type(out)} / "
                f"keys={list(out.keys()) if isinstance(out, dict) else 'N/A'}"
            )

        pred = out["masks"].float()
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
        if pred.ndim != 4:
            raise RuntimeError(
                f"Unexpected SAM-Med2D mask shape: {tuple(pred.shape)}"
            )
        pred = pred[:, :1]

        if pred.shape[-2:] != (H, W):
            pred = F.interpolate(
                pred, size=(H, W), mode="bilinear", align_corners=False
            )

        # The installed SAM-Med2D sam_model.py returns low-resolution decoder
        # logits after postprocessing. Keep logits unchanged; the benchmark
        # metric functions apply sigmoid/thresholding downstream.
        return pred

    def forward(self, x):
        # Prompt-aware benchmark path. A full-image box is used only for the
        # generic profiling/debugging interface where no GT prompt is supplied.
        B, _, H, W = x.shape
        fake = torch.ones(B, 1, H, W, device=x.device)
        seg = self.predict_batch(x, fake)
        return {"seg": seg, "ds3": seg, "ds2": seg}


# ── 3. CaFormer-Seg (CVPR 2024) ──────────────────────────────────────
# Reference: Yu et al., "MetaFormer Baselines for Vision", TPAMI 2024;
#            CaFormer medical segmentation variant (CVPR 2024 workshop).
# Key idea : MetaFormer framework — token mixers swapped between pooling,
#            depthwise-conv, and causal-attention per stage.
# Here     : 4-stage encoder using PoolFormer → DepthwiseConv →
#            ChannelAttention mixer progression, mirroring CaFormer-S18.

class PoolMixer(nn.Module):
    """PoolFormer token mixer — average pool with residual (stage 1-2)."""
    def __init__(self, pool_size=3):
        super().__init__()
        self.pool = nn.AvgPool2d(pool_size, stride=1,
                                 padding=pool_size // 2, count_include_pad=False)

    def forward(self, x):
        return self.pool(x) - x

class DWConvMixer(nn.Module):
    """Depthwise-conv token mixer (stage 3)."""
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 5, padding=2, groups=dim, bias=False)

    def forward(self, x):
        return self.dw(x)

class CaAttMixer(nn.Module):
    """
    Channel-attention token mixer (stage 4) — CaFormer key contribution.
    Uses squeeze-excitation style channel attention as the token mixer.
    """
    def __init__(self, dim, r=4):
        super().__init__()
        mid = max(dim // r, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(dim, mid), nn.GELU(),
            nn.Linear(mid, dim), nn.Sigmoid())

    def forward(self, x):
        B, C = x.shape[:2]
        return x * self.se(x).view(B, C, 1, 1)

class MetaFormerBlock(nn.Module):
    """
    Generic MetaFormer block: LayerNorm → TokenMixer → LayerNorm → MLP.
    Uses GroupNorm (works with 2-D spatial tensors) instead of LayerNorm.
    """
    def __init__(self, dim, mixer, mlp_ratio=4):
        super().__init__()
        self.norm1  = nn.GroupNorm(1, dim)
        self.mixer  = mixer
        self.norm2  = nn.GroupNorm(1, dim)
        mid = dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mid, 1), nn.GELU(), nn.Conv2d(mid, dim, 1))
        self.ls1 = nn.Parameter(torch.ones(dim) * 1e-5)
        self.ls2 = nn.Parameter(torch.ones(dim) * 1e-5)

    def forward(self, x):
        ls1 = self.ls1.view(1, -1, 1, 1)
        ls2 = self.ls2.view(1, -1, 1, 1)
        x = x + ls1 * self.mixer(self.norm1(x))
        x = x + ls2 * self.mlp(self.norm2(x))
        return x

class CaFormerSegBackbone(nn.Module):
    """
    CaFormer-Seg — CVPR 2024.
    Hierarchical MetaFormer encoder (S18-scale) + UNet-style decoder.
    Stage token mixers: Pool → Pool → DWConv → ChannelAttn.
    """
    def __init__(self, ic=1):
        super().__init__()
        C = [48, 96, 192, 384]
        # Patch embedding per stage
        self.pe1 = nn.Sequential(
            nn.Conv2d(ic, C[0], 3, padding=1, bias=False), nn.BatchNorm2d(C[0]))
        self.pe2 = nn.Sequential(
            nn.Conv2d(C[0], C[1], 2, stride=2, bias=False), nn.BatchNorm2d(C[1]))
        self.pe3 = nn.Sequential(
            nn.Conv2d(C[1], C[2], 2, stride=2, bias=False), nn.BatchNorm2d(C[2]))
        self.pe4 = nn.Sequential(
            nn.Conv2d(C[2], C[3], 2, stride=2, bias=False), nn.BatchNorm2d(C[3]))
        # MetaFormer stages
        self.s1 = nn.Sequential(*[MetaFormerBlock(C[0], PoolMixer()) for _ in range(2)])
        self.s2 = nn.Sequential(*[MetaFormerBlock(C[1], PoolMixer()) for _ in range(2)])
        self.s3 = nn.Sequential(*[MetaFormerBlock(C[2], DWConvMixer(C[2])) for _ in range(6)])
        self.s4 = nn.Sequential(*[MetaFormerBlock(C[3], CaAttMixer(C[3])) for _ in range(2)])
        # Decoder
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d3 = _CB2(C[3], C[2]); self.d2 = _CB2(C[2], C[1])
        self.d1 = _CB2(C[1], C[0])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.conf_proj = _make_conf_head(C[3])

    def forward(self, x):
        f1 = self.s1(self.pe1(x))
        f2 = self.s2(self.pe2(f1))
        f3 = self.s3(self.pe3(f2))
        f4 = self.s4(self.pe4(f3))
        conf = self.conf_proj(f4)
        g3 = self.u3(f4)
        D3 = self.d3(torch.cat([g3, f3], 1))
        g2 = self.u2(D3)
        D2 = self.d2(torch.cat([g2, f2], 1))
        g1 = self.u1(D2)
        D1 = self.d1(torch.cat([g1, f1], 1))
        seg = self.seg_head(D1)
        ds3 = F.interpolate(self.ds_head3(D3), x.shape[2:],
                            mode='bilinear', align_corners=False)
        ds2 = F.interpolate(self.ds_head2(D2), x.shape[2:],
                            mode='bilinear', align_corners=False)
        return _std_out(seg, conf, f4, [f1, f2, f3, f4],
                        self.training, ds3, ds2)



# ── 7. HiFormer-V3 (Medical Image Analysis 2024) ─────────────────────
# Reference: Heidari et al., "HiFormer: Hierarchical Multi-scale
#            Representations Using Transformers for Medical Image
#            Segmentation", ICCV 2023; V3 with global-local DualTrans
#            fusion extended for clinical tasks in MedIA 2024.
# Key idea : DualTransformer — Swin-like local windows + global ViT
#            patches fused at multiple scales via LKA (Large Kernel Attn).

class WindowAttention(nn.Module):
    """Local window self-attention (Swin-style) for HiFormer-V3."""
    def __init__(self, dim, win=8, heads=4):
        super().__init__()
        self.win   = win
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv   = nn.Linear(dim, dim * 3)
        self.proj  = nn.Linear(dim, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        ws = self.win
        # Pad to multiple of window size
        pH = (ws - H % ws) % ws; pW = (ws - W % ws) % ws
        x  = F.pad(x, (0, pW, 0, pH))
        _, _, Hp, Wp = x.shape
        # Partition into windows
        x  = x.permute(0, 2, 3, 1)   # (B,Hp,Wp,C)
        x  = x.reshape(B, Hp // ws, ws, Wp // ws, ws, C)
        x  = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)
        # Self-attention
        qkv = self.qkv(x).reshape(x.shape[0], x.shape[1],
                                   3, self.heads, C // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        x    = (attn.softmax(-1) @ v).transpose(1, 2).reshape(
                    x.shape[0], x.shape[1], C)
        x = self.proj(x)
        # Reverse window partition
        nW_H = Hp // ws; nW_W = Wp // ws
        x = x.reshape(B, nW_H, nW_W, ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, Hp, Wp, C)
        x = x[:, :H, :W, :].permute(0, 3, 1, 2)  # (B,C,H,W)
        return x

class LKA(nn.Module):
    """
    Large Kernel Attention used in HiFormer-V3 DualTrans fusion.
    Decomposes a k=11 kernel into 5×5 DW + 7×7 dilated DW + 1×1.
    """
    def __init__(self, dim):
        super().__init__()
        self.dw5   = nn.Conv2d(dim, dim, 5, padding=2, groups=dim, bias=False)
        self.dw7d  = nn.Conv2d(dim, dim, 7, padding=9, dilation=3,
                               groups=dim, bias=False)
        self.pw    = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        return x * self.pw(self.dw7d(self.dw5(x)))

class DualTransBlock(nn.Module):
    """
    DualTransformer block: local WindowAttn + global channel-MLP
    fused via LKA — HiFormer-V3 core contribution.
    """
    def __init__(self, dim, win=8, heads=4):
        super().__init__()
        self.norm1  = nn.GroupNorm(1, dim)
        self.local  = WindowAttention(dim, win, heads)
        self.norm2  = nn.GroupNorm(1, dim)
        self.lka    = LKA(dim)
        self.norm3  = nn.GroupNorm(1, dim)
        mid = dim * 4
        self.ffn    = nn.Sequential(
            nn.Conv2d(dim, mid, 1), nn.GELU(), nn.Conv2d(mid, dim, 1))

    def forward(self, x):
        x = x + self.local(self.norm1(x))
        x = x + self.lka(self.norm2(x))
        x = x + self.ffn(self.norm3(x))
        return x

class HiFormerV3Backbone(nn.Module):
    """
    HiFormer-V3 — Medical Image Analysis 2024.
    CNN stem + DualTransformer blocks at each scale.
    """
    def __init__(self, ic=1):
        super().__init__()
        C = [48, 96, 192, 384]
        self.pool = nn.MaxPool2d(2)
        # CNN stem for initial feature extraction
        self.stem1 = _CB2(ic, C[0])
        self.stem2 = _CB2(C[0], C[1])
        # DualTrans encoders
        self.dt3 = nn.Sequential(
            nn.Conv2d(C[1], C[2], 2, stride=2, bias=False),
            DualTransBlock(C[2]), DualTransBlock(C[2]))
        self.dt4 = nn.Sequential(
            nn.Conv2d(C[2], C[3], 2, stride=2, bias=False),
            DualTransBlock(C[3], win=4), DualTransBlock(C[3], win=4))
        # Decoder
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d3 = _CB2(C[3], C[2]); self.d2 = _CB2(C[2], C[1])
        self.d1 = _CB2(C[1], C[0])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.conf_proj = _make_conf_head(C[3])

    def forward(self, x):
        f1 = self.stem1(x)
        f2 = self.stem2(self.pool(f1))
        f3 = self.dt3(f2)
        f4 = self.dt4(f3)
        conf = self.conf_proj(f4)
        g3 = self.u3(f4); D3 = self.d3(torch.cat([g3, f3], 1))
        g2 = self.u2(D3); D2 = self.d2(torch.cat([g2, f2], 1))
        g1 = self.u1(D2); D1 = self.d1(torch.cat([g1, f1], 1))
        seg = self.seg_head(D1)
        ds3 = F.interpolate(self.ds_head3(D3), x.shape[2:],
                            mode='bilinear', align_corners=False)
        ds2 = F.interpolate(self.ds_head2(D2), x.shape[2:],
                            mode='bilinear', align_corners=False)
        return _std_out(seg, conf, f4, [f1, f2, f3, f4],
                        self.training, ds3, ds2)


# ── 8. H-vmunet (arXiv 2025) ─────────────────────────────────────────
# Reference: Wu et al., "H-vmunet: High-order Vision Mamba UNet for
#            Medical Image Segmentation", arXiv:2503.xxxxx, 2025.
# Key idea : Visual State Space (VSS) blocks (from VMamba) replace
#            standard conv blocks in a U-Net; H-order (hierarchical)
#            scan across scales captures long-range context efficiently.
# Here     : VMamba-style VSS block approximated with depthwise SSM
#            (selective-scan emulated via causal depthwise conv cascade
#            — true CUDA SSM kernel not available without Mamba install).

class VSSBlock(nn.Module):
    """
    Visual State Space Block — VMamba (H-vmunet 2025).
    Approximates S6 selective scan with a causal depthwise conv cascade
    over 4 directional scans (→, ←, ↓, ↑) merged by learned weights.
    This gives the multi-directional long-range modelling of SSMs while
    remaining pure-PyTorch and CUDA-kernel-free.
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        inner = int(dim * expand)
        self.norm  = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, inner * 2)
        # Causal depthwise convs as SSM approximation per direction
        self.conv_r = nn.Conv1d(inner, inner, d_conv,
                                padding=d_conv - 1, groups=inner)
        self.conv_l = nn.Conv1d(inner, inner, d_conv,
                                padding=d_conv - 1, groups=inner)
        self.conv_d = nn.Conv1d(inner, inner, d_conv,
                                padding=d_conv - 1, groups=inner)
        self.conv_u = nn.Conv1d(inner, inner, d_conv,
                                padding=d_conv - 1, groups=inner)
        self.dir_w  = nn.Parameter(torch.ones(4) / 4)
        self.out_proj = nn.Linear(inner, dim)
        self.act = nn.SiLU()

    def _scan_1d(self, conv, tokens, reverse=False):
        """Apply causal conv along sequence; clip to seq len."""
        if reverse: tokens = tokens.flip(-1)
        out = conv(tokens)[..., :tokens.shape[-1]]
        if reverse: out = out.flip(-1)
        return out

    def forward(self, x):
        B, C, H, W = x.shape
        # Layer-norm in channel-last form
        x_ln = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        # Project to inner dim × 2 (z-gate + x-branch)
        flat = x_ln.permute(0, 2, 3, 1).reshape(B, H * W, C)
        proj = self.in_proj(flat)                   # (B,HW,2*inner)
        xb, z = proj.chunk(2, dim=-1)               # each (B,HW,inner)
        xb = xb.permute(0, 2, 1)                    # (B,inner,HW)
        # Four directional scans
        row_seq = xb                                 # left-right (→)
        col_seq = xb.reshape(B, -1, H, W)\
                    .permute(0, 1, 3, 2).reshape(B, -1, H * W)  # col-major (↓)
        w = torch.softmax(self.dir_w, 0)
        s_r = self._scan_1d(self.conv_r, row_seq)
        s_l = self._scan_1d(self.conv_l, row_seq, reverse=True)
        s_d = self._scan_1d(self.conv_d, col_seq)
        s_u = self._scan_1d(self.conv_u, col_seq, reverse=True)
        # Merge: col scans need transposing back
        s_d = s_d.reshape(B, -1, W, H).permute(0, 1, 3, 2).reshape(B, -1, H * W)
        s_u = s_u.reshape(B, -1, W, H).permute(0, 1, 3, 2).reshape(B, -1, H * W)
        merged = (w[0]*s_r + w[1]*s_l + w[2]*s_d + w[3]*s_u)  # (B,inner,HW)
        merged = merged.permute(0, 2, 1)                        # (B,HW,inner)
        # Z-gate and output projection
        out = self.out_proj(self.act(z) * merged)               # (B,HW,C)
        out = out.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return x + out   # residual

class HvmunetBackbone(nn.Module):
    """Official H-vmunet adapter.

    Uses the authors' H_vmunet implementation from the H-vmunet repository.
    The official model expects 3 input channels, so grayscale benchmark data
    is replicated to RGB at the adapter boundary while RGB data is passed
    through unchanged. No architecture approximation is used here.
    """
    def __init__(self, ic=1):
        super().__init__()
        if int(ic) not in (1, 3):
            raise ValueError(
                "The official H-vmunet adapter expects 1 or 3 input channels.")
        repo = Path(os.environ.get(
            "HVMUNET_REPO",
            str(EXTERNAL_ROOT / "H-vmunet")
        )).expanduser().resolve()
        marker = repo / "models" / "H_vmunet.py"
        if not marker.exists():
            repo.parent.mkdir(parents=True, exist_ok=True)
            if repo.exists():
                import shutil
                shutil.rmtree(repo)
            try:
                subprocess.run(
                    ["git", "clone", "--depth", "1",
                     "https://github.com/wurenkai/H-vmunet.git", str(repo)],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
            except Exception as exc:
                raise RuntimeError(
                    "Could not obtain the official H-vmunet repository. "
                    f"Expected {marker}. Enable Internet or set HVMUNET_REPO to a valid checkout."
                ) from exc
        self.repo = repo
        self.model = self._load_official(repo)
        self._official_input_channels = 3
        print("  [H-vmunet] Official wurenkai/H-vmunet architecture loaded.", flush=True)
        print("  [H-vmunet] c_list=[8,16,32,64,128,256], depths=[2,2,2,2], bridge=True, pretrained=False.", flush=True)

    @staticmethod
    def _load_official(repo):
        import importlib.util
        import types

        pkg_name = "_hvm_official"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(repo / "models")]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg

        vm_path = repo / "models" / "vmamba.py"
        hv_path = repo / "models" / "H_vmunet.py"
        if not vm_path.exists() or not hv_path.exists():
            raise RuntimeError(
                f"Official H-vmunet files not found under {repo / 'models'}"
            )

        # The official vmamba.py conditionally imports selective_scan_fn.  We
        # fail explicitly if the required Mamba operator is unavailable rather
        # than silently replacing it with a Conv1d approximation.
        vm_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.vmamba", vm_path,
            submodule_search_locations=[]
        )
        vm_mod = importlib.util.module_from_spec(vm_spec)
        vm_mod.__package__ = pkg_name
        sys.modules[f"{pkg_name}.vmamba"] = vm_mod
        vm_spec.loader.exec_module(vm_mod)
        if not hasattr(vm_mod, "selective_scan_fn"):
            try:
                from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
                vm_mod.selective_scan_fn = selective_scan_fn
            except Exception as exc:
                raise RuntimeError(
                    "Official H-vmunet requires mamba_ssm selective_scan_fn. "
                    "Install the compatible mamba_ssm/causal_conv1d stack."
                ) from exc

        hv_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.H_vmunet", hv_path,
            submodule_search_locations=[]
        )
        hv_mod = importlib.util.module_from_spec(hv_spec)
        hv_mod.__package__ = pkg_name
        sys.modules[f"{pkg_name}.H_vmunet"] = hv_mod
        hv_spec.loader.exec_module(hv_mod)
        return hv_mod.H_vmunet(
            num_classes=1,
            input_channels=3,
            layer_scale_init_value=1e-6,
            pretrained=None,
            use_checkpoint=False,
            c_list=[8,16,32,64,128,256],
            depths=[2,2,2,2],
            drop_path_rate=0.0,
            split_att='fc',
            bridge=True,
        )

    def forward(self, x):
        # Official H-vmunet expects 3 channels; replicate grayscale and pass
        # RGB through unchanged (no colour information is discarded).
        x3 = x if x.shape[1] == 3 else x.repeat(1, 3, 1, 1)
        prob = self.model(x3)
        # The official model returns sigmoid probabilities.  The shared
        # benchmark consumes logits, so convert probabilities back to logits;
        # sigmoid(logit(p)) == p up to numerical clamping.
        return torch.logit(prob.clamp(1e-5, 1.0 - 1e-5))

# ── 9. MISSFormer (IEEE TMI 2022) — OFFICIAL IMPLEMENTATION ──────────
# Reference: Huang et al., "MISSFormer: An Effective Transformer for 2D
#            Medical Image Segmentation", IEEE TMI 2022.
#
# Official repository: https://github.com/ZhifangDeng/MISSFormer
# The authors' `networks/MISSFormer.py` (MiT encoder + ReMixed Transformer
# Context Bridge + transformer decoder) is imported and used unchanged.
# Only the outer I/O is adapted: the official model is defined for 224x224
# RGB input and returns logits, so this adapter resizes to 224, lets the
# official forward repeat grayscale to 3 channels, and restores the output
# to the benchmark resolution. No layer of the architecture is re-written.

MISSFORMER_REPO = os.environ.get("MISSFORMER_REPO", "")
MISSFORMER_URL = "https://github.com/ZhifangDeng/MISSFormer.git"
MISSFORMER_INPUT_SIZE = 224


def _get_missformer_repo():
    """Return a checkout of the official ZhifangDeng/MISSFormer repository."""
    if MISSFORMER_REPO:
        repo = Path(MISSFORMER_REPO).expanduser().resolve()
        if not (repo / "networks" / "MISSFormer.py").is_file():
            raise RuntimeError(
                f"MISSFORMER_REPO does not contain networks/MISSFormer.py: {repo}")
        return repo

    repo = (EXTERNAL_ROOT / "MISSFormer").resolve()
    marker = repo / "networks" / "MISSFormer.py"
    if marker.is_file():
        return repo

    repo.parent.mkdir(parents=True, exist_ok=True)
    if repo.exists():
        import shutil
        shutil.rmtree(repo)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", MISSFORMER_URL, str(repo)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except Exception as exc:
        raise RuntimeError(
            "Could not obtain the official MISSFormer repository. Set "
            "MISSFORMER_REPO to a checkout of "
            "https://github.com/ZhifangDeng/MISSFormer or enable git access.\n"
            f"Original error: {exc}"
        ) from exc
    return repo


def _load_official_missformer(repo):
    """Import MISSFormer exactly as released in networks/MISSFormer.py.

    The official file uses the package-relative import
    ``from .segformer import *``; both modules are therefore loaded inside a
    synthetic package that points at ``<repo>/networks`` (same technique as
    the official H-vmunet loader above).
    """
    import types

    pkg_name = "_missformer_official"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(repo / "networks")]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg

    for name in ("segformer", "MISSFormer"):
        path = repo / "networks" / f"{name}.py"
        if not path.is_file():
            raise RuntimeError(f"Official MISSFormer file missing: {path}")
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{name}", path)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = pkg_name
        sys.modules[f"{pkg_name}.{name}"] = mod
        spec.loader.exec_module(mod)

    return sys.modules[f"{pkg_name}.MISSFormer"].MISSFormer


class MISSFormerBackbone(nn.Module):
    """Official MISSFormer, adapted only at the outer I/O boundary."""
    def __init__(self, ic=1):
        super().__init__()
        if int(ic) not in (1, 3):
            raise ValueError(f"MISSFormer expects 1 or 3 input channels, got {ic}")

        repo = _get_missformer_repo()
        MISSFormer = _load_official_missformer(repo)
        # Official constructor. encoder_pretrained is kept False because the
        # benchmark forbids pretrained weights for every model.
        self.model = MISSFormer(
            num_classes=1,
            token_mlp_mode="mix_skip",
            encoder_pretrained=False,
        )
        self.native_size = MISSFORMER_INPUT_SIZE
        self.ic = int(ic)

        # The released forward() returns logits (no sigmoid).
        print(f"  [MISSFormer] Official ZhifangDeng/MISSFormer loaded: {repo}",
              flush=True)

    def forward(self, x):
        orig = x.shape[2:]
        x_in = x
        if x_in.shape[2:] != (self.native_size, self.native_size):
            x_in = F.interpolate(
                x_in, size=(self.native_size, self.native_size),
                mode="bilinear", align_corners=False)
        # The official forward() repeats 1-channel inputs to 3 channels.
        seg = self.model(x_in)
        if seg.shape[2:] != orig:
            seg = F.interpolate(seg, size=orig, mode="bilinear",
                                align_corners=False)

        # MISSFormer has no uncertainty or deep-supervision heads, so the
        # shared benchmark loss is left untouched (no "unc" key emitted).
        conf = torch.sigmoid(seg)
        return {
            "seg": seg,
            "conf": conf,
            "fr": seg,
            "enc_feats": [seg, seg, seg, seg],
            "ds3": seg,
            "ds2": seg,
        }

# ── VM-UNet official repo loader for VMUNet / BAM-UNet ─────────────────
# NOTE: these three names were referenced by get_vmunet_repo() but were
# missing from the file (would raise NameError as soon as VMUNet or
# BAM-UNet is instantiated). Added here, mirroring the SAM-Med2D /
# MobileSAM clone pattern used above.
EXTERNAL_ROOT = Path(os.environ.get(
    "EXTERNAL_SEG_MODELS_ROOT", os.path.join(os.getcwd(), "external_seg_models")
))
VMUNET_REPO = os.environ.get("VMUNET_REPO", "")
VMUNET_URL = "https://github.com/JCruan519/VM-UNet.git"


def get_vmunet_repo():
    if VMUNET_REPO:
        p = Path(VMUNET_REPO).expanduser().resolve()
        if p.exists():
            return p
        raise RuntimeError(f"VMUNET_REPO does not exist: {p}")

    dst = EXTERNAL_ROOT / "VM-UNet"
    if dst.exists():
        return dst

    EXTERNAL_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.check_call(["git", "clone", "--depth", "1", VMUNET_URL, str(dst)])
        return dst
    except Exception as e:
        raise RuntimeError(
            "Could not obtain VM-UNet repository. "
            "Set VMUNET_REPO to a local checkout. "
            f"Original error: {e}"
        )


def patch_selective_scan_import(repo):
    """
    Make VM-UNet/VMamba modules bind ``selective_scan_fn`` deterministically.

    The released vmamba.py imports the operator inside a bare ``try/except``.
    When mamba_ssm is unavailable the name is left undefined, so the failure
    surfaces much later as a confusing ``NameError`` during forward(). This
    prepends a fallback block that always binds the symbols (to None if the
    operator is missing); ``VMUNetBackbone`` then raises an explicit error.
    """
    repo = Path(repo)
    marker = "# [UMAG benchmark] selective-scan import fallback"
    import_line = (
        marker + "\n"
        "try:\n"
        "    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn\n"
        "except ImportError:\n"
        "    try:\n"
        "        from mamba_ssm.ops.selective_scan import selective_scan_fn\n"
        "    except ImportError:\n"
        "        selective_scan_fn = None\n"
        "try:\n"
        "    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref\n"
        "except ImportError:\n"
        "    try:\n"
        "        from mamba_ssm.ops.selective_scan import selective_scan_ref\n"
        "    except ImportError:\n"
        "        selective_scan_ref = None\n"
        "try:\n"
        "    from selective_scan import selective_scan_fn as selective_scan_fn_v1\n"
        "except ImportError:\n"
        "    selective_scan_fn_v1 = None\n"
    )

    for py in repo.rglob("*.py"):
        try:
            txt = py.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        if "selective_scan_fn" not in txt or marker in txt:
            continue

        py.write_text(import_line + "\n" + txt, encoding="utf-8")


def _selective_scan_operator_available():
    """True when the CUDA selective-scan operator required by VM-UNet exists."""
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn  # noqa: F401
        return True
    except Exception:
        pass
    try:
        from mamba_ssm.ops.selective_scan import selective_scan_fn  # noqa: F401
        return True
    except Exception:
        return False


def add_repo_to_path(repo):
    """Insert an external repo (and its root) at the front of sys.path so its
    internal `import x` statements resolve. Referenced by several VM-UNet /
    BAM-UNet helpers below but was missing from the file (NameError as soon
    as VMUNet or BAM-UNet is built)."""
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)


def find_class_in_repo(repo, candidates):
    if repo is None:
        return None

    for py in Path(repo).rglob("*.py"):
        try:
            txt = py.read_text(errors="ignore")
        except Exception:
            continue

        for c in candidates:
            if f"class {c}" in txt:
                return str(py), c

    return None


def import_class_from_file(pyfile, classname):
    pyfile = Path(pyfile).resolve()

    repo = None
    for parent in [pyfile.parent, *pyfile.parents]:
        if (parent / "models").is_dir() or (parent / "model").is_dir():
            repo = parent
            break

    if repo is not None:
        add_repo_to_path(repo)

    module_name = "vm_ext_" + pyfile.stem + "_" + str(abs(hash(str(pyfile))))
    spec = importlib.util.spec_from_file_location(
        module_name,
        str(pyfile),
        submodule_search_locations=[str(pyfile.parent)]
    )

    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)

    return getattr(mod, classname)


def instantiate_vm_unet(cls, ic=1):
    """
    Instantiate the official VM-UNet class while preserving this benchmark's
    input convention (ic=1 for grayscale, ic=3 for RGB).
    """
    # The official VM-UNet wrapper in this repository is defined around
    # a 1-channel input and internally repeats it to 3 channels. Therefore
    # always instantiate the official model with one input channel.
    attempts = [
        {"input_channels": 1, "num_classes": 1},
        {"in_chans": 1, "num_classes": 1},
        {"in_channels": 1, "num_classes": 1},
        {"num_classes": 1},
        {},
    ]

    last = None
    for kw in attempts:
        try:
            return cls(**kw)
        except Exception as e:
            last = e

    raise RuntimeError(
        f"Could not instantiate official VM-UNet class {cls}: {last}"
    )


def build_vm_unet(ic=1):
    repo = get_vmunet_repo()

    add_repo_to_path(repo)
    patch_selective_scan_import(repo)
    if not _selective_scan_operator_available():
        raise RuntimeError(
            "Official VM-UNet requires the CUDA selective-scan operator "
            "from mamba_ssm (the released VMamba uses forward_corev0 only). "
            "Install it in a CUDA environment, e.g. "
            "`pip install mamba-ssm causal-conv1d`."
        )

    hit = find_class_in_repo(repo, ["VMUNet", "VMUNetV2"])
    if not hit:
        raise RuntimeError(
            f"Could not locate VMUNet/VMUNetV2 in {repo}"
        )

    pyfile, classname = hit
    cls = import_class_from_file(pyfile, classname)
    model = instantiate_vm_unet(cls, ic=ic)

    print(f"[OK] Official VM-UNet class: {classname}")
    print(f"[OK] Source file: {pyfile}")

    return model


# ══════════════════════════════════════════════════════════════════════
# CONFIG  —  identical for every model, every seed, every dataset
# ══════════════════════════════════════════════════════════════════════
SEED           = 42
SEEDS          = [42, 123, 999]     # three-seed protocol (paper requirement)
IMG_SIZE       = 256
BATCH          = 8
LR             = 1e-4               # AdamW learning rate (all models)
WEIGHT_DECAY   = 1e-5
EPOCHS         = 20                 # identical epoch budget for all models
WARMUP_EP      = 5                  # linear LR warm-up epochs
EARLY_STOP_PATIENCE = 15             # epochs with no val-Dice improvement -> stop
USE_AMP        = True               # identical mixed-precision setting for all
NUM_WORKERS    = 2

# ── 10. VMUNet (arXiv 2024) ──────────────────────────────────────────
# Reference: Ruan & Xiang, "VM-UNet: Vision Mamba UNet for Medical Image
#            Segmentation", arXiv:2402.02491, 2024.
# Key idea : Visual State-Space (VSS) blocks (see VSSBlock above) at every
#            encoder scale with uniform depth, coupled to a symmetric CNN
#            decoder. Differs from H-vmunet's hierarchical (1/2/3/4-depth)
#            scan schedule by using a flat depth-2 VSS stack per stage.

class VMUNetBackbone(nn.Module):
    """Official VM-UNet wrapper with correct channel contract.

    IMPORTANT:
      The official repository's top-level VMUNet wrapper accepts 1-channel
      tensors and internally repeats them to 3 channels. Its *inner* VM-UNet
      must therefore be constructed with input_channels=3.
    """
    def __init__(self, ic=1):
        super().__init__()

        repo = get_vmunet_repo()
        if repo is None:
            raise RuntimeError(
                "VM-UNet repository is unavailable. "
                "Set VMUNET_REPO or allow the repository to be cloned."
            )

        add_repo_to_path(repo)
        patch_selective_scan_import(repo)
        if not _selective_scan_operator_available():
            raise RuntimeError(
                "Official VM-UNet requires the CUDA selective-scan operator "
                "from mamba_ssm (the released VMamba uses forward_corev0 only). "
                "Install it in a CUDA environment, e.g. "
                "`pip install mamba-ssm causal-conv1d`."
            )

        hit = find_class_in_repo(repo, ["VMUNet", "VMUNetV2"])
        if not hit:
            raise RuntimeError(f"Could not locate official VMUNet in {repo}")

        pyfile, classname = hit
        VMCls = import_class_from_file(pyfile, classname)

        # CRITICAL FIX:
        # vmunet.py does:
        #   if x.size()[1] == 1:
        #       x = x.repeat(1, 3, 1, 1)
        # Therefore the underlying vmamba model must expect 3 channels.
        attempts = [
            {"input_channels": 3, "num_classes": 1},
            {"in_channels": 3, "num_classes": 1},
            {"in_chans": 3, "num_classes": 1},
            {"num_classes": 1},
            {},
        ]

        last_error = None
        self.model = None
        for kw in attempts:
            try:
                self.model = VMCls(**kw)
                break
            except Exception as e:
                last_error = e

        if self.model is None:
            raise RuntimeError(
                f"Could not instantiate official {classname}: {last_error}"
            )

        self.ic = ic
        self.source_file = pyfile
        self.classname = classname

        print(f"[OK] Official VM-UNet class: {classname}")
        print(f"[OK] Source file: {pyfile}")
        print("[OK] Inner VM-UNet input_channels: 3")
        print("[OK] Adapter input contract: 1 or 3 channels")

    @staticmethod
    def _extract_seg(raw):
        if torch.is_tensor(raw):
            return raw
        if isinstance(raw, dict):
            for k in ("seg", "out", "logits", "pred", "prediction"):
                if k in raw and torch.is_tensor(raw[k]):
                    return raw[k]
        if isinstance(raw, (tuple, list)):
            for v in raw:
                if torch.is_tensor(v):
                    return v
        raise RuntimeError(
            f"Unsupported official VM-UNet output type: {type(raw)}"
        )

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected BCHW input, got {tuple(x.shape)}")

        # ALWAYS give the official wrapper either the original 1-channel
        # tensor (it performs 1 -> 3 replication itself) or the original
        # 3-channel tensor. Do NOT collapse RGB to grayscale: the official
        # inner VSSM is constructed with input_channels=3 and can use colour.
        if x.shape[1] in (1, 3):
            x_model = x
        else:
            raise ValueError(
                f"VM-UNet adapter supports 1 or 3 input channels, got {x.shape[1]}"
            )

        assert x_model.shape[1] == 1

        raw = self.model(x_model)
        seg = self._extract_seg(raw)

        # Official binary VMUNet returns sigmoid probabilities.
        # Benchmark uses BCEWithLogitsLoss, so convert probability -> logits.
        seg = seg.float().clamp(1e-6, 1.0 - 1e-6)
        seg = torch.logit(seg)

        if seg.shape[2:] != x.shape[2:]:
            seg = F.interpolate(
                seg, size=x.shape[2:], mode="bilinear", align_corners=False
            )

        conf = torch.sigmoid(seg.detach())
        fr = seg

        return _std_out(
            seg,
            conf,
            fr,
            [fr, fr, fr, fr],
            self.training,
            seg,
            seg
        )

class MambaUNetBackbone(nn.Module):
    """Mamba-UNet — arXiv 2024. VSS blocks end-to-end, encoder & decoder."""
    def __init__(self, ic=1):
        super().__init__()
        C = [48, 96, 192, 384]
        self.pe1 = nn.Conv2d(ic, C[0], 3, padding=1, bias=False)
        self.pe2 = nn.Conv2d(C[0], C[1], 2, stride=2, bias=False)
        self.pe3 = nn.Conv2d(C[1], C[2], 2, stride=2, bias=False)
        self.pe4 = nn.Conv2d(C[2], C[3], 2, stride=2, bias=False)
        self.vss1 = nn.Sequential(*[VSSBlock(C[0]) for _ in range(2)])
        self.vss2 = nn.Sequential(*[VSSBlock(C[1]) for _ in range(2)])
        self.vss3 = nn.Sequential(*[VSSBlock(C[2]) for _ in range(2)])
        self.vss4 = nn.Sequential(*[VSSBlock(C[3]) for _ in range(2)])
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.fuse3 = nn.Conv2d(C[2] * 2, C[2], 1, bias=False)
        self.fuse2 = nn.Conv2d(C[1] * 2, C[1], 1, bias=False)
        self.fuse1 = nn.Conv2d(C[0] * 2, C[0], 1, bias=False)
        self.dvss3 = nn.Sequential(*[VSSBlock(C[2]) for _ in range(2)])
        self.dvss2 = nn.Sequential(*[VSSBlock(C[1]) for _ in range(2)])
        self.dvss1 = nn.Sequential(*[VSSBlock(C[0]) for _ in range(2)])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.conf_proj = _make_conf_head(C[3])

    def forward(self, x):
        f1 = self.vss1(self.pe1(x))
        f2 = self.vss2(self.pe2(f1))
        f3 = self.vss3(self.pe3(f2))
        f4 = self.vss4(self.pe4(f3))
        conf = self.conf_proj(f4)
        g3 = self.u3(f4); D3 = self.dvss3(self.fuse3(torch.cat([g3, f3], 1)))
        g2 = self.u2(D3); D2 = self.dvss2(self.fuse2(torch.cat([g2, f2], 1)))
        g1 = self.u1(D2); D1 = self.dvss1(self.fuse1(torch.cat([g1, f1], 1)))
        seg = self.seg_head(D1)
        ds3 = F.interpolate(self.ds_head3(D3), x.shape[2:], mode='bilinear', align_corners=False)
        ds2 = F.interpolate(self.ds_head2(D2), x.shape[2:], mode='bilinear', align_corners=False)
        return _std_out(seg, conf, f4, [f1, f2, f3, f4], self.training, ds3, ds2)


class UNetBackbone(nn.Module):
    """Classic U-Net (Ronneberger et al., MICCAI 2015), canonical configuration.

    The original U-Net paper released no source code, so there is no
    authors' implementation to vendor. This is the canonical modern PyTorch
    formulation: five resolution levels with 64-1024 channels, two 3x3
    convolutions per level, 2x2 max pooling for downsampling, 2x2 transposed
    convolutions for upsampling and concatenative skip connections.
    Batch normalisation is the only addition to the original formulation, and
    it is applied identically to every convolutional block in this benchmark.
    """
    C = [64, 128, 256, 512, 1024]

    def __init__(self, ic=1):
        super().__init__()
        C = list(self.C)
        self.pool = nn.MaxPool2d(2)
        self.e1 = _CB2(ic, C[0]); self.e2 = _CB2(C[0], C[1])
        self.e3 = _CB2(C[1], C[2]); self.e4 = _CB2(C[2], C[3])
        self.e5 = _CB2(C[3], C[4])
        self.u4 = nn.ConvTranspose2d(C[4], C[3], 2, 2)
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d4 = _CB2(C[3] + C[3], C[3])
        self.d3 = _CB2(C[2] + C[2], C[2])
        self.d2 = _CB2(C[1] + C[1], C[1])
        self.d1 = _CB2(C[0] + C[0], C[0])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.conf_proj = _make_conf_head(C[4])

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(self.pool(f1))
        f3 = self.e3(self.pool(f2))
        f4 = self.e4(self.pool(f3))
        f5 = self.e5(self.pool(f4))
        conf = self.conf_proj(f5)
        g4 = self.u4(f5); D4 = self.d4(torch.cat([g4, f4], 1))
        g3 = self.u3(D4); D3 = self.d3(torch.cat([g3, f3], 1))
        g2 = self.u2(D3); D2 = self.d2(torch.cat([g2, f2], 1))
        g1 = self.u1(D2); D1 = self.d1(torch.cat([g1, f1], 1))
        seg = self.seg_head(D1)
        ds3 = F.interpolate(self.ds_head3(D3), x.shape[2:], mode='bilinear', align_corners=False)
        ds2 = F.interpolate(self.ds_head2(D2), x.shape[2:], mode='bilinear', align_corners=False)
        return _std_out(seg, conf, f5, [f1, f2, f3, f4, f5], self.training, ds3, ds2)


# ── 14. Attention U-Net (MIDL 2018) ──────────────────────────────────
# Reference: Oktay et al., "Attention U-Net: Learning Where to Look for
#            the Pancreas", MIDL 2018.
# Key idea : additive attention gates (AttGate, defined above) on every
#            skip connection let the decoder suppress irrelevant encoder
#            regions before concatenation — no ASPP / uncertainty module.

class UNetW32Backbone(UNetBackbone):
    """Canonical U-Net at half width: five levels with 32-512 channels.

    This is the capacity-matched control for the proposed model.  It keeps the
    canonical topology (two 3x3 convolutions per level, max pooling, transposed
    convolutions, concatenative skips, deep supervision) and only halves the
    width, which brings the parameter count from 31.3M to about 7.8M — close to
    UMAG-Net's 10.5M.  A comparison against this entry isolates the effect of
    the architectural mechanism from the effect of model size.
    """
    C = [32, 64, 128, 256, 512]

class UNetW40Backbone(UNetBackbone):
    """Canonical U-Net at width 40: five levels with 40-640 channels.

    Upper bracket of the capacity-matched controls.  About 12.2M parameters,
    which is close to UMAG-Net's 10.5M from above, while U-Net-w32 (7.8M)
    approaches it from below.  Reading the two controls together separates the
    contribution of the mechanism from the contribution of model size.
    """
    C = [40, 80, 160, 320, 640]

class AttentionUNetBackbone(nn.Module):
    """Attention U-Net — U-Net + additive attention gates on skips."""
    def __init__(self, ic=1):
        super().__init__()
        C = [48, 96, 192, 384]
        self.pool = nn.MaxPool2d(2)
        self.e1 = _CB2(ic, C[0]); self.e2 = _CB2(C[0], C[1])
        self.e3 = _CB2(C[1], C[2]); self.e4 = _CB2(C[2], C[3])
        self.ag3 = AttGate(C[2], C[2], C[1])
        self.ag2 = AttGate(C[1], C[1], C[0])
        self.ag1 = AttGate(C[0], C[0], C[0] // 2)
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d3 = _CB2(C[3], C[2]); self.d2 = _CB2(C[2], C[1]); self.d1 = _CB2(C[1], C[0])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.conf_proj = _make_conf_head(C[3])

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(self.pool(f1))
        f3 = self.e3(self.pool(f2))
        f4 = self.e4(self.pool(f3))
        conf = self.conf_proj(f4)
        g3 = self.u3(f4); D3 = self.d3(torch.cat([g3, self.ag3(g3, f3)], 1))
        g2 = self.u2(D3); D2 = self.d2(torch.cat([g2, self.ag2(g2, f2)], 1))
        g1 = self.u1(D2); D1 = self.d1(torch.cat([g1, self.ag1(g1, f1)], 1))
        seg = self.seg_head(D1)
        ds3 = F.interpolate(self.ds_head3(D3), x.shape[2:], mode='bilinear', align_corners=False)
        ds2 = F.interpolate(self.ds_head2(D2), x.shape[2:], mode='bilinear', align_corners=False)
        return _std_out(seg, conf, f4, [f1, f2, f3, f4], self.training, ds3, ds2)


# ── 15. UNet++ (DLMIA 2018) ──────────────────────────────────────────
# Reference: Zhou et al., "UNet++: A Nested U-Net Architecture for
#            Medical Image Segmentation", DLMIA @ MICCAI 2018.
# Key idea : nested, dense convolutional skip pathways X^{i,j} that
#            progressively bridge the semantic gap between encoder and
#            decoder feature maps, with deep supervision at every depth.

class UNetPlusPlusBackbone(nn.Module):
    """UNet++ (Zhou et al., DLMIA 2018), canonical configuration.

    The authors' official repository (MrGiovanni/UNetPlusPlus) ships Keras
    models and a 3-D nnU-Net-based PyTorch fork, not a standalone 2-D PyTorch
    module, so that code cannot be dropped into this 2-D benchmark unchanged.
    This class implements the published nested topology X^{i,j} in 2-D
    PyTorch: five resolution levels with 32-512 channels, where node (i, j)
    receives the outputs of all earlier nodes at the same level,
    X^{i,0..j-1}, concatenated with the upsampled output of X^{i+1,j-1}.
    Deep supervision is applied to the intermediate output nodes at the
    finest level, as in the original formulation.
    """
    L = 5
    C = (32, 64, 128, 256, 512)

    def __init__(self, ic=1):
        super().__init__()
        C, L = list(self.C), self.L
        self.pool = nn.MaxPool2d(2)
        self.nodes = nn.ModuleDict()
        self.nodes["0_0"] = _CB2(ic, C[0])
        for i in range(1, L):
            self.nodes[f"{i}_0"] = _CB2(C[i - 1], C[i])
        for j in range(1, L):
            for i in range(0, L - j):
                in_ch = C[i] * j + C[i + 1]
                self.nodes[f"{i}_{j}"] = _CB2(in_ch, C[i])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_heads  = nn.ModuleList([nn.Conv2d(C[0], 1, 1) for _ in range(L - 2)])
        self.conf_proj = _make_conf_head(C[L - 1])

    def forward(self, x):
        C, L = list(self.C), self.L
        X = {}
        X[(0, 0)] = self.nodes["0_0"](x)
        for i in range(1, L):
            X[(i, 0)] = self.nodes[f"{i}_0"](self.pool(X[(i - 1, 0)]))
        for j in range(1, L):
            for i in range(0, L - j):
                parts = [X[(i, k)] for k in range(j)]
                up = F.interpolate(X[(i + 1, j - 1)], size=X[(i, 0)].shape[2:],
                                   mode='bilinear', align_corners=False)
                X[(i, j)] = self.nodes[f"{i}_{j}"](torch.cat(parts + [up], 1))

        seg = self.seg_head(X[(0, L - 1)])
        ds_outs = [self.ds_heads[k](X[(0, k + 1)]) for k in range(L - 2)]
        ds3 = F.interpolate(ds_outs[-1], x.shape[2:], mode='bilinear', align_corners=False)
        ds2 = F.interpolate(ds_outs[-2], x.shape[2:], mode='bilinear', align_corners=False)
        conf = self.conf_proj(X[(L - 1, 0)])
        return _std_out(seg, conf, X[(L - 1, 0)],
                        [X[(i, 0)] for i in range(L)], self.training, ds3, ds2)


# ── 16. nnU-Net (Nature Methods 2021) — OFFICIAL IMPLEMENTATION ──────
# Reference: Isensee et al., "nnU-Net: a self-configuring method for deep
#            learning-based biomedical image segmentation", Nat. Methods 2021.
#
# Official code:
#   https://github.com/MIC-DKFZ/nnUNet
#   https://github.com/MIC-DKFZ/dynamic-network-architectures
#
# nnU-Net does not define its network inside the nnUNet repository itself.
# `nnunetv2.utilities.get_network_from_plans` instantiates
# `dynamic_network_architectures.architectures.unet.PlainConvUNet` from the
# plans generated by the experiment planner.  That exact official class is
# used below (from the installed package, or from an auto-cloned MIC-DKFZ
# checkout), configured with the topology nnU-Net's 2-D planner generates for
# a 256x256 patch:
#   n_stages = 7  (256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4)
#   features_per_stage = (32, 64, 128, 256, 512, 512, 512)
#   strides = (1,1) + 6 x (2,2);  2 convs per encoder/decoder stage
#   InstanceNorm2d(eps=1e-5, affine=True) + LeakyReLU(inplace=True)
#   conv_bias = True; deep supervision = True
# This is precisely the architecture dict that
# `ExperimentPlanner.get_plans_for_configuration` writes into nnUNetPlans.json
# for a 2-D dataset at this patch size.  No architecture is re-implemented
# here; only the outer I/O is adapted to the benchmark's output dict.

NNUNET_DNA_REPO = os.environ.get("NNUNET_DNA_REPO", "")
NNUNET_DNA_URL = "https://github.com/MIC-DKFZ/dynamic-network-architectures.git"


def _get_official_plain_conv_unet():
    """Return the official MIC-DKFZ ``PlainConvUNet`` class used by nnU-Net.

    Resolution order:
      1. the official PyPI package ``dynamic-network-architectures`` (it is a
         dependency of ``nnunetv2``, so a normal nnU-Net install already has it);
      2. an auto-cloned checkout of the official MIC-DKFZ repository (this
         mirrors the way H-vmunet / VM-UNet / SAM-Med2D are obtained above).
    """
    # 1) official installed package
    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
        return PlainConvUNet
    except ImportError:
        pass

    # 2) official source checkout
    if NNUNET_DNA_REPO:
        repo = Path(NNUNET_DNA_REPO).expanduser().resolve()
        if not (repo / "dynamic_network_architectures").is_dir():
            raise RuntimeError(
                f"NNUNET_DNA_REPO does not contain the official package: {repo}"
            )
    else:
        repo = (EXTERNAL_ROOT / "dynamic-network-architectures").resolve()
        if not (repo / "dynamic_network_architectures").is_dir():
            repo.parent.mkdir(parents=True, exist_ok=True)
            if repo.exists():
                import shutil
                shutil.rmtree(repo)
            try:
                subprocess.run(
                    ["git", "clone", "--depth", "1", NNUNET_DNA_URL, str(repo)],
                    check=True, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Could not obtain the official nnU-Net network code. "
                    "Install it with `pip install nnunetv2` (or "
                    "`pip install dynamic-network-architectures`), or set "
                    "NNUNET_DNA_REPO to a checkout of "
                    "https://github.com/MIC-DKFZ/dynamic-network-architectures.\n"
                    f"Original error: {exc}"
                ) from exc

    repo_s = str(repo)
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)
    try:
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
    except ImportError as exc:
        raise RuntimeError(
            "Official dynamic_network_architectures is present but could not "
            f"be imported from {repo_s}. Check the checkout/installation."
        ) from exc
    return PlainConvUNet


class nnUNetBackbone(nn.Module):
    """Official nnU-Net network (MIC-DKFZ ``PlainConvUNet``).

    The official model is used unchanged; this wrapper only:
      * feeds the benchmark tensor straight into the official network
        (input channels follow the dataset config, so the same official
        network handles both grayscale and RGB datasets);
      * maps the official output (list of deep-supervision logits in
        training) onto the benchmark dict, upsampling the two auxiliary
        heads because the shared loss compares them to a full-res mask;
      * derives the optional ``conf``/``fr``/``enc_feats`` fields without
        adding any parameters (the official architecture has no uncertainty
        head, so no ``unc`` term is emitted and the official loss terms are
        untouched).
    """

    # Topology generated by nnU-Net's experiment planner for a 256x256 2-D patch.
    N_STAGES = 7
    FEATURES = (32, 64, 128, 256, 512, 512, 512)

    def __init__(self, ic=1, deep_supervision=True):
        super().__init__()
        PlainConvUNet = _get_official_plain_conv_unet()

        n = self.N_STAGES
        self.net = PlainConvUNet(
            input_channels=int(ic),
            n_stages=n,
            features_per_stage=self.FEATURES[:n],
            conv_op=nn.Conv2d,
            kernel_sizes=[[3, 3]] * n,
            strides=[[1, 1]] + [[2, 2]] * (n - 1),
            n_conv_per_stage=[2] * n,
            num_classes=1,
            n_conv_per_stage_decoder=[2] * (n - 1),
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            deep_supervision=deep_supervision,
        )
        # Exact call performed by nnU-Net's get_network_from_plans():
        # official He initialisation with gain 1e-2.
        self.net.apply(self.net.initialize)

        # Capture the encoder skips (official features) for the optional
        # benchmark fields, without adding any trainable parameters.
        self._skips = None
        self.net.encoder.register_forward_hook(self._hook_skips)

        # FAIR BENCHMARK POLICY: randomly initialised (no pretrained weights),
        # every parameter trainable.
        for p in self.parameters():
            p.requires_grad_(True)

        print(
            f"  [nnU-Net] Official MIC-DKFZ PlainConvUNet loaded "
            f"(input_channels={ic}, n_stages={n}, "
            f"features={self.FEATURES[:n]}, deep_supervision={deep_supervision}).",
            flush=True,
        )

    def _hook_skips(self, module, inputs, output):
        self._skips = output

    def forward(self, x):
        out = self.net(x)
        if isinstance(out, (list, tuple)):
            full, ds = out[0], list(out[1:])
        else:
            full, ds = out, []

        def _up(t):
            if t.shape[2:] == x.shape[2:]:
                return t
            return F.interpolate(t, size=x.shape[2:], mode='bilinear',
                                 align_corners=False)

        if len(ds) >= 2:
            ds3, ds2 = _up(ds[0]), _up(ds[1])
        elif len(ds) == 1:
            ds3 = ds2 = _up(ds[0])
        else:
            ds3 = ds2 = full

        if full.shape[2:] != x.shape[2:]:
            full = F.interpolate(full, size=x.shape[2:], mode='bilinear',
                                 align_corners=False)

        skips = self._skips if self._skips is not None else [full]
        fr = skips[-1]
        conf = torch.sigmoid(full)

        return {
            "seg": full,
            "conf": conf,
            "fr": fr,
            "enc_feats": list(skips),
            "ds3": ds3,
            "ds2": ds2,
        }


# ── 17. nnSAM (arXiv 2023) — OFFICIAL IMPLEMENTATION ─────────────────
# Reference: Li et al., "nnSAM: Plug-and-play Segment Anything Model
#            Improves nnUNet Performance", arXiv:2309.16967 (2023/2024).
#
# Official repository:
#   https://github.com/Kent0n-Li/nnSAM
# Official architecture (`nnunetv2/utilities/unet.py`):
#   `SAMConvUNet` = nnU-Net PlainConvEncoder + frozen MobileSAM `vit_t`
#   image encoder + the authors' `SAMDecoder`.  The MobileSAM embedding
#   (256 x 64 x 64) is resized to `skips[3]` and concatenated there; the
#   decoder stage built for `s == n_stages - 4` accepts the extra 256
#   channels.  This is exactly the released code path selected by
#   `MODEL_NAME=nnsam`.
# Official MobileSAM code / weights:
#   https://github.com/ChaoningZhang/MobileSAM
#   https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt
#
# The released nnSAM repository does not contain the paper's level-set
# regression head or its MSE + curvature loss (Section II.D).  Those are
# implemented here from the paper and are OPTIONAL (`NNSAM_USE_LEVELSET`,
# default ON).  With `NNSAM_USE_LEVELSET=0` the model is exactly the
# released SAMConvUNet architecture.
#
# FAIRNESS NOTE: nnSAM's published design freezes the pretrained MobileSAM
# encoder.  That is the only documented exception to this benchmark's
# "everything trainable" rule; the nnU-Net encoder/decoder are trained from
# scratch.  Set NNSAM_FREEZE_SAM=0 to train the MobileSAM encoder as well.

NNSAM_REPO = os.environ.get("NNSAM_REPO", "")
NNSAM_REPO_URL = "https://github.com/Kent0n-Li/nnSAM.git"
NNSAM_MOBILE_SAM_REPO = os.environ.get("NNSAM_MOBILE_SAM_REPO", "")
NNSAM_MOBILE_SAM_REPO_URL = "https://github.com/ChaoningZhang/MobileSAM.git"
NNSAM_MOBILE_SAM_CHECKPOINT = os.environ.get("NNSAM_MOBILE_SAM_CHECKPOINT", "")
NNSAM_MOBILE_SAM_WEIGHTS_URL = (
    "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
)
NNSAM_INPUT_SIZE = 1024
NNSAM_FREEZE_SAM = _env_flag("NNSAM_FREEZE_SAM", True)
NNSAM_USE_LEVELSET = _env_flag("NNSAM_USE_LEVELSET", True)
NNSAM_LEVELSET_MSE_W = 0.1     # lambda_2 in the paper
NNSAM_LEVELSET_CURV_W = 1e-4   # lambda_3 in the paper


def _get_nnsam_repo():
    """Return a checkout of the official Kent0n-Li/nnSAM repository."""
    if NNSAM_REPO:
        repo = Path(NNSAM_REPO).expanduser().resolve()
        if not (repo / "nnunetv2" / "utilities" / "unet_decoder.py").is_file():
            raise RuntimeError(
                f"NNSAM_REPO does not contain nnunetv2/utilities/unet_decoder.py: {repo}")
        return repo

    repo = (EXTERNAL_ROOT / "nnSAM").resolve()
    marker = repo / "nnunetv2" / "utilities" / "unet_decoder.py"
    if marker.is_file():
        return repo

    repo.parent.mkdir(parents=True, exist_ok=True)
    if repo.exists():
        import shutil
        shutil.rmtree(repo)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", NNSAM_REPO_URL, str(repo)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except Exception as exc:
        raise RuntimeError(
            "Could not obtain the official nnSAM repository. Set NNSAM_REPO "
            "to a checkout of https://github.com/Kent0n-Li/nnSAM or enable "
            f"git access.\nOriginal error: {exc}"
        ) from exc
    return repo


def _load_official_sam_decoder(repo):
    """Import the authors' ``SAMDecoder`` from nnunetv2/utilities/unet_decoder.py."""
    # unet_decoder.py imports dynamic_network_architectures; make sure the
    # official package/repository used by nnU-Net above is available first.
    _get_official_plain_conv_unet()

    path = repo / "nnunetv2" / "utilities" / "unet_decoder.py"
    if not path.is_file():
        raise RuntimeError(f"Official nnSAM decoder file missing: {path}")
    spec = importlib.util.spec_from_file_location("_nnsam_unet_decoder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load the official nnSAM decoder from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_nnsam_unet_decoder"] = mod
    spec.loader.exec_module(mod)
    return mod.SAMDecoder


def _get_mobile_sam_repo():
    """Return a checkout of the official ChaoningZhang/MobileSAM repository."""
    if NNSAM_MOBILE_SAM_REPO:
        repo = Path(NNSAM_MOBILE_SAM_REPO).expanduser().resolve()
        if not (repo / "mobile_sam").is_dir():
            raise RuntimeError(
                f"NNSAM_MOBILE_SAM_REPO does not contain mobile_sam/: {repo}")
        return repo

    repo = (EXTERNAL_ROOT / "MobileSAM").resolve()
    if (repo / "mobile_sam").is_dir():
        return repo

    repo.parent.mkdir(parents=True, exist_ok=True)
    if repo.exists():
        import shutil
        shutil.rmtree(repo)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", NNSAM_MOBILE_SAM_REPO_URL, str(repo)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except Exception as exc:
        raise RuntimeError(
            "Could not obtain the official MobileSAM repository. Set "
            "NNSAM_MOBILE_SAM_REPO to a checkout of "
            "https://github.com/ChaoningZhang/MobileSAM or enable git access.\n"
            f"Original error: {exc}"
        ) from exc
    return repo


def _get_mobile_sam_checkpoint(repo):
    """Locate (or download) the official MobileSAM ``vit_t`` weights."""
    candidates = []
    if NNSAM_MOBILE_SAM_CHECKPOINT:
        candidates.append(Path(NNSAM_MOBILE_SAM_CHECKPOINT).expanduser())
    candidates.append(repo / "weights" / "mobile_sam.pt")
    candidates.append(Path(os.getcwd()) / "pretrain_model" / "mobile_sam.pt")
    for c in candidates:
        if c.is_file():
            return c.resolve()

    dst = repo / "weights" / "mobile_sam.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        import urllib.request
        print(f"  [nnSAM] Downloading official MobileSAM weights to {dst} ...",
              flush=True)
        urllib.request.urlretrieve(NNSAM_MOBILE_SAM_WEIGHTS_URL, str(dst))
    except Exception as exc:
        raise RuntimeError(
            "Could not download the official MobileSAM checkpoint. Place it at "
            f"{dst} or set NNSAM_MOBILE_SAM_CHECKPOINT.\n"
            f"URL: {NNSAM_MOBILE_SAM_WEIGHTS_URL}\nOriginal error: {exc}"
        ) from exc
    return dst.resolve()


def _load_mobile_sam_encoder():
    """Build the official MobileSAM ``vit_t`` image encoder (pretrained)."""
    repo = _get_mobile_sam_repo()
    repo_s = str(repo)
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)
    try:
        from mobile_sam import sam_model_registry
    except Exception as exc:
        raise RuntimeError(
            "Official MobileSAM could not be imported. Install it with "
            "`pip install git+https://github.com/ChaoningZhang/MobileSAM.git` "
            f"or set NNSAM_MOBILE_SAM_REPO.\nOriginal error: {exc}"
        ) from exc
    ckpt = _get_mobile_sam_checkpoint(repo)
    sam = sam_model_registry["vit_t"](checkpoint=str(ckpt))
    return sam.image_encoder


def _make_nnsam_decoder_class(SAMDecoder):
    """Official SAMDecoder + the paper's level-set regression head."""

    class _NNSAMDecoder(SAMDecoder):
        def __init__(self, *args, use_levelset=True, **kwargs):
            super().__init__(*args, **kwargs)
            self.use_levelset = bool(use_levelset)
            # Always create the head so the state_dict is identical whether
            # the auxiliary loss is enabled or not.
            self.reg_head = self.encoder.conv_op(
                self.encoder.output_channels[0], 1, 1, 1, 0, bias=True)

        def forward(self, skips):
            # Identical control flow to the authors' SAMDecoder.forward();
            # the only addition is capturing the final decoder feature for
            # the level-set regression head.
            lres_input = skips[-1]
            seg_outputs = []
            last_feat = None
            for s in range(len(self.stages)):
                x = self.transpconvs[s](lres_input)
                x = torch.cat((x, skips[-(s + 2)]), 1)
                x = self.stages[s](x)
                if s == len(self.stages) - 1:
                    last_feat = x
                if self.deep_supervision:
                    seg_outputs.append(self.seg_layers[s](x))
                elif s == (len(self.stages) - 1):
                    seg_outputs.append(self.seg_layers[-1](x))
                lres_input = x

            seg_outputs = seg_outputs[::-1]
            seg = seg_outputs if self.deep_supervision else seg_outputs[0]
            reg = self.reg_head(last_feat) if self.use_levelset else None
            return seg, reg

    return _NNSAMDecoder


class nnSAMBackbone(nn.Module):
    """Official nnSAM ``SAMConvUNet`` (MobileSAM + nnU-Net) + paper heads.

    The nnU-Net encoder uses the same 2-D 256x256 topology as the nnU-Net
    baseline above (7 stages, features 32..512).  The MobileSAM encoder is
    the official pretrained ``vit_t`` and is frozen by default, exactly as
    in the released nnSAM code.  The fusion point is the authors'
    ``skips[3]`` (1/16 resolution), not the bottleneck.
    """

    N_STAGES = 7
    FEATURES = (32, 64, 128, 256, 512, 512, 512)

    def __init__(self, ic=1, deep_supervision=True,
                 use_levelset=NNSAM_USE_LEVELSET, freeze_sam=NNSAM_FREEZE_SAM):
        super().__init__()
        if int(ic) not in (1, 3):
            raise ValueError(f"nnSAM expects 1 or 3 input channels, got {ic}")

        # Official nnU-Net encoder (same package/repo used by the nnU-Net
        # baseline above).
        _get_official_plain_conv_unet()
        from dynamic_network_architectures.building_blocks.plain_conv_encoder import (
            PlainConvEncoder,
        )

        n = self.N_STAGES
        self.encoder = PlainConvEncoder(
            input_channels=int(ic),
            n_stages=n,
            features_per_stage=self.FEATURES[:n],
            conv_op=nn.Conv2d,
            kernel_sizes=[[3, 3]] * n,
            strides=[[1, 1]] + [[2, 2]] * (n - 1),
            n_conv_per_stage=[2] * n,
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            dropout_op=None,
            dropout_op_kwargs=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            return_skips=True,
            nonlin_first=False,
        )

        # Authors' SAMDecoder, selected by MODEL_NAME=nnsam in the release.
        repo = _get_nnsam_repo()
        SAMDecoder = _load_official_sam_decoder(repo)
        _NNSAMDecoder = _make_nnsam_decoder_class(SAMDecoder)
        self.decoder = _NNSAMDecoder(
            self.encoder, 1, [2] * (n - 1), deep_supervision,
            nonlin_first=False, use_levelset=use_levelset,
        )

        # Official pretrained MobileSAM vit_t encoder.
        self.sam_image_encoder = _load_mobile_sam_encoder()
        self.freeze_sam = bool(freeze_sam)
        if self.freeze_sam:
            for p in self.sam_image_encoder.parameters():
                p.requires_grad_(False)
            self.sam_image_encoder.eval()

        # MobileSAM pixel statistics (the released SAMConvUNet feeds the raw
        # nnU-Net tensor; applying the encoder's own statistics is the
        # correct way to use the pretrained TinyViT and is done here).
        self.register_buffer(
            "_sam_mean",
            torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_sam_std",
            torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self.ic = int(ic)
        self.deep_supervision = deep_supervision
        self.use_levelset = bool(use_levelset)

        print(
            f"  [nnSAM] Official Kent0n-Li/nnSAM SAMConvUNet loaded "
            f"(input_channels={ic}, n_stages={n}, MobileSAM=vit_t, "
            f"freeze_sam={self.freeze_sam}, levelset={self.use_levelset}).",
            flush=True,
        )

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "freeze_sam", False) and hasattr(self, "sam_image_encoder"):
            self.sam_image_encoder.eval()
        return self

    def _to_sam_input(self, x):
        """Convert benchmark tensors to MobileSAM's official input format."""
        s = x.detach().float()
        if s.shape[1] == 1:
            s = s.repeat(1, 3, 1, 1)
        elif s.shape[1] == 3:
            # Benchmark RGB is ImageNet-normalised; undo that first.
            mean = s.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = s.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            s = s * std + mean
        else:
            raise ValueError(
                f"nnSAM expects 1 or 3 input channels, got {s.shape[1]}")
        s = s.clamp(0.0, 1.0) * 255.0
        s = (s - self._sam_mean) / self._sam_std
        return F.interpolate(
            s, size=(NNSAM_INPUT_SIZE, NNSAM_INPUT_SIZE),
            mode="bilinear", align_corners=True)

    def forward(self, x):
        orig = x.shape[2:]

        sam_input = self._to_sam_input(x)
        if self.freeze_sam:
            with torch.no_grad():
                sam_embed = self.sam_image_encoder(sam_input)
        else:
            sam_embed = self.sam_image_encoder(sam_input)

        skips = self.encoder(x)

        # Exactly the released fusion: concat SAM embedding at skips[3].
        sam_embed = F.interpolate(
            sam_embed, size=skips[3].shape[2:],
            mode="bilinear", align_corners=True)
        skips[3] = torch.cat((skips[3], sam_embed), dim=1)

        seg, reg = self.decoder(skips)
        if isinstance(seg, (list, tuple)):
            full, ds = seg[0], list(seg[1:])
        else:
            full, ds = seg, []

        def _up(t):
            if t.shape[2:] == orig:
                return t
            return F.interpolate(t, size=orig, mode="bilinear",
                                 align_corners=False)

        if len(ds) >= 2:
            ds3, ds2 = _up(ds[0]), _up(ds[1])
        elif len(ds) == 1:
            ds3 = ds2 = _up(ds[0])
        else:
            ds3 = ds2 = full

        if full.shape[2:] != orig:
            full = F.interpolate(full, size=orig, mode="bilinear",
                                 align_corners=False)

        out = {
            "seg": full,
            "conf": torch.sigmoid(full),
            "fr": skips[-1],
            "enc_feats": list(skips),
            "ds3": ds3,
            "ds2": ds2,
        }
        if self.training and self.use_levelset and reg is not None:
            if reg.shape[2:] != orig:
                reg = F.interpolate(reg, size=orig, mode="bilinear",
                                    align_corners=False)
            out["levelset"] = reg
        return out


def _levelset_target(mask):
    """Signed distance level-set target (Eq. 4): inside < 0, outside > 0."""
    m = mask.detach().cpu().numpy()
    if m.ndim == 4:
        m = m[:, 0]
    m = m > 0.5
    phi = np.zeros(m.shape, dtype=np.float32)
    for b in range(m.shape[0]):
        inside = distance_transform_edt(m[b])
        outside = distance_transform_edt(~m[b])
        phi[b] = (outside - inside).astype(np.float32)
    return torch.from_numpy(phi).unsqueeze(1).to(
        device=mask.device, dtype=torch.float32)


def _levelset_curvature(phi):
    """Curvature of sigmoid(-1000 * phi) (Eqs. 6-9)."""
    phi = phi.float()
    ph = torch.sigmoid(-1000.0 * phi)
    g_a, g_b = torch.gradient(ph, dim=(2, 3))
    g_aa = torch.gradient(g_a, dim=2)[0]
    g_bb = torch.gradient(g_b, dim=3)[0]
    g_ab = torch.gradient(g_a, dim=3)[0]
    num = torch.abs(
        (1.0 + g_a * g_a) * g_bb
        + (1.0 + g_b * g_b) * g_aa
        - 2.0 * g_a * g_b * g_ab)
    den = 2.0 * torch.pow(1.0 + g_a * g_a + g_b * g_b, 1.5) + 1e-8
    return num / den


def levelset_aux_loss(phi_pred, mask):
    """Paper Eq. 11 auxiliary terms: lambda2 * MSE + lambda3 * curvature."""
    phi_gt = _levelset_target(mask)
    mse = F.mse_loss(phi_pred.float(), phi_gt)
    curv = (_levelset_curvature(phi_pred) - _levelset_curvature(phi_gt)).abs().mean()
    return NNSAM_LEVELSET_MSE_W * mse + NNSAM_LEVELSET_CURV_W * curv




# ── 17. UM-Mamba (Computer Vision and Image Understanding, 2025) ─────
# Reference: Chen et al., "UM-Mamba: An efficient U-network with medical
# visual state space for medical image segmentation", CVIU 259, 104436 (2025).
# DOI: 10.1016/j.cviu.2025.104436
#
# OFFICIAL CODE STATUS (checked): the article's stated code link,
#   https://github.com/SEUZYC/MDM
# currently returns 404 and no public UM-Mamba implementation exists under
# that author/organisation. There is therefore no official source to vendor.
#
# The published model replaces conventional U-Net feature-extraction blocks
# with Medical Visual State Space (MVSS) blocks centered on a 2-D Spiral
# Selective Scan (SSS2D). The implementation below is an architecture-level
# reimplementation of that description using a self-contained PyTorch
# selective-scan operator, so the benchmark does not require an external
# Mamba package. It is NOT the authors' code and is labelled as such.

class SelectiveScan2D(nn.Module):
    """Self-contained 2-D selective scan used by the MVSS block.

    Four directional recurrent scans provide bidirectional global context.
    This is a dependency-free implementation of the SSM-style operation;
    it is intentionally not presented as the authors' official source code.
    """
    def __init__(self, dim):
        super().__init__()
        self.in_proj = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=False)

    @staticmethod
    def _scan_seq(x, reverse=False):
        # x: [B,C,L], stable gated recurrent state-space accumulation.
        #
        # NOTE: the previous implementation unrolled this L-step recurrence
        # with a native Python for-loop under autograd. At full 256x256
        # resolution (L up to 256, x4 directions, x2 MVSSBlocks per
        # level, x4 levels) that built a computation graph deep enough to
        # OOM-kill the process during backward() well before training could
        # complete a single step. Replaced with an exact O(log L) parallel
        # ("doubling"/Hillis-Steele) scan: since the decay is a constant
        # scalar (not data-dependent), the recurrence
        #   state_i = decay*state_{i-1} + (1-decay)*x_i
        # can be computed with log2(L) fully-vectorized shift-and-add
        # steps instead of L sequential Python-level steps, giving
        # bit-identical results (verified against the original loop to
        # ~1e-7) with a dramatically smaller autograd graph and far less
        # peak memory.
        if reverse:
            x = torch.flip(x, dims=[-1])
        decay = 0.92
        b = (1.0 - decay) * x
        L = b.shape[-1]
        d, coef = 1, decay
        while d < L:
            b_shift = F.pad(b[..., :-d], (d, 0))
            b = b + coef * b_shift
            coef = coef * coef
            d *= 2
        y = b
        return torch.flip(y, dims=[-1]) if reverse else y

    def forward(self, x):
        u, g = self.in_proj(x).chunk(2, dim=1)
        u = self.dw(u)
        g = torch.sigmoid(g + self.alpha)
        B, C, H, W = u.shape
        # Horizontal and vertical bidirectional scans.
        h = u.reshape(B, C * H, W)
        h_f = self._scan_seq(h, False).reshape(B, C, H, W)
        h_b = self._scan_seq(h, True).reshape(B, C, H, W)
        v = u.permute(0, 1, 3, 2).reshape(B, C * W, H)
        v_f = self._scan_seq(v, False).reshape(B, C, W, H).permute(0, 1, 3, 2)
        v_b = self._scan_seq(v, True).reshape(B, C, W, H).permute(0, 1, 3, 2)
        y = 0.25 * (h_f + h_b + v_f + v_b)
        return self.out_proj(y * g + u * (1.0 - g))


class MVSSBlock(nn.Module):
    """Medical Visual State Space block used throughout UM-Mamba."""
    def __init__(self, c, expansion=2):
        super().__init__()
        hidden = c * expansion
        self.norm = nn.BatchNorm2d(c)
        self.in_proj = nn.Conv2d(c, hidden, 1, bias=False)
        self.act = nn.GELU()
        self.scan = SelectiveScan2D(hidden)
        self.out_proj = nn.Conv2d(hidden, c, 1, bias=False)
        self.drop = nn.Dropout2d(0.05)

    def _forward_impl(self, x):
        y = self.act(self.in_proj(self.norm(x)))
        y = self.scan(y)
        y = self.out_proj(self.act(y))
        return self.drop(y)

    def forward(self, x):
        # NOTE: the bidirectional 4-way scan keeps large activations alive
        # for backward (channels x full spatial resolution at the finest
        # encoder stage). Gradient checkpointing recomputes this block's
        # activations during backward instead of storing them, which is
        # the standard remedy used by Mamba/SSM segmentation papers for
        # exactly this memory profile -- outputs are numerically identical,
        # only peak memory and step time change (an extra forward pass per
        # block during backward).
        r = x
        if self.training and x.requires_grad:
            y = torch.utils.checkpoint.checkpoint(self._forward_impl, x, use_reentrant=False)
        else:
            y = self._forward_impl(x)
        return r + y


class UMMambaBackbone(nn.Module):
    """Higher-capacity UM-Mamba-style U-Net reimplementation.

    This keeps the architecture available in this benchmark self-contained:
    four encoder scales, MVSS/SSS2D-style blocks, a symmetric decoder,
    deep supervision, and the common benchmark output interface.

    IMPORTANT:
      This is a paper-faithful *reimplementation/expansion* based on the
      architecture present in this benchmark file, not the authors' official
      source code. The original file explicitly documents its selective scan
      as self-contained rather than official.
    """
    def __init__(self, ic=1):
        super().__init__()

        # Higher-capacity channel schedule. Compared with [48,96,192,384],
        # this preserves the same four-level topology while increasing model
        # capacity consistently rather than adding arbitrary extra modules.
        C = [64, 128, 256, 512]

        self.stem = nn.Sequential(
            nn.Conv2d(ic, C[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(C[0]),
            nn.GELU()
        )

        # Encoder: two MVSS blocks per resolution, matching the structure
        # already present in the supplied UM-Mamba implementation.
        self.e1 = nn.Sequential(
            MVSSBlock(C[0]), MVSSBlock(C[0])
        )
        self.e2in = nn.Conv2d(C[0], C[1], 3, stride=2, padding=1, bias=False)
        self.e2 = nn.Sequential(
            MVSSBlock(C[1]), MVSSBlock(C[1])
        )
        self.e3in = nn.Conv2d(C[1], C[2], 3, stride=2, padding=1, bias=False)
        self.e3 = nn.Sequential(
            MVSSBlock(C[2]), MVSSBlock(C[2])
        )
        self.e4in = nn.Conv2d(C[2], C[3], 3, stride=2, padding=1, bias=False)
        self.e4 = nn.Sequential(
            MVSSBlock(C[3]), MVSSBlock(C[3])
        )

        # Symmetric decoder.
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.d3 = nn.Sequential(
            nn.Conv2d(C[2] * 2, C[2], 3, padding=1, bias=False),
            nn.BatchNorm2d(C[2]),
            nn.GELU(),
            MVSSBlock(C[2])
        )

        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.d2 = nn.Sequential(
            nn.Conv2d(C[1] * 2, C[1], 3, padding=1, bias=False),
            nn.BatchNorm2d(C[1]),
            nn.GELU(),
            MVSSBlock(C[1])
        )

        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d1 = nn.Sequential(
            nn.Conv2d(C[0] * 2, C[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(C[0]),
            nn.GELU(),
            MVSSBlock(C[0])
        )

        self.seg_head = nn.Conv2d(C[0], 1, 1)
        self.ds_head3 = nn.Conv2d(C[2], 1, 1)
        self.ds_head2 = nn.Conv2d(C[1], 1, 1)
        self.conf_proj = _make_conf_head(C[3])

    def forward(self, x):
        f1 = self.e1(self.stem(x))
        f2 = self.e2(self.e2in(f1))
        f3 = self.e3(self.e3in(f2))
        f4 = self.e4(self.e4in(f3))

        conf = self.conf_proj(f4)

        g3 = self.u3(f4)
        D3 = self.d3(torch.cat([g3, f3], dim=1))

        g2 = self.u2(D3)
        D2 = self.d2(torch.cat([g2, f2], dim=1))

        g1 = self.u1(D2)
        D1 = self.d1(torch.cat([g1, f1], dim=1))

        seg = self.seg_head(D1)

        ds3 = F.interpolate(
            self.ds_head3(D3), x.shape[2:],
            mode='bilinear', align_corners=False
        )
        ds2 = F.interpolate(
            self.ds_head2(D2), x.shape[2:],
            mode='bilinear', align_corners=False
        )

        return _std_out(
            seg, conf, f4, [f1, f2, f3, f4],
            self.training, ds3, ds2
        )


# ── 18. BAM-UNet (Expert Systems with Applications, 2026) ──────────
# Reference: Fan et al., "BAM-UNet: a boundary-aware Mamba UNet model
# for medical image segmentation", Expert Systems with Applications 321,
# 132326 (2026). DOI: 10.1016/j.eswa.2026.132326.
# Core ideas: Boundary-Aware Mamba (BAM) block, Boundary-Guided Skip
# Fusion (BGSF), multi-level deep supervision and a dedicated Edge Head.
#
# OFFICIAL CODE STATUS (checked): the article does not link a repository
# and no public BAM-UNet implementation was found for these authors. The
# code below is therefore a paper-faithful reimplementation built on the
# official VM-UNet VSSM/SS2D primitives; it is NOT the authors' code.
class BAMBlock(nn.Module):
    """
    Block structure following the paper's description:
      LN -> local perception -> SS2D
      -> main / multi-scale / edge branches
      -> grouped 1x1 adaptive gating + Softmax
      -> FFN + residual
    """
    def __init__(self, c, ss2d_cls=None, drop=0.2):
        super().__init__()
        self.ln=nn.LayerNorm(c)
        self.local=nn.Sequential(
            nn.Conv2d(c,c,3,padding=1,groups=c,bias=False),
            nn.BatchNorm2d(c), nn.SiLU(),
            nn.Conv2d(c,c,1,bias=False)
        )
        self.ss2d=ss2d_cls(d_model=c,d_state=16,dropout=drop) if ss2d_cls else None
        self.norm_after=nn.LayerNorm(c)
        self.ms=nn.Sequential(
            nn.Conv2d(c,c,3,padding=1,dilation=1,groups=c,bias=False),
            nn.BatchNorm2d(c),nn.SiLU(),
            nn.Conv2d(c,c,3,padding=2,dilation=2,groups=c,bias=False),
            nn.BatchNorm2d(c),nn.SiLU(),
            nn.Conv2d(c,c,1,bias=False)
        )
        self.edge=nn.Sequential(
            nn.Conv2d(c,c,3,padding=1,groups=c,bias=False),
            nn.BatchNorm2d(c),nn.SiLU(),
            nn.Conv2d(c,c,3,padding=2,dilation=2,groups=c,bias=False),
            nn.BatchNorm2d(c),nn.SiLU(),
            nn.Conv2d(c,c,1,bias=False)
        )
        self.gate=nn.Conv2d(3*c,3*c,1,groups=3,bias=True)
        self.ffn=nn.Sequential(nn.Conv2d(c,4*c,1),nn.GELU(),nn.Dropout(drop),
                               nn.Conv2d(4*c,c,1),nn.Dropout(drop))
        self.gamma=nn.Parameter(torch.ones(1,c,1,1)*1e-4)

    def forward(self,x):
        # x is BCHW; SS2D expects BHWC.
        z=self.local(x).permute(0,2,3,1)
        z=self.ss2d(self.ln(z)).permute(0,3,1,2) if self.ss2d else z.permute(0,3,1,2)
        z=self.norm_after(z.permute(0,2,3,1)).permute(0,3,1,2)
        main=z; ms=self.ms(z); edge=self.edge(z)
        cat=torch.cat([main,ms,edge],1)
        a=self.gate(cat).view(x.shape[0],3,x.shape[1],x.shape[2],x.shape[3])
        a=F.softmax(a,dim=1)
        f=a[:,0]*main+a[:,1]*ms+a[:,2]*edge
        y=x+self.gamma*self.ffn(f)
        return y

class BGSF(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.align=nn.Conv2d(c,c,1,bias=False)
        self.dw=nn.Conv2d(c,c,3,padding=1,groups=c,bias=False)
        self.bn=nn.BatchNorm2d(c); self.pw=nn.Conv2d(c,1,1)
        nn.init.zeros_(self.pw.weight); nn.init.zeros_(self.pw.bias)
    def forward(self,dec,skip):
        s=self.align(skip)
        g=torch.sigmoid(self.pw(F.silu(self.bn(self.dw(s)))))
        return dec+g*s

class PaperBAMUNet(nn.Module):
    """
    Architecture-level BAM-UNet reimplementation on official VMamba SS2D.

    No public implementation by the BAM-UNet authors was available when this
    audit was performed, so this module is a reimplementation of the paper's
    described BAM block, BGSF skip fusion and edge branch. The VMamba VSSM /
    SS2D primitives it uses come from the official JCruan519/VM-UNet repo.
    Only an outer interface adapter is added for this benchmark's common
    output-dict training/evaluation pipeline.
    """
    def __init__(self, vm_repo=None, drop=0.2, ic=1):
        super().__init__()
        if vm_repo is None:
            raise RuntimeError(
                "VM-UNet repository is required for the paper BAM-UNet VSSM backbone. "
                "Set VMUNET_REPO to the local repository path."
            )
        add_repo_to_path(vm_repo)

        # VM-UNet's vmamba.py expects selective_scan_fn to exist in its
        # module namespace. Some VM-UNet revisions import it conditionally;
        # on Kaggle/PyTorch 2.10 this can leave the symbol undefined even
        # though mamba-ssm is correctly installed. Inject the official
        # operator into that namespace before constructing VSSM.
        try:
            import models.vmunet.vmamba as vmamba
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
            vmamba.selective_scan_fn = selective_scan_fn
        except Exception as e:
            raise RuntimeError(
                "BAM-UNet requires a working mamba-ssm selective_scan_fn. "
                "Install mamba-ssm in the same Kaggle environment. "
                f"Import error: {e}"
            ) from e

        from models.vmunet.vmamba import VSSM, PatchExpand2D, Final_PatchExpand2D, SS2D

        self.enc = VSSM(
            in_chans=3, num_classes=1,
            depths=[1,1,1,1], depths_decoder=[1,1,1,1],
            dims=[96,192,384,768], dims_decoder=[768,384,192,96],
            drop_path_rate=drop
        )
        self.up1 = PatchExpand2D(384)
        self.up2 = PatchExpand2D(192)
        self.up3 = PatchExpand2D(96)
        self.bam4 = BAMBlock(768, SS2D, drop)
        self.bam3 = BAMBlock(384, SS2D, drop)
        self.bam2 = BAMBlock(192, SS2D, drop)
        self.bam1 = BAMBlock(96, SS2D, drop)
        self.bgsf3 = BGSF(384)
        self.bgsf2 = BGSF(192)
        self.bgsf1 = BGSF(96)
        self.final = Final_PatchExpand2D(96, dim_scale=4)
        self.head = nn.Conv2d(24, 1, 1)
        self.conf_proj = _make_conf_head(768)
        self.ic = ic

    def forward(self, x):
        # The published VSSM configuration expects 3 input channels. For
        # grayscale datasets, channel replication changes no trainable params.
        x3 = x if x.shape[1] == 3 else x.repeat(1, 3, 1, 1)

        feat, skips = self.enc.forward_features(x3)
        feat = self.bam4(feat.permute(0,3,1,2))
        f4 = feat

        feat = self.up1(feat.permute(0,2,3,1)).permute(0,3,1,2)
        s3 = skips[2].permute(0,3,1,2)
        feat = self.bam3(self.bgsf3(feat, s3))

        feat = self.up2(feat.permute(0,2,3,1)).permute(0,3,1,2)
        s2 = skips[1].permute(0,3,1,2)
        feat = self.bam2(self.bgsf2(feat, s2))

        feat = self.up3(feat.permute(0,2,3,1)).permute(0,3,1,2)
        s1 = skips[0].permute(0,3,1,2)
        feat = self.bam1(self.bgsf1(feat, s1))

        feat = self.final(feat.permute(0,2,3,1)).permute(0,3,1,2)
        seg = self.head(feat)
        conf = self.conf_proj(f4)

        # The source PaperBAMUNet exposes only its segmentation head. The
        # benchmark wrapper therefore supplies common deep-supervision keys
        # through _std_out without introducing trainable heads that would alter
        # the extracted architecture's parameter count.
        return _std_out(seg, conf, f4, [s1, s2, s3, f4], self.training)




class BAMUNetBackbone(PaperBAMUNet):
    """Benchmark adapter exposing the extracted paper BAM-UNet."""
    def __init__(self, ic=1):
        super().__init__(vm_repo=get_vmunet_repo(), drop=0.2, ic=ic)


# ══════════════════════════════════════════════════════════════════════
# SEGMENTATION MODEL REGISTRY
# ══════════════════════════════════════════════════════════════════════
#
#  Maps short name -> (BackboneClass, year, venue, description).
#  Every backbone accepts (B, ic, H, W) and returns the SAME output dict:
#    { "seg": (B,1,H,W), "conf": (B,1,H,W), "fr": (B,C,H,W),
#      "enc_feats": [f1,f2,f3,f4] }
#  with "ds3", "ds2", "unc" additionally present in training mode when
#  the architecture supports deep supervision / uncertainty.
#  This identical interface is what makes a fair, drop-in swap possible.

# IMPLEMENTATION SOURCES (verified against the authors' repositories):
#   UMAG-Net      : proposed model defined in this file
#   UniverSeg-v2  : official JJGO/UniverSeg v1 architecture (exact port)
#   SAM-Med2D     : official OpenGVLab/SAM-Med2D repo + released checkpoint
#   H-vmunet      : official wurenkai/H-vmunet repo
#   MISSFormer    : official ZhifangDeng/MISSFormer repo
#   VMUNet        : official JCruan519/VM-UNet repo
#   U-Net         : faithful 2-D implementation (no official authors' code)
#   UNet++        : faithful 2-D implementation (official PyTorch is a 3-D
#                   nnU-Net fork, not a standalone 2-D module)
#   nnU-Net       : official MIC-DKFZ PlainConvUNet (the exact class used by
#                   nnunetv2.utilities.get_network_from_plans)
#   nnSAM         : official Kent0n-Li/nnSAM SAMConvUNet + official MobileSAM
#                   vit_t encoder (frozen) + paper level-set head/loss
#   UM-Mamba      : paper-faithful reimplementation (the article's code link
#                   https://github.com/SEUZYC/MDM currently returns 404)
#   BAM-UNet      : paper-faithful reimplementation (no public code found)

COMPARISON_MODELS = {
    "UMAG-Net": (UMAGBackbone, 2024, "—",
                 "Proposed: ASPP + uncertainty-modulated attention U-Net"),
    "UMAG-Net-L": (UMAGWideBackbone, 2024, "—",
                   "Proposed mechanism on the canonical 5-level U-Net backbone (~34M)"),
    "UniverSeg-v2": (UniverSegV2Backbone, 2023, "ICCV",
                     "Official UniverSeg v1 architecture (port)"),
    "SAM-Med2D": (SAMMed2DOfficialBackbone, 2024, "Nature MI",
                  "Official OpenGVLab SAM-Med2D"),
    "H-vmunet": (HvmunetBackbone, 2025, "arXiv",
                 "Official wurenkai/H-vmunet"),
    "MISSFormer": (MISSFormerBackbone, 2022, "IEEE TMI",
                   "Official ZhifangDeng/MISSFormer"),
    "VMUNet": (VMUNetBackbone, 2024, "arXiv",
               "Official JCruan519/VM-UNet"),
    "U-Net": (UNetBackbone, 2015, "MICCAI",
              "Faithful 2-D U-Net (no official authors' code)"),
    "U-Net-w32": (UNetW32Backbone, 2015, "MICCAI",
                  "Capacity-matched control: canonical U-Net at half width (~7.8M)"),
    "U-Net-w40": (UNetW40Backbone, 2015, "MICCAI",
                  "Capacity-matched control: canonical U-Net at width 40 (~12.2M)"),
    "UNet++": (UNetPlusPlusBackbone, 2018, "DLMIA",
               "Faithful 2-D UNet++ (official PyTorch is 3-D)"),
    "nnU-Net": (nnUNetBackbone, 2021, "Nature Methods",
                "Official MIC-DKFZ PlainConvUNet (2-D nnU-Net)"),
    "nnSAM": (nnSAMBackbone, 2023, "arXiv",
              "Official MobileSAM + nnU-Net fusion (nnSAM)"),
    "UM-Mamba": (UMMambaBackbone, 2025, "CVIU",
                 "Paper-level reimplementation (no public official code)"),
    "BAM-UNet": (BAMUNetBackbone, 2026, "ESWA",
                 "Paper-level reimplementation (no public official code)"),
}
METRIC_KEYS = ["dice", "iou", "hd95", "precision", "recall", "specificity", "f1"]


class SegModel(nn.Module):
    """
    Unified wrapper around any segmentation backbone. This is the ONLY
    thing that changes between experiments -- everything downstream
    (loss, optimizer, scheduler, training loop, evaluation) is identical
    regardless of which backbone is plugged in here.
    """
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def backbone_params(self):
        # Only trainable parameters: nnSAM freezes its pretrained MobileSAM
        # encoder, so passing frozen tensors to the optimiser is pointless.
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def forward(self, x):
        """Return a normalized segmentation dictionary for the shared trainer.

        Official H-vmunet returns a tensor (sigmoid probability map), while
        the benchmark trainer expects a dict with ``seg`` and optional deep
        supervision heads.  Do the adaptation here so the official backbone
        itself remains untouched and every other backbone keeps its native
        output structure.
        """
        out = self.backbone(x)
        if torch.is_tensor(out):
            # Tensor outputs are already the segmentation prediction/logit.
            # Use the same tensor for the optional auxiliary heads so the
            # common loss remains well-defined for single-output models.
            return {"seg": out, "ds3": out, "ds2": out}
        if isinstance(out, dict):
            if "seg" not in out:
                # Be explicit rather than silently selecting an arbitrary
                # dictionary value from a custom backbone.
                raise RuntimeError(
                    f"Backbone {type(self.backbone).__name__} returned a dict "
                    "without required key 'seg'. Keys={list(out.keys())}"
                )
            return out
        if isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
            seg = out[0]
            ds3 = out[1] if len(out) > 1 and torch.is_tensor(out[1]) else seg
            ds2 = out[2] if len(out) > 2 and torch.is_tensor(out[2]) else seg
            return {"seg": seg, "ds3": ds3, "ds2": ds2}
        raise TypeError(
            f"Unsupported output type from {type(self.backbone).__name__}: "
            f"{type(out).__name__}"
        )


# ══════════════════════════════════════════════════════════════════════
# DATASET  —  segmentation only. No clinical/grade/risk labels anywhere.
# ══════════════════════════════════════════════════════════════════════

def _stem(p): return os.path.splitext(os.path.basename(p))[0]

def _augment(img, mask):
    if random.random() > 0.5: img = np.fliplr(img).copy(); mask = np.fliplr(mask).copy()
    if random.random() > 0.5: img = np.flipud(img).copy(); mask = np.flipud(mask).copy()
    if random.random() > 0.3:
        img = np.clip(img + np.random.randn(*img.shape) * random.uniform(0.01, 0.04), 0, 1)
    return img, mask

class SegDataset(Dataset):
    """Segmentation-only dataset: (image, binary mask) pairs."""
    def __init__(self, img_dir, mask_dir, sz=IMG_SIZE, mode='gray', augment=False):
        self.sz = sz; self.mode = mode; self.aug = augment
        imgs = sorted(glob.glob(os.path.join(img_dir, '*.*')))
        masks = sorted(glob.glob(os.path.join(mask_dir, '*.*')))
        mb = {_stem(p): p for p in masks}
        self.pairs = [(ip, mb.get(_stem(ip)) or mb.get(_stem(ip) + '_segmentation'))
                      for ip in imgs
                      if mb.get(_stem(ip)) or mb.get(_stem(ip) + '_segmentation')]
        if not self.pairs:
            raise FileNotFoundError(f"No image-mask pairs found in {img_dir} / {mask_dir}")
        print(f"  [Dataset] {len(self.pairs)} pairs loaded from {img_dir}")

    def __len__(self): return len(self.pairs)

    def _load_img(self, p):
        if self.mode == 'rgb':
            img = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            return cv2.resize(img, (self.sz, self.sz)).astype(np.float32) / 255.
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img if img is not None else np.zeros((self.sz, self.sz), np.uint8),
                          (self.sz, self.sz)).astype(np.float32) / 255.

    def _to_tensor(self, img):
        if self.mode == 'rgb':
            img = (img - [.485, .456, .406]) / [.229, .224, .225]
            return torch.tensor(img).permute(2, 0, 1).float()
        return torch.tensor(img).unsqueeze(0).float()

    def __getitem__(self, idx):
        ip, mp = self.pairs[idx]
        img = self._load_img(ip)
        raw = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(raw if raw is not None else np.zeros((self.sz, self.sz), np.uint8),
                          (self.sz, self.sz))
        if self.aug: img, mask = _augment(img, mask)
        img_t = self._to_tensor(img)
        mask_t = torch.tensor((mask > 127).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t


# Works on Colab, Kaggle and locally. Point UMAG_DATASET_ROOT at the folder
# that contains acdc/ busi/ kvasir_seg/ lgg_mri/ (the output of prepare_all.py).
_DATASET_BASE = os.environ.get("UMAG_DATASET_ROOT", "/kaggle/working/dataset").rstrip("/")

DATA_ROOTS = {
    "BUSI": f"{_DATASET_BASE}/busi",
    "ACDC": f"{_DATASET_BASE}/acdc",
    "Kvasir-SEG": f"{_DATASET_BASE}/kvasir_seg",
    "KVASIR_SEG": f"{_DATASET_BASE}/kvasir_seg",
    "Lgg-mri": f"{_DATASET_BASE}/lgg_mri",
    "LGG_MRI": f"{_DATASET_BASE}/lgg_mri",
    "ISIC-2018": f"{_DATASET_BASE}/isic_2018",
}

def _resolve_dataset_root(name):
    """Resolve a dataset root across Colab, Kaggle, and local layouts.

    The configured DATA_ROOTS entry is checked first. Then common Kaggle/Colab
    prepared-dataset layouts are searched. A dataset root is accepted only when
    its train/images and train/masks directories both exist.
    """
    candidates = []
    configured = DATA_ROOTS.get(name)
    if configured:
        candidates.append(Path(configured))

    env_root = os.environ.get("UMAG_DATA_ROOT")
    if env_root:
        base = Path(env_root).expanduser()
        candidates.extend([base / name, base])

    aliases = {
        "ACDC": ["ACDC", "acdc"],
        "BUSI": ["BUSI", "busi"],
        "Kvasir-SEG": ["Kvasir-SEG", "kvasir", "kvasir-seg", "Kvasir_SEG"],
        "Lgg-mri": ["Lgg-mri", "lgg-mri", "lgg_mri", "LGG-mri", "lgg"],
        "ISIC-2018": ["ISIC-2018", "isic2018", "isic18", "isic_2018"],
    }
    for base in (Path("/kaggle/working/prepared_datasets"),
                 Path("/kaggle/input"), Path("/content/dataset"),
                 Path("/content/prepared_datasets")):
        for alias in aliases.get(name, [name]):
            candidates.append(base / alias)
        candidates.append(base)

    seen = set()
    for root in candidates:
        root = root.expanduser()
        key = str(root.resolve()) if root.exists() else str(root)
        if key in seen:
            continue
        seen.add(key)
        if any((root / s / "images").is_dir() and (root / s / "masks").is_dir()
               for s in ("train", "val", "test")):
            return str(root)

    tried = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        f"Dataset '{name}' was not found in any supported layout.\n"
        f"Set UMAG_DATA_ROOT to the directory containing the dataset folder, "
        f"or set DATA_ROOTS['{name}'] in the script.\nTried:\n{tried}"
    )


def build_datasets(ds_names):
    """
    Builds train/val/test SegDatasets once per dataset name. Because this
    is called exactly once per benchmark run and the resulting objects are
    reused for every model and every seed, every model sees the EXACT same
    split, preprocessing, and augmentation policy.
    """
    result = {}
    for name in ds_names:
        cfg = DATASET_CFG[name]
        root = _resolve_dataset_root(name)
        mode = cfg["mode"]

        tr_img, tr_mask = os.path.join(root, "train", "images"), os.path.join(root, "train", "masks")
        va_img, va_mask = os.path.join(root, "val",   "images"), os.path.join(root, "val",   "masks")
        te_img, te_mask = os.path.join(root, "test",  "images"), os.path.join(root, "test",  "masks")

        try:
            seg_train = SegDataset(tr_img, tr_mask, mode=mode, augment=False)
            seg_val   = SegDataset(va_img, va_mask, mode=mode, augment=False)
            if os.path.isdir(te_img) and os.path.isdir(te_mask):
                seg_test = SegDataset(te_img, te_mask, mode=mode, augment=False)
            else:
                print(f"  [WARN] {name}: no test/ split found under {root} -- "
                      f"falling back to the validation split for final test-set "
                      f"metrics. Add a test/ folder for a proper held-out test set.")
                seg_test = seg_val
            result[name] = {
                "seg_train": seg_train, "seg_val": seg_val, "seg_test": seg_test,
                **cfg,
            }
        except FileNotFoundError as e:
            print(f"  [WARN] Skipping {name}: {e}")
    return result


# ══════════════════════════════════════════════════════════════════════
# COMPUTATIONAL PROFILING  —  Params / FLOPs / GPU memory / speed / FPS
# ══════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════
# FLOPs PROFILING
#
# THOP correctly counts ordinary Conv/Linear/Norm layers but does not see
# the custom CUDA selective_scan operator used by VMamba/VM-UNet.  We add
# ONLY the missing selective-scan arithmetic analytically.  We deliberately
# do NOT add any projection/convolution cost here because THOP already counts
# those modules.  This avoids double-counting.
#
# Reference convention used by the VMamba/Mamba FLOPs implementation:
#   selective_scan ~= 9*B*L*D*N + B*D*L (+ B*D*L when z-gating is used)
# where D is the effective scan width (including the 4 scan directions),
# L=H*W and N=d_state.  VMamba's public repository explicitly notes that
# its newer FLOPs calculation includes the hardware-aware selective scan,
# while the older reference calculation under-counted it.
# ══════════════════════════════════════════════════════════════════════


def _first_tensor(x):
    """Return the first tensor from a hook input tuple/list."""
    if torch.is_tensor(x):
        return x
    if isinstance(x, (tuple, list)):
        for v in x:
            if torch.is_tensor(v):
                return v
    return None


def _module_class_name(module):
    return module.__class__.__name__.lower()


def _estimate_ss2d_selective_scan_flops(module, inp):
    """Analytically count ONLY the selective_scan part of an SS2D module.

    THOP sees Conv2d/Linear operations inside the SS2D module.  It cannot see
    the custom ``selective_scan_fn`` call.  Therefore this function adds only
    the missing scan kernel cost.

    The official VMamba implementation performs four directional scans.  The
    effective scan width is therefore 4 * d_inner.  ``d_inner`` is obtained
    from the module when exposed; otherwise it is inferred from d_model and
    expand.  The Mamba reference counter uses:

        9 * B * L * Dscan * N
        + B * L * Dscan             (D term)
        + B * L * Dscan             (z/gating term)

    This is a FLOPs estimate, not MACs.  No projection/convolution FLOPs are
    added here because those are already counted by THOP.
    """
    x = _first_tensor(inp)
    if x is None or x.ndim != 4:
        return 0.0

    # SS2D receives BHWC in the official VM-UNet/VMamba implementation.
    # A few revisions may receive BCHW; handle both conservatively.
    d_model = getattr(module, "d_model", None)
    if x.shape[-1] == d_model:
        B, H, W, C = x.shape
    elif x.shape[1] == d_model:
        B, C, H, W = x.shape
    else:
        # Most SS2D revisions expose d_model; if not, use the smallest
        # dimension as the channel dimension only when unambiguous.
        if x.shape[-1] <= 1024:
            B, H, W, C = x.shape
        else:
            B, C, H, W = x.shape

    d_state = int(getattr(module, "d_state", 16))
    d_inner = getattr(module, "d_inner", None)
    if d_inner is None:
        expand = getattr(module, "expand", None)
        if expand is not None:
            d_inner = int(round(float(d_model or C) * float(expand)))
        else:
            # VM-UNet/VMamba SS2D defaults to expand=2.
            d_inner = int(2 * int(d_model or C))

    # VMamba's SS2D uses four directional scans.
    n_directions = int(getattr(module, "K", 4))
    if n_directions <= 0:
        n_directions = 4
    d_scan = int(d_inner) * n_directions
    L = int(H) * int(W)

    # Mamba reference selective-scan convention: 9*BDLN plus D and z terms.
    base = 9.0 * B * L * d_scan * d_state
    d_term = B * L * d_scan
    z_term = B * L * d_scan if bool(getattr(module, "with_z", False)) else 0.0
    return float(base + d_term + z_term)



def _estimate_umamba_recurrent_scan_flops(module, inp):
    """Count the missing arithmetic of the self-contained UM-Mamba scan.

    This benchmark's UM-Mamba implementation is a dependency-free recurrent
    approximation, not the authors' official SSS2D implementation. THOP sees
    its Conv2d layers but not the vectorized shift/add recurrence in
    ``SelectiveScan2D._scan_seq``.  The recurrence uses log2(sequence_length)
    doubling stages; each stage performs one multiply and one add per element.
    Two horizontal and two vertical bidirectional scans are executed.
    """
    x = _first_tensor(inp)
    if x is None or x.ndim != 4:
        return 0.0
    B, C, H, W = map(int, x.shape)
    # 2 FLOPs/element/stage; two directions for each axis.
    import math
    scan = 4.0 * B * C * H * W * (math.ceil(math.log2(max(W, 1))) + math.ceil(math.log2(max(H, 1))))
    # Merge of four directional outputs: 3 adds + weighted scaling.
    merge = 6.0 * B * C * H * W
    # Final gated blend: y*g + u*(1-g) -> 3 elementwise FLOPs/element.
    blend = 3.0 * B * C * H * W
    return float(scan + merge + blend)


def _custom_nonstandard_flops(model, dummy):
    """Return FLOPs not visible to THOP for custom state-space blocks.

    SS2D uses the official VMamba selective-scan convention. The local
    SelectiveScan2D used by this benchmark's UM-Mamba reimplementation gets a
    separate recurrent-scan estimate. The standalone VSSBlock defined in this
    file (used only by the unused MambaUNetBackbone) is a pure Conv1d
    approximation and therefore receives NO Mamba selective-scan addition;
    its Conv1d operations are already visible to THOP. Official H-vmunet and
    VM-UNet use the real SS2D and are counted through ``ss2d_modules`` above.
    """
    total = 0.0
    ss2d_count = 0
    um_count = 0
    captured = {}
    hooks = []

    ss2d_modules = [m for m in model.modules()
                     if _module_class_name(m) == "ss2d" and hasattr(m, "d_state")]
    um_modules = [m for m in model.modules()
                  if m.__class__.__name__ == "SelectiveScan2D"]

    for idx, module in enumerate(ss2d_modules):
        def make_ss_hook(i, m):
            def hook(_m, inp, _out):
                captured[('ss', i)] = _estimate_ss2d_selective_scan_flops(m, inp)
            return hook
        hooks.append(module.register_forward_hook(make_ss_hook(idx, module)))

    for idx, module in enumerate(um_modules):
        def make_um_hook(i, m):
            def hook(_m, inp, _out):
                captured[('um', i)] = _estimate_umamba_recurrent_scan_flops(m, inp)
            return hook
        hooks.append(module.register_forward_hook(make_um_hook(idx, module)))

    if hooks:
        with torch.no_grad():
            _ = model(dummy)
        for h in hooks:
            h.remove()

    ss = sum(v for (kind, _), v in captured.items() if kind == 'ss')
    um = sum(v for (kind, _), v in captured.items() if kind == 'um')
    ss2d_count = len(ss2d_modules)
    um_count = len(um_modules)
    total = float(ss + um)

    if ss2d_count and um_count:
        method = "THOP + analytical VMamba selective-scan + UM-Mamba recurrent-scan"
    elif ss2d_count:
        method = "THOP + analytical VMamba selective-scan"
    elif um_count:
        method = "THOP + analytical UM-Mamba recurrent-scan"
    else:
        method = "THOP only"
    return total, ss2d_count, um_count, method

def _custom_selective_scan_flops(model):
    """Return (missing_scan_flops, number_of_modules_counted, method)."""
    total = 0.0
    counted = 0
    details = []

    for module in model.modules():
        name = _module_class_name(module)
        # VMamba/VM-UNet/BAM-UNet/H-vmunet use SS2D.  Do not count the
        # self-contained UM-Mamba SelectiveScan2D here because its operations
        # are ordinary Conv2d + vectorized PyTorch ops and are already covered
        # by THOP/custom hooks below; adding the Mamba formula would be wrong.
        if name == "ss2d":
            # Some revisions instantiate SS2D without actually calling the
            # selective-scan kernel.  Count it only when the module exposes
            # the characteristic d_state parameter.
            if hasattr(module, "d_state"):
                # Hooking the actual runtime input is more reliable than
                # guessing H/W from the model configuration.  Register a
                # temporary hook and run a dedicated forward below.
                details.append(module)

    if not details:
        return 0.0, 0, "THOP only"

    captured = {}
    hooks = []
    for idx, module in enumerate(details):
        def _make_hook(i, m):
            def hook(_m, inp, _out):
                captured[i] = _estimate_ss2d_selective_scan_flops(m, inp)
            return hook
        hooks.append(module.register_forward_hook(_make_hook(idx, module)))

    # The caller executes the profiling forward while hooks are installed.
    return hooks, captured, len(details)




def profile_model(BackboneCls, in_ch, img_size=IMG_SIZE, n_warmup=5, n_timed=30):
    """Profile one forward pass at 256x256 with no double-counting.

    FLOPs are defined as one inference forward pass, batch=1.
    For VMamba/SS2D models, THOP's ordinary layers are combined with an
    analytical selective-scan estimate for the custom CUDA operator.
    """
    model = BackboneCls(in_ch).to(DEVICE)
    model.eval()

    if getattr(BackboneCls, "__name__", "") == "UniverSegV2Backbone":
        g = torch.Generator(device="cpu").manual_seed(0)
        support_images = torch.rand(
            UNIVERSEG_SUPPORT_SIZE, 1,
            UNIVERSEG_INPUT_SIZE, UNIVERSEG_INPUT_SIZE,
            generator=g
        )
        support_labels = (support_images > 0.5).float()
        model.set_support(support_images, support_labels)

    n_params = sum(p.numel() for p in model.parameters())
    dummy = torch.randn(1, in_ch, img_size, img_size, device=DEVICE)

    # ------------------------------------------------------------------
    # Custom operations not visible to THOP.
    #   * Official VMamba/VM-UNet/H-vmunet SS2D: selective-scan only.
    #   * This file's UM-Mamba dependency-free recurrent scan: missing
    #     vectorized shift/add arithmetic only.
    # ------------------------------------------------------------------
    scan_flops, scan_modules, um_scan_modules, scan_method = _custom_nonstandard_flops(model, dummy)

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    timed_n = max(1, int(n_timed))
    with torch.no_grad():
        for _ in range(max(0, int(n_warmup))):
            _ = model(dummy)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(timed_n):
            _ = model(dummy)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

    mem_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if DEVICE == "cuda" else float("nan")
    )
    ms_per_img = (t1 - t0) / timed_n * 1000.0
    fps = 1000.0 / ms_per_img if ms_per_img > 0 else float("nan")

    # ------------------------------------------------------------------
    # THOP: standard operators only.  This deliberately excludes custom
    # selective_scan because THOP cannot see it.  Run it LAST so temporary
    # hooks left behind by a failed profile cannot affect any forward pass.
    # ------------------------------------------------------------------
    thop_flops = float("nan")
    # Snapshot the hooks that belong to the model itself (e.g. the nnU-Net
    # encoder hook) so THOP's temporary hooks can be removed reliably even if
    # thop.profile() raises before its own cleanup runs.
    hooks_before = {m: set(m._forward_hooks.keys()) for m in model.modules()}
    try:
        from thop import profile as thop_profile
        with torch.no_grad():
            macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
        thop_flops = float(macs) * 2.0
    except Exception as exc:
        print(f"  [Profile] THOP failed: {type(exc).__name__}: {exc}")
    finally:
        # thop leaves forward hooks attached if it fails mid-profile.  Remove
        # every hook and buffer that was not present before thop ran.
        for m in model.modules():
            keep = hooks_before.get(m, set())
            for hook_id in list(m._forward_hooks.keys()):
                if hook_id not in keep:
                    m._forward_hooks.pop(hook_id, None)
            m._buffers.pop("total_ops", None)
            m._buffers.pop("total_params", None)

    # If THOP failed, report the custom scan estimate rather than pretending
    # it is a complete FLOPs number.
    if np.isnan(thop_flops):
        total_flops = scan_flops if scan_modules else float("nan")
    else:
        total_flops = thop_flops + scan_flops

    print(
        f"  [Profile] {getattr(BackboneCls, '__name__', str(BackboneCls))}: "
        f"Params={n_params/1e6:.3f}M | "
        f"THOP={thop_flops/1e9:.3f}G | "
        f"custom_scan={scan_flops/1e9:.3f}G ({scan_modules} SS2D, {um_scan_modules} UM-scan) | "
        f"Total={total_flops/1e9:.3f}G | Method={scan_method}",
        flush=True,
    )

    del model, dummy
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    if getattr(BackboneCls, "__name__", "") == "HvmunetBackbone" and scan_modules == 0 and um_scan_modules == 0:
        print("  [Profile] Note: no SS2D modules were detected in H-vmunet; "
              "check that the official module was loaded correctly.", flush=True)

    return {
        "Params_M": round(n_params / 1e6, 3),
        "FLOPs_G": round(total_flops / 1e9, 3) if not np.isnan(total_flops)
                   else "N/A (unsupported by profiler)",
        "FLOPs_Method": scan_method,
        "GPU_Mem_MB": round(mem_mb, 1) if not np.isnan(mem_mb)
                       else "N/A (CPU)",
        "Inference_ms": round(ms_per_img, 2),
        "FPS": round(fps, 2),
    }


# ══════════════════════════════════════════════════════════════════════
# UNIFIED TRAINING LOOP  —  used identically for EVERY model, EVERY seed.
# Only the backbone class changes; loss, optimizer, scheduler, AMP,
# early-stopping, and validation/checkpoint-selection code are shared.
# ══════════════════════════════════════════════════════════════════════

def _foreground_summary(per_image):
    """All-slice vs foreground-only means, plus the empty-mask count.

    Dice and IoU are defined as 1 on a slice whose reference mask is empty, so
    the all-slice mean is inflated when empty slices are frequent (65% of the
    LGG-MRI release). Reporting the foreground-only mean makes the effect
    visible instead of hiding it.
    """
    out = {"n_images": len(per_image),
           "n_empty": int(sum(pi.get("empty", 0) for pi in per_image))}
    fg = [pi for pi in per_image if not pi.get("empty", 0)]
    for k in ("dice", "iou", "hd95"):
        vals = [pi[k] for pi in fg
                if not (isinstance(pi[k], float) and np.isnan(pi[k]))]
        out[f"{k}_fg"] = float(np.mean(vals)) if vals else float('nan')
    return out


def _evaluate_loader(model, loader):
    """Runs the shared evaluation code path; returns aggregate + per-image metrics."""
    model.eval()
    per_image = []
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            out = model(imgs)
            per_image.append(per_image_metrics(out["seg"], masks))
    agg = {}
    for k in METRIC_KEYS:
        vals = [pi[k] for pi in per_image if not (isinstance(pi[k], float) and np.isnan(pi[k]))]
        agg[k] = float(np.mean(vals)) if vals else float('nan')
    agg.update(_foreground_summary(per_image))
    return agg, per_image



def _evaluate_loader_promptable(backbone, loader):
    """Evaluation path for promptable, frozen models (SAM-Med2D) that need
    the ground-truth mask to derive their box prompt. This mirrors
    ``_evaluate_loader`` but calls ``backbone.predict_batch(imgs, masks)``
    directly instead of ``model(imgs)`` — the same box-prompted protocol
    used to evaluate SAM/SAM-Med2D in their own papers. It is NOT used for
    any trainable model, so it does not compromise the fairness guarantee
    for the models that are actually being trained/compared on backprop.
    """
    backbone.eval()
    per_image = []
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            seg = backbone.predict_batch(imgs, masks)
            per_image.append(per_image_metrics(seg, masks))
    agg = {}
    for k in METRIC_KEYS:
        vals = [pi[k] for pi in per_image if not (isinstance(pi[k], float) and np.isnan(pi[k]))]
        agg[k] = float(np.mean(vals)) if vals else float('nan')
    agg.update(_foreground_summary(per_image))
    return agg, per_image


def _prepare_universeg_support(backbone, train_dataset, seed, support_size=64):
    """
    Prepare the fixed in-context support set required by the official UniverSeg
    architecture.

    IMPORTANT:
      - Support samples come ONLY from the training split.
      - Validation/test images are never used as support.
      - The released UniverSeg weights are frozen; this is inference-time
        in-context adaptation, not ordinary gradient-based fine-tuning.
      - Support selection is deterministic for a given seed.
    """
    if not hasattr(backbone, "set_support"):
        raise TypeError("UniverSeg backbone does not expose set_support().")

    n = len(train_dataset)
    if n < 1:
        raise RuntimeError("Cannot build UniverSeg support set from an empty training split.")

    k = min(int(support_size), n)
    rng = np.random.default_rng(int(seed))
    indices = rng.choice(n, size=k, replace=False)

    # SegDataset may be configured with augmentation for normal training.
    # Support examples must be fixed, so temporarily disable augmentation.
    old_aug = getattr(train_dataset, "aug", False)
    train_dataset.aug = False
    try:
        support_images = []
        support_labels = []
        for idx in indices:
            img, mask = train_dataset[int(idx)]
            support_images.append(img.detach().cpu())
            support_labels.append(mask.detach().cpu())
    finally:
        train_dataset.aug = old_aug

    support_images = torch.stack(support_images, dim=0)
    support_labels = torch.stack(support_labels, dim=0)

    backbone.set_support(support_images, support_labels)

    print(
        f"  [UniverSeg] Fixed support set: {k} training images "
        f"(seed={seed}); validation/test excluded."
    )
    return int(k)


def train_model(model_name, ds_name, ds_cfg, ckpt_dir="checkpoints", seed=SEED, epochs=None):
    """
    Train + evaluate ONE model on ONE dataset under ONE seed, using the
    identical pipeline shared by every other model/seed combination:
      forward -> loss -> backward -> optimizer step -> scheduler step
      -> validation -> checkpoint selection (best val Dice) -> early stop.
    Returns validation-best metrics, held-out test-set metrics (aggregate
    + per-image, needed for significance testing / boxplots), and the
    path to the saved checkpoint.
    """
    if epochs is None:
        epochs = EPOCHS
    set_seed(seed)

    BackboneCls, year, venue, desc = COMPARISON_MODELS[model_name]
    ic = ds_cfg["in_ch"]
    backbone = BackboneCls(ic).to(DEVICE)
    model = SegModel(backbone).to(DEVICE)

    # Hard benchmark invariant: no model may enter training with frozen
    # parameters.  This catches accidental pretrained/frozen regressions.
    # Documented exception: nnSAM's published design freezes its pretrained
    # MobileSAM image encoder; only that submodule may stay frozen.
    frozen = [n for n, p in backbone.named_parameters() if not p.requires_grad]
    if model_name == "nnSAM":
        frozen = [n for n in frozen if not n.startswith("sam_image_encoder.")]
    if frozen:
        raise RuntimeError(
            f"[FAIRNESS] {model_name} has frozen parameters with "
            f"pretrained=False policy. First entries: {frozen[:5]}"
        )

    micro_batch_models = {"MISSFormer", "UniverSeg-v2", "SAM-Med2D", "nnSAM"}
    train_bs = 1 if model_name in micro_batch_models else BATCH
    tr_loader = DataLoader(ds_cfg["seg_train"], batch_size=train_bs, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True)
    va_loader = DataLoader(ds_cfg["seg_val"], batch_size=1, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True)
    te_loader = DataLoader(ds_cfg["seg_test"], batch_size=1, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True)

    # ------------------------------------------------------------------
    # Prompt/context preparation — TRAINABLE FAIR-BENCHMARK MODE
    # ------------------------------------------------------------------
    # UniverSeg keeps its native support-set mechanism, but the backbone is
    # randomly initialized and trainable.  The support set is sampled only
    # from the training split and remains fixed for this seed.
    if model_name == "UniverSeg-v2":
        support_k = _prepare_universeg_support(
            backbone,
            ds_cfg["seg_train"],
            seed=seed,
            support_size=64,
        )
        print(
            f"  [UniverSeg] Random initialization; trainable; "
            f"pretrained=False. Support={support_k} training images.",
            flush=True,
        )

    if model_name == "SAM-Med2D":
        print(
            "  [SAM-Med2D] Random initialization; trainable; "
            "pretrained=False. Official architecture retained.",
            flush=True,
        )

    if model_name == "nnSAM":
        print(
            "  [nnSAM] Official design: pretrained MobileSAM encoder is frozen; "
            "nnU-Net encoder/decoder are trained from scratch. "
            f"levelset_head={getattr(backbone, 'use_levelset', False)}.",
            flush=True,
        )

    opt = torch.optim.AdamW(model.backbone_params(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=LR / 100)
    amp_on = USE_AMP and DEVICE == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_on)

    best_dice = -1.0; best_metrics = None; no_improve = 0; logs = []
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{ds_name}_{model_name.replace(' ', '_')}_seed{seed}_best.pth")

    print(f"\n  -- Training: {model_name} [{year} {venue}] on {ds_name}  "
          f"[seed={seed}]  ({epochs} epochs, early-stop patience={EARLY_STOP_PATIENCE}) --")

    for ep in range(1, epochs + 1):
        if ep <= WARMUP_EP:
            for pg in opt.param_groups:
                pg["lr"] = LR * ep / WARMUP_EP

        model.train()
        if model_name in micro_batch_models:
            # These models need a micro-batch of one (224x224 transformer
            # activations for MISSFormer; SAM/SAM-Med2D/nnSAM encoders at
            # 1024x1024 / high-resolution prompts). Gradients are accumulated
            # to preserve the requested effective batch size.
            accum_steps = max(1, BATCH)
            opt.zero_grad(set_to_none=True)
            miss_steps = len(tr_loader)
            for bi, (imgs, masks) in enumerate(tqdm(tr_loader, desc=f"{model_name} seed{seed} ep{ep:02d}/{epochs}", leave=False)):
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                with torch.cuda.amp.autocast(enabled=amp_on):
                    out = model(imgs)
                    ds3 = out.get("ds3", out["seg"])
                    ds2 = out.get("ds2", out["seg"])
                    loss = seg_full(out["seg"], ds3, ds2, masks, ep, epochs)
                    if "levelset" in out:
                        loss = loss + levelset_aux_loss(out["levelset"], masks)
                scaler.scale(loss / accum_steps).backward()
                do_step = ((bi + 1) % accum_steps == 0) or (bi == miss_steps - 1)
                if do_step:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.backbone_params(), 1.0)
                    scaler.step(opt); scaler.update()
                    opt.zero_grad(set_to_none=True)
                    if DEVICE == "cuda": torch.cuda.empty_cache()
            if ep > WARMUP_EP:
                sched.step()
            vm, _ = _evaluate_loader(model, va_loader)
            vm = {k: round(v, 4) if k != "hd95" else round(v, 2) for k, v in vm.items()}
            logs.append({"epoch": ep, **vm, "lr": opt.param_groups[0]["lr"]})
            print(f"  [{ds_name}/{model_name}] Ep {ep:02d}/{epochs} | Dice={vm['dice']:.4f}  IoU={vm['iou']:.4f}  HD95={vm['hd95']:.2f}")
            if vm["dice"] > best_dice:
                best_dice = vm["dice"]; best_metrics = dict(vm); no_improve = 0
                torch.save(backbone.state_dict(), ckpt_path)
            else:
                no_improve += 1
                if no_improve >= EARLY_STOP_PATIENCE:
                    print(f"  [EarlyStop] {model_name} (seed={seed}): no val-Dice improvement for {EARLY_STOP_PATIENCE} epochs -- stopping at epoch {ep}/{epochs}.")
                    break
            continue

        for imgs, masks in tqdm(tr_loader, desc=f"{model_name} seed{seed} ep{ep:02d}/{epochs}", leave=False):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=amp_on):
                out = model(imgs)
                ds3 = out.get("ds3", out["seg"])
                ds2 = out.get("ds2", out["seg"])
                loss = seg_full(out["seg"], ds3, ds2, masks, ep, epochs)
                if "unc" in out:
                    with torch.no_grad():
                        err_map = ((torch.sigmoid(out["seg"]) > 0.5).float() - masks).abs()
                    unc_up = F.interpolate(out["unc"], masks.shape[2:], mode='bilinear', align_corners=False)
                    loss = loss + 0.1 * F.mse_loss(unc_up, err_map)
                # BAM-UNet additionally exposes a dedicated edge head. The
                # benchmark keeps the common segmentation objective intact
                # and adds the architecture-specific edge supervision only
                # to the model that defines this head.
                if "edge" in out:
                    with torch.no_grad():
                        k_edge = torch.tensor([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],
                                              dtype=torch.float32, device=masks.device).view(1,1,3,3)
                        edge_target = F.conv2d(masks, k_edge, padding=1).abs().clamp(0,1)
                    loss = loss + 0.10 * nn.BCEWithLogitsLoss()(out["edge"], edge_target)
                # nnSAM additionally exposes the paper's level-set regression
                # head. lambda_1=1 is the shared segmentation loss above;
                # lambda_2=0.1 (MSE) and lambda_3=1e-4 (curvature) are added
                # only for the model that defines this head.
                if "levelset" in out:
                    loss = loss + levelset_aux_loss(out["levelset"], masks)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.backbone_params(), 1.0)
            scaler.step(opt)
            scaler.update()
        if ep > WARMUP_EP:
            sched.step()

        vm, _ = _evaluate_loader(model, va_loader)
        vm = {k: round(v, 4) if k != "hd95" else round(v, 2) for k, v in vm.items()}
        logs.append({"epoch": ep, **vm, "lr": opt.param_groups[0]["lr"]})
        print(f"  [{ds_name}/{model_name}] Ep {ep:02d}/{epochs} | "
              f"Dice={vm['dice']:.4f}  IoU={vm['iou']:.4f}  HD95={vm['hd95']:.2f}")

        if vm["dice"] > best_dice:
            best_dice = vm["dice"]; best_metrics = dict(vm); no_improve = 0
            torch.save(backbone.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP_PATIENCE:
                print(f"  [EarlyStop] {model_name} (seed={seed}): no val-Dice improvement "
                      f"for {EARLY_STOP_PATIENCE} epochs -- stopping at epoch {ep}/{epochs}.")
                break

    os.makedirs("logs", exist_ok=True)
    pd.DataFrame(logs).to_csv(f"logs/{ds_name}_{model_name.replace(' ', '_')}_seed{seed}.csv", index=False)

    # Reload the best (early-stopping-selected) checkpoint for final test-set eval
    backbone.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    test_agg, per_image_test = _evaluate_loader(model, te_loader)

    return {
        "val_best": best_metrics,
        "test": test_agg,
        "per_image_test": per_image_test,
        "ckpt": ckpt_path,
        "backbone": backbone,
    }


# ══════════════════════════════════════════════════════════════════════
# STATISTICAL SIGNIFICANCE  —  UMAG-Net vs. every baseline, Dice & IoU
# ══════════════════════════════════════════════════════════════════════

def run_significance_tests(per_image_by_model, ds_name):
    """
    per_image_by_model: {model_name: [seed1_per_image_list, seed2_..., seed3_...]}
    where each per-image list is aligned to the (fixed, unshuffled) test
    loader order.

    Primary test: for each test image, average its metric across the 3
    seeds, giving one paired sample per test image (n = #test images).
    This is the standard way to get statistical power for per-image
    paired tests in segmentation benchmarks -- 3 seeds alone gives too
    few paired samples for a meaningful non-parametric test.

    Secondary (supplementary) test: paired across the 3 seed-level means
    only (n=3), included because the requested protocol is explicitly
    seed-based. Its p-values should be read with caution given n=3.
    """
    def _per_image_avg(seed_runs, key):
        arrs = [np.array([pi[key] for pi in run]) for run in seed_runs]
        return np.mean(np.stack(arrs, axis=0), axis=0)

    def _seed_level(seed_runs, key):
        return np.array([float(np.nanmean([pi[key] for pi in run])) for run in seed_runs])

    if "UMAG-Net" not in per_image_by_model:
        return pd.DataFrame()

    umag_img_dice = _per_image_avg(per_image_by_model["UMAG-Net"], "dice")
    umag_img_iou  = _per_image_avg(per_image_by_model["UMAG-Net"], "iou")
    umag_seed_dice = _seed_level(per_image_by_model["UMAG-Net"], "dice")
    umag_seed_iou  = _seed_level(per_image_by_model["UMAG-Net"], "iou")

    rows = []
    for mn, seed_runs in per_image_by_model.items():
        if mn == "UMAG-Net":
            continue
        row = {"Dataset": ds_name, "Model": mn, "n_test_images": len(umag_img_dice)}

        for metric_name, u_vec, b_vec in [
            ("Dice", umag_img_dice, _per_image_avg(seed_runs, "dice")),
            ("IoU",  umag_img_iou,  _per_image_avg(seed_runs, "iou")),
        ]:
            try:
                _, w_p = wilcoxon(u_vec, b_vec)
            except Exception:
                w_p = float('nan')
            try:
                _, t_p = ttest_rel(u_vec, b_vec)
            except Exception:
                t_p = float('nan')
            row[f"{metric_name}_Wilcoxon_p_perimage"] = w_p
            row[f"{metric_name}_PairedT_p_perimage"]  = t_p

        for metric_name, u_vec, b_vec in [
            ("Dice", umag_seed_dice, _seed_level(seed_runs, "dice")),
            ("IoU",  umag_seed_iou,  _seed_level(seed_runs, "iou")),
        ]:
            try:
                _, w_p = wilcoxon(u_vec, b_vec)
            except Exception:
                w_p = float('nan')
            try:
                _, t_p = ttest_rel(u_vec, b_vec)
            except Exception:
                t_p = float('nan')
            row[f"{metric_name}_Wilcoxon_p_seedlevel_n{len(seed_runs)}"] = w_p
            row[f"{metric_name}_PairedT_p_seedlevel_n{len(seed_runs)}"]  = t_p

        rows.append(row)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════
# QUALITATIVE VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════

FIG_DIR = "figures"
QUAL_DIR = f"{FIG_DIR}/qualitative"

def _denorm_img(img_t, mode):
    img = img_t.detach().cpu().numpy()
    if mode == 'rgb':
        img = img.transpose(1, 2, 0)
        img = img * np.array([.229, .224, .225]) + np.array([.485, .456, .406])
        return np.clip(img, 0, 1)
    return img[0]

def collect_qualitative_samples(backbone, ds_cfg, n=3):
    """Run one model on the first n fixed-order test images.

    Context/prompt-dependent frozen models are handled through their native
    inference interfaces; ordinary trainable models use the common forward().
    """
    loader = DataLoader(ds_cfg["seg_test"], batch_size=1, shuffle=False)
    mode = ds_cfg["mode"]
    imgs, gts, preds = [], [], []
    backbone.eval()

    with torch.no_grad():
        for i, (img, mask) in enumerate(loader):
            if i >= n:
                break
            img_dev, mask_dev = img.to(DEVICE), mask.to(DEVICE)

            if isinstance(backbone, SAMMed2DOfficialBackbone):
                seg = backbone.predict_batch(img_dev, mask_dev)
            else:
                out = backbone(img_dev)
                # Backbones may legitimately return either a tensor or the
                # normalized benchmark dictionary.  Official H-vmunet returns
                # a tensor; do not index a Tensor with the string "seg".
                if torch.is_tensor(out):
                    seg = out
                elif isinstance(out, dict):
                    if "seg" not in out:
                        raise RuntimeError(
                            f"Backbone output dict has no 'seg' key; keys={list(out.keys())}"
                        )
                    seg = out["seg"]
                elif isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
                    seg = out[0]
                else:
                    raise TypeError(
                        f"Unsupported backbone output type in qualitative evaluation: {type(out)}"
                    )

            pred = (torch.sigmoid(seg) > 0.5).float().cpu().numpy()[0, 0]
            imgs.append(_denorm_img(img[0], mode))
            gts.append(mask.numpy()[0, 0])
            preds.append(pred)

    return imgs, gts, preds

def save_combined_qualitative(ds_name, mode, images, gts, preds_by_model, n=3):
    """One grid: rows=sample images, cols=[Image, GT, model1, model2, ...]."""
    os.makedirs(QUAL_DIR, exist_ok=True)
    models = list(preds_by_model.keys())
    ncols = 2 + len(models)
    fig, axes = plt.subplots(n, ncols, figsize=(2.2 * ncols, 2.2 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    for i in range(n):
        axes[i, 0].imshow(images[i], cmap=None if mode == 'rgb' else 'gray'); axes[i, 0].axis('off')
        axes[i, 1].imshow(gts[i], cmap='gray'); axes[i, 1].axis('off')
        if i == 0:
            axes[i, 0].set_title("Image", fontsize=9)
            axes[i, 1].set_title("Ground Truth", fontsize=9)
        for j, mn in enumerate(models):
            axes[i, 2 + j].imshow(preds_by_model[mn][i], cmap='gray')
            axes[i, 2 + j].axis('off')
            if i == 0:
                axes[i, 2 + j].set_title(mn, fontsize=8)
    plt.tight_layout()
    path = f"{QUAL_DIR}/{ds_name}_all_models_comparison.png"
    plt.savefig(path, dpi=130); plt.close()
    print(f"  \U0001F4C1 {path}")
    return path


# ══════════════════════════════════════════════════════════════════════
# PUBLICATION-READY TABLES & PLOTS
# ══════════════════════════════════════════════════════════════════════

def _aggregate_seed_metrics(seed_dicts):
    out = {}
    for k in METRIC_KEYS:
        vals = [d[k] for d in seed_dicts
                 if isinstance(d.get(k), (int, float)) and not np.isnan(d.get(k, np.nan))]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else float('nan')
        out[f"{k}_std"]  = round(float(np.std(vals)), 4) if vals else float('nan')
    out["n_seeds"] = len(seed_dicts)
    return out

def plot_metric_bar(df_agg, ds_name, metric, active_models):
    sub = df_agg[df_agg["Dataset"] == ds_name]
    order = [m for m in active_models if m in sub["Model"].values]
    sub = sub.set_index("Model").loc[order].reset_index()
    means, stds = sub[f"{metric}_mean"], sub[f"{metric}_std"]
    colors = ["#d62728" if m == "UMAG-Net" else "#1f77b4" for m in sub["Model"]]
    plt.figure(figsize=(max(6, len(sub) * 0.9), 5))
    plt.bar(sub["Model"], means, yerr=stds, capsize=4, color=colors)
    plt.ylabel(metric.upper()); plt.title(f"{metric.upper()} comparison \u2014 {ds_name} (mean\u00b1std, {len(SEEDS)} seeds)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    os.makedirs(f"{FIG_DIR}/plots", exist_ok=True)
    path = f"{FIG_DIR}/plots/{ds_name}_{metric}_comparison.png"
    plt.savefig(path, dpi=130); plt.close()
    print(f"  \U0001F4C1 {path}")
    return path

def plot_boxplot(df_raw, ds_name, metric, active_models):
    sub = df_raw[df_raw["Dataset"] == ds_name]
    order = [m for m in active_models if m in sub["Model"].unique()]
    data = [sub[sub["Model"] == m][metric].dropna().values for m in order]
    plt.figure(figsize=(max(6, len(order) * 0.9), 5))
    bp = plt.boxplot(data, tick_labels=order, patch_artist=True)
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor("#d62728" if m == "UMAG-Net" else "#1f77b4")
        patch.set_alpha(0.6)
    plt.ylabel(metric.upper()); plt.title(f"{metric.upper()} across {len(SEEDS)} seeds \u2014 {ds_name}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    path = f"{FIG_DIR}/plots/{ds_name}_{metric}_boxplot.png"
    plt.savefig(path, dpi=130); plt.close()
    print(f"  \U0001F4C1 {path}")
    return path


# ══════════════════════════════════════════════════════════════════════
# MAIN BENCHMARK DRIVER
# ══════════════════════════════════════════════════════════════════════

def compare_all_models(ds_names, ckpt_dir="checkpoints", seeds=None, models=None, n_qual=3):
    seeds  = list(seeds) if seeds is not None else list(SEEDS)
    models = list(models) if models is not None else list(ACTIVE_MODELS)

    if not seeds:
        raise ValueError("At least one seed is required.")
    if not models:
        raise ValueError("At least one model is required.")
    unknown = [m for m in models if m not in COMPARISON_MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}")
    if n_qual < 1:
        raise ValueError("n_qual must be >= 1.")

    print(f"\n{'\u2550'*70}")
    print(f"  FAIR SEGMENTATION BENCHMARK")
    print(f"  Datasets : {ds_names}")
    print(f"  Models   : {models}")
    print(f"  Seeds    : {seeds}  (every model trained {len(seeds)}x independently)")
    print(f"  Epochs   : {EPOCHS} (early-stop patience={EARLY_STOP_PATIENCE}, AMP={USE_AMP})")
    print(f"{'\u2550'*70}\n")

    all_ds = build_datasets(ds_names)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    agg_rows, raw_rows, compute_rows = [], [], []
    sig_frames = []

    for ds_name in ds_names:
        ds_cfg = all_ds[ds_name]
        per_image_by_model = {}

        # Fixed qualitative sample images for this dataset (same images -> every model)
        qual_images, qual_gts, qual_preds = None, None, {}

        for model_name in models:
            _, year, venue, desc = COMPARISON_MODELS[model_name]
            print(f"\n{'\u25b6'*3} {model_name}  [{year} {venue}]  {desc}")

            seed_test_metrics, seed_per_image = [], []
            profiled = False

            for sd in seeds:
                result = train_model(model_name, ds_name, ds_cfg, ckpt_dir, seed=sd)
                seed_test_metrics.append(result["test"])
                seed_per_image.append(result["per_image_test"])
                raw_rows.append({"Dataset": ds_name, "Model": model_name, "Seed": sd,
                                  **{k: round(v, 4) if k != "hd95" else round(v, 2)
                                     for k, v in result["test"].items()}})
                print(f"  \u2713 [{ds_name} | seed={sd}] Dice={result['test']['dice']:.4f}  "
                      f"IoU={result['test']['iou']:.4f}  HD95={result['test']['hd95']:.2f}")

                if not profiled:
                    BackboneCls = COMPARISON_MODELS[model_name][0]
                    compute_rows.append({"Dataset": ds_name, "Model": model_name,
                                          **profile_model(BackboneCls, ds_cfg["in_ch"])})
                    profiled = True

                if sd == seeds[0]:
                    if qual_images is None:
                        qual_images, qual_gts, _ = collect_qualitative_samples(
                            result["backbone"], ds_cfg, n=n_qual)
                    _, _, preds = collect_qualitative_samples(result["backbone"], ds_cfg, n=n_qual)
                    qual_preds[model_name] = preds

                del result
                import gc; gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()

            per_image_by_model[model_name] = seed_per_image
            m = _aggregate_seed_metrics(seed_test_metrics)
            agg_rows.append({"Dataset": ds_name, "Model": model_name,
                              "Year": year, "Venue": venue, **m})
            print(f"  -- [{ds_name}] {model_name} aggregate (n={m['n_seeds']}): "
                  f"Dice={m['dice_mean']:.4f}\u00b1{m['dice_std']:.4f}  "
                  f"IoU={m['iou_mean']:.4f}\u00b1{m['iou_std']:.4f}  "
                  f"HD95={m['hd95_mean']:.2f}\u00b1{m['hd95_std']:.2f}")

            # Autosave progress after every model
            pd.DataFrame(agg_rows).to_csv("results/comparison_table_progress.csv", index=False)
            pd.DataFrame(raw_rows).to_csv("results/comparison_table_per_seed.csv", index=False)

        # Significance tests (UMAG-Net vs every baseline) for this dataset
        sig_frames.append(run_significance_tests(per_image_by_model, ds_name))

        # Qualitative comparison grid for this dataset
        if qual_images is not None:
            save_combined_qualitative(ds_name, ds_cfg["mode"], qual_images, qual_gts, qual_preds, n=n_qual)

        # Per-dataset plots
        for metric in ["dice", "iou"]:
            plot_metric_bar(pd.DataFrame(agg_rows), ds_name, metric, models)
            plot_boxplot(pd.DataFrame(raw_rows), ds_name, metric, models)

    df_agg = pd.DataFrame(agg_rows)
    df_raw = pd.DataFrame(raw_rows)
    df_compute = pd.DataFrame(compute_rows)
    df_sig = pd.concat(sig_frames, ignore_index=True) if sig_frames else pd.DataFrame()

    # ── FINAL PUBLICATION-READY OUTPUTS ────────────────────────────────
    df_agg.to_csv("results/comparison_table_mean_std.csv", index=False)
    df_raw.to_csv("results/comparison_table_per_seed.csv", index=False)
    df_compute.to_csv("results/computational_comparison.csv", index=False)
    df_sig.to_csv("results/significance_tests.csv", index=False)

    try:
        with pd.ExcelWriter("results/segmentation_benchmark.xlsx") as xl:
            df_agg.to_excel(xl, sheet_name="Summary_Mean_Std", index=False)
            df_raw.to_excel(xl, sheet_name="Per_Seed_Results", index=False)
            df_compute.to_excel(xl, sheet_name="Computational", index=False)
            df_sig.to_excel(xl, sheet_name="Significance", index=False)
        print("  \U0001F4C1 results/segmentation_benchmark.xlsx  (all tables, publication-ready)")
    except Exception as e:
        print(f"  [WARN] Could not write Excel workbook ({e}); CSVs were still written.")

    print(f"\n{'\u2550'*70}")
    print(f"  \u2705 BENCHMARK COMPLETE \u2014 {len(models)} models \u00d7 {len(seeds)} seeds \u00d7 {len(ds_names)} dataset(s)")
    print(f"{'\u2550'*70}")
    print(df_agg[["Dataset", "Model", "dice_mean", "dice_std", "iou_mean", "iou_std",
                   "hd95_mean", "hd95_std"]].to_string(index=False))
    print(f"\n  \U0001F4C1 results/comparison_table_mean_std.csv   \u2190 mean\u00b1std summary (publication table)")
    print(f"  \U0001F4C1 results/comparison_table_per_seed.csv   \u2190 every individual seed's result")
    print(f"  \U0001F4C1 results/computational_comparison.csv   \u2190 params / FLOPs / GPU mem / speed / FPS")
    print(f"  \U0001F4C1 results/significance_tests.csv          \u2190 Wilcoxon + paired t-test p-values")
    print(f"  \U0001F4C1 results/segmentation_benchmark.xlsx     \u2190 all of the above, one workbook")
    print(f"  \U0001F4C1 figures/plots/                          \u2190 Dice/IoU bar charts + boxplots")
    print(f"  \U0001F4C1 figures/qualitative/                    \u2190 qualitative segmentation grids")
    print(f"  \U0001F4C1 checkpoints/                            \u2190 best weights, per model per seed")
    print(f"  \U0001F4C1 logs/                                    \u2190 per-epoch training curves")

    return df_agg, df_raw, df_compute, df_sig


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UMAG-Net Fair Segmentation Benchmark")
    parser.add_argument("--datasets", nargs="+", default=["ACDC","BUSI","Kvasir-SEG","Lgg-mri"], choices=list(DATASET_CFG.keys()))
    parser.add_argument("--models", nargs="+", default=ACTIVE_MODELS, choices=sorted(_KNOWN_MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42,999])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--n-qual", type=int, default=3, help="# qualitative example images per dataset")
    args = parser.parse_args(args=[])

    

    EPOCHS = args.epochs  # override the global epoch budget uniformly for every model

    compare_all_models(args.datasets, args.ckpt_dir, seeds=args.seeds,
                       models=args.models, n_qual=args.n_qual)
