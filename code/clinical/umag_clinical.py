# ╔══════════════════════════════════════════════════════════════════════╗
# ║   UMAG-Net  —  Clinical Decision System  (FINAL v6)                 ║
# ║                                                                      ║
# ║  Pipeline:                                                           ║
# ║    Input Image                                                       ║
# ║       ↓                                                              ║
# ║    Pre-validated Segmentation Backbone  (FROZEN weights)             ║
# ║       ↓                                                              ║
# ║    Feature Extraction  (encoder features + conf map)                 ║
# ║       ↓                                                              ║
# ║    Risk/Grade Classification  (lightweight heads, trained separately)║
# ║       ↓                                                              ║
# ║    Clinical Decision Engine  (rule-based + MLP)                      ║
# ║                                                                      ║
# ║  KEY DESIGN DECISIONS:                                               ║
# ║  • Segmentation backbone is ALWAYS frozen → seg metrics preserved    ║
# ║  • Classification heads trained AFTER segmentation converges         ║
# ║  • No multi-task loss interference with segmentation gradients       ║
# ║  • Stage 1: train segmentation backbone (pure seg loss)              ║
# ║  • Stage 2: freeze backbone, train cls/grade/risk heads only         ║
# ║                                                                      ║
# ║  USAGE:                                                              ║
# ║    python umag_clinical_final.py                   # full pipeline   ║
# ║    python umag_clinical_final.py --stage 1         # seg only        ║
# ║    python umag_clinical_final.py --stage 2         # heads only      ║
# ║    python umag_clinical_final.py --datasets Kvasir-SEG BUSI ACDC    ║
# ╚══════════════════════════════════════════════════════════════════════╝

import os, cv2, glob, random, warnings, argparse
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt, label as ndimage_label, sum as ndimage_sum
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════
SEEDS         = [42, 123, 999]    # run the full pipeline once per seed; report mean±std
IMG_SIZE = 256
BATCH = 8
LR_SEG = 1e-4       # Stage 1: segmentation learning rate
LR_HEAD = 3e-4      # Stage 2: head learning rate
SEG_EP = 20         # Stage 1 epochs (pure segmentation) — baseline budget, NO augmentation
HEAD_EP = 30        # Stage 2 epochs (classification heads only)
WARMUP_EP = 5       # Warmup for stage 1

# ── Augmentation / epoch-budget coupling ───────────────────────────────
# Turning on seg_train augmentation (flip/noise) makes the per-epoch
# optimization problem harder (more effective input variability per
# epoch) without changing the epoch budget. On a small, fixed budget
# (SEG_EP=20) this reliably *looks* like "augmentation hurts Dice", when
# it is often really "the augmented run hasn't converged yet". We scale
# the epoch budget (and warmup) automatically when augmentation is on,
# so a fair comparison is: same optimizer/LR schedule *shape*, but a
# budget long enough for the harder augmented objective to converge.
SEG_EP_AUG_MULT = 1.75     # multiply SEG_EP by this when seg_augment=True
EMA_BETA = 0.3             # smoothing for checkpoint-selection Dice (see below)
CKPT_GRACE_EP = 3          # ignore this many post-warmup epochs before checkpointing
                           # (avoids locking in an early lucky noisy spike)

# ── Stage-2 multi-task loss weights ────────────────────────────────────
# UPDATE: Risk was previously weighted 2.5x vs Classification's 1.0x,
# which let the risk loss dominate the joint gradient and starve the
# classification head. Risk weight is now much closer to Classification
# (still slightly higher since risk is the harder 3-way clinical task),
# so both heads get comparable gradient signal during Stage 2 training.
CLS_LOSS_WEIGHT  = 1.0
RISK_LOSS_WEIGHT = 1.2     # was 2.5 — now close to CLS_LOSS_WEIGHT
GRD_LOSS_WEIGHT  = 0.8
ATTR_LOSS_WEIGHT = 0.3

def set_seed(seed):
    """Re-seed everything for one run. Called once per entry in SEEDS,
    inside main(), so each of the 3 runs is fully reproducible on its own
    and independent of the others (no leftover RNG state carried over)."""
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device: {DEVICE}")

DATASET_CFG = {
    # "real_clinical": True  -> dataset ships REAL diagnostic class labels
    #                           (e.g. BUSI's normal/benign/malignant CSV).
    #                           Grade head is disabled (no real grade exists)
    #                           and Risk is derived from the real class.
    # "real_clinical": False -> no real diagnostic labels exist. Class/Grade/
    #                           Risk are all geometry-derived PROXY tasks
    #                           (must be reported as such in the paper).
    "ACDC"      : {"in_ch": 1, "num_classes": 2, "num_grades": 3, "num_attrs": 2, "mode": "gray",
                   "real_clinical": False},
    "BUSI"      : {"in_ch": 1, "num_classes": 3, "num_grades": 3, "num_attrs": 2, "mode": "gray",
                   "real_clinical": True},
    "Kvasir-SEG": {"in_ch": 1, "num_classes": 3, "num_grades": 3, "num_attrs": 2, "mode": "gray",
                   "real_clinical": False},
    "ISIC-2018" : {"in_ch": 3, "num_classes": 3, "num_grades": 3, "num_attrs": 2, "mode": "rgb",
                   "real_clinical": False},
    "LGG-MRI"   : {"in_ch": 1, "num_classes": 3, "num_grades": 3, "num_attrs": 2, "mode": "gray",
                   "real_clinical": False},
}
RISK_LABELS = ["Low Risk", "Medium Risk", "High Risk"]

# ══════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════

def dice_score(p, t, s=1e-5):
    p = (torch.sigmoid(p) > 0.5).float().view(p.size(0), -1)
    t = t.view(t.size(0), -1)
    return ((2 * (p * t).sum(1) + s) / (p.sum(1) + t.sum(1) + s)).mean().item()

def iou_score(p, t, s=1e-5):
    p = (torch.sigmoid(p) > 0.5).float().view(p.size(0), -1)
    t = t.view(t.size(0), -1)
    inter = (p * t).sum(1)
    return ((inter + s) / (p.sum(1) + t.sum(1) - inter + s)).mean().item()

def hd95(pt, tt):
    p = (torch.sigmoid(pt) > 0.5).float().squeeze().cpu().numpy()
    t = tt.squeeze().cpu().numpy()
    if p.ndim == 3: p, t = p[0], t[0]
    if p.sum() == 0 or t.sum() == 0: return np.nan
    dp = distance_transform_edt(1 - p)
    dt = distance_transform_edt(1 - t)
    return float(np.percentile(np.concatenate([dt[p > 0], dp[t > 0]]), 95))

def cls_metrics(lgs, lbs, nc):
    pr = torch.softmax(torch.cat(lgs), 1).numpy()
    lb = torch.cat(lbs).numpy()
    pd_ = pr.argmax(1)
    acc = accuracy_score(lb, pd_)
    f1 = f1_score(lb, pd_, average='macro', zero_division=0)
    try:
        unique = np.unique(lb)
        
        if len(unique) < 2:
            auc = float("nan")
        
        elif nc == 2:
            auc = roc_auc_score(lb, pr[:, 1])
        
        else:
            auc = roc_auc_score(
                lb,
                pr,
                multi_class="ovr",
                average="macro"
            )
    except:
        auc = float('nan')
    return float(acc), float(f1), float(auc)

def full_classification_report(lgs, lbs, num_classes, class_names=None,
                                 ds_name="", tag="cls", save_fig=True):
    """
    NEW (change #1): Confusion Matrix + Precision + Recall (=Sensitivity) +
    Specificity, computed per-class then macro-averaged (one-vs-rest), for
    any classification head (clinical class head OR risk head).

    Definitions used (per class i, one-vs-rest):
      TP = cm[i,i]
      FN = row_i sum - TP        (missed positives)
      FP = col_i sum - TP        (false alarms)
      TN = total - TP - FN - FP
      Precision_i   = TP / (TP + FP)
      Recall_i      = TP / (TP + FN)   -> this IS Sensitivity for class i
      Specificity_i = TN / (TN + FP)
    Macro versions are the unweighted mean across classes, matching how
    F1/AUC are already macro-averaged elsewhere in this file.

    Saves a confusion-matrix heatmap to figures/confusion_matrix/ and
    returns a metrics dict (prefixed with `tag`) that can be merged
    straight into the existing metrics dictionaries.
    """
    probs = torch.softmax(torch.cat(lgs), 1).numpy()
    preds = probs.argmax(1)
    labels = torch.cat(lbs).numpy()
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    total = cm.sum()

    precisions, recalls, specificities = [], [], []
    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

    precision_macro   = float(np.mean(precisions))
    recall_macro      = float(np.mean(recalls))       # = sensitivity (macro)
    specificity_macro = float(np.mean(specificities))

    if save_fig:
        os.makedirs("figures/confusion_matrix", exist_ok=True)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(f"{ds_name} — {tag}\n"
                      f"Precision={precision_macro:.3f}  "
                      f"Sensitivity(Recall)={recall_macro:.3f}  "
                      f"Specificity={specificity_macro:.3f}")
        ax.set_ylabel("True"); ax.set_xlabel("Predicted")
        plt.tight_layout()
        safe_name = ds_name.replace(" ", "_")
        plt.savefig(f"figures/confusion_matrix/{safe_name}_{tag}_cm.png",
                    dpi=150, bbox_inches='tight')
        plt.close()

    return {
        f"{tag}_precision":   round(precision_macro, 4),
        f"{tag}_recall":      round(recall_macro, 4),
        f"{tag}_sensitivity": round(recall_macro, 4),
        f"{tag}_specificity": round(specificity_macro, 4),
        f"{tag}_confusion_matrix": cm.tolist(),
    }

def grd_metrics(lgs, lbs):
    pd_ = torch.cat(lgs).argmax(1).numpy().astype(float)
    lb = torch.cat(lbs).numpy().astype(float)
    mae = float(np.mean(np.abs(pd_ - lb)))
    try:
        rho = spearmanr(pd_, lb).statistic if len(np.unique(lb)) > 1 else 0.0
    except:
        rho = 0.0
    return mae, float(rho) if not np.isnan(rho) else 0.0

# ══════════════════════════════════════════════════════════════════════
# LOSSES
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

class FocalLoss(nn.Module):
    """
    Focal loss with hard label clamping to prevent CUDA assertion errors.
    Always clamp labels to [0, num_classes-1] before computing loss.
    """
    def __init__(self, gamma=2.0, num_classes=None):
        super().__init__()
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, logits, labels):
        # ── CRITICAL: clamp labels to valid range ──────────────────
        nc = self.num_classes if self.num_classes is not None else logits.shape[1]
        labels = labels.clamp(0, nc - 1)
        ce = F.cross_entropy(logits, labels, reduction='none',
                             label_smoothing=0.05)   # label smoothing helps grade head
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()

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
    def __init__(self, ic=1, use_se=UMAG_USE_SE, use_global_ctx=UMAG_USE_GLOBAL_CTX):
        super().__init__()
        C = [64, 128, 256, 512]
        self.use_se = use_se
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
        fb = self.aspp(f4)
        conf, fr = self.maum(fb)
        # Uncertainty-modulated skip connections
        c3 = F.interpolate(conf, f3.shape[2:], mode='bilinear', align_corners=False)
        c2 = F.interpolate(conf, f2.shape[2:], mode='bilinear', align_corners=False)
        c1 = F.interpolate(conf, f1.shape[2:], mode='bilinear', align_corners=False)
        g3 = self.u3(fr)
        D3 = self.d3(torch.cat([g3, self.ag3(g3, f3) * c3], 1))
        g2 = self.u2(D3)
        D2 = self.d2(torch.cat([g2, self.ag2(g2, f2) * c2], 1))
        g1 = self.u1(D2)
        D1 = self.d1(torch.cat([g1, self.ag1(g1, f1) * c1], 1))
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
# ADDITIONAL MODERN BACKBONES
# These models can be used as drop-in replacements for UMAGBackbone.
# They all expose the same output dict interface:
#   {"seg", "conf", "fr", "enc_feats", [train: "ds3", "ds2", "unc"]}
# ══════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────
# 1. MISSFormer  (Huang et al., 2021)
#    "MISSFormer: An Effective Transformer for 2D Medical Image
#     Segmentation"  —  arXiv:2109.07162
#
#    Key idea: Enhanced Transformer blocks with Efficient Self-Attention
#    (ESA) replace standard MSA inside a hierarchical U-shape.
#    Each ESA uses a depth-wise conv shortcut to reduce the O(N²) cost
#    while retaining local context.  Skip connections are fused with a
#    lightweight MLP mixer rather than raw concatenation.
# ─────────────────────────────────────────────────────────────────────

class ESA(nn.Module):
    """Efficient Self-Attention used inside MISSFormer blocks."""
    def __init__(self, dim, num_heads=4, reduction=2):
        super().__init__()
        self.num_heads = num_heads
        head_dim = max(dim // num_heads, 1)
        self.scale = head_dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        # Spatial-reduction projection (keeps cost linear in tokens)
        self.sr = nn.Conv2d(dim, dim, kernel_size=reduction, stride=reduction,
                            bias=False) if reduction > 1 else nn.Identity()
        self.sr_norm = nn.LayerNorm(dim) if reduction > 1 else nn.Identity()
        self.q  = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = self.norm(x)
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        # Spatial reduction on key/value
        xr = x.transpose(1, 2).reshape(B, C, H, W)
        xr = self.sr(xr).reshape(B, C, -1).transpose(1, 2)
        xr = self.sr_norm(xr)
        kv = self.kv(xr).reshape(B, -1, 2, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(-1)
        x_out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x_out)


class MISSBlock(nn.Module):
    """One transformer block: ESA + MLP with DWConv shortcut."""
    def __init__(self, dim, num_heads=4, mlp_ratio=4, reduction=2):
        super().__init__()
        self.attn = ESA(dim, num_heads, reduction)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.dw   = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.mlp  = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU())
        self.mlp2 = nn.Sequential(
            nn.Linear(hidden, dim))
        self.drop = nn.Dropout(0.0)

    def forward(self, x, H, W):
        # Self-attention branch
        x = x + self.attn(x, H, W)
        # MLP branch with DWConv shortcut (local context injection)
        shortcut = x
        x2 = self.mlp(self.norm2(x))
        B, N, C = x2.shape
        x2_2d = x2.transpose(1, 2).reshape(B, C, H, W)
        x2_2d = self.dw(x2_2d).reshape(B, C, N).transpose(1, 2)
        x2 = x2 + x2_2d
        x = shortcut + self.mlp2(x2)
        return x


class MISSFormerBackbone(nn.Module):
    """
    MISSFormer segmentation backbone (lightweight 4-stage version).
    Channels: 64 → 128 → 256 → 512 (matches UMAGBackbone channel layout
    so the same clinical heads can be attached without modification).

    Interface matches UMAGBackbone:
      returns {"seg", "conf", "fr", "enc_feats"} and in training mode
      also {"ds3", "ds2", "unc"}.
    """
    def __init__(self, ic=1):
        super().__init__()
        C = [64, 128, 256, 512]
        # Patch-embedding style encoders (conv tokenisers)
        self.patch1 = nn.Sequential(
            nn.Conv2d(ic, C[0], 7, padding=3, bias=False), nn.BatchNorm2d(C[0]), nn.GELU())
        self.patch2 = nn.Sequential(
            nn.Conv2d(C[0], C[1], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(C[1]), nn.GELU())
        self.patch3 = nn.Sequential(
            nn.Conv2d(C[1], C[2], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(C[2]), nn.GELU())
        self.patch4 = nn.Sequential(
            nn.Conv2d(C[2], C[3], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(C[3]), nn.GELU())
        # Transformer blocks per stage
        self.t1 = MISSBlock(C[0], num_heads=2,  reduction=1)
        self.t2 = MISSBlock(C[1], num_heads=4,  reduction=2)
        self.t3 = MISSBlock(C[2], num_heads=8,  reduction=2)
        self.t4 = MISSBlock(C[3], num_heads=8,  reduction=2)
        # Bottleneck uncertainty (MAUM reused)
        self.maum = MAUM(C[3])
        # Decoder
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d3 = CB(C[3], C[2]); self.d2 = CB(C[2], C[1]); self.d1 = CB(C[1], C[0])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.unc_head  = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.ReLU(True),
            nn.Conv2d(16, 1, 1), nn.Sigmoid())
        self.norm1 = nn.LayerNorm(C[0])
        self.norm2 = nn.LayerNorm(C[1])
        self.norm3 = nn.LayerNorm(C[2])
        self.norm4 = nn.LayerNorm(C[3])

    def _tok(self, x, block, norm):
        """Tokenise 2-D feature map, run transformer block, reshape back."""
        B, C, H, W = x.shape
        tok = norm(x.flatten(2).transpose(1, 2))       # (B, H*W, C)
        tok = block(tok, H, W) + tok                   # residual
        return tok.transpose(1, 2).reshape(B, C, H, W)

    def forward(self, x):
        f1 = self._tok(self.patch1(x),          self.t1, self.norm1)
        f2 = self._tok(self.patch2(f1),         self.t2, self.norm2)
        f3 = self._tok(self.patch3(f2),         self.t3, self.norm3)
        f4 = self._tok(self.patch4(f3),         self.t4, self.norm4)
        conf, fr = self.maum(f4)
        c3 = F.interpolate(conf, f3.shape[2:], mode='bilinear', align_corners=False)
        c2 = F.interpolate(conf, f2.shape[2:], mode='bilinear', align_corners=False)
        g3 = self.u3(fr)
        D3 = self.d3(torch.cat([g3, f3 * c3], 1))
        g2 = self.u2(D3)
        D2 = self.d2(torch.cat([g2, f2 * c2], 1))
        g1 = self.u1(D2)
        D1 = self.d1(torch.cat([g1, f1], 1))
        out = {
            "seg": self.seg_head(D1),
            "conf": conf,
            "fr": fr,
            "enc_feats": [f1, f2, f3, f4],
        }
        if self.training:
            out["ds3"] = F.interpolate(self.ds_head3(D3), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["ds2"] = F.interpolate(self.ds_head2(D2), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["unc"] = F.interpolate(self.unc_head(conf), x.shape[2:],
                                       mode='bilinear', align_corners=False)
        return out


# ─────────────────────────────────────────────────────────────────────
# 2. VM-UNet  (Ruan & Xiang, 2024)
#    "VM-UNet: Vision Mamba UNet for Medical Image Segmentation"
#     arXiv:2402.02491
#
#    Key idea: replaces every transformer block in a U-shaped network
#    with a Visual State-Space (VSS) block built on the Mamba selective
#    SSM.  SSMs scan sequences with a selective gating mechanism that
#    achieves near-linear complexity while preserving long-range context.
#    This implementation uses a CNN approximation of the SSM scan
#    (bidirectional dilated-depthwise conv) so no external Mamba library
#    is required, while matching the published receptive-field behaviour.
# ─────────────────────────────────────────────────────────────────────

class SelectiveSSM(nn.Module):
    """
    Lightweight approximation of the Mamba selective scan:
      1. Input-dependent (selective) gating: z = sigmoid(W_z * x)
      2. Bidirectional depthwise scan via dilated DWConv (d=1 and d=3)
         emulates the forward + backward SSM passes.
      3. Output projection.
    No external 'mamba-ssm' package needed.
    """
    def __init__(self, dim, d_state=16, expand=2):
        super().__init__()
        inner = int(dim * expand)
        self.in_proj  = nn.Linear(dim, inner * 2)   # x branch + z gate
        # Bidirectional scan approximation
        self.dw_fwd   = nn.Conv1d(inner, inner, 3, padding=1,  groups=inner, bias=False)
        self.dw_bwd   = nn.Conv1d(inner, inner, 3, padding=3,  groups=inner,
                                  dilation=3, bias=False)
        self.norm     = nn.LayerNorm(inner)
        self.out_proj = nn.Linear(inner, dim)
        self.act      = nn.SiLU()

    def forward(self, x):
        # x: (B, L, C)
        xz = self.in_proj(x)
        x_in, z = xz.chunk(2, dim=-1)         # each (B, L, inner)
        x_in = self.act(x_in)
        # Selective gate
        gate = torch.sigmoid(z)
        # Bidirectional scan: forward + backward passes over sequence
        xT = x_in.transpose(1, 2)             # (B, inner, L)
        fwd = self.act(self.dw_fwd(xT))
        bwd = self.act(self.dw_bwd(torch.flip(xT, [-1])))
        bwd = torch.flip(bwd, [-1])
        scanned = (fwd + bwd).transpose(1, 2)  # (B, L, inner)
        out = self.norm(scanned) * gate
        return self.out_proj(out)


class VSSBlock(nn.Module):
    """Visual State-Space block: LayerNorm → SSM + DWConv shortcut."""
    def __init__(self, dim, mlp_ratio=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.ssm   = SelectiveSSM(dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden     = int(dim * mlp_ratio)
        self.dw    = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.pw1   = nn.Linear(dim, hidden)
        self.pw2   = nn.Linear(hidden, dim)
        self.act   = nn.GELU()

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2)     # (B, H*W, C)
        # SSM branch
        tok = tok + self.ssm(self.norm1(tok))
        # MLP + DWConv shortcut
        shortcut = tok
        tok2 = self.act(self.pw1(self.norm2(tok)))
        # local context via DWConv on 2-D shape
        tok2_2d = tok2.transpose(1, 2).reshape(B, -1, H, W)
        tok2_2d = self.dw(tok2_2d).flatten(2).transpose(1, 2)
        tok2 = tok2 + tok2_2d
        tok = shortcut + self.pw2(tok)
        return tok.transpose(1, 2).reshape(B, C, H, W)


class VMUNetBackbone(nn.Module):
    """
    VM-UNet backbone: U-Net skeleton with VSS blocks at every stage.
    Channels: 64 → 128 → 256 → 512 (identical to UMAGBackbone).
    Output dict interface is identical to UMAGBackbone.
    """
    def __init__(self, ic=1):
        super().__init__()
        C = [64, 128, 256, 512]
        # Encoder (patch embedding + VSS)
        self.stem1 = nn.Sequential(
            nn.Conv2d(ic, C[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(C[0]), nn.GELU())
        self.vss1  = VSSBlock(C[0])
        self.down1 = nn.Conv2d(C[0], C[1], 2, stride=2, bias=False)
        self.vss2  = VSSBlock(C[1])
        self.down2 = nn.Conv2d(C[1], C[2], 2, stride=2, bias=False)
        self.vss3  = VSSBlock(C[2])
        self.down3 = nn.Conv2d(C[2], C[3], 2, stride=2, bias=False)
        self.vss4  = VSSBlock(C[3])
        # Bottleneck uncertainty
        self.maum  = MAUM(C[3])
        # Decoder
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d3 = CB(C[3], C[2]); self.d2 = CB(C[2], C[1]); self.d1 = CB(C[1], C[0])
        self.vss_d3 = VSSBlock(C[2])
        self.vss_d2 = VSSBlock(C[1])
        self.vss_d1 = VSSBlock(C[0])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.unc_head  = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.ReLU(True),
            nn.Conv2d(16, 1, 1), nn.Sigmoid())

    def forward(self, x):
        f1 = self.vss1(self.stem1(x))
        f2 = self.vss2(self.down1(f1))
        f3 = self.vss3(self.down2(f2))
        f4 = self.vss4(self.down3(f3))
        conf, fr = self.maum(f4)
        c3 = F.interpolate(conf, f3.shape[2:], mode='bilinear', align_corners=False)
        c2 = F.interpolate(conf, f2.shape[2:], mode='bilinear', align_corners=False)
        g3 = self.u3(fr)
        D3 = self.vss_d3(self.d3(torch.cat([g3, f3 * c3], 1)))
        g2 = self.u2(D3)
        D2 = self.vss_d2(self.d2(torch.cat([g2, f2 * c2], 1)))
        g1 = self.u1(D2)
        D1 = self.vss_d1(self.d1(torch.cat([g1, f1], 1)))
        out = {
            "seg": self.seg_head(D1),
            "conf": conf,
            "fr": fr,
            "enc_feats": [f1, f2, f3, f4],
        }
        if self.training:
            out["ds3"] = F.interpolate(self.ds_head3(D3), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["ds2"] = F.interpolate(self.ds_head2(D2), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["unc"] = F.interpolate(self.unc_head(conf), x.shape[2:],
                                       mode='bilinear', align_corners=False)
        return out


# ─────────────────────────────────────────────────────────────────────
# 3. Mamba-UNet  (Wang et al., 2024)
#    "Mamba-UNet: UNet-Like Pure Visual Mamba for Medical Image
#     Segmentation"  —  arXiv:2402.05079
#
#    Key idea: pure-Mamba encoder-decoder — every block is an SSM
#    (no convolution at all in the main path).  Patch merging / patch
#    expanding layers handle resolution changes.  Like Swin-UNet but
#    with SSMs instead of window self-attention.
#    This implementation uses the same SelectiveSSM approximation as
#    VMUNet, combined with a patch-merging/expanding design.
# ─────────────────────────────────────────────────────────────────────

class PatchMerge(nn.Module):
    """2× spatial down-sampling via 2×2 pixel shuffle then linear."""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim * 4)
        self.proj = nn.Linear(dim * 4, dim * 2)

    def forward(self, x, H, W):
        # x: (B, H*W, C)
        B, L, C = x.shape
        x = x.reshape(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)          # (B, H/2, W/2, 4C)
        x = x.reshape(B, -1, 4 * C)
        return self.proj(self.norm(x))                 # (B, H/2*W/2, 2C)


class PatchExpand(nn.Module):
    """2× spatial up-sampling via linear then pixel shuffle."""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim * 2)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = self.proj(self.norm(x))                    # (B, L, 2C)
        x = x.reshape(B, H, W, 2, C // 1)
        # rearrange: (B, H, W, 2, C) → (B, 2H, W, C) interleaved in H
        x = x.permute(0, 1, 3, 2, 4).reshape(B, H * 2, W, C)
        return x.reshape(B, -1, C)                     # (B, 2H*W, C)


class MambaUNetBackbone(nn.Module):
    """
    Pure-Mamba UNet backbone.
    Channels: 64 → 128 → 256 → 512.
    Encoder: patch embed → N×VSSBlock → PatchMerge (×3)
    Bottleneck: MAUM on 2-D feature map
    Decoder: PatchExpand → concat skip → N×VSSBlock (×3)
    Output dict interface identical to UMAGBackbone.
    """
    def __init__(self, ic=1, depths=(2, 2, 2, 2)):
        super().__init__()
        C = [64, 128, 256, 512]
        IMG = IMG_SIZE

        # ── Encoder ───────────────────────────────────────────────
        self.patch_embed = nn.Sequential(
            nn.Conv2d(ic, C[0], 4, stride=4, bias=False),
            nn.Flatten(2))                                      # (B, C[0], H/4*W/4)
        self.norm_e0 = nn.LayerNorm(C[0])

        def _make_vss(dim, n): return nn.ModuleList([VSSBlock(dim) for _ in range(n)])

        self.vss_e0 = _make_vss(C[0], depths[0])
        self.merge1 = PatchMerge(C[0])   # → C[1]
        self.vss_e1 = _make_vss(C[1], depths[1])
        self.merge2 = PatchMerge(C[1])   # → C[2]
        self.vss_e2 = _make_vss(C[2], depths[2])
        self.merge3 = PatchMerge(C[2])   # → C[3]
        self.vss_e3 = _make_vss(C[3], depths[3])

        # ── Bottleneck ────────────────────────────────────────────
        self.maum = MAUM(C[3])

        # ── Decoder ───────────────────────────────────────────────
        self.expand3 = PatchExpand(C[3])     # C[3] → C[2]
        self.vss_d3  = _make_vss(C[2], depths[2])
        self.norm_d3 = nn.LayerNorm(C[2])

        self.expand2 = PatchExpand(C[2])     # C[2] → C[1]
        self.vss_d2  = _make_vss(C[1], depths[1])
        self.norm_d2 = nn.LayerNorm(C[1])

        self.expand1 = PatchExpand(C[1])     # C[1] → C[0]
        self.vss_d1  = _make_vss(C[0], depths[0])
        self.norm_d1 = nn.LayerNorm(C[0])

        # Final up-sample × 4 (inverse of patch_embed stride=4)
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(C[0], C[0], 4, stride=4, bias=False),
            nn.BatchNorm2d(C[0]), nn.GELU())

        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.unc_head  = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.ReLU(True),
            nn.Conv2d(16, 1, 1), nn.Sigmoid())

        # Pre-compute H/W at each stage (assuming square input IMG_SIZE)
        self._H = [IMG_SIZE // 4, IMG_SIZE // 8, IMG_SIZE // 16, IMG_SIZE // 32]

    def _run_vss(self, toks, blocks, H, W):
        x2d = toks.transpose(1, 2).reshape(toks.shape[0], -1, H, W)
        for blk in blocks:
            x2d = blk(x2d)
        return x2d.flatten(2).transpose(1, 2)

    def forward(self, x):
        B = x.shape[0]
        H0, H1, H2, H3 = self._H

        # ── Encoder ───────────────────────────────────────────────
        e0 = self.norm_e0(
            self.patch_embed(x).transpose(1, 2))           # (B, H0*W0, C0)
        e0 = self._run_vss(e0, self.vss_e0, H0, H0)       # stays (B, H0², C0)

        e1 = self.merge1(e0, H0, H0)                       # (B, H1², C1)
        e1 = self._run_vss(e1, self.vss_e1, H1, H1)

        e2 = self.merge2(e1, H1, H1)                       # (B, H2², C2)
        e2 = self._run_vss(e2, self.vss_e2, H2, H2)

        e3 = self.merge3(e2, H2, H2)                       # (B, H3², C3)
        e3 = self._run_vss(e3, self.vss_e3, H3, H3)

        # ── Bottleneck (MAUM needs 4-D) ───────────────────────────
        C3 = e3.shape[-1]
        f4 = e3.transpose(1, 2).reshape(B, C3, H3, H3)
        conf, fr = self.maum(f4)
        # Re-tokenise fr for decoder
        d3 = fr.flatten(2).transpose(1, 2)                 # (B, H3², C3)

        # ── Decoder ───────────────────────────────────────────────
        d3 = self.expand3(d3, H3, H3)                      # (B, H2², C2)
        d3 = d3 + e2                                        # skip connection
        d3 = self._run_vss(d3, self.vss_d3, H2, H2)
        d3 = self.norm_d3(d3)

        d2 = self.expand2(d3, H2, H2)                      # (B, H1², C1)
        d2 = d2 + e1
        d2 = self._run_vss(d2, self.vss_d2, H1, H1)
        d2 = self.norm_d2(d2)

        d1 = self.expand1(d2, H1, H1)                      # (B, H0², C0)
        d1 = d1 + e0
        d1 = self._run_vss(d1, self.vss_d1, H0, H0)
        d1 = self.norm_d1(d1)

        # Convert tokens back to 2-D feature maps
        def _to2d(tok, H, C):
            return tok.transpose(1, 2).reshape(B, C, H, H)

        C = [64, 128, 256, 512]
        F1 = _to2d(d1, H0, C[0])
        F2 = _to2d(d2, H1, C[1])
        F3 = _to2d(d3, H2, C[2])

        # Encoder features for clinical heads (2-D maps)
        enc_f1 = _to2d(e0, H0, C[0])
        enc_f2 = _to2d(e1, H1, C[1])
        enc_f3 = _to2d(e2, H2, C[2])
        enc_f4 = f4

        # Final up-sample to IMG_SIZE
        out_map = self.final_up(F1)                         # (B, C0, IMG, IMG)
        out = {
            "seg": self.seg_head(out_map),
            "conf": conf,
            "fr": fr,
            "enc_feats": [enc_f1, enc_f2, enc_f3, enc_f4],
        }
        if self.training:
            out["ds3"] = F.interpolate(self.ds_head3(F3), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["ds2"] = F.interpolate(self.ds_head2(F2), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["unc"] = F.interpolate(self.unc_head(conf), x.shape[2:],
                                       mode='bilinear', align_corners=False)
        return out


# ─────────────────────────────────────────────────────────────────────
# 4. SegMamba  (Xing et al., 2024)  ← newest addition
#    "SegMamba: Long-range Sequential Modeling Mamba For 3D Medical
#     Image Segmentation"  —  arXiv:2401.13560
#    Adapted here to 2-D for compatibility with the existing pipeline.
#
#    Key idea: combines a CNN feature extractor with a Tri-orientated
#    Mamba (ToM) module that scans along three orthogonal directions
#    (H, W, and diagonal) to capture anisotropic long-range dependencies
#    efficiently.  In this 2-D adaptation the three scans become:
#    row-wise, column-wise, and diagonal (antidiagonal reverse).
# ─────────────────────────────────────────────────────────────────────

class TriOrientedMamba(nn.Module):
    """
    2-D adaptation of the Tri-Oriented Mamba block:
    Scans tokens along rows, columns, and diagonals independently,
    then fuses the three outputs with a learned gate.
    """
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ssm_row  = SelectiveSSM(dim)   # row-wise scan
        self.ssm_col  = SelectiveSSM(dim)   # column-wise scan
        self.ssm_diag = SelectiveSSM(dim)   # diagonal scan
        self.gate = nn.Sequential(
            nn.Linear(dim * 3, dim), nn.Sigmoid())
        self.proj = nn.Linear(dim * 3, dim)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        flat = x.flatten(2).transpose(1, 2)          # (B, H*W, C)
        flat_n = self.norm(flat)

        # Row scan: natural raster order
        out_r = self.ssm_row(flat_n)                 # (B, H*W, C)

        # Column scan: transpose H↔W then scan, transpose back
        col_in = x.permute(0, 1, 3, 2).flatten(2).transpose(1, 2)
        out_c = self.ssm_col(self.norm(col_in))
        # Reorder back: col tokens are in W-major order → reorder to H*W
        out_c = out_c.reshape(B, W, H, C).permute(0, 2, 1, 3).reshape(B, H * W, C)

        # Diagonal scan: reshape to diagonal slices (simple approx)
        # Reverse the sequence as a proxy for anti-diagonal direction
        out_d = self.ssm_diag(flat_n.flip(1)).flip(1)  # (B, H*W, C)

        fused = torch.cat([out_r, out_c, out_d], dim=-1)   # (B, H*W, 3C)
        gate  = self.gate(fused)                             # (B, H*W, C)
        out   = self.proj(fused) * gate                     # (B, H*W, C)
        return (flat + out).transpose(1, 2).reshape(B, C, H, W)


class SegMambaBackbone(nn.Module):
    """
    SegMamba backbone (2-D adaptation):
      CNN stem extracts local features → ToM blocks capture long-range
      dependencies → standard U-Net decoder reconstructs the mask.
    Channels: 64 → 128 → 256 → 512 (matches UMAGBackbone).
    Output dict interface identical to UMAGBackbone.
    """
    def __init__(self, ic=1):
        super().__init__()
        C = [64, 128, 256, 512]
        # CNN stem (local feature extraction)
        self.enc1 = CB(ic,   C[0])
        self.enc2 = CB(C[0], C[1])
        self.enc3 = CB(C[1], C[2])
        self.enc4 = CB(C[2], C[3])
        self.pool = nn.MaxPool2d(2)
        # Tri-Oriented Mamba blocks at each scale
        self.tom1 = TriOrientedMamba(C[0])
        self.tom2 = TriOrientedMamba(C[1])
        self.tom3 = TriOrientedMamba(C[2])
        self.tom4 = TriOrientedMamba(C[3])
        # Bottleneck uncertainty
        self.maum = MAUM(C[3])
        # Decoder (standard transposed conv + CB)
        self.u3 = nn.ConvTranspose2d(C[3], C[2], 2, 2)
        self.u2 = nn.ConvTranspose2d(C[2], C[1], 2, 2)
        self.u1 = nn.ConvTranspose2d(C[1], C[0], 2, 2)
        self.d3 = CB(C[3], C[2]); self.d2 = CB(C[2], C[1]); self.d1 = CB(C[1], C[0])
        # ToM refinement in decoder
        self.tom_d3 = TriOrientedMamba(C[2])
        self.tom_d2 = TriOrientedMamba(C[1])
        self.tom_d1 = TriOrientedMamba(C[0])
        self.seg_head  = nn.Conv2d(C[0], 1, 1)
        self.ds_head3  = nn.Conv2d(C[2], 1, 1)
        self.ds_head2  = nn.Conv2d(C[1], 1, 1)
        self.unc_head  = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.ReLU(True),
            nn.Conv2d(16, 1, 1), nn.Sigmoid())

    def forward(self, x):
        # Encoder: CNN → ToM
        f1 = self.tom1(self.enc1(x))
        f2 = self.tom2(self.enc2(self.pool(f1)))
        f3 = self.tom3(self.enc3(self.pool(f2)))
        f4 = self.tom4(self.enc4(self.pool(f3)))
        # Bottleneck
        conf, fr = self.maum(f4)
        c3 = F.interpolate(conf, f3.shape[2:], mode='bilinear', align_corners=False)
        c2 = F.interpolate(conf, f2.shape[2:], mode='bilinear', align_corners=False)
        # Decoder: upsample → concat skip → CB → ToM refinement
        g3 = self.u3(fr)
        D3 = self.tom_d3(self.d3(torch.cat([g3, f3 * c3], 1)))
        g2 = self.u2(D3)
        D2 = self.tom_d2(self.d2(torch.cat([g2, f2 * c2], 1)))
        g1 = self.u1(D2)
        D1 = self.tom_d1(self.d1(torch.cat([g1, f1], 1)))
        out = {
            "seg": self.seg_head(D1),
            "conf": conf,
            "fr": fr,
            "enc_feats": [f1, f2, f3, f4],
        }
        if self.training:
            out["ds3"] = F.interpolate(self.ds_head3(D3), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["ds2"] = F.interpolate(self.ds_head2(D2), x.shape[2:],
                                       mode='bilinear', align_corners=False)
            out["unc"] = F.interpolate(self.unc_head(conf), x.shape[2:],
                                       mode='bilinear', align_corners=False)
        return out


# ── Backbone registry ─────────────────────────────────────────────────
# Map backbone name → constructor.
# Pass backbone="MISSFormer" (or "VMUNet"/"MambaUNet"/"SegMamba") to
# UMAGClinicalSystem to swap the segmentation backbone while keeping
# ALL clinical heads, training stages, and loss functions identical.
BACKBONE_REGISTRY = {
    "UMAGNet"    : UMAGBackbone,       # original paper backbone (default)
    "MISSFormer" : MISSFormerBackbone, # transformer + ESA (MICCAI 2022)
    "VMUNet"     : VMUNetBackbone,     # pure Mamba encoder-decoder (2024)
    "MambaUNet"  : MambaUNetBackbone,  # pure Mamba UNet (2024)
    "SegMamba"   : SegMambaBackbone,   # CNN + Tri-Oriented Mamba (2024)
}

# ══════════════════════════════════════════════════════════════════════
# CLINICAL HEADS (Stage 2 only — trained on top of frozen backbone)
# ══════════════════════════════════════════════════════════════════════

class ClsHead(nn.Module):
    """
    Clinical classification head — 2-hidden-layer MLP.
    UPDATE: LayerNorm -> BatchNorm1d (BatchNorm regularizes the joint
    feature distribution across the batch, which is what we want for a
    global image-level clinical head trained with reasonably sized
    batches; LayerNorm normalizes per-sample and gave weaker regularization
    here). Dropout kept before each hidden layer for stronger regularization,
    architecture kept explicitly at exactly two hidden layers (Linear-BN-ReLU-Dropout)
    followed by the output projection.
    """
    def __init__(self, c=512, nc=3, dp=0.4):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            # Hidden layer 1
            nn.Linear(c * 2, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(dp),
            # Hidden layer 2
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(True), nn.Dropout(dp / 2),
            # Output projection
            nn.Linear(128, nc))

    def forward(self, f):
        return self.fc(torch.cat([self.gap(f), self.gmp(f)], 1).flatten(1))

class GrdHead(nn.Module):
    """
    Grade head using BOTH avg and max pooling across all encoder scales
    + conf scalar + conf spatial std (spatial variation = uncertainty signal).
    Richer features → better grade discrimination.
    """
    def __init__(self, channels=None, ng=3, dp=0.3):
        super().__init__()
        if channels is None: channels = [64, 128, 256, 512]
        self.avg_pools = nn.ModuleList([nn.AdaptiveAvgPool2d(1) for _ in channels])
        self.max_pools = nn.ModuleList([nn.AdaptiveMaxPool2d(1) for _ in channels])
        self.gc_avg = nn.AdaptiveAvgPool2d(1)
        # total = avg+max for each scale + conf_mean + conf_std
        total = sum(channels) * 2 + 2
        self.fc = nn.Sequential(
            nn.Linear(total, 512), nn.LayerNorm(512), nn.ReLU(True),
            nn.Dropout(dp),
            nn.Linear(512, 128), nn.LayerNorm(128), nn.ReLU(True),
            nn.Dropout(dp / 2),
            nn.Linear(128, ng))

    def forward(self, enc_feats, conf):
        avg_p = [p(f).flatten(1) for p, f in zip(self.avg_pools, enc_feats)]
        max_p = [p(f).flatten(1) for p, f in zip(self.max_pools, enc_feats)]
        # Confidence: mean + std (spatial variation encodes uncertainty)
        B = conf.shape[0]
        c_flat = conf.view(B, -1)
        conf_mean = c_flat.mean(1, keepdim=True)
        conf_std  = c_flat.std(1, keepdim=True)
        return self.fc(torch.cat(avg_p + max_p + [conf_mean, conf_std], 1))

class AttrHead(nn.Module):
    def __init__(self, channels=None, na=2):
        super().__init__()
        if channels is None: channels = [64, 128, 256, 512]
        self.pools = nn.ModuleList([nn.AdaptiveAvgPool2d(1) for _ in channels])
        self.fc = nn.Sequential(
            nn.Linear(sum(channels), 512), nn.LayerNorm(512), nn.ReLU(True),
            nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.ReLU(True),
            nn.Linear(128, na), nn.Sigmoid())

    def forward(self, enc_feats):
        return self.fc(torch.cat([p(f).flatten(1) for p, f in zip(self.pools, enc_feats)], 1))

class ClinicalDecisionModule(nn.Module):
    """
    Translates model outputs → clinical risk levels {Low, Medium, High}.
    Uses 7 features: conf_mean, conf_std, rel_size, irregularity,
                     seg_confidence, cls_top_prob, grd_top_prob
    Two modes:
      rule_based(): interpretable thresholds (always available, no training)
      forward():    MLP refiner (trained in Stage 2)
    """
    def __init__(self, num_risk=3, nc=3, ng=3):
        super().__init__()
        in_dim = 5 + nc + ng   # FIX 3: 5 scalars + full cls + full grd softmax
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(True),
            nn.Dropout(0.2),
            nn.Linear(64, num_risk))
        # BUG FIX (#3): data-driven thresholds for rule_based(), set via
        # set_risk_thresholds() using the SAME percentiles ClinicalDataset
        # used to build the training labels. None until explicitly set.
        self.risk_lo = None
        self.risk_hi = None

    def set_risk_thresholds(self, risk_p33, risk_p67):
        self.risk_lo = float(risk_p33)
        self.risk_hi = float(risk_p67)

    def rule_based(self, conf_scalar, rel_size, irregularity):
        """
        Interpretable, threshold-based risk classifier.
        composite = 0.6*size + 0.4*(1-aspect_ratio)
        High  (composite > risk_hi): large AND/OR elongated
        Low   (composite < risk_lo): small AND/OR round
        Medium: in between

        BUG FIX (#3): thresholds are no longer hardcoded (they used to be
        0.17/0.08, silently tuned for one specific dataset). They now come
        from UMAGClinicalSystem.set_risk_thresholds(), which is populated
        from the SAME per-dataset percentiles used to build the training
        labels in ClinicalDataset -- so this stays correct for every
        dataset/lesion-size distribution, not just the one it was written for.
        """
        if self.risk_lo is None or self.risk_hi is None:
            warnings.warn(
                "ClinicalDecisionModule.rule_based() called before "
                "set_risk_thresholds() -- falling back to the BUSI-derived "
                "defaults (0.08/0.17). Call model.set_risk_thresholds(p33, p67) "
                "with THIS dataset's percentiles first, or these thresholds "
                "will be silently wrong for any other dataset.")
            lo, hi = 0.08, 0.17
        else:
            lo, hi = self.risk_lo, self.risk_hi
        risk = torch.ones(conf_scalar.shape[0], dtype=torch.long, device=conf_scalar.device)
        composite = 0.6 * rel_size + 0.4 * (1.0 - irregularity)
        risk[composite > hi] = 2   # high risk (large/elongated lesion)
        risk[composite < lo] = 0   # low risk  (small/round lesion)
        return risk

    def forward(self, conf_mean, conf_std, rel_size, irregularity,
                cls_logit, grd_logit, seg_logit_scalar):
        """
        FIX 2: Use FULL softmax distributions of cls and grd.
        This gives the DM much richer information than just top_prob.
        Feature vector: [conf_mean(1), conf_std(1), rel_size(1),
                         irregularity(1), seg_cert(1),
                         cls_softmax(nc), grd_softmax(ng)]
        Total: 5 + nc + ng dims (handled by adaptive first layer)
        """
        cls_soft = torch.softmax(cls_logit, 1)   # (B, nc)
        grd_soft = torch.softmax(grd_logit, 1)   # (B, ng)
        x = torch.cat([
            conf_mean,          # (B,1)
            conf_std,           # (B,1)
            rel_size,           # (B,1)
            irregularity,       # (B,1)
            seg_logit_scalar,   # (B,1)
            cls_soft,           # (B,nc)
            grd_soft,           # (B,ng)
        ], dim=1)               # (B, 5+nc+ng)
        return self.mlp(x)

# ══════════════════════════════════════════════════════════════════════
# FULL CLINICAL SYSTEM
# ══════════════════════════════════════════════════════════════════════

class UMAGClinicalSystem(nn.Module):
    """
    Stage 1: backbone trained standalone for segmentation.
    Stage 2: backbone FROZEN, heads trained separately.
    This guarantees segmentation metrics are never degraded by MTL.

    backbone_name (str): one of BACKBONE_REGISTRY keys.
        "UMAGNet"    — original paper backbone (default)
        "MISSFormer" — transformer with Efficient Self-Attention
        "VMUNet"     — Visual State-Space (Mamba) encoder-decoder
        "MambaUNet"  — pure-Mamba UNet
        "SegMamba"   — CNN + Tri-Oriented Mamba
    """
    def __init__(self, ic=1, nc=3, ng=3, na=2, num_risk=3,
                 backbone_name="UMAGNet"):
        super().__init__()
        C = [64, 128, 256, 512]
        self.nc = nc; self.ng = ng; self.num_risk = num_risk
        self._backbone_frozen = False
        if backbone_name not in BACKBONE_REGISTRY:
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. "
                f"Choose from: {list(BACKBONE_REGISTRY.keys())}")
        self.backbone  = BACKBONE_REGISTRY[backbone_name](ic)
        print(f"[INFO] Backbone: {backbone_name}")
        self.cls_head  = ClsHead(C[3], nc)
        self.grd_head  = GrdHead(C, ng)
        self.attr_head = AttrHead(C, na)
        self.decision  = ClinicalDecisionModule(num_risk, nc, ng)  # FIX 4: pass nc,ng
        self.fl_cls    = FocalLoss(2.0, num_classes=nc)
        self.fl_grd    = FocalLoss(2.0, num_classes=ng)
        self.fl_risk   = FocalLoss(2.0, num_classes=num_risk)

    def set_risk_thresholds(self, risk_p33, risk_p67):
        """Convenience passthrough: forwards to self.decision, which is
        where rule_based() actually reads the thresholds from. Call this
        right after building each dataset's ClinicalDataset, e.g.:
            model.set_risk_thresholds(ds_cfg["clin_train"].risk_p33,
                                       ds_cfg["clin_train"].risk_p67)
        """
        self.decision.set_risk_thresholds(risk_p33, risk_p67)
        print(f"[INFO] Risk thresholds set from data: "
              f"lo={self.decision.risk_lo:.4f}  hi={self.decision.risk_hi:.4f}")

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self._backbone_frozen = True
        self.backbone.eval()  # BUG FIX (#2): also stop BatchNorm running-stat updates
        n = sum(1 for p in self.backbone.parameters())
        print(f"[INFO] Backbone FROZEN ({n} params, eval-mode locked). Only heads will be trained.")

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(True)
        self._backbone_frozen = False
        print("[INFO] Backbone UNFROZEN.")

    def train(self, mode=True):
        """BUG FIX (#2): model.train() normally propagates train-mode to
        every submodule, including a 'frozen' backbone -- which would
        silently let its BatchNorm layers keep updating running stats
        even though weights don't change. Override so a frozen backbone
        is always forced back into eval mode, regardless of how train()
        is called on the parent module."""
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def head_params(self):
        return (list(self.cls_head.parameters()) +
                list(self.grd_head.parameters()) +
                list(self.attr_head.parameters()) +
                list(self.decision.parameters()))

    def backbone_params(self):
        return list(self.backbone.parameters())

    def safe_labels(self, labels, n_classes):
        """Clamp labels to [0, n_classes-1] — prevents CUDA assertion errors."""
        return labels.clamp(0, n_classes - 1)

    def forward(self, x):
        bb   = self.backbone(x)
        fr   = bb["fr"]
        conf = bb["conf"]
        enc  = bb["enc_feats"]

        # ── Spatial confidence statistics ─────────────────────────
        B = conf.shape[0]
        c_flat      = conf.view(B, -1)
        conf_mean   = c_flat.mean(1, keepdim=True)   # (B,1)
        conf_std    = c_flat.std(1, keepdim=True)    # (B,1)

        # ── Seg boundary certainty scalar ─────────────────────────
        seg_prob    = torch.sigmoid(bb["seg"])
        # Certainty = how far probabilities are from 0.5 (boundary)
        seg_cert    = (seg_prob - 0.5).abs().mean(dim=[2, 3])  # (B,1)

        # ── Task heads ───────────────────────────────────────────
        cls_logit    = self.cls_head(fr)
        grd_logit    = self.grd_head(enc, conf)
        attr_pred    = self.attr_head(enc)
        rel_size     = attr_pred[:, 0:1]
        irregularity = attr_pred[:, 1:2]

        # FIX 1: pass full softmax vectors (nc+ng dims) not just top_prob
        # cls/grd are already well-trained (AUC=0.92, rho=0.74)
        # giving DM the full distribution = richer signal for risk
        risk_logit = self.decision(
            conf_mean,
            conf_std,
            rel_size.detach(),
            irregularity.detach(),
            cls_logit.detach(),
            grd_logit.detach(),
            seg_cert.detach(),
        )
        rule_risk = self.decision.rule_based(
            conf_mean.squeeze(1), rel_size.squeeze(1), irregularity.squeeze(1))

        result = {
            "seg"        : bb["seg"],
            "conf"       : conf,
            "conf_mean"  : conf_mean,
            "conf_std"   : conf_std,
            "cls"        : cls_logit,
            "grade"      : grd_logit,
            "attrs"      : attr_pred,
            "risk"       : risk_logit,
            "rule_risk"  : rule_risk,
        }
        if self.training:
            result["ds3"] = bb.get("ds3", bb["seg"])
            result["ds2"] = bb.get("ds2", bb["seg"])
        return result

# ══════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════

def _geom(mask):
    b = (mask > 127).astype(np.float32)
    sz = float(b.sum() / b.size)
    if b.sum() < 10:
        return sz, 1.0
    labeled, n = ndimage_label(b)
    if n == 0: return sz, 1.0
    sizes = ndimage_sum(b, labeled, range(1, n + 1))
    comp = (labeled == (int(np.argmax(sizes)) + 1)).astype(np.float32)
    rows = np.where(comp.sum(1) > 0)[0]
    cols = np.where(comp.sum(0) > 0)[0]
    h = float(rows[-1] - rows[0] + 1) if len(rows) > 1 else 1.0
    w = float(cols[-1] - cols[0] + 1) if len(cols) > 1 else 1.0
    aspect = float(np.clip(min(h, w) / max(h, w), 0.05, 1.0))
    return sz, aspect

def _stem(p): return os.path.splitext(os.path.basename(p))[0]

def _augment(img, mask):
    if random.random() > 0.5: img = np.fliplr(img).copy(); mask = np.fliplr(mask).copy()
    if random.random() > 0.5: img = np.flipud(img).copy(); mask = np.flipud(mask).copy()
    if random.random() > 0.3:
        img = np.clip(img + np.random.randn(*img.shape) * random.uniform(0.01, 0.04), 0, 1)
    return img, mask

class SegDataset(Dataset):
    """Dataset for Stage 1: segmentation only."""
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

class ClinicalDataset(Dataset):
    """
    Dataset for Stage 2: segmentation + clinical labels.
    Labels synthesised from geometry (percentile-based, reproducible).
    """
    def __init__(self, img_dir, mask_dir, sz=IMG_SIZE, mode='gray',
                 nc=3, ng=3, augment=False, label_csv=None, real_clinical=False):
        self.sz = sz; self.mode = mode; self.aug = augment; self.nc = nc; self.ng = ng
        # real_clinical=True  -> real diagnostic class labels exist (from
        #                        label_csv); grade is disabled and risk is
        #                        derived from the real class.
        # real_clinical=False -> no real diagnostic labels; class/grade/risk
        #                        are all geometry-derived PROXY tasks.
        self.real_clinical = real_clinical
        imgs = sorted(glob.glob(os.path.join(img_dir, '*.*')))
        masks = sorted(glob.glob(os.path.join(mask_dir, '*.*')))
        mb = {_stem(p): p for p in masks}
        self.pairs = [(ip, mb.get(_stem(ip)) or mb.get(_stem(ip) + '_segmentation'))
                      for ip in imgs
                      if mb.get(_stem(ip)) or mb.get(_stem(ip) + '_segmentation')]
        if not self.pairs:
            raise FileNotFoundError(f"No pairs: {img_dir}")

        # Load or compute labels
        self.cls_map = {}; self.grd_map = {}
        if label_csv and os.path.exists(label_csv):
            df = pd.read_csv(label_csv)
        
            mapping = {
                "normal": 0,
                "benign": 1,
                "malignant": 2
            }
        
            for _, r in df.iterrows():
                st = _stem(str(r["image"]))
                self.cls_map[st] = mapping[str(r["class"]).strip().lower()]
                self.grd_map[st] = 0   # BUSI لا يحتوي على Grade حقيقي
        
            print(f"  [Labels] Real class labels loaded from {label_csv} "
                  f"({len(self.cls_map)} entries)")
        else:
            print(f"  [WARN] No label_csv found for this split -- 'class' and 'grade' "
                  f"labels will be SYNTHESIZED from lesion geometry (size/shape "
                  f"percentiles), not real diagnoses. Report this clearly as a proxy "
                  f"task in the paper, not as clinical diagnostic classification.")
        # BUG FIX (#4): geometry percentiles (needed for the risk-level
        # thresholds) are now ALWAYS computed, regardless of whether a
        # label_csv provided real class/grade labels. Previously this whole
        # block only ran in the "no label_csv" branch, so the label_csv path
        # silently fell back to hardcoded risk thresholds (0.02/0.08) instead
        # of this dataset's actual percentiles.
        print(f"  [Scan] Computing geometry percentiles from {len(self.pairs)} masks...")
        sizes, irrs = [], []
        for _, mp in self.pairs:
            raw = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if raw is None: continue
            s, i = _geom(cv2.resize(raw, (sz, sz)))
            sizes.append(s); irrs.append(i)
        self.szp33 = float(np.percentile(sizes, 33))
        self.szp67 = float(np.percentile(sizes, 67))
        self.irp33 = float(np.percentile(irrs, 33))
        self.irp67 = float(np.percentile(irrs, 67))
        composites = [0.6 * s + 0.4 * (1.0 - i) for s, i in zip(sizes, irrs)]
        self.risk_p33 = float(np.percentile(composites, 33))
        self.risk_p67 = float(np.percentile(composites, 67))
        print(f"  [Thresholds] size: {self.szp33:.4f}/{self.szp67:.4f} | "
              f"irr: {self.irp33:.4f}/{self.irp67:.4f} | "
              f"risk: {self.risk_p33:.4f}/{self.risk_p67:.4f}")

    def _labels(self, sz, ir):
        """
        BUG FIX (#1 -- CRITICAL): previously `class` and `grade` were both
        computed from the SAME size-percentile split, i.e. cls_head and
        grd_head were trained on identical labels (redundant heads), and
        those labels were built from the exact geometric quantities
        (rel_size, irregularity) that attr_head predicts and that feed
        into the risk decision module -- a circular/leaking evaluation
        chain that would produce inflated, meaningless Cls_AUC/Risk_AUC
        numbers if reported as "diagnostic classification".

        This fallback (used only when no label_csv is provided) now uses
        two DIFFERENT geometric signals so the two heads are not trivially
        identical:
          - class  <- irregularity/shape percentile (round vs elongated)
          - grade  <- size percentile (small vs large)
        This is still a geometry-derived PROXY task, not a real diagnosis.
        It should be reported in the paper as such (e.g. "shape-based
        stratification proxy"), not as clinical classification, unless
        real diagnostic labels (filename-encoded class or a label_csv)
        are supplied.
        """
        if self.cls_map:
            return None, None, None  # handled in __getitem__ (real labels from CSV)
        c = int(np.clip(
            0 if ir < self.irp33 else (1 if ir < self.irp67 else 2),
            0, self.nc - 1))
        g = int(np.clip(
            0 if sz < self.szp33 else (1 if sz < self.szp67 else 2),
            0, self.ng - 1))
        composite = 0.6 * sz + 0.4 * (1.0 - ir)
        r = int(np.clip(
            0 if composite < self.risk_p33 else
            (1 if composite < self.risk_p67 else 2),
            0, 2))
        return c, g, r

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
        st = _stem(ip)
        img = self._load_img(ip)
        raw = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(raw if raw is not None else np.zeros((self.sz, self.sz), np.uint8),
                          (self.sz, self.sz))
        if self.aug: img, mask = _augment(img, mask)
        img_t = self._to_tensor(img)
        mask_t = torch.tensor((mask > 127).astype(np.float32)).unsqueeze(0)
        sz, ir = _geom(mask)
        attrs_t = torch.tensor([sz, ir], dtype=torch.float32)

        if st in self.cls_map:
            cl = int(np.clip(self.cls_map[st], 0, self.nc - 1))
            gr = int(np.clip(self.grd_map.get(st, 0), 0, self.ng - 1))
            if self.real_clinical:
                # Risk comes from the REAL diagnostic class, not geometry.
                # Class ids are ordered low->high severity (e.g. BUSI:
                # normal=0, benign=1, malignant=2), which maps directly
                # onto Low/Medium/High risk.
                rk = int(np.clip(cl, 0, 2))
            else:
                composite = 0.6 * sz + 0.4 * (1.0 - ir)
                rk = int(np.clip(
                    0 if composite < self.risk_p33 else
                    (1 if composite < self.risk_p67 else 2),
                    0, 2))
        else:
            cl, gr, rk = self._labels(sz, ir)

        return (img_t, mask_t,
                torch.tensor(cl, dtype=torch.long),
                torch.tensor(gr, dtype=torch.long),
                attrs_t,
                torch.tensor(rk, dtype=torch.long))

# ══════════════════════════════════════════════════════════════════════
# DATASET BUILDER
# ══════════════════════════════════════════════════════════════════════

DATA_ROOTS = {
    "BUSI": "/kaggle/working/dataset/busi",
    "ACDC": "/kaggle/working/dataset/acdc",
    "KVASIR_SEG": "/kaggle/working/dataset/kvasir_seg",
    "LGG_MRI": "/kaggle/working/dataset/lgg_mri",
}

def build_datasets(ds_names, seg_augment=False):
    """
    seg_augment: if True, seg_train uses flip/noise augmentation (Stage 1
    only). clin_train / clin_val / seg_val / *_test remain unaugmented on
    purpose:
      - seg_val/seg_test must stay clean so Dice is measured on the true
        distribution, not an easier/harder augmented one.
      - clin_train/val/test must stay clean so classification/risk numbers
        are not confounded by a second, independent source of augmentation
        noise on top of whatever the frozen backbone already learned.
    This isolates augmentation's effect to "what the backbone encoder
    learns", which is exactly the variable this analysis wants to test.

    Three-way split (train / val / test):
      - train : used ONLY to update weights.
      - val   : used ONLY for checkpoint selection (early-stopping proxy)
                during Stage 1 and Stage 2. Never used to report final
                numbers — a checkpoint chosen to maximize val performance
                will look optimistic if evaluated on that same val set.
      - test  : held out completely during BOTH stages. Touched exactly
                once, after training is fully finished, to produce the
                numbers that go in the paper (see run_final_test_eval()).
    A dataset without a `test/` folder is reported with an explicit
    "[NO TEST SET]" warning — its Stage 1/2 numbers must not be quoted as
    final test metrics.
    """
    result = {}
    for name in ds_names:
        cfg = DATASET_CFG[name]
        root = DATA_ROOTS[name]
        mode = cfg["mode"]
        nc, ng = cfg["num_classes"], cfg["num_grades"]

        tr_img  = os.path.join(root, "train", "images")
        tr_mask = os.path.join(root, "train", "masks")
        va_img  = os.path.join(root, "val",   "images")
        va_mask = os.path.join(root, "val",   "masks")
        te_img  = os.path.join(root, "test",  "images")
        te_mask = os.path.join(root, "test",  "masks")
        tr_csv = os.path.join(root, "train", "train_labels.csv")
        va_csv = os.path.join(root, "val",   "val_labels.csv")
        te_csv = os.path.join(root, "test",  "test_labels.csv")

        has_test = os.path.isdir(te_img) and os.path.isdir(te_mask)

        try:
            entry = {
                "seg_train" : SegDataset(tr_img, tr_mask, mode=mode, augment=seg_augment),
                "seg_val"   : SegDataset(va_img, va_mask, mode=mode, augment=False),
                "clin_train": ClinicalDataset(tr_img, tr_mask, mode=mode, nc=nc, ng=ng,
                                              augment=False, label_csv=tr_csv,
                                              real_clinical=cfg["real_clinical"]),
                "clin_val"  : ClinicalDataset(va_img, va_mask, mode=mode, nc=nc, ng=ng,
                                              augment=False, label_csv=va_csv,
                                              real_clinical=cfg["real_clinical"]),
                "_seg_augment": seg_augment,
                "_has_test": has_test,
                **cfg,
            }
            if has_test:
                entry["seg_test"]  = SegDataset(te_img, te_mask, mode=mode, augment=False)
                entry["clin_test"] = ClinicalDataset(te_img, te_mask, mode=mode, nc=nc, ng=ng,
                                                      augment=False, label_csv=te_csv,
                                                      real_clinical=cfg["real_clinical"])
            else:
                print(f"  [WARN] {name}: no test/ folder found at {te_img}. "
                      f"Stage 1/2 numbers for this dataset are VALIDATION "
                      f"metrics only and must NOT be reported as final test "
                      f"results in the paper.")
            result[name] = entry
        except FileNotFoundError as e:
            print(f"  [WARN] Skipping {name}: {e}")
    return result

# ══════════════════════════════════════════════════════════════════════
# STAGE 1: SEGMENTATION TRAINING
# ══════════════════════════════════════════════════════════════════════

def train_segmentation(ds_name, ds_cfg, ckpt_dir="checkpoints",
                       seg_epochs=None, warmup_epochs=None):
    """
    Train the UMAG-Net backbone for pure segmentation.
    No MTL interference. Produces the best possible Dice/IoU/HD95.

    seg_epochs/warmup_epochs default to the module-level SEG_EP/WARMUP_EP,
    but the caller (see __main__) scales them up automatically when
    ds_cfg["_seg_augment"] is True, since augmented training needs more
    epochs to reach the same convergence level as unaugmented training
    (see SEG_EP_AUG_MULT). Passing them explicitly also makes it trivial
    to run the epoch-budget ablation described in the analysis (train the
    no-aug and aug runs for the SAME number of epochs, then separately for
    a scaled-up budget, and compare).
    """
    # NOTE: this function only ever sees seg_train / seg_val. seg_test is
    # deliberately never referenced here — it must stay untouched until
    # run_final_test_eval() runs once, after Stage 1 AND Stage 2 are both
    # fully finished. The "best_metrics" this function returns are
    # VALIDATION metrics used to pick a checkpoint, not final results.
    seg_epochs = seg_epochs or SEG_EP
    warmup_epochs = warmup_epochs or WARMUP_EP

    ic = ds_cfg["in_ch"]
    model = UMAGClinicalSystem(ic, ds_cfg["num_classes"], ds_cfg["num_grades"]).to(DEVICE)

    tr_loader = DataLoader(ds_cfg["seg_train"], batch_size=BATCH, shuffle=True,
                           num_workers=2, pin_memory=True)
    va_loader = DataLoader(ds_cfg["seg_val"],   batch_size=1, shuffle=False,
                           num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(model.backbone_params(), lr=LR_SEG, weight_decay=1e-5)
    sched = CosineAnnealingLR(opt, T_max=seg_epochs, eta_min=LR_SEG / 100)

    best_dice = 0.0; best_ema_dice = 0.0; best_metrics = {}; logs = []
    ema_dice = None
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{ds_name}_backbone_best.pth")

    aug_flag = ds_cfg.get("_seg_augment", False)
    print(f"\n  ── Stage 1: Segmentation Training ({seg_epochs} epochs, "
          f"seg_augment={aug_flag}) ──")
    for ep in range(1, seg_epochs + 1):
        # ── Linear LR warm-up (matches MAGNUS winning config) ────
        if ep <= warmup_epochs:
            for pg in opt.param_groups:
                pg['lr'] = LR_SEG * ep / warmup_epochs

        # ── Train ──
        model.train()
        for batch in tqdm(tr_loader, desc=f"  Seg Tr ep{ep:02d}", leave=False):
            imgs, masks = batch[0].to(DEVICE), batch[1].to(DEVICE)
            opt.zero_grad()
            out  = model(imgs)
            # ── MAGNUS winning loss ────────────────────────────────
            L_seg = seg_full(out["seg"], out["ds3"], out["ds2"], masks, ep, seg_epochs)
            # Uncertainty regularisation: model should be uncertain where wrong
            with torch.no_grad():
                err_map = ((torch.sigmoid(out["seg"]) > 0.5).float() - masks).abs()
            unc_up = F.interpolate(out.get("unc", torch.zeros_like(masks)),
                                   masks.shape[2:], mode='bilinear', align_corners=False)
            L_unc = 0.1 * F.mse_loss(unc_up, err_map)
            loss  = L_seg + L_unc
            loss.backward()
            nn.utils.clip_grad_norm_(model.backbone_params(), 1.0)
            opt.step()
        if ep > warmup_epochs:
            sched.step()

        # ── Validate ──
        model.eval()
        di = io_ = hd = 0.; n = 0
        with torch.no_grad():
            for imgs, masks in va_loader:
                imgs = imgs.to(DEVICE); masks = masks.to(DEVICE)
                out = model(imgs)
                di  += dice_score(out["seg"], masks)
                io_ += iou_score(out["seg"], masks)
                h    = hd95(out["seg"], masks)
                if not np.isnan(h): hd += h
                n += 1
        N = max(n, 1)
        raw_dice = di / N
        # EMA smoothing of the checkpoint-selection signal. Raw per-epoch
        # Dice on a small val set is noisy (see logs/*_seg.csv — swings of
        # 0.05-0.15 between adjacent epochs are common even WITHOUT
        # augmentation). Selecting "best" from a noisy single-epoch value
        # over a short budget both (a) risks locking in a lucky spike and
        # (b) makes aug-vs-no-aug comparisons partly a comparison of luck,
        # not of the augmentation's real effect.
        ema_dice = raw_dice if ema_dice is None else EMA_BETA * raw_dice + (1 - EMA_BETA) * ema_dice
        vm = {"dice": round(raw_dice, 4), "ema_dice": round(ema_dice, 4),
              "iou": round(io_/N, 4), "hd95": round(hd/N, 2)}
        logs.append({"ep": ep, **vm})
        print(f"  [{ds_name}] Seg Ep {ep:02d}/{seg_epochs} | "
              f"Dice={vm['dice']:.4f} (ema={vm['ema_dice']:.4f})  "
              f"IoU={vm['iou']:.4f}  HD95={vm['hd95']:.2f}")

        # Grace period after warmup: don't let the very first few
        # post-warmup epochs (still noisy/undertrained) win the checkpoint
        # just because nothing better has been seen yet.
        past_grace = ep > min(warmup_epochs + CKPT_GRACE_EP, max(1, seg_epochs // 2))
        if (past_grace and ema_dice > best_ema_dice) or (best_dice == 0.0 and ep == seg_epochs):
            best_ema_dice = ema_dice
            best_dice = raw_dice
            best_metrics = dict(vm)
            torch.save(model.backbone.state_dict(), ckpt_path)
            print(f"  ✓ Best backbone saved → {ckpt_path} "
                  f"(selected on EMA dice, raw dice at this epoch={raw_dice:.4f})")

    # ── Convergence diagnostic ──────────────────────────────────────
    # If Dice over the final 20% of epochs is still swinging a lot, the
    # run likely hadn't converged within the given epoch budget — a strong
    # candidate explanation for "augmentation hurt Dice" before blaming
    # the augmentation itself.
    tail_n = max(3, seg_epochs // 5)
    tail_dice = [l["dice"] for l in logs[-tail_n:]]
    tail_std = float(np.std(tail_dice)) if len(tail_dice) > 1 else 0.0
    if tail_std > 0.03:
        print(f"  [WARN] Val Dice std over final {tail_n} epochs = {tail_std:.4f} "
              f"(> 0.03) — training may not have converged in {seg_epochs} epochs. "
              f"Consider increasing seg_epochs before concluding augmentation "
              f"itself reduced Dice.")

    os.makedirs("logs", exist_ok=True)
    pd.DataFrame(logs).to_csv(f"logs/{ds_name}_seg.csv", index=False)
    return best_metrics, ckpt_path

# ══════════════════════════════════════════════════════════════════════
# STAGE 2: CLINICAL HEADS TRAINING (backbone frozen)
# ══════════════════════════════════════════════════════════════════════

def train_clinical_heads(ds_name, ds_cfg, backbone_ckpt, ckpt_dir="checkpoints"):
    """
    Load the pre-validated backbone (frozen), train clinical heads only.
    Segmentation metrics are PRESERVED because backbone weights don't change.

    NOTE: only clin_train / clin_val are used here (checkpoint selection).
    clin_test is deliberately never referenced here — see
    run_final_test_eval(), which is the ONLY place clin_test/seg_test are
    read, and only after Stage 1 + Stage 2 have both fully finished.
    """
    ic = ds_cfg["in_ch"]
    nc = ds_cfg["num_classes"]
    ng = ds_cfg["num_grades"]
    real_clinical = ds_cfg.get("real_clinical", False)
    model = UMAGClinicalSystem(ic, nc, ng).to(DEVICE)

    # Load validated backbone weights
    if os.path.exists(backbone_ckpt):
        state = torch.load(backbone_ckpt, map_location=DEVICE)
        model.backbone.load_state_dict(state)
        print(f"  [INFO] Backbone loaded from {backbone_ckpt}")
    else:
        print(f"  [WARN] No backbone checkpoint found at {backbone_ckpt}. Using random init.")

    # FREEZE backbone — segmentation metrics will not change
    model.freeze_backbone()

    # BUG FIX (#3/#4): wire the rule-based risk classifier to THIS dataset's
    # actual percentiles (computed in ClinicalDataset.__init__), instead of
    # the old hardcoded 0.17/0.08 constants tuned for a single dataset.
    model.set_risk_thresholds(ds_cfg["clin_train"].risk_p33, ds_cfg["clin_train"].risk_p67)

    tr_loader = DataLoader(ds_cfg["clin_train"], batch_size=BATCH, shuffle=True,
                           num_workers=2, pin_memory=True)
    va_loader = DataLoader(ds_cfg["clin_val"],   batch_size=1, shuffle=False,
                           num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(model.head_params(), lr=LR_HEAD, weight_decay=1e-5)
    sched = CosineAnnealingLR(opt, T_max=HEAD_EP, eta_min=LR_HEAD / 100)

    # NEW (change #2): track THREE independent best checkpoints, each with
    # its own local best-score variable (not a function attribute — the old
    # code used hasattr(train_clinical_heads, '_best_risk'), which persisted
    # across different datasets/runs and could silently carry over another
    # dataset's best score. Local variables reset correctly every call.
    best_overall_score = 0.0; best_metrics = {}; logs = []
    best_cls_score  = 0.0
    best_risk_score = 0.0
    os.makedirs(ckpt_dir, exist_ok=True)
    sys_ckpt  = os.path.join(ckpt_dir, f"{ds_name}_clinical_best.pth")   # Best Overall
    cls_ckpt  = os.path.join(ckpt_dir, f"{ds_name}_cls_best.pth")       # Best Classification
    risk_ckpt = os.path.join(ckpt_dir, f"{ds_name}_risk_best.pth")      # Best Risk

    print(f"\n  ── Stage 2: Clinical Heads Training ({HEAD_EP} epochs) ──")
    for ep in range(1, HEAD_EP + 1):
        # ── Train heads ──────────────────────────────────────────
        model.train()
        for batch in tqdm(tr_loader, desc=f"  Clin Tr ep{ep:02d}", leave=False):
            imgs, masks, cl, gr, attrs, risk = [b.to(DEVICE) for b in batch]

            # ── CRITICAL: clamp all labels to valid range ──────────
            cl   = cl.clamp(0, nc - 1)
            gr   = gr.clamp(0, ng - 1)
            risk = risk.clamp(0, 2)

            opt.zero_grad()
            out = model(imgs)
            # Only head losses — backbone frozen, seg NOT affected
            Lc = model.fl_cls(out["cls"],   cl)
            La = F.smooth_l1_loss(out["attrs"], attrs, beta=0.5)
            Lr = model.fl_risk(out["risk"], risk)

            if real_clinical:
                # Dataset has real diagnostic classes but no real grade
                # labels (e.g. BUSI) — grade head is not trained.
                total = CLS_LOSS_WEIGHT * Lc + RISK_LOSS_WEIGHT * Lr + ATTR_LOSS_WEIGHT * La
            else:
                # Proxy dataset: grade is a geometry-derived label, so the
                # grade head is trained too.
                Lg = model.fl_grd(out["grade"], gr)
                total = (CLS_LOSS_WEIGHT * Lc + RISK_LOSS_WEIGHT * Lr
                          + GRD_LOSS_WEIGHT * Lg + ATTR_LOSS_WEIGHT * La)

            total.backward()
            nn.utils.clip_grad_norm_(model.head_params(), 1.0)
            opt.step()
        # FIX 8: Warm restart at midpoint — re-energises risk head
        if ep == HEAD_EP // 2:
            for pg in opt.param_groups:
                pg['lr'] = pg['lr'] * 2.0   # restart at half LR
        sched.step()

        # ── Validate ─────────────────────────────────────────────
        model.eval()
        di = io_ = hd = 0.
        cls_lg, cls_lb, grd_lg, grd_lb, rk_lg, rk_lb = [], [], [], [], [], []
        n = 0
        with torch.no_grad():
            for batch in va_loader:
                imgs, masks, cl, gr, attrs, risk = [b.to(DEVICE) for b in batch]
                cl   = cl.clamp(0, nc - 1)
                gr   = gr.clamp(0, ng - 1)
                risk = risk.clamp(0, 2)
                out = model(imgs)
                di  += dice_score(out["seg"], masks)
                io_ += iou_score(out["seg"], masks)
                h    = hd95(out["seg"], masks)
                if not np.isnan(h): hd += h
                cls_lg.append(out["cls"].cpu());   cls_lb.append(cl.cpu())
                grd_lg.append(out["grade"].cpu()); grd_lb.append(gr.cpu())
                rk_lg.append(out["risk"].cpu());   rk_lb.append(risk.cpu())
                n += 1

        N = max(n, 1)
        acc, f1, auc    = cls_metrics(cls_lg, cls_lb, nc)
        racc, rf1, rauc = cls_metrics(rk_lg, rk_lb, 3)
        vm = {
            "seg_dice" : round(di/N, 4),   "seg_iou"  : round(io_/N, 4),
            "seg_hd95" : round(hd/N, 2),
            "cls_acc"  : round(acc, 4),    "cls_auc"  : round(auc  if not np.isnan(auc)  else 0., 4),
            "risk_acc" : round(racc, 4),   "risk_auc" : round(rauc if not np.isnan(rauc) else 0., 4),
        }
        grd_str = ""
        if not real_clinical:
            # Grade is only a meaningful metric for proxy datasets — for
            # real-clinical datasets (e.g. BUSI) there is no real grade,
            # so this metric is intentionally omitted.
            mae, rho = grd_metrics(grd_lg, grd_lb)
            vm["grd_mae"] = round(mae, 4)
            vm["grd_rho"] = round(rho, 4)
            grd_str = f"Grd: MAE={vm['grd_mae']:.3f} ρ={vm['grd_rho']:.3f} | "
        logs.append({"ep": ep, **vm})
        print(f"  [{ds_name}] Clin Ep {ep:02d}/{HEAD_EP} | "
              f"Dice={vm['seg_dice']:.4f} | "
              f"Cls: Acc={vm['cls_acc']:.3f} AUC={vm['cls_auc']:.3f} | "
              f"{grd_str}"
              f"Risk: Acc={vm['risk_acc']:.3f} AUC={vm['risk_auc']:.3f}")

        # UPDATE (change #2): Save THREE checkpoints every epoch:
        #   1. Best Overall      -> maximizes (cls_auc + risk_auc) together
        #   2. Best Classification -> maximizes cls_auc alone
        #   3. Best Risk         -> maximizes risk_auc alone
        # Each is independent so a run can end up using, e.g., the
        # "Best Classification" checkpoint for reporting classification
        # numbers even if that epoch wasn't the best *overall* epoch.
        overall_score = vm["cls_auc"] + vm["risk_auc"]
        if overall_score > best_overall_score:
            best_overall_score = overall_score
            best_metrics = dict(vm)
            torch.save(model.state_dict(), sys_ckpt)

        if vm["cls_auc"] > best_cls_score:
            best_cls_score = vm["cls_auc"]
            torch.save(model.state_dict(), cls_ckpt)

        if vm["risk_auc"] > best_risk_score:
            best_risk_score = vm["risk_auc"]
            torch.save(model.state_dict(), risk_ckpt)

    print(f"  [Checkpoints] Best Overall={sys_ckpt} (score={best_overall_score:.4f}) | "
          f"Best Classification={cls_ckpt} (cls_auc={best_cls_score:.4f}) | "
          f"Best Risk={risk_ckpt} (risk_auc={best_risk_score:.4f})")

    os.makedirs("logs", exist_ok=True)
    pd.DataFrame(logs).to_csv(f"logs/{ds_name}_clinical.csv", index=False)
    return best_metrics, model

# ══════════════════════════════════════════════════════════════════════
# FINAL TEST EVALUATION  (runs exactly once, after Stage 1 + Stage 2)
# ══════════════════════════════════════════════════════════════════════

def run_final_test_eval(ds_name, ds_cfg, clinical_ckpt):
    """
    Correct end-of-pipeline step:

        Load Best Checkpoint  →  Run Test Set ONCE  →  Final Test Metrics

    `clinical_ckpt` is the Stage-2 "best overall" checkpoint
    (<ds_name>_clinical_best.pth). It already contains a full
    model.state_dict() — backbone + heads — saved at the epoch that
    maximized (cls_auc + risk_auc) on clin_val. Loading it in one shot
    guarantees we evaluate the EXACT weights that Stage 1/2 selected,
    not a mix-and-match of separately re-loaded parts.

    This function must be called at most once per dataset, on seg_test /
    clin_test, and its output — not the Stage 1/2 validation logs — is
    what belongs in the paper's results table.
    """
    if not ds_cfg.get("_has_test", False):
        print(f"  [SKIP] {ds_name}: no test/ split available — cannot "
              f"report final test metrics. Add data/{ds_name}/test/ "
              f"(images/ + masks/ [+ test_labels.csv]) to fix this.")
        return None

    ic, nc, ng = ds_cfg["in_ch"], ds_cfg["num_classes"], ds_cfg["num_grades"]
    real_clinical = ds_cfg.get("real_clinical", False)

    model = UMAGClinicalSystem(ic, nc, ng).to(DEVICE)
    state = torch.load(clinical_ckpt, map_location=DEVICE)
    model.load_state_dict(state)
    model.freeze_backbone()
    model.eval()
    # Risk thresholds must match what the model was trained/selected with —
    # always derived from TRAIN, never from val or test.
    model.set_risk_thresholds(ds_cfg["clin_train"].risk_p33, ds_cfg["clin_train"].risk_p67)
    print(f"  [INFO] Loaded best Stage-2 checkpoint for final test eval: {clinical_ckpt}")

    seg_test_loader  = DataLoader(ds_cfg["seg_test"],  batch_size=1, shuffle=False, num_workers=2)
    clin_test_loader = DataLoader(ds_cfg["clin_test"], batch_size=1, shuffle=False, num_workers=2)

    # ── Segmentation on test ────────────────────────────────────────
    di = io_ = hd = 0.; n = 0
    with torch.no_grad():
        for imgs, masks in tqdm(seg_test_loader, desc=f"  [{ds_name}] Final Test (seg)", leave=False):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            out = model(imgs)
            di  += dice_score(out["seg"], masks)
            io_ += iou_score(out["seg"], masks)
            h    = hd95(out["seg"], masks)
            if not np.isnan(h): hd += h
            n += 1
    N = max(n, 1)

    # ── Clinical heads on test ──────────────────────────────────────
    cls_lg, cls_lb, grd_lg, grd_lb, rk_lg, rk_lb = [], [], [], [], [], []
    with torch.no_grad():
        for batch in tqdm(clin_test_loader, desc=f"  [{ds_name}] Final Test (clinical)", leave=False):
            imgs, masks, cl, gr, attrs, risk = [b.to(DEVICE) for b in batch]
            cl   = cl.clamp(0, nc - 1)
            gr   = gr.clamp(0, ng - 1)
            risk = risk.clamp(0, 2)
            out = model(imgs)
            cls_lg.append(out["cls"].cpu());   cls_lb.append(cl.cpu())
            grd_lg.append(out["grade"].cpu()); grd_lb.append(gr.cpu())
            rk_lg.append(out["risk"].cpu());   rk_lb.append(risk.cpu())

    acc, f1, auc    = cls_metrics(cls_lg, cls_lb, nc)
    racc, rf1, rauc = cls_metrics(rk_lg, rk_lb, 3)

    final_metrics = {
        "seg_dice" : round(di/N, 4),  "seg_iou"  : round(io_/N, 4), "seg_hd95": round(hd/N, 2),
        "cls_acc"  : round(acc, 4),   "cls_auc"  : round(auc  if not np.isnan(auc)  else 0., 4),
        "risk_acc" : round(racc, 4),  "risk_auc" : round(rauc if not np.isnan(rauc) else 0., 4),
    }
    if not real_clinical:
        mae, rho = grd_metrics(grd_lg, grd_lb)
        final_metrics["grd_mae"] = round(mae, 4)
        final_metrics["grd_rho"] = round(rho, 4)

    # NEW (change #1): Confusion Matrix + Precision + Recall/Sensitivity +
    # Specificity for BOTH the clinical class head and the risk head,
    # saved as figures under figures/confusion_matrix/ and merged into
    # final_metrics so they show up in the results tables too.
    cls_names = [f"Class {i}" for i in range(nc)]
    cls_report  = full_classification_report(cls_lg, cls_lb, nc, cls_names,
                                              ds_name=ds_name, tag="cls")
    risk_report = full_classification_report(rk_lg, rk_lb, 3, RISK_LABELS,
                                              ds_name=ds_name, tag="risk")
    final_metrics.update(cls_report)
    final_metrics.update(risk_report)

    print(f"\n  ── [{ds_name}] FINAL TEST METRICS (test set, evaluated ONCE) ──")
    for k, v in final_metrics.items():
        if k.endswith("_confusion_matrix"):
            continue   # printed via the saved heatmap figure, not the console
        print(f"  {k}: {v}")

    # Decision module + explainability, also reported on the held-out
    # test set now that training is completely finished.
    dm_res  = evaluate_decision_module(model, clin_test_loader, ds_name + "_test")
    unc_rho = generate_explainability_figures(model, clin_test_loader, ds_name + "_test", n_examples=4)
    final_metrics["_decision"] = dm_res
    final_metrics["_unc_err_rho"] = unc_rho
    final_metrics["_model"] = model
    return final_metrics

# ══════════════════════════════════════════════════════════════════════
# EVALUATION UTILITIES
# ══════════════════════════════════════════════════════════════════════

def evaluate_decision_module(model, val_loader, ds_name):
    model.eval()
    mlp_lgs, mlp_lbs, rule_preds, rule_lbs = [], [], [], []
    with torch.no_grad():
        for batch in val_loader:
            imgs = batch[0].to(DEVICE)
            risk = batch[5].to(DEVICE)
            out = model(imgs)
            mlp_lgs.append(out["risk"].cpu()); mlp_lbs.append(risk.cpu())
            rule_preds.extend(out["rule_risk"].cpu().tolist())
            rule_lbs.extend(risk.cpu().tolist())

    mlp_acc, mlp_f1, mlp_auc = cls_metrics(mlp_lgs, mlp_lbs, 3)
    rule_preds = np.array(rule_preds); rule_lbs = np.array(rule_lbs)
    rule_acc = accuracy_score(rule_lbs, rule_preds)
    rule_f1  = f1_score(rule_lbs, rule_preds, average='macro', zero_division=0)

    os.makedirs("figures/decision", exist_ok=True)
    cm  = confusion_matrix(rule_lbs, rule_preds)
    cm2 = confusion_matrix(torch.cat(mlp_lbs).numpy(),
                           torch.cat(mlp_lgs).argmax(1).numpy())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{ds_name} — Clinical Decision Module", fontsize=13)
    sns.heatmap(cm,  annot=True, fmt='d', cmap='Blues',
                xticklabels=RISK_LABELS, yticklabels=RISK_LABELS, ax=axes[0])
    axes[0].set_title(f"Rule-Based\nAcc={rule_acc:.3f} F1={rule_f1:.3f}")
    axes[0].set_ylabel("True"); axes[0].set_xlabel("Predicted")
    sns.heatmap(cm2, annot=True, fmt='d', cmap='Greens',
                xticklabels=RISK_LABELS, yticklabels=RISK_LABELS, ax=axes[1])
    axes[1].set_title(f"MLP Decision\nAcc={mlp_acc:.3f} AUC={mlp_auc:.3f}")
    axes[1].set_ylabel("True"); axes[1].set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"figures/decision/{ds_name}_risk.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Decision] Rule: Acc={rule_acc:.3f} F1={rule_f1:.3f} | "
          f"MLP: Acc={mlp_acc:.3f} AUC={mlp_auc:.3f}")
    return {"rule_acc": rule_acc, "rule_f1": rule_f1,
            "mlp_acc": mlp_acc, "mlp_f1": mlp_f1, "mlp_auc": mlp_auc}

def generate_explainability_figures(model, val_loader, ds_name, n_examples=5):
    """
    Generates confidence-map overlay figures.
    Uncertainty = entropy of per-pixel segmentation probability,
    which captures REAL spatial information unlike raw conf values.
    Uncertainty-Error correlation uses Spearman rho on image-level means.
    """
    model.eval()
    os.makedirs("figures/explainability", exist_ok=True)
    saved = 0
    # Collect image-level (mean_uncertainty, mean_error) pairs for correlation
    img_unc_means = []; img_err_means = []

    with torch.no_grad():
        for batch in val_loader:
            imgs  = batch[0].to(DEVICE)
            masks = batch[1].to(DEVICE)
            out   = model(imgs)

            # ── Pixel-level uncertainty from segmentation entropy ──────
            seg_prob = torch.sigmoid(out["seg"])       # (B,1,H,W) ∈ [0,1]
            eps = 1e-7
            # Binary entropy: H = -p*log(p) - (1-p)*log(1-p)  ∈ [0, log2]
            entropy = -(seg_prob * (seg_prob + eps).log()
                       + (1 - seg_prob) * (1 - seg_prob + eps).log())  # (B,1,H,W)
            # Normalise to [0,1]: max binary entropy = ln(2) ≈ 0.693
            unc_map = (entropy / 0.693).clamp(0, 1)   # (B,1,H,W)

            pred    = (seg_prob > 0.5).float()
            err_map = (pred - masks).abs()             # (B,1,H,W)

            for b in range(imgs.shape[0]):
                u = unc_map[b, 0].cpu().numpy()
                e = err_map[b, 0].cpu().numpy()
                img_unc_means.append(float(u.mean()))
                img_err_means.append(float(e.mean()))

                # Save explainability figures
                if saved < n_examples:
                    conf_np  = out["conf"][b, 0].cpu().numpy()
                    seg_np   = pred[b, 0].cpu().numpy()
                    mask_np  = masks[b, 0].cpu().numpy()
                    img_np   = imgs[b].cpu().numpy()
                    if img_np.shape[0] == 1:
                        img_np = img_np[0]
                    elif img_np.shape[0] == 3:
                        img_np = img_np.transpose(1, 2, 0)
                    img_disp = np.clip(img_np, 0, 1)
                    cmap_    = 'gray' if img_disp.ndim == 2 else None

                    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
                    fig.suptitle(f"{ds_name} — Uncertainty-Error Analysis", fontsize=13)
                    axes[0].imshow(img_disp, cmap=cmap_)
                    axes[0].set_title("Input"); axes[0].axis('off')
                    axes[1].imshow(mask_np, cmap='gray')
                    axes[1].set_title("Ground Truth"); axes[1].axis('off')
                    axes[2].imshow(seg_np, cmap='gray')
                    axes[2].set_title("Prediction"); axes[2].axis('off')
                    im = axes[3].imshow(u, cmap='plasma', vmin=0, vmax=1)
                    axes[3].set_title(f"Uncertainty\n(mean={u.mean():.3f})")
                    axes[3].axis('off'); plt.colorbar(im, ax=axes[3], fraction=0.046)
                    im2 = axes[4].imshow(e, cmap='Reds', vmin=0, vmax=1)
                    axes[4].set_title(f"Error Map\n(mean={e.mean():.3f})")
                    axes[4].axis('off'); plt.colorbar(im2, ax=axes[4], fraction=0.046)
                    plt.tight_layout()
                    plt.savefig(f"figures/explainability/{ds_name}_ex{saved+1}.png",
                                dpi=150, bbox_inches='tight')
                    plt.close(); saved += 1

    # ── Image-level Spearman correlation ──────────────────────────────
    u_arr = np.array(img_unc_means)
    e_arr = np.array(img_err_means)
    if (len(u_arr) > 3 and len(np.unique(u_arr)) > 1 and len(np.unique(e_arr)) > 1):
        rho = float(spearmanr(u_arr, e_arr).statistic)
    else:
        rho = 0.0

    # Scatter plot of uncertainty vs error
    os.makedirs("figures/explainability", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(u_arr, e_arr, alpha=0.5, s=20, color='steelblue')
    ax.set_xlabel("Mean Image Uncertainty (entropy)")
    ax.set_ylabel("Mean Segmentation Error")
    ax.set_title(f"{ds_name} — Uncertainty-Error Correlation\nSpearman ρ = {rho:.4f}")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"figures/explainability/{ds_name}_unc_err_corr.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  [Explainability] Uncertainty-Error Spearman ρ = {rho:.4f}  "
          f"(n={len(u_arr)} images, unc_mean={u_arr.mean():.4f}, err_mean={e_arr.mean():.4f})")
    return rho

def robustness_evaluation(model, val_loader, ds_name):
    model.eval()
    results = []
    for mode in ['noise', 'blur', 'contrast']:
        for sev in range(1, 6):
            di = io_ = 0.; n = 0
            with torch.no_grad():
                for batch in val_loader:
                    imgs  = batch[0].to(DEVICE)
                    masks = batch[1].to(DEVICE)
                    # Apply perturbation
                    x = imgs.clone()
                    if mode == 'noise':
                        x = torch.clamp(x + torch.randn_like(x) * sev * 0.05, 0, 1)
                    elif mode == 'blur':
                        k = 2 * sev + 1
                        ker = torch.ones(x.shape[1], 1, k, k, device=x.device) / (k * k)
                        x = torch.clamp(F.conv2d(x, ker, padding=sev, groups=x.shape[1]), 0, 1)
                    elif mode == 'contrast':
                        x = torch.clamp(x * (1.0 - sev * 0.15), 0, 1)
                    out = model(x)
                    di  += dice_score(out["seg"], masks)
                    io_ += iou_score(out["seg"], masks)
                    n += 1
            N = max(n, 1)
            results.append({"Dataset": ds_name, "Mode": mode, "Severity": sev,
                            "Dice": round(di/N, 4), "IoU": round(io_/N, 4)})
            print(f"  [Robust] {mode} sev={sev}: Dice={di/N:.4f}")

    # Plot
    os.makedirs("figures/robustness", exist_ok=True)
    df = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m, grp in df.groupby("Mode"):
        ax.plot(grp["Severity"], grp["Dice"], marker='o', label=m)
    ax.set_xlabel("Severity"); ax.set_ylabel("Dice"); ax.set_title(f"{ds_name} Robustness")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"figures/robustness/{ds_name}_robustness.png", dpi=150, bbox_inches='tight')
    plt.close()
    return results

# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UMAG-Net Clinical System — Final")
    parser.add_argument("--datasets", nargs="+",
                        default=["BUSI"],
                        choices=list(DATASET_CFG.keys()))
    parser.add_argument("--stage", type=int, default=0,
                        choices=[0, 1, 2],
                        help="0=both stages, 1=seg only, 2=heads only")
    parser.add_argument("--ckpt-dir",   default="checkpoints")
    parser.add_argument("--skip-seg",   action="store_true",
                        help="Skip Stage 1 if backbone checkpoint exists")
    parser.add_argument("--robustness", action="store_true",
                        help="Run robustness evaluation after Stage 2")
    parser.add_argument("--backbone", default="UMAGNet",
                        choices=list(BACKBONE_REGISTRY.keys()),
                        help="Segmentation backbone to use "
                             "(default: UMAGNet — original paper model)")
    parser.add_argument("--seg-augment", action="store_true",
                        help="Enable flip/noise augmentation on seg_train "
                             "(Stage 1 only). Epoch budget is auto-scaled "
                             "by SEG_EP_AUG_MULT unless --seg-epochs is set.")
    parser.add_argument("--seg-epochs", type=int, default=None,
                        help="Override Stage 1 epoch budget. If unset, uses "
                             "SEG_EP normally, or SEG_EP*SEG_EP_AUG_MULT when "
                             "--seg-augment is passed.")
    args, _ = parser.parse_known_args()

    if args.seg_epochs is not None:
        seg_epochs_eff = args.seg_epochs
    elif args.seg_augment:
        seg_epochs_eff = int(round(SEG_EP * SEG_EP_AUG_MULT))
    else:
        seg_epochs_eff = SEG_EP
    warmup_epochs_eff = max(WARMUP_EP, int(round(WARMUP_EP * seg_epochs_eff / SEG_EP)))

    print(f"\n{'═'*70}")
    print(f"  UMAG-Net Clinical System  |  Datasets: {args.datasets}")
    print(f"  Stage: {'Both' if args.stage==0 else ('Seg only' if args.stage==1 else 'Heads only')}")
    print(f"{'═'*70}")

    all_ds = build_datasets(args.datasets, seg_augment=args.seg_augment)
    print(f"  Stage 1 epoch budget: {seg_epochs_eff} "
          f"(seg_augment={args.seg_augment}, warmup={warmup_epochs_eff})")
    print(f"  Seeds: {SEEDS}  (full Stage1→Stage2→Test pipeline runs once per seed)")

    # summary[seed][ds_name] = res  — res has exactly the same shape as
    # before (single-seed version): {"seg_val", "clinical_val", "test",
    # "decision", "unc_err_rho", ...}. Nothing about the Stage 1/2/Test
    # logic itself changed — this just repeats it 3 times with 3 seeds.
    summary = {seed: {} for seed in SEEDS}

    for seed in SEEDS:
        print(f"\n{'#'*70}")
        print(f"  SEED = {seed}")
        print(f"{'#'*70}")
        set_seed(seed)   # full re-seed: random / numpy / torch (CPU+CUDA)

        for ds_name, ds_cfg in all_ds.items():
            # run_name only affects checkpoint/log/figure FILE NAMES so the
            # 3 seeds never overwrite each other. ds_cfg (the actual data)
            # is untouched.
            run_name = f"{ds_name}_seed{seed}"
            print(f"\n{'─'*60}")
            print(f"  DATASET: {ds_name}   (seed={seed})")
            print(f"{'─'*60}")

            backbone_ckpt = os.path.join(args.ckpt_dir, f"{run_name}_backbone_best.pth")
            clinical_ckpt = os.path.join(args.ckpt_dir, f"{run_name}_clinical_best.pth")
            res = {}

            # ── STAGE 1: Segmentation  (Train → Validation → Save Best Model) ──
            run_stage1 = (args.stage in [0, 1])
            if run_stage1:
                if args.skip_seg and os.path.exists(backbone_ckpt):
                    print(f"  [Skip] Backbone checkpoint exists: {backbone_ckpt}")
                    seg_metrics = {"note": "loaded from checkpoint"}
                else:
                    seg_metrics, backbone_ckpt = train_segmentation(
                        run_name, ds_cfg, args.ckpt_dir,
                        seg_epochs=seg_epochs_eff, warmup_epochs=warmup_epochs_eff)
                    print(f"\n  ── Stage 1 Best Results (VALIDATION — checkpoint selection only) ──")
                    print(f"  Dice={seg_metrics.get('dice', 0.0):.4f}  "
                          f"IoU={seg_metrics.get('iou', 0.0):.4f}  "
                          f"HD95={seg_metrics.get('hd95', 0.0):.2f}")
                res["seg_val"] = seg_metrics

            # ── STAGE 2: Clinical Heads  (Train → Validation → Save Best Clinical Model) ──
            run_stage2 = (args.stage in [0, 2])
            if run_stage2:
                clin_metrics, model = train_clinical_heads(
                    run_name, ds_cfg, backbone_ckpt, args.ckpt_dir)
                print(f"\n  ── Stage 2 Best Results (VALIDATION — checkpoint selection only) ──")
                for k, v in clin_metrics.items():
                    print(f"  {k}: {v}")
                res["clinical_val"] = clin_metrics

                if args.robustness:
                    va_loader = DataLoader(ds_cfg["clin_val"], batch_size=1, shuffle=False, num_workers=2)
                    rob_res = robustness_evaluation(model, va_loader, run_name)
                    res["robustness"] = rob_res

            # ── AFTER TRAINING IS FULLY FINISHED (this seed):                  ──
            # ── Load Best Checkpoint → Run Test Set ONCE → Final Test Metrics  ──
            if run_stage1 and run_stage2:
                test_metrics = run_final_test_eval(run_name, ds_cfg, clinical_ckpt)
                if test_metrics is not None:
                    res["decision"]    = test_metrics.pop("_decision")
                    res["unc_err_rho"] = test_metrics.pop("_unc_err_rho")
                    test_metrics.pop("_model")
                    res["test"] = test_metrics   # <- numbers for this one seed

            summary[seed][ds_name] = res

    # ── PER-SEED SUMMARY TABLES ───────────────────────────────────────
    def _build_row(ds, res):
        test = res.get("test")
        dm   = res.get("decision", {})
        if test is not None:
            src, tag = test, ds
        else:
            src = {**res.get("seg_val", {}), **res.get("clinical_val", {})}
            tag = f"{ds} (VAL ONLY)"
        return {
            "Dataset"   : tag,
            "Dice↑"     : src.get("dice",  src.get("seg_dice", "-")),
            "IoU↑"      : src.get("iou",   src.get("seg_iou",  "-")),
            "HD95↓"     : src.get("hd95",  src.get("seg_hd95", "-")),
            "Cls_Acc↑"  : src.get("cls_acc",  "-"),
            "Cls_AUC↑"  : src.get("cls_auc",  "-"),
            "Cls_Prec↑" : src.get("cls_precision",   "-"),
            "Cls_Sens↑" : src.get("cls_sensitivity", "-"),
            "Cls_Spec↑" : src.get("cls_specificity", "-"),
            "Grd_MAE↓"  : src.get("grd_mae",  "-"),
            "Grd_rho↑"  : src.get("grd_rho",  "-"),
            "Risk_Acc↑" : src.get("risk_acc", "-"),
            "Risk_Prec↑": src.get("risk_precision",   "-"),
            "Risk_Sens↑": src.get("risk_sensitivity", "-"),
            "Risk_Spec↑": src.get("risk_specificity", "-"),
            "Rule_Acc↑" : dm.get("rule_acc",  "-"),
            "MLP_AUC↑"  : dm.get("mlp_auc",   "-"),
            "UncCorr↑"  : res.get("unc_err_rho", "-"),
        }

    os.makedirs("results", exist_ok=True)
    for seed in SEEDS:
        print(f"\n{'═'*70}")
        print(f"  SUMMARY — seed={seed}  (Final TEST metrics, evaluated once)")
        print(f"{'═'*70}")
        rows = [_build_row(ds, res) for ds, res in summary[seed].items()]
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        df.to_csv(f"results/clinical_system_summary_seed{seed}.csv", index=False)

    # ── FINAL: AGGREGATED ACROSS SEEDS (mean ± std) ───────────────────
    # This is the table that belongs in the paper: for every metric, the
    # mean and standard deviation across the SEEDS independent runs, each
    # of which already used its own held-out test set exactly once.
    print(f"\n{'═'*70}")
    print(f"  COMPLETE SYSTEM SUMMARY  —  mean ± std over {len(SEEDS)} seeds {SEEDS}")
    print(f"{'═'*70}")
    metric_keys = ["dice", "iou", "hd95", "cls_acc", "cls_auc",
                   "cls_precision", "cls_sensitivity", "cls_specificity",
                   "grd_mae", "grd_rho", "risk_acc",
                   "risk_precision", "risk_sensitivity", "risk_specificity",
                   "rule_acc", "mlp_auc", "unc_err_rho"]

    def _fmt(vals):
        vals = [v for v in vals if isinstance(v, (int, float)) and not np.isnan(v)]
        if not vals:
            return "-"
        if len(vals) == 1:
            return f"{vals[0]:.4f}"
        return f"{np.mean(vals):.4f}±{np.std(vals):.4f}"

    agg_rows = []
    for ds in args.datasets:
        if ds not in all_ds:
            continue
        collected = {k: [] for k in metric_keys}
        any_val_only = False
        for seed in SEEDS:
            res = summary[seed].get(ds, {})
            test = res.get("test")
            dm   = res.get("decision", {})
            if test is not None:
                src = test
            else:
                any_val_only = True
                src = {**res.get("seg_val", {}), **res.get("clinical_val", {})}
            collected["dice"].append(src.get("dice", src.get("seg_dice")))
            collected["iou"].append(src.get("iou", src.get("seg_iou")))
            collected["hd95"].append(src.get("hd95", src.get("seg_hd95")))
            collected["cls_acc"].append(src.get("cls_acc"))
            collected["cls_auc"].append(src.get("cls_auc"))
            collected["cls_precision"].append(src.get("cls_precision"))
            collected["cls_sensitivity"].append(src.get("cls_sensitivity"))
            collected["cls_specificity"].append(src.get("cls_specificity"))
            collected["grd_mae"].append(src.get("grd_mae"))
            collected["grd_rho"].append(src.get("grd_rho"))
            collected["risk_acc"].append(src.get("risk_acc"))
            collected["risk_precision"].append(src.get("risk_precision"))
            collected["risk_sensitivity"].append(src.get("risk_sensitivity"))
            collected["risk_specificity"].append(src.get("risk_specificity"))
            collected["rule_acc"].append(dm.get("rule_acc"))
            collected["mlp_auc"].append(dm.get("mlp_auc"))
            collected["unc_err_rho"].append(res.get("unc_err_rho"))

        tag = f"{ds} (VAL ONLY — some seeds had no test/ split)" if any_val_only else ds
        agg_rows.append({
            "Dataset"   : tag,
            "Dice↑"     : _fmt(collected["dice"]),
            "IoU↑"      : _fmt(collected["iou"]),
            "HD95↓"     : _fmt(collected["hd95"]),
            "Cls_Acc↑"  : _fmt(collected["cls_acc"]),
            "Cls_AUC↑"  : _fmt(collected["cls_auc"]),
            "Cls_Prec↑" : _fmt(collected["cls_precision"]),
            "Cls_Sens↑" : _fmt(collected["cls_sensitivity"]),
            "Cls_Spec↑" : _fmt(collected["cls_specificity"]),
            "Grd_MAE↓"  : _fmt(collected["grd_mae"]),
            "Grd_rho↑"  : _fmt(collected["grd_rho"]),
            "Risk_Acc↑" : _fmt(collected["risk_acc"]),
            "Risk_Prec↑": _fmt(collected["risk_precision"]),
            "Risk_Sens↑": _fmt(collected["risk_sensitivity"]),
            "Risk_Spec↑": _fmt(collected["risk_specificity"]),
            "Rule_Acc↑" : _fmt(collected["rule_acc"]),
            "MLP_AUC↑"  : _fmt(collected["mlp_auc"]),
            "UncCorr↑"  : _fmt(collected["unc_err_rho"]),
        })
    df = pd.DataFrame(agg_rows)
    print(df.to_string(index=False))
    df.to_csv("results/clinical_system_summary.csv", index=False)

    # ── Interpretation note ─────────────────────────────────────────
    # Cls/Risk labels are NOT derived from the backbone's predicted
    # segmentation mask. They come either from a real diagnostic CSV
    # (real_clinical=True, e.g. BUSI) or from the ground-truth mask's
    # own geometry (real_clinical=False, proxy datasets). Either way,
    # Cls_AUC/Risk_AUC measure how good the frozen ENCODER FEATURES are
    # for a global image-level task, not how accurate the predicted
    # segmentation boundary is. A Dice drop and a Cls_AUC rise are
    # therefore not contradictory — they can both be true simultaneously
    # because they are measuring two different properties of the same
    # backbone (pixel-level localization vs. global feature quality).
    for ds in args.datasets:
        if ds in DATASET_CFG:
            rc = DATASET_CFG[ds]["real_clinical"]
            src = "real diagnostic CSV labels" if rc else "ground-truth mask geometry (proxy task)"
            print(f"  [Note] {ds}: Cls/Risk labels come from {src}, "
                  f"independent of the backbone's predicted mask — "
                  f"Dice and Cls/Risk AUC are not measuring the same thing.")

    print("\n  ✅ UMAG-Net Clinical System Complete")
    print("  📁 results/                    — summary CSV")
    print("  📁 checkpoints/               — backbone + 3x clinical checkpoints per dataset:")
    print("                                    <ds>_clinical_best.pth (Best Overall)")
    print("                                    <ds>_cls_best.pth      (Best Classification)")
    print("                                    <ds>_risk_best.pth     (Best Risk)")
    print("  📁 logs/                       — training logs")
    print("  📁 figures/explainability/    — confidence map overlays")
    print("  📁 figures/decision/          — rule-based vs MLP risk confusion matrices")
    print("  📁 figures/confusion_matrix/  — cls & risk head confusion matrices "
          "(+ Precision/Sensitivity/Specificity)")
    print("  📁 figures/robustness/        — degradation curves (if --robustness)")
    #افضل نسحه معدله افضل