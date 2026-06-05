"""
02_models.py  →  rename to  models.py  before running
======================================================
Model Architectures
-------------------
PURPOSE: Defines the backbone + prediction-head CNN used throughout the project.
         Provides three head variants (Linear, MLP, Temperature-Scaled) and
         helper utilities (parameter counting, architecture diagram).

COLAB SETUP NOTE:
  All other scripts import this file as:  from models import ...
  So in your Colab notebook (or terminal) do this ONCE:
      !cp 02_models.py models.py
      !cp 03_losses.py losses.py
      !cp 04_train.py  train.py
      !cp 05_metrics.py metrics.py
  run_all.sh already does this automatically.

Imported by: train.py, metrics.py, experiments.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  CIFAR-10-ADAPTED RESNET-18 BACKBONE
# ═══════════════════════════════════════════════════════════════════════════════

class BasicBlock(nn.Module):
    """Standard ResNet basic block (two 3×3 convs + skip connection)."""
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1    = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1      = nn.BatchNorm2d(out_ch)
        self.conv2    = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2      = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18Backbone(nn.Module):
    """
    ResNet-18 adapted for 32×32 CIFAR images.

    Key difference vs. standard ImageNet ResNet-18:
      • Stem: Conv 3×3 stride-1, no MaxPool  →  keeps 32×32 resolution
      • ImageNet: Conv 7×7 stride-2 + MaxPool  →  collapses to 8×8 too early
    Output: 512-d feature vector.
    """
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.layer1 = self._make_layer(64,  64,  2, stride=1)
        self.layer2 = self._make_layer(64,  128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.pool   = nn.AdaptiveAvgPool2d(1)

    def _make_layer(self, in_ch, out_ch, n, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(1, n):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        return self.pool(x).flatten(1)   # (B, 512)

    @property
    def out_dim(self):
        return 512


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  PREDICTION HEADS
# ═══════════════════════════════════════════════════════════════════════════════

class LinearHead(nn.Module):
    """Single linear layer + softmax.  Minimal capacity, low overfitting risk."""
    def __init__(self, in_dim=512, n_classes=10):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, z):
        return F.softmax(self.fc(z), dim=-1)


class MLPHead(nn.Module):
    """Two-layer MLP + softmax.  More capacity for subtle disagreement signals."""
    def __init__(self, in_dim=512, hidden=256, n_classes=10, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes))

    def forward(self, z):
        return F.softmax(self.net(z), dim=-1)


class TempScaledHead(nn.Module):
    """
    Linear + learnable temperature scalar T.
    T > 1 → softer (more uncertain) output.
    T < 1 → sharper (more confident) output.
    """
    def __init__(self, in_dim=512, n_classes=10, init_temp=1.5):
        super().__init__()
        self.fc    = nn.Linear(in_dim, n_classes)
        self.log_T = nn.Parameter(torch.tensor(float(init_temp)).log())

    def forward(self, z):
        T = self.log_T.exp().clamp(0.1, 10.0)
        return F.softmax(self.fc(z) / T, dim=-1)


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  FULL MODEL
# ═══════════════════════════════════════════════════════════════════════════════

HEAD_REGISTRY = {
    "linear":    LinearHead,
    "mlp":       MLPHead,
    "tempscale": TempScaledHead,
}


class DisagreementPredictor(nn.Module):
    """
    Full model: ResNet-18 backbone  →  prediction head  →  q(y|x).
    Args:
        head_type:   "linear" | "mlp" | "tempscale"
        head_kwargs: forwarded to the head constructor
    """
    def __init__(self, head_type="mlp", **head_kwargs):
        super().__init__()
        self.backbone = ResNet18Backbone()
        self.head     = HEAD_REGISTRY[head_type](
            in_dim=self.backbone.out_dim, **head_kwargs)

    def forward(self, x):
        return self.head(self.backbone(x))

    def get_features(self, x):
        """Return 512-d backbone features (used by Grad-CAM)."""
        return self.backbone(x)


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def count_parameters(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def parameter_table():
    print(f"\n{'Model':35s} {'Total params':>15s} {'Trainable':>15s}")
    print("─" * 68)
    for ht in HEAD_REGISTRY:
        m = DisagreementPredictor(head_type=ht)
        tot, trn = count_parameters(m)
        print(f"  ResNet18 + {ht:22s}  {tot:>14,d}  {trn:>14,d}")
    print()


def load_pretrained_backbone(model, ckpt_path, device="cpu"):
    state    = torch.load(ckpt_path, map_location=device)
    bb_state = {k.replace("backbone.", ""): v
                for k, v in state["model"].items()
                if k.startswith("backbone.")}
    model.backbone.load_state_dict(bb_state, strict=False)
    print(f"  Loaded backbone weights from {ckpt_path}")
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  ARCHITECTURE DIAGRAM  (§5.2)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_architecture_diagram(save_path="plots/architecture_diagram.png"):
    """
    Saves a labelled flow diagram of the DisagreementPredictor.
    Called automatically when python 02_models.py is run.
    Required by Section 5.2 of the project spec.
    """
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".",
                exist_ok=True)

    fig, ax = plt.subplots(figsize=(17, 6))
    ax.set_xlim(0, 17); ax.set_ylim(0, 6)
    ax.axis("off")
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    C = dict(input="#AED6F1", stem="#A9DFBF", layer="#FAD7A0",
             pool="#D7BDE2",  head="#F1948A", out="#85C1E9")
    ARROW = "#555555"
    BOX_Y = 2.8

    blocks = [
        (0.75,  "Input",   "32×32×3\nRGB",                C["input"], 1.0, 2.0),
        (2.35,  "Stem",    "Conv3×3 s1\nBN·ReLU\n→32×32×64", C["stem"],  1.2, 2.6),
        (4.15,  "Layer 1", "2×BasicBlock\n64ch  32×32",    C["layer"], 1.2, 2.6),
        (5.95,  "Layer 2", "2×BasicBlock\n128ch  16×16",   C["layer"], 1.2, 2.6),
        (7.75,  "Layer 3", "2×BasicBlock\n256ch  8×8",     C["layer"], 1.2, 2.6),
        (9.55,  "Layer 4", "2×BasicBlock\n512ch  4×4",     C["layer"], 1.2, 2.6),
        (11.3,  "AvgPool", "AdaptiveAvgPool\n→ 512-d vec", C["pool"],  1.2, 2.6),
        (13.1,  "Head",    "[Linear |\nMLP |\nTempScale]", C["head"],  1.2, 2.6),
        (15.0,  "Output",  "q(y|x)\n10-d softmax",         C["out"],   1.1, 2.0),
    ]

    for (x, label, sub, color, w, h) in blocks:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - w/2, BOX_Y - h/2), w, h,
            boxstyle="round,pad=0.1", lw=1.5,
            edgecolor="#333", facecolor=color, zorder=3))
        ax.text(x, BOX_Y + h/2 - 0.28, label,
                ha="center", va="top", fontsize=9, fontweight="bold", zorder=4)
        ax.text(x, BOX_Y - 0.1, sub,
                ha="center", va="center", fontsize=7, color="#333",
                zorder=4, linespacing=1.5)

    for i in range(len(blocks) - 1):
        ax.annotate("",
            xy=(blocks[i+1][0] - blocks[i+1][4]/2, BOX_Y),
            xytext=(blocks[i][0] + blocks[i][4]/2, BOX_Y),
            arrowprops=dict(arrowstyle="->", color=ARROW, lw=1.5), zorder=5)

    # BasicBlock detail
    DY = 5.2
    det = [(5.55, DY, "Conv3×3\nBN·ReLU"),
           (6.75, DY, "Conv3×3\nBN"),
           (7.95, DY, "⊕  ReLU")]
    for (dx, dy, txt) in det:
        ax.add_patch(mpatches.FancyBboxPatch(
            (dx-0.52, dy-0.32), 1.04, 0.64,
            boxstyle="round,pad=0.05", lw=1,
            edgecolor="#888", facecolor="#FEF9E7"))
        ax.text(dx, dy, txt, ha="center", va="center", fontsize=6.5)
    for i in range(len(det)-1):
        ax.annotate("", xy=(det[i+1][0]-0.52, DY),
                    xytext=(det[i][0]+0.52, DY),
                    arrowprops=dict(arrowstyle="->", color="#888", lw=1.0))
    ax.annotate("",
        xy=(det[-1][0]-0.4, DY+0.32), xytext=(det[0][0]-0.52, DY+0.32),
        arrowprops=dict(arrowstyle="->", color="#E74C3C", lw=1.3,
                        connectionstyle="arc3,rad=-0.4"))
    ax.text(6.75, DY+0.78, "Skip connection", fontsize=6.5,
            color="#E74C3C", ha="center")
    ax.annotate("", xy=(6.75, BOX_Y+1.32), xytext=(6.75, DY-0.36),
                arrowprops=dict(arrowstyle="-|>", color="#888", lw=0.8,
                                linestyle="dashed"))
    ax.text(6.75, DY-0.56, "BasicBlock detail", fontsize=6.5,
            color="#555", ha="center")

    # CIFAR vs ImageNet note
    ax.text(2.35, BOX_Y-1.65,
            "★ CIFAR stem: Conv 3×3 stride-1\n"
            "   ImageNet: Conv 7×7 stride-2 + MaxPool",
            ha="center", va="top", fontsize=7.5, color="#1A5276",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#D6EAF8",
                      edgecolor="#1A5276", lw=1.0))

    ax.set_title(
        "DisagreementPredictor — ResNet-18 Backbone + Swappable Prediction Head  (§5.2)",
        fontsize=12, fontweight="bold", pad=10)

    ax.legend(handles=[
        mpatches.Patch(facecolor=C["stem"],  label="CIFAR-adapted stem"),
        mpatches.Patch(facecolor=C["layer"], label="Residual layers (×4)"),
        mpatches.Patch(facecolor=C["pool"],  label="AvgPool → 512-d"),
        mpatches.Patch(facecolor=C["head"],  label="Prediction head (ablatable)"),
        mpatches.Patch(facecolor=C["out"],   label="Output q(y|x)"),
    ], loc="lower center", ncol=5, fontsize=8,
       framealpha=0.9, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Architecture diagram saved: {save_path}")


# ─── Smoke-test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)
    parameter_table()
    x = torch.randn(4, 3, 32, 32)
    for ht in HEAD_REGISTRY:
        m   = DisagreementPredictor(head_type=ht)
        out = m(x)
        assert out.shape == (4, 10)
        assert torch.allclose(out.sum(1), torch.ones(4), atol=1e-5)
        print(f"  ✓ {ht}: output {out.shape}, sum≈1")
    plot_architecture_diagram("plots/architecture_diagram.png")
    print("\n✓ Model file OK.\n")
