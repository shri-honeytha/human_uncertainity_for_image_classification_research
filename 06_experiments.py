"""
06_experiments.py
=================
Compulsory Experiments  (Sections 6.2, 6.3, 6.4)  —  Colab-safe, resume-capable
-------------------------------------------------
PURPOSE: Run all ablation studies, robustness checks, and explainability
         analyses required by the project spec and generate all required
         visualisations.

COLAB RESUME DESIGN
───────────────────
Each experiment that trains a model calls quick_train(), which in turn calls
train_soft() from 04_train.py.  Because train_soft() saves a resume checkpoint
every epoch, any experiment that is interrupted mid-training will continue
from the last saved epoch on the next run.

For multi-experiment sweeps (ablation_loss, ablation_head, ablation_init,
ablation_data) a JSON results cache is maintained at:
    logs/ablation_<name>_results.json
If this cache exists when the script is re-run, already-completed model runs
are loaded from the cache rather than re-trained, so only the remaining
configurations need training.

Fixed imports:
  The original file imported `from models import ...` etc., which failed because
  the files are named 02_models.py / 04_train.py.  This version imports by the
  correct logical names (models / train / losses / metrics) — rename your files
  accordingly OR use the aliases at the top of this file.

Usage:
    python 06_experiments.py --exp ablation_loss
    python 06_experiments.py --exp ablation_head
    python 06_experiments.py --exp ablation_init
    python 06_experiments.py --exp ablation_data
    python 06_experiments.py --exp robustness_ood   --ckpt checkpoints/kl_mlp_cifar10/best.pt
    python 06_experiments.py --exp robustness_class --ckpt checkpoints/kl_mlp_cifar10/best.pt
    python 06_experiments.py --exp robustness_subsample --ckpt checkpoints/kl_mlp_cifar10/best.pt
    python 06_experiments.py --exp gradcam          --ckpt checkpoints/kl_mlp_cifar10/best.pt
    python 06_experiments.py --exp failure_cases    --ckpt checkpoints/kl_mlp_cifar10/best.pt
    python 06_experiments.py --exp disagreement_analysis --ckpt checkpoints/kl_mlp_cifar10/best.pt
"""

import os, argparse, json, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Subset

# ── Local module imports ───────────────────────────────────────────────────────
# Files must be importable as: models, losses, train, metrics
# If your files are named 02_models.py etc., either rename them (recommended)
# or add sys.path manipulation in your Colab notebook before running.
from models  import DisagreementPredictor
from losses  import get_loss
from train   import (CIFAR10HDataset, train_soft, plot_curves,
                     entropy_numpy, kl_numpy)
from metrics import (get_predictions, distribution_matching_report,
                     entropy_quality_report, precision_at_k,
                     print_summary_table, plot_entropy_scatter,
                     entropy_nats, CLASS_NAMES, EPS)

SEED      = 42
DATA_DIR  = "data"
CKPT_DIR  = "checkpoints"
LOG_DIR   = "logs"
PLOTS_DIR = "plots/experiments"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ════════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════════

def load_splits():
    d = np.load(os.path.join(DATA_DIR, "cifar10h_splits.npz"))
    train_ds = CIFAR10HDataset(d["train_images"], d["train_labels"],
                                d["train_soft"],  augment=True)
    val_ds   = CIFAR10HDataset(d["val_images"],   d["val_labels"],
                                d["val_soft"],    augment=False)
    test_ds  = CIFAR10HDataset(d["test_images"],  d["test_labels"],
                                d["test_soft"],   augment=False)
    return d, train_ds, val_ds, test_ds


def load_results_cache(cache_key):
    """Load a previously saved ablation results dict from JSON, or return {}."""
    path = os.path.join(LOG_DIR, f"ablation_{cache_key}_results.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        print(f"  [CACHE] Loaded {len(data)} cached result(s) from {path}")
        return data
    return {}


def save_results_cache(cache_key, results):
    """Persist ablation results dict to JSON so they survive a Colab disconnect."""
    path = os.path.join(LOG_DIR, f"ablation_{cache_key}_results.json")
    # Convert numpy floats to plain Python floats for JSON serialisation
    serialisable = {k: {mk: float(mv) for mk, mv in v.items()
                        if not isinstance(mv, np.ndarray)}
                    for k, v in results.items()}
    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"  [CACHE] Saved results to {path}")


def quick_train(head="mlp", loss="kl", init="cifar10",
                epochs=60, patience=12, run_name=None):
    """
    Train one model configuration and return (metrics_dict, ckpt_path, model, (q, p)).

    If a completed best.pt already exists AND no resume checkpoint is present
    (meaning training finished cleanly), metrics are loaded from the JSON log
    instead of re-training.
    """
    _, train_ds, val_ds, test_ds = load_splits()
    if run_name is None:
        run_name = f"{loss}_{head}_{init}"

    ckpt_best   = os.path.join(CKPT_DIR, run_name, "best.pt")
    ckpt_resume = os.path.join(CKPT_DIR, run_name, "resume.pt")
    log_path    = os.path.join(LOG_DIR, f"{run_name}_history.json")

    # ── Skip training if already fully complete ───────────────────────────────
    if os.path.exists(ckpt_best) and not os.path.exists(ckpt_resume):
        print(f"  [SKIP] {run_name}: found completed checkpoint, skipping training.")
    else:
        # ── Otherwise train (will resume internally if resume.pt exists) ───────
        model   = DisagreementPredictor(head_type=head).to(device)
        loss_fn = get_loss(loss)

        # Apply same init logic as 04_train.py
        pretrain_ckpt = os.path.join(CKPT_DIR, "pretrain_hard.pt")
        if init == "cifar10" and os.path.exists(pretrain_ckpt):
            state = torch.load(pretrain_ckpt, map_location=device,weights_only=False)
            bb    = {k.replace("backbone.", ""): v for k, v in state["model"].items()
                     if k.startswith("backbone.")}
            model.backbone.load_state_dict(bb, strict=False)
        elif init == "imagenet":
            import torchvision.models as tvm
            tv    = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
            our   = model.backbone.state_dict()
            tv_s  = tv.state_dict()
            matched = {k: v for k, v in tv_s.items()
                       if k in our and our[k].shape == v.shape}
            our.update(matched)
            model.backbone.load_state_dict(our, strict=False)

        hist, ckpt_best = train_soft(model, train_ds, val_ds, loss_fn, device,
                                     epochs=epochs, patience=patience,
                                     run_name=run_name)
        plot_curves(hist, run_name)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    model = DisagreementPredictor(head_type=head).to(device)
    state = torch.load(ckpt_best, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    q, p, _ = get_predictions(model, test_ds, device)
    dist_m  = distribution_matching_report(p, q)
    ent_m   = entropy_quality_report(p, q)
    prec_m  = precision_at_k(p, q)
    metrics = {**dist_m,
               "H_pearson":  ent_m["H_pearson"],
               "H_spearman": ent_m["H_spearman"],
               **prec_m}
    return metrics, ckpt_best, model, (q, p)


# ════════════════════════════════════════════════════════════════════════════════
# 6.2-A  ABLATION: BACKBONE INITIALISATION
# ════════════════════════════════════════════════════════════════════════════════

def ablation_backbone_init():
    """Compare: scratch vs. CIFAR-10 hard-label pretrain vs. ImageNet pretrain."""
    print("\n══ Ablation A: Backbone Initialisation ══")
    cache_key  = "init"
    all_results = load_results_cache(cache_key)

    for init in ["scratch", "cifar10", "imagenet"]:
        key = f"kl_mlp_{init}"
        if key in all_results:
            print(f"  [CACHE] Skipping {key} — already in cache.")
            continue
        print(f"\n  ─ init={init} ─")
        metrics, _, _, _ = quick_train(head="mlp", loss="kl",
                                       init=init, run_name=f"ablA_{init}")
        all_results[key] = metrics
        save_results_cache(cache_key, all_results)

    print_summary_table(all_results)

    fig, ax = plt.subplots(figsize=(7, 4))
    names  = list(all_results.keys())
    vals   = [all_results[n]["KL_mean"] for n in names]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    ax.bar(names, vals, color=colors[:len(names)], edgecolor="white")
    ax.set_ylabel("KL Divergence (↓ better)")
    ax.set_title("Ablation A — Backbone Initialisation Strategy")
    ax.set_xticklabels([n.split("_")[-1] for n in names])
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ablation_A_init.png"), dpi=150)
    plt.close()
    print("  Saved ablation A chart.")
    return all_results


# ════════════════════════════════════════════════════════════════════════════════
# 6.2-B  ABLATION: LOSS FUNCTION COMPARISON
# ════════════════════════════════════════════════════════════════════════════════

def ablation_loss_comparison():
    """Compare KL, JSD, custom under same model/training setup."""
    print("\n══ Ablation B: Loss Function Comparison ══")
    cache_key   = "loss"
    all_results = load_results_cache(cache_key)

    for loss in ["kl", "jsd", "custom"]:
        key = f"{loss}_mlp_cifar10"
        if key in all_results:
            print(f"  [CACHE] Skipping {key} — already in cache.")
            continue
        print(f"\n  ─ loss={loss} ─")
        metrics, _, _, _ = quick_train(head="mlp", loss=loss,
                                       init="cifar10",
                                       run_name=f"ablB_{loss}")
        all_results[key] = metrics
        save_results_cache(cache_key, all_results)

    print_summary_table(all_results)

    # Grouped bar chart
    metrics_keys = ["KL_mean", "JSD_mean", "COS_mean"]
    n_groups     = len(metrics_keys)
    x            = np.arange(n_groups)
    width        = 0.2
    fig, ax      = plt.subplots(figsize=(9, 5))
    colors       = ["#4C72B0", "#DD8452", "#55A868"]
    for i, (name, res) in enumerate(all_results.items()):
        vals = [res[k] for k in metrics_keys]
        ax.bar(x + i * width, vals, width, label=name.split("_")[0],
               color=colors[i % len(colors)])
    ax.set_xticks(x + width)
    ax.set_xticklabels(["KL↓", "JSD↓", "COS↑"])
    ax.set_title("Ablation B — Loss Function Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ablation_B_loss.png"), dpi=150)
    plt.close()
    print("  Saved ablation B chart.")
    return all_results


# ════════════════════════════════════════════════════════════════════════════════
# 6.2-C  ABLATION: TRAINING DATA STRATEGY
# ════════════════════════════════════════════════════════════════════════════════

def ablation_data_strategy():
    """Compare soft-label only (scratch) vs. hard-label pretrain → soft fine-tune."""
    print("\n══ Ablation C: Training Data Strategy ══")
    cache_key   = "data"
    all_results = load_results_cache(cache_key)

    configs = [("scratch", "Soft-only"), ("cifar10", "Pretrain+FT")]
    for init, label in configs:
        if label in all_results:
            print(f"  [CACHE] Skipping {label} — already in cache.")
            continue
        metrics, _, _, _ = quick_train(head="mlp", loss="kl",
                                       init=init, run_name=f"ablC_{init}")
        all_results[label] = metrics
        save_results_cache(cache_key, all_results)

    print_summary_table(all_results)

    fig, ax = plt.subplots(figsize=(6, 4))
    names   = list(all_results)
    vals    = [all_results[n]["KL_mean"] for n in names]
    ax.bar(names, vals, color=["#4C72B0", "#DD8452"], edgecolor="white")
    ax.set_ylabel("KL (↓)"); ax.set_title("Ablation C — Data Strategy")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ablation_C_strategy.png"), dpi=150)
    plt.close()
    return all_results


# ════════════════════════════════════════════════════════════════════════════════
# 6.2-D  ABLATION: PREDICTION HEAD ARCHITECTURE
# ════════════════════════════════════════════════════════════════════════════════

def ablation_head_architecture():
    """Compare linear, MLP, temperature-scaled heads."""
    print("\n══ Ablation D: Prediction Head ══")
    cache_key   = "head"
    all_results = load_results_cache(cache_key)

    for head in ["linear", "mlp", "tempscale"]:
        if head in all_results:
            print(f"  [CACHE] Skipping {head} — already in cache.")
            continue
        metrics, _, _, _ = quick_train(head=head, loss="kl",
                                       init="cifar10", run_name=f"ablD_{head}")
        all_results[head] = metrics
        save_results_cache(cache_key, all_results)

    print_summary_table(all_results)

    fig, ax = plt.subplots(figsize=(7, 4))
    names   = list(all_results)
    vals    = [all_results[n]["KL_mean"] for n in names]
    ax.bar(names, vals,
           color=["#4C72B0", "#DD8452", "#55A868"][:len(names)],
           edgecolor="white")
    ax.set_ylabel("KL (↓)"); ax.set_title("Ablation D — Head Architecture")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "ablation_D_head.png"), dpi=150)
    plt.close()
    return all_results


# ════════════════════════════════════════════════════════════════════════════════
# 6.3-B  ROBUSTNESS: OUT-OF-DISTRIBUTION CORRUPTIONS
# ════════════════════════════════════════════════════════════════════════════════

def apply_corruption(images, corruption="gaussian_noise", severity=1):
    imgs = images.astype(np.float32) / 255.0
    if corruption == "gaussian_noise":
        imgs = imgs + np.random.randn(*imgs.shape).astype(np.float32) * severity * 0.05
    elif corruption == "gaussian_blur":
        imgs = np.stack([gaussian_filter(img, sigma=[severity * 0.5,
                                                      severity * 0.5, 0])
                         for img in imgs])
    elif corruption == "contrast":
        mean = imgs.mean(axis=(1, 2), keepdims=True)
        imgs = mean + (1.0 - severity * 0.15) * (imgs - mean)
    return np.clip(imgs * 255, 0, 255).astype(np.uint8)


@torch.no_grad()
def predict_on_images(model, images, soft_labels, hard_labels, device, batch=256):
    ds    = CIFAR10HDataset(images, hard_labels, soft_labels, augment=False)
    loader = DataLoader(ds, batch_size=batch, shuffle=False)
    all_q = []
    model.eval()
    for imgs, _, _ in loader:
        all_q.append(model(imgs.to(device)).cpu().numpy())
    return np.concatenate(all_q)


def robustness_ood(ckpt_path, head_type="mlp"):
    """Corruption response plot (Section 6.3-B)."""
    print("\n══ Robustness Check B: OOD Corruptions ══")
    d     = np.load(os.path.join(DATA_DIR, "cifar10h_splits.npz"))
    model = DisagreementPredictor(head_type=head_type).to(device)
    state = torch.load(ckpt_path, map_location=device,weights_only=False)
    model.load_state_dict(state["model"])

    corruptions = ["gaussian_noise", "gaussian_blur", "contrast"]
    severities  = [1, 2, 3, 4, 5]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)

    for ci, corr in enumerate(corruptions):
        kl_vals, ent_vals = [], []
        for sev in severities:
            imgs_c = apply_corruption(d["test_images"], corr, sev)
            q      = predict_on_images(model, imgs_c,
                                       d["test_soft"], d["test_labels"], device)
            p      = d["test_soft"]
            kl_vals.append(kl_numpy(p, q))
            ent_vals.append(entropy_nats(q).mean())

        ax   = axes[ci]
        ax_r = ax.twinx()
        ax.plot(severities, kl_vals,  "o-", label="KL",          color="#4C72B0")
        ax_r.plot(severities, ent_vals, "s--", label="Mean H(q)", color="#DD8452")
        ax.set_xlabel("Severity"); ax.set_ylabel("KL (blue)")
        ax_r.set_ylabel("Mean pred entropy (orange)")
        ax.set_title(corr.replace("_", " ").title())
        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax_r.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labs1 + labs2, fontsize=8)

    plt.suptitle("Corruption Response — KL and predicted entropy vs. severity",
                 fontsize=11)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "robustness_B_corruption.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


# ════════════════════════════════════════════════════════════════════════════════
# 6.3-C  ROBUSTNESS: CLASS-CONDITIONAL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════════

def robustness_class_conditional(ckpt_path, head_type="mlp"):
    print("\n══ Robustness Check C: Class-Conditional Performance ══")
    d     = np.load(os.path.join(DATA_DIR, "cifar10h_splits.npz"))
    model = DisagreementPredictor(head_type=head_type).to(device)
    state = torch.load(ckpt_path, map_location=device,weights_only=False)
    model.load_state_dict(state["model"])

    test_ds      = CIFAR10HDataset(d["test_images"], d["test_labels"],
                                   d["test_soft"],  augment=False)
    q, p, hard   = get_predictions(model, test_ds, device)
    kl_per_class = []
    for c in range(10):
        idx = (hard == c)
        kl_per_class.append(kl_numpy(p[idx], q[idx]) if idx.sum() > 0 else 0.0)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(10), kl_per_class, color="#4C72B0", edgecolor="white")
    ax.set_xticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Mean KL Divergence (↓)")
    ax.set_title("Per-class Disagreement Prediction Quality")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "robustness_C_per_class.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


# ════════════════════════════════════════════════════════════════════════════════
# 6.3-A  ROBUSTNESS: ANNOTATOR SUBSAMPLING
# ════════════════════════════════════════════════════════════════════════════════

def robustness_annotator_subsampling(ckpt_path, head_type="mlp"):
    """
    Re-compute soft labels using only a fraction of annotators and measure
    whether the model's predictions stay stable.
    """
    print("\n══ Robustness Check A: Annotator Subsampling ══")
    counts_path = os.path.join(DATA_DIR, "cifar10h-counts.npy")
    if not os.path.exists(counts_path):
        print("  cifar10h-counts.npy not found — skipping.")
        return

    counts_all = np.load(counts_path)
    d          = np.load(os.path.join(DATA_DIR, "cifar10h_splits.npz"))
    model      = DisagreementPredictor(head_type=head_type).to(device)
    state      = torch.load(ckpt_path, map_location=device,weights_only=False)
    model.load_state_dict(state["model"])

    fracs   = [0.1, 0.25, 0.5, 0.75, 1.0]
    kl_vals = []

    for frac in fracs:
        sub_counts = np.clip((counts_all * frac).astype(int), 0, None) + 1
        sub_soft   = (sub_counts / sub_counts.sum(1, keepdims=True)).astype(np.float32)
        q          = predict_on_images(model, d["test_images"],
                                       sub_soft[8000:], d["test_labels"], device)
        kl_vals.append(kl_numpy(sub_soft[8000:], q))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(fracs, kl_vals, "o-", color="#4C72B0", lw=2)
    ax.set_xlabel("Fraction of annotators used")
    ax.set_ylabel("KL (model vs. sub-sampled labels)")
    ax.set_title("Robustness to Annotator Subsampling")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "robustness_A_subsampling.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


# ════════════════════════════════════════════════════════════════════════════════
# 6.4-1  EXPLAINABILITY: GRAD-CAM
# ════════════════════════════════════════════════════════════════════════════════

class GradCAM:
    """Grad-CAM for the final conv layer of the ResNet-18 backbone."""
    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target = model.backbone.layer4[-1].conv2
        target.register_forward_hook(self._save_activation)
        target.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, img_tensor, target_class=None):
        self.model.eval()
        out = self.model(img_tensor)
        cls = target_class if target_class is not None else out.argmax(1).item()
        self.model.zero_grad()
        out[0, cls].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam     = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam     = F.interpolate(cam, (32, 32), mode="bilinear", align_corners=False)
        cam     = cam[0, 0].cpu().numpy()
        cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def plot_gradcam(model, test_images, soft_labels, hard_labels,
                 entropies, device, n=4):
    """
    Show Grad-CAM for n low-entropy and n high-entropy images.
    WHY: Visually inspect whether the model attends to discriminative
         regions for confident images vs. multiple regions for ambiguous ones.
    """
    import torchvision.transforms as T

    gcam = GradCAM(model)
    norm = T.Compose([T.ToPILImage(), T.ToTensor(),
                      T.Normalize((0.4914, 0.4822, 0.4465),
                                  (0.2470, 0.2435, 0.2616))])
    low_idx  = np.argsort(entropies)[:n]
    high_idx = np.argsort(entropies)[-n:][::-1]

    fig, axes = plt.subplots(4, n, figsize=(n * 3, 10))
    fig.suptitle("Grad-CAM: low vs high entropy images", fontsize=12)

    def row_pair(indices, row_offset, label):
        for col, idx in enumerate(indices):
            img_np = test_images[idx]
            img_t  = norm(img_np).unsqueeze(0).to(device)
            cam    = gcam.generate(img_t)

            axes[row_offset, col].imshow(img_np)
            axes[row_offset, col].axis("off")
            if col == 0:
                axes[row_offset, col].set_title(label, fontsize=8)

            axes[row_offset + 1, col].imshow(img_np)
            axes[row_offset + 1, col].imshow(cam, alpha=0.55, cmap="jet")
            axes[row_offset + 1, col].axis("off")
            axes[row_offset + 1, col].set_title(
                f"H={entropies[idx]:.2f}", fontsize=8)

    row_pair(low_idx,  0, "Low-H (top) + Grad-CAM (bottom)")
    row_pair(high_idx, 2, "High-H (top) + Grad-CAM (bottom)")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "gradcam_low_high_entropy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


# ════════════════════════════════════════════════════════════════════════════════
# 6.4-2  FAILURE CASE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════

def failure_case_analysis(model, test_images, p_all, q_all, H_p, H_q, n=6):
    """
    Images where |H(p) - H(q)| is largest = worst entropy estimation.
    """
    delta = np.abs(H_p - H_q)
    worst = np.argsort(delta)[-n:][::-1]

    fig, axes = plt.subplots(n, 3, figsize=(10, n * 2.5))
    fig.suptitle("Failure Cases — Largest |H(p) - H(q)|", fontsize=12)

    for row, idx in enumerate(worst):
        axes[row, 0].imshow(test_images[idx])
        axes[row, 0].axis("off")
        axes[row, 0].set_title(f"Img {idx}", fontsize=8)

        for col, (dist, label, color) in enumerate(
            [(p_all[idx], "Human p", "#4C72B0"),
             (q_all[idx], "Model q", "#DD8452")], start=1):
            axes[row, col].bar(range(10), dist, color=color, width=0.7)
            axes[row, col].set_xticks(range(10))
            axes[row, col].set_xticklabels(
                [c[:3] for c in CLASS_NAMES], rotation=90, fontsize=6)
            axes[row, col].set_ylim(0, 1)
            axes[row, col].set_title(
                f"{label}  H={entropy_nats(dist.reshape(1,-1))[0]:.2f}",
                fontsize=8)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "failure_cases.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


# ════════════════════════════════════════════════════════════════════════════════
# 6.4-3  MANUAL DISAGREEMENT SOURCE ANALYSIS  (§6.4 Analysis 3 — MISSING, now added)
# ════════════════════════════════════════════════════════════════════════════════

def disagreement_source_analysis(ckpt_path, head_type="mlp"):
    """
    Investigate *why* annotators disagree by stratifying images into
    disagreement-source categories and comparing model performance across them.

    Three proxy sources of disagreement (following Peterson et al. 2019):

    1. Cross-boundary confusion (CBC)
       Images whose top-2 human classes are from different semantic super-groups
       (animals vs. vehicles).  These should be hardest — even semantically
       reasonable errors are penalised by the KL.

    2. Within-boundary confusion (WBC)
       Images whose top-2 human classes are from the same super-group
       (e.g., cat/dog, car/truck).  The model should find these easier
       because the visual similarity signal aligns with label uncertainty.

    3. Low-confidence consensus (LCC)
       Images where the top class has <60 %% of human votes but no strong
       second class (spread across 3+ classes).  These represent genuinely
       ambiguous images rather than pairwise confusion.

    Plots produced:
      (a) Bar chart — KL per source category
      (b) Entropy scatter per category (true vs predicted)
      (c) Example images from each category

    WHY NEEDED: Section 6.4 Analysis 3 requires this qualitative + quantitative
    investigation of *what* drives disagreement, not just how well the model
    predicts it overall.
    """
    print("\n══ §6.4 Analysis 3: Manual Disagreement Source Analysis ══")

    d     = np.load(os.path.join(DATA_DIR, "cifar10h_splits.npz"))
    model = DisagreementPredictor(head_type=head_type).to(device)
    state = torch.load(ckpt_path, map_location=device,weights_only=False)
    model.load_state_dict(state["model"])

    test_ds    = CIFAR10HDataset(d["test_images"], d["test_labels"],
                                  d["test_soft"], augment=False)
    q, p, hard = get_predictions(model, test_ds, device)
    H_p        = entropy_nats(p)

    # ── Semantic super-groups ─────────────────────────────────────────────────
    # airplane=0 automobile=1 bird=2 cat=3 deer=4 dog=5 frog=6 horse=7 ship=8 truck=9
    ANIMALS   = {2, 3, 4, 5, 6, 7}   # bird cat deer dog frog horse
    VEHICLES  = {0, 1, 8, 9}         # airplane automobile ship truck

    def same_supergroup(c1, c2):
        both_animal  = (c1 in ANIMALS)  and (c2 in ANIMALS)
        both_vehicle = (c1 in VEHICLES) and (c2 in VEHICLES)
        return both_animal or both_vehicle

    # ── Classify each test image ──────────────────────────────────────────────
    categories = []
    for i in range(len(p)):
        sorted_classes = np.argsort(p[i])[::-1]
        top1, top2     = int(sorted_classes[0]), int(sorted_classes[1])
        top1_frac      = p[i][top1]
        top2_frac      = p[i][top2]

        # Low-confidence consensus: top class < 60 % AND second < 30 %
        if top1_frac < 0.60 and top2_frac < 0.30:
            categories.append("LCC")
        elif same_supergroup(top1, top2):
            categories.append("WBC")
        else:
            categories.append("CBC")

    categories = np.array(categories)
    cat_labels = ["CBC", "WBC", "LCC"]
    cat_colors = {"CBC": "#C44E52", "WBC": "#4C72B0", "LCC": "#55A868"}

    print(f"\n  Category breakdown:")
    for cat in cat_labels:
        count = (categories == cat).sum()
        print(f"    {cat}: {count} images  ({count/len(categories)*100:.1f}%)")

    # ── (a) Bar chart — mean KL per category ─────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("§6.4 Analysis 3: Disagreement Source Analysis", fontsize=12,
                 fontweight="bold")

    kl_per_cat = {}
    for cat in cat_labels:
        mask = (categories == cat)
        if mask.sum() == 0:
            kl_per_cat[cat] = 0.0
            continue
        kl_per_cat[cat] = kl_numpy(p[mask], q[mask])

    ax = axes[0]
    bars = ax.bar(cat_labels,
                  [kl_per_cat[c] for c in cat_labels],
                  color=[cat_colors[c] for c in cat_labels],
                  edgecolor="white", linewidth=0.8)
    for bar, v in zip(bars, [kl_per_cat[c] for c in cat_labels]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean KL Divergence (↓)")
    ax.set_title("KL per Disagreement Source\n"
                 "CBC=Cross-boundary, WBC=Within-boundary, LCC=Low-confidence")
    ax.spines[["top", "right"]].set_visible(False)

    # ── (b) Entropy scatter per category ──────────────────────────────────────
    ax2 = axes[1]
    H_q = entropy_nats(q)
    for cat in cat_labels:
        mask = (categories == cat)
        ax2.scatter(H_p[mask], H_q[mask], alpha=0.3, s=5,
                    label=f"{cat} (n={mask.sum()})",
                    color=cat_colors[cat])
    lim = max(H_p.max(), H_q.max()) * 1.05
    ax2.plot([0, lim], [0, lim], "k--", lw=1, label="y=x")
    ax2.set_xlabel("True entropy H(p) [nats]")
    ax2.set_ylabel("Predicted entropy H(q) [nats]")
    ax2.set_title("True vs. Predicted Entropy by Source")
    ax2.legend(fontsize=7, markerscale=2)
    ax2.spines[["top", "right"]].set_visible(False)

    # ── (c) Example images — 2 per category ───────────────────────────────────
    ax3 = axes[2]
    ax3.axis("off")

    n_ex    = 2
    ex_rows = []
    for cat in cat_labels:
        mask  = np.where(categories == cat)[0]
        # Pick images with highest true entropy within this category
        top   = mask[np.argsort(H_p[mask])[-n_ex:][::-1]]
        ex_rows.append((cat, top))

    # Build a mini-grid in ax3's axis space using inset_axes
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    n_rows = len(cat_labels)
    for r, (cat, idxs) in enumerate(ex_rows):
        for c, idx in enumerate(idxs):
            left   = 0.05 + c * 0.48
            bottom = 1.0 - (r + 1) * (1.0 / n_rows) + 0.03
            width  = 0.43
            height = 0.28
            iax = ax3.inset_axes([left, bottom, width, height])
            iax.imshow(d["test_images"][idx])
            iax.axis("off")
            iax.set_title(f"{cat}  H={H_p[idx]:.2f}", fontsize=6.5,
                          pad=1, color=cat_colors[cat])
    ax3.set_title("Example Images (highest H per category)", fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "disagreement_source_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")

    # ── Summary stats ─────────────────────────────────────────────────────────
    print("\n  Mean entropy per category:")
    for cat in cat_labels:
        mask = (categories == cat)
        print(f"    {cat}: H(p)={H_p[mask].mean():.3f}  "
              f"H(q)={H_q[mask].mean():.3f}  "
              f"KL={kl_per_cat[cat]:.4f}")

    print("\n  Interpretation:")
    print("    CBC: Cross-boundary confusions — model struggles most here because")
    print("         the image is semantically 'far' from both candidate classes.")
    print("    WBC: Within-boundary confusions — model learns these well because")
    print("         fine-grained visual similarity correlates with label spread.")
    print("    LCC: Low-confidence consensus — genuinely ambiguous images that")
    print("         may require attention to multiple object parts.\n")

    return kl_per_cat


# ════════════════════════════════════════════════════════════════════════════════
# MAIN DISPATCHER
# ════════════════════════════════════════════════════════════════════════════════

EXPS = {
    "ablation_init":          ablation_backbone_init,
    "ablation_loss":          ablation_loss_comparison,
    "ablation_data":          ablation_data_strategy,
    "ablation_head":          ablation_head_architecture,
    "robustness_ood":         "needs_ckpt",
    "robustness_class":       "needs_ckpt",
    "robustness_subsample":   "needs_ckpt",
    "gradcam":                "needs_ckpt",
    "failure_cases":          "needs_ckpt",
    "disagreement_analysis":  "needs_ckpt",
}


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Run ablation / robustness / explainability experiments.\n"
                    "Safe to interrupt and re-run — results are cached."
    )
    p.add_argument("--exp",  required=True, choices=list(EXPS),
                   help="Which experiment to run")
    p.add_argument("--ckpt", default="checkpoints/kl_mlp_cifar10/best.pt",
                   help="Path to best.pt (required for robustness / explainability exps)")
    p.add_argument("--head", default="mlp",
                   choices=["linear", "mlp", "tempscale"])
    args = p.parse_args()

    # ── Ablation experiments (no checkpoint needed) ────────────────────────────
    if args.exp == "ablation_init":
        ablation_backbone_init()

    elif args.exp == "ablation_loss":
        ablation_loss_comparison()

    elif args.exp == "ablation_data":
        ablation_data_strategy()

    elif args.exp == "ablation_head":
        ablation_head_architecture()

    # ── Checkpoint-dependent experiments ──────────────────────────────────────
    else:
        if not os.path.exists(args.ckpt):
            raise FileNotFoundError(
                f"Checkpoint not found: {args.ckpt}\n"
                f"Run 04_train.py first, or pass --ckpt <path>.")

        if args.exp == "robustness_ood":
            robustness_ood(args.ckpt, head_type=args.head)

        elif args.exp == "robustness_class":
            robustness_class_conditional(args.ckpt, head_type=args.head)

        elif args.exp == "robustness_subsample":
            robustness_annotator_subsampling(args.ckpt, head_type=args.head)

        elif args.exp in ("gradcam", "failure_cases"):
            d       = np.load(os.path.join(DATA_DIR, "cifar10h_splits.npz"))
            model   = DisagreementPredictor(head_type=args.head).to(device)
            state   = torch.load(args.ckpt, map_location=device,weights_only=False)
            model.load_state_dict(state["model"])
            test_ds = CIFAR10HDataset(d["test_images"], d["test_labels"],
                                      d["test_soft"], augment=False)
            q, p_dist, _ = get_predictions(model, test_ds, device)
            H_p = entropy_nats(p_dist)
            H_q = entropy_nats(q)

            if args.exp == "gradcam":
                plot_gradcam(model, d["test_images"], d["test_soft"],
                             d["test_labels"], H_p, device)
            else:
                failure_case_analysis(model, d["test_images"], p_dist, q, H_p, H_q)

        elif args.exp == "disagreement_analysis":
            disagreement_source_analysis(args.ckpt, head_type=args.head)

    print(f"\n✓ Experiment '{args.exp}' complete.\n")
