"""
05_metrics.py  →  rename to  metrics.py  before running
========================================================
Evaluation Metrics Suite
------------------------
PURPOSE: Compute all metrics required by Section 6.1:
           • KL Divergence, JSD, Cosine Similarity (distribution matching)
           • Pearson & Spearman r on entropy (entropy prediction quality)
           • Precision@K (disagreement ranking quality)
         Plus: summary table, entropy scatter, qualitative examples,
               and a grouped model-comparison chart.

COLAB RESUME NOTE:
  Evaluation is fast (no training), so no resume state is needed here.
  Safe to re-run at any time.

Usage:
    # Evaluate one checkpoint
    python 05_metrics.py --ckpt checkpoints/kl_mlp_cifar10/best.pt --head mlp

    # Evaluate ALL checkpoints and produce grouped comparison chart (§6.1)
    python 05_metrics.py --compare
"""

import os, argparse, glob
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import DisagreementPredictor   # models.py  (was 02_models.py)
from train  import CIFAR10HDataset         # train.py   (was 04_train.py)
from torch.utils.data import DataLoader

EPS       = 1e-10
DATA_DIR  = "data"
PLOTS_DIR = "plots/evaluation"
os.makedirs(PLOTS_DIR, exist_ok=True)

CLASS_NAMES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def get_predictions(model, ds, device, batch_size=256):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    all_q, all_p, all_hard = [], [], []
    model.eval()
    for imgs, hard, soft in loader:
        all_q.append(model(imgs.to(device)).cpu().numpy())
        all_p.append(soft.numpy())
        all_hard.append(hard.numpy())
    return np.concatenate(all_q), np.concatenate(all_p), np.concatenate(all_hard)


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  DISTRIBUTION MATCHING METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def kl_divergence(p, q):
    p, q = np.clip(p, EPS, 1), np.clip(q, EPS, 1)
    return (p * np.log(p / q)).sum(axis=1)

def js_divergence(p, q):
    p, q = np.clip(p, EPS, 1), np.clip(q, EPS, 1)
    m = 0.5*(p+q)
    return (0.5*(p*np.log(p/m)).sum(1) + 0.5*(q*np.log(q/m)).sum(1))

def cosine_similarity(p, q):
    np_ = np.linalg.norm(p, axis=1, keepdims=True) + EPS
    nq  = np.linalg.norm(q, axis=1, keepdims=True) + EPS
    return ((p/np_)*(q/nq)).sum(axis=1)

def distribution_matching_report(p, q):
    kl = kl_divergence(p, q); jsd = js_divergence(p, q); cos = cosine_similarity(p, q)
    return {"KL_mean": kl.mean(), "KL_std": kl.std(),
            "JSD_mean": jsd.mean(), "JSD_std": jsd.std(),
            "COS_mean": cos.mean(), "COS_std": cos.std()}


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  ENTROPY PREDICTION QUALITY
# ═══════════════════════════════════════════════════════════════════════════════

def entropy_nats(dist):
    d = np.clip(dist, EPS, 1)
    return -(d * np.log(d)).sum(axis=1)

def entropy_quality_report(p, q):
    H_p = entropy_nats(p); H_q = entropy_nats(q)
    pr, _ = pearsonr(H_p, H_q); sr, _ = spearmanr(H_p, H_q)
    return {"H_pearson": pr, "H_spearman": sr, "H_p": H_p, "H_q": H_q}


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  PRECISION@K
# ═══════════════════════════════════════════════════════════════════════════════

def precision_at_k(p, q, k_values=(100, 200, 500)):
    """Fraction of the true top-K high-entropy images captured in model's top-K."""
    H_p = entropy_nats(p); H_q = entropy_nats(q)
    results = {}
    for k in k_values:
        pred_top = set(np.argsort(H_q)[-k:][::-1])
        true_top = set(np.argsort(H_p)[-k:][::-1])
        results[f"P@{k}"] = len(pred_top & true_top) / k
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_entropy_scatter(H_p, H_q, run_name, save_dir=PLOTS_DIR):
    pr, _ = pearsonr(H_p, H_q)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(H_p, H_q, alpha=0.25, s=4, c="#4C72B0")
    lim = max(H_p.max(), H_q.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="y=x")
    ax.set_xlabel("True entropy H(p) [nats]", fontsize=12)
    ax.set_ylabel("Predicted entropy H(q) [nats]", fontsize=12)
    ax.set_title(f"Predicted vs True Entropy  (r={pr:.3f})\n{run_name}", fontsize=11)
    ax.legend(); plt.tight_layout()
    path = os.path.join(save_dir, f"{run_name}_entropy_scatter.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def plot_qualitative(test_images, p_all, q_all, H_p, run_name, n=3, save_dir=PLOTS_DIR):
    sorted_idx = np.argsort(H_p); N = len(sorted_idx)
    groups = {
        "Low H":  sorted_idx[:n],
        "Mid H":  sorted_idx[N//2 - n//2: N//2 + n//2 + 1][:n],
        "High H": sorted_idx[-n:][::-1],
    }
    fig, axes = plt.subplots(len(groups)*2, n, figsize=(n*3, len(groups)*4))
    fig.suptitle(f"Qualitative examples — {run_name}", fontsize=11)
    for rp, (label, idxs) in enumerate(groups.items()):
        for col, idx in enumerate(idxs):
            ax_im = axes[rp*2, col]
            ax_im.imshow(test_images[idx]); ax_im.axis("off")
            ax_im.set_title(f"H={H_p[idx]:.2f}", fontsize=8)
            if col == 0: ax_im.set_ylabel(label, fontsize=9)
            ax_d = axes[rp*2+1, col]; x = np.arange(10)
            ax_d.bar(x-0.2, p_all[idx], 0.35, label="Human", color="#4C72B0", alpha=0.8)
            ax_d.bar(x+0.2, q_all[idx], 0.35, label="Model",  color="#DD8452", alpha=0.8)
            ax_d.set_xticks(x)
            ax_d.set_xticklabels([c[:3] for c in CLASS_NAMES], rotation=90, fontsize=6)
            ax_d.set_ylim(0, 1)
            if col == 0: ax_d.legend(fontsize=7)
    plt.tight_layout()
    path = os.path.join(save_dir, f"{run_name}_qualitative.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary_table(results_dict):
    header  = ["Run","KL↓","JSD↓","COS↑","H_pearson↑","H_spearman↑",
               "P@100↑","P@200↑","P@500↑"]
    row_fmt = "{:<35s}" + "  {:>10s}" * (len(header)-1)
    print("\n" + "═"*115)
    print(row_fmt.format(*header))
    print("─"*115)
    for name, m in results_dict.items():
        vals = [name,
                f"{m['KL_mean']:.4f}",  f"{m['JSD_mean']:.4f}",
                f"{m['COS_mean']:.4f}", f"{m['H_pearson']:.4f}",
                f"{m['H_spearman']:.4f}",
                f"{m.get('P@100',0):.3f}", f"{m.get('P@200',0):.3f}",
                f"{m.get('P@500',0):.3f}"]
        print(row_fmt.format(*vals))
    print("═"*115 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  GROUPED COMPARISON CHART  (§6.1 — was MISSING)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_grouped_comparison(results_dict, save_dir=PLOTS_DIR):
    """
    2×3 grid of bar charts comparing all evaluated models across every §6.1 metric.
    Gold star (★) marks the best model on each metric.
    """
    if not results_dict:
        print("  No results to plot.")
        return

    model_names = list(results_dict.keys())
    short_names = [n.replace("_mlp_cifar10","").replace("_","\n") for n in model_names]
    n = len(model_names)

    metric_specs = [
        ("KL_mean",    "KL Divergence",  "↓",  "#4C72B0"),
        ("JSD_mean",   "JSD",            "↓",  "#DD8452"),
        ("COS_mean",   "Cosine Sim",     "↑",  "#55A868"),
        ("H_pearson",  "H Pearson r",    "↑",  "#C44E52"),
        ("H_spearman", "H Spearman ρ",   "↑",  "#8172B2"),
        ("P@100",      "Precision@100",  "↑",  "#937860"),
    ]

    palette = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2","#937860","#DA8BC3"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    fig.suptitle("Model Comparison — All §6.1 Metrics", fontsize=13, fontweight="bold")

    x = np.arange(n)
    for ax_i, (key, label, direction, _) in enumerate(metric_specs):
        ax   = axes[ax_i]
        vals = [float(results_dict[m].get(key, 0.0)) for m in model_names]
        bars = ax.bar(x, vals, 0.55, color=[palette[i%len(palette)] for i in range(n)],
                      edgecolor="white", linewidth=0.8)

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(vals)*0.01 if max(vals) > 0 else 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        best_i = int(np.argmin(vals) if direction=="↓" else np.argmax(vals))
        bars[best_i].set_edgecolor("#FFD700"); bars[best_i].set_linewidth(2.5)
        ax.text(x[best_i], vals[best_i]*0.5 if vals[best_i] > 0 else 0.05,
                "★", ha="center", va="center", fontsize=14,
                color="#FFD700", fontweight="bold", zorder=5)

        ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=8)
        ax.set_title(f"{label}  ({direction} better)", fontsize=9, fontweight="bold")
        ax.set_ylabel(label, fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_ylim(0, max(vals)*1.20 if max(vals) > 0 else 1)

    handles = [plt.Rectangle((0,0),1,1, color=palette[i%len(palette)]) for i in range(n)]
    fig.legend(handles, model_names, loc="lower center", ncol=min(n,4),
               fontsize=8, title="Model", title_fontsize=8,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.03))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    path = os.path.join(save_dir, "grouped_comparison_all_models.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved grouped comparison chart: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 8.  EVALUATE ONE CHECKPOINT
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(ckpt_path, head_type, device):
    splits  = np.load(os.path.join(DATA_DIR, "cifar10h_splits.npz"))
    test_ds = CIFAR10HDataset(splits["test_images"], splits["test_labels"],
                               splits["test_soft"],  augment=False)
    model   = DisagreementPredictor(head_type=head_type).to(device)
    state   = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model"])

    q, p, _ = get_predictions(model, test_ds, device)
    dist_m  = distribution_matching_report(p, q)
    ent_m   = entropy_quality_report(p, q)
    prec_m  = precision_at_k(p, q)

    run_name = os.path.basename(os.path.dirname(ckpt_path))
    plot_entropy_scatter(ent_m["H_p"], ent_m["H_q"], run_name)
    plot_qualitative(splits["test_images"], p, q, ent_m["H_p"], run_name)

    metrics = {**dist_m, "H_pearson": ent_m["H_pearson"],
               "H_spearman": ent_m["H_spearman"], **prec_m}
    print_summary_table({run_name: metrics})
    return metrics, run_name


# ═══════════════════════════════════════════════════════════════════════════════
# 9.  COMPARE MODE
# ═══════════════════════════════════════════════════════════════════════════════

def compare_all_checkpoints(device, head_type="mlp"):
    """Evaluate every best.pt found in checkpoints/ and produce grouped chart."""
    ckpt_files = sorted(glob.glob(os.path.join("checkpoints","**","best.pt"),
                                   recursive=True))
    if not ckpt_files:
        print("  No checkpoints found. Run 04_train.py first.")
        return

    all_results = {}
    for ckpt in ckpt_files:
        run_name = os.path.basename(os.path.dirname(ckpt))
        print(f"\n── Evaluating: {run_name} ──")
        try:
            ht = head_type
            for h in ["linear","mlp","tempscale"]:
                if h in run_name: ht = h; break
            metrics, name = evaluate(ckpt, ht, device)
            all_results[name] = metrics
        except Exception as e:
            print(f"  Skipped {run_name}: {e}")

    if all_results:
        print_summary_table(all_results)
        plot_grouped_comparison(all_results)
    return all_results


# ═══════════════════════════════════════════════════════════════════════════════
# 10.  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",    default=None)
    p.add_argument("--head",    default="mlp", choices=["linear","mlp","tempscale"])
    p.add_argument("--compare", action="store_true",
                   help="Evaluate ALL checkpoints and produce grouped chart (§6.1)")
    args   = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.compare:
        compare_all_checkpoints(device, head_type=args.head)
    elif args.ckpt:
        metrics, run_name = evaluate(args.ckpt, args.head, device)
        plot_grouped_comparison({run_name: metrics})
    else:
        print("Provide --ckpt <path>  or  --compare\n"
              "Example: python 05_metrics.py --ckpt checkpoints/kl_mlp_cifar10/best.pt")
