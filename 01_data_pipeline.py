"""
01_data_pipeline.py
===================
CIFAR-10H Data Pipeline
-----------------------
PURPOSE: Load CIFAR-10 images, align with CIFAR-10H soft labels,
split into train/val/test, compute entropy statistics, and produce
all required dataset-stage visualisations.

WHY NEEDED: The project requires a clean, reproducible pipeline before
any model is trained.  This file is the single source of truth for data
loading, splits, and sanity checks.

Run:  python 01_data_pipeline.py
"""

import os, random, requests, io, pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import entropy as scipy_entropy

# ─── Reproducibility ────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ─── Paths ───────────────────────────────────────────────────────────────────
DATA_DIR   = "data"
PLOTS_DIR  = "plots/data"
os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1.  DOWNLOAD HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def download_cifar10(data_dir=DATA_DIR):
    """Download CIFAR-10 if not already present, return unpickled batches."""
    url  = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    dest = os.path.join(data_dir, "cifar-10-python.tar.gz")
    if not os.path.exists(dest):
        print("Downloading CIFAR-10 …")
        r = requests.get(url, stream=True)
        with open(dest, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        import tarfile
        with tarfile.open(dest) as tf:
            tf.extractall(data_dir)
        print("CIFAR-10 extracted.")
    else:
        print("CIFAR-10 already present.")

    # Load test batch (CIFAR-10H labels map to the test set)
    test_path = os.path.join(data_dir, "cifar-10-batches-py", "test_batch")
    with open(test_path, "rb") as f:
        test_batch = pickle.load(f, encoding="bytes")

    # Load all training batches
    train_images, train_labels = [], []
    for i in range(1, 6):
        batch_path = os.path.join(data_dir, "cifar-10-batches-py", f"data_batch_{i}")
        with open(batch_path, "rb") as f:
            b = pickle.load(f, encoding="bytes")
        train_images.append(b[b"data"])
        train_labels.extend(b[b"labels"])

    train_images = np.concatenate(train_images, axis=0)   # (50000, 3072)
    train_images = train_images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # HWC
    train_labels = np.array(train_labels)

    test_images  = test_batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_labels  = np.array(test_batch[b"labels"])

    return train_images, train_labels, test_images, test_labels


def download_cifar10h(data_dir=DATA_DIR):
    """Download CIFAR-10H annotation counts CSV and return a (10000, 10) array."""
    url  = "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy"
    dest = os.path.join(data_dir, "cifar10h-counts.npy")
    if not os.path.exists(dest):
        print("Downloading CIFAR-10H …")
        r = requests.get(url)
        with open(dest, "wb") as f:
            f.write(r.content)
        print("CIFAR-10H saved.")
    else:
        print("CIFAR-10H already present.")

    counts = np.load(dest)            # shape (10000, 10)  integer vote counts
    # Normalise to probability distributions
    soft_labels = counts / counts.sum(axis=1, keepdims=True)   # (10000, 10)
    return soft_labels.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  SANITY CHECKS
# ═══════════════════════════════════════════════════════════════════════════════

def sanity_checks(test_images, test_labels, soft_labels):
    print("\n── Sanity Checks ──")
    assert test_images.shape[0] == soft_labels.shape[0] == 10_000, \
        "Image/label count mismatch!"
    assert soft_labels.shape[1] == 10, "Expected 10 classes."
    row_sums = soft_labels.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-5), \
        f"Soft labels don't sum to 1 — max deviation {np.abs(row_sums-1).max():.2e}"
    hard_labels = np.argmax(soft_labels, axis=1)
    agreement   = (hard_labels == test_labels).mean()
    print(f"  ✓ 10 000 images aligned with 10 000 soft labels.")
    print(f"  ✓ All soft-label vectors sum to 1.")
    print(f"  ✓ Hard-label agreement with CIFAR-10 majority: {agreement:.1%}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  ENTROPY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

CLASS_NAMES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]

def compute_entropy(soft_labels):
    """Shannon entropy in bits for each image."""
    return scipy_entropy(soft_labels.T, base=2)   # (10000,)


def make_entropy_histogram(entropies, save_dir=PLOTS_DIR):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(entropies, bins=60, color="#4C72B0", edgecolor="white", linewidth=0.4)
    ax.axvline(np.log2(10), color="crimson", ls="--", lw=1.5,
               label=f"Max entropy = {np.log2(10):.2f} bits")
    ax.set_xlabel("Shannon Entropy (bits)", fontsize=12)
    ax.set_ylabel("Number of images", fontsize=12)
    ax.set_title("Distribution of True Annotator Entropy — CIFAR-10H", fontsize=13)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, "entropy_histogram.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def make_per_class_entropy(soft_labels, test_labels, save_dir=PLOTS_DIR):
    entropies = compute_entropy(soft_labels)
    means  = [entropies[test_labels == c].mean() for c in range(10)]
    stds   = [entropies[test_labels == c].std()  for c in range(10)]

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(10)
    bars = ax.bar(x, means, yerr=stds, capsize=4, color="#DD8452",
                  edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Mean Shannon Entropy (bits)", fontsize=12)
    ax.set_title("Per-class Average Annotator Entropy", fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, "per_class_entropy.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def make_confusion_matrix(soft_labels, save_dir=PLOTS_DIR):
    """Average soft-label vector per class → confusion-style matrix."""
    hard_labels = np.argmax(soft_labels, axis=1)
    matrix = np.zeros((10, 10))
    for c in range(10):
        rows = soft_labels[hard_labels == c]
        matrix[c] = rows.mean(axis=0) if len(rows) else 0

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    ax.set_xlabel("Assigned class (column)"); ax.set_ylabel("Majority class (row)")
    ax.set_title("Average Annotator Distribution per Class (Confusion Matrix)", fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    path = os.path.join(save_dir, "annotator_confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def make_example_grid(test_images, soft_labels, save_dir=PLOTS_DIR, n=4):
    """Show n very-low-entropy and n very-high-entropy images with distributions."""
    entropies = compute_entropy(soft_labels)
    low_idx   = np.argsort(entropies)[:n]
    high_idx  = np.argsort(entropies)[-n:][::-1]

    fig = plt.figure(figsize=(14, 6))
    gs  = gridspec.GridSpec(2, n*2, figure=fig, wspace=0.05, hspace=0.4)

    def plot_row(indices, row_label, row):
        for col, idx in enumerate(indices):
            # Image
            ax_img = fig.add_subplot(gs[row, col*2])
            ax_img.imshow(test_images[idx])
            ax_img.axis("off")
            H = entropies[idx]
            ax_img.set_title(f"H={H:.2f}b", fontsize=8)

            # Bar chart of distribution
            ax_bar = fig.add_subplot(gs[row, col*2+1])
            ax_bar.bar(range(10), soft_labels[idx], color="#4C72B0", width=0.7)
            ax_bar.set_xticks(range(10))
            ax_bar.set_xticklabels([c[:3] for c in CLASS_NAMES],
                                    rotation=90, fontsize=6)
            ax_bar.set_ylim(0, 1)
            ax_bar.tick_params(labelsize=6)
            if col == 0:
                ax_bar.set_ylabel(row_label, fontsize=9)

    plot_row(low_idx,  "Low H  (high agreement)", row=0)
    plot_row(high_idx, "High H (high disagreement)", row=1)
    fig.suptitle("Examples: low vs high annotator disagreement", fontsize=12)

    path = os.path.join(save_dir, "example_grid_entropy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  TRAIN / VAL / TEST SPLIT OF CIFAR-10H
# ═══════════════════════════════════════════════════════════════════════════════

def make_splits(test_images, test_labels, soft_labels,
                n_train=6000, n_val=2000, n_test=2000, seed=SEED):
    """Split the 10 000 CIFAR-10H images into train / val / test."""
    rng  = np.random.default_rng(seed)
    idx  = rng.permutation(10_000)
    tr   = idx[:n_train]
    va   = idx[n_train:n_train+n_val]
    te   = idx[n_train+n_val:n_train+n_val+n_test]
    splits = {
        "train": (test_images[tr], test_labels[tr], soft_labels[tr]),
        "val":   (test_images[va], test_labels[va], soft_labels[va]),
        "test":  (test_images[te], test_labels[te], soft_labels[te]),
    }
    print(f"\n  Split sizes — train:{len(tr)} / val:{len(va)} / test:{len(te)}")
    return splits


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Load data
    train_images, train_labels, test_images, test_labels = download_cifar10()
    soft_labels = download_cifar10h()

    # Sanity checks
    sanity_checks(test_images, test_labels, soft_labels)

    # Entropy analysis
    print("\n── Generating data-stage visualisations ──")
    entropies = compute_entropy(soft_labels)
    print(f"  Entropy — mean:{entropies.mean():.3f}  "
          f"std:{entropies.std():.3f}  "
          f"max:{entropies.max():.3f}  "
          f"% images with H>1 bit: {(entropies>1).mean()*100:.1f}%")

    make_entropy_histogram(entropies)
    make_per_class_entropy(soft_labels, test_labels)
    make_confusion_matrix(soft_labels)
    make_example_grid(test_images, soft_labels)

    # Splits
    splits = make_splits(test_images, test_labels, soft_labels)

    # Save splits so other scripts can load them
    np.savez(os.path.join(DATA_DIR, "cifar10h_splits.npz"),
             train_images =splits["train"][0],
             train_labels =splits["train"][1],
             train_soft   =splits["train"][2],
             val_images   =splits["val"][0],
             val_labels   =splits["val"][1],
             val_soft     =splits["val"][2],
             test_images  =splits["test"][0],
             test_labels  =splits["test"][1],
             test_soft    =splits["test"][2],
             all_train_images=train_images,
             all_train_labels=train_labels)

    # Also save the full soft-label array for reference
    np.save(os.path.join(DATA_DIR, "cifar10h_soft_full.npy"), soft_labels)

    print("\n  All data saved to data/cifar10h_splits.npz")
    print("\n✓ Data pipeline complete.\n")
