"""
04_train.py
===========
Training Loop  —  Colab-safe, fully resume-capable
----------------------------------------------------
PURPOSE: Train DisagreementPredictor models on CIFAR-10H soft labels.
         Supports three modes:
           a) train from scratch on soft labels only
           b) pretrain on CIFAR-10 hard labels → fine-tune on soft labels
           c) fine-tune from ImageNet-pretrained torchvision weights

COLAB RESUME DESIGN
───────────────────
Google Colab sessions disconnect without warning.  Every long-running phase
saves a *resume checkpoint* so the next run continues exactly where it left off:

  Phase 1 — Hard-label pretraining (--init cifar10)
    checkpoints/pretrain_hard_resume.pt   ← saves every epoch
    checkpoints/pretrain_hard.pt          ← saves final weights only

  Phase 2 — Soft-label fine-tuning
    checkpoints/<run_name>/resume.pt      ← saves every epoch (model + opt + sched
                                            + history + best_val + no_improve counter)
    checkpoints/<run_name>/best.pt        ← best val-loss model weights only

On restart, just re-run the exact same command — the script detects the resume
checkpoint and skips already-completed epochs automatically.

Usage examples:
    python 04_train.py --loss kl --head mlp --init cifar10 --epochs 100
    python 04_train.py --loss custom --head mlp --init scratch --epochs 80
    python 04_train.py --loss kl --head mlp --init imagenet --epochs 100
    python 04_train.py --help
"""

import os, argparse, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# Local modules (same directory)
from models import DisagreementPredictor, count_parameters
from losses import get_loss

# ─── Seed ────────────────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ─── Paths ───────────────────────────────────────────────────────────────────
DATA_DIR  = "data"
CKPT_DIR  = "checkpoints"
LOG_DIR   = "logs"
PLOTS_DIR = "plots/training"
for d in [CKPT_DIR, LOG_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  DATASETS
# ═══════════════════════════════════════════════════════════════════════════════

class CIFAR10HDataset(Dataset):
    """Dataset wrapping (images, hard_labels, soft_labels) arrays."""

    MEAN = (0.4914, 0.4822, 0.4465)
    STD  = (0.2470, 0.2435, 0.2616)

    def __init__(self, images, hard_labels, soft_labels, augment=False):
        self.images      = images          # (N, 32, 32, 3)  uint8
        self.hard_labels = hard_labels     # (N,)            int
        self.soft_labels = soft_labels     # (N, 10)         float32

        if augment:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.RandomHorizontalFlip(),
                T.RandomCrop(32, padding=4),
                T.ToTensor(),
                T.Normalize(self.MEAN, self.STD),
            ])
        else:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.ToTensor(),
                T.Normalize(self.MEAN, self.STD),
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img  = self.transform(self.images[idx])
        hard = torch.tensor(self.hard_labels[idx], dtype=torch.long)
        soft = torch.tensor(self.soft_labels[idx], dtype=torch.float32)
        return img, hard, soft


class CIFAR10HardDataset(Dataset):
    """For CIFAR-10 pretraining on hard labels (50 000 training images)."""

    MEAN = (0.4914, 0.4822, 0.4465)
    STD  = (0.2470, 0.2435, 0.2616)

    def __init__(self, images, labels, augment=True):
        self.images = images
        self.labels = labels
        if augment:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.RandomHorizontalFlip(),
                T.RandomCrop(32, padding=4),
                T.ToTensor(),
                T.Normalize(self.MEAN, self.STD),
            ])
        else:
            self.transform = T.Compose([
                T.ToPILImage(), T.ToTensor(),
                T.Normalize(self.MEAN, self.STD),
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img   = self.transform(self.images[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  INLINE METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def kl_numpy(p, q, eps=1e-10):
    p, q = np.clip(p, eps, 1), np.clip(q, eps, 1)
    return (p * np.log(p / q)).sum(axis=1).mean()


def entropy_numpy(p, eps=1e-10):
    p = np.clip(p, eps, 1)
    return -(p * np.log(p)).sum(axis=1)


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  PHASE 1 — PRETRAINING ON CIFAR-10 HARD LABELS  (resume-capable)
# ═══════════════════════════════════════════════════════════════════════════════

def pretrain_hard_labels(model, train_images, train_labels, device,
                         epochs=50, lr=0.1, batch_size=128,
                         ckpt_path="checkpoints/pretrain_hard.pt"):
    """
    Pretrain backbone + temporary classification head on CIFAR-10 hard labels.

    Resume logic:
      Looks for checkpoints/pretrain_hard_resume.pt.
      If found, restores model weights, optimiser state, scheduler state,
      and the epoch counter so training resumes from the next epoch.
    """
    resume_path = ckpt_path.replace(".pt", "_resume.pt")

    hard_head = nn.Linear(512, 10).to(device)
    params    = list(model.parameters()) + list(hard_head.parameters())
    opt       = optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    sched     = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    start_epoch = 1

    # ── Try to resume ─────────────────────────────────────────────────────────
    if os.path.exists(resume_path):
        print(f"\n  [RESUME] Found pretrain resume checkpoint: {resume_path}")
        resume = torch.load(resume_path, map_location=device)
        model.load_state_dict(resume["model"])
        hard_head.load_state_dict(resume["hard_head"])
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        start_epoch = resume["epoch"] + 1
        print(f"  [RESUME] Resuming from epoch {start_epoch}/{epochs}")
        if start_epoch > epochs:
            print("  [RESUME] Pretraining already complete — skipping.")
            return model
    else:
        print("\n── Pretraining on CIFAR-10 hard labels from scratch ──")

    ce_loss = nn.CrossEntropyLoss()
    ds      = CIFAR10HardDataset(train_images, train_labels, augment=True)
    loader  = DataLoader(ds, batch_size=batch_size, shuffle=True,
                         num_workers=2, pin_memory=True)

    model.train(); hard_head.train()
    for ep in range(start_epoch, epochs + 1):
        total, correct = 0, 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            features = model.backbone(imgs)
            logits   = hard_head(features)
            loss     = ce_loss(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            correct += (logits.argmax(1) == labels).sum().item()
            total   += len(labels)
        sched.step()

        acc = correct / total
        if ep % 5 == 0 or ep == epochs:
            print(f"  Pretrain epoch {ep:3d}/{epochs}  acc={acc:.3f}")

        # ── Save resume checkpoint every epoch ────────────────────────────────
        torch.save({
            "epoch":      ep,
            "model":      model.state_dict(),
            "hard_head":  hard_head.state_dict(),
            "opt":        opt.state_dict(),
            "sched":      sched.state_dict(),
            "acc":        acc,
        }, resume_path)

    # Save final backbone-only weights (used by fine-tune phase)
    torch.save({"model": model.state_dict()}, ckpt_path)
    print(f"  Saved pretrain checkpoint: {ckpt_path}")

    # Clean up the resume file — pretraining is done
    if os.path.exists(resume_path):
        os.remove(resume_path)
        print(f"  Removed resume checkpoint (pretraining complete).")

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  PHASE 2 — SOFT-LABEL TRAINING / FINE-TUNING  (resume-capable)
# ═══════════════════════════════════════════════════════════════════════════════

def train_soft(model, train_ds, val_ds, loss_fn, device,
               epochs=100, lr=1e-3, batch_size=128, patience=15,
               run_name="run", freeze_backbone=False):
    """
    Train (or fine-tune) the model on CIFAR-10H soft labels.

    Resume logic:
      Looks for checkpoints/<run_name>/resume.pt.
      If found, fully restores:
        • model weights
        • optimiser state (Adam moments)
        • scheduler state (cosine annealing position)
        • training history (loss curves, KL curves)
        • best_val and no_improve counter (early stopping state)
        • start epoch

    Args:
        freeze_backbone (int | False):
            If int N, backbone params are frozen for the first N epochs,
            then unfrozen.  Resume is aware of this: if resuming at epoch > N,
            the backbone is immediately unfrozen.
    """
    run_dir   = os.path.join(CKPT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_best   = os.path.join(run_dir, "best.pt")
    ckpt_resume = os.path.join(run_dir, "resume.pt")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=256, shuffle=False,
                              num_workers=2, pin_memory=True)

    opt   = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history    = {"train_loss": [], "val_loss": [], "val_kl": []}
    best_val   = float("inf")
    no_improve = 0
    start_ep   = 1

    # ── Try to resume ─────────────────────────────────────────────────────────
    if os.path.exists(ckpt_resume):
        print(f"\n  [RESUME] Found soft-train resume checkpoint: {ckpt_resume}")
        resume = torch.load(ckpt_resume, map_location=device)
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        history    = resume["history"]
        best_val   = resume["best_val"]
        no_improve = resume["no_improve"]
        start_ep   = resume["epoch"] + 1
        print(f"  [RESUME] Resuming soft-training from epoch {start_ep}/{epochs}  "
              f"(best_val={best_val:.4f}, no_improve={no_improve})")
        if start_ep > epochs:
            print("  [RESUME] Training already complete — skipping.")
            return history, ckpt_best
    else:
        print(f"\n── Soft-label training '{run_name}' from epoch 1/{epochs} ──")

    # ── Training loop ─────────────────────────────────────────────────────────
    for ep in range(start_ep, epochs + 1):

        # Freeze / unfreeze backbone
        if isinstance(freeze_backbone, int) and freeze_backbone > 0:
            frozen = ep <= freeze_backbone
            for p in model.backbone.parameters():
                p.requires_grad = not frozen
            if ep == freeze_backbone + 1:
                print(f"  Unfreezing backbone at epoch {ep}.")

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_losses = []
        for imgs, _, soft in train_loader:
            imgs, soft = imgs.to(device), soft.to(device)
            q    = model(imgs)
            loss = loss_fn(q, soft)
            opt.zero_grad(); loss.backward(); opt.step()
            train_losses.append(loss.item())
        sched.step()

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_losses, all_q, all_p = [], [], []
        with torch.no_grad():
            for imgs, _, soft in val_loader:
                imgs, soft = imgs.to(device), soft.to(device)
                q = model(imgs)
                val_losses.append(loss_fn(q, soft).item())
                all_q.append(q.cpu().numpy())
                all_p.append(soft.cpu().numpy())

        all_q  = np.concatenate(all_q)
        all_p  = np.concatenate(all_p)
        val_kl = kl_numpy(all_p, all_q)
        tl     = float(np.mean(train_losses))
        vl     = float(np.mean(val_losses))

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["val_kl"].append(float(val_kl))

        if ep % 5 == 0 or ep == epochs:
            print(f"  [{run_name}] ep {ep:3d}/{epochs}  "
                  f"train={tl:.4f}  val={vl:.4f}  val_kl={val_kl:.4f}")

        # ── Best-model checkpoint ──────────────────────────────────────────────
        if vl < best_val:
            best_val   = vl
            no_improve = 0
            torch.save({"epoch": ep, "model": model.state_dict(),
                        "val_loss": vl, "val_kl": val_kl}, ckpt_best)
        else:
            no_improve += 1

        # ── Resume checkpoint — saved every epoch (small overhead) ─────────────
        torch.save({
            "epoch":      ep,
            "model":      model.state_dict(),
            "opt":        opt.state_dict(),
            "sched":      sched.state_dict(),
            "history":    history,
            "best_val":   best_val,
            "no_improve": no_improve,
            "run_name":   run_name,
        }, ckpt_resume)

        # ── Early stopping ─────────────────────────────────────────────────────
        if no_improve >= patience:
            print(f"  Early stopping at epoch {ep} "
                  f"(no improvement for {patience} epochs).")
            break

    # Save training log (JSON — readable outside Python)
    log_path = os.path.join(LOG_DIR, f"{run_name}_history.json")
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Log saved: {log_path}")

    # Clean up resume file — training is done, saves disk space on Drive
    if os.path.exists(ckpt_resume):
        os.remove(ckpt_resume)
        print(f"  Removed resume checkpoint (training complete).")

    return history, ckpt_best


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  PLOT TRAINING CURVES
# ═══════════════════════════════════════════════════════════════════════════════

def plot_curves(history, run_name):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train loss", lw=1.5)
    axes[0].plot(history["val_loss"],   label="Val loss",   lw=1.5)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{run_name} — Loss curves"); axes[0].legend()

    axes[1].plot(history["val_kl"], color="crimson", lw=1.5)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("KL Divergence")
    axes[1].set_title(f"{run_name} — Validation KL")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{run_name}_curves.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved curves: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Train DisagreementPredictor on CIFAR-10H.\n"
                    "Safe to interrupt and re-run — training resumes automatically."
    )
    p.add_argument("--loss",   default="kl",
                   choices=["kl","jsd","custom","emd"])
    p.add_argument("--head",   default="mlp",
                   choices=["linear","mlp","tempscale"])
    p.add_argument("--init",   default="cifar10",
                   choices=["scratch","cifar10","imagenet"],
                   help="Backbone initialisation strategy.\n"
                        "  imagenet: copies matching layer weights from torchvision "
                        "ResNet-18. NOTE: the CIFAR stem (3×3 stride-1) does NOT match "
                        "the ImageNet stem (7×7 stride-2), so only layers 1–4 and BN "
                        "stats are transferred (~85%% of backbone params). The stem is "
                        "randomly re-initialised. Expect a small warm-up dip in the "
                        "first ~5 epochs as the stem adapts.")
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--pretrain_epochs", type=int,   default=50,
                   help="Epochs for hard-label pretraining (--init cifar10 only)")
    p.add_argument("--lr",              type=float, default=1e-3)
    p.add_argument("--batch",           type=int,   default=128)
    p.add_argument("--patience",        type=int,   default=15)
    p.add_argument("--freeze_epochs",   type=int,   default=0,
                   help="Freeze backbone for this many epochs at the start of "
                        "soft fine-tuning (0 = never freeze)")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ─── Load data ───────────────────────────────────────────────────────────
    splits   = np.load(os.path.join(DATA_DIR, "cifar10h_splits.npz"))
    train_ds = CIFAR10HDataset(splits["train_images"], splits["train_labels"],
                                splits["train_soft"],  augment=True)
    val_ds   = CIFAR10HDataset(splits["val_images"],   splits["val_labels"],
                                splits["val_soft"],    augment=False)

    # ─── Model ───────────────────────────────────────────────────────────────
    model = DisagreementPredictor(head_type=args.head).to(device)
    tot, trn = count_parameters(model)
    print(f"Parameters: {tot:,}  (trainable: {trn:,})")

    # ─── Initialisation ──────────────────────────────────────────────────────
    run_name    = f"{args.loss}_{args.head}_{args.init}"
    resume_path = os.path.join(CKPT_DIR, run_name, "resume.pt")

    # If a full soft-train resume exists we skip init entirely — the model
    # weights are already inside the resume checkpoint.
    if os.path.exists(resume_path):
        print(f"  [RESUME] Soft-train resume found — skipping init phase.")

    elif args.init == "cifar10":
        pretrain_ckpt        = os.path.join(CKPT_DIR, "pretrain_hard.pt")
        pretrain_resume_ckpt = os.path.join(CKPT_DIR, "pretrain_hard_resume.pt")

        if os.path.exists(pretrain_ckpt):
            # Final pretrain weights exist — load backbone only
            state = torch.load(pretrain_ckpt, map_location=device)
            backbone_state = {k.replace("backbone.", ""): v
                              for k, v in state["model"].items()
                              if k.startswith("backbone.")}
            model.backbone.load_state_dict(backbone_state, strict=False)
            print(f"  Loaded pretrained backbone from {pretrain_ckpt}")
        else:
            # Run pretraining (resumes internally if pretrain_hard_resume.pt exists)
            pretrain_hard_labels(
                model,
                splits["all_train_images"], splits["all_train_labels"],
                device, epochs=args.pretrain_epochs,
                ckpt_path=pretrain_ckpt
            )
            # After pretraining, reload backbone from the final checkpoint
            state = torch.load(pretrain_ckpt, map_location=device)
            backbone_state = {k.replace("backbone.", ""): v
                              for k, v in state["model"].items()
                              if k.startswith("backbone.")}
            model.backbone.load_state_dict(backbone_state, strict=False)

    elif args.init == "imagenet":
        import torchvision.models as tvm
        print("\n  Loading ImageNet ResNet-18 weights …")
        print("  ⚠  WARNING — partial weight transfer:")
        print("     The CIFAR stem (Conv 3×3 stride-1) does NOT match the ImageNet")
        print("     stem (Conv 7×7 stride-2 + MaxPool).  Only layers 1–4 and their")
        print("     BatchNorm statistics are transferred (~85 %% of backbone params).")
        print("     The stem is randomly re-initialised (Kaiming uniform).")
        print("     Expect a ~5-epoch warm-up dip while the stem adapts.\n")
        tv_resnet = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        our_state = model.backbone.state_dict()
        tv_state  = tv_resnet.state_dict()
        matched   = {k: v for k, v in tv_state.items()
                     if k in our_state and our_state[k].shape == v.shape}
        our_state.update(matched)
        model.backbone.load_state_dict(our_state, strict=False)
        print(f"  Transferred {len(matched)}/{len(our_state)} backbone tensors "
              f"from ImageNet ResNet-18.")

    # ─── Loss ────────────────────────────────────────────────────────────────
    loss_fn   = get_loss(args.loss)
    freeze_bb = args.freeze_epochs if (args.init != "scratch"
                                       and args.freeze_epochs > 0) else False

    # ─── Soft-label training (resumes automatically) ─────────────────────────
    history, best_ckpt = train_soft(
        model, train_ds, val_ds, loss_fn, device,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch,
        patience=args.patience, run_name=run_name,
        freeze_backbone=freeze_bb,
    )

    plot_curves(history, run_name)
    print(f"\n✓ Training complete.  Best checkpoint: {best_ckpt}\n")
