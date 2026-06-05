# CIFAR-10H: Predicting Human Annotator Disagreement
# DNN (CS3223)3rd Year Course Project


# Project Summary

This project builds a **ResNet-18-based CNN** that predicts the *full human
annotator label distribution* for a given CIFAR-10 image (from the CIFAR-10H
dataset), rather than a single hard label.  The model is evaluated on how well
it replicates human perceptual uncertainty.



# File Manifest

| File | What it does | Spec Section |
|------|--------------|--------------|
| `01_data_pipeline.py` | Download data, sanity checks, entropy analysis, train/val/test split, all data-stage plots | §4, §5.1 |
| `02_models.py` | ResNet-18 backbone (CIFAR-adapted) + three prediction heads (Linear, MLP, Temp-Scaled) | §5.2 |
| `03_losses.py` | KL, JSD, Custom (KL+Entropy Penalty), EMD (Bonus) | §5.3 |
| `04_train.py` | Training loop: hard-label pretrain → soft fine-tune, early stopping, logging, loss curves | §5.4 |
| `05_metrics.py` | KL, JSD, COS, H-Pearson, H-Spearman, P@K, scatter + qualitative plots, summary table | §6.1 |
| `06_experiments.py` | All ablations (A/B/C/D), robustness checks (A/B/C), Grad-CAM, failure cases | §6.2–6.4 |
| `run_all.sh` | End-to-end pipeline script | — |
| `requirements.txt` | Python dependencies | — |



# Quick Start

```bash
pip install -r requirements.txt

# Run everything end-to-end (~2 hrs on GPU, ~8 hrs on CPU)
bash run_all.sh

# Or run individual steps
python 01_data_pipeline.py          # Download + EDA
python train.py --loss kl --head mlp --init cifar10 --epochs 100
python metrics.py --ckpt checkpoints/kl_mlp_cifar10/best.pt --head mlp
```



# Architecture


Input (32×32×3)
      ↓
ResNet-18 Backbone  ← CIFAR-adapted (3×3 stem, no max-pool)
  stem → layer1 → layer2 → layer3 → layer4 → AdaptiveAvgPool → 512-d vector
      ↓
Prediction Head  [Linear | MLP | Temperature-Scaled]
      ↓
Softmax → q(y|x)  (10-d distribution over CIFAR-10 classes)


Key design choice: The standard ImageNet ResNet-18 uses a 7×7 stride-2
convolution + max-pool in the stem, which would reduce 32×32 images to 4×4
feature maps before the residual blocks.  We replace this with a 3×3 stride-1
convolution and remove the max-pool, giving 8×8 feature maps at the deepest
layer—preserving spatial detail critical for modelling ambiguity.



# Loss Functions

| Loss | Formula | Why |
|------|---------|-----|
| **KL Divergence** (mandatory) | KL(p‖q) = Σ p·log(p/q) | Standard information-theoretic baseline |
| **JSD** (mandatory) | 0.5·KL(p‖M)+0.5·KL(q‖M) | Symmetric, bounded; handles zero bins |
| **KL + Entropy Penalty** (custom) | KL(p‖q) + λ·|H(p)−H(q)| | Explicitly penalises errors in uncertainty level |
| **EMD** (bonus) | Σ|CDF_p−CDF_q| | Respects class order/semantics |



# Initialisation Strategies (Ablation A)

| Strategy | Description |
|----------|-------------|
| `scratch` | Random Kaiming init |
| `cifar10` | Pretrain 50 ep on hard labels → fine-tune on soft |
| `imagenet`| Copy matching layer weights from torchvision ResNet-18 |

The hard-label pretraining step is crucial: it gives the backbone a strong
visual representation before the relatively small CIFAR-10H training set
(6,000 images) is used for soft-label fine-tuning.



# Random Seed
All experiments use `SEED = 42` for reproducibility. Document this in your report.


# Output Directories


plots/
  data/           ← entropy histogram, per-class entropy, confusion matrix, example grid
  training/       ← loss + metric curves for each run
  evaluation/     ← entropy scatter plots, qualitative examples
  experiments/    ← ablation charts, corruption plots, Grad-CAM, failure cases
checkpoints/      ← best.pt for each run
logs/             ← training history JSON for each run
data/             ← raw CIFAR-10 / CIFAR-10H files + processed splits

