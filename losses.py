"""
03_losses.py
============
Loss Functions for Human Disagreement Prediction
-------------------------------------------------
PURPOSE: Implement and document all losses required by Section 5.3 of the
         project spec:
           1. KL Divergence (mandatory baseline)
           2. Jensen-Shannon Divergence (mandatory second loss)
           3. Custom composite loss: KL + Entropy-Error Penalty (mandatory)
           4. (Bonus) Earth Mover's Distance / Wasserstein-1

WHY EACH LOSS IS NEEDED:
  • KL Divergence: standard information-theoretic measure of how far q is
    from p.  Mandatory per spec; asymmetric (penalises under-confidence more
    than over-confidence).
  • JSD: symmetric, bounded [0, log2] version of KL. Better behaved when
    distributions have zero-probability bins.
  • Custom (KL + Entropy Penalty): KL alone does not explicitly penalise
    errors in the *level* of uncertainty.  The entropy penalty adds a term
    that punishes the model for predicting the wrong entropy magnitude,
    which is directly related to the disagreement level — the core target
    of this project.
  • EMD (Bonus): respects the semantic distance between classes (e.g., cat
    vs. dog is closer than cat vs. airplane).

Imported by: 04_train.py, 06_experiments.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


EPS = 1e-10   # numerical stability floor


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  KL DIVERGENCE LOSS  (Mandatory)
# ═══════════════════════════════════════════════════════════════════════════════

class KLDivergenceLoss(nn.Module):
    """
    KL( p_human || q_model )  — forward KL.

    Mathematical form:
        KL(p||q) = Σ_y  p(y) · log[ p(y) / q(y) ]

    Plain English:
        Measures how many extra bits are needed to describe samples drawn
        from the human distribution p when using the model distribution q
        as the coding scheme.

    Suitability for this task:
        ✓ Natural baseline for distribution matching.
        ✓ Zero iff p = q.
        ✗ Asymmetric: heavily penalises q assigning near-zero mass where p > 0,
          which can cause numerical issues and may push the model to spread
          mass too conservatively.
    """
    def __init__(self, reduction="batchmean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, q, p):
        """
        q: predicted distribution  (B, 10)  — model output
        p: target  distribution    (B, 10)  — human soft labels
        Returns scalar loss.
        """
        q = q.clamp(min=EPS)
        p = p.clamp(min=EPS)
        kl = (p * (p.log() - q.log())).sum(dim=-1)   # (B,)
        if self.reduction == "batchmean":
            return kl.mean()
        elif self.reduction == "sum":
            return kl.sum()
        return kl


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  JENSEN-SHANNON DIVERGENCE  (Mandatory second loss)
# ═══════════════════════════════════════════════════════════════════════════════

class JSDivergenceLoss(nn.Module):
    """
    Jensen-Shannon Divergence (JSD).

    Mathematical form:
        M   = (p + q) / 2
        JSD = 0.5 · KL(p||M) + 0.5 · KL(q||M)

    Plain English:
        A symmetric measure of how different two distributions are.
        Bounded in [0, log2] ≈ [0, 0.693] (natural log) or [0, 1] (log base 2).

    Suitability:
        ✓ Symmetric: treats the model and human distribution equally.
        ✓ Bounded: avoids exploding gradients that KL can produce near zero.
        ✓ Well defined even when p or q has zero-probability bins.
        ~ Slightly more expensive to compute than KL (two KL computations).
    """
    def __init__(self, reduction="batchmean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, q, p):
        p = p.clamp(min=EPS)
        q = q.clamp(min=EPS)
        m = 0.5 * (p + q)
        jsd = 0.5 * (p * (p.log() - m.log())).sum(-1) + \
              0.5 * (q * (q.log() - m.log())).sum(-1)
        if self.reduction == "batchmean":
            return jsd.mean()
        return jsd


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  CUSTOM / COMPOSITE LOSS  (Mandatory)
#     KL + Entropy-Error Penalty
# ═══════════════════════════════════════════════════════════════════════════════

class EntropyPenaltyLoss(nn.Module):
    """
    Composite: KL(p||q)  +  λ · |H(p) − H(q)|

    Mathematical form:
        L_custom = KL(p||q)  +  λ · mean_over_batch | H(p) - H(q) |

        where H(r) = −Σ_y r(y) log r(y)  (Shannon entropy in nats)

    Plain English:
        The base KL term pushes the model to match the shape of the human
        distribution.  The entropy penalty adds an explicit objective to
        match the *level of disagreement* (entropy).  If the model predicts
        a confident distribution when humans are uncertain (or vice versa),
        the penalty fires even if the most-probable class happens to agree.

    Why this captures something the standard losses miss:
        KL and JSD both compare full distribution shapes, but they weight
        each class by its probability.  For very low-entropy images the
        KL is almost entirely determined by the dominant class, so errors
        in the "tail" (minority class probabilities) are largely invisible.
        The entropy term makes the total *spread* explicitly part of the loss,
        which is exactly what disagreement prediction requires.

    Args:
        lam: weight for the entropy penalty term (default 0.5).
    """
    def __init__(self, lam=0.5):
        super().__init__()
        self.lam = lam
        self._kl = KLDivergenceLoss()

    def forward(self, q, p):
        kl_loss = self._kl(q, p)
        H_p     = -(p.clamp(min=EPS) * p.clamp(min=EPS).log()).sum(-1)
        H_q     = -(q.clamp(min=EPS) * q.clamp(min=EPS).log()).sum(-1)
        ent_pen = (H_p - H_q).abs().mean()
        return kl_loss + self.lam * ent_pen


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  EARTH MOVER'S DISTANCE  (Bonus)
# ═══════════════════════════════════════════════════════════════════════════════

# CIFAR-10 semantic distance matrix
# Rows/cols: airplane auto bird cat deer dog frog horse ship truck
# Values chosen based on WordNet / common-sense proximity.
_SEMANTIC_DIST = np.array([
#  apl  aut  brd  cat  der  dog  frg  hrs  shp  trk
  [0.0, 0.8, 0.6, 0.8, 0.7, 0.8, 0.8, 0.7, 0.5, 0.7],  # airplane
  [0.8, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.7, 0.7, 0.3],  # automobile
  [0.6, 0.9, 0.0, 0.7, 0.5, 0.7, 0.5, 0.6, 0.8, 0.9],  # bird
  [0.8, 0.9, 0.7, 0.0, 0.6, 0.2, 0.7, 0.6, 0.9, 0.9],  # cat
  [0.7, 0.9, 0.5, 0.6, 0.0, 0.5, 0.7, 0.3, 0.9, 0.9],  # deer
  [0.8, 0.9, 0.7, 0.2, 0.5, 0.0, 0.7, 0.4, 0.9, 0.9],  # dog
  [0.8, 0.9, 0.5, 0.7, 0.7, 0.7, 0.0, 0.7, 0.8, 0.9],  # frog
  [0.7, 0.7, 0.6, 0.6, 0.3, 0.4, 0.7, 0.0, 0.8, 0.8],  # horse
  [0.5, 0.7, 0.8, 0.9, 0.9, 0.9, 0.8, 0.8, 0.0, 0.6],  # ship
  [0.7, 0.3, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.6, 0.0],  # truck
], dtype=np.float32)


class EMDLoss(nn.Module):
    """
    Approximate Earth Mover's Distance (Wasserstein-1) using a
    1-D CDF trick over a sorted sequence of classes.

    NOTE: The exact EMD requires solving a linear programme; for practical
    deep-learning training we use the closed-form CDF approximation which is
    differentiable and cheap.  It is exact for 1-D distributions; for 10
    classes arranged linearly it is an approximation.  In a bonus extension,
    the semantic distance matrix above can be used with the POT library for
    the true Wasserstein distance.

    Mathematical form (1-D CDF approximation):
        EMD ≈ Σ_k | CDF_p(k) − CDF_q(k) |

    Suitability:
        ✓ Metric: satisfies triangle inequality.
        ✓ Respects class ordering (confusing cat with dog < confusing cat with truck).
        ✗ The 1-D version ignores the 2-D semantic structure (use POT for that).
    """
    def __init__(self, reduction="batchmean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, q, p):
        cdf_p   = p.cumsum(dim=-1)
        cdf_q   = q.cumsum(dim=-1)
        emd     = (cdf_p - cdf_q).abs().sum(dim=-1)   # (B,)
        if self.reduction == "batchmean":
            return emd.mean()
        return emd


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  REGISTRY  (used by 04_train.py and 06_experiments.py)
# ═══════════════════════════════════════════════════════════════════════════════

LOSS_REGISTRY = {
    "kl":      KLDivergenceLoss,
    "jsd":     JSDivergenceLoss,
    "custom":  EntropyPenaltyLoss,
    "emd":     EMDLoss,          # bonus
}


def get_loss(name, **kwargs):
    if name not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{name}'. Choose from {list(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[name](**kwargs)


# ─── Smoke test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    B = 8
    p = torch.softmax(torch.randn(B, 10), dim=-1)
    q = torch.softmax(torch.randn(B, 10), dim=-1)

    for name, cls in LOSS_REGISTRY.items():
        loss = cls()(q, p)
        print(f"  {name:10s}  loss = {loss.item():.4f}")
    print("\n✓ Loss file OK.\n")
