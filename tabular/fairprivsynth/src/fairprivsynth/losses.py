"""Reconstruction / target losses shared by the training loops."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class ReconLoss:
    """Mixed-type reconstruction loss (MSE for continuous/ordinal, cross-entropy per categorical
    block, BCE-with-logits for missingness indicators). Index tensors are built once so the
    callable is safe under ``torch.func.vmap``."""

    def __init__(self, prep, device):
        self.cont = (
            torch.tensor(prep.continuous_indices, device=device, dtype=torch.long) if prep.continuous_indices else None
        )
        self.ord = torch.tensor(prep.ordinal_indices, device=device, dtype=torch.long) if prep.ordinal_indices else None
        self.miss = (
            torch.tensor(prep.missing_indicator_indices, device=device, dtype=torch.long)
            if prep.missing_indicator_indices
            else None
        )
        self.cats = list(prep.categorical_slices)

    def __call__(self, recon, xb):
        losses = []
        if self.cont is not None:
            losses.append(F.mse_loss(recon.index_select(1, self.cont), xb.index_select(1, self.cont)))
        if self.ord is not None:
            losses.append(F.mse_loss(recon.index_select(1, self.ord), xb.index_select(1, self.ord)))
        for sl in self.cats:
            losses.append(F.cross_entropy(recon[:, sl], xb[:, sl].argmax(dim=1)))
        if self.miss is not None:
            losses.append(
                F.binary_cross_entropy_with_logits(recon.index_select(1, self.miss), xb.index_select(1, self.miss))
            )
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=xb.device)


def recon_loss_fn(recon, xb, prep):
    """Legacy-compatible functional form."""
    return ReconLoss(prep, xb.device)(recon, xb)


def target_loss_fn(y_logits, yb, target_type: str, weights=None):
    """MSE for regression targets, (optionally class-weighted) cross-entropy for classification."""
    if target_type == "regression":
        return F.mse_loss(y_logits.view(-1), yb.float().view(-1))
    return F.cross_entropy(y_logits, yb.long(), weight=weights)
