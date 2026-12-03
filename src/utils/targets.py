"""OA-BreaCR risk-target construction.

OA-BreaCR has an ``n_classes``-way softmax head (event in year 1..n_classes-1,
plus a final "no cancer within the horizon" class). The other models use the
cumulative ``target`` / ``y_mask`` produced directly by the datasets, so no
target construction is needed for them.

Derived from the same raw labels the datasets expose:

* ``years_to_cancer``       0-indexed event year, equal to ``n_classes - 1`` for
  controls (no cancer within the horizon).
* ``years_to_last_followup`` number of years of follow-up.
"""
from __future__ import annotations

import torch


def build_categorical_target(years_to_cancer, years_lfu, n_classes, device=None):
    """One-hot target used by OA-BreaCR's ``n_classes``-way softmax head.

    Every sample is one-hot encoded: index ``0..n_classes-2`` for an event in
    that year, ``n_classes - 1`` for "no cancer within the horizon" (controls).
    Controls censored before the horizon keep only the years they were observed.
    """
    device = device or years_to_cancer.device
    B = years_to_cancer.shape[0]
    followup = n_classes - 1

    target = torch.zeros((B, n_classes), device=device)
    mask = torch.ones((B, n_classes), device=device)

    for i in range(B):
        label = int(years_to_cancer[i].item())
        lfu = int(years_lfu[i].item())

        # Always one-hot the label; controls have label == followup.
        target[i, min(label, followup)] = 1

        if label < followup:
            # Cancer within the horizon: drop the years after the event.
            mask[i, label + 1:] = 0
        elif lfu < followup:
            # Censored control: known cancer-free for indices 0..lfu-1.
            mask[i, lfu:] = 0

    return target, mask
