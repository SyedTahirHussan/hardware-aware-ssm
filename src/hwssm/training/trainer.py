"""Training and evaluation loops for the three deployment regimes.

The three regimes correspond to the three columns of the benchmark:

  * ``ideal``        - device model off during both training and eval (FP32).
  * ``naive`` (PTQ)  - train ideal, then flip the device model on only at eval:
                       the "deploy an off-the-shelf model to analog hardware" case.
  * ``hardware-aware`` - device model on *during training*, so the optimizer sees
                       the quantization and noise and learns to compensate.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils import RunningMean


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
) -> dict:
    """Return ``{'loss', 'accuracy'}`` over ``loader`` in eval mode."""
    criterion = criterion or nn.CrossEntropyLoss()
    model.eval()
    loss_m, acc_m = RunningMean(), RunningMean()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            preds = logits.argmax(dim=1)
            loss_m.update(loss.item(), n=y.size(0))
            acc_m.update((preds == y).float().mean().item(), n=y.size(0))
    return {"loss": loss_m.value, "accuracy": acc_m.value}


def train(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    log_every: int = 0,
    verbose: bool = True,
) -> dict:
    """Train ``model`` and return a history dict plus the best-eval snapshot.

    Uses AdamW with cosine annealing -- a robust default for this model size that
    needs no per-experiment tuning, which matters because the benchmark trains
    several models and any tuning bias would confound the comparison.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "test_loss": [], "test_acc": []}
    best_acc, best_state = -1.0, None

    for epoch in range(epochs):
        model.train()
        loss_m = RunningMean()
        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            loss_m.update(loss.item(), n=y.size(0))
            if log_every and step % log_every == 0 and verbose:
                print(f"  epoch {epoch} step {step}: loss={loss.item():.4f}")
        scheduler.step()

        metrics = evaluate(model, test_loader, device, criterion)
        history["train_loss"].append(loss_m.value)
        history["test_loss"].append(metrics["loss"])
        history["test_acc"].append(metrics["accuracy"])
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(
                f"epoch {epoch + 1:2d}/{epochs}: "
                f"train_loss={loss_m.value:.4f}  "
                f"test_loss={metrics['loss']:.4f}  "
                f"test_acc={metrics['accuracy']:.4f}"
            )

    history["best_acc"] = best_acc
    history["best_state"] = best_state
    return history
