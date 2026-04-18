"""Unified training loop with phase support for pretrained models."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from price_action.training.callbacks import EarlyStopping, ModelCheckpoint
from price_action.training.phases import freeze_backbone, unfreeze_all, get_param_groups
from price_action.utils.logging import RunLogger, get_logger

logger = get_logger(__name__)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    is_train: bool = True,
) -> tuple[float, float]:
    """Run one epoch of training or evaluation.

    Args:
        model: The model.
        loader: DataLoader for this phase.
        criterion: Loss function.
        optimizer: Optimizer (only used when ``is_train=True``).
        device: Compute device.
        is_train: If True, run backward and step.

    Returns:
        ``(avg_loss, accuracy)`` for the epoch.
    """
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.no_grad() if not is_train else torch.enable_grad()
    with ctx:
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += inputs.size(0)

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device | str = "cpu",
    epochs: int = 50,
    learning_rate: float = 1e-3,
    patience: int = 5,
    scheduler_factor: float = 0.5,
    scheduler_patience: int = 3,
    checkpoint_dir: str | None = None,
    log_dir: str | None = None,
    # Pretrained phase options
    pretrained: bool = False,
    phase1_epochs: int = 5,
    phase1_lr: float | None = None,
    phase2_backbone_lr: float | None = None,
) -> dict[str, Any]:
    """Unified training loop with optional two-phase fine-tuning.

    For pretrained models (``pretrained=True``):
      - **Phase 1** (``phase1_epochs`` epochs): backbone frozen, only head trains.
      - **Phase 2** (remaining epochs): everything unfrozen, backbone gets
        a lower LR.

    For scratch models: single phase, all parameters train from the start.

    Args:
        model: The model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        criterion: Loss function.
        device: Compute device.
        epochs: Total number of epochs.
        learning_rate: Base learning rate (head LR for pretrained models).
        patience: Early stopping patience.
        scheduler_factor: LR scheduler reduction factor.
        scheduler_patience: LR scheduler patience.
        checkpoint_dir: Directory for model checkpoints.
        log_dir: Directory for training logs.
        pretrained: If True, enable two-phase training.
        phase1_epochs: Number of epochs for phase 1 (frozen backbone).
        phase1_lr: LR for phase 1 head training (defaults to *learning_rate*).
        phase2_backbone_lr: LR for backbone in phase 2 (defaults to lr/10).

    Returns:
        Dict with ``"best_val_loss"``, ``"best_epoch"``, ``"history"``.
    """
    device = torch.device(device) if isinstance(device, str) else device
    model = model.to(device)

    if phase1_lr is None:
        phase1_lr = learning_rate
    if phase2_backbone_lr is None:
        phase2_backbone_lr = learning_rate / 10.0

    # Callbacks
    early_stop = EarlyStopping(patience=patience)
    checkpoint = ModelCheckpoint(checkpoint_dir) if checkpoint_dir else None
    run_logger = RunLogger(log_dir) if log_dir else None

    history: list[dict[str, float]] = []

    # === Phase 1 (pretrained only): freeze backbone ===
    if pretrained:
        logger.info("Phase 1: training head only for %d epochs", phase1_epochs)
        freeze_backbone(model)
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=phase1_lr,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=scheduler_factor, patience=scheduler_patience,
        )

        for epoch in range(phase1_epochs):
            train_loss, train_acc = _run_epoch(
                model, train_loader, criterion, optimizer, device, is_train=True,
            )
            val_loss, val_acc = _run_epoch(
                model, val_loader, criterion, None, device, is_train=False,
            )
            scheduler.step(val_loss)

            metrics = {
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
                "phase": 1,
            }
            history.append(metrics)
            if run_logger:
                run_logger.log_epoch(epoch, metrics)
            if checkpoint:
                checkpoint(model, optimizer, epoch, val_loss, metrics)

            logger.info(
                "P1 E%02d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
                epoch, train_loss, train_acc, val_loss, val_acc,
            )

        # === Phase 2: unfreeze everything ===
        logger.info("Phase 2: unfreezing backbone for %d more epochs", epochs - phase1_epochs)
        unfreeze_all(model)
        param_groups = get_param_groups(model, phase2_backbone_lr, learning_rate)
        optimizer = torch.optim.Adam(param_groups)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=scheduler_factor, patience=scheduler_patience,
        )
        start_epoch = phase1_epochs
    else:
        # Scratch model: single phase
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=scheduler_factor, patience=scheduler_patience,
        )
        start_epoch = 0

    # === Main training loop ===
    for epoch in range(start_epoch, epochs):
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, optimizer, device, is_train=True,
        )
        val_loss, val_acc = _run_epoch(
            model, val_loader, criterion, None, device, is_train=False,
        )
        scheduler.step(val_loss)

        metrics = {
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
            "phase": 2 if pretrained else 1,
        }
        history.append(metrics)
        if run_logger:
            run_logger.log_epoch(epoch, metrics)
        if checkpoint:
            checkpoint(model, optimizer, epoch, val_loss, metrics)

        logger.info(
            "E%02d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
            epoch, train_loss, train_acc, val_loss, val_acc,
        )

        if early_stop(val_loss):
            logger.info("Early stopping triggered at epoch %d", epoch)
            break

    if run_logger:
        run_logger.close()

    best_epoch = min(range(len(history)), key=lambda i: history[i]["val_loss"])
    return {
        "best_val_loss": history[best_epoch]["val_loss"],
        "best_epoch": best_epoch,
        "history": history,
        "checkpoint_path": str(checkpoint.best_path) if checkpoint and checkpoint.best_path else None,
    }
