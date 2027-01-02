import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


@torch.no_grad()
def apply_masks(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    """Zero out pruned weights in-place according to binary masks."""
    for name, param in model.named_parameters():
        if name in masks:
            param.mul_(masks[name])


def _mask_gradients(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    """Zero out gradients of pruned weights before optimizer.step()."""
    for name, param in model.named_parameters():
        if name in masks and param.grad is not None:
            param.grad.mul_(masks[name])


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    masks: dict[str, torch.Tensor] | None = None,
) -> tuple[float, float]:
    """Train for one epoch and return (train_error, train_loss)."""
    model.train()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()

        if masks is not None:
            _mask_gradients(model, masks)

        optimizer.step()

        if masks is not None:
            apply_masks(model, masks)

        batch_size = labels.size(0)
        total_loss += loss.detach() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum()
        total += batch_size

    train_loss = (total_loss / total).item()
    train_error = 1.0 - (correct.item() / total)
    return train_error, train_loss


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate without gradients and return (error, loss)."""
    model.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum()
        total += batch_size

    avg_loss = (total_loss / total).item()
    error = 1.0 - (correct.item() / total)
    return error, avg_loss


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float = 1e-4,
    device: torch.device | str = "cpu",
    csv_path: str | Path | None = None,
    init_weights_path: str | Path | None = None,
    masks: dict[str, torch.Tensor] | None = None,
    log_every: int = 50,
) -> dict[str, list[float]]:
    """Train a model, optionally saving initial weights W0 and per-epoch CSV metrics."""
    device = torch.device(device)
    model = model.to(device)

    # Save initial weights W0 BEFORE training or masking
    if init_weights_path is not None:
        init_path = Path(init_weights_path)
        init_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), init_path)

    if masks is not None:
        masks = {name: m.to(device) for name, m in masks.items()}
        apply_masks(model, masks)

    loss_fn = nn.CrossEntropyLoss()
    use_fused = device.type == "cuda"
    optimizer = optim.Adam(model.parameters(), lr=lr, fused=use_fused)

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_error": [],
        "train_loss": [],
        "test_error": [],
        "test_loss": [],
    }

    csv_file = None
    writer = None
    if csv_path is not None:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_error", "train_loss", "test_error", "test_loss"])

    try:
        for epoch in range(1, epochs + 1):
            train_err, train_loss = train_one_epoch(
                model, train_loader, optimizer, loss_fn, device, masks=masks
            )
            test_err, test_loss = evaluate(model, test_loader, loss_fn, device)

            history["epoch"].append(epoch)
            history["train_error"].append(train_err)
            history["train_loss"].append(train_loss)
            history["test_error"].append(test_err)
            history["test_loss"].append(test_loss)

            if writer is not None:
                writer.writerow([epoch, train_err, train_loss, test_err, test_loss])
                csv_file.flush()

            if log_every and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
                print(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train Err: {train_err:.4f} | Test Err: {test_err:.4f} | "
                    f"Train Loss: {train_loss:.4f}"
                )
    finally:
        if csv_file is not None:
            csv_file.close()

    return history