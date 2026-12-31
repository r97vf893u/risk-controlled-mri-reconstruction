"""Resumable reconstructor training with L1 plus structural loss on normalized slices."""
import copy
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data")]

from data_processing import M4RawSlices, active_device, clear_cache, scan_groups, SPLITS, SEED
from metrics import normalized_batch, ssim
from pipeline import CHECKPOINT, CKPT_DIR, DATA_DIR, data_record, matching_state, split_batches
from reconstructor import Reconstructor

EPOCHS = 30
LR = 1e-3
SSIM_WEIGHT = 0.5
KEEP_CHECKPOINTS = 3


def reconstruction_loss(model, batch, device):
    """L1 plus weighted structural loss on normalized magnitude images."""
    kspace, mask, _, target = normalized_batch(batch, device)
    pred, _ = model(kspace, mask)
    return F.l1_loss(pred, target) + SSIM_WEIGHT * (1 - ssim(pred, target).mean())


def epoch_loss(model, batches, device, optimizer=None):
    """Mean per-slice loss over one pass, updating the weights when an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in batches:
            loss = reconstruction_loss(model, batch, device)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(batch["mask"])
            count += len(batch["mask"])
    clear_cache(device)
    if not math.isfinite(total):
        raise FloatingPointError("training diverged to a non-finite loss")
    return total / count


def epoch_checkpoints(folder):
    """Epoch checkpoints from oldest to newest."""
    return sorted(folder.glob("epoch_*.pt"))


def save_atomic(state, path):
    """Write through a temporary file; a crash cannot leave a truncated checkpoint."""
    partial = path.with_suffix(".tmp")
    torch.save(state, partial)
    partial.replace(path)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    device = active_device()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = M4RawSlices(DATA_DIR)
    groups = scan_groups(dataset, SPLITS, SEED)
    for name, items in groups.items():
        patients = {dataset.subjects[dataset.items[i][0]] for i in items}
        print(f"{name:9s} patients {len(patients):3d} | slices {len(items):4d}")
    train_set = copy.copy(dataset)
    train_batches = split_batches(train_set, groups["train"], shuffle=True)
    monitor_batches = split_batches(dataset, groups["monitor"])

    model = Reconstructor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    start_epoch, best_val = 0, float("inf")
    saved = epoch_checkpoints(CKPT_DIR)
    if saved:
        state = matching_state(saved[-1], dataset, device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best_val = state["epoch"] + 1, state["best_val"]
        print(f"resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        torch.manual_seed(SEED + epoch)
        train_set.epoch = epoch
        train_loss = epoch_loss(model, train_batches, device, optimizer)
        val_loss = epoch_loss(model, monitor_batches, device)
        improved = val_loss < best_val
        best_val = min(best_val, val_loss)
        state = {"model": model.state_dict(), "best_val": best_val, "data": data_record(dataset)}
        if improved:
            save_atomic(state, CHECKPOINT)
        save_atomic(state | {"optimizer": optimizer.state_dict(), "epoch": epoch}, CKPT_DIR / f"epoch_{epoch:03d}.pt")
        for path in epoch_checkpoints(CKPT_DIR)[:-KEEP_CHECKPOINTS]:
            path.unlink()
        print(f"epoch {epoch:03d} | train {train_loss:.4f} | monitor {val_loss:.4f}")
