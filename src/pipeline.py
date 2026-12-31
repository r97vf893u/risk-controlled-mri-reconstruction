"""Paths, settings, batches, and fitted weights and gate shared by training, calibration, and evaluation."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data_processing import SEED, SPLITS, worker_count
from reconstructor import Reconstructor

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
CKPT_DIR = ROOT / "checkpoints" / "reconstructor"
CHECKPOINT = CKPT_DIR / "best.pt"
GATE_PATH = ROOT / "checkpoints" / "gate.json"
BATCH = 4
ALPHA = 0.1
LEVELS = (0.5, 0.75, 1.0)
PALETTE = {"T1": "#0072B2", "T2": "#D55E00", "FLAIR": "#009E73", "overall": "black"}


def split_batches(dataset, indices, shuffle=False):
    """Batches over one split of the dataset."""
    return DataLoader(Subset(dataset, indices), batch_size=BATCH, shuffle=shuffle, num_workers=worker_count())


def data_record(dataset):
    """Patients and settings that determine the splits and masks, stored in every checkpoint."""
    return {"subjects": list(dataset.subjects), "fractions": SPLITS, "seed": SEED,
            "acceleration": dataset.acceleration, "center_fraction": dataset.center_fraction}


def matching_state(path, dataset, device):
    """Checkpoint contents, refused when the data or settings differ from those used in training."""
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("data") != data_record(dataset):
        raise ValueError(f"{path.name} was trained on other data or settings")
    return state


def trained_model(dataset, device):
    """Best reconstructor in evaluation mode and the monitor loss that identifies it."""
    state = matching_state(CHECKPOINT, dataset, device)
    model = Reconstructor().to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state["best_val"]


def fitted_gate(monitor_loss):
    """Saved tolerances and thresholds, refused when they were fitted to another checkpoint."""
    gate = json.loads(GATE_PATH.read_text())
    if gate["monitor_loss"] != monitor_loss:
        raise ValueError("gate.json was fitted to another checkpoint; run calibrate.py again")
    return gate
