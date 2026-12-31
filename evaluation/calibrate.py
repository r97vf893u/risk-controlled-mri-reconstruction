"""Fit one noise limit and one risk-controlled threshold per contrast."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data")]

from data_processing import M4RawSlices, active_device, scan_groups, SPLITS, SEED
from gate import (accepted_slices, candidate_thresholds, contrast_thresholds, gate_scores, noise_limits,
                  scan_tolerances)
from metrics import slice_table
from pipeline import ALPHA, DATA_DIR, GATE_PATH, LEVELS, split_batches, trained_model

if __name__ == "__main__":
    device = active_device()
    dataset = M4RawSlices(DATA_DIR)
    groups = scan_groups(dataset, SPLITS, SEED)
    model, monitor_loss = trained_model(dataset, device)
    monitor, calibrate = (slice_table(model, split_batches(dataset, groups[name]), device)
                          for name in ("monitor", "calibrate"))

    tolerances, limits = scan_tolerances(monitor), noise_limits(monitor)
    calibrate["score"] = gate_scores(calibrate, limits)
    thresholds = contrast_thresholds(calibrate, candidate_thresholds(monitor, LEVELS), tolerances, ALPHA)
    calibrate["certified"] = accepted_slices(calibrate, thresholds)
    for name, part in calibrate.groupby("contrast"):
        print(f"{name:7s} patients {part['subject'].nunique():3d} | slices {len(part):4d} | "
              f"tolerance {tolerances[name]:.3f} | threshold {thresholds[name]:.4f} | "
              f"noise limit {limits[name]:.4f} | over limit {np.isinf(part['score']).sum():3d} | "
              f"certified {part['certified'].mean():6.1%}")
    print(f"overall certified {calibrate['certified'].mean():.1%}")

    fitted = {name: threshold for name, threshold in thresholds.items() if np.isfinite(threshold)}
    GATE_PATH.write_text(json.dumps(
        {"tolerances": tolerances, "noise_limits": limits, "thresholds": fitted,
         "alpha": ALPHA, "levels": LEVELS, "monitor_loss": monitor_loss}, indent=2) + "\n")
