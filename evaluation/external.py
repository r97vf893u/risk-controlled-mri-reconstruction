"""Final test of the fixed model and gate on new patients stored outside data/."""
import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data")]

from data_processing import M4RawSlices, active_device
from eval import quality_report, risk_report, scan_report
from gate import gate_verdicts
from metrics import slice_table
from pipeline import ART_DIR, DATA_DIR, fitted_gate, split_batches, trained_model
from stress import stress_responses


def matched_scans(external, reference):
    """External scans cut to the repetitions per contrast that the tolerances were fitted on."""
    if set(external.subjects) & set(reference.subjects):
        raise ValueError("external patients also appear in data/")
    counts = reference.scans.map(len).groupby("contrast").min()
    needed = counts.loc[external.scans.index.get_level_values("contrast")].to_numpy()
    if (external.scans.map(len) < needed).any():
        raise ValueError("an external scan has fewer repetitions than the training data")
    matched = copy.copy(external)
    matched.scans = pd.Series([paths[:count] for paths, count in zip(external.scans, needed)],
                              index=external.scans.index)
    return matched


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    device = active_device()
    external = M4RawSlices(parser.parse_args().folder)
    dataset = M4RawSlices(DATA_DIR)
    matched = matched_scans(external, dataset)
    model, monitor_loss = trained_model(dataset, device)
    gate = fitted_gate(monitor_loss)

    indices = range(len(external))
    for label, scans in (("target as in training", matched), ("target from all other repetitions", external)):
        table = gate_verdicts(slice_table(model, split_batches(scans, indices), device), gate)
        print(f"{label} | patients {table['subject'].nunique()} | slices {len(table)}")
        quality_report(table)
        risk_report(table, gate["tolerances"])
        scan_report(table)

    ART_DIR.mkdir(parents=True, exist_ok=True)
    responses = stress_responses(model, matched, indices, gate, device)
    responses.to_csv(ART_DIR / "external_stress.csv", index=False, float_format="%.6f")
