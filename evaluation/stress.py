"""Response of the fitted gate to harder scans of the eval patients, outside its guarantee."""
import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data")]

from data_processing import M4RawSlices, active_device, edge_power, scan_groups, SPLITS, SEED
from gate import accepted_slices, gate_verdicts, realized_risk
from metrics import slice_table
from pipeline import ART_DIR, DATA_DIR, PALETTE, fitted_gate, split_batches, trained_model

CONDITIONS = {"4x": (4, 1.0), "6x": (6, 1.0), "8x": (8, 1.0), "4x, 1.5x noise": (4, 1.5), "4x, 2x noise": (4, 2.0)}


def noisy_batches(batches, factor, seed):
    """Batches whose measured input noise is raised by a factor in every coil."""
    generator = torch.Generator().manual_seed(seed)
    for batch in batches:
        kspace, mask = batch["masked_kspace"], batch["mask"][:, None, None, :]
        power = edge_power(kspace, batch["mask"])[..., None, None]
        noise = torch.randn(kspace.shape, dtype=kspace.dtype, generator=generator)
        yield batch | {"masked_kspace": kspace + noise * mask * torch.sqrt(power * (factor ** 2 - 1))}


def gate_response(table, tolerances):
    """Error, certified share and risk, and share of slices above tolerance flagged by the gate and by the residual."""
    rows = []
    for name, part in table.groupby("contrast"):
        above = part["error"] > tolerances[name]
        rows.append((name, tolerances[name], part["error"].mean(), part["certified"].mean(), realized_risk(part),
                     above.sum(), *(1 - part.loc[above, ["certified", "residual_passes"]].mean())))
    return pd.DataFrame(rows, columns=["contrast", "tolerance", "error", "certified", "risk",
                                       "above", "caught", "caught_by_residual"])


def stress_responses(model, dataset, indices, gate, device):
    """Print and return the gate response under every condition."""
    parts = []
    for condition, (acceleration, factor) in CONDITIONS.items():
        harder = copy.copy(dataset)
        harder.acceleration = acceleration
        table = slice_table(model, noisy_batches(split_batches(harder, indices), factor, SEED), device)
        table["residual_passes"] = accepted_slices(table.assign(score=table["residual"]), gate["thresholds"])
        part = gate_response(gate_verdicts(table, gate), gate["tolerances"]).assign(condition=condition)
        parts.append(part)
        for row in part.itertuples():
            print(f"{condition:15s} {row.contrast:5s} error {row.error:.3f} | certified {row.certified:6.1%} | "
                  f"risk {row.risk:.3f} (tolerance {row.tolerance:.3f}) | "
                  f"above tolerance {row.above:3d}, flagged {row.caught:.0%} "
                  f"(residual only {row.caught_by_residual:.0%})")
    return pd.concat(parts, ignore_index=True)


def stress_figure(table, path):
    """Save mean error with dashed tolerances, and certified share, across conditions."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for axis, column in zip(axes, ("error", "certified")):
        bars = table.pivot(index="condition", columns="contrast", values=column).loc[table["condition"].unique()]
        bars.plot.bar(ax=axis, color=PALETTE, rot=0, fontsize=8)
        axis.set_xlabel("input condition")
        axis.legend(fontsize=8)
    for name, tolerance in table.groupby("contrast")["tolerance"].first().items():
        axes[0].axhline(tolerance, color=PALETTE[name], linewidth=0.9, linestyle="--")
    axes[0].set(ylabel="mean 1 - SSIM", title="Error of all slices (tolerances dashed)")
    axes[1].set(ylabel="certified share", title="Slices certified by the unchanged gate")
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    device = active_device()
    dataset = M4RawSlices(DATA_DIR)
    indices = scan_groups(dataset, SPLITS, SEED)["eval"]
    model, monitor_loss = trained_model(dataset, device)
    responses = stress_responses(model, dataset, indices, fitted_gate(monitor_loss), device)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    responses.to_csv(ART_DIR / "gate_stress.csv", index=False, float_format="%.6f")
    stress_figure(responses, ART_DIR / "gate_stress.png")
