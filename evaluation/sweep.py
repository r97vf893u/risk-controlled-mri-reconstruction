"""Certified share and realized risk across tolerances, and across patient-level resamples."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data")]

from data_processing import M4RawSlices, active_device, scan_groups, SPLITS, SEED
from gate import (accepted_slices, candidate_thresholds, contrast_thresholds, gate_scores, noise_limits,
                  realized_risk, scan_tolerances)
from metrics import slice_table
from pipeline import ALPHA, ART_DIR, DATA_DIR, LEVELS, PALETTE, split_batches, trained_model

EPSILONS = np.linspace(0.05, 0.60, 23)
TRIALS = 200


def frontier(calibrate, held, candidates, epsilons, alpha):
    """Certified share and realized risk on held slices at tolerances shared by all contrasts."""
    rows = []
    for epsilon in epsilons:
        shared = dict.fromkeys(candidates, epsilon)
        keep = accepted_slices(held, contrast_thresholds(calibrate, candidates, shared, alpha))
        scored = held.assign(certified=keep)
        for name, part in [*scored.groupby("contrast"), ("overall", scored)]:
            rows.append((epsilon, name, part["certified"].mean(), realized_risk(part)))
    return pd.DataFrame(rows, columns=["epsilon", "contrast", "certified", "risk"])


def resampled_risk(pool, candidates, fraction, tolerances, alpha, trials, seed):
    """Realized risk per contrast over random patient-level splits, NaN where nothing is certified."""
    rng = np.random.default_rng(seed)
    subjects = pool["subject"].unique()
    size = round(len(subjects) * fraction)
    risks = []
    for _ in range(trials):
        fitted = pool["subject"].isin(rng.choice(subjects, size, replace=False))
        held = pool[~fitted]
        keep = accepted_slices(held, contrast_thresholds(pool[fitted], candidates, tolerances, alpha))
        risks.append({name: realized_risk(part) for name, part in held.assign(certified=keep).groupby("contrast")})
    return pd.DataFrame(risks)


def frontier_figure(table, tolerances, path):
    """Save certified share and realized risk against tolerance, with each fully sampled scan marked."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, part in table.groupby("contrast", sort=False):
        style = {"color": PALETTE[name], "label": name, "marker": "o", "markersize": 3,
                 "linestyle": "--" if name == "overall" else "-"}
        axes[0].plot(part["epsilon"], part["certified"], **style)
        axes[1].plot(part["epsilon"], part["risk"], **style)
    limit = table["epsilon"].max()
    axes[1].plot([0, limit], [0, limit], color="gray", linewidth=1, label="risk = tolerance")
    axes[0].set(ylabel="certified share", title="Certified share vs tolerance", ylim=(-0.03, 1.03))
    axes[1].set(ylabel="realized risk on eval (mean 1 - SSIM)", title="Realized vs requested risk",
                xlim=(0, limit), ylim=(0, limit))
    for axis in axes:
        axis.set_xlabel("requested tolerance $\\epsilon$")
        for name, tolerance in tolerances.items():
            axis.axvline(tolerance, color=PALETTE[name], linewidth=0.9, linestyle=":")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def resampling_figure(risks, tolerances, path):
    """Save a histogram of realized risk per contrast with each tolerance marked."""
    figure, axis = plt.subplots(figsize=(5.5, 4))
    for name in risks.columns[risks.notna().any().to_numpy()]:
        axis.hist(risks[name].dropna(), bins=24, color=PALETTE[name], alpha=0.7, label=name)
        axis.axvline(tolerances[name], color=PALETTE[name], linewidth=1.2, linestyle="--")
    axis.set(xlabel="realized risk on held-out patients (mean 1 - SSIM)", ylabel="resamples",
             title="Certified-set risk under resampling (tolerances dashed)")
    axis.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    device = active_device()
    dataset = M4RawSlices(DATA_DIR)
    groups = scan_groups(dataset, SPLITS, SEED)
    model, _ = trained_model(dataset, device)
    monitor, calibrate, held = (slice_table(model, split_batches(dataset, groups[name]), device)
                                for name in ("monitor", "calibrate", "eval"))
    candidates, tolerances = candidate_thresholds(monitor, LEVELS), scan_tolerances(monitor)
    for table in (calibrate, held):
        table["score"] = gate_scores(table, noise_limits(monitor))

    ART_DIR.mkdir(parents=True, exist_ok=True)
    table = frontier(calibrate, held, candidates, EPSILONS, ALPHA)
    table.to_csv(ART_DIR / "risk_escalation_sweep.csv", index=False, float_format="%.6f")
    frontier_figure(table, tolerances, ART_DIR / "risk_escalation_frontier.png")
    for name, part in table.groupby("contrast", sort=False):
        lifts = part.loc[part["certified"] > 0.5, "epsilon"]
        print(f"{name:7s} certifies over half from tolerance {lifts.min():.3f} | "
              f"risk above tolerance at {(part['risk'] > part['epsilon']).sum()} of {len(part)}")

    fraction = SPLITS["calibrate"] / (SPLITS["calibrate"] + SPLITS["eval"])
    risks = resampled_risk(pd.concat([calibrate, held], ignore_index=True), candidates,
                           fraction, tolerances, ALPHA, TRIALS, SEED)
    resampling_figure(risks, tolerances, ART_DIR / "risk_guarantee_resampling.png")
    for name, values in risks.items():
        print(f"{name:7s} certified in {values.notna().sum()} of {TRIALS} resamples | "
              f"risk above tolerance in {(values > tolerances[name]).sum()}")
