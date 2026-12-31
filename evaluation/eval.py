"""Held-out report of reconstruction quality and gate risk, with a panel of median slices."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data")]

from data_processing import M4RawSlices, active_device, scan_groups, SPLITS, SEED
from gate import gate_verdicts, realized_risk, risk_weights
from metrics import aurc, auroc, normalized_batch, patient_interval, ranking_gain, slice_table
from pipeline import ART_DIR, DATA_DIR, fitted_gate, split_batches, trained_model

MIN_GROUP = 10


def representatives(table):
    """Row of the slice nearest the median SSIM within each contrast."""
    median = table.groupby("contrast")["recon_ssim"].transform("median")
    return (table["recon_ssim"] - median).abs().groupby(table["contrast"]).idxmin()


def panel_images(model, dataset, indices, device):
    """Zero-filled, reconstructed, fully sampled, and target images for the chosen slices."""
    kspace, mask, scans, target = normalized_batch(default_collate([dataset[i] for i in indices]), device)
    with torch.inference_mode():
        image, _ = model(kspace, mask)
    return torch.stack([scans["base"], image, scans["full"], target], dim=1).cpu().numpy()


def recon_panel(images, chosen, path):
    """Save the panel of chosen slices with their scores and gate verdicts."""
    figure, axes = plt.subplots(len(chosen), 4, figsize=(10, 2.7 * len(chosen)), squeeze=False)
    for row, pictures, slice_row in zip(axes, images, chosen.itertuples()):
        verdict = "certified" if slice_row.certified else "flagged"
        tags = (f"SSIM {slice_row.base_ssim:.3f}",
                f"SSIM {slice_row.recon_ssim:.3f} | {slice_row.recon_psnr:.1f} dB | {verdict}",
                f"SSIM {slice_row.full_ssim:.3f}", "")
        for axis, picture, tag in zip(row, pictures, tags):
            axis.imshow(picture, cmap="gray", vmin=0.0, vmax=pictures[-1].max())
            axis.set(xticks=[], yticks=[], xlabel=tag)
        row[0].set_ylabel(slice_row.contrast, fontsize=12)
    for axis, title in zip(axes[0], ("zero-filled", "reconstructed", "fully sampled", "target")):
        axis.set_title(title, fontsize=11)
    figure.suptitle("Reconstruction and gate verdict (held-out eval)", y=1.0, fontsize=13)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def column_summary(table, column, digits):
    """Mean of one column over slices with its patient-level interval."""
    low, high = patient_interval(table[column], np.ones(len(table)), table["subject"])
    return f"{table[column].mean():.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def quality_report(table):
    """Print image quality of the reconstruction and the images that it is compared with."""
    for label, name in (("zero-filled", "base"), ("fully sampled", "full"),
                        ("smoothed scan", "smooth"), ("reconstructed", "recon")):
        print(f"{label:13s} PSNR {column_summary(table, f'{name}_psnr', 2)} dB | "
              f"SSIM {column_summary(table, f'{name}_ssim', 3)} | NMSE {column_summary(table, f'{name}_nmse', 4)}")


def risk_summary(table):
    """Certified share and realized risk with its patient-level interval."""
    low, high = patient_interval(table["error"], risk_weights(table), table["subject"])
    return f"certified {table['certified'].mean():6.1%} | risk {realized_risk(table):.3f} [{low:.3f}, {high:.3f}]"


def risk_report(table, tolerances):
    """Print gate risk and how well the residual ranks errors, with AUROC only for groups of MIN_GROUP or more."""
    for name, part in table.groupby("contrast"):
        residual, error = part["residual"], part["error"]
        above = error > tolerances[name]
        separation = auroc(residual, above) if min(above.sum(), (~above).sum()) >= MIN_GROUP else float("nan")
        print(f"{name:7s} tolerance {tolerances[name]:.3f} | {risk_summary(part)} | "
              f"over noise limit {np.isinf(part['score']).sum()} | above tolerance {above.sum()} "
              f"(full scan {(part['full_error'] > tolerances[name]).sum()}) | "
              f"AUROC {separation:.2f} | "
              f"AURC {aurc(residual, error):.3f} (ideal {aurc(error, error):.3f}, random {error.mean():.3f}, "
              f"gain {ranking_gain(residual, error):.0%})")
    print(f"overall {risk_summary(table)}")


def scan_report(table):
    """Print the error of the full scan on certified slices, raw and smoothed, and how far the risk lies from it."""
    for name, part in table.groupby("contrast"):
        cells = []
        for label, column in (("full scan", "full_error"), ("smoothed scan", "smooth_error")):
            scan = realized_risk(part, column)
            low, high = patient_interval(part["error"] - part[column], risk_weights(part), part["subject"])
            cells.append(f"{label} {scan:.3f}, difference {realized_risk(part) - scan:+.3f} [{low:+.3f}, {high:+.3f}]")
        print(f"{name:7s} {' | '.join(cells)}")


if __name__ == "__main__":
    device = active_device()
    dataset = M4RawSlices(DATA_DIR)
    model, monitor_loss = trained_model(dataset, device)
    gate = fitted_gate(monitor_loss)
    indices = scan_groups(dataset, SPLITS, SEED)["eval"]
    table = gate_verdicts(slice_table(model, split_batches(dataset, indices), device), gate)

    print(f"patients {table['subject'].nunique()} | 95% intervals in brackets")
    quality_report(table)
    risk_report(table, gate["tolerances"])
    scan_report(table)

    picks = representatives(table)
    images = panel_images(model, dataset, [indices[p] for p in picks], device)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    recon_panel(images, table.loc[picks], ART_DIR / "recon_panel.png")
