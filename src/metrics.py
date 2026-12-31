"""Scoring shared by training, calibration, and evaluation."""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data_processing import SEED, clear_cache, edge_power, zero_filled

RESAMPLES = 10_000
SMOOTHING = 0.8


def ssim(pred, target, window=7):
    """Per-sample structural similarity over full uniform windows, scaled to each slice's peak."""
    pred, target = pred.unsqueeze(1), target.unsqueeze(1)
    mu_p, mu_t = F.avg_pool2d(pred, window, 1), F.avg_pool2d(target, window, 1)
    var_p = (F.avg_pool2d(pred ** 2, window, 1) - mu_p ** 2).clamp_min(0.0)
    var_t = (F.avg_pool2d(target ** 2, window, 1) - mu_t ** 2).clamp_min(0.0)
    cov = F.avg_pool2d(pred * target, window, 1) - mu_p * mu_t
    data_range = target.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * mu_p * mu_t + c1) * (2 * cov + c2)
    denominator = (mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2)
    return (numerator / denominator).mean(dim=(1, 2, 3))


def psnr(pred, target):
    """Per-sample peak signal-to-noise ratio in decibels."""
    mse = ((pred - target) ** 2).mean(dim=(-2, -1))
    peak = target.amax(dim=(-2, -1)).clamp_min(1e-8)
    return 10 * torch.log10(peak ** 2 / (mse + 1e-12))


def nmse(pred, target):
    """Per-sample normalized mean squared error."""
    error = ((pred - target) ** 2).sum(dim=(-2, -1))
    energy = (target ** 2).sum(dim=(-2, -1)).clamp_min(1e-12)
    return error / energy


def smoothed(images, sigma):
    """Gaussian blur of width sigma in pixels, applied in the frequency domain."""
    rows, cols = (torch.exp(-2 * (math.pi * sigma * torch.fft.fftfreq(size, device=images.device)) ** 2)
                  for size in images.shape[-2:])
    return torch.fft.ifft2(torch.fft.fft2(images) * rows[:, None] * cols).real


def normalized_batch(batch, device):
    """Masked k-space, mask, zero-filled and fully sampled images, and target, scaled by each zero-filled peak."""
    kspace = batch["masked_kspace"].to(device)
    base = zero_filled(kspace)
    scale = base.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    return (kspace / scale.unsqueeze(1), batch["mask"].to(device),
            {"base": base / scale, "full": batch["full"].to(device) / scale}, batch["target"].to(device) / scale)


def slice_table(model, batches, device):
    """One row per slice with its residual, noise relative to the image peak, structural error, and image quality."""
    parts = []
    with torch.inference_mode():
        for batch in batches:
            kspace, mask, scans, target = normalized_batch(batch, device)
            image, residual = model(kspace, mask)
            pictures = {"recon": image, **scans, "smooth": smoothed(scans["full"], SMOOTHING)}
            scores = {"residual": residual, "noise": edge_power(kspace, mask).mean(dim=1).sqrt()}
            for name, picture in pictures.items():
                for metric in (psnr, ssim, nmse):
                    scores[f"{name}_{metric.__name__}"] = metric(picture, target)
            part = pd.DataFrame({name: values.cpu().double().numpy() for name, values in scores.items()})
            parts.append(part.assign(subject=batch["subject"], contrast=batch["contrast"]))
    clear_cache(device)
    table = pd.concat(parts, ignore_index=True)
    errors = ["error", "full_error", "smooth_error"]
    table[errors] = (1.0 - table[["recon_ssim", "full_ssim", "smooth_ssim"]]).clip(0.0, 1.0)
    if not np.isfinite(table[["residual", "noise", *errors]].to_numpy()).all():
        raise ValueError("non-finite residual, noise, or structural error")
    return table


def auroc(scores, labels):
    """Rank-based area under the ROC curve, with tied scores sharing their mean rank."""
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = labels.size - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    _, tie, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[tie]
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def aurc(scores, errors):
    """Area under the risk-coverage curve. Lower means the scores order errors better.

    A random order scores the mean error in expectation; sorting by the errors themselves is the minimum.
    """
    ranked = np.asarray(errors)[np.argsort(scores, kind="stable")]
    return float((np.cumsum(ranked) / np.arange(1, len(ranked) + 1)).mean())


def ranking_gain(scores, errors):
    """Share of the AURC improvement from a random to an ideal order that the scores achieve."""
    if len(np.unique(errors)) == 1:
        return float("nan")
    chance = np.mean(errors)
    return float((chance - aurc(scores, errors)) / (chance - aurc(errors, errors)))


def patient_interval(values, weights, subjects):
    """Percentile bootstrap 95% interval of a weighted mean, resampling whole patients."""
    values, weights = np.asarray(values), np.asarray(weights)
    if not weights.any():
        return float("nan"), float("nan")
    _, owner = np.unique(subjects, return_inverse=True)
    totals, mass = np.bincount(owner, weights=values * weights), np.bincount(owner, weights=weights)
    draws = np.random.default_rng(SEED).multinomial(len(mass), np.full(len(mass), 1 / len(mass)), RESAMPLES)
    draws = draws[draws @ mass > 0]
    low, high = np.quantile((draws @ totals) / (draws @ mass), (0.025, 0.975))
    return float(low), float(high)
