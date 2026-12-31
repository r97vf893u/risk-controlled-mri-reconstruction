"""Image quality, ranking metrics, intervals, and the shared scoring pass."""
from itertools import permutations

import numpy as np
import pytest
import torch
from numpy.lib.stride_tricks import sliding_window_view

from data_processing import ifft2c, rss
from metrics import aurc, auroc, nmse, patient_interval, psnr, ranking_gain, slice_table, smoothed, ssim


def reference_ssim(pred, target, window=7):
    """Direct per-window structural similarity."""
    p, t = (sliding_window_view(x, (window, window)).reshape(-1, window ** 2) for x in (pred, target))
    c1, c2 = (0.01 * target.max()) ** 2, (0.03 * target.max()) ** 2
    mu_p, mu_t = p.mean(1), t.mean(1)
    cov = ((p - mu_p[:, None]) * (t - mu_t[:, None])).mean(1)
    return np.mean((2 * mu_p * mu_t + c1) * (2 * cov + c2)
                   / ((mu_p ** 2 + mu_t ** 2 + c1) * (p.var(1) + t.var(1) + c2)))


def halving_model(kspace, mask):
    """Stand-in model returning half the zero-filled image and the mean k-space magnitude."""
    return 0.5 * rss(ifft2c(kspace)), kspace.abs().mean(dim=(1, 2, 3))


def scored_batch(scale=1.0):
    """Two slices whose target is their own image and whose full scan is twice as bright."""
    generator = torch.Generator().manual_seed(0)
    kspace = scale * torch.randn(2, 4, 16, 16, dtype=torch.complex64, generator=generator)
    image = rss(ifft2c(kspace))
    return {"masked_kspace": kspace, "mask": torch.ones(2, 16), "full": 2 * image, "target": image,
            "subject": ["a", "b"], "contrast": ["T1", "T2"]}


def test_ssim_matches_reference():
    rng = np.random.default_rng(0)
    target = rng.random((2, 24, 24)) * np.array([1.0, 50.0])[:, None, None]
    pred = target + rng.normal(0, 0.2, target.shape)
    expected = [reference_ssim(p, t) for p, t in zip(pred, target)]
    assert ssim(torch.from_numpy(pred), torch.from_numpy(target)).tolist() == pytest.approx(expected)


def test_psnr_and_nmse_known_values():
    target = torch.ones(2, 8, 8, dtype=torch.float64)
    pred = target + torch.tensor([0.1, 0.01], dtype=torch.float64).view(2, 1, 1)
    assert psnr(pred, target).tolist() == pytest.approx([20.0, 40.0], abs=1e-4)
    assert nmse(pred, target).tolist() == pytest.approx([1e-2, 1e-4])


def test_smoothing_spreads_an_impulse_by_sigma():
    image = torch.zeros(1, 64, 64)
    image[0, 32, 32] = 1.0
    blurred = smoothed(image, 2.0)[0].double()
    offsets = torch.arange(64) - 32
    assert blurred.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert (blurred.sum(dim=0) * offsets ** 2).sum().item() == pytest.approx(4.0, abs=0.01)
    assert (blurred.sum(dim=1) * offsets ** 2).sum().item() == pytest.approx(4.0, abs=0.01)


def test_slice_table_separates_sources_and_ignores_scale():
    device = torch.device("cpu")
    table = slice_table(halving_model, [scored_batch(1e3)], device)
    unit = slice_table(halving_model, [scored_batch()], device)
    assert table["recon_nmse"].to_numpy() == pytest.approx(0.25, rel=1e-4)
    assert table["base_nmse"].to_numpy() == pytest.approx(0.0, abs=1e-6)
    assert table["full_nmse"].to_numpy() == pytest.approx(1.0, rel=1e-4)
    assert (table["smooth_nmse"] < table["full_nmse"]).all()
    assert table["smooth_error"].to_numpy() == pytest.approx(1 - unit["smooth_ssim"].to_numpy(), rel=1e-3)
    assert table["full_error"].to_numpy() == pytest.approx(1 - unit["full_ssim"].to_numpy(), rel=1e-3)
    assert table["error"].to_numpy() == pytest.approx(1 - unit["recon_ssim"].to_numpy(), rel=1e-3)
    assert table["residual"].to_numpy() == pytest.approx(unit["residual"].to_numpy(), rel=1e-4)
    assert table["subject"].tolist() == ["a", "b"]


def test_slice_noise_is_relative_to_peak():
    batch = scored_batch(1e3)
    level = batch["masked_kspace"].abs().square().mean(dim=(1, 2, 3)).sqrt()
    table = slice_table(halving_model, [batch], torch.device("cpu"))
    assert table["noise"].tolist() == pytest.approx((level / batch["target"].amax(dim=(-2, -1))).tolist(), rel=1e-4)


def test_slice_table_caps_error_at_one():
    """An inverted image has negative similarity, and the gate accepts errors up to 1 only."""
    def inverted(kspace, mask):
        image, residual = halving_model(kspace, mask)
        return 1 - 2 * image, residual

    table = slice_table(inverted, [scored_batch()], torch.device("cpu"))
    assert (table["recon_ssim"] < 0).all()
    assert (table["error"] == 1.0).all()


def test_slice_table_rejects_non_finite():
    def broken(kspace, mask):
        image, residual = halving_model(kspace, mask)
        return image, residual * float("nan")

    with pytest.raises(ValueError):
        slice_table(broken, [scored_batch()], torch.device("cpu"))


@pytest.mark.parametrize("scores, labels, expected", [
    ([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], 1.0),
    ([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1], 0.0),
    ([1, 1, 1, 1], [0, 1, 0, 1], 0.5),
    ([1, 2, 2, 3], [0, 0, 1, 1], 0.875),
    ([0.1, 0.5], [0, 0], float("nan")),
    ([0.1, 0.5], [1, 1], float("nan")),
])
def test_auroc(scores, labels, expected):
    assert auroc(scores, labels) == pytest.approx(expected, nan_ok=True)


def test_aurc_known_value():
    assert aurc([0.1, 0.5, 0.2, 0.9], [0.0, 0.5, 0.1, 0.9]) == pytest.approx(0.15625)


def test_aurc_reference_orderings():
    errors = [0.0, 0.1, 0.5, 0.9]
    areas = [aurc(order, errors) for order in permutations(range(4))]
    assert np.mean(areas) == pytest.approx(np.mean(errors))
    assert min(areas) == pytest.approx(aurc(errors, errors))


@pytest.mark.parametrize("scores, errors, expected", [
    ([1, 2], [0.0, 1.0], 1.0), ([2, 1], [0.0, 1.0], -1.0), ([1, 2], [0.3, 0.3], float("nan")),
])
def test_ranking_gain(scores, errors, expected):
    assert ranking_gain(scores, errors) == pytest.approx(expected, nan_ok=True)


@pytest.mark.parametrize("weights, expected", [
    ([1] * 100, (0.0, 1.0)), ([1] * 50 + [0] * 50, (0.0, 0.0)), ([0] * 100, (np.nan, np.nan)),
], ids=["whole patients", "one weighted patient", "no weight"])
def test_patient_interval_resamples_patients(weights, expected):
    interval = patient_interval([0.0] * 50 + [1.0] * 50, weights, ["a"] * 50 + ["b"] * 50)
    assert interval == pytest.approx(expected, nan_ok=True)


def test_patient_interval_matches_normal_limit():
    values = np.random.default_rng(0).normal(5.0, 1.0, 400)
    margin = 1.96 * values.std() / 20
    interval = patient_interval(values, np.ones(400), np.arange(400))
    assert interval == pytest.approx((values.mean() - margin, values.mean() + margin), abs=0.01)
