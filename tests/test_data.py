"""Transforms, masks, file parsing, and patient-level splits."""
import h5py
import numpy as np
import pytest
import torch

from data_processing import (SPLITS, M4RawSlices, acquired_lines, cartesian_mask, center_band,
                             edge_power, fft2c, ifft2c, scan_groups)


def write_scan(folder, study, token, patient, level=1.0):
    """Two-slice M4Raw-style file whose k-space is padded outside lines 4 to 27."""
    rng = np.random.default_rng(int(study))
    kspace = np.zeros((2, 4, 32, 32), dtype=np.complex64)
    kspace[..., 4:28] = level * (rng.normal(size=(2, 4, 32, 24)) + 1j)
    with h5py.File(folder / f"{study}_{token}.h5", "w") as handle:
        handle["kspace"] = kspace
        handle["reconstruction_rss"] = np.full((2, 32, 32), level, dtype=np.float32)
        handle.attrs["patient_id"] = patient


def test_fft_is_centered_and_invertible():
    image = torch.ones(1, 16, 16, dtype=torch.complex64)
    spectrum = fft2c(image)
    assert spectrum[0, 8, 8].real.item() == pytest.approx(16.0)
    assert spectrum.abs().sum().item() == pytest.approx(16.0, abs=1e-3)
    assert torch.allclose(ifft2c(spectrum), image, atol=1e-5)


@pytest.mark.parametrize("acceleration, expected", [(4, 195 / 4), (8, 195 / 8), (20, 20)])
def test_mask_samples_acquired_lines_at_rate(acceleration, expected):
    acquired = torch.zeros(256, dtype=torch.bool)
    acquired[30:225] = True
    rng = np.random.default_rng(0)
    masks = torch.stack([cartesian_mask(acquired, acceleration, 0.08, rng) for _ in range(500)])
    assert masks[:, ~acquired].sum() == 0
    assert masks[:, center_band(256, 0.08)].all()
    assert masks.sum(dim=1).mean().item() == pytest.approx(expected, abs=1.0)


def test_edge_power_per_coil_ignores_center_and_unsampled_lines():
    mask = torch.zeros(2, 12)
    mask[0, ::2] = mask[1, ::4] = 1.0
    kspace = torch.full((2, 2, 32, 12), 100.0, dtype=torch.complex64)
    for rows in (slice(0, 8), slice(24, 32)):
        kspace[:, 0, rows], kspace[:, 1, rows] = 1j, 5.0
    power = edge_power(kspace * mask[:, None, None, :], mask)
    assert power.tolist() == [pytest.approx([1.0, 25.0])] * 2


def test_acquired_lines_exclude_padding():
    kspace = torch.zeros(2, 4, 6, dtype=torch.complex64)
    kspace[1, 2, 3] = 1j
    assert acquired_lines(kspace).tolist() == [False, False, False, True, False, False]


def test_target_excludes_input_repetition(tmp_path):
    for rep, level in ((2, 5.0), (1, 1.0), (3, 6.0)):
        write_scan(tmp_path, "2022", f"T20{rep}", "a", level)
    dataset = M4RawSlices(tmp_path)
    item, again = dataset[1], dataset[1]
    with h5py.File(tmp_path / "2022_T201.h5") as handle:
        first = torch.from_numpy(handle["kspace"][1])
    assert len(dataset) == 2
    assert (item["contrast"], item["subject"]) == ("T2", "a")
    assert torch.equal(item["masked_kspace"], first * item["mask"])
    assert torch.equal(item["full"], torch.ones(32, 32))
    assert torch.allclose(item["target"], torch.full((32, 32), 5.5))
    assert torch.equal(item["mask"], again["mask"])


def test_mask_changes_with_epoch_only(tmp_path):
    for token in ("T101", "T102"):
        write_scan(tmp_path, "2022", token, "a")
    dataset = M4RawSlices(tmp_path, acceleration=2)
    masks = []
    for dataset.epoch in (0, 1, 2, 3, 0):
        masks.append(dataset[0]["mask"])
    assert torch.equal(masks[0], masks[4])
    assert len(torch.stack(masks[:4]).unique(dim=0)) > 1


def test_other_contrasts_are_skipped(tmp_path):
    for token in ("T101", "T102", "GRE01"):
        write_scan(tmp_path, "2022", token, "a")
    assert len(M4RawSlices(tmp_path)) == 2


def test_empty_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        M4RawSlices(tmp_path)


def test_single_repetition_raises(tmp_path):
    write_scan(tmp_path, "2022", "T101", "a")
    with pytest.raises(ValueError):
        M4RawSlices(tmp_path)


@pytest.mark.parametrize("seed", range(5))
def test_repeat_patient_stays_in_one_group(tmp_path, seed):
    for study in range(12):
        for token in ("T101", "T102", "FLAIR01", "FLAIR02"):
            write_scan(tmp_path, str(study), token, f"p{study // 2}")
    dataset = M4RawSlices(tmp_path)
    groups = scan_groups(dataset, SPLITS, seed)
    patients = [{dataset.subjects[dataset.items[i][0]] for i in items} for items in groups.values()]
    assert sorted(i for items in groups.values() for i in items) == list(range(len(dataset)))
    assert sum(map(len, patients)) == len(set.union(*patients)) == 6
