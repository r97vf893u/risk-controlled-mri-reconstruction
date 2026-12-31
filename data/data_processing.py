"""M4Raw k-space transforms, undersampling, and pairs of input and target slices."""
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SEED = 0
ACCELERATION = 4
CENTER_FRACTION = 0.08
EDGE = 8
CONTRASTS = ("T1", "T2", "FLAIR")
SPLITS = {"train": 0.5, "monitor": 0.1, "calibrate": 0.3, "eval": 0.1}


def active_device():
    """Fastest available torch device, portable across machines."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def clear_cache(device):
    """Release cached allocator memory on the active accelerator."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def worker_count():
    """Worker processes that leave one core free, capped to limit prefetch memory."""
    return min(8, max((os.cpu_count() or 1) - 1, 0))


def fft2c(image):
    """Centered orthonormal 2D FFT over the last two axes."""
    axes = (-2, -1)
    shifted = torch.fft.ifftshift(image, dim=axes)
    spectrum = torch.fft.fft2(shifted, dim=axes, norm="ortho")
    return torch.fft.fftshift(spectrum, dim=axes)


def ifft2c(spectrum):
    """Centered orthonormal 2D inverse FFT over the last two axes."""
    axes = (-2, -1)
    shifted = torch.fft.ifftshift(spectrum, dim=axes)
    image = torch.fft.ifft2(shifted, dim=axes, norm="ortho")
    return torch.fft.fftshift(image, dim=axes)


def rss(coil_images):
    """Root-sum-of-squares coil combination over the coil axis."""
    return torch.sqrt((coil_images.abs() ** 2).sum(dim=-3).clamp_min(1e-12))


def zero_filled(masked_kspace):
    """Coil-combined magnitude image from the inverse transform of masked k-space."""
    return rss(ifft2c(masked_kspace))


def preflight():
    """Run the complex k-space paths on the active device and report pass or fail per operation."""
    device = active_device()
    image = torch.randn(1, 4, 64, 64, dtype=torch.complex64, device=device)
    fft_ok = torch.allclose(ifft2c(fft2c(image)), image, atol=1e-4)
    view_ok = torch.equal(torch.view_as_complex(torch.view_as_real(image).contiguous()), image)
    combine_ok = bool(torch.isfinite(rss(image)).all())
    clear_cache(device)
    return {"device": device.type, "fft_roundtrip": fft_ok,
            "view_complex": view_ok, "coil_combine": combine_ok}


def center_band(width, fraction):
    """Slice of the fully sampled central phase-encode lines."""
    lines = round(width * fraction)
    start = (width - lines) // 2
    return slice(start, start + lines)


def acquired_lines(kspace):
    """Boolean phase-encode lines holding signal, since M4Raw zero-pads k-space to the image width."""
    return kspace.abs().amax(dim=(-3, -2)) > 0


def edge_power(masked_kspace, mask):
    """Mean noise power per sample and coil, measured on sampled lines at the readout edges of k-space."""
    edges = torch.cat([masked_kspace[..., :EDGE, :], masked_kspace[..., -EDGE:, :]], dim=-2)
    return (edges.abs() ** 2).sum(dim=(-2, -1)) / (2 * EDGE * mask.sum(dim=-1, keepdim=True))


def cartesian_mask(acquired, acceleration, center_fraction, rng):
    """fastMRI-style 1D mask with a sampled center, drawn from the acquired lines only."""
    band = center_band(len(acquired), center_fraction)
    center = band.stop - band.start
    lines = int(acquired.sum())
    prob = np.clip((lines / acceleration - center) / max(lines - center, 1), 0.0, 1.0)
    mask = rng.random(len(acquired)) < prob
    mask[band] = True
    return (torch.from_numpy(mask) & acquired).float()


def scan_index(folder):
    """Table of M4Raw files parsed into study, contrast, and repetition."""
    rows = []
    for path in sorted(Path(folder).rglob("*.h5")):
        study, _, token = path.stem.partition("_")
        contrast = next((c for c in CONTRASTS if token.upper().startswith(c)), None)
        if contrast is None:
            continue
        rows.append((str(path), study, contrast, int(token[len(contrast):])))
    if not rows:
        raise FileNotFoundError(f"no M4Raw .h5 files under {folder}")
    return pd.DataFrame(rows, columns=["path", "study", "contrast", "rep"])


def kspace_slice(path, z):
    """Complex multi-coil k-space for one slice of one repetition file."""
    with h5py.File(path, "r") as handle:
        return torch.from_numpy(handle["kspace"][z]).to(torch.complex64)


def rss_slices(paths, z):
    """Per-repetition root-sum-of-squares slices stacked along a new axis."""
    images = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            images.append(torch.from_numpy(handle["reconstruction_rss"][z]).float())
    return torch.stack(images)


def scan_header(path):
    """Patient identifier and slice count of one file."""
    with h5py.File(path, "r") as handle:
        return handle.attrs["patient_id"], handle["kspace"].shape[0]


def scan_groups(dataset, fractions, seed):
    """Item indices per named fraction, keeping every patient wholly in one group."""
    subjects = np.unique(dataset.subjects)
    order = np.random.default_rng(seed).permutation(subjects)
    edges = np.cumsum([round(len(order) * f) for f in fractions.values()])[:-1]
    owner = {s: name for name, chunk in zip(fractions, np.split(order, edges)) for s in chunk}
    groups = {name: [] for name in fractions}
    for i, (scan, _) in enumerate(dataset.items):
        groups[owner[dataset.subjects[scan]]].append(i)
    return groups


class M4RawSlices(Dataset):
    """Slices pairing the first repetition, undersampled and full, with the mean of the others.

    Input and target share no measurement, which keeps their noise independent. Masks are fixed
    by the seed, epoch, and index; only training advances the epoch.
    """

    def __init__(self, folder, acceleration=ACCELERATION, center_fraction=CENTER_FRACTION, seed=SEED):
        index = scan_index(folder)
        self.scans = index.sort_values("rep").groupby(["study", "contrast"])["path"].apply(list)
        if self.scans.map(len).min() < 2:
            raise ValueError("every scan needs a repetition besides the input to form its target")
        self.acceleration = acceleration
        self.center_fraction = center_fraction
        self.seed = seed
        self.epoch = 0
        self.subjects, depths = zip(*(scan_header(paths[0]) for paths in self.scans))
        self.items = [(scan, z) for scan, depth in enumerate(depths) for z in range(depth)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        scan, z = self.items[idx]
        paths = self.scans.iloc[scan]
        kspace = kspace_slice(paths[0], z)
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        mask = cartesian_mask(acquired_lines(kspace), self.acceleration, self.center_fraction, rng)
        images = rss_slices(paths, z)
        return {
            "masked_kspace": kspace * mask,
            "mask": mask,
            "full": images[0],
            "target": images[1:].mean(dim=0),
            "subject": self.subjects[scan],
            "contrast": self.scans.index[scan][1],
        }


if __name__ == "__main__":
    report = preflight()
    print(f"device            {report['device']}")
    print(f"fft round-trip    {'ok' if report['fft_roundtrip'] else 'FAIL'}")
    print(f"real-complex view {'ok' if report['view_complex'] else 'FAIL'}")
    print(f"coil combine      {'ok' if report['coil_combine'] else 'FAIL'}")
