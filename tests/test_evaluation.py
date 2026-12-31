"""Reports, frontier, resampling, panel selection, and gate stress on synthetic data."""
import numpy as np
import pandas as pd
import pytest
import torch

from data_processing import M4RawSlices
from eval import quality_report, representatives, risk_report, scan_report
from external import matched_scans
from stress import gate_response, noisy_batches
from sweep import frontier, resampled_risk
from test_data import write_scan

CANDIDATES = {"T1": [1.0], "FLAIR": [1.0]}
PATIENT_ERRORS = np.linspace(0.05, 0.15, 60)


def slices(easy, hard):
    """Eighteen slices for each of sixty patients, with one error level per patient."""
    rng = np.random.default_rng(0)
    parts = [pd.DataFrame({"score": rng.random(1080), "error": np.repeat(np.broadcast_to(error, 60), 18),
                           "subject": np.repeat(np.arange(60), 18), "contrast": name})
             for name, error in (("T1", easy), ("FLAIR", hard))]
    return pd.concat(parts, ignore_index=True)


def test_frontier_fits_calibration_and_scores_held():
    rows = frontier(slices(0.1, 0.4), slices(0.12, 0.3), CANDIDATES, [0.2, 0.6], 0.1)
    rows = rows.set_index(["epsilon", "contrast"])
    assert rows.loc[(0.2, "T1")].tolist() == pytest.approx([1.0, 0.12])
    assert rows.loc[(0.2, "FLAIR")].tolist() == pytest.approx([0.0, np.nan], nan_ok=True)
    assert rows.loc[(0.2, "overall")].tolist() == pytest.approx([0.5, 0.12])
    assert rows.loc[(0.6, "overall")].tolist() == pytest.approx([1.0, 0.21])


def test_resampled_risk_scores_only_held_patients():
    """With one patient held out, each risk is the error of that patient."""
    tolerances = dict.fromkeys(CANDIDATES, 0.2)
    risks = resampled_risk(slices(PATIENT_ERRORS, 0.4), CANDIDATES, 59 / 60, tolerances, 0.1, trials=5, seed=0)
    assert np.isclose(risks["T1"].to_numpy()[:, None], PATIENT_ERRORS).any(axis=1).all()
    assert risks["FLAIR"].isna().all()


def test_quality_report_separates_images(capsys):
    table = pd.DataFrame({"subject": ["a", "b"], "base_psnr": 20.0, "base_ssim": 0.5, "base_nmse": 0.1,
                          "full_psnr": 25.0, "full_ssim": 0.6, "full_nmse": 0.05,
                          "smooth_psnr": 28.0, "smooth_ssim": 0.7, "smooth_nmse": 0.02,
                          "recon_psnr": 30.0, "recon_ssim": 0.75, "recon_nmse": 0.01})
    quality_report(table)
    base, full, smooth, recon = capsys.readouterr().out.splitlines()
    assert base.endswith("20.00 [20.00, 20.00] dB | SSIM 0.500 [0.500, 0.500] | NMSE 0.1000 [0.1000, 0.1000]")
    assert full.endswith("25.00 [25.00, 25.00] dB | SSIM 0.600 [0.600, 0.600] | NMSE 0.0500 [0.0500, 0.0500]")
    assert smooth.endswith("28.00 [28.00, 28.00] dB | SSIM 0.700 [0.700, 0.700] | NMSE 0.0200 [0.0200, 0.0200]")
    assert recon.endswith("30.00 [30.00, 30.00] dB | SSIM 0.750 [0.750, 0.750] | NMSE 0.0100 [0.0100, 0.0100]")


def test_risk_report_pairs_scores_with_references(capsys):
    table = pd.DataFrame({"contrast": ["FLAIR"] * 2 + ["T1"] * 2, "subject": ["a", "b"] * 2,
                          "residual": [0.1, 0.2, 0.2, 0.1], "error": [0.3, 0.3, 0.1, 0.4],
                          "score": [np.inf, np.inf, 0.2, np.inf], "full_error": [0.1, 0.3, 0.4, 0.4],
                          "certified": [False, False, True, False]})
    risk_report(table, {"FLAIR": 0.2, "T1": 0.35})
    flair, t1, overall = capsys.readouterr().out.splitlines()
    assert ("certified   0.0% | risk nan [nan, nan] | over noise limit 2 | "
            "above tolerance 2 (full scan 1) | AUROC nan") in flair
    assert ("certified  50.0% | risk 0.100 [0.100, 0.100] | over noise limit 1 | "
            "above tolerance 1 (full scan 2) | AUROC nan") in t1
    assert t1.endswith("AURC 0.325 (ideal 0.175, random 0.250, gain -100%)")
    assert "certified  25.0% | risk 0.100" in overall


@pytest.mark.parametrize("failures, expected", [(10, "AUROC 1.00"), (9, "AUROC nan")])
def test_auroc_needs_enough_failures(capsys, failures, expected):
    table = pd.DataFrame({"contrast": "T1", "subject": "a", "residual": np.arange(30), "score": np.arange(30),
                          "certified": True, "full_error": 0.1,
                          "error": np.where(np.arange(30) >= 30 - failures, 0.9, 0.1)})
    risk_report(table, {"T1": 0.5})
    assert expected in capsys.readouterr().out


def test_scan_report_compares_certified_slices(capsys):
    table = pd.DataFrame({"contrast": "T1", "subject": ["a", "a", "b"], "error": [0.1, 0.9, 0.3],
                          "full_error": [0.4, 0.0, 0.6], "smooth_error": [0.05, 0.0, 0.25],
                          "certified": [True, False, True]})
    scan_report(table)
    assert capsys.readouterr().out == ("T1      full scan 0.533, difference -0.300 [-0.300, -0.300] | "
                                       "smoothed scan 0.183, difference +0.050 [+0.050, +0.050]\n")


def test_representatives_are_nearest_median():
    table = pd.DataFrame({"contrast": ["T1", "T2", "T1", "T1", "T2"],
                          "recon_ssim": [0.1, 0.7, 0.8, 0.9, 0.7]})
    assert representatives(table).to_dict() == {"T1": 2, "T2": 1}


@pytest.mark.parametrize("factor", [1.0, 2.0])
def test_noise_rises_by_factor_on_sampled_lines(factor):
    """Coils with different noise and slices with different masks keep their own levels."""
    mask = torch.zeros(2, 128)
    mask[0, ::2] = mask[1, ::4] = 1.0
    levels = torch.tensor([1.0, 5.0])[None, :, None, None]
    generator = torch.Generator().manual_seed(1)
    kspace = levels * torch.randn(2, 2, 256, 128, dtype=torch.complex64, generator=generator) * mask[:, None, None, :]
    noisy = next(noisy_batches([{"masked_kspace": kspace, "mask": mask}], factor, seed=0))["masked_kspace"]
    ratio = noisy.abs().square().sum(dim=(-2, -1)).sqrt() / kspace.abs().square().sum(dim=(-2, -1)).sqrt()
    assert ratio.flatten().tolist() == pytest.approx([factor] * 4, rel=0.05)
    assert (noisy * (1 - mask[:, None, None, :])).abs().sum() == 0


def test_gate_response_counts_flagged_failures():
    table = pd.DataFrame({"contrast": ["T1"] * 4 + ["T2"], "subject": ["a", "a", "b", "b", "a"],
                          "error": [0.1, 0.5, 0.5, 0.5, 0.1], "certified": [True, False, False, True, True],
                          "residual_passes": [True, False, True, True, True]})
    rows = gate_response(table, {"T1": 0.3, "T2": 0.3}).set_index("contrast")
    assert rows.loc["T1"].tolist() == pytest.approx([0.3, 0.4, 0.5, 0.3, 3, 2 / 3, 1 / 3])
    assert rows.loc["T2"].tolist() == pytest.approx([0.3, 0.1, 1.0, 0.1, 0, np.nan, np.nan], nan_ok=True)


def scan_folder(folder, patient, repetitions):
    """Dataset of one study whose image level equals the repetition number."""
    folder.mkdir()
    for contrast, count in repetitions.items():
        for rep in range(1, count + 1):
            write_scan(folder, "2022", f"{contrast}0{rep}", patient, rep)
    return M4RawSlices(folder)


def test_external_scans_match_training_repetitions(tmp_path):
    reference = scan_folder(tmp_path / "data", "a", {"T1": 3, "FLAIR": 2})
    external = scan_folder(tmp_path / "new", "b", {"T1": 6, "FLAIR": 4})
    matched = matched_scans(external, reference)
    targets = {matched[i]["contrast"]: matched[i]["target"].mean().item() for i in (0, 2)}
    assert targets == pytest.approx({"FLAIR": 2.0, "T1": 2.5})
    assert [external[i]["target"].mean().item() for i in (0, 2)] == pytest.approx([3.0, 4.0])
    assert torch.equal(matched[2]["masked_kspace"], external[2]["masked_kspace"])


@pytest.mark.parametrize("patient, count", [("a", 3), ("b", 2)], ids=["known patient", "missing repetition"])
def test_unsuitable_external_scans_raise(tmp_path, patient, count):
    reference = scan_folder(tmp_path / "data", "a", {"T1": 3})
    with pytest.raises(ValueError):
        matched_scans(scan_folder(tmp_path / "new", patient, {"T1": count}), reference)
