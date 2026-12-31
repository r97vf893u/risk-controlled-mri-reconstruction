"""Risk control with patients as the sampling unit."""
import numpy as np
import pandas as pd
import pytest

from gate import (accepted_slices, candidate_thresholds, contrast_thresholds, gate_scores, gate_verdicts,
                  noise_limits, realized_risk, risk_controlled_threshold, risk_p_value, scan_tolerances, subject_losses)

CANDIDATES = (0.5, 0.75, 1.0)


def cohort(errors, slices=18, seed=0):
    """Uniform scores with one error level per patient."""
    scores = np.random.default_rng(seed).random(len(errors) * slices)
    return scores, np.repeat(errors, slices), np.repeat(np.arange(len(errors)), slices)


def reference_p_value(losses, epsilon, delta):
    """Direct patient-by-patient betting p-value."""
    wealth, best, variance, seen, spread = 1.0, 1.0, 0.25, 0.5, 0.25
    for i, loss in enumerate(losses, start=1):
        bet = min((2 * np.log(1 / delta) / (len(losses) * variance)) ** 0.5, 1 / (1 - epsilon))
        wealth *= 1 + bet * (epsilon - loss)
        best = max(best, wealth)
        seen += loss
        spread += (loss - seen / (i + 1)) ** 2
        variance = spread / (i + 1)
    return 1 / best


def test_subject_losses_weight_patients_equally():
    losses = subject_losses(np.array([0.1, 0.9, 0.1]), np.array([0.5, 1.0, 0.0]),
                            np.array(["a", "a", "b"]), threshold=0.5, epsilon=0.2)
    assert losses == pytest.approx([0.35, 0.0])


@pytest.mark.parametrize("losses, expected", [([0.0], 0.8), ([1.0], 1.0)])
def test_p_value_known_values(losses, expected):
    assert risk_p_value(np.array(losses), epsilon=0.2, delta=0.1) == pytest.approx(expected)


def test_p_value_matches_reference():
    losses = np.random.default_rng(0).beta(1.0, 9.0, 47)
    assert risk_p_value(losses, 0.2, 0.03) == pytest.approx(reference_p_value(losses, 0.2, 0.03))


def test_low_risk_certifies_largest_candidate():
    assert risk_controlled_threshold(*cohort(np.full(47, 0.1)), CANDIDATES, 0.2, 0.1) == 1.0


@pytest.mark.parametrize("candidates, expected", [((1.0,), 1.0), (CANDIDATES, -np.inf)])
def test_extra_candidates_raise_the_bar(candidates, expected):
    """A risk of 0.15 passes one test at alpha but not three corrected tests."""
    assert risk_controlled_threshold(*cohort(np.full(47, 0.15)), candidates, 0.2, 0.1) == expected


def test_selects_partial_acceptance():
    scores, _, subjects = cohort(np.zeros(100))
    errors = np.where(scores > 0.5, 0.9, 0.0)
    assert risk_controlled_threshold(scores, errors, subjects, CANDIDATES, 0.2, 0.1) == 0.5


def test_infinite_scores_are_rejected_during_fitting():
    """Slices over the noise limit fail every threshold, and their errors do not block certification."""
    scores, _, subjects = cohort(np.zeros(100))
    errors = np.where(scores > 0.5, 0.9, 0.0)
    scores = np.where(scores > 0.5, np.inf, scores)
    assert risk_controlled_threshold(scores, errors, subjects, CANDIDATES, 0.2, 0.1) == 1.0


@pytest.mark.parametrize("patients, error", [(47, 0.25), (3, 0.0)])
def test_escalates_without_evidence(patients, error):
    scores, errors, subjects = cohort(np.full(patients, error))
    assert risk_controlled_threshold(scores, errors, subjects, CANDIDATES, 0.2, 0.1) == -np.inf


@pytest.mark.parametrize("means", [np.full(46, 0.2), np.repeat([0.05, 0.35], 23)], ids=["stable", "drift"])
def test_false_certification_rate(means):
    """Correlated slices at a true risk of epsilon certify in at most alpha of the trials."""
    rng = np.random.default_rng(0)
    certified = [np.isfinite(risk_controlled_threshold(
        *cohort(rng.beta(2.5 * means, 2.5 * (1 - means)), seed=trial), CANDIDATES, 0.2, 0.1)) for trial in range(400)]
    assert np.mean(certified) <= 0.1


@pytest.mark.parametrize("scores, errors, epsilon, alpha", [
    ([np.nan], [0.1], 0.2, 0.1), ([0.1], [np.nan], 0.2, 0.1), ([0.1], [1.5], 0.2, 0.1),
    ([0.1], [0.1], 1.0, 0.1), ([0.1], [0.1], 0.2, 0.0),
])
def test_invalid_input_raises(scores, errors, epsilon, alpha):
    with pytest.raises(ValueError):
        risk_controlled_threshold(scores, errors, ["a"], CANDIDATES, epsilon, alpha)


def test_contrasts_are_calibrated_separately():
    parts = []
    for name, scale in (("T1", 1.0), ("T2", 2.0)):
        scores, errors, subjects = cohort(np.full(47, 0.3))
        parts.append(pd.DataFrame({"residual": scale * scores, "error": errors,
                                   "subject": subjects, "contrast": name}))
    table = pd.concat(parts, ignore_index=True)
    table["score"] = table["residual"]
    candidates = candidate_thresholds(table, (0.5, 1.0))
    thresholds = contrast_thresholds(table, candidates, {"T1": 0.5, "T2": 0.2}, 0.1)
    assert candidates["T2"] == pytest.approx(2 * candidates["T1"])
    assert thresholds == {"T1": pytest.approx(candidates["T1"][-1]), "T2": -np.inf}


def test_tolerances_weight_patients_equally():
    table = pd.DataFrame({"contrast": ["T1"] * 3 + ["T2"], "subject": ["a", "a", "b", "a"],
                          "full_error": [0.1, 0.3, 0.6, 0.5]})
    assert scan_tolerances(table) == pytest.approx({"T1": 0.4, "T2": 0.5})


def test_noise_over_limit_overrides_residual():
    monitor = pd.DataFrame({"contrast": ["T1", "T1", "T2"], "noise": [0.1, 0.2, 0.5]})
    table = pd.DataFrame({"contrast": ["T1", "T1", "T2", "FLAIR"], "noise": [0.2, 0.3, 0.3, 0.0],
                          "residual": [0.4, 0.1, 0.2, 0.0]})
    assert gate_scores(table, noise_limits(monitor)).tolist() == [0.4, np.inf, 0.2, np.inf]


def test_accept_mask():
    table = pd.DataFrame({"score": [0.4, 0.5, 0.1, 0.0], "contrast": ["T1", "T1", "T2", "FLAIR"]})
    assert accepted_slices(table, {"T1": 0.4, "T2": -np.inf}).tolist() == [True, False, False, False]
    assert not accepted_slices(table, {}).any()


def test_verdict_needs_low_noise_and_low_residual():
    table = pd.DataFrame({"contrast": "T1", "noise": [0.1, 0.3, 0.1], "residual": [0.4, 0.4, 0.6]})
    verdicts = gate_verdicts(table, {"noise_limits": {"T1": 0.2}, "thresholds": {"T1": 0.5}})
    assert verdicts["certified"].tolist() == [True, False, False]


@pytest.mark.parametrize("certified, expected", [
    ([True, True, True], 0.25), ([True, False, True], 0.3), ([False] * 3, float("nan")),
])
def test_realized_risk_weights_patients_equally(certified, expected):
    table = pd.DataFrame({"subject": ["a", "a", "b"], "error": [0.1, 0.1, 0.4], "certified": certified})
    assert realized_risk(table) == pytest.approx(expected, nan_ok=True)
