"""Risk-controlled gate. A noise limit and Learn-then-Test residual thresholds with patients as the sampling unit."""
import numpy as np

from data_processing import SEED


def subject_losses(scores, errors, subjects, threshold, epsilon):
    """Mean accepted excess error per patient, shifted into [0, 1].

    The expected loss is at most epsilon exactly when the accepted-set risk is at most epsilon.
    """
    _, owner = np.unique(subjects, return_inverse=True)
    excess = np.where(scores <= threshold, errors - epsilon, 0.0)
    return np.bincount(owner, weights=excess) / np.bincount(owner) + epsilon


def risk_p_value(losses, epsilon, delta):
    """Betting p-value (Waudby-Smith and Ramdas) against an expected loss of epsilon or more."""
    steps = np.arange(1, len(losses) + 1)
    means = (0.5 + np.cumsum(losses)) / (steps + 1)
    variances = (0.25 + np.cumsum((losses - means) ** 2)) / (steps + 1)
    prior = np.concatenate(([0.25], variances[:-1]))
    bets = np.minimum(np.sqrt(2 * np.log(1 / delta) / (len(losses) * prior)), 1 / (1 - epsilon))
    wealth = np.cumprod(1 + bets * (epsilon - losses))
    return float(1 / max(wealth.max(), 1.0))


def risk_controlled_threshold(scores, errors, subjects, candidates, epsilon, alpha):
    """Largest candidate certified at risk epsilon, Bonferroni-corrected, or -inf when none is.

    Validity rests on candidates fixed without the calibration data and on a random patient order.
    """
    scores, errors = np.asarray(scores), np.asarray(errors)
    if not (0 < epsilon < 1 and 0 < alpha < 1):
        raise ValueError("epsilon and alpha must lie strictly between 0 and 1")
    if np.isnan(scores).any() or not ((errors >= 0) & (errors <= 1)).all():
        raise ValueError("scores must not be NaN and errors must lie in [0, 1]")
    delta = alpha / len(candidates)
    order = np.random.default_rng(SEED).permutation(len(np.unique(subjects)))
    certified = [t for t in candidates
                 if risk_p_value(subject_losses(scores, errors, subjects, t, epsilon)[order], epsilon, delta) <= delta]
    return float(max(certified, default=-np.inf))


def candidate_thresholds(table, levels):
    """Residual quantiles per contrast, taken from a split separate from calibration."""
    return {name: np.quantile(part["residual"], levels) for name, part in table.groupby("contrast")}


def scan_tolerances(table):
    """Mean error of the fully sampled scan per contrast with patients weighted equally."""
    patients = table.groupby(["contrast", "subject"])["full_error"].mean()
    return patients.groupby("contrast").mean().to_dict()


def noise_limits(table):
    """Highest noise level per contrast, taken from a split separate from calibration."""
    return table.groupby("contrast")["noise"].max().to_dict()


def gate_scores(table, limits):
    """Residual of each slice, infinite when its noise exceeds the limit of its contrast or no limit exists."""
    return table["residual"].where(table["noise"] <= table["contrast"].map(limits).astype(float), np.inf)


def contrast_thresholds(table, candidates, tolerances, alpha):
    """One risk-controlled threshold per contrast at the tolerance of that contrast."""
    return {name: risk_controlled_threshold(part["score"], part["error"], part["subject"],
                                            candidates[name], tolerances[name], alpha)
            for name, part in table.groupby("contrast")}


def accepted_slices(table, thresholds):
    """Boolean accept mask under each contrast's threshold; contrasts without one are rejected."""
    limits = table["contrast"].map(thresholds).astype(float)
    return (table["score"] <= limits).to_numpy()


def gate_verdicts(table, gate):
    """Table with the score and verdict of every slice under a saved gate."""
    table = table.assign(score=gate_scores(table, gate["noise_limits"]))
    return table.assign(certified=accepted_slices(table, gate["thresholds"]))


def risk_weights(table):
    """Slice weights that keep certified slices only and count patients equally."""
    return (table["certified"] / table.groupby("subject")["error"].transform("size")).to_numpy()


def realized_risk(table, column="error"):
    """Weighted mean of an error column over certified slices; the default is the risk that the gate controls."""
    weights = risk_weights(table)
    return float(np.average(table[column], weights=weights)) if weights.any() else float("nan")
