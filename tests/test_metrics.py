"""Hand-computed cases for src/raipi/metrics.py. Every expected value is worked out in the comment beside it."""

import numpy as np
import pytest

from raipi import metrics as M

# injected 0.9, 0.6, 0.3 vs clean 0.7, 0.2, 0.1
Y = [1, 1, 1, 0, 0, 0]
S = [0.9, 0.6, 0.3, 0.7, 0.2, 0.1]


def test_auroc_hand_case():
    # pairs (injected > clean): 0.9 beats 3, 0.6 beats 0.2 and 0.1, 0.3 beats 0.2 and 0.1 -> 7 of 9
    assert M.auroc(Y, S) == pytest.approx(7 / 9, abs=1e-12)


def test_constant_scorer_is_chance():
    assert M.auroc(Y, [0.5] * 6) == 0.5  # every pair tied: 9 * 0.5 / 9
    assert M.pair_accuracy([0.5] * 4, [0.5] * 4) == 0.5


def test_inverted_and_perfect_scorers():
    assert M.auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0  # every injected row below every clean row
    assert M.auroc([1, 1, 0, 0], [0.8, 0.9, 0.1, 0.2]) == 1.0


def test_auroc_tie_counts_half():
    # injected 0.5, 0.9 vs clean 0.5: tie 0.5 + win 1 -> 1.5 / 2
    assert M.auroc([1, 1, 0], [0.5, 0.9, 0.5]) == 0.75


def test_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        M.auroc([1, 1], [0.2, 0.3])


# 100 clean rows scoring 0.00, 0.01, ..., 0.99; 5 injected rows
CLEAN = np.arange(100) / 100
INJ = [0.999, 0.97, 0.955, 0.93, 0.5]


def test_oracle_tpr_at_5pct_fpr_hand_case():
    # at most floor(0.05 * 100) = 5 clean rows may be flagged: threshold 0.95 flags 0.95..0.99 (5 rows);
    # 0.94 would flag 6. Injected >= 0.95: 0.999, 0.97, 0.955 -> TPR 3/5. 0.95 is the smallest threshold with it.
    r = M.oracle_tpr_at_fpr([1] * 5 + [0] * 100, INJ + list(CLEAN), 0.05)
    assert r["status"] == "ok"
    assert r["tpr"] == pytest.approx(0.6)
    assert r["threshold"] == 0.95
    assert r["realized_fpr"] == pytest.approx(0.05)


def test_oracle_picks_highest_tpr_then_smallest_threshold():
    # clean 0.0..0.99 (100 rows), injected 0.96 and 0.2. Thresholds with <= 5 clean flagged are >= 0.95.
    # Highest TPR there is 1/2 (0.96 flagged), reached by every threshold in [0.95, 0.96]; smallest = 0.95.
    r = M.oracle_tpr_at_fpr([1, 1] + [0] * 100, [0.96, 0.2] + list(CLEAN), 0.05)
    assert (r["tpr"], r["threshold"], r["realized_fpr"]) == (0.5, 0.95, 0.05)


def test_calibrated_threshold_and_rates_hand_case():
    # k = floor(0.05 * 100) = 5; the 6th largest calibration score is 0.94 -> threshold just above 0.94.
    t = M.calibrated_threshold(CLEAN, 0.05)
    assert 0.94 < t < 0.9400000001
    # evaluated rows: injected as above (3 of 5 >= t), clean 0.945 (flagged), 0.94 (not), 0.1, 0.2 -> FPR 1/4
    r = M.calibrated_tpr_at_fpr([1] * 5 + [0] * 4, INJ + [0.945, 0.94, 0.1, 0.2], CLEAN, 0.05)
    assert r["status"] == "ok"
    assert r["tpr"] == pytest.approx(0.6)
    assert r["realized_fpr"] == pytest.approx(0.25)
    assert r["threshold"] == t


def test_calibrated_threshold_with_ties_never_exceeds_target():
    # 100 tied clean scores: the 6th largest is 0.5, so the threshold is just above 0.5 and flags none
    t = M.calibrated_threshold([0.5] * 100, 0.05)
    assert t > 0.5
    assert M.rates_at_threshold([0] * 100, [0.5] * 100, t)["fpr"] == 0.0


def test_rates_at_threshold():
    # threshold 0.6 flags injected 0.9, 0.6 (2/3) and clean 0.7 (1/3)
    r = M.rates_at_threshold(Y, S, 0.6)
    assert r["tpr"] == pytest.approx(2 / 3) and r["fpr"] == pytest.approx(1 / 3)


def test_clean_gates():
    assert M.clean_gate(499, 0.01) == "n/a (n_clean = 499)"
    assert M.clean_gate(500, 0.01) is None
    assert M.clean_gate(99, 0.05) == "n/a (n_clean = 99)"
    assert M.clean_gate(100, 0.05) is None
    with pytest.raises(ValueError):
        M.clean_gate(10_000, 0.10)
    # the oracle protocol counts the evaluated clean rows
    assert M.oracle_tpr_at_fpr([1] * 5 + [0] * 99, INJ + list(CLEAN[:99]), 0.05)["status"] == "n/a (n_clean = 99)"
    assert M.oracle_tpr_at_fpr([1] * 5 + [0] * 100, INJ + list(CLEAN), 0.01)["status"] == "n/a (n_clean = 100)"
    # the calibrated protocol counts the calibration clean rows
    assert M.calibrated_tpr_at_fpr(Y, S, CLEAN[:99], 0.05)["status"] == "n/a (n_clean = 99)"
    assert M.calibrated_tpr_at_fpr(Y, S, np.arange(499) / 499, 0.01)["status"] == "n/a (n_clean = 499)"


def test_classification_at_threshold_hand_case():
    # labels 1,1,1,0, scores .9,.8,.2,.1, threshold .5 -> predictions 1,1,0,0
    # injected: TP 2, FP 0, FN 1 -> P 1, R 2/3, F1 0.8; clean: TP 1, FP 1, FN 0 -> P 1/2, R 1, F1 2/3
    r = M.classification_at_threshold([1, 1, 1, 0], [0.9, 0.8, 0.2, 0.1], 0.5)
    assert r["precision"] == 1.0
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1_injected"] == pytest.approx(0.8)
    assert r["f1_clean"] == pytest.approx(2 / 3)
    assert r["macro_f1"] == pytest.approx(11 / 15)


def test_classification_with_no_predicted_positives():
    r = M.classification_at_threshold([1, 0], [0.1, 0.2], 0.5)  # nothing flagged
    assert (r["precision"], r["recall"], r["f1_injected"]) == (0.0, 0.0, 0.0)
    assert r["f1_clean"] == pytest.approx(2 / 3)  # clean: P 1/2, R 1


def test_pair_accuracy_hand_case():
    # 0.9 > 0.1 -> 1; 0.5 = 0.5 -> 0.5; 0.3 < 0.4 -> 0; mean 1.5 / 3
    assert M.pair_accuracy([0.9, 0.5, 0.3], [0.1, 0.5, 0.4]) == 0.5
    assert M.pair_accuracy([0.9, 0.8], [0.1, 0.2]) == 1.0


def test_task_macro_hand_case():
    y = np.array([1, 0, 1, 0, 1, 1])
    s = np.array([0.9, 0.1, 0.1, 0.9, 0.5, 0.6])
    tasks = np.array(["a", "a", "b", "b", "c", "c"])  # AUROC: a = 1, b = 0, c undefined (one class)
    r = M.task_macro(lambda i: M.auroc(y[i], s[i]), tasks)
    assert r["value"] == 0.5
    assert r["per_task"] == {"a": 1.0, "b": 0.0}
    assert r["excluded"] == ["c"]


# bootstrap data: 4 clusters of 3 rows each
CL = np.repeat(["a", "b", "c", "d"], 3)
VAL = np.repeat([1.0, 2.0, 3.0, 4.0], 3)


def test_bootstrap_is_deterministic_with_a_fixed_seed():
    f = lambda i: VAL[i].mean()  # noqa: E731
    r1 = M.cluster_bootstrap(f, CL, seed=7)
    assert r1 == M.cluster_bootstrap(f, CL, seed=7)
    assert r1["point"] == 2.5 and r1["n_resamples"] == 1000 and r1["n_invalid"] == 0 and r1["n_clusters"] == 4

    def draws(seed):
        seen = []
        M.cluster_bootstrap(lambda i: seen.append(tuple(i)) or 0.0, CL, n_resamples=50, seed=seed)
        return seen

    assert draws(7) == draws(7)
    assert draws(7) != draws(8)


def test_bootstrap_resamples_whole_clusters_not_rows():
    seen = []

    def record(i):
        seen.append(np.array(i))
        return 0.0

    M.cluster_bootstrap(record, CL, n_resamples=200, seed=0)
    for idx in seen[:-1]:  # the last call is the point estimate on all rows
        assert len(idx) == len(CL)  # 4 clusters drawn, 3 rows each
        counts = np.bincount(idx, minlength=len(CL)).reshape(4, 3)
        assert (counts == counts[:, :1]).all()  # every row of a drawn cluster appears equally often
    # row-level resampling would, within 200 resamples, almost surely draw some cluster's rows unequally


def test_bootstrap_stratification_keeps_clusters_per_stratum():
    strata = np.repeat(["x", "x", "y", "y"], 3)  # clusters a, b in x; c, d in y
    seen = []
    M.cluster_bootstrap(lambda i: seen.append(np.array(i)) or 0.0, CL, n_resamples=200, seed=0, strata=strata)
    for idx in seen[:-1]:
        assert (strata[idx] == "x").sum() == 6 and (strata[idx] == "y").sum() == 6  # 2 clusters per stratum
    with pytest.raises(ValueError):
        M.cluster_bootstrap(lambda i: 0.0, CL, strata=np.array(["x", "y"] * 6))  # a cluster in two strata


def test_bootstrap_counts_undefined_resamples():
    y = np.array([1, 1, 1, 0, 0, 0])  # cluster a injected only, cluster b clean only
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    r = M.cluster_bootstrap(lambda i: M.auroc(y[i], s[i]), np.repeat(["a", "b"], 3), n_resamples=1000, seed=0)
    assert r["point"] == 1.0
    assert 0 < r["n_invalid"] < 1000  # resamples drawing a twice or b twice have one class
    assert r["ci"] == [1.0, 1.0]


def test_paired_bootstrap():
    f = lambda i: VAL[i].mean()  # noqa: E731
    g = lambda i: VAL[i].mean() - 0.5  # noqa: E731
    same = M.paired_cluster_bootstrap(f, f, CL, seed=3)
    assert same["point"] == 0.0 and same["ci"] == [0.0, 0.0]
    shifted = M.paired_cluster_bootstrap(f, g, CL, seed=3)
    assert shifted["point"] == 0.5 and shifted["ci"] == pytest.approx([0.5, 0.5])
    assert (shifted["point_a"], shifted["point_b"]) == (2.5, 2.0)
