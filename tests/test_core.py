"""Unit tests for the core estimation code (run with `pytest -q`, ~1 minute)."""
import numpy as np
import pandas as pd
import pytest

from difeng.data import compress
from difeng.dif import holm
from difeng.lasso import lasso_path
from difeng.model import (dependence_matrix, dif_effect_size, fit_model, fit_per_group, implied_pattern_probs,
                          link)
from difeng.simulate import default_truth, simulate_views

SIGNALS = ["click", "long_view", "like", "follow", "comment", "forward", "hate", "profile"]
WATCH = ["click", "long_view"]


@pytest.fixture(scope="module")
def sim_data():
    truth = default_truth(SIGNALS, dependence_matrix(SIGNALS, WATCH), {"like": (0.0, 0.8)})
    views = simulate_views(truth, 4000, 25, 0.0, np.random.default_rng(0), SIGNALS)
    return truth, compress(views, SIGNALS, "group", ["0", "1"])


def test_compress_preserves_counts():
    df = pd.DataFrame({"user_id": [1, 1, 2, 3], "g": ["a", "a", "b", "a"],
                       "x": [1, 1, 0, 0], "y": [0, 0, 1, 0]})
    pdat = compress(df, ["x", "y"], "g", ["a", "b"])
    assert pdat.n_views == 4
    assert len(pdat.counts) == 3
    assert pdat.user_pattern.sum() == 4


def test_dependence_matrix_structure():
    D = dependence_matrix(SIGNALS, WATCH)
    assert D[1, 0] == 1 and D[0].sum() == 0          # long_view <- click; click has no parents
    assert (D[2:, :2] == 1).all() and D[2:, 2:].sum() == 0


def test_implied_probs_sum_to_one(sim_data):
    truth, _ = sim_data
    assert implied_pattern_probs(truth, 1).sum() == pytest.approx(1.0, abs=1e-8)


def test_recovery_and_linking(sim_data):
    truth, pdat = sim_data
    per_group = fit_per_group(pdat, SIGNALS, WATCH)
    # Watch-signal slopes are weakly identified in the dependence model (they trade off
    # against the c terms), so link through a non-watch, DIF-free anchor.
    res = link(per_group, SIGNALS.index("comment"))
    assert res.mu[1] == pytest.approx(0.3, abs=0.12)
    assert res.sigma[1] == pytest.approx(1.2, abs=0.2)
    k = SIGNALS.index("like")
    assert res.b[1, k] - res.b[0, k] == pytest.approx(0.8, abs=0.35)


def test_single_anchor_joint_model_equals_per_group(sim_data):
    """The joint model with only the anchor constrained has the per-group likelihood."""
    _, pdat = sim_data
    per_group = fit_per_group(pdat, SIGNALS, WATCH)
    start = link(per_group, 0)
    joint = fit_model(pdat, SIGNALS, WATCH, invariant_ab=("click",), warm=start)
    assert joint.loglik == pytest.approx(sum(r.loglik for r in per_group), abs=0.5)


def test_effect_size_zero_without_dif(sim_data):
    truth, _ = sim_data
    assert dif_effect_size(truth, SIGNALS.index("follow"), 1, 0, [0, 1]) == pytest.approx(0.0, abs=1e-12)
    assert dif_effect_size(truth, SIGNALS.index("like"), 1, 0, [0, 1]) == pytest.approx(0.8, abs=1e-9)


def test_holm():
    adj = holm(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_lasso_selects_no_dif_at_lambda_max(sim_data):
    _, pdat = sim_data
    out = lasso_path(pdat, SIGNALS, WATCH, n_lambda=2, ratio=0.5)
    assert out["n_nonzero"][0] == 0
