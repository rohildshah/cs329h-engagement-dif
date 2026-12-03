"""Simulate engagement data from a known multi-group (dependence) 2PL.

Used to validate the estimation code, the cluster-bootstrap Wald test and the
lasso anchor selection on data where the true DIF is known. Views are nested
in users: each view's value is V = u_user + e_view, so the per-view marginal
is the model's N(mu_g, sigma_g^2) but views of the same user are correlated.
(Clustering that acts only through V turns out to inflate the variance of the
item-parameter estimates very little; see the paper's simulation section.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import FitResult, sigmoid


def simulate_views(truth: FitResult, n_users_per_group: int, views_per_user: int, user_share: float,
                   rng: np.random.Generator, signals: list) -> pd.DataFrame:
    """Draw a view table from ``truth``.

    ``user_share`` is the fraction of Var(V) within a group that is shared by
    all views of the same user (intra-user correlation of V).
    Signals are drawn in column order, so recursive dependence terms (c) can
    only point to earlier columns, as in the dependence model.
    """
    G, K = truth.a.shape
    frames = []
    uid0 = 0
    for g in range(G):
        n_users = n_users_per_group
        sd = truth.sigma[g]
        # Split Var(V) = sd^2 into a user-level part (shared by all of a user's
        # views) and a view-level part, so the per-view marginal stays N(mu, sd^2).
        u = rng.normal(0.0, np.sqrt(user_share) * sd, n_users)
        uid = np.repeat(np.arange(n_users), views_per_user)
        V = truth.mu[g] + u[uid] + rng.normal(0.0, np.sqrt(1 - user_share) * sd, len(uid))
        Y = np.zeros((len(uid), K), dtype=np.int8)
        # Draw signals in order; Y @ c only sees columns already drawn because c
        # is non-zero only for earlier (parent) columns.
        for k in range(K):
            eta = truth.a[g, k] * V + truth.b[g, k] + Y @ truth.c[g, k]
            Y[:, k] = rng.random(len(uid)) < sigmoid(eta)
        df = pd.DataFrame(Y, columns=signals)
        df["user_id"] = uid + uid0
        df["group"] = str(g)
        frames.append(df)
        uid0 += n_users
    return pd.concat(frames, ignore_index=True)


def default_truth(signals: list, D: np.ndarray, dif: dict | None = None, mu1=0.3, sigma1=1.2) -> FitResult:
    """A two-group truth with realistic-but-not-tiny base rates.

    ``dif`` maps signal name -> (delta_a, delta_b) applied to group 1.
    """
    K = len(signals)
    a0 = np.array([1.0, 1.2, 1.5, 1.5, 1.3, 1.3, -0.8, 1.0])[:K]
    b0 = np.array([-1.5, -6.0, -5.0, -6.5, -6.0, -6.0, -5.0, -5.0])[:K]
    c0 = np.zeros((K, K))
    c0[D.astype(bool)] = 1.0
    c0[1, 0] = 6.0  # long_view strongly presupposes click
    a = np.stack([a0, a0.copy()])
    b = np.stack([b0, b0.copy()])
    for s, (da, db) in (dif or {}).items():
        k = signals.index(s)
        a[1, k] += da
        b[1, k] += db
    c = np.stack([c0, c0.copy()])
    return FitResult(a, b, c, np.array([0.0, mu1]), np.array([1.0, sigma1]), np.nan, 0)
