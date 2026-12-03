"""DIF testing: anchor sweep, likelihood-ratio tests, cluster-bootstrap Wald tests,
effect sizes, Holm correction and the pre-specified classification rule."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from .data import PatternData
from .model import FitResult, dif_effect_size, fit_model, fit_per_group, link

VARIANTS = ("independent", "dependence")


def watch_for(variant: str, cfg: dict):
    """Watch-signal list for a model variant (None = locally independent 2PL)."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model variant {variant!r}; expected one of {VARIANTS}.")
    return cfg["watch_signals"] if variant == "dependence" else None


def pack_per_group(per_group: list) -> dict:
    """Stack per-group fits (each on its own N(0,1) scale) into arrays."""
    return {
        "alpha": np.stack([r.a[0] for r in per_group]),
        "beta": np.stack([r.b[0] for r in per_group]),
        "c": np.stack([r.c[0] for r in per_group]),
        "loglik": np.array([r.loglik for r in per_group]),
        "n_params": np.array([r.n_params for r in per_group]),
    }


def unpack_per_group(arrs: dict, idx=None) -> list:
    """Inverse of :func:`pack_per_group` (optionally for bootstrap replicate ``idx``)."""
    get = (lambda k: arrs[k]) if idx is None else (lambda k: arrs[k][idx])
    alpha, beta, c = get("alpha"), get("beta"), get("c")
    G = alpha.shape[0]
    out = []
    for g in range(G):
        out.append(FitResult(alpha[g][None], beta[g][None], c[g][None], np.zeros(1), np.ones(1),
                             float(get("loglik")[g]), int(get("n_params")[g])))
    return out


# ---------------------------------------------------------------------------
# Cluster bootstrap over users
# ---------------------------------------------------------------------------

def user_groups(pd_: PatternData) -> np.ndarray:
    """Group index of each user (row of ``user_pattern``)."""
    up = pd_.user_pattern.tocsr()
    # A user belongs to exactly one group, so the group of any one of their
    # patterns (here the first non-zero column of their row) is their group.
    first = up.indices[up.indptr[:-1]]
    return pd_.group[first]


def bootstrap_counts(pd_: PatternData, rng: np.random.Generator) -> np.ndarray:
    """Pattern counts for one cluster-bootstrap replicate, resampling users within each group."""
    ug = user_groups(pd_)
    weights = np.zeros(len(ug))
    # Resampling users with replacement = multinomial draw of how many times each
    # user appears. Doing it within each group keeps group sizes fixed. Views are
    # never resampled individually, so within-user dependence is preserved.
    for g in range(pd_.n_groups):
        members = np.flatnonzero(ug == g)
        weights[members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)))
    # (users x patterns) matrix of view counts, weighted by user multiplicity.
    return pd_.user_pattern.T @ weights


def _boot_worker(args):
    """Fit per-group models on a chunk of bootstrap replicates (runs in a subprocess)."""
    import torch
    torch.set_num_threads(1)
    pd_, signals, watch, seeds, warm, n_quad = args
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        pb = pd_.with_counts(bootstrap_counts(pd_, rng))
        out.append(pack_per_group(fit_per_group(pb, signals, watch, n_quad, warm=warm)))
    return out


def run_bootstrap(pd_: PatternData, signals: list, watch, n_boot: int, seed_seq: np.random.SeedSequence,
                  warm: list, n_quad=41, n_workers=None) -> dict:
    """Cluster bootstrap of the per-group fits. Returns stacked arrays with a leading replicate axis.

    Each replicate gets its own child seed from ``seed_seq`` so results are
    reproducible regardless of the number of worker processes.
    """
    seeds = [int(s.generate_state(1)[0]) for s in seed_seq.spawn(n_boot)]
    n_workers = n_workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    # Round-robin split of replicates across workers; `order` records which
    # replicate ends up at which position so the original order can be restored.
    chunks = [seeds[i::n_workers] for i in range(n_workers)]
    order = [i for c in range(n_workers) for i in range(n_boot)[c::n_workers]]
    jobs = [(pd_, signals, watch, ch, warm, n_quad) for ch in chunks if ch]
    with ProcessPoolExecutor(len(jobs)) as ex:
        results = [r for chunk in ex.map(_boot_worker, jobs) for r in chunk]
    results = [results[order.index(i)] for i in range(n_boot)]  # restore replicate order
    return {k: np.stack([r[k] for r in results]) for k in results[0]}


# ---------------------------------------------------------------------------
# Tests and effect sizes
# ---------------------------------------------------------------------------

def dif_vector(res: FitResult, k: int) -> np.ndarray:
    """Group differences (focal - reference) of all parameters of signal k, flattened."""
    # Parents of k = columns of c with any non-zero entry (empty for the standard 2PL).
    pa = np.flatnonzero(res.c[:, k].any(0)) if res.c.any() else np.array([], int)
    rows = [res.a[1:, k] - res.a[0, k], res.b[1:, k] - res.b[0, k]]
    rows += [res.c[1:, k, j] - res.c[0, k, j] for j in pa]
    return np.concatenate(rows)


def wald_test(est: np.ndarray, boot: np.ndarray) -> tuple:
    """Wald statistic with bootstrap covariance; returns (W, df, p)."""
    # Covariance of the DIF vector across bootstrap replicates (users resampled),
    # so it reflects clustering of views within users.
    cov = np.cov(boot, rowvar=False).reshape(len(est), len(est))
    # Pseudo-inverse guards against a near-singular covariance for rare signals.
    W = float(est @ np.linalg.pinv(cov) @ est)
    df = len(est)
    return W, df, float(stats.chi2.sf(W, df))


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    # The i-th smallest p-value is multiplied by (m - i); the running max keeps
    # the adjusted values monotone, as the step-down procedure requires.
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def classify(p_holm: float, es_max: float, rules: dict) -> str:
    """Pre-specified DIF classification (see config.yaml: decision_rules)."""
    if not np.isfinite(p_holm) or p_holm >= rules["alpha"]:
        return "none"
    if es_max >= rules["es_large"]:
        return "large"
    if es_max >= rules["es_moderate"]:
        return "moderate"
    return "negligible"


def anchor_sweep_table(point: dict, boot: dict, signals: list, watch_idx: list, group_labels: list,
                       rules: dict) -> pd.DataFrame:
    """One row per (anchor, signal, focal group) with DIF estimates, ES and the omnibus Wald test.

    ``point`` and ``boot`` are packed per-group fits (``boot`` has a leading
    replicate axis). Holm adjustment is applied later across all groupings.
    """
    rows = []
    per_group = unpack_per_group(point)
    B = boot["alpha"].shape[0]
    boot_groups = [unpack_per_group(boot, b) for b in range(B)]
    K, G = len(signals), len(group_labels)
    for A in range(K):
        # Linking is analytic, so every anchor reuses the same per-group fits.
        res = link(per_group, A)
        # A negative group SD means the anchor's slope changes sign between groups.
        ok = bool(np.all(res.sigma > 0))
        boot_links = [link(bg, A) for bg in boot_groups]
        for k in range(K):
            if k == A:
                continue
            est = dif_vector(res, k)
            bvec = np.stack([dif_vector(r, k) for r in boot_links])
            # Drop replicates where the anchor's slope flipped sign (linking undefined).
            good = np.array([np.all(r.sigma > 0) for r in boot_links])
            W, df, p = wald_test(est, bvec[good]) if ok and good.sum() > 10 else (np.nan, len(est), np.nan)
            es = [dif_effect_size(res, k, g, 0, watch_idx) for g in range(1, G)]
            es_boot = np.array([[dif_effect_size(r, k, g, 0, watch_idx) for g in range(1, G)]
                                for r, gd in zip(boot_links, good) if gd])
            for gi, g in enumerate(range(1, G)):
                rows.append({
                    "anchor": signals[A], "signal": signals[k], "focal": group_labels[g],
                    "reference": group_labels[0],
                    "delta_a": res.a[g, k] - res.a[0, k], "delta_b": res.b[g, k] - res.b[0, k],
                    "es": es[gi],
                    "es_lo": np.percentile(es_boot[:, gi], 2.5) if len(es_boot) else np.nan,
                    "es_hi": np.percentile(es_boot[:, gi], 97.5) if len(es_boot) else np.nan,
                    "mu_focal": res.mu[g], "sigma_focal": res.sigma[g],
                    "mu_lo": np.percentile([r.mu[g] for r in boot_links], 2.5),
                    "mu_hi": np.percentile([r.mu[g] for r in boot_links], 97.5),
                    "wald": W, "df": df, "p": p, "anchor_ok": ok,
                    "boot_used": int(good.sum()),
                })
    return pd.DataFrame(rows)


def finalize_classification(table: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Add Holm-adjusted p-values and the DIF class per (grouping, anchor, signal) test.

    ``table`` must contain a ``grouping`` column; the Holm family is every
    omnibus test in the table (one per grouping x anchor x signal).
    """
    keys = ["grouping", "anchor", "signal"]
    # The table has one row per focal group; the omnibus p is shared across those
    # rows, and the decision uses the largest ES over focal groups.
    tests = table.groupby(keys, sort=False).agg(p=("p", "first"), es_max=("es", "max")).reset_index()
    # Tests with an unusable anchor have p = NaN and are left out of the Holm family.
    finite = np.isfinite(tests["p"])
    tests["p_holm"] = np.nan
    tests.loc[finite, "p_holm"] = holm(tests.loc[finite, "p"].to_numpy())
    tests["dif_class"] = [classify(p, e, rules) for p, e in zip(tests["p_holm"], tests["es_max"])]
    return table.merge(tests[keys + ["p_holm", "es_max", "dif_class"]], on=keys)


def lr_tests(pd_: PatternData, per_group: list, signals: list, watch, anchors: list, n_quad=41) -> pd.DataFrame:
    """Naive (view-level i.i.d.) likelihood-ratio DIF tests for each anchor and signal.

    Baseline = separate per-group fits (equivalent to the single-anchor model);
    constrained = joint model with the anchor's (a, b) and all of signal k's
    parameters equal across groups. Reported to show how over-powered the
    naive test is; inference in the paper uses the cluster-bootstrap Wald test.
    """
    base_ll = sum(r.loglik for r in per_group)
    rows = []
    for A in anchors:
        Ai = signals.index(A)
        start = link(per_group, Ai)
        if not np.all(start.sigma > 0):
            continue
        for k, s in enumerate(signals):
            if s == A:
                continue
            free = [x for x in signals if x != s]
            res = fit_model(pd_, signals, watch, free=free, invariant_ab=(A,), n_quad=n_quad, warm=start)
            # Clamp at 0: the weak ridge prior can make the constrained joint fit
            # very slightly better than the separate fits.
            lr = max(0.0, 2 * (base_ll - res.loglik))
            # Per-group fits have the same parameter count as the single-anchor joint model.
            df = sum(r.n_params for r in per_group) - res.n_params
            rows.append({"anchor": A, "signal": s, "lr": lr, "df": df, "p_lr": float(stats.chi2.sf(lr, df))})
    return pd.DataFrame(rows)
