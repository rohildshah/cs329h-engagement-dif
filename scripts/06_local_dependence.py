"""Test and model local dependence between signals (instructor feedback item 2).

Likes, comments, forwards, ... presuppose watching, so signals need not be
conditionally independent given V. On all views pooled we fit
  * the standard (locally independent) 2PL, and
  * the recursive dependence 2PL (non-watch signals depend on click and
    long_view; long_view depends on click),
and compare them with
  * a likelihood-ratio test of the dependence terms,
  * pairwise observed / model-implied co-occurrence ratios and Chen-Thissen
    style G^2 local-dependence statistics for every signal pair,
  * Yen's Q3 (correlations of residuals y_k - P(y_k = 1 | EAP(V), parents)).

Outputs
  results/local_dependence_pairs.csv
  results/local_dependence_q3.csv
  results/local_dependence_summary.json
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from difeng.data import compress
from difeng.model import all_patterns, fit_model, implied_pattern_probs, posterior, sigmoid
from difeng.pipeline import get_views, parse_args, save_json, setup


def q3_matrix(res, Y, counts):
    """Weighted residual correlation matrix (Yen's Q3) across views."""
    g = np.zeros(len(Y), int)
    eap, _ = posterior(res, Y, g)
    eta = res.a[0] * eap[:, None] + res.b[0] + Y @ res.c[0].T
    R = Y - sigmoid(eta)
    w = counts / counts.sum()
    mean = w @ R
    C = (R - mean).T @ ((R - mean) * w[:, None])
    sd = np.sqrt(np.diag(C))
    return C / np.outer(sd, sd)


def g2(obs, exp):
    """Likelihood-ratio G^2 = 2 sum O log(O/E) over cells with O > 0."""
    m = obs > 0
    return 2 * float((obs[m] * np.log(obs[m] / exp[m])).sum())


def main():
    ctx = setup(parse_args(__doc__))
    cfg = ctx["cfg"]
    S = cfg["signals"]
    K = len(S)
    pd_ = compress(get_views(ctx), S, None, None, with_users=False)
    N = pd_.n_views
    fits = {
        "independent": fit_model(pd_, S, None, n_quad=ctx["n_quad"]),
        "dependence": fit_model(pd_, S, cfg["watch_signals"], n_quad=ctx["n_quad"]),
    }
    lr = 2 * (fits["dependence"].loglik - fits["independent"].loglik)
    df = fits["dependence"].n_params - fits["independent"].n_params
    summary = {"n_views": N, "lr_dependence": lr, "df": df, "p": float(stats.chi2.sf(lr, df))}
    for name, r in fits.items():
        summary[name] = {"loglik": r.loglik, "n_params": r.n_params,
                         "aic": -2 * r.loglik + 2 * r.n_params,
                         "bic": -2 * r.loglik + np.log(N) * r.n_params,
                         "a": dict(zip(S, r.a[0])), "b": dict(zip(S, r.b[0]))}
    summary["dependence"]["c"] = {f"{S[k]}|{S[j]}": float(fits["dependence"].c[0, k, j])
                                  for k in range(K) for j in range(K) if fits["dependence"].c[0, k, j] != 0}

    # Observed pattern frequencies over all 2^K patterns.
    P = all_patterns(K)
    code = (pd_.Y * (1 << np.arange(K))).sum(1)
    obs = np.zeros(len(P))
    np.add.at(obs, code, pd_.counts)
    rows = []
    implied = {name: implied_pattern_probs(r, 0) * N for name, r in fits.items()}
    for j, k in itertools.combinations(range(K), 2):
        row = {"signal_1": S[j], "signal_2": S[k], "observed_both": obs[(P[:, j] == 1) & (P[:, k] == 1)].sum()}
        for name, exp in implied.items():
            cells = [((P[:, j] == u) & (P[:, k] == v)) for u in (0, 1) for v in (0, 1)]
            o = np.array([obs[c].sum() for c in cells])
            e = np.array([exp[c].sum() for c in cells])
            row[f"expected_both_{name}"] = e[3]
            row[f"oe_ratio_{name}"] = o[3] / e[3]
            row[f"g2_{name}"] = g2(o, e)
        rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs.to_csv(ctx["results"] / "local_dependence_pairs.csv", index=False)

    q3 = []
    for name, r in fits.items():
        Q = q3_matrix(r, pd_.Y.astype(float), pd_.counts)
        for j, k in itertools.combinations(range(K), 2):
            q3.append({"model": name, "signal_1": S[j], "signal_2": S[k], "q3": Q[j, k]})
    q3 = pd.DataFrame(q3)
    q3.to_csv(ctx["results"] / "local_dependence_q3.csv", index=False)

    crit = stats.chi2.ppf(1 - 0.05 / len(pairs), 1)  # Bonferroni over pairs
    for name in fits:
        summary[name]["n_pairs_g2_significant"] = int((pairs[f"g2_{name}"] > crit).sum())
        summary[name]["max_abs_q3"] = float(q3.loc[q3.model == name, "q3"].abs().max())
        summary[name]["pattern_g2"] = g2(obs, implied[name])
    save_json(summary, ctx["results"] / "local_dependence_summary.json")
    print(f"LR(dependence vs independent) = {lr:.1f} on {df} df")
    print(pairs.round(3).to_string())


if __name__ == "__main__":
    main()
