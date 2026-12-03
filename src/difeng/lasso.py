"""Lasso-regularised DIF detection and data-driven anchor selection.

Re-implementation (in PyTorch, not a port of code) of the approach of
Belzak & Bauer (2020): every signal's group deviations (Delta a, Delta b and,
in the dependence model, Delta c) are free but L1-penalised, so no anchor has
to be chosen in advance. Along a path of penalty strengths lambda, deviations
shrink to exactly zero; lambda is chosen by BIC and signals whose deviations
are all zero act as the (data-selected) anchors.

Optimisation: proximal Newton. At each outer step we take a quadratic model of
the smooth negative log-likelihood (exact Hessian via autograd, eigenvalues
floored to keep it positive definite), solve the L1-penalised quadratic by
cyclic coordinate descent, and backtrack on the true objective.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import PatternData
from .model import FitResult, ModelSpec, MultiGroup2PL, canonicalize, fit_model


class FlatLassoProblem:
    """Flattens the active parameters of a fully-free multi-group model into one vector."""

    def __init__(self, pd_: PatternData, signals: list, watch, n_quad=41):
        spec = ModelSpec.build(signals, pd_.n_groups, watch)  # all signals free
        self.model = MultiGroup2PL(spec, n_quad)
        self.data = MultiGroup2PL.to_tensors(pd_)
        self.n = float(pd_.counts.sum())
        K, G = len(signals), pd_.n_groups
        D = spec.D.astype(bool)
        # (block name, boolean mask over the block's tensor, penalised?)
        self.blocks = [("a", np.ones(K, bool), False), ("b", np.ones(K, bool), False),
                       ("c", D, False),
                       ("da", np.ones((G - 1, K), bool), True), ("db", np.ones((G - 1, K), bool), True),
                       ("dc", np.broadcast_to(D, (G - 1, K, K)).copy(), True),
                       ("mu", np.ones(G - 1, bool), False), ("logsig", np.ones(G - 1, bool), False)]
        self.sizes = [int(m.sum()) for _, m, _ in self.blocks]
        self.penalised = np.concatenate([np.full(s, pen) for s, (_, _, pen) in zip(self.sizes, self.blocks)])
        self.K, self.G, self.D = K, G, D

    def unflatten(self, theta: torch.Tensor) -> dict:
        """Scatter the flat vector back into the model's named parameter tensors."""
        p = {k: torch.zeros_like(v) for k, v in self.model.params.items()}
        i = 0
        for (name, mask, _), s in zip(self.blocks, self.sizes):
            t = torch.zeros(mask.shape, dtype=theta.dtype)
            t[torch.tensor(mask)] = theta[i:i + s]
            p[name] = t
            i += s
        return p

    def flatten(self, p: dict) -> np.ndarray:
        """Gather the active entries of named parameter tensors into one flat vector."""
        return np.concatenate([p[name].detach().numpy()[mask] for name, mask, _ in self.blocks])

    def smooth(self, theta: torch.Tensor) -> torch.Tensor:
        """Per-view negative log-likelihood (plus the model's weak ridge)."""
        return self.model.objective(self.unflatten(theta), self.data, self.n)

    def loglik(self, theta: np.ndarray) -> float:
        """Total (not per-view) log-likelihood at ``theta``, without prior or penalty; used for BIC."""
        p = self.unflatten(torch.tensor(theta))
        with torch.no_grad():
            return float((self.data["w"] * self.model.pattern_loglik(p, self.data["Y"], self.data["g"])).sum())

    def to_result(self, theta: np.ndarray, n_params: int) -> FitResult:
        """Convert a flat solution to a :class:`FitResult` on the common scale."""
        self.model.params = self.unflatten(torch.tensor(theta))
        return self.model._result(self.data, self.n, True, n_params)


def _soft(x, t):
    """Soft-thresholding operator: the proximal map of t * |x|."""
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def _cd_quadratic(g, H, theta, lam_vec, iters=500, tol=1e-12):
    """Minimise g'd + 0.5 d'Hd + sum lam_i |theta_i + d_i| over d by coordinate descent."""
    d = np.zeros_like(theta)
    Hd = np.zeros_like(theta)
    diag = np.diag(H)
    for _ in range(iters):
        max_change = 0.0
        for i in range(len(theta)):
            # Gradient of the quadratic part w.r.t. d_i, excluding the d_i term itself.
            r = g[i] + Hd[i] - diag[i] * d[i]
            if lam_vec[i] > 0:
                # Penalised coordinate: closed-form minimiser of a 1-D quadratic plus
                # |theta_i + d_i| is a soft-threshold of the unpenalised solution.
                new_x = _soft(diag[i] * (theta[i]) - r, lam_vec[i]) / diag[i]
                new_d = new_x - theta[i]
            else:
                new_d = -r / diag[i]
            delta = new_d - d[i]
            if delta != 0.0:
                # Update H @ d incrementally instead of recomputing it (O(n) not O(n^2)).
                Hd += H[:, i] * delta
                d[i] = new_d
                max_change = max(max_change, abs(delta))
        if max_change < tol:
            break
    return d


def prox_newton(prob: FlatLassoProblem, theta0: np.ndarray, lam: float, max_outer=50, tol=1e-8):
    """Solve min_theta smooth(theta) + lam * ||theta_penalised||_1 by proximal Newton."""
    theta = theta0.copy()
    lam_vec = lam * prob.penalised
    f = lambda th: float(prob.smooth(torch.tensor(th)))  # noqa: E731
    F = lambda th: f(th) + float(np.abs(th * prob.penalised).sum() * lam)  # noqa: E731
    Fcur = F(theta)
    for _ in range(max_outer):
        th_t = torch.tensor(theta, requires_grad=True)
        val = prob.smooth(th_t)
        g = torch.autograd.grad(val, th_t)[0].numpy()
        H = torch.autograd.functional.hessian(prob.smooth, torch.tensor(theta)).numpy()
        H = 0.5 * (H + H.T)  # symmetrise away autograd round-off
        # Floor the eigenvalues so the quadratic model is strictly convex and
        # coordinate descent is well defined even where the likelihood is flat.
        w, V = np.linalg.eigh(H)
        H = (V * np.maximum(w, 1e-8 * max(w.max(), 1e-12) + 1e-10)) @ V.T
        d = _cd_quadratic(g, H, theta, lam_vec)
        # Backtracking line search on the true penalised objective.
        step, accepted = 1.0, False
        for _ in range(30):
            cand = theta + step * d
            Fc = F(cand)
            if Fc <= Fcur + 1e-14:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        theta, Fold, Fcur = cand, Fcur, Fc
        if np.max(np.abs(step * d)) < tol or Fold - Fcur < 1e-13:
            break
    # Snap numerically-zero deviations to exactly zero so anchor sets are crisp.
    theta[(prob.penalised) & (np.abs(theta) < 1e-10)] = 0.0
    return theta


def lasso_path(pd_: PatternData, signals: list, watch, n_lambda=30, ratio=1e-4, n_quad=41) -> dict:
    """Fit the lasso DIF model along a penalty path and select lambda by BIC.

    Returns a dict with the lambda grid, per-lambda BIC / log-likelihood /
    number of non-zero deviations, the per-lambda deviation magnitudes per
    signal, the selected lambda, the selected FitResult and the anchor set
    (signals with all deviations exactly zero at the selected lambda).
    """
    prob = FlatLassoProblem(pd_, signals, watch, n_quad)
    # Start at the no-DIF model (all deviations zero), fitted without penalty.
    nodif = fit_model(pd_, signals, watch, free=[], n_quad=n_quad)
    p0 = {k: v.clone() for k, v in prob.model.params.items()}
    p0["a"], p0["b"] = torch.tensor(nodif.a[0]), torch.tensor(nodif.b[0])
    p0["c"] = torch.tensor(nodif.c[0])
    p0["mu"] = torch.tensor(nodif.mu[1:])
    p0["logsig"] = torch.tensor(np.log(nodif.sigma[1:]))
    theta = prob.flatten(p0)

    th_t = torch.tensor(theta, requires_grad=True)
    g = torch.autograd.grad(prob.smooth(th_t), th_t)[0].numpy()
    # At the no-DIF model, a deviation leaves zero only if |gradient| > lambda, so
    # just above the largest such gradient every deviation stays zero: the path
    # starts at the no-DIF model and decreases lambda geometrically.
    lam_max = float(np.abs(g[prob.penalised]).max()) * 1.01
    lams = lam_max * np.logspace(0, np.log10(ratio), n_lambda)

    unpen = int((~prob.penalised).sum())
    out = {"lambda": lams, "bic": [], "loglik": [], "n_nonzero": [], "dev_norm": [], "thetas": []}
    for lam in lams:
        # Warm start each lambda from the previous solution.
        theta = prox_newton(prob, theta, lam)
        ll = prob.loglik(theta)
        nz = int(np.count_nonzero(theta[prob.penalised]))
        out["loglik"].append(ll)
        out["n_nonzero"].append(nz)
        # BIC counts the unpenalised parameters plus the non-zero deviations.
        out["bic"].append(-2 * ll + np.log(prob.n) * (unpen + nz))
        out["dev_norm"].append(per_signal_deviation(prob, theta))
        out["thetas"].append(theta.copy())
    best = int(np.argmin(out["bic"]))
    out["best"] = best
    out["selected_lambda"] = lams[best]
    out["result"] = prob.to_result(out["thetas"][best], unpen + out["n_nonzero"][best])
    dev = out["dev_norm"][best]
    out["anchors"] = [s for s, v in zip(signals, dev) if v == 0.0]
    out["flagged"] = [s for s, v in zip(signals, dev) if v > 0.0]
    out["dev_norm"] = np.array(out["dev_norm"])
    return out


def per_signal_deviation(prob: FlatLassoProblem, theta: np.ndarray) -> np.ndarray:
    """L1 norm of each signal's group deviations (a, b and c) at ``theta``."""
    p = prob.unflatten(torch.tensor(theta))
    da = p["da"].abs().sum(0).numpy()
    db = p["db"].abs().sum(0).numpy()
    dc = p["dc"].abs().sum((0, 2)).numpy()
    return da + db + dc
