"""Multi-group two-parameter logistic (2PL) measurement model for engagement signals.

Each view has a latent value V. For signal k and a view by a user in group g,

    logit P(Y_k = 1 | V, parents) = a_{kg} V + b_{kg} + sum_{j in pa(k)} c_{kgj} Y_j,
    V ~ N(mu_g, sigma_g^2),

where pa(k) is empty in the *independent* (standard 2PL) model and, in the
*dependence* model, contains the watch signals that signal k presupposes
(e.g. like depends on click and long_view; long_view depends on click). This
is the conditional/recursive local-dependence model of Hoskens & De Boeck
(1997): the joint distribution of the signals is still a proper product of
recursive conditionals, and V is integrated out with Gauss-Hermite quadrature.

Group-specific parameters are written as reference-group parameters plus a
deviation that is switched on per signal by boolean "free" masks. This single
parameterisation covers
  * per-group "free baseline" fits (G = 1, mu = 0, sigma = 1),
  * joint fits with anchor / tested-item equality constraints,
  * the lasso DIF model (all deviations free, L1-penalised; Belzak & Bauer 2020).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .data import PatternData

torch.set_default_dtype(torch.float64)

# Weak Gaussian prior (ridge) on slopes and dependence terms. With ~1M views
# it is negligible for well-identified parameters; it only keeps estimates
# finite for very rare signals in bootstrap replicates (MAP instead of MLE).
PRIOR_SD = 5.0


def gauss_hermite(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Probabilists' Gauss-Hermite nodes and normalised weights for E_{Z~N(0,1)}[f(Z)]."""
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / w.sum()


def dependence_matrix(signals: list, watch: list | None) -> np.ndarray:
    """(K, K) 0/1 matrix D with D[k, j] = 1 if signal k depends on watch signal j.

    Watch signals form a chain in the listed order (long_view depends on click);
    every non-watch signal depends on all watch signals. ``watch=None`` gives
    the standard locally independent 2PL (D = 0).
    """
    K = len(signals)
    D = np.zeros((K, K), dtype=np.int64)
    if not watch:
        return D
    widx = [signals.index(s) for s in watch]
    for pos, k in enumerate(widx):
        for j in widx[:pos]:
            D[k, j] = 1
    for k in range(K):
        if k not in widx:
            D[k, widx] = 1
    return D


@dataclass
class ModelSpec:
    """Structure of a model: which parameters are group-specific.

    free_ab : (K,) bool — signal's a and b may differ by group.
    free_c : (K,) bool — signal's dependence terms may differ by group.
    free_dist : whether non-reference groups get their own mu_g and sigma_g.
    """

    signals: list
    n_groups: int
    D: np.ndarray
    free_ab: np.ndarray
    free_c: np.ndarray
    free_dist: bool = True

    @classmethod
    def build(cls, signals, n_groups, watch=None, free=None, invariant_ab=(), free_dist=True):
        """Convenience constructor.

        ``free`` lists signals whose parameters (a, b and c) are all group-specific
        (default: all signals). ``invariant_ab`` lists signals whose a and b are
        forced equal across groups even if in ``free`` (used for the anchor,
        whose c terms stay free so the baseline equals separate per-group fits).
        """
        K = len(signals)
        free = signals if free is None else free
        free_ab = np.array([s in free and s not in invariant_ab for s in signals])
        free_c = np.array([s in free for s in signals])
        return cls(list(signals), n_groups, dependence_matrix(signals, watch), free_ab, free_c, free_dist)


@dataclass
class FitResult:
    """Fitted parameters on the common scale, as numpy arrays.

    a, b : (G, K) group-specific slopes and intercepts.
    c : (G, K, K) dependence terms (zero where D == 0).
    mu, sigma : (G,) latent value distribution per group.
    loglik : maximised log-likelihood (without the ridge prior).
    n_params : number of free parameters.
    """

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    loglik: float
    n_params: int
    spec: ModelSpec = field(repr=False, default=None)
    converged: bool = True


class MultiGroup2PL:
    """Marginal-likelihood multi-group 2PL with optional recursive dependence terms."""

    def __init__(self, spec: ModelSpec, n_quad: int = 41):
        self.spec = spec
        K, G = len(spec.signals), spec.n_groups
        self.K, self.G = K, G
        z, w = gauss_hermite(n_quad)
        self.z = torch.tensor(z)
        self.logw = torch.tensor(np.log(w))
        self.D = torch.tensor(spec.D, dtype=torch.float64)
        self.m_ab = torch.tensor(spec.free_ab, dtype=torch.float64)
        self.m_c = torch.tensor(spec.free_c, dtype=torch.float64)
        # Unconstrained parameter tensors.
        self.params = {
            "a": torch.ones(K), "b": torch.zeros(K), "c": torch.zeros(K, K),
            "da": torch.zeros(G - 1, K), "db": torch.zeros(G - 1, K), "dc": torch.zeros(G - 1, K, K),
            "mu": torch.zeros(G - 1), "logsig": torch.zeros(G - 1),
        }

    # ----- parameter handling ------------------------------------------------
    def active_names(self) -> list:
        """Names of parameter blocks that are optimised for this spec."""
        names = ["a", "b"]
        if self.spec.D.any():
            names.append("c")
        if self.G > 1:
            if self.spec.free_ab.any():
                names += ["da", "db"]
            if self.spec.D.any() and self.spec.free_c.any():
                names.append("dc")
            if self.spec.free_dist:
                names += ["mu", "logsig"]
        return names

    def effective(self, p: dict) -> tuple:
        """Group-specific (a, b, c, mu, sigma) tensors from raw parameters + masks."""
        G = self.G
        zero = lambda t: torch.zeros((1,) + tuple(t.shape[1:]))  # noqa: E731
        # Deviations are stored only for non-reference groups; prepend a zero row
        # for the reference group, then multiply by the "free" masks so that
        # constrained signals (e.g. the anchor) share the reference parameters.
        da = torch.cat([zero(p["da"]), p["da"]]) * self.m_ab
        db = torch.cat([zero(p["db"]), p["db"]]) * self.m_ab
        dc = torch.cat([zero(p["dc"]), p["dc"]]) * self.m_c[None, :, None]
        a = p["a"][None, :] + da
        b = p["b"][None, :] + db
        c = (p["c"][None] + dc) * self.D[None]  # D zeroes c outside the parent structure
        # The reference group's V is fixed to N(0, 1) for identification; other
        # groups get their own mean and (log-parameterised, so positive) SD.
        if self.spec.free_dist and G > 1:
            mu = torch.cat([torch.zeros(1), p["mu"]])
            sig = torch.cat([torch.ones(1), torch.exp(p["logsig"])])
        else:
            mu, sig = torch.zeros(G), torch.ones(G)
        return a, b, c, mu, sig

    # ----- likelihood ----------------------------------------------------------
    def pattern_loglik(self, p: dict, Y: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Log marginal probability of each response pattern (vector of length P)."""
        a, b, c, mu, sig = self.effective(p)
        # Map the standard-normal quadrature nodes to each pattern's group scale.
        X = mu[g][:, None] + sig[g][:, None] * self.z[None, :]           # (P, Q) node values of V
        # Parent signals are observed in the pattern itself, so their effect is a
        # fixed offset per pattern; the recursive factorisation needs no extra sum.
        dep = torch.einsum("pkj,pj->pk", c[g], Y)                         # (P, K) dependence offsets
        eta = a[g][:, None, :] * X[:, :, None] + (b[g] + dep)[:, None, :]  # (P, Q, K)
        Yq = Y[:, None, :]
        # Bernoulli log-likelihood of the whole pattern at each node (logsigmoid
        # is numerically stable for the very negative intercepts of rare signals).
        ll = (Yq * F.logsigmoid(eta) + (1 - Yq) * F.logsigmoid(-eta)).sum(-1)
        # Integrate V out: log sum_q w_q P(pattern | V = node_q), in log space.
        return torch.logsumexp(ll + self.logw[None, :], dim=1)

    def objective(self, p: dict, data: dict, n: float) -> torch.Tensor:
        """Per-view negative log-likelihood plus the weak ridge prior."""
        # Each row is a distinct response pattern; weighting by its count gives
        # the same likelihood as summing over all ~1M individual views. Dividing
        # by n keeps the objective O(1) so L-BFGS tolerances are scale-free.
        nll = -(data["w"] * self.pattern_loglik(p, data["Y"], data["g"])).sum() / n
        ridge = sum((p[k] ** 2).sum() for k in ("a", "c", "da", "dc")) / (2 * PRIOR_SD**2 * n)
        return nll + ridge

    @staticmethod
    def to_tensors(pd_: PatternData) -> dict:
        """Convert collapsed pattern data to tensors: patterns Y, group ids g, counts w."""
        return {
            "Y": torch.tensor(pd_.Y, dtype=torch.float64),
            "g": torch.tensor(pd_.group, dtype=torch.long),
            "w": torch.tensor(pd_.counts, dtype=torch.float64),
        }

    # ----- initialisation ------------------------------------------------------
    def init_from_data(self, pd_: PatternData) -> None:
        """Start at a = 1, b = logit(marginal rate)."""
        rate = (pd_.Y * pd_.counts[:, None]).sum(0) / pd_.counts.sum()
        rate = np.clip(rate, 1e-6, 1 - 1e-6)
        self.params["b"] = torch.tensor(np.log(rate / (1 - rate)))
        self.params["a"] = torch.ones(self.K)

    def init_from_result(self, res: FitResult) -> None:
        """Warm start from a fitted result on the common scale (same G)."""
        self.params["a"] = torch.tensor(res.a[0].copy())
        self.params["b"] = torch.tensor(res.b[0].copy())
        self.params["c"] = torch.tensor(res.c[0].copy())
        if self.G > 1:
            self.params["da"] = torch.tensor(res.a[1:] - res.a[:1])
            self.params["db"] = torch.tensor(res.b[1:] - res.b[:1])
            self.params["dc"] = torch.tensor(res.c[1:] - res.c[:1])
            self.params["mu"] = torch.tensor(res.mu[1:].copy())
            self.params["logsig"] = torch.tensor(np.log(np.maximum(res.sigma[1:], 1e-3)))

    # ----- fitting --------------------------------------------------------------
    def fit(self, pd_: PatternData, max_iter: int = 500, tol: float = 1e-10) -> FitResult:
        """Maximum (penalised-by-weak-prior) likelihood via L-BFGS."""
        data = self.to_tensors(pd_)
        n = float(pd_.counts.sum())
        names = self.active_names()
        p = {k: v.clone().requires_grad_(k in names) for k, v in self.params.items()}
        opt = torch.optim.LBFGS([p[k] for k in names], lr=1, max_iter=max_iter, history_size=50,
                                tolerance_grad=tol, tolerance_change=tol * 1e-2,
                                line_search_fn="strong_wolfe")

        def closure():
            """Re-evaluate objective and gradient (L-BFGS calls this during line search)."""
            opt.zero_grad()
            f = self.objective(p, data, n)
            f.backward()
            return f

        opt.step(closure)
        # A single LBFGS.step runs up to max_iter iterations; hitting the cap
        # means the tolerances were not reached.
        converged = opt.state[opt._params[0]]["n_iter"] < max_iter
        self.params = {k: v.detach() for k, v in p.items()}
        return self._result(data, n, converged)

    def _result(self, data, n, converged=True, n_params=None) -> FitResult:
        with torch.no_grad():
            ll = float((data["w"] * self.pattern_loglik(self.params, data["Y"], data["g"])).sum())
            a, b, c, mu, sig = self.effective(self.params)
        res = FitResult(a.numpy().copy(), b.numpy().copy(), c.numpy().copy(), mu.numpy().copy(),
                        sig.numpy().copy(), ll, n_params if n_params is not None else self.count_params(),
                        self.spec, converged)
        return canonicalize(res)

    def count_params(self) -> int:
        """Number of free parameters (used for BIC and LR-test degrees of freedom)."""
        s = self.spec
        n_c = int(s.D.sum())
        k = 2 * self.K + n_c
        if self.G > 1:
            k += (self.G - 1) * (2 * int(s.free_ab.sum()) + int(s.D[s.free_c].sum()))
            if s.free_dist:
                k += 2 * (self.G - 1)
        return k


def canonicalize(res: FitResult, orient_signal: int = 1) -> FitResult:
    """Fix the sign of V so that the orienting signal (default long_view) has a > 0 in the reference group."""
    # The likelihood is unchanged by V -> -V (with a -> -a, mu -> -mu), so the
    # direction of V must be pinned. b and c do not involve V and stay as they are.
    # Caveat: under the dependence model long_view's slope is weakly identified,
    # so in a few bootstrap replicates it can be near zero and this flip misfires
    # (those replicates are then dropped by the anchor sign check in linking).
    if res.a[0, orient_signal] < 0:
        res.a, res.mu = -res.a, -res.mu
    return res


def fit_model(pd_: PatternData, signals: list, watch=None, free=None, invariant_ab=(),
              free_dist=True, n_quad=41, warm: FitResult | None = None, max_iter=500) -> FitResult:
    """Build and fit a :class:`MultiGroup2PL` in one call."""
    spec = ModelSpec.build(signals, pd_.n_groups, watch, free, invariant_ab, free_dist)
    m = MultiGroup2PL(spec, n_quad)
    m.init_from_data(pd_)
    if warm is not None:
        m.init_from_result(warm)
    res = m.fit(pd_, max_iter=max_iter)
    if not np.isfinite(res.loglik):
        raise FloatingPointError("Non-finite log-likelihood; check data and starting values.")
    return res


# ---------------------------------------------------------------------------
# Separate per-group fits and analytic linking through an anchor
# ---------------------------------------------------------------------------

def fit_per_group(pd_: PatternData, signals: list, watch=None, n_quad=41,
                  warm: list | None = None) -> list:
    """Fit an independent 2PL in each group with V ~ N(0, 1) in that group.

    This is the "free baseline": with a single anchor, the joint model whose
    only cross-group constraint is the anchor's (a, b) has exactly the same
    likelihood, because the anchor constraint merely fixes each group's
    location and scale (see :func:`link`).
    """
    out = []
    for g in range(pd_.n_groups):
        sub = pd_.subset_group(g)
        out.append(fit_model(sub, signals, watch, free_dist=False, n_quad=n_quad,
                             warm=None if warm is None else warm[g]))
    return out


def link(per_group: list, anchor: int) -> FitResult:
    """Put separately fitted groups on a common scale by declaring one signal invariant.

    In group g's own standardised scale Z_g ~ N(0,1) the anchor has slope
    alpha_g and intercept beta_g. Writing V = mu_g + sigma_g Z_g and requiring
    the anchor's (a, b) on the V scale to equal the reference group's gives
        sigma_g = alpha_g / alpha_ref,   mu_g = (beta_g - beta_ref) / alpha_ref,
    and every other signal transforms as a = alpha / sigma_g,
    b = beta - a mu_g. Dependence terms c are scale-free and unchanged.
    A negative sigma_g means the anchor's slope changes sign between groups,
    i.e. the anchor cannot be invariant; it is returned as-is and flagged by the caller.
    """
    alpha = np.stack([r.a[0] for r in per_group])   # (G, K)
    beta = np.stack([r.b[0] for r in per_group])
    c = np.stack([r.c[0] for r in per_group])
    # Solve for each group's scale and location from the anchor alone
    # (row 0 is the reference group, so sig[0] = 1 and mu[0] = 0).
    sig = alpha[:, anchor] / alpha[0, anchor]
    mu = (beta[:, anchor] - beta[0, anchor]) / alpha[0, anchor]
    # Re-express every signal on the common V scale: alpha Z + beta = a V + b
    # with Z = (V - mu) / sig.
    a = alpha / sig[:, None]
    b = beta - a * mu[:, None]
    # Linking is a reparameterisation, so the log-likelihood is just the sum of
    # the separate fits.
    ll = sum(r.loglik for r in per_group)
    npar = sum(r.n_params for r in per_group)
    return FitResult(a, b, c, mu, sig, ll, npar, None, all(r.converged for r in per_group))


# ---------------------------------------------------------------------------
# Posterior summaries and model-implied pattern probabilities
# ---------------------------------------------------------------------------

def _eta(res: FitResult, Y: np.ndarray, g: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Linear predictor (P, Q, K) at each quadrature node; numpy twin of pattern_loglik."""
    X = res.mu[g][:, None] + res.sigma[g][:, None] * z[None, :]
    dep = np.einsum("pkj,pj->pk", res.c[g], Y)
    return res.a[g][:, None, :] * X[:, :, None] + (res.b[g] + dep)[:, None, :]


def posterior(res: FitResult, Y: np.ndarray, g: np.ndarray, n_quad=61) -> tuple:
    """Posterior mean and SD of V for each pattern (EAP scoring)."""
    z, w = gauss_hermite(n_quad)
    eta = _eta(res, Y.astype(float), g, z)
    Yq = Y[:, None, :]
    # Unnormalised log posterior over nodes: log P(pattern | V_q) + log prior weight.
    ll = (Yq * -np.logaddexp(0, -eta) + (1 - Yq) * -np.logaddexp(0, eta)).sum(-1) + np.log(w)[None]
    ll -= ll.max(1, keepdims=True)  # subtract the max before exp to avoid underflow
    post = np.exp(ll)
    post /= post.sum(1, keepdims=True)
    X = res.mu[g][:, None] + res.sigma[g][:, None] * z[None, :]
    m = (post * X).sum(1)
    sd = np.sqrt(np.maximum((post * X**2).sum(1) - m**2, 0))
    return m, sd


def all_patterns(K: int) -> np.ndarray:
    """All 2^K binary patterns as a (2^K, K) array."""
    idx = np.arange(1 << K)
    return ((idx[:, None] >> np.arange(K)) & 1).astype(float)


def implied_pattern_probs(res: FitResult, group: int, n_quad=61) -> np.ndarray:
    """Model-implied probability of every one of the 2^K patterns in a group."""
    K = res.a.shape[1]
    Y = all_patterns(K)
    g = np.full(len(Y), group)
    z, w = gauss_hermite(n_quad)
    eta = _eta(res, Y, g, z)
    Yq = Y[:, None, :]
    ll = (Yq * -np.logaddexp(0, -eta) + (1 - Yq) * -np.logaddexp(0, eta)).sum(-1)
    return (np.exp(ll) * w[None]).sum(1)


def sigmoid(x):
    """Logistic function 1 / (1 + exp(-x)) for numpy arrays."""
    return 1.0 / (1.0 + np.exp(-x))


def watch_config_weights(res: FitResult, group: int, watch_idx: list, z: np.ndarray) -> tuple:
    """Distribution of watch-signal configurations given V in a group.

    Returns (configs, probs) with configs (C, K) 0/1 rows (only watch columns
    set) and probs (Q, C) = P(config | V = mu_g + sigma_g z_q).
    """
    K = res.a.shape[1]
    W = len(watch_idx)
    # Enumerate all 2^W on/off combinations of the watch signals (bit pos = signal pos).
    configs = np.zeros((1 << W, K))
    for ci in range(1 << W):
        for pos, j in enumerate(watch_idx):
            configs[ci, j] = (ci >> pos) & 1
    V = res.mu[group] + res.sigma[group] * z
    probs = np.ones((len(z), len(configs)))
    for ci, y in enumerate(configs):
        # P(config | V) = product of the recursive conditionals of each watch
        # signal (e.g. P(click | V) * P(long_view | V, click)).
        for j in watch_idx:
            eta = res.a[group, j] * V + res.b[group, j] + res.c[group, j] @ y
            pj = sigmoid(eta)
            probs[:, ci] *= pj if y[j] == 1 else 1 - pj
    return configs, probs


def dif_effect_size(res: FitResult, k: int, focal: int, ref: int = 0, watch_idx=(), n_quad=61) -> float:
    """Expected absolute log-odds difference of signal k between focal and reference group.

    ES = E[ |(a_g - a_r) V + (b_g - b_r) + (c_g - c_r) . w| ] with V drawn from
    the focal group's latent distribution and, in the dependence model, the
    watch state w drawn from its model-implied distribution given V.
    """
    z, w = gauss_hermite(n_quad)
    V = res.mu[focal] + res.sigma[focal] * z
    da = res.a[focal, k] - res.a[ref, k]
    db = res.b[focal, k] - res.b[ref, k]
    dc = res.c[focal, k] - res.c[ref, k]
    # Dependence model: the group gap also depends on the watch state, so average
    # over watch configurations as well as V. Otherwise only V matters.
    if len(watch_idx) and np.any(res.c[:, k] != 0):
        configs, probs = watch_config_weights(res, focal, list(watch_idx), z)
        diff = da * V[:, None] + db + (configs @ dc)[None, :]
        return float((w[:, None] * probs * np.abs(diff)).sum())
    return float((w * np.abs(da * V + db)).sum())


def signal_value(res: FitResult, Y: np.ndarray, g: np.ndarray, counts: np.ndarray, k: int) -> np.ndarray:
    """Average increase in posterior mean value from turning signal k on, per group.

    For every observed pattern with Y_k = 0, compares EAP(V) with Y_k set to 1
    vs. 0 (all else equal), averaged over views; this is "how much value a
    like (say) is taken to indicate" for users in each group.
    """
    m0 = Y[:, k] == 0
    Y1 = Y.copy()
    Y1[:, k] = 1
    e0, _ = posterior(res, Y[m0], g[m0])
    e1, _ = posterior(res, Y1[m0], g[m0])
    out = np.zeros(res.a.shape[0])
    for gg in range(res.a.shape[0]):
        sel = g[m0] == gg
        out[gg] = np.average(e1[sel] - e0[sel], weights=counts[m0][sel])
    return out
