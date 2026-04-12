"""
Hackathon@IITD2026 — Portfolio Optimizer
======================================
Mean-Variance Optimisation (MVO) using cvxpy.

Maximises:  w^T * mu - gamma * w^T * Sigma * w
Subject to:
  - sum(w) == 1              (fully invested)
  - w_i >= 0                 (long-only)
  - w_i >= MIN_WEIGHT if held (minimum position size)
  - count(w_i > 0) <= MAX_HOLDINGS  (cardinality constraint)
  - sum(|w_i - w_prev_i|) <= TURNOVER_BUDGET  (turnover constraint)

Falls back to equal-weight if cvxpy is unavailable or optimization fails.
"""

import logging
import math
from typing import Optional

import numpy as np

log = logging.getLogger("optimizer")

# Try to import cvxpy — fall back gracefully if not available
try:
    import cvxpy as cp
    CVXPY_AVAILABLE = True
except ImportError:
    log.warning("cvxpy not available — falling back to equal-weight optimizer")
    CVXPY_AVAILABLE = False

# ─── Constants ────────────────────────────────────────────────────────────────
GAMMA             = 0.5    # risk aversion (lower = more aggressive Sharpe; default was 1.0)
MIN_HISTORY       = 5      # minimum ticks of price history required
MAX_SINGLE_WEIGHT = 0.10   # max 10% in any single position (was 0.15)
MAX_SECTOR_WEIGHT = 0.35   # max 35% in any single sector (A–E)
TARGET_HOLDINGS   = 20     # target number of positions (hard limit is 30)


class Optimizer:
    def __init__(
        self,
        max_holdings: int = TARGET_HOLDINGS,
        min_weight: float = 0.005,
        gamma: float = GAMMA,
        max_single_weight: float = MAX_SINGLE_WEIGHT,
    ):
        self.max_holdings      = max_holdings
        self.min_weight        = min_weight
        self.gamma             = gamma
        self.max_single_weight = max_single_weight

    def optimise(
        self,
        tickers: list[str],
        expected_returns: dict[str, float],
        price_history: dict[str, list[float]],
        current_weights: dict[str, float],
        turnover_budget: float = 0.30,
    ) -> dict[str, float]:
        """
        Run the optimizer and return target portfolio weights {ticker: weight}.
        """
        eligible = [
            t for t in tickers
            if len(price_history.get(t, [])) >= MIN_HISTORY
        ]

        if len(eligible) < 2:
            log.warning("Not enough tickers with price history — returning equal weight")
            return self._equal_weight(eligible or tickers[:self.max_holdings])

        mu     = self._build_mu(eligible, expected_returns)
        Sigma  = self._build_covariance(eligible, price_history)
        w_prev = np.array([current_weights.get(t, 0.0) for t in eligible])

        if CVXPY_AVAILABLE:
            weights = self._cvxpy_optimise(mu, Sigma, w_prev, turnover_budget, eligible)
        else:
            weights = self._greedy_optimise(mu, Sigma, eligible)

        result = dict(zip(eligible, weights))
        result = self._apply_cardinality(result)
        result = self._normalise(result)
        return result

    # ── Build expected return vector ───────────────────────────────────────────
    def _build_mu(self, tickers: list[str], expected_returns: dict[str, float]) -> np.ndarray:
        return np.array([expected_returns.get(t, 0.0) for t in tickers])

    # ── Ledoit-Wolf analytical shrinkage (numpy only, no sklearn) ─────────────
    def _build_covariance(
        self, tickers: list[str], price_history: dict[str, list[float]]
    ) -> np.ndarray:
        n = len(tickers)
        returns_matrix = []

        for t in tickers:
            prices = price_history[t]
            log_rets = [
                math.log(prices[i] / prices[i - 1])
                for i in range(1, len(prices))
                if prices[i - 1] > 0
            ]
            returns_matrix.append(log_rets)

        min_len = min(len(r) for r in returns_matrix)
        if min_len < 2:
            return np.eye(n) * 1e-4

        R = np.array([r[-min_len:] for r in returns_matrix])  # (n_tickers, T)

        # Sample covariance
        S = np.cov(R)                      # (n, n)
        p = n
        T = min_len

        # Ledoit-Wolf analytical shrinkage toward scaled identity
        # Target: F = (trace(S) / p) * I
        mu_lw  = np.trace(S) / p          # scaling factor for target matrix
        delta2 = np.sum((S - mu_lw * np.eye(p)) ** 2) / p   # ||S - mu*I||^2_F / p

        # Estimate beta (average squared error of sample cov estimator)
        beta2 = 0.0
        R_centered = R - R.mean(axis=1, keepdims=True)
        for t_idx in range(T):
            x = R_centered[:, t_idx:t_idx+1]          # (p, 1)
            outer = x @ x.T                            # (p, p)
            beta2 += np.sum((outer - S) ** 2)
        beta2 /= (T ** 2 * p)

        beta2 = min(beta2, delta2)                     # clip: rho in [0, 1]
        rho   = beta2 / delta2 if delta2 > 1e-10 else 0.0

        Sigma_lw = (1.0 - rho) * S + rho * mu_lw * np.eye(p)

        # Small ridge for numerical stability
        Sigma_lw += 1e-6 * np.eye(p)

        return Sigma_lw

    # ── cvxpy solver ──────────────────────────────────────────────────────────
    def _cvxpy_optimise(
        self,
        mu: np.ndarray,
        Sigma: np.ndarray,
        w_prev: np.ndarray,
        turnover_budget: float,
        eligible: list[str],
    ) -> np.ndarray:
        n = len(eligible)
        w = cp.Variable(n, nonneg=True)

        objective = cp.Maximize(mu @ w - self.gamma * cp.quad_form(w, Sigma))

        # On the very first tick w_prev is all zeros — sum(|w - 0|) = 1.0 which
        # exceeds any budget < 1.0 and makes the problem infeasible.
        # Allow at least full initial deployment.
        effective_budget = max(turnover_budget, 1.0 - w_prev.sum())

        constraints = [
            cp.sum(w) == 1,
            w <= self.max_single_weight,
            cp.sum(cp.abs(w - w_prev)) <= effective_budget,
        ]

        # Sector concentration caps (prefix A–E → sectors)
        for prefix in "ABCDE":
            idx = [i for i, t in enumerate(eligible) if t.startswith(prefix)]
            if idx:
                constraints.append(cp.sum(w[idx]) <= MAX_SECTOR_WEIGHT)

        prob = cp.Problem(objective, constraints)

        try:
            prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
        except Exception as exc:
            log.warning(f"OSQP failed ({exc}), trying SCS")
            try:
                prob.solve(solver=cp.SCS, verbose=False)
            except Exception as exc2:
                log.warning(f"SCS also failed ({exc2}) — falling back to greedy")
                return self._greedy_optimise(mu, Sigma, eligible)

        if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
            log.warning(f"Optimizer status: {prob.status} — falling back to greedy")
            return self._greedy_optimise(mu, Sigma, eligible)

        weights = np.clip(w.value, 0, None)
        weights[weights < self.min_weight * 0.5] = 0.0

        total = weights.sum()
        if total < 1e-8:
            return self._greedy_optimise(mu, Sigma, eligible)

        return weights / total

    # ── Greedy fallback (no cvxpy) ─────────────────────────────────────────────
    def _greedy_optimise(
        self,
        mu: np.ndarray,
        Sigma: np.ndarray,
        tickers: list[str],
    ) -> np.ndarray:
        n = len(tickers)
        sigmas = np.sqrt(np.diag(Sigma))
        sigmas = np.where(sigmas < 1e-8, 1e-8, sigmas)
        scores = mu / sigmas

        k = min(self.max_holdings, n)
        top_k = np.argsort(scores)[-k:]

        weights = np.zeros(n)
        positive_scores = np.maximum(scores[top_k], 0)
        total = positive_scores.sum()

        if total < 1e-8:
            weights[top_k] = 1.0 / k
        else:
            weights[top_k] = positive_scores / total

        # Clip to max single weight
        weights = np.clip(weights, 0, self.max_single_weight)
        total = weights.sum()
        if total > 1e-8:
            weights /= total

        return weights

    # ── Cardinality enforcement ────────────────────────────────────────────────
    def _apply_cardinality(self, weights: dict[str, float]) -> dict[str, float]:
        if len(weights) <= self.max_holdings:
            return weights
        sorted_items = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_items[: self.max_holdings])

    # ── Normalise weights to sum to 1 ─────────────────────────────────────────
    def _normalise(self, weights: dict[str, float]) -> dict[str, float]:
        total = sum(weights.values())
        if total < 1e-8:
            tickers = list(weights.keys())
            return {t: 1.0 / len(tickers) for t in tickers}
        return {t: w / total for t, w in weights.items()}

    # ── Equal weight helpers ───────────────────────────────────────────────────
    def _equal_weight(self, tickers: list[str]) -> dict[str, float]:
        if not tickers:
            return {}
        return {t: 1.0 / len(tickers) for t in tickers}

    def _equal_weight_array(self, n: int) -> np.ndarray:
        return np.full(n, 1.0 / n)
