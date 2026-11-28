"""Dataset generator for the GARCH(1,1) volatility-persistence classification task."""

from __future__ import annotations

import numpy as np

from .BaseGenerator import BaseDataGenerator


def simulate_garch11(T: int,
                     omega: float,
                     alpha: float,
                     beta: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Simulate a GARCH(1,1) series of length T.

    r_t = epsilon_t,  epsilon_t ~ N(0, h_t)
    h_t = omega + alpha * epsilon_{t-1}^2 + beta * h_{t-1}

    Returns
    -------
    returns : np.ndarray of shape (T,)
    """
    eps = np.zeros(T, dtype=float)
    h = np.zeros(T, dtype=float)

    # Initialize at the unconditional variance
    h[0] = omega / (1.0 - alpha - beta)
    eps[0] = np.sqrt(h[0]) * rng.normal()

    for t in range(1, T):
        h[t] = omega + alpha * eps[t - 1] ** 2 + beta * h[t - 1]
        # Guard against negative values caused by numerical round-off
        if h[t] < 0.0:
            h[t] = 0.0
        eps[t] = np.sqrt(h[t]) * rng.normal()

    return eps


def sample_alpha_beta_by_regime(regimes: dict[int, dict[str, float]],
                                alpha_min: float,
                                alpha_max: float,
                                rng: np.random.Generator) -> tuple[float, float, int]:
    """Pick a regime and draw (alpha, beta, label) such that s = alpha + beta lies in
    the persistence interval of that regime.

    ``regimes`` has the structure
        {
          0: {"s_min": 0.2, "s_max": 0.6},
          1: {"s_min": 0.6, "s_max": 0.9},
          2: {"s_min": 0.9, "s_max": 0.99}
        }
    s ~ U(s_min, s_max) and alpha ~ U(alpha_min, alpha_max) are drawn independently,
    and beta = s - alpha. Pairs violating alpha > 0, beta > 0 or s < 1 are redrawn.
    """
    labels = sorted(regimes.keys())
    # Regime label drawn with equal probabilities
    label = int(rng.choice(labels))
    s_min = regimes[label]["s_min"]
    s_max = regimes[label]["s_max"]

    for _ in range(10_000):
        s = rng.uniform(s_min, s_max)  # s = alpha + beta
        alpha = rng.uniform(alpha_min, alpha_max)
        beta = s - alpha
        if alpha > 0.0 and beta > 0.0 and s < 1.0:
            return alpha, beta, label

    raise RuntimeError("Could not sample a valid (alpha, beta) pair for the regime.")


_DEFAULT_REGIMES = {
    0: {"s_min": 0.2, "s_max": 0.6},
    1: {"s_min": 0.6, "s_max": 0.9},
    2: {"s_min": 0.9, "s_max": 0.99},
}


class GarchGenerator(BaseDataGenerator):
    """Generator of GARCH(1,1) datasets for classifying the persistence regime
    alpha + beta.

    Returns dictionaries:
        X[key] = np.ndarray of length T_effective (squared returns r_t^2)
        y[key] = regime label (0, 1, 2, ...)
    """

    def _create_dataset(self, params: dict, key_prefix: str):
        """Shared implementation of the training and test datasets.

        The sequences are split as evenly as possible across the regimes (the first
        ``n_series % n_regimes`` regimes receive one extra sequence). The first
        ``T_total - T_effective`` steps of each simulated series are discarded as burn-in.
        """
        n_series = params["n_series"]
        T_total = params["T_total"]
        T_effective = params["T_effective"]
        if T_effective > T_total:
            raise ValueError("T_effective cannot be larger than T_total.")

        target_sigma2 = params.get("target_sigma2", 1.0)
        alpha_min = params.get("alpha_min", 0.05)
        alpha_max = params.get("alpha_max", 0.4)
        regimes = params.get("regimes", _DEFAULT_REGIMES)
        decimals = params.get("decimals", 4)
        rng = self.rng

        labels = sorted(regimes.keys())
        n_regimes = len(labels)

        base = n_series // n_regimes
        remainder = n_series % n_regimes

        counts_per_label = {}
        for i, label in enumerate(labels):
            extra = 1 if i < remainder else 0
            counts_per_label[label] = base + extra

        X: dict[str, np.ndarray] = {}
        y: dict[str, int] = {}
        total_length = 0
        idx_global = 0

        for label in labels:
            for _rep in range(counts_per_label[label]):

                alpha, beta, _ = sample_alpha_beta_by_regime(
                    regimes={label: regimes[label]},
                    alpha_min=alpha_min,
                    alpha_max=alpha_max,
                    rng=rng
                )

                s_ab = alpha + beta
                omega = target_sigma2 * (1.0 - s_ab)

                returns = simulate_garch11(
                    T=T_total,
                    omega=omega,
                    alpha=alpha,
                    beta=beta,
                    rng=rng
                )

                r_window = returns[-T_effective:]
                r2_window = (r_window ** 2).astype(float)

                key = (
                    f"{key_prefix}_alpha_{alpha:.{decimals}f}"
                    f"_beta_{beta:.{decimals}f}"
                    f"_sum_{s_ab:.{decimals}f}"
                    f"_label_{label}"
                    f"_idx_{idx_global}"
                )

                X[key] = r2_window
                y[key] = label
                total_length += len(r2_window)
                idx_global += 1

        return X, y, total_length

    def _create_train_dataset(self, trainparams: dict):
        return self._create_dataset(trainparams, key_prefix="garch")

    def _create_test_dataset(self, testparams: dict):
        return self._create_dataset(testparams, key_prefix="garchTEST")
