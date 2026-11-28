"""Statistical pooling of the reservoir populations and linear readout."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import kurtosis, skew


class StatisticalRegression:
    """Linear readout and statistical feature pooling for superconducting
    quantum reservoir computing.

    Handles:
    - temporal statistical pooling (moments, quantiles, autocorrelations),
    - shell-ordered neuron subset selection,
    - linear readout training via the Moore-Penrose pseudoinverse.
    """

    def __init__(self, meas_max: int = 5, stats_flags: dict | None = None,
                 neurons_list: list[int] | None = None):
        """
        Parameters
        ----------
        meas_max : int, optional
            Maximum excitation index (Ndim - 1). Default is 5.
        stats_flags : dict, optional
            Statistical features to compute. Boolean keys: 'mean', 'variance',
            'kurtosis', 'skewness', 'second_moment', 'quantiles'. The key 'autocorr'
            takes a pair [enabled, lags], where lags is either an int (lags 1..lags)
            or a list of lags.
        neurons_list : list[int], optional
            Neuron counts to evaluate. Default is [4, 9, 16, 25, 36].
        """
        self.meas_max = meas_max
        self.stats_flags = stats_flags or {}
        self.neurons_list = neurons_list or [4, 9, 16, 25, 36]

    def _apply_pooling(self, dictionary: dict[Any, np.ndarray]) -> tuple[dict[Any, np.ndarray], int]:
        """Compute statistical pooling features over time for each trajectory.

        Parameters
        ----------
        dictionary : dict[Any, np.ndarray]
            Mapping from sample key to a time-series array of shape (n_steps, n_neurons).

        Returns
        -------
        pooled_dictionary : dict[Any, np.ndarray]
            Mapping from sample key to the concatenated feature vector.
        number_blocks : int
            Number of feature blocks of size (meas_max + 1) ** 2.
        """
        pooled_dictionary = {}
        number_blocks = 0

        if self.stats_flags.get("mean", False):
            number_blocks += 1

        if self.stats_flags.get("variance", False):
            number_blocks += 1

        if self.stats_flags.get("kurtosis", False):
            number_blocks += 1

        if self.stats_flags.get("skewness", False):
            number_blocks += 1

        if self.stats_flags.get("second_moment", False):
            number_blocks += 1

        if self.stats_flags.get("quantiles", False):
            qs = [0.25, 0.75]
            number_blocks += len(qs)

        if self.stats_flags.get("autocorr", [False])[0]:
            max_lag = self.stats_flags["autocorr"][1]
            if isinstance(max_lag, int):
                number_blocks += max_lag
            elif isinstance(max_lag, (list, tuple, np.ndarray)):
                number_blocks += len(max_lag)
            else:
                raise ValueError(
                    "The second element of 'autocorr' must be an int or a list of lags."
                )

        for key, data in dictionary.items():
            data = np.asarray(data)
            feats = []

            if self.stats_flags.get("mean", False):
                feats.append(np.mean(data, axis=0))

            if self.stats_flags.get("variance", False):
                feats.append(np.var(data, axis=0))

            if self.stats_flags.get("kurtosis", False):
                feats.append(kurtosis(data, fisher=True, axis=0))

            if self.stats_flags.get("skewness", False):
                feats.append(skew(data, axis=0))

            if self.stats_flags.get("second_moment", False):
                feats.append(np.mean(data ** 2, axis=0))

            if self.stats_flags.get("quantiles", False):
                qs = [0.25, 0.75]
                quant_feat = np.quantile(data, qs, axis=0)
                feats.extend(quant_feat)

            if self.stats_flags.get("autocorr", [False])[0]:
                max_lag = self.stats_flags["autocorr"][1]
                mean_feat = np.mean(data, axis=0)
                centered = data - mean_feat
                autocorr_feats = []

                if isinstance(max_lag, int):
                    lags = range(1, max_lag + 1)
                elif isinstance(max_lag, (list, tuple, np.ndarray)):
                    lags = max_lag
                else:
                    raise ValueError(
                        "The second element of 'autocorr' must be an int or a list of lags."
                    )

                for lag in lags:
                    if lag < len(centered):
                        num = np.sum(centered[lag:] * centered[:-lag], axis=0)
                        denom = np.sum(centered[:-lag] ** 2, axis=0)
                        ac = np.divide(num, denom, out=np.zeros_like(num), where=denom != 0)
                        autocorr_feats.append(ac)
                    else:
                        autocorr_feats.append(np.zeros(centered.shape[1]))

                feats.append(np.concatenate(autocorr_feats))

            pooled_dictionary[key] = np.concatenate(feats)

        return pooled_dictionary, number_blocks

    def _layer_order_indices(self) -> list[int]:
        """Return flattened Fock-basis state indices ordered by excitation shells:
        (0,0), (1,0), (1,1), (0,1), (2,0), (2,1), (2,2), (1,2), (0,2), ...
        """
        idxs = []
        N = self.meas_max + 1
        for n in range(self.meas_max + 1):
            for j in range(0, n + 1):
                idxs.append(n * N + j)
            for i in range(n - 1, -1, -1):
                idxs.append(i * N + n)
        assert len(idxs) == N * N and len(set(idxs)) == N * N
        return idxs

    def run(self,
            fX_training: dict[Any, np.ndarray],
            training_y: dict[Any, float],
            fX_test: dict[Any, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list]:
        """Apply statistical pooling, select nested neuron subsets, train the linear
        readout weights via the Moore-Penrose pseudoinverse and return continuous
        predictions on the test set.

        Parameters
        ----------
        fX_training : dict[Any, np.ndarray]
            Training reservoir trajectories.
        training_y : dict[Any, float]
            Training target values.
        fX_test : dict[Any, np.ndarray]
            Test reservoir trajectories.

        Returns
        -------
        predictions : dict[str, np.ndarray]
            Continuous linear readout predictions for each neuron count.
        weights : dict[str, np.ndarray]
            Trained linear readout weight vectors W for each neuron count.
        test_keys : list
            Test-sample keys in the row order of every prediction vector.
        """
        fX_training_pool, num_blocks = self._apply_pooling(fX_training)
        fX_test_pool, _ = self._apply_pooling(fX_test)

        keys_sorted_tr = sorted(fX_training_pool.keys())
        fX_tr_nodict = np.vstack([fX_training_pool[k] for k in keys_sorted_tr])
        training_y_nodict = np.array([training_y[k] for k in keys_sorted_tr])

        keys_sorted_te = sorted(fX_test_pool.keys())
        fX_te_nodict = np.vstack([fX_test_pool[k] for k in keys_sorted_te])

        max_neurons = (self.meas_max + 1) ** 2
        base_order = self._layer_order_indices()

        predictions = {}
        weights = {}

        for neurons in self.neurons_list:
            base = base_order[:neurons]

            cols = []
            for k in range(num_blocks):
                cols.extend([idx + k * max_neurons for idx in base])
            cols = np.array(cols, dtype=int)

            fX_tr_cut = fX_tr_nodict[:, cols]
            fX_te_cut = fX_te_nodict[:, cols]

            # Moore-Penrose linear readout
            W = np.linalg.pinv(fX_tr_cut) @ training_y_nodict
            predicted_y = fX_te_cut @ W

            key_name = f"{neurons}_neurons"
            predictions[key_name] = predicted_y
            weights[key_name] = W

        return predictions, weights, keys_sorted_te
