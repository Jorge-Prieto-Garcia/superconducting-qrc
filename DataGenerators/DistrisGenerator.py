"""Dataset generator for the distribution-discrimination task (Normal, Laplace and,
optionally, exponential distributions)."""

from __future__ import annotations

import numpy as np

from .BaseGenerator import BaseDataGenerator

# Distribution labels: 0 = Normal, 1 = exponential, -1 = Laplace


def generate_sweep_normals(desv_min: float = 0.1, desv_max: float = 0.7, desv_step: float = 0.1,
                           mu_min: float = 1.0, mu_max: float = 2.0,
                           mu_step_factor: float = 0.3) -> list[tuple[int, list[float]]]:
    """Return a grid of Normal distributions as a list of (0, [mu, sigma]).

    For each sigma, mu is swept with step ``mu_step_factor * sigma``.
    """
    distributions = []
    sigma_values = np.arange(desv_min, desv_max + 1e-8, desv_step)
    for sigma in sigma_values:
        mu_step = mu_step_factor * sigma
        mu_values = np.arange(mu_min, mu_max + 1e-8, mu_step)
        for mu in mu_values:
            distributions.append((0, [mu, sigma]))
    return distributions


def generate_sweep_exponentials(mean_min: float = 0.5, mean_max: float = 2.0,
                                step: float = 0.1) -> list[tuple[int, list[float]]]:
    """Return a grid of exponential distributions as a list of (1, [mean])."""
    dist_list = []
    means = np.arange(mean_min, mean_max + step, step)
    for m in means:
        dist_list.append((1, [m]))
    return dist_list


def generate_sweep_laplace(b_min: float = 0.1, b_max: float = 0.7, b_step: float = 0.1,
                           mu_min: float = 1.0, mu_max: float = 2.0,
                           mu_step_factor: float = 0.3) -> list[tuple[int, list[float]]]:
    """Return a grid of Laplace distributions as a list of (-1, [mu, b]).

    For each b, mu is swept with step ``mu_step_factor * b``.
    """
    distributions = []
    b_values = np.arange(b_min, b_max + 1e-8, b_step)
    for b in b_values:
        mu_step = mu_step_factor * b
        mu_values = np.arange(mu_min, mu_max + 1e-8, mu_step)
        for mu in mu_values:
            distributions.append((-1, [mu, b]))
    return distributions


def createDataSet_train_dict(distrs_list: list[tuple[int, list[float]]],
                             numberOfSamples: int,
                             rng: np.random.Generator | None = None,
                             decimals: int = 4):
    """Draw one sequence of ``numberOfSamples`` points from each distribution in ``distrs_list``.

    Returns
    -------
    dataset : dict[str, np.ndarray]
    target : dict[str, int]
        Distribution label (0, 1 or -1) of each sequence.
    total_length : int
        Total number of generated data points.
    """
    if rng is None:
        rng = np.random.default_rng()

    dataset = {}
    target = {}
    total_length = 0

    for idx, (dist_type, params) in enumerate(distrs_list):
        if dist_type == 0:
            mu, sigma = params
            samples = rng.normal(loc=mu, scale=sigma, size=numberOfSamples)
            key = (
                f"normal_mu_{mu:.{decimals}f}"
                f"_sigma_{sigma:.{decimals}f}"
                f"_idx_{idx}"
            )
        elif dist_type == 1:
            (mean,) = params
            samples = rng.exponential(scale=mean, size=numberOfSamples)
            key = (
                f"exp_mean_{mean:.{decimals}f}"
                f"_idx_{idx}"
            )
        elif dist_type == -1:
            mu, b = params
            samples = rng.laplace(loc=mu, scale=b, size=numberOfSamples)
            key = (
                f"laplace_mu_{mu:.{decimals}f}"
                f"_b_{b:.{decimals}f}"
                f"_idx_{idx}"
            )
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}")

        samples = samples.astype(float)

        dataset[key] = samples
        target[key] = dist_type
        total_length += len(samples)

    return dataset, target, total_length


def createDataSet_test_dict(numberOfDistributions: int, numberOfSamples: int,
                            normal_mean_min: float, normal_mean_max: float,
                            normal_desv_min: float, normal_desv_max: float,
                            exp_mean_min: float, exp_mean_max: float,
                            laplace_mean_min: float, laplace_b_min: float,
                            laplace_mean_max: float, laplace_b_max: float,
                            distrs: list[int], rng: np.random.Generator | None = None,
                            decimals: int = 4):
    """Generate the test dataset.

    The distribution type of each sequence is drawn uniformly from ``distrs``
    (e.g. [0, -1]) and its parameters uniformly within the given ranges.

    Returns ``dataset``, ``target`` (labels 0, 1 or -1) and the total number of data points.
    """
    if rng is None:
        rng = np.random.default_rng()

    data = rng.choice(distrs, size=numberOfDistributions)

    dataset = {}
    target = {}
    total_length = 0

    for idx, dist_type in enumerate(data):
        if dist_type == 0:
            normal_mean = rng.uniform(normal_mean_min, normal_mean_max)
            normal_desv = rng.uniform(normal_desv_min, normal_desv_max)
            samples = rng.normal(
                loc=normal_mean,
                scale=normal_desv,
                size=numberOfSamples
            )
            key = (
                f"normal_mu_{normal_mean:.{decimals}f}"
                f"_sigma_{normal_desv:.{decimals}f}"
                f"_idx_{idx}"
            )

        elif dist_type == 1:
            exp_mean = rng.uniform(exp_mean_min, exp_mean_max)
            samples = rng.exponential(scale=exp_mean, size=numberOfSamples)
            key = (
                f"exp_mean_{exp_mean:.{decimals}f}"
                f"_idx_{idx}"
            )

        elif dist_type == -1:
            laplace_mean = rng.uniform(laplace_mean_min, laplace_mean_max)
            laplace_b = rng.uniform(laplace_b_min, laplace_b_max)
            samples = rng.laplace(
                loc=laplace_mean,
                scale=laplace_b,
                size=numberOfSamples
            )
            key = (
                f"laplace_mu_{laplace_mean:.{decimals}f}"
                f"_b_{laplace_b:.{decimals}f}"
                f"_idx_{idx}"
            )

        else:
            raise ValueError(f"Unknown distribution type: {dist_type}")

        samples = samples.astype(float)

        dataset[key] = samples
        target[key] = dist_type
        total_length += len(samples)

    return dataset, target, total_length


class DistrisGenerator(BaseDataGenerator):
    """Generator of datasets drawn from Normal, Laplace and exponential distributions.

    Returns dictionaries:
        X[key] = np.ndarray
        y[key] = label (0, 1 or -1)
    """

    def _create_train_dataset(self, trainparams: dict):
        """Generate the training dataset from a deterministic parameter grid.

        Example ``trainparams`` (each of ``norm_params``, ``exp_params`` and
        ``laplace_params`` is optional; omitted families are not generated):

        trainparams = {
            "n_samples": 100,
            "n_reps": 15,
            "decimals": 4,
            "norm_params": {
                "desv_min": 0.1,
                "desv_max": 0.7,
                "desv_step": 0.1,
                "mu_min": 1.0,
                "mu_max": 2.0,
                "mu_step_factor": 0.3,
            },
            "exp_params": {
                "mean_min": 0.5,
                "mean_max": 2.0,
                "step": 0.1,
            },
            "laplace_params": {
                "b_min": 0.1,
                "b_max": 0.7,
                "b_step": 0.1,
                "mu_min": 1.0,
                "mu_max": 2.0,
                "mu_step_factor": 0.3,
            }
        }
        """
        n_samples = trainparams["n_samples"]
        n_reps = trainparams.get("n_reps", 1)
        decimals = trainparams.get("decimals", 4)

        distrs_list = []

        norm_cfg = trainparams.get("norm_params", None)
        if norm_cfg is not None:
            distrs_list += generate_sweep_normals(
                desv_min=norm_cfg.get("desv_min", 0.1),
                desv_max=norm_cfg.get("desv_max", 0.7),
                desv_step=norm_cfg.get("desv_step", 0.1),
                mu_min=norm_cfg.get("mu_min", 1.0),
                mu_max=norm_cfg.get("mu_max", 2.0),
                mu_step_factor=norm_cfg.get("mu_step_factor", 0.3),
            )

        exp_cfg = trainparams.get("exp_params", None)
        if exp_cfg is not None:
            distrs_list += generate_sweep_exponentials(
                mean_min=exp_cfg.get("mean_min", 0.5),
                mean_max=exp_cfg.get("mean_max", 2.0),
                step=exp_cfg.get("step", 0.1),
            )

        lap_cfg = trainparams.get("laplace_params", None)
        if lap_cfg is not None:
            distrs_list += generate_sweep_laplace(
                b_min=lap_cfg.get("b_min", 0.1),
                b_max=lap_cfg.get("b_max", 0.7),
                b_step=lap_cfg.get("b_step", 0.1),
                mu_min=lap_cfg.get("mu_min", 1.0),
                mu_max=lap_cfg.get("mu_max", 2.0),
                mu_step_factor=lap_cfg.get("mu_step_factor", 0.3),
            )

        if not distrs_list:
            raise ValueError("No distribution family has been specified in trainparams.")

        rng = self.rng

        # Training dataset with 'n_reps' repetitions of each grid configuration
        if n_reps == 1:
            X_train, y_train, train_length = createDataSet_train_dict(
                distrs_list=distrs_list,
                numberOfSamples=n_samples,
                rng=rng,
                decimals=decimals,
            )
            return X_train, y_train, train_length

        # For n_reps > 1 the keys are tagged with the repetition index
        X_train_total = {}
        y_train_total = {}
        total_length = 0

        for rep in range(n_reps):
            X_rep, y_rep, length_rep = createDataSet_train_dict(
                distrs_list=distrs_list,
                numberOfSamples=n_samples,
                rng=rng,
                decimals=decimals,
            )
            for key, arr in X_rep.items():
                new_key = f"{key}_rep{rep}"
                X_train_total[new_key] = arr
                y_train_total[new_key] = y_rep[key]
            total_length += length_rep

        return X_train_total, y_train_total, total_length

    def _create_test_dataset(self, testparams: dict):
        """Generate the test dataset with distribution parameters drawn uniformly at random.

        Example ``testparams`` (all keys are required, also for families not listed
        in ``distrs``):

        testparams = {
            "numberOfDistributions": 1000,
            "n_samples": 100,
            "normal_mean_min": 1.0,
            "normal_mean_max": 2.0,
            "normal_desv_min": 0.1,
            "normal_desv_max": 0.7,
            "exp_mean_min": 0.5,
            "exp_mean_max": 2.0,
            "laplace_mean_min": 1.0,
            "laplace_mean_max": 2.0,
            "laplace_b_min": 0.1,
            "laplace_b_max": 0.7,
            "distrs": [-1, 0],
            "decimals": 4,
        }
        """
        X_test, y_test, test_length = createDataSet_test_dict(
            numberOfDistributions=testparams["numberOfDistributions"],
            numberOfSamples=testparams["n_samples"],
            normal_mean_min=testparams["normal_mean_min"],
            normal_mean_max=testparams["normal_mean_max"],
            normal_desv_min=testparams["normal_desv_min"],
            normal_desv_max=testparams["normal_desv_max"],
            exp_mean_min=testparams["exp_mean_min"],
            exp_mean_max=testparams["exp_mean_max"],
            laplace_mean_min=testparams["laplace_mean_min"],
            laplace_b_min=testparams["laplace_b_min"],
            laplace_mean_max=testparams["laplace_mean_max"],
            laplace_b_max=testparams["laplace_b_max"],
            distrs=testparams["distrs"],
            decimals=testparams.get("decimals", 4),
            rng=self.rng,
        )

        return X_test, y_test, test_length
