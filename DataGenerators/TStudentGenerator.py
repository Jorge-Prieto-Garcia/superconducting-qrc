"""Dataset generator for the Student-t degrees-of-freedom regression task."""

from __future__ import annotations

import numpy as np

from .BaseGenerator import BaseDataGenerator


def make_grid_nu_uniform_inv(nu_min: float, nu_max: float, numberOfNu: int,
                             decimals: int = 4) -> np.ndarray:
    """Build a grid of nu values that is uniform in 1/nu.

    Returns
    -------
    nu_grid_sorted : np.ndarray of shape (numberOfNu,)
        Rounded nu values sorted in increasing order.
    """
    if nu_min <= 0:
        raise ValueError("nu_min must be positive.")
    if nu_max <= nu_min:
        raise ValueError("nu_max must be larger than nu_min.")

    inv_min = 1.0 / nu_max
    inv_max = 1.0 / nu_min

    # Uniform grid in 1/nu
    inv_grid = np.linspace(inv_min, inv_max, numberOfNu)
    nu_grid = 1.0 / inv_grid

    nu_grid = np.round(nu_grid, decimals)
    nu_grid_sorted = np.sort(nu_grid)

    return nu_grid_sorted


def createDataSet_train(nu_values, data_per_sample: int, numberOfReps: int = 1,
                        decimals: int = 4, rng: np.random.Generator | None = None):
    """Generate the training dataset.

    Parameters
    ----------
    nu_values : array_like
        Values of nu (e.g. the output of ``make_grid_nu_uniform_inv``).
    data_per_sample : int
        Number of data points per sequence.
    numberOfReps : int
        Number of independent sequences per value of nu.

    Returns
    -------
    dataset : dict[str, np.ndarray]
    target : dict[str, float]
        Target 1/nu of each sequence.
    total_length : int
        Total number of generated data points.
    """
    if rng is None:
        rng = np.random.default_rng()

    nus = np.asarray(nu_values, dtype=float).ravel()

    dataset = {}
    target = {}
    total_length = 0

    for i, nu in enumerate(nus):
        if nu <= 0:
            raise ValueError(f"nu must be > 0; found nu={nu} at index {i}.")

        inv_nu = 1.0 / nu

        for rep in range(numberOfReps):
            x = rng.standard_t(df=nu, size=int(data_per_sample)).astype(float)

            key = f"nu_{nu:.{decimals}f}_rep_{rep}"
            dataset[key] = x
            target[key] = float(np.round(inv_nu, decimals))

            total_length += len(x)

    return dataset, target, total_length


def createDataSet_test(mins: dict, maxs: dict, numberOfNuTest: int, nOfDataPerSampleTest: int,
                       decimals: int = 4, rng: np.random.Generator | None = None):
    """Generate the test dataset, with 1/nu drawn uniformly at random.

    ``mins`` and ``maxs`` must contain at least the key ``'nu'``.
    """
    nu_min = float(mins.get('nu'))
    nu_max = float(maxs.get('nu'))
    if nu_min <= 0:
        raise ValueError("mins['nu'] must be > 0.")
    if nu_max <= nu_min:
        raise ValueError("maxs['nu'] must be larger than mins['nu'].")

    if rng is None:
        rng = np.random.default_rng()

    inv_min = 1.0 / nu_max
    inv_max = 1.0 / nu_min

    # Uniform sampling in 1/nu
    inv_samples = rng.uniform(low=inv_min, high=inv_max, size=numberOfNuTest)
    nu_samples = 1.0 / inv_samples

    test_x = {}
    test_y = {}
    total_test_length = 0

    for idx, nu in enumerate(nu_samples):
        x = rng.standard_t(df=nu, size=int(nOfDataPerSampleTest)).astype(float)
        inv_nu = 1.0 / nu

        key = f"nu_{nu:.{decimals}f}_rep_0"
        test_x[key] = x
        test_y[key] = float(np.round(inv_nu, decimals))

        total_test_length += len(x)

    return test_x, test_y, total_test_length


class TStudentGenerator(BaseDataGenerator):

    def _create_train_dataset(self, trainparams: dict):
        """Generate the training dataset.

        Expected ``trainparams`` (example):
        {
            "nu_min": 1.0,
            "nu_max": 30.0,
            "numberOfNu": 100,
            "data_per_sample": 100,
            "numberOfReps": 10,
            "decimals": 4
        }

        Returns ``X_train``, ``y_train`` (target 1/nu) and the total number of data points.
        """
        nu_min = trainparams["nu_min"]
        nu_max = trainparams["nu_max"]
        numberOfNu = trainparams["numberOfNu"]
        data_per_sample = trainparams["data_per_sample"]

        numberOfReps = trainparams.get("numberOfReps", 1)
        decimals = trainparams.get("decimals", 4)

        nu_grid = make_grid_nu_uniform_inv(
            nu_min=nu_min,
            nu_max=nu_max,
            numberOfNu=numberOfNu,
            decimals=decimals
        )

        dataset, target, total_length = createDataSet_train(
            nu_values=nu_grid,
            data_per_sample=data_per_sample,
            numberOfReps=numberOfReps,
            decimals=decimals,
            rng=self.rng
        )

        return dataset, target, total_length

    def _create_test_dataset(self, testparams: dict):
        """Generate the test dataset.

        Expected ``testparams`` (example):
        {
            "mins": {"nu": 1.0},
            "maxs": {"nu": 30.0},
            "numberOfNuTest": 1000,
            "nOfDataPerSampleTest": 100,
            "decimals": 4
        }

        Returns ``X_test``, ``y_test`` (target 1/nu) and the total number of data points.
        """
        mins = testparams["mins"]
        maxs = testparams["maxs"]
        numberOfNuTest = testparams["numberOfNuTest"]
        nOfDataPerSampleTest = testparams["nOfDataPerSampleTest"]
        decimals = testparams.get("decimals", 4)

        test_x, test_y, total_test_length = createDataSet_test(
            mins=mins,
            maxs=maxs,
            numberOfNuTest=numberOfNuTest,
            nOfDataPerSampleTest=nOfDataPerSampleTest,
            decimals=decimals,
            rng=self.rng
        )

        return test_x, test_y, total_test_length
