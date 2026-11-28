"""Full pipeline: dataset generation, reservoir simulation (or loading of stored
simulations) and linear readout."""

from __future__ import annotations

import h5py
import numpy as np

import IO.ReadWrite as RW


def run_qrc_experiment(
    model_class: type,
    model_params: dict,
    generator_class: type,
    regressor_class: type,
    trainparams: dict,
    testparams: dict,
    stats_flags: dict,
    training: bool,
    test: bool,
    timeInterval: float,
    timeResolution: int,
    train_path: str,
    test_path: str,
    regressor_kwargs: dict | None = None,
    reset_rho: bool = False,
    seed: int | None = None
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Run the full pipeline.

    - If ``training`` is True, the training dataset is generated, simulated and stored
      in ``train_path``; otherwise it is loaded from ``train_path``.
    - If ``test`` is True, the test dataset is generated, simulated and stored in
      ``test_path``; otherwise it is loaded from ``test_path``.
    - The linear readout is then trained and evaluated on the test set.

    Parameters
    ----------
    model_class : type
        Quantum reservoir model class (e.g. ``BHModel``).
    model_params : dict
        Keyword arguments of ``model_class`` (see ``QRC.py`` for the values used in the paper).
    generator_class : type
        Dataset generator class (subclass of ``BaseDataGenerator``).
    regressor_class : type
        Readout class (e.g. ``StatisticalRegression``).
    trainparams, testparams : dict
        Parameters of the training and test datasets.
    stats_flags : dict
        Statistical features used in the pooling (see ``StatisticalRegression``).
    training, test : bool
        Whether to generate (True) or load (False) each dataset.
    timeInterval : float
        Duration (in ns) during which each input value is applied.
    timeResolution : int
        Number of time steps of the solver output per input interval.
    train_path, test_path : str
        HDF5 files where the simulations are stored or from which they are loaded.
    regressor_kwargs : dict, optional
        Additional keyword arguments of ``regressor_class``.
    reset_rho : bool
        If True, the reservoir is reset to its ground state before every input value.
    seed : int, optional
        Seed of the dataset generator.

    Returns
    -------
    predictions : dict[str, np.ndarray]
        Continuous readout predictions on the test set for each neuron count.
    weights : dict[str, np.ndarray]
        Trained readout weights for each neuron count.
    test_targets : np.ndarray
        Test targets in the row order of the prediction vectors.
    """

    regressor_kwargs = regressor_kwargs or {}

    # ---------------- Quantum model ----------------
    qmodel = model_class(**model_params)

    # ---------------- Data generator ----------------
    gen = generator_class(seed=seed)

    train_result, test_result = gen.run(
        train=training,
        trainparams=trainparams,
        test=test,
        testparams=testparams,
    )

    # ---------------- Training data ----------------
    if training:
        training_x, training_y, training_length = train_result
        numberOfTrainingDistributions = len(training_y)

        timeList, fX_training = qmodel.run(
            training_x, training_length, timeInterval, timeResolution, reset_rho=reset_rho
        )

        print("Training reservoir simulation completed")

        with h5py.File(train_path, "w") as f:
            RW.H5IO.write_pickle(f, "training_x", training_x)
            RW.H5IO.write_pickle(f, "training_y", training_y)
            RW.H5IO.write_pickle(f, "fX_training", fX_training)
            RW.H5IO.write_array(f, "timeList", timeList)

            RW.H5IO.write_pickle(f, "trainparams", trainparams)
            RW.H5IO.write_pickle(f, "testparams", testparams)

            RW.H5IO.write_attr(f, "timeInterval", float(timeInterval))
            RW.H5IO.write_attr(f, "timeResolution", int(timeResolution))
            RW.H5IO.write_attr(
                f, "numberOfTrainingDistributions",
                int(numberOfTrainingDistributions)
            )

        print("Training data saved")

    else:
        with h5py.File(train_path, "r") as f:
            training_x = RW.H5IO.read_pickle(f, "training_x")
            training_y = RW.H5IO.read_pickle(f, "training_y")
            fX_training = RW.H5IO.read_pickle(f, "fX_training")
            timeList = RW.H5IO.read_array(f, "timeList")

            trainparams = RW.H5IO.read_pickle(f, "trainparams")
            timeInterval = RW.H5IO.read_attr(f, "timeInterval")
            timeResolution = RW.H5IO.read_attr(f, "timeResolution")
            numberOfTrainingDistributions = RW.H5IO.read_attr(
                f, "numberOfTrainingDistributions"
            )
        print("Training data loaded")

    # ---------------- Test data ----------------
    if test:
        test_x, test_y, test_length = test_result
        numberOfTestDistributions = len(test_y)

        timeList_test, fX_test = qmodel.run(
            test_x, test_length, timeInterval, timeResolution, reset_rho=reset_rho
        )

        print("Test reservoir simulation completed")

        with h5py.File(test_path, "w") as f:
            RW.H5IO.write_pickle(f, "test_x", test_x)
            RW.H5IO.write_pickle(f, "test_y", test_y)
            RW.H5IO.write_pickle(f, "fX_test", fX_test)
            RW.H5IO.write_array(f, "timeList", timeList_test)

            RW.H5IO.write_pickle(f, "trainparams", trainparams)
            RW.H5IO.write_pickle(f, "testparams", testparams)

            RW.H5IO.write_attr(f, "timeInterval", float(timeInterval))
            RW.H5IO.write_attr(f, "timeResolution", int(timeResolution))
            RW.H5IO.write_attr(
                f, "numberOfTestDistributions",
                int(numberOfTestDistributions)
            )

        print("Test data saved")

    else:
        with h5py.File(test_path, "r") as f:
            test_x = RW.H5IO.read_pickle(f, "test_x")
            test_y = RW.H5IO.read_pickle(f, "test_y")
            fX_test = RW.H5IO.read_pickle(f, "fX_test")
            timeList_test = RW.H5IO.read_array(f, "timeList")

            trainparams = RW.H5IO.read_pickle(f, "trainparams")
            testparams = RW.H5IO.read_pickle(f, "testparams")
            timeInterval = RW.H5IO.read_attr(f, "timeInterval")
            timeResolution = RW.H5IO.read_attr(f, "timeResolution")
            numberOfTestDistributions = RW.H5IO.read_attr(
                f, "numberOfTestDistributions"
            )
        print("Test data loaded")

    # ---------------- Readout ----------------
    regressor = regressor_class(stats_flags=stats_flags, **regressor_kwargs)
    predictions, weights, test_keys = regressor.run(fX_training, training_y, fX_test)
    test_targets = np.array([test_y[k] for k in test_keys])

    return predictions, weights, test_targets
