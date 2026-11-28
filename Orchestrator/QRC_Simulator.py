"""Reservoir simulation stage: dataset generation and quantum reservoir evolution."""

from __future__ import annotations

import h5py

import IO.ReadWrite as RW


def run_qrc_experiment(
    model_class: type,
    model_params: dict,
    generator_class: type,
    trainparams: dict,
    testparams: dict,
    training: bool,
    test: bool,
    timeInterval: float,
    timeResolution: int,
    train_path: str,
    test_path: str,
    reset_rho: bool = False,
    seed: int | None = None
) -> None:
    """Generate the requested datasets, drive the quantum reservoir with them and
    store the inputs, targets and reservoir populations in HDF5 files.

    Parameters
    ----------
    model_class : type
        Quantum reservoir model class (e.g. ``BHModel``).
    model_params : dict
        Keyword arguments of ``model_class``. See ``QRC.py`` for the values used in
        the paper, e.g.
        {
            "Ndim": 6,
            "wA": 10e9,
            "wB": 9e9,
            "g": 4e8,
            "uA": 6e8,
            "uB": 6e8,
            "kA": 500e6,
            "kB": 500e6,
            "eA_scale": ...,
            "eB_scale": ...,
            "meas_max": 5,
            "contrarrotating": False,
        }
    generator_class : type
        Dataset generator class (subclass of ``BaseDataGenerator``).
    trainparams, testparams : dict
        Parameters of the training and test datasets.
    training, test : bool
        Whether to generate and simulate the training and/or test datasets.
    timeInterval : float
        Duration (in ns) during which each input value is applied.
    timeResolution : int
        Number of time steps of the solver output per input interval.
    train_path, test_path : str
        Output HDF5 files.
    reset_rho : bool
        If True, the reservoir is reset to its ground state before every input value.
    seed : int, optional
        Seed of the dataset generator.
    """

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
