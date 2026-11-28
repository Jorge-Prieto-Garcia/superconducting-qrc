"""Abstract base class for the training and test dataset generators."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseDataGenerator(ABC):

    def __init__(self, rng: np.random.Generator | None = None, seed: int | None = None):
        """Initialize the random number generator.

        If ``rng`` is given, it is used directly. Otherwise, if ``seed`` is given, a
        generator ``np.random.default_rng(seed)`` is created. If neither is given, an
        unseeded generator is created.
        """
        if rng is not None:
            self.rng = rng
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng()

    def run(self,
            train: bool = True,
            trainparams: dict | None = None,
            test: bool = True,
            testparams: dict | None = None):
        """Generate the requested datasets.

        Returns
        -------
        (train_result, test_result), where
            train_result = (X_train, y_train, train_length) or None
            test_result  = (X_test,  y_test,  test_length)  or None
        """

        train_result = None
        test_result = None

        if train:
            if trainparams is None:
                raise ValueError("trainparams cannot be None if train=True.")
            X_train, y_train, train_length = self._create_train_dataset(trainparams)
            train_result = (X_train, y_train, train_length)

        if test:
            if testparams is None:
                raise ValueError("testparams cannot be None if test=True.")
            X_test, y_test, test_length = self._create_test_dataset(testparams)
            test_result = (X_test, y_test, test_length)

        return train_result, test_result

    # -------- Methods to be implemented by subclasses --------

    @abstractmethod
    def _create_train_dataset(self, trainparams: dict):
        """Return ``X_train, y_train, train_length``."""
        ...

    @abstractmethod
    def _create_test_dataset(self, testparams: dict):
        """Return ``X_test, y_test, test_length``."""
        ...
