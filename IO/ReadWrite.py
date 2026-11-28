"""HDF5 input/output helpers."""

from __future__ import annotations

import pickle
from typing import Any

import h5py
import numpy as np


class H5IO:
    """Static helpers to store and retrieve different data types in HDF5 files."""

    # ---------- Arbitrary Python objects (dicts, lists, complex arrays, ...) ----------
    @staticmethod
    def write_pickle(f: h5py.File, name: str, obj: Any) -> None:
        """Store any pickle-serializable Python object."""
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        f.create_dataset(name, data=np.void(data))

    @staticmethod
    def read_pickle(f: h5py.File, name: str) -> Any:
        """Read an object stored with ``write_pickle``."""
        raw = f[name][()]
        return pickle.loads(raw.tobytes())

    # ---------- Simple attributes ----------
    @staticmethod
    def write_attr(f: h5py.File, name: str, value: int | float | str) -> None:
        """Store a simple attribute (int, float or str)."""
        f.attrs[name] = value

    @staticmethod
    def read_attr(f: h5py.File, name: str, default: Any = None) -> Any:
        """Read a simple attribute, returning ``default`` if it is absent."""
        return f.attrs[name] if name in f.attrs else default

    # ---------- Plain numerical arrays ----------
    @staticmethod
    def write_array(f: h5py.File, name: str, arr: Any) -> None:
        """Store a numerical array natively in HDF5 (no pickling).

        Accepts lists, tuples and NumPy arrays.
        """
        f.create_dataset(name, data=np.array(arr))

    @staticmethod
    def read_array(f: h5py.File, name: str) -> np.ndarray:
        """Read an array stored with ``write_array``."""
        return np.array(f[name][()])
