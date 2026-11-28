"""Base class for the quantum reservoir models and robust master-equation solver."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import h5py
import numpy as np
import qutip as q

from IO.ReadWrite import H5IO


def safe_mesolve(H_full: q.Qobj,
                 rho: q.Qobj,
                 inputTimes: np.ndarray,
                 c_ops: list[q.Qobj],
                 args: dict,
                 max_retries: int = 4,
                 save_partial_path: str | None = None,
                 partial_data: Any = None):
    """Solve the Lindblad master equation, retrying with tighter solver settings on failure.

    If every attempt fails and ``save_partial_path`` is given, ``partial_data`` is
    written to that HDF5 file before raising.
    """
    nsteps_list = [10000, 20000, 50000, 100000]
    atol_list = [1e-8, 1e-8, 1e-9, 1e-10]
    rtol_list = [1e-6, 1e-6, 1e-7, 1e-8]

    for attempt in range(max_retries):

        opts = {
            "nsteps": nsteps_list[min(attempt, 3)],
            "atol": atol_list[min(attempt, 3)],
            "rtol": rtol_list[min(attempt, 3)],
        }

        try:
            return q.mesolve(
                H_full,
                rho,
                inputTimes,
                c_ops,
                args=args,
                options=opts
            )

        except Exception as e:
            print(f"mesolve failed on attempt {attempt + 1}: {e}")

    print("All mesolve attempts failed.")

    if save_partial_path and partial_data is not None:
        print(f"Saving partial data to {save_partial_path}")
        with h5py.File(save_partial_path, "w") as f:
            H5IO.write_pickle(f, "partial_data", partial_data)

    raise RuntimeError("mesolve failed after all retries.")


class QuantumModelBase(ABC):
    """Abstract two-mode bosonic reservoir with Fock-space cutoff ``Ndim``.

    Subclasses must implement:
        - ``build_hamiltonian(eA_value, eB_value)``
        - ``get_c_ops()``
    """

    def __init__(self, Ndim: int, meas_max: int | None = None):
        self.Ndim = Ndim
        self.meas_max = meas_max if meas_max is not None else Ndim - 1

        self.basisA = [q.basis(Ndim, i) for i in range(Ndim)]
        self.basisB = [q.basis(Ndim, i) for i in range(Ndim)]

        self.a = q.tensor(q.destroy(Ndim), q.identity(Ndim))
        self.b = q.tensor(q.identity(Ndim), q.destroy(Ndim))
        self.a_dag = self.a.dag()
        self.b_dag = self.b.dag()

        self.Na = q.tensor(q.num(Ndim), q.identity(Ndim))
        self.Nb = q.tensor(q.identity(Ndim), q.num(Ndim))

        self.groundState = q.tensor(self.basisA[0], self.basisB[0])

    @abstractmethod
    def build_hamiltonian(self, eA_value: float, eB_value: float) -> q.Qobj:
        """Return the full Hamiltonian for the given input amplitudes."""
        pass

    @abstractmethod
    def get_c_ops(self) -> list[q.Qobj]:
        """Return the collapse operators of the model."""
        pass

    def run(self,
            input_dicci: dict[str, np.ndarray],
            total_length: int,
            timeInterval: float,
            resolution: int,
            reset_rho: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Drive the reservoir with each input sequence and record Fock-state populations.

        For every sequence the reservoir starts in the ground state. Each input value
        is held for ``timeInterval`` ns, after which the populations of the states
        |i1, i2> with 0 <= i1, i2 <= meas_max are recorded.

        Returns
        -------
        inputTimes_final : np.ndarray
            End time (in s) of each input step.
        reservoirOutput : dict[str, np.ndarray]
            Mapping from sequence key to an array of shape
            (sequence length, (meas_max + 1) ** 2) with the recorded populations.
        """
        max_neurons = (self.meas_max + 1) ** 2
        reservoirOutput = {}

        index = 0
        next_percent = 0.001

        for key in input_dicci:

            rho = self.groundState * self.groundState.dag()

            eA_arr = np.array(input_dicci[key])
            eB_arr = np.array(input_dicci[key])

            reservoirOutput[key] = np.zeros((len(eA_arr), max_neurons))

            for j in range(len(eA_arr)):

                if reset_rho:
                    rho = self.groundState * self.groundState.dag()

                inputTimes = np.linspace(0, timeInterval, resolution + 1) * 1e-9

                H_full = self.build_hamiltonian(eA_arr[j], eB_arr[j])

                result = safe_mesolve(
                    H_full, rho, inputTimes,
                    self.get_c_ops(),
                    args={},
                    save_partial_path="partial_results.h5",
                    partial_data=reservoirOutput,
                )

                index += 1
                progress = index / total_length
                if progress >= next_percent:
                    percent_to_print = round(next_percent * 100, 1)
                    print(f"{percent_to_print:.1f}% completed...")
                    next_percent += 0.001  # progress is reported in steps of 0.1 %

                state = result.states[-1]
                state = state / state.norm()

                reservoir_line = []
                for i1 in range(self.meas_max + 1):
                    for i2 in range(self.meas_max + 1):
                        p = np.real(q.expect(state, q.tensor(self.basisA[i1], self.basisB[i2])))
                        reservoir_line.append(p)

                reservoirOutput[key][j] = reservoir_line

                if not reset_rho:
                    rho = state

        inputTimes_final = np.array([(i + 1) * timeInterval * 1e-9 for i in range(total_length)])
        return inputTimes_final, reservoirOutput
