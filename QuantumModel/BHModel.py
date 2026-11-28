"""Driven-dissipative two-mode Bose-Hubbard reservoir."""

from __future__ import annotations

import numpy as np
import qutip as q

from .QuantumModelBase import QuantumModelBase


class BHModel(QuantumModelBase):
    """Two-mode Bose-Hubbard model with a coherent drive and, optionally, the
    counter-rotating coupling term.

    H_0            = wA a^dag a + wB b^dag b + g (a^dag b + a b^dag)
    H_BH           = (uA/2) Na (Na + 1) + (uB/2) Nb (Nb + 1)
    H_drive(eA,eB) = i eA sqrt(2 kA) (a - a^dag) + i eB sqrt(2 kB) (b - b^dag)

    The full Hamiltonian is H = H_0 + H_drive - H_BH (+ H_counter-rotating if enabled).
    """

    def __init__(self,
                 Ndim: int,
                 wA: float, wB: float,
                 g: float,
                 uA: float, uB: float,
                 kA: float, kB: float,
                 eA_scale: float,
                 eB_scale: float,
                 meas_max: int | None = None,
                 contrarrotating: bool = False):
        super().__init__(Ndim, meas_max)

        self.wA = wA
        self.wB = wB
        self.g = g
        self.uA = uA
        self.uB = uB
        self.kA = kA
        self.kB = kB

        self.contrarrotating = contrarrotating

        self.eA_scale = eA_scale
        self.eB_scale = eB_scale

    def _H_0(self) -> q.Qobj:
        return (self.wA * self.a_dag * self.a +
                self.wB * self.b_dag * self.b +
                self.g * (self.a_dag * self.b + self.a * self.b_dag))

    def _H_BH(self) -> q.Qobj:
        return (self.uA / 2) * self.Na * (self.Na + 1) + \
               (self.uB / 2) * self.Nb * (self.Nb + 1)

    def _H_contrarrot(self) -> q.Qobj:
        return self.g * (self.a_dag * self.b_dag + self.a * self.b)

    def _H_drive(self, eA_eff: float, eB_eff: float) -> q.Qobj:
        return (1j * eA_eff * np.sqrt(2 * self.kA) * (self.a - self.a_dag) +
                1j * eB_eff * np.sqrt(2 * self.kB) * (self.b - self.b_dag))

    def build_hamiltonian(self, eA_value: float, eB_value: float) -> q.Qobj:
        """Return the full Hamiltonian for the given input values.

        ``eA_value`` and ``eB_value`` are dimensionless input amplitudes; they are
        multiplied by ``eA_scale`` and ``eB_scale`` to obtain the physical drive amplitudes.
        """
        eA_eff = eA_value * self.eA_scale
        eB_eff = eB_value * self.eB_scale
        H = self._H_0() + self._H_drive(eA_eff, eB_eff) - self._H_BH()
        if self.contrarrotating:
            H += self._H_contrarrot()
        return H

    def get_c_ops(self) -> list[q.Qobj]:
        """Return the collapse operators sqrt(kA) a and sqrt(kB) b."""
        return [np.sqrt(self.kA) * self.a, np.sqrt(self.kB) * self.b]
