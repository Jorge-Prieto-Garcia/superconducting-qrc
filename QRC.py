"""Command-line entry point for the quantum reservoir simulations.

Usage:
    python QRC.py <task> <mode> <seed> <data_per_sample> <n_distr> [n_reps]

Example:
    python QRC.py garch train 12345 100 250
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from Orchestrator.QRC_Simulator import run_qrc_experiment

import DataGenerators.DistrisGenerator as DG
import DataGenerators.GarchGenerator as GG
import DataGenerators.TStudentGenerator as TG

from QuantumModel.BHModel import BHModel


# ============================================================
# ARGUMENT PARSING
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified runner of the QRC experiments."
    )

    parser.add_argument(
        "task",
        choices=["nvsl", "garch", "tstudent"],
        help="Task to run: Normal vs. Laplace ('nvsl'), GARCH(1,1) ('garch') "
             "or Student-t ('tstudent')."
    )
    parser.add_argument(
        "mode",
        choices=["train", "test"],
        help="Dataset to generate and simulate: train or test."
    )
    parser.add_argument(
        "seed",
        type=int,
        help="Random seed (integer)."
    )
    parser.add_argument(
        "data_per_sample",
        type=int,
        help="Number of data points per sequence (T)."
    )
    parser.add_argument(
        "n_distr",
        type=int,
        help="Number of sequences (test sets of all tasks and GARCH training set) "
             "or number of nu grid points (Student-t training set)."
    )
    parser.add_argument(
        "n_reps",
        type=int,
        nargs="?",
        default=1,
        help="Number of repetitions of each grid configuration in the training sets "
             "of the Normal vs. Laplace and Student-t tasks (default: 1)."
    )

    return parser.parse_args()


def mode_to_flags(mode: str) -> tuple[bool, bool]:
    if mode == "train":
        return True, False
    elif mode == "test":
        return False, True
    else:
        raise ValueError(f"Unknown mode: {mode}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    args = parse_args()
    task = args.task

    # ---------------- Train / test flags ----------------
    training, test = mode_to_flags(args.mode)
    seed = args.seed

    T = args.data_per_sample   # data points per sequence
    N = args.n_distr           # number of sequences / nu grid points
    n_reps = args.n_reps       # repetitions per grid configuration

    # ---------------- Reservoir model (common to all tasks) ----------------
    model_class = BHModel
    Ndim = 6

    # Decay rates: k = 500 us^-1, i.e. kA = kB = 500e6 s^-1
    k = 500
    kA = k * 1e6
    kB = k * 1e6

    # Drive scale common to all tasks (up to a task-dependent factor)
    base_eA = 1.2e6
    base_eB = 1.2e6

    base_eA /= 3
    base_eB /= 3

    base_eA *= np.sqrt((20e6) / kA)
    base_eB *= np.sqrt((20e6) / kB)

    # Task-dependent drive factor. The resulting drive amplitude
    # e_scale * sqrt(2 k) is 3.8 GHz (nvsl), 1.9 GHz (garch) and 1.0 GHz (tstudent).
    if task == "nvsl":
        e_factor = 1.5
    elif task == "garch":
        e_factor = 0.75
    elif task == "tstudent":
        e_factor = 0.4
    else:
        raise ValueError(f"Unknown task: {task}")

    eA = base_eA * e_factor
    eB = base_eB * e_factor

    model_params = {
        "Ndim": Ndim,
        "wA": 10e9,
        "wB": 9e9,
        "g": 4e8,
        "uA": 6e8,
        "uB": 6e8,
        "kA": kA,
        "kB": kB,
        "eA_scale": eA,
        "eB_scale": eB,
        "meas_max": Ndim - 1,
        "contrarrotating": False,
    }

    reset_rho = False

    # ---------------- Time discretization (common to all tasks) ----------------
    timeInterval = 6.25      # ns per input value
    timeResolution = 300

    # ------------------------------------------------------------
    # TASK-SPECIFIC SETTINGS
    # ------------------------------------------------------------

    if task == "nvsl":
        # ========== Normal vs. Laplace ==========
        EXPERIMENT_NAME = "NvsL"

        trainparams = {
            "n_samples": T,
            "n_reps": n_reps,
            "decimals": 4,
            "norm_params": {
                "desv_min": 0.1,
                "desv_max": 0.7,
                "desv_step": 0.1,
                "mu_min": 1.0,
                "mu_max": 2.0,
                "mu_step_factor": 0.3,
            },
            "laplace_params": {
                "b_min": 0.1,
                "b_max": 0.7,
                "b_step": 0.1,
                "mu_min": 1.0,
                "mu_max": 2.0,
                "mu_step_factor": 0.3,
            },
        }

        testparams = {
            "numberOfDistributions": N,
            "n_samples": T,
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

        train_base_dir = os.path.join("TrainingData", EXPERIMENT_NAME)
        test_base_dir = os.path.join("TestData", EXPERIMENT_NAME)
        os.makedirs(train_base_dir, exist_ok=True)
        os.makedirs(test_base_dir, exist_ok=True)

        tr_filename = (
            f"tr_NvsL_k={int(k)}_eps={e_factor}_T={trainparams['n_samples']}"
            f"_reps={trainparams['n_reps']}_seed={seed}.h5"
        )
        te_filename = (
            f"te_NvsL_k={int(k)}_eps={e_factor}_T={testparams['n_samples']}"
            f"_N={testparams['numberOfDistributions']}_seed={seed}.h5"
        )

        tr_path = os.path.join(train_base_dir, tr_filename)
        te_path = os.path.join(test_base_dir, te_filename)

        generator_class = DG.DistrisGenerator

    elif task == "garch":
        # ========== GARCH(1,1) ==========
        EXPERIMENT_NAME = "GARCH(1,1)"

        trainparams = {
            "n_series": N,
            "T_effective": T,
            "target_sigma2": 1.0,
            "alpha_min": 0.05,
            "alpha_max": 0.4,
            "regimes": {
                0: {"s_min": 0.2, "s_max": 0.6},
                1: {"s_min": 0.6, "s_max": 0.9},
                2: {"s_min": 0.9, "s_max": 0.99},
            },
            "decimals": 4,
        }
        trainparams["T_total"] = trainparams["T_effective"] + 300  # 300 burn-in steps

        testparams = {
            "n_series": N,
            "T_effective": T,
            "target_sigma2": 1.0,
            "alpha_min": 0.05,
            "alpha_max": 0.4,
            "regimes": {
                0: {"s_min": 0.2, "s_max": 0.6},
                1: {"s_min": 0.6, "s_max": 0.9},
                2: {"s_min": 0.9, "s_max": 0.99},
            },
            "decimals": 4,
        }
        testparams["T_total"] = testparams["T_effective"] + 300  # 300 burn-in steps

        train_base_dir = os.path.join("TrainingData", EXPERIMENT_NAME)
        test_base_dir = os.path.join("TestData", EXPERIMENT_NAME)
        os.makedirs(train_base_dir, exist_ok=True)
        os.makedirs(test_base_dir, exist_ok=True)

        tr_filename = (
            f"tr_GARCH_k={int(k)}_eps={e_factor}_T={trainparams['T_effective']}"
            f"_N={trainparams['n_series']}_seed={seed}.h5"
        )
        te_filename = (
            f"te_GARCH_k={int(k)}_eps={e_factor}_T={testparams['T_effective']}"
            f"_N={testparams['n_series']}_seed={seed}.h5"
        )

        tr_path = os.path.join(train_base_dir, tr_filename)
        te_path = os.path.join(test_base_dir, te_filename)

        generator_class = GG.GarchGenerator

    elif task == "tstudent":
        # ========== Student-t ==========
        EXPERIMENT_NAME = "TStudent_nu"

        trainparams = {
            "nu_min": 1.0,
            "nu_max": 30.0,
            "numberOfNu": N,
            "data_per_sample": T,
            "numberOfReps": n_reps,
            "decimals": 4,
        }

        testparams = {
            "mins": {"nu": 1.0},
            "maxs": {"nu": 30.0},
            "numberOfNuTest": N,
            "nOfDataPerSampleTest": T,
            "decimals": 4,
        }

        train_base_dir = os.path.join("TrainingData", EXPERIMENT_NAME)
        test_base_dir = os.path.join("TestData", EXPERIMENT_NAME)
        os.makedirs(train_base_dir, exist_ok=True)
        os.makedirs(test_base_dir, exist_ok=True)

        tr_filename = (
            f"tr_tstudent_k={int(k)}_eps={e_factor}"
            f"_T={trainparams['data_per_sample']}_N={trainparams['numberOfNu']}"
            f"_reps={trainparams['numberOfReps']}_seed={seed}.h5"
        )
        tr_path = os.path.join(train_base_dir, tr_filename)

        te_filename = (
            f"te_tstudent_k={int(k)}_eps={e_factor}"
            f"_T={testparams['nOfDataPerSampleTest']}_N={testparams['numberOfNuTest']}_seed={seed}.h5"
        )
        te_path = os.path.join(test_base_dir, te_filename)

        generator_class = TG.TStudentGenerator

    else:
        raise ValueError(f"Unknown task: {task}")

    # =======================================================
    # SIMULATION
    # =======================================================

    run_qrc_experiment(
        model_class=model_class,
        model_params=model_params,
        generator_class=generator_class,
        trainparams=trainparams,
        testparams=testparams,
        training=training,
        test=test,
        timeInterval=timeInterval,
        timeResolution=timeResolution,
        train_path=tr_path,
        test_path=te_path,
        reset_rho=reset_rho,
        seed=seed,
    )


if __name__ == "__main__":
    main()
