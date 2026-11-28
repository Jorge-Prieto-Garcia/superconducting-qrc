# Superconducting Quantum Reservoir Computing

Code accompanying the article

> J. J. Prieto-Garcia, A. G. del Pozo-Martin and M. Pino,
> *Superconducting Quantum Reservoir Computing for Statistical and Econometric Classification*,
> arXiv:2602.15474.

The reservoir is a driven-dissipative two-mode Bose-Hubbard model describing two
capacitively coupled superconducting islands. Its Lindblad dynamics is simulated with
QuTiP, the input data are encoded in the drive amplitude, and the populations of the
Fock states |i1, i2> are pooled over time and mapped to the target by a linear readout
trained with the Moore-Penrose pseudoinverse.

## Repository structure

```
QRC.py                          Command-line entry point (model parameters of the paper)
Orchestrator/
    QRC_Simulator.py            Dataset generation and reservoir simulation
    QRC_Orchestrator.py         Full pipeline: simulation (or loading) and linear readout
QuantumModel/
    QuantumModelBase.py         Base reservoir class and master-equation solver
    BHModel.py                  Two-mode Bose-Hubbard reservoir
DataGenerators/
    BaseGenerator.py            Base dataset generator
    DistrisGenerator.py         Normal vs. Laplace task
    TStudentGenerator.py        Student-t degrees-of-freedom task
    GarchGenerator.py           GARCH(1,1) persistence-regime task
StatisticalRegression/
    Regression.py               Statistical pooling and linear readout
IO/
    ReadWrite.py                HDF5 helpers
```

## Installation

Python >= 3.9 is required. The results of the article were obtained with the package
versions listed in `requirements.txt`:

```
pip install -r requirements.txt
```

All commands below must be run from the repository root.

## Usage

### 1. Reservoir simulation

```
python QRC.py <task> <mode> <seed> <T> <N> [n_reps]
```

- `task`: `nvsl` (Normal vs. Laplace), `tstudent` (Student-t) or `garch` (GARCH(1,1)).
- `mode`: `train` or `test`.
- `seed`: seed of the dataset generator.
- `T`: number of data points per sequence.
- `N`: number of sequences (test sets and GARCH training set) or number of grid
  points in 1/nu (Student-t training set). Not used by the `nvsl` training set,
  which is a fixed parameter grid.
- `n_reps`: repetitions of each grid configuration in the `nvsl` and `tstudent`
  training sets (default: 1).

Dataset sizes used in the article, for a given `T`:

```
python QRC.py nvsl     train <seed> <T> 0 15     # 180 grid configurations x 15 = 2700 sequences
python QRC.py nvsl     test  <seed> <T> 1000
python QRC.py tstudent train <seed> <T> 100 10   # 100 values of 1/nu x 10 = 1000 sequences
python QRC.py tstudent test  <seed> <T> 1000
python QRC.py garch    train <seed> <T> 1250
python QRC.py garch    test  <seed> <T> 1000
```

Use different seeds for the training and test sets. The inputs, targets and reservoir
populations are stored as HDF5 files in `TrainingData/<task>/` and `TestData/<task>/`.

### 2. Linear readout

For each sequence, the stored populations form an array of shape (T, 36). The readout
summarizes each population trajectory by temporal statistics (mean, variance and, for
GARCH, lagged autocorrelations), stacks the resulting feature vectors of all sequences
into a matrix F, trains the weights W = F_train^+ Y_train with the Moore-Penrose
pseudoinverse, and returns the continuous predictions Y_test = F_test W:

```python
import h5py
import numpy as np

from IO.ReadWrite import H5IO
from StatisticalRegression.Regression import StatisticalRegression

with h5py.File(train_path, "r") as f:
    fX_train = H5IO.read_pickle(f, "fX_training")
    y_train = H5IO.read_pickle(f, "training_y")

with h5py.File(test_path, "r") as f:
    fX_test = H5IO.read_pickle(f, "fX_test")
    y_test = H5IO.read_pickle(f, "test_y")

readout = StatisticalRegression(stats_flags={"mean": True, "variance": True},
                                neurons_list=[9])
predictions, weights, test_keys = readout.run(fX_train, y_train, fX_test)

y_pred = predictions["9_neurons"]
y_true = np.array([y_test[k] for k in test_keys])
```

Settings used in the article (nine neurons, i.e. the states |i1, i2> with
0 <= i1, i2 <= 2):

| Task | `stats_flags` |
|---|---|
| Normal vs. Laplace | `{"mean": True, "variance": True}` |
| Student-t | `{"mean": True, "variance": True}` |
| GARCH(1,1) | `{"mean": True, "variance": True, "autocorr": [True, 8]}` |

The function `run_qrc_experiment` in `Orchestrator/QRC_Orchestrator.py` combines both
steps, either simulating the datasets or loading previously stored simulations.

## License

This project is distributed under the MIT License (see `LICENSE`).
