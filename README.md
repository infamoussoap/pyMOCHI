# Constrained sampling for Zeitlin’s model

This repository contains the solvers, samplers and numerical experiments for two-dimensional flow on the sphere. The code compares matrix entropy and Miller–Robert–Sommeria predictions with constrained Hamiltonian Monte Carlo samples at fixed energy, angular momentum and vorticity spectrum.

## Run a small experiment

Use Python 3.12 on macOS or Linux. The demo generates its own initial field and runs 50 trajectories at N = 32. It needs no download of research data or C++ compiler.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make demo
```

The output reports the degree-two energy share, vorticity kurtosis and acceptance fraction. This short run checks that the chain moves. Estimating equilibrium statistics requires longer runs and mixing diagnostics.

For another field, set the field seed and the sampler seed independently.

```sh
python python/run_prototype.py --start random --field 2 --seed 10 --traj 300
```

## Build and test

The compiled programs require Make and a C++17 compiler. The reference sampler uses Accelerate on macOS and can use OpenBLAS on Linux. Run `make -B NOBLAS=1` to force the built-in kernel.

| Command | Purpose |
| --- | --- |
| `make` | Build the reference C++ sampler. |
| `make test` | Check the model, gradients, reversibility, C++ and Python agreement, flow invariants and the control ensemble using generated inputs. |
| `make test-reference` | Compare both samplers with independent N = 4 draws. If the reference is absent, generate it locally using four processes. Allow several minutes. |
| `make samplers` | Build the reference and optimized samplers. |
| `make experiments` | Build the spectral band experiments. |

The matrix entropy solver and derivative experiment additionally require `python -m pip install python-flint==0.9.0`.

## Code map

| Directory | Contents |
| --- | --- |
| [python](python/) | [Spectral operators](python/zeitlin.py), [constrained sampler](python/cmc.py), [entropy solvers](python/step6_theory.py) and numbered study drivers |
| [cpp](cpp/) and [fast](fast/) | Reference implementation and optimized C++ kernels |
| [experiments](experiments/) | [Spectral band interventions](experiments/bands/) and [energy–enstrophy control](experiments/control/) |
| [tests](tests/) | Numerical regression tests, reference generator and timing benchmarks |
| [analysis](analysis/) | [Spatial comparisons](analysis/comparison/), [mode diagnostics](analysis/modes_n256/), [replication checks](analysis/checks/) and plotting scripts |
| [scripts](scripts/) and [cloud](cloud/) | Batch drivers for macOS and Linux, with checksums for selected inputs |

## Replaying saved experiments

The research data and manuscript are distributed separately from the code. To reproduce the archived calculations, obtain `zeitlin-replication-data.zip` separately. In a clean checkout, unpack it at the repository root, preserving its subdirectories.

```sh
unzip -n /path/to/zeitlin-replication-data.zip
shasum -a 256 -c data/SHA256SUMS
make verify
make figures
```

Run the checksum check before rebuilding outputs. On Linux, `sha256sum -c data/SHA256SUMS` also works. The [replication guide](analysis/checks/README.md) describes the saved inputs and which calculations need additional chain records. Generated plots go to `analysis/figures/`. The plotting commands also refresh derived tables.

The historical batch scripts can resume existing runs or replace summaries. Read their headers before launching them. Some require earlier restart matrices, pilot inputs or frozen forecasts. The Linux scripts support optional host shutdown.
