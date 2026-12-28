# MOCHI

**Matrix Orbits with Constrained Hamiltonian Integration**

MOCHI samples equilibria of two-dimensional flow on the sphere in Zeitlin’s model. It uses constrained Hamiltonian Monte Carlo to hold energy, angular momentum and the vorticity spectrum fixed. The numerical experiments compare the samples with predictions from matrix entropy and Miller–Robert–Sommeria theory.

## Run a small experiment

Use Python 3.12 on macOS or Linux. The demo generates its own initial field and runs 50 trajectories at N = 32. It needs no download of research data or C++ compiler.

```sh
git clone https://github.com/infamoussoap/pyMOCHI.git
cd pyMOCHI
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

## Accelerated ordinary HMC

The dual-averaging executable accepts `--accelerated`. This option carries the Broyden inverse estimate between steps of one trajectory, extrapolates the constraint multipliers, and measures multiplier changes in the Gram metric. Each momentum refresh and each reverse sweep starts with an empty predictor. The default sampler still checks each step separately.

The accelerated method retraces the full path from the proposed state with reversed momentum. It checks both the matrix and momentum at every step, using the same constraint tolerance of `1e-13` and a componentwise return tolerance of `1e-8`. The saved path requires about `32 * steps * N^2` extra bytes per worker. After warmup, a failed Metropolis draw can skip the reverse sweep because the proposal is already rejected. Use `--audit-reversibility` with `--accelerated` to check every completed proposal. The `screened` counter counts skipped sweeps. The return errors cover steps that passed the check, and `reverse_fail` counts rejected sweeps.

After `make samplers`, run the tests and compare trajectory lengths on an archived field or your own Hermitian complex128 matrix in row-major order. The example input requires the replication data.

```sh
python tests/test_accelerated.py
python fast/tune_hmc.py --N 32 --init results/step3/B_N32_seed1_eq0_final.bin --lengths 6 10 16
```

The pilot compares ordinary HMC at ten steps with each accelerated length. Each chain adapts its step size during warmup. Use `--burn 0 --eps H` with a previously tuned value of `H` to fix the step size across lengths. The table gives production ESS per worker second for fixed-smoothing kurtosis and the degree-two energy share (E2). Weigh both rates and check the largest rank-normalized split R-hat before picking a length for a fresh run. All pilot chains start at the same matrix, so they can miss other modes. Set `ZEITLIN_DA` to select a different build for both Python scripts.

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
