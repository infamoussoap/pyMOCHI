# MOCHI

**Matrix Orbits with Constrained Hamiltonian Integration**

MOCHI samples equilibria of two-dimensional flow on the sphere in Zeitlin’s model. It uses constrained Hamiltonian Monte Carlo to hold energy, angular momentum and the vorticity spectrum fixed. The numerical experiments compare the samples with predictions from matrix entropy and Miller–Robert–Sommeria theory.

**Paper** · James Chok and Domenic Petzinna, [Spectral approximation and constrained sampling of equilibria in Zeitlin's model](https://arxiv.org/abs/2612.44813), arXiv:2612.44813 (2026).

The [replication guide](analysis/checks/README.md) covers the original experiments. The [eight-chain comparison](analysis/comparison/README.md#standardized-eight-chain-production-analysis) and [field 11 branch analysis](analysis/comparison/README.md#field-11-entropy-maxima) extend the work in [version 1](https://arxiv.org/abs/2612.44813v1). The manuscript and research data are maintained separately.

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
| `make experiment-worker` | Build the checkpointable ordinary HMC sampler in `build/`. |
| `make test-driver` | Check the fresh sampling grid, checkpoint recovery, work sharing and exports locally. |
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

## Shared HMC experiments

[The experiment driver](python/experiment.py) lets two Linux workers and a manually started Mac share one queue. The cloud workers can finish the run with the Mac switched off. The driver never provisions a VM, creates a bucket or installs a schedule.

The `paper` profile covers the main comparison grid. It includes 16 smooth fields at N = 32, 48, 64, 96 and 128 and 16 vortex fields at the same sizes plus 256. The separate field 15 and field 2 follow-up studies at intermediate sizes are outside this grid. Each of the 176 cases has four randomized prolate and four randomized oblate starts. The 1,408 fresh chains use ten accelerated constrained steps per move, initial step 0.1/N, 4,000 dual-averaging moves targeting 0.8, 1,000 settling moves with the nominal step frozen and 10,000 retained moves. The step jitter remains on throughout. The `smoke` profile uses four short N = 32 chains with separate seeds.

### Rehearse locally

Build on each host from the same source revision. The local backend uses SQLite on one computer. Use a fresh directory for each experiment.

```sh
make experiment-worker
make test-driver
python python/experiment.py plan
python python/experiment.py init .local/rehearsal --profile smoke
python python/experiment.py worker .local/rehearsal --workers 2
python python/experiment.py collect .local/rehearsal .local/rehearsal-export
```

### Share a queue across machines

Use an existing private Cloud Storage bucket and a distinct prefix for each run. Each host needs access to list, read, create and replace objects in the queue. By default the driver uses Application Default Credentials, including the attached service account on each VM. Keep credentials outside the checkout. Each checkpoint replaces a whole object, so account for storage of old generations and network transfers to the Mac.

On a laptop with an existing Google Cloud CLI login, set `ZEITLIN_GCLOUD_ACCOUNT` to the signed-in email and `GOOGLE_CLOUD_PROJECT` to the project ID to use that account explicitly. The driver requests short-lived access tokens from `gcloud` as needed. It fails if the selected account cannot authenticate. Leave `ZEITLIN_GCLOUD_ACCOUNT` unset on the cloud workers.

```sh
# Install on each host in the Python environment used for the experiment.
python -m pip install google-cloud-storage==3.14.1
make experiment-worker

# Run once. Repeating init with the same settings preserves progress.
RUN=gs://YOUR_BUCKET/zeitlin-smoke-01
python python/experiment.py init "$RUN" --profile smoke
```

Set `RUN` to the same location on each machine. Rehearse on the short queue first. For the main comparison, choose a new prefix and initialize it once with `--profile paper`. The manifest records the seeds, chain identities, sampling settings and solver source digest. An incompatible worker refuses to join.

Run one of the following commands per cloud VM. The optional `--max-hours` limits the worker's running time. It allows time for the last checkpoint and leaves the VM running.

```sh
python -u python/experiment.py worker "$RUN" --workers 16
python -u python/experiment.py worker "$RUN" --workers 8
```

On a dedicated Linux VM, `SHUTDOWN=1 bash cloud/run_experiment.sh "$RUN" 16 8` requests poweroff when the worker exits, including after an error. Here 16 is the worker count and 8 is the time limit in hours. This opt-in wrapper requires noninteractive shutdown permission. Set `PYTHON` to the desired interpreter if needed.

### Start and stop the laptop manually

The Mac starts only on request and stays awake while its worker runs. Leave the lid open and use external power. The first start takes a queue location. Subsequent starts can reuse that location. A local lock prevents duplicate background workers. The log and most recent queue location live under `.local/experiment/`.

```sh
python python/experiment.py start "$RUN" --workers 8
python python/experiment.py laptop
python python/experiment.py stop
python python/experiment.py start
```

Add `--resolution 32` to `start` or `worker` to claim only N = 32 chains and exit when that resolution finishes. The filter applies to that invocation only. Other workers can continue to claim any available chain.

The stop command affects only this background worker. It asks each active sampler to pause after a trajectory, saves the matrix, random stream, adaptation state and accumulated observations, then releases the chains. A failed or disconnected worker may lose progress since its last published checkpoint. Another worker can reclaim the chain after 30 minutes without an update. A generation check prevents stale writes. Different CPUs and C++ libraries can produce different subsequent draws after migration.

### Check progress and collect results

```sh
python python/experiment.py status "$RUN"
python python/experiment.py collect "$RUN" results/fresh-01
```

Collection verifies checksums and exports only complete chains. It can be repeated while a run is active. Choose an empty destination on the first call. Each paper chain has 10,000 post-warmup scalar observations including repeats, 1,000 rows of 288 degree 1–16 coefficients, the starting and final matrices, seeds, checkpoint state and per-chunk log. The first coefficient row corresponds to retained move 10. Do not discard warmup again. Completion counts measure saved work and make no claim about mixing.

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

To reproduce the original calculations, obtain `zeitlin-replication-data.zip` separately. In a clean checkout, unpack it at the repository root, preserving its subdirectories.

```sh
unzip -n /path/to/zeitlin-replication-data.zip
shasum -a 256 -c data/SHA256SUMS
make verify
make figures
```

Run the checksum check before rebuilding outputs. On Linux, `sha256sum -c data/SHA256SUMS` also works. The [replication guide](analysis/checks/README.md) describes the saved inputs and which calculations need additional chain records. Generated plots go to `analysis/figures/`. The plotting commands also refresh derived tables.

The historical batch scripts can resume existing runs or replace summaries. Read their headers before launching them. Some require earlier restart matrices, pilot inputs or frozen forecasts. The Linux scripts support optional host shutdown.
