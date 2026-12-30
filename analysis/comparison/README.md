# Equilibrium comparisons

The original experiments for [arXiv:2612.44813](https://arxiv.org/abs/2612.44813) and the later [standardized runs](#standardized-eight-chain-production-analysis) use different chain archives. The [field 11 analysis](#field-11-entropy-maxima) keeps the original forecast fixed when scoring the new samples.

## Original spatial comparison through N = 128

Run from the repository root after installing the separate replication data. The saved comparisons cover the positive and negative vortex extrema, energy by harmonic degree and aligned mean flow. The original protocol and error definitions are in `results/beyond_kurtosis/` in the data archive.

### Rebuild from saved arrays

```sh
export LMAX=20
python analysis/comparison/verify_archive.py
python analysis/comparison/structure.py
python analysis/comparison/plot_comparison.py
python analysis/comparison/plot_field15.py --from-tables
```

The verifier extracts `res.tgz` into a temporary folder and compares the regenerated summary byte for byte with the archived summary. The plotting scripts write into `analysis/comparison/figures/`.

### Repeat the registration

`python analysis/comparison/verify_archive.py --chains --workers 4` reruns the [field comparison](../beyond_kurtosis/compare.py) and checks all arrays and paired decisions. This requires additional raw chains under `results/step6/` and `results/step7/` and three small-chain archives in `results/beyond_kurtosis/`. The compact data archive omits those inputs.

The optional scripts `verify_results.py`, `size_series.py`, `plot_maps.py` and `check_peaks.py` also require the original historical run folders. Use `--from-tables` with `plot_field15.py` when working from the compact inputs.

## Standardized eight-chain production analysis

Run from the repository root with the full local research data, including `results/step9/climbs`, the frozen flows in `results/beyond_kurtosis` and `results/step13`, and the archived forecasts in `analysis/checks/smooth.csv`, `analysis/comparison/comparison.csv` and `cloud/step8_prediction.csv`. The code uses Python 3.12, the project requirements, pandas 2.3.3, ArviZ 1.2.0 and arviz-stats 1.2.0. The optional exporter uses google-cloud-storage 3.14.1 and the credentials described in the root README.

The optional export command is `python analysis/comparison/production_download.py "$RUN" results/zeitlin-paper-20261228-cpwely` for the corresponding completed production queue. It checks the generation and checksum of each object against the queue metadata and validates each checkpoint. The remaining commands run offline using the local archive and its SHA256SUMS file.

```sh
export LMAX=20 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python analysis/comparison/production_flows.py
python analysis/comparison/production_diagnostics.py
python analysis/comparison/production_tables.py
python analysis/comparison/production_checks.py
python analysis/comparison/production_alignment.py
python analysis/comparison/production_plots.py
python analysis/comparison/production_paper.py
python analysis/comparison/field2_states.py
python analysis/comparison/production_states.py
```

The last three commands rebuild figures in `results/production_analysis/figures`.

- [production_paper.py](production_paper.py) uses the standardized runs and the archived field 15 maxima in `results/step6/theory/states.csv`.
- [field2_states.py](field2_states.py) compares the two kurtosis classes of field 2 at N = 256 with both matrix solutions and MRS.
- [production_states.py](production_states.py) uses the saved field 11 solutions and tables in `results/field11_n256` and `results/field11_branches`. It recomputes the two vortex gaps for each block using the saved harmonics.

These scripts use the fixed 20261228 production archive. They write to `results/production_analysis`. The flow step caches rotation matrices and saves one alignment per case. The checks step independently calculates the primary kurtosis R-hats and verifies the local digests, means and individual-chain decisions. The final registration check retains the original tables and writes sensitivity results separately. No sampler or theory optimization is run.

## Field 11 entropy maxima

The original forecast at N = 256 is branch A. Searches initialized from the new chains found B, C and D. Branch X follows the earlier solutions at N = 96 and 128. The additional searches are exploratory. The fraction of blocks nearest a branch does not estimate its equilibrium weight when chains remain in separate states.

| Calculation | Scripts |
| --- | --- |
| Form sample means, search for stationary solutions and check curvature | [Starts](field11_starts.py), [search](field11_search.py), [verification](field11_verify.py) |
| Match the solutions to chains and blocks | [Chain means](field11_match.py), [blocks](field11_blocks.py), [plot](field11_plot.py) |
| Continue solutions and check the endpoints | [Continuation](field11_track.py), [local profile](field11_fold.py), [recheck](field11_recheck.py), [path assignments](field11_summary.py) |
| Compare entropy at fixed matrix size and cutoff | [Entropy](field11_entropy.py), [ranking](field11_rank.py) |

With the saved continuation tables and per-solution entropy records under `results/field11_branches`, rebuild the rankings and plots from the repository root.

```sh
export LMAX=20
python analysis/comparison/field11_rank.py
python analysis/comparison/field11_branches_plot.py
python analysis/comparison/field11_entropy_plot.py
```

For new stationary solves, install `python-flint==0.9.0`. The [path assignments](field11_summary.py) record which archived trials belong to each branch. Compare entropy differences only within the same matrix size and cutoff. The Gaussian correction is reported separately.
