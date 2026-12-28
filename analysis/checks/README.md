# Replicating the numerical experiments

Run the commands below from the repository root. Unpack the separate replication data archive here first. The commands do not require a manuscript or TeX installation. The commands use Python 3.12 with NumPy, SciPy and Matplotlib. No new chains are needed.

Run `make verify` to check the saved tables without changing them. Use `make figures` to redraw Figures 2 through 9 and update the state estimates. The individual commands follow.

## Recalculate the tables

```sh
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
python -B analysis/checks/verify_methods.py
python -B analysis/comparison/verify_archive.py
python -B analysis/checks/verify_n256.py
python -B analysis/checks/compare_states.py
```

The first script checks the timing study, smooth fields, initial field 15 series and detailed refinement in Tables 4, 7, 8 and 9. Compare its output with `analysis/checks/expected.txt`. The second checks the 80 spatial comparisons through size 128. Its optional full-chain flag needs additional data. The third checks the enlarged refinement experiment in Table 3, both sets of fields in Table 5, the new forecast row of Table 6, the odd components and the alternative MRS inputs. The fourth rebuilds the chain-based estimates in Table 8 including the independent repeat. It saves `state_estimates.csv` and redraws Figures 8 and 9.

The largest-size spatial test uses the same 15 fields at sizes 128 and 256. The separate 16-field analysis keeps the higher forecast for field 2. Tables 1 and 2 describe the independent small-system control and main chain runs. The size-256 continuation of field 15 is used only in Appendix D.4. Its registered summary is in `analysis/checks/field15_combined.npz`.

## Recreate the figures

```sh
export LMAX=20
python -B analysis/comparison/structure.py
python -B analysis/comparison/plot_field15.py --from-tables
python -B analysis/checks/plot_resolution.py
python -B analysis/checks/field2_maps.py
```

The first two scripts draw the paired comparison and field 15 distributions in `analysis/comparison/figures`. The revised Figures 3 through 5 and Figure 7 appear in `analysis/figures`. The Figure 1 axis values are in `analysis/comparison/map_checks.csv`. Redrawing Figure 1 requires the historical harmonic records. The panels of Figures 3 and 5 that vary matrix size use a logarithmic horizontal axis. All 16 vortex fields enter the value plots. Smooth-field runs end at 128.

## Repeat the spatial registration from the chains

The following optional checks redo the numerical registration, including the search over 6,000 rotations. They require a writable temporary directory and can take several minutes. The field 2 check at 224 uses the midpoint of the predicted kurtoses, then forms the reference mean of each class independently of the theoretical maps. It writes `conditional_flows.csv` and both registered arrays. The other commands repeat the 48-chain comparison at 256 in a fresh folder and run the field 15 sensitivity check there.

```sh
python -B analysis/checks/conditional_flows.py
python -B analysis/checks/field2_maps.py
trial=$(mktemp -d)
cp results/step13/flows_n256.json "$trial/"
python -B python/step13_structure.py compare --out "$trial" --workers 2
python -B python/step13_structure.py field 256 15 "$trial/combined.npz" --out "$trial" --chains results/step8_field15_extension/combined
```

The reference output is in `results/step13/report.txt`. The comparison reads the predictions as recorded. Neither the review scripts nor the spatial replay rerun the entropy searches. The conditional flows were computed after inspecting the chains. Thinning offsets of 0.25 and 0.75 check the main choice of 0.5.

## Derivatives and cutoff calculations

Reevaluating the matrix integral requires python-flint. The calculations used version 0.9.0. Small changes in linear algebra, precision and the direction of roundoff can change finite-difference results. The table in `analysis/checks/derivatives.txt` records the original check. The calculation tests one specified pair of unit vectors in the 440-dimensional space.

```sh
python -B analysis/checks/derivatives.py
python -B python/step12_cutoff.py report --out analysis/checks/cutoff
```

The cutoff script is the project's general driver. It lists missing cases from a wider plan. Only field 15 at size 96 is included here. To repeat precisely this subset in an empty folder use

```sh
trial=$(mktemp -d)
cp analysis/checks/cutoff/starts.json "$trial/"
python -B python/step12_cutoff.py run --workers 1 --big 1 --out "$trial" --cases matrix_15_96_low,matrix_15_96_high,mrs_15_96_low,matrix_15_96_m1,matrix_15_96_m2,mrs_15_96_m1,mrs_15_96_m2
python -B python/step12_cutoff.py run --workers 1 --big 1 --out "$trial" --degrees 10 --cases matrix_15_96_low,matrix_15_96_high
python -B python/step12_cutoff.py report --out "$trial"
```

The two degree-10 calculations reproduce the earlier entropy reversal separately. For the refinement comparison the saved peak seeds start at degree 20. Continuation then uses 28 and 32. The high peak fails the full-field criterion. The change in degrees 1 through 16 was an additional diagnostic. A positive result for one observable does not certify the global optimizer or other fields. The files store the scaled quantity N² times entropy as S. The stored odds field is a log weight. Differences within a case give log odds.

## Scope of the archived inputs

- `searches.csv` contains one row per timed search, including the relative energy residual and maximum degree-one coefficient. It is a historical record of concurrent runs. Wall times will vary with hardware and load.
- `smooth.csv` records chain means, the gap between the two chains and the predictions for 16 smooth fields at each size. Each case yielded one distinct candidate per theory. The script uses the stored unrounded values.
- `kurtosis.npz` contains 8 by 23,000 retained kurtoses for each of sizes 88, 96, 104 and 112, alternating the two starting patterns. The check reconstructs the 50-move window means, chain fractions, standard errors and switch counts. Forecast log odds are the recorded constants from the occupation protocol. The degree-20 reference at 96 was rounded to -1.14. The sampled fractions are estimates based on windows. The supplied dip values come from the original five-observable analysis. Repeating those tests requires the full saved harmonic records.
- `extract.py` creates the compact inputs from the full project if it is available. It reads the existing step 6, 9 and 10 results and the earlier equilibrium chains. The repository contains the solver and sampler implementations. The separate data archive includes the saved coefficient and kurtosis records for the 48 primary chains at 256, the combined field 15 continuation, the eight field 2 chains at 224 and the eight independent HMC repeats at 96. Full matrix trajectories, machine-specific executables and unfinished runs are excluded.
- The decision records are preserved in `results/step9`, `results/step10`, `results/step12`, `results/step13`, `results/step14` and `results/beyond_kurtosis`. They describe which comparisons were defined in advance and where subsequent checks were added.
