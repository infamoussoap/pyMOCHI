# Spatial comparison through N = 128

Run from the repository root after installing the separate replication data. The saved comparisons cover the positive and negative vortex extrema, energy by harmonic degree and aligned mean flow. The original protocol and error definitions are in `results/beyond_kurtosis/` in the data archive.

## Rebuild from saved arrays

```sh
export LMAX=20
python analysis/comparison/verify_archive.py
python analysis/comparison/structure.py
python analysis/comparison/plot_comparison.py
python analysis/comparison/plot_field15.py --from-tables
```

The verifier extracts `res.tgz` into a temporary folder and compares the regenerated summary byte for byte with the archived summary. The plotting scripts write into `analysis/comparison/figures/`.

## Repeat the registration

`python analysis/comparison/verify_archive.py --chains --workers 4` reruns the [field comparison](../beyond_kurtosis/compare.py) and checks all arrays and paired decisions. This requires additional raw chains under `results/step6/` and `results/step7/` and three small-chain archives in `results/beyond_kurtosis/`. The compact data archive omits those inputs.

The optional scripts `verify_results.py`, `size_series.py`, `plot_maps.py` and `check_peaks.py` also require the original historical run folders. Use `--from-tables` with `plot_field15.py` when working from the compact inputs.
