# Resolution and flow diagnostics

After installing the separate replication data, run `python analysis/plots_n256/figures.py` from the repository root. The script reads `plot_data.npz` and writes seven PNGs and a combined PDF beside the script.

The resolution plots compare the errors of the two theories with the same set of fields at each size. The antipodal plots use one common orientation for the sampled and predicted fields. The time-series plots use consecutive blocks of 50 moves.

The optional `collect.py` script reconstructs the plotting arrays from the full experiment tree. It needs additional historical inputs beyond the compact archive.
