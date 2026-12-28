# Diagnostics for competing states

Run from the project root with the separate replication data installed. The inputs are the primary N = 256 chains, frozen forecasts and calculated flows.

- `check.py` compares the predicted kurtoses with the range of nonoverlapping 50-move block means. A kurtosis within the range does not uniquely identify a state.
- `modes.py` plots kurtosis and the absolute difference in smoothed vorticity at opposite ends of the positive quadrupole axis. The sampled values use degrees through 16 and the stationary solutions use the degree-20 cutoff.
- `extract.py` prepares the diagnostic traces for the selected fields. Run `retest.py` to repeat the surrogate dip checks after longer burn-ins and `plot.py` to draw the traces and histograms.

The later burn-in choices are exploratory. A pooled dip test can reflect disagreement among chains.
