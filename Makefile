PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE = 1
export MPLBACKEND = Agg
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export VECLIB_MAXIMUM_THREADS = 1

.PHONY: all samplers experiments demo test test-reference verify figures inputs

all:
	$(MAKE) -C cpp

samplers: all
	$(MAKE) -C cpp optimized

.PHONY: experiment-worker test-driver
experiment-worker:
	$(MAKE) -C cpp worker

test-driver: experiment-worker
	$(PYTHON) tests/test_driver.py

experiments:
	$(MAKE) -C cpp experiments

demo:
	$(PYTHON) python/run_prototype.py --start random --traj 50

test: all
	$(PYTHON) tests/test_cpp.py --no-reference
	$(PYTHON) tests/test_python.py --no-reference
	$(PYTHON) experiments/control/test_control.py

data/reference_N4.npz:
	$(PYTHON) tests/make_reference.py

test-reference: all data/reference_N4.npz
	$(PYTHON) tests/test_cpp.py
	$(PYTHON) tests/test_python.py --fast

inputs:
	@test -f analysis/checks/searches.csv && test -f results/beyond_kurtosis/res.tgz || \
		{ echo "Unpack the replication data in the project root. See README.md."; exit 1; }

verify: inputs
	$(PYTHON) analysis/checks/verify_methods.py
	$(PYTHON) analysis/comparison/verify_archive.py
	$(PYTHON) analysis/checks/verify_n256.py
	$(PYTHON) analysis/checks/compare_states.py --check

figures: export LMAX = 20
figures: inputs
	mkdir -p analysis/figures
	$(PYTHON) analysis/comparison/structure.py
	$(PYTHON) analysis/comparison/plot_field15.py --from-tables
	cp analysis/comparison/figures/paired.pdf analysis/figures/
	cp analysis/comparison/figures/field15.pdf analysis/figures/
	$(PYTHON) analysis/checks/plot_resolution.py
	$(PYTHON) analysis/checks/field2_maps.py
	$(PYTHON) analysis/checks/compare_states.py

-include .local/Makefile
