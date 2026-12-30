# make            macOS: Accelerate (built in).  Linux: OpenBLAS if installed, else the pip package
#                 scipy-openblas32, else a slower built-in kernel.
# make -B NOBLAS=1   always the built-in kernel
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra

ifneq (,$(filter arm64 aarch64,$(shell uname -m)))
  NATIVE := -mcpu=native
else
  NATIVE := -march=native
endif

OS := $(shell uname -s)
# the platform is part of the name, so a Linux build never shadows a Mac one
EXE := zeitlin_mc.$(OS)

ifndef NOBLAS
  ifeq ($(OS),Darwin)
    BLAS := -DUSE_BLAS -framework Accelerate
  else ifeq (yes,$(shell echo 'int main(){}' | $(CXX) -x c++ - -x none -lopenblas -o /dev/null 2>/dev/null && echo yes))
    BLAS := -DUSE_BLAS -lopenblas
  else
    PYLIB := $(shell python3 -c "import scipy_openblas32 as s; print(s.get_lib_dir())" 2>/dev/null)
    ifeq (,$(PYLIB))
      $(warning No BLAS found: building the slow built-in kernel. Install libopenblas-dev, then run make -B)
    else
      BLAS := -DUSE_BLAS -DBLAS_DGEMM=scipy_cblas_dgemm -L$(PYLIB) -lscipy_openblas -Wl,-rpath,$(PYLIB)
    endif
  endif
endif

$(EXE): zeitlin_mc.cpp Makefile
	$(CXX) $(CXXFLAGS) $(NATIVE) $< -o $@ $(BLAS)

FAST := ../fast
BANDS := ../experiments/bands
PROGRAMS := zeitlin_fast zeitlin_fast_dump zeitlin_fast_da

.PHONY: optimized experiments
optimized: $(addprefix $(FAST)/,$(addsuffix .$(OS),$(PROGRAMS)))

.PHONY: worker
worker: ../build/zeitlin_worker.$(OS)

../build/zeitlin_worker.$(OS): $(FAST)/zeitlin_fast_da.cpp Makefile
	mkdir -p ../build
	$(CXX) $(CXXFLAGS) $(NATIVE) -pthread $< -o $@ $(if $(filter Darwin,$(OS)),$(BLAS))

$(FAST)/%.$(OS): $(FAST)/%.cpp Makefile
	$(CXX) $(CXXFLAGS) $(NATIVE) -pthread $< -o $@

experiments: $(BANDS)/zeitlin_band.$(OS) $(BANDS)/zeitlin_fast_blas.$(OS)

$(BANDS)/zeitlin_band.$(OS): $(BANDS)/zeitlin_band.cpp Makefile
	$(CXX) $(CXXFLAGS) $(NATIVE) $< -o $@ $(BLAS)

$(BANDS)/zeitlin_fast_blas.$(OS): $(FAST)/zeitlin_fast.cpp Makefile
	$(CXX) $(CXXFLAGS) $(NATIVE) $< -o $@ $(BLAS)
