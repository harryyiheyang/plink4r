# epr: Eigenspace Projection Regression (CPU). Built on gcorreml's headers (../gcorreml/src); needs a C++17 compiler,
# BLAS/LAPACK and Eigen. One build per machine class, as gcorreml: build/generic, build/avx2, build/avx512.
CXX      ?= g++
EIGEN    ?= /usr/include/eigen3
LDLIBS   ?= -llapack -lblas
GC       ?= ../gcorreml/src
BASE_CXXFLAGS ?= -O3 -fopenmp -std=c++17 -DEIGEN_DONT_PARALLELIZE -DEIGEN_USE_BLAS
ISAS     := generic avx2 avx512
ISA_generic := -march=x86-64 -mtune=generic
ISA_avx2    := -march=haswell
ISA_avx512  := -march=skylake-avx512
HDRS     := $(wildcard src/*.hpp) $(wildcard $(GC)/*.hpp)

define RULE
build/$(1)/epr: src/main_epr.cpp $$(HDRS)
	@mkdir -p build/$(1)
	$$(CXX) $$(BASE_CXXFLAGS) $$(ISA_$(1)) -I$$(EIGEN) -I$$(GC) -Isrc -o $$@ src/main_epr.cpp $$(LDLIBS)
build/$(1)/epr_spectrum: src/main_epr_spectrum.cpp $$(HDRS)
	@mkdir -p build/$(1)
	$$(CXX) $$(BASE_CXXFLAGS) $$(ISA_$(1)) -I$$(EIGEN) -I$$(GC) -Isrc -o $$@ src/main_epr_spectrum.cpp $$(LDLIBS)
build/$(1)/epr_panel_delta: src/main_epr_panel_delta.cpp $$(HDRS)
	@mkdir -p build/$(1)
	$$(CXX) $$(BASE_CXXFLAGS) $$(ISA_$(1)) -I$$(EIGEN) -I$$(GC) -Isrc -o $$@ src/main_epr_panel_delta.cpp $$(LDLIBS)
build/$(1)/epr_panel_h2: src/main_epr_panel_h2.cpp $$(HDRS)
	@mkdir -p build/$(1)
	$$(CXX) $$(BASE_CXXFLAGS) $$(ISA_$(1)) -I$$(EIGEN) -I$$(GC) -Isrc -o $$@ src/main_epr_panel_h2.cpp $$(LDLIBS)
endef
$(foreach i,$(ISAS),$(eval $(call RULE,$(i))))

.PHONY: all tests clean
all: $(foreach i,$(ISAS),build/$(i)/epr build/$(i)/epr_spectrum build/$(i)/epr_panel_delta build/$(i)/epr_panel_h2)
tests: build/test/epr_check build/test/spectrum_check
build/test/%: tests/%.cpp $(HDRS)
	@mkdir -p build/test
	$(CXX) $(BASE_CXXFLAGS) -march=native -I$(EIGEN) -I$(GC) -Isrc -o $@ $< $(LDLIBS)
clean:
	rm -rf build
