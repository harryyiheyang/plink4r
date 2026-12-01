# gcorreml: pure C++ command line tool. Needs a C++17 compiler, BLAS/LAPACK and Eigen headers.
CXX      ?= g++
EIGEN    ?= /usr/include/eigen3
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -DEIGEN_DONT_PARALLELIZE
LDLIBS   ?= -llapack -lblas

BLOCK_DEPS = src/y16.hpp src/run_block.hpp src/linalg.hpp src/kernel.hpp src/fit_flat.hpp src/fit_strat.hpp src/test_fm.hpp src/fit_fm.hpp src/eigen_bin.hpp src/io.hpp
FULL_DEPS  = src/run_full.hpp src/fit_flat_full.hpp src/band_panel.hpp src/band_omega.hpp src/band_chol.hpp src/hblock_bin.hpp src/fit_flat.hpp src/kernel.hpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp

# dispatcher: H_<i>_<j>.bin in the LD folder -> full, otherwise block
gcorreml: src/main.cpp $(BLOCK_DEPS) $(FULL_DEPS)
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ src/main.cpp $(LDLIBS)

gcorreml_block: src/main_block.cpp $(BLOCK_DEPS)
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ src/main_block.cpp $(LDLIBS)

gcorreml_full: src/main_full.cpp $(FULL_DEPS)
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ src/main_full.cpp $(LDLIBS)

gcorreml_single: src/main_single.cpp src/y16.hpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp src/kernel.hpp src/fit_flat.hpp src/fit_strat_single.hpp src/single_data.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ src/main_single.cpp $(LDLIBS)

cv_check_single: test/cv_check_single.cpp src/y16.hpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp src/kernel.hpp src/fit_flat.hpp src/fit_strat_single.hpp src/single_data.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ test/cv_check_single.cpp $(LDLIBS)

simz: sim/simz.cpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ sim/simz.cpp $(LDLIBS)

simz_band: sim/simz_band.cpp src/band_panel.hpp src/band_omega.hpp src/band_chol.hpp src/hblock_bin.hpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ sim/simz_band.cpp $(LDLIBS)

band_compare: sim/band_compare.cpp src/fit_flat_full.hpp src/band_panel.hpp src/band_omega.hpp src/band_chol.hpp src/hblock_bin.hpp src/fit_flat.hpp src/kernel.hpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ sim/band_compare.cpp $(LDLIBS)

band_check: tests/band_check.cpp src/band_chol.hpp src/band_omega.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ tests/band_check.cpp $(LDLIBS)

.PHONY: clean
clean:
	rm -f gcorreml gcorreml_block gcorreml_full gcorreml_single cv_check_single simz simz_band band_compare band_check
