# gcorreml: pure C++ command line tool. Needs a C++17 compiler, BLAS/LAPACK and Eigen headers.
CXX      ?= g++
EIGEN    ?= /usr/include/eigen3
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -DEIGEN_DONT_PARALLELIZE
LDLIBS   ?= -llapack -lblas

gcorreml: src/main.cpp src/linalg.hpp src/kernel.hpp src/fit_flat.hpp src/fit_strat.hpp src/test_fm.hpp src/fit_fm.hpp src/eigen_bin.hpp src/io.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ src/main.cpp $(LDLIBS)

gcorreml_single: src/main_single.cpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp src/kernel.hpp src/fit_flat.hpp src/fit_strat_single.hpp src/single_data.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ src/main_single.cpp $(LDLIBS)

cv_check_single: test/cv_check_single.cpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp src/kernel.hpp src/fit_flat.hpp src/fit_strat_single.hpp src/single_data.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ test/cv_check_single.cpp $(LDLIBS)

simz: sim/simz.cpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ sim/simz.cpp $(LDLIBS)

.PHONY: clean
clean:
	rm -f gcorreml gcorreml_single cv_check_single simz
