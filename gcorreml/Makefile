# gcorreml: pure C++ command line tool. Needs a C++17 compiler, BLAS/LAPACK and Eigen headers.
CXX      ?= g++
EIGEN    ?= /usr/include/eigen3
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -DEIGEN_DONT_PARALLELIZE
LDLIBS   ?= -llapack -lblas

gcorreml: src/main.cpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp src/kernel.hpp src/fit_flat.hpp src/fit_strat.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ src/main.cpp $(LDLIBS)

simz: sim/simz.cpp src/linalg.hpp src/eigen_bin.hpp src/io.hpp
	$(CXX) $(CXXFLAGS) -I$(EIGEN) -o $@ sim/simz.cpp $(LDLIBS)

.PHONY: clean
clean:
	rm -f gcorreml simz
