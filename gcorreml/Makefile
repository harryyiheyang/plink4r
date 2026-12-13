# gcorreml: pure C++ command line tools (CPU) and CUDA tools (GPU). Needs a C++17 compiler, BLAS/LAPACK,
# Eigen headers and, for the GPU tools, the CUDA toolkit (cuBLAS, cuSOLVER).
#
# One build per machine class [PI's call: "每个可能的机器都编译一个最优的方案", as plink4r]:
#   build/generic  x86-64 baseline        build/avx2  -march=haswell (AVX2 + FMA)
#   build/avx512   -march=skylake-avx512
# every GPU tool in each of them carries code for P100 (sm_60), V100 (sm_70), A100 (sm_80), 4090/L40S (sm_89) and
# H100 (sm_90). ./gcorreml_run PROGRAM ... runs the best build the CPU supports (GCORREML_SIMD caps it).
#   make            all CPU tools, three builds          make gpu     the GPU tools, three builds
#   make tests      unit checks for this machine (build/test)
CXX      ?= g++
NVCC     ?= nvcc
MPICXX   ?= mpicxx
EIGEN    ?= /usr/include/eigen3
LDLIBS   ?= -llapack -lblas
BASE_CXXFLAGS ?= -O3 -fopenmp -std=c++17 -DEIGEN_DONT_PARALLELIZE
# CPU tools: Eigen's products and triangular solves go to BLAS, so a block operation can use several threads
# (set_blas_threads, linalg.hpp)
CPU_BLAS ?= -DEIGEN_USE_BLAS
ISAS     := generic avx2 avx512
ISA_generic := -march=x86-64 -mtune=generic
ISA_avx2    := -march=haswell
ISA_avx512  := -march=skylake-avx512
GPU_ARCH ?= -gencode arch=compute_60,code=sm_60 -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90

HDRS     := $(wildcard src/*.hpp)
GPU_HDRS := $(wildcard src/gpu/*.cuh)
GPU_SRC  := src/gpu/gpu_core.cu src/gpu/band_gpu.cu

# program -> main source
SRC_gcorreml        := src/main.cpp
SRC_gcorreml_block  := src/main_block.cpp
SRC_gcorreml_full   := src/main_full.cpp
SRC_gcorreml_single := src/main_single.cpp
SRC_simz            := sim/simz.cpp
SRC_simz_band       := sim/simz_band.cpp
SRC_band_compare    := sim/band_compare.cpp
SRC_band16_check    := tests/band16_check.cpp
SRC_omega_check     := tests/omega_check.cpp
SRC_gcorreml_single_mcp := src/main_single_mcp.cpp
SRC_gcorreml_block_cutoff := src/main_block_cutoff.cpp
SRC_gcorreml_eigen_bins := src/main_eigen_bins.cpp
SRC_gcorreml_omega  := src/main_omega.cpp
SRC_annot_subset    := sim/annot_subset.cpp
SRC_gcorreml_xkernel := src/main_xkernel.cpp
CPU_PROGS := gcorreml gcorreml_omega gcorreml_xkernel gcorreml_block gcorreml_full gcorreml_single gcorreml_single_mcp gcorreml_block_cutoff gcorreml_eigen_bins simz simz_band band_compare band16_check omega_check annot_subset
GPU_PROGS := gcorreml_full_gpu

define CPU_RULE
build/$(1)/$(2): $$(SRC_$(2)) $$(HDRS)
	@mkdir -p build/$(1)
	$$(CXX) $$(BASE_CXXFLAGS) $$(CPU_BLAS) $$(ISA_$(1)) -I$$(EIGEN) -o $$@ $$(SRC_$(2)) $$(LDLIBS)
endef
define GPU_RULE
build/$(1)/gcorreml_full_gpu: src/gpu/main_full_gpu.cu $$(GPU_SRC) $$(GPU_HDRS) $$(HDRS)
	@mkdir -p build/$(1)
	$$(NVCC) -O3 -std=c++17 $$(GPU_ARCH) -Xcompiler "$$(BASE_CXXFLAGS) $$(ISA_$(1))" -I$$(EIGEN) -o $$@ \
	  src/gpu/main_full_gpu.cu $$(GPU_SRC) -lcublas -lcusolver $$(LDLIBS) -lgomp
endef
$(foreach i,$(ISAS),$(foreach p,$(CPU_PROGS),$(eval $(call CPU_RULE,$(i),$(p)))))
# MPI entry (one GPU per rank): needs an MPI module, e.g. OpenMPI/4.1.5-GCC-12.3.0
define MPI_RULE
build/$(1)/gcorreml_full_mpi: src/gpu/main_full_mpi.cu $$(GPU_SRC) $$(GPU_HDRS) $$(HDRS)
	@mkdir -p build/$(1)
	$$(NVCC) -ccbin $$(MPICXX) -O3 -std=c++17 $$(GPU_ARCH) -Xcompiler "$$(BASE_CXXFLAGS) $$(ISA_$(1))" -I$$(EIGEN) -o $$@ \
	  src/gpu/main_full_mpi.cu $$(GPU_SRC) -lcublas -lcusolver $$(LDLIBS) -lgomp
endef
# single-trait MCP models with the passes on the GPU, MPI programs (one rank per GPU; srun -n R; one rank as well):
# one entry per model (src/gpu/main_<program>.cu), sharing add_terms_gpu (component operations), rank_pass (blocks over
# ranks), fit_mcp_gpu (driver) and single_mcp_run (reading, outputs); needs an MPI module (OpenMPI/4.1.5-GCC-12.3.0)
GPU_MCP_PROGS := gcorreml_single_mcp_gpu gcorreml_single_mcp_fixe_gpu gcorreml_single_mcp_fixe_tau_gpu gcorreml_single_mcp_tau_gpu \
                 gcorreml_multi_leak_gpu gcorreml_single_mcp_spoet_gpu gcorreml_single_mcp_emix_gpu
define GPU_MCP_RULE
build/$(1)/$(2): src/gpu/main_$(patsubst gcorreml_%,%,$(2)).cu src/gpu/add_terms_gpu.cu src/gpu/gpu_core.cu $$(GPU_HDRS) $$(HDRS)
	@mkdir -p build/$(1)
	$$(NVCC) -ccbin $$(MPICXX) -O3 -std=c++17 $$(GPU_ARCH) -Xcompiler "$$(BASE_CXXFLAGS) $$(CPU_BLAS) $$(ISA_$(1))" -I$$(EIGEN) -o $$@ src/gpu/main_$(patsubst gcorreml_%,%,$(2)).cu src/gpu/add_terms_gpu.cu src/gpu/gpu_core.cu -lcublas -lcusolver $$(LDLIBS) -lgomp
endef
$(foreach i,$(ISAS),$(eval $(call GPU_RULE,$(i))))
$(foreach i,$(ISAS),$(foreach p,$(GPU_MCP_PROGS),$(eval $(call GPU_MCP_RULE,$(i),$(p)))))
$(foreach i,$(ISAS),$(eval $(call MPI_RULE,$(i))))

.PHONY: all gpu mpi tests clean
all: $(foreach i,$(ISAS),$(foreach p,$(CPU_PROGS),build/$(i)/$(p)))
gpu: $(foreach i,$(ISAS),build/$(i)/gcorreml_full_gpu $(foreach p,$(GPU_MCP_PROGS),build/$(i)/$(p)))
mpi: $(foreach i,$(ISAS),build/$(i)/gcorreml_full_mpi)

# unit checks, built for the machine at hand (run them there; band16_check is built per machine class above,
# since jobs run it)
TEST_FLAGS := $(BASE_CXXFLAGS) $(CPU_BLAS) -march=native
tests: build/test/band_check build/test/fm_check build/test/cv_check_single build/test/mix_pass_check
build/test/band_check: tests/band_check.cpp $(HDRS)
	@mkdir -p build/test
	$(CXX) $(TEST_FLAGS) -I$(EIGEN) -o $@ $< $(LDLIBS)
build/test/fm_check: tests/fm_check.cpp $(HDRS)
	@mkdir -p build/test
	$(CXX) $(TEST_FLAGS) -I$(EIGEN) -o $@ $< $(LDLIBS)
build/test/cv_check_single: test/cv_check_single.cpp $(HDRS)
	@mkdir -p build/test
	$(CXX) $(TEST_FLAGS) -I$(EIGEN) -o $@ $< $(LDLIBS)
build/test/mix_pass_check: tests/mix_pass_check.cpp src/gpu/mix_pass.cuh src/gpu/fit_mcp_gpu.cuh $(HDRS)
	@mkdir -p build/test
	$(CXX) $(TEST_FLAGS) -I$(EIGEN) -o $@ $< $(LDLIBS)
build/test/band_gpu_check: tests/band_gpu_check.cpp $(GPU_SRC) $(GPU_HDRS) $(HDRS)
	@mkdir -p build/test
	$(NVCC) -O3 -std=c++17 $(GPU_ARCH) -Xcompiler "$(TEST_FLAGS)" -I$(EIGEN) -o $@ -x cu $< $(GPU_SRC) \
	  -lcublas -lcusolver $(LDLIBS) -lgomp

build/test/add_terms_gpu_check: tests/add_terms_gpu_check.cu src/gpu/add_terms_gpu.cu src/gpu/gpu_core.cu $(GPU_HDRS) $(HDRS)
	@mkdir -p build/test
	$(NVCC) -O3 -std=c++17 $(GPU_ARCH) -Xcompiler "$(TEST_FLAGS)" -I$(EIGEN) -o $@ $< src/gpu/add_terms_gpu.cu src/gpu/gpu_core.cu -lcublas -lcusolver $(LDLIBS) -lgomp

build/test/pass_bench: tests/pass_bench.cu src/gpu/add_terms_gpu.cu src/gpu/gpu_core.cu $(GPU_HDRS) $(HDRS)
	@mkdir -p build/test
	$(NVCC) -O3 -std=c++17 $(GPU_ARCH) -Xcompiler "$(TEST_FLAGS)" -I$(EIGEN) -o $@ $< src/gpu/add_terms_gpu.cu src/gpu/gpu_core.cu -lcublas -lcusolver $(LDLIBS) -lgomp

clean:
	rm -rf build
