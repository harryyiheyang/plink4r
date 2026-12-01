// gcorreml_full_gpu: the full cross-block LD fit on one GPU (needs H_<i>_<j>.bin in the LD folder).
#include "run_full_gpu.cuh"

int main(int argc, char** argv) { return gcorreml_full_gpu::run(argc, argv); }
