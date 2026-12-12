// gcorreml_multi_leak_gpu: the multi-trait leakage model of one cohort on one GPU per MPI rank (multi_leak_run.cuh,
// fit_multi_leak_gpu.cuh): per trait V = sum_k v_sk F_k + (1 + a + kappa sigma_s) I + (nu0 + nu1 sigma_s) Lambda^-1,
// sigma_s = N_s h2_s / M, (a, kappa, nu0, nu1) shared by the cohort's traits.
#include "multi_leak_run.cuh"

int main(int argc, char** argv) { return gcorreml::run_multi_leak(argc, argv, "gcorreml_multi_leak_gpu"); }
