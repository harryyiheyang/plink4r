// gcorreml_full_mpi: the full cross-block LD fit over MPI ranks, one GPU per rank (needs H_<i>_<j>.bin).
#include "run_full_mpi.cuh"

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  const int rc = gcorreml_full_mpi::run(argc, argv);
  if (rc != 0) MPI_Abort(MPI_COMM_WORLD, rc);
  MPI_Finalize();
  return 0;
}
