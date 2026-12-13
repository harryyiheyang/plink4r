// Middle layer, GPU over MPI ranks: the pass provider of the single-trait fit (fit_mcp_gpu.cuh) when the blocks are
// dealt to ranks (as run_full_mpi.cuh deals the LD chains). Each rank holds its blocks in its own memory and on its own
// GPU (AddTermsGpu) and runs the device pass on them; the per-block results (ll, score, AI) go into one flat buffer of
// all B blocks (zeros for the blocks of other ranks), summed on rank 0 and broadcast, so that every rank holds the
// same numbers bit for bit and the driver takes the same step everywhere. One rank: the plain device pass.
#ifndef GCORREML_RANK_PASS_CUH
#define GCORREML_RANK_PASS_CUH

#include <climits>
#include <mpi.h>
#include <stdexcept>
#include <vector>
#include "add_terms_gpu.cuh"

namespace gcorreml {

class RankPass {
 public:
  // mine: this rank's blocks (kernels built), idx[i]: the index of mine[i] among the B blocks
  RankPass(const std::vector<AddBlock>& mine, const std::vector<int>& idx, int B, int K, const DiagComponents& diag,
           const GpuPassOpts& o, MPI_Comm comm)
      : dev_(mine, K, diag, o), idx_(idx), B_(B), comm_(comm) {
    np_ = dev_.n_params();
    st_ = 1 + np_ + np_ * np_;
    if (static_cast<long>(B_) * st_ > INT_MAX) throw std::runtime_error("rank_pass: results exceed one MPI message");
    MPI_Comm_rank(comm_, &rank_);
  }
  void set_w(const std::vector<AddBlock>& mine) { dev_.set_w(mine); }
  // diagonal component j of this rank's blocks (d[i]: the block idx[i])
  void set_diag(int j, const std::vector<std::vector<float>>& d) { dev_.set_diag(j, d); }
  // per block b of all B: ll, sc, I (active: as AddTermsGpu::pass)
  void pass(const VectorXd& th, const std::vector<char>* active, std::vector<detail::AddTerms>& out) {
    dev_.pass(th, active, loc_);
    buf_.assign(static_cast<std::size_t>(B_) * st_, 0.0);
    for (std::size_t i = 0; i < idx_.size(); ++i) {
      double* p = buf_.data() + static_cast<std::size_t>(idx_[i]) * st_;
      p[0] = loc_[i].ll;
      for (int a = 0; a < np_; ++a) p[1 + a] = loc_[i].sc[a];
      for (int a = 0; a < np_; ++a)
        for (int c = 0; c < np_; ++c) p[1 + np_ + a * np_ + c] = loc_[i].I(a, c);
    }
    const int n = static_cast<int>(buf_.size());
    MPI_Reduce(rank_ == 0 ? MPI_IN_PLACE : buf_.data(), buf_.data(), n, MPI_DOUBLE, MPI_SUM, 0, comm_);
    MPI_Bcast(buf_.data(), n, MPI_DOUBLE, 0, comm_);
    out.resize(B_);
    for (int b = 0; b < B_; ++b) {
      const double* p = buf_.data() + static_cast<std::size_t>(b) * st_;
      detail::AddTerms& r = out[b];
      r.ll = p[0];
      r.sc = Eigen::Map<const VectorXd>(p + 1, np_);
      r.I = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(p + 1 + np_, np_, np_);
      r.t_fac = r.t_all = 0;
    }
  }
  int n_params() const { return np_; }
  int n_resident() const { return dev_.n_resident(); }
  double kernel_gb() const { return dev_.kernel_gb(); }
  double workspace_gb() const { return dev_.workspace_gb(); }

 private:
  AddTermsGpu dev_;
  std::vector<int> idx_;
  int B_ = 0, np_ = 0, st_ = 0, rank_ = 0;
  MPI_Comm comm_;
  std::vector<detail::AddTerms> loc_;
  std::vector<double> buf_;
};

}  // namespace gcorreml
#endif
