// One Markov draw for the pseudo split. The blockwise recursion is
// z_{b+1} = H_b' z_b + L_b u_{b+1}, L_b L_b' = I - H_b' H_b.
// Factor once per edge, outside the cutoff loop and Gibbs sweeps.
// [[Rcpp::depends(RcppEigen)]]
#include "prs_chain_panel.h"

namespace plink4r { namespace chain {
namespace {
void propagate(const Cross& edge, const Vec& last, Vec& next) {
  using namespace Eigen;
  const int m=last.size(), n=next.size();
  MatrixXd H(m,n);
  for (int j=0; j<n; ++j) {
    const auto* q=edge.q.data()+(size_t)j*edge.ka;
    for (int i=0; i<m; ++i) H(i,j)=q[i]*(double)edge.sc[j];
  }
  MatrixXd covariance=MatrixXd::Identity(n,n);
  covariance.selfadjointView<Lower>().rankUpdate(H.transpose(),-1.);
  Map<VectorXd> innovation(next.data(),n);
  VectorXd value=H.transpose()*Map<const VectorXd>(last.data(),m);
  LLT<MatrixXd> chol(covariance);
  if (chol.info()==Success) value.noalias()+=chol.matrixL()*innovation;
  else {
    // Perfectly correlated directions can give a singular innovation.
    // Accept roundoff at machine precision only. Do not silently fit
    // a different C in the split when a panel is genuinely indefinite.
    SelfAdjointEigenSolver<MatrixXd> eig(covariance);
    if (eig.info()!=Success || eig.eigenvalues().minCoeff() <
        -std::numeric_limits<double>::epsilon()*std::max(m,n))
      throw std::runtime_error("I - H' H is not positive semidefinite; check cross factors");
    value.noalias()+=eig.eigenvectors()*(eig.eigenvalues().cwiseMax(0.).cwiseSqrt().cwiseProduct(innovation));
  }
  if (!value.allFinite()) throw std::runtime_error("non-finite pseudo innovation");
  innovation=value;
}
} // namespace
void correlate_split(Mat& z, const Chain& ch, int threads) {
  std::vector<std::string> errors(ch.runs.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
  for (int i=0; i<(int)ch.runs.size(); ++i) {
    const auto& run=ch.runs[i];
    for (size_t j=1; j<run.size(); ++j) {
      const int b=run[j];
      try { propagate(ch.H[b-1],z[b-1],z[b]); }
      catch (const std::exception& e) {
        errors[i]="pseudo split before fitted block "+std::to_string(b+1)+": "+e.what();
        break;
      }
    }
  }
  for (const auto& error:errors) if (!error.empty()) Rcpp::stop("%s",error.c_str());
}
} }
