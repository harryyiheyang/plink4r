// Stratified LD score regression of one trait (sldsc_univ()): the joint GLS of sldsc_kernel.h with T = 1, i.e.
// LDSC weights 1 / max(ld_floor, L_j0) / (2 (a + N h2 L_j0 / M)^2), universal ridge with lambda by LOBO, LOBO
// jackknife standard errors.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "sldsc_rcpp.h"

// z: M z-scores; N: the trait's sample size; L: M x C LD scores (column 0 the base); block: 0-based LD block of
// every row (sorted); acov: C annotation sums over the reference SNPs; M_ref: number of reference SNPs.
// [[Rcpp::export]]
Rcpp::List sldsc_univ_cpp(const Eigen::Map<Eigen::VectorXd> z, double N, const Eigen::Map<Eigen::MatrixXd> L,
                          const Rcpp::IntegerVector& block, const Eigen::Map<Eigen::VectorXd> acov, double M_ref,
                          const Rcpp::List& control) {
  using namespace plink4r::sldsc;
  if (L.rows() != z.size() || block.size() != z.size()) Rcpp::stop("inputs differ in length");
  Input in;
  in.L = L;
  in.Z = z;
  in.N = Eigen::VectorXd::Constant(1, N);
  in.start = block_starts(block);
  in.acov = acov;
  in.M_ref = M_ref;
  try {
    const Result r = fit_joint(in, control_from(control));
    const int C = in.C();
    return Rcpp::List::create(
        Rcpp::Named("intercept") = r.coef(0, 0), Rcpp::Named("intercept.se") = r.se(0, 0),
        Rcpp::Named("h2") = r.total[0], Rcpp::Named("h2.se") = r.total_se[0],
        Rcpp::Named("tau") = Rcpp::wrap(Eigen::VectorXd(r.coef.col(0).tail(C))),
        Rcpp::Named("tau.se") = Rcpp::wrap(Eigen::VectorXd(r.se.col(0).tail(C))),
        Rcpp::Named("lambda") = r.lambda, Rcpp::Named("cv") = Rcpp::wrap(r.cv),
        Rcpp::Named("jk_h2") = Rcpp::wrap(Eigen::VectorXd(r.jk_total.col(0))),
        Rcpp::Named("B") = in.B(), Rcpp::Named("M") = in.Z.rows(), Rcpp::Named("dropped") = Rcpp::wrap(r.dropped));
  } catch (const std::exception& e) {
    Rcpp::stop(e.what());
  }
}
