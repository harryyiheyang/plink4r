// Stratified LD score regression of T traits jointly (sldsc_multi()): the joint GLS of sldsc_kernel.h, every
// trait pair's intercept (ecov off the diagonal), total (h2 / gcov) and per-annotation tau, with rg and the
// intercept correlation, all from one LOBO jackknife.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include "sldsc_rcpp.h"

// Z: M x T z-scores (complete); N: T sample sizes; L, block, acov, M_ref as sldsc_univ_cpp.
// [[Rcpp::export]]
Rcpp::List sldsc_multi_cpp(const Eigen::Map<Eigen::MatrixXd> Z, const Eigen::Map<Eigen::VectorXd> N,
                           const Eigen::Map<Eigen::MatrixXd> L, const Rcpp::IntegerVector& block,
                           const Eigen::Map<Eigen::VectorXd> acov, double M_ref, const Rcpp::List& control) {
  using namespace plink4r::sldsc;
  if (L.rows() != Z.rows() || block.size() != Z.rows()) Rcpp::stop("inputs differ in length");
  if (!Z.allFinite()) Rcpp::stop("Z has missing values");
  Input in;
  in.L = L;
  in.Z = Z;
  in.N = N;
  in.start = block_starts(block);
  in.acov = acov;
  in.M_ref = M_ref;
  try {
    const Result r = fit_joint(in, control_from(control));
    const int T = in.T(), C = in.C();
    const Pairs pr(T);
    const int P = pr.P();
    Rcpp::IntegerVector t1(P), t2(P);
    Rcpp::NumericVector rg(P), rg_se(P), re(P), re_se(P);
    const Eigen::VectorXd icpt = r.coef.row(0).transpose();
    for (int p = 0; p < P; ++p) {
      t1[p] = pr.s[p] + 1;
      t2[p] = pr.t[p] + 1;
      double a, b;
      pair_ratio(r.total, r.jk_total, pr, p, a, b);
      rg[p] = a;
      rg_se[p] = b;
      pair_ratio(icpt, r.jk_int, pr, p, a, b);
      re[p] = a;
      re_se[p] = b;
    }
    return Rcpp::List::create(
        Rcpp::Named("trait1") = t1, Rcpp::Named("trait2") = t2,
        Rcpp::Named("intercept") = Rcpp::wrap(icpt), Rcpp::Named("intercept.se") = Rcpp::wrap(Eigen::VectorXd(r.se.row(0).transpose())),
        Rcpp::Named("total") = Rcpp::wrap(r.total), Rcpp::Named("total.se") = Rcpp::wrap(r.total_se),
        Rcpp::Named("rg") = rg, Rcpp::Named("rg.se") = rg_se, Rcpp::Named("rho_e") = re, Rcpp::Named("rho_e.se") = re_se,
        Rcpp::Named("tau") = Rcpp::wrap(Eigen::MatrixXd(r.coef.bottomRows(C))),
        Rcpp::Named("tau.se") = Rcpp::wrap(Eigen::MatrixXd(r.se.bottomRows(C))),
        Rcpp::Named("lambda") = r.lambda, Rcpp::Named("cv") = Rcpp::wrap(r.cv),
        Rcpp::Named("jk_total") = Rcpp::wrap(r.jk_total), Rcpp::Named("jk_intercept") = Rcpp::wrap(r.jk_int),
        Rcpp::Named("E") = Rcpp::wrap(r.E), Rcpp::Named("Omega") = Rcpp::wrap(r.Omega),
        Rcpp::Named("B") = in.B(), Rcpp::Named("M") = in.Z.rows(), Rcpp::Named("dropped") = Rcpp::wrap(r.dropped));
  } catch (const std::exception& e) {
    Rcpp::stop(e.what());
  }
}
