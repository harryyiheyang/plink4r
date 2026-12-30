// Python's entries to the null models of the scans (core/null_models.h). Each gives a dict of the estimates; `null` is the
// model as a scan reads it, `keep` the 0-based columns of X used.
#include <memory>
#include "null_models.h"
#include "py_types.h"

using plink4r::NullModel;

namespace {

using Vec = Array<double>;
using Int = Array<int>;

plink4r::KinPairs pairs(const Int& i, const Int& j, const Vec& v) { return {view(i), view(j), view(v)}; }

// The entries that every fit has.
template <class Fit>
py::dict common(Fit& f) {
  const int rank = f.null->p, n_related = f.null->K.nr;
  const double n_pairs = static_cast<double>(f.null->K.pairs);
  return py::dict(py::arg("beta") = array(f.beta), py::arg("keep") = array(f.keep), py::arg("rank") = rank,
                  py::arg("n_related") = n_related, py::arg("pairs") = n_pairs, py::arg("null") = std::move(f.null));
}
// The entries of a fit that searched for h.
template <class Fit>
py::dict searched(Fit& f) {
  py::dict d = common(f);
  d["h"] = f.h; d["h_bound"] = f.h_bound; d["m2l"] = f.m2l; d["m2l_0"] = f.m2l_0; d["evals"] = f.evals;
  return d;
}
template <class Fit>
void iterated(py::dict& d, const Fit& f) { d["iterations"] = f.iterations; d["converged"] = f.converged; }

// Runs a fit without the interpreter lock.
template <class F>
auto unlocked(F fit) { Unlocked u; return fit(); }

py::dict linear(const Vec& y, const Vec& X) {
  const auto yv = view(y); const auto Xv = matrix_view(X);
  auto f = unlocked([&] { return plink4r::linear_null(yv, Xv); });
  return common(f);
}

py::dict logistic(const Vec& y, const Vec& X, int max_iter, double tol, double mu_min) {
  const auto yv = view(y); const auto Xv = matrix_view(X);
  auto f = unlocked([&] { return plink4r::logistic_null(yv, Xv, max_iter, tol, mu_min); });
  py::dict d = common(f);
  iterated(d, f);
  return d;
}

py::dict cox(const Vec& time, const Vec& status, const Vec& X, int max_iter, double mu_eps, double f_tol, double rank_tol) {
  const auto tv = view(time), sv = view(status); const auto Xv = matrix_view(X);
  auto f = unlocked([&] { return plink4r::cox_null(tv, sv, Xv, max_iter, mu_eps, f_tol, rank_tol, true); });
  py::dict d = common(f);
  iterated(d, f);
  d["m2l"] = f.m2l; d["base_time"] = array(f.base_time); d["base_cumhaz"] = array(f.base_cumhaz);
  return d;
}

template <class Fit>
py::dict bernstein_result(Fit& f, py::dict d) {
  iterated(d, f);
  d["delta"] = array(f.delta); d["support"] = py::make_tuple(f.a, f.b); d["loglik"] = f.loglik; d["hy"] = array(f.hy);
  return d;
}
py::dict bernstein(const Vec& y, const Vec& X, int order, double tail, int max_iter, double tol, double rank_tol) {
  const auto yv = view(y); const auto Xv = matrix_view(X);
  auto f = unlocked([&] { return plink4r::bernstein_null(yv, Xv, order, tail, max_iter, tol, rank_tol, true); });
  return bernstein_result(f, common(f));
}
py::dict tau_bernstein(const Vec& y, const Vec& X, const Int& ki, const Int& kj, const Vec& kv, double diag, int order,
                       double tail, int max_iter, double tol, double h_max, double h_tol, int max_eval, double rank_tol) {
  const auto yv = view(y); const auto Xv = matrix_view(X); const auto K = pairs(ki, kj, kv);
  auto f = unlocked([&] {
    return plink4r::reml_tau_bernstein(yv, Xv, K, diag, order, tail, max_iter, tol, h_max, h_tol, max_eval, rank_tol, true);
  });
  return bernstein_result(f, searched(f));
}

py::dict tau_gaussian(const Vec& y, const Vec& X, const Int& ki, const Int& kj, const Vec& kv, double diag, double h_max,
                      double tol, int max_eval, double rank_tol) {
  const auto yv = view(y); const auto Xv = matrix_view(X); const auto K = pairs(ki, kj, kv);
  auto f = unlocked([&] { return plink4r::reml_tau_gaussian(yv, Xv, K, diag, h_max, tol, max_eval, rank_tol, {}, 1.0, true); });
  py::dict d = searched(f);
  d["s2g"] = f.s2g; d["s2e"] = f.s2e;
  return d;
}

py::dict tau_binomial(const Vec& y, const Vec& X, const Int& ki, const Int& kj, const Vec& kv, double diag, double h_max,
                      double tol, int max_iter, int max_eval, double mu_eps, int start_iter, double h_window, double f_tol,
                      double rank_tol) {
  const auto yv = view(y); const auto Xv = matrix_view(X); const auto K = pairs(ki, kj, kv);
  auto f = unlocked([&] {
    return plink4r::reml_tau_binomial(yv, Xv, K, diag, h_max, tol, max_iter, max_eval, mu_eps, start_iter, h_window, f_tol,
                                      rank_tol, {}, {}, true);
  });
  py::dict d = searched(f);
  iterated(d, f);
  return d;
}

py::dict tau_cox(const Vec& time, const Vec& status, const Vec& X, const Int& ki, const Int& kj, const Vec& kv, int n_interval,
                 double h_max, double tol, int max_iter, int max_eval, double mu_eps, double f_tol, double rank_tol) {
  const auto tv = view(time), sv = view(status); const auto Xv = matrix_view(X); const auto K = pairs(ki, kj, kv);
  auto f = unlocked([&] {
    return plink4r::reml_tau_cox(tv, sv, Xv, K, n_interval, h_max, tol, max_iter, max_eval, mu_eps, f_tol, rank_tol, {}, true);
  });
  py::dict d = searched(f);
  iterated(d, f);
  d["n_interval"] = f.n_interval; d["base_time"] = array(f.base_time); d["base_cumhaz"] = array(f.base_cumhaz);
  return d;
}

}  // namespace

void bind_null(py::module_& m) {
  py::class_<NullModel>(m, "NullModel").def_readonly("n", &NullModel::n).def_readonly("rank", &NullModel::p);
  m.def("null_unpenalised", [](const Vec& X, const Vec& resid, const Vec& mu, const std::string& family, double mu_min) {
    const auto Xv = matrix_view(X); const auto r = view(resid), mv = view(mu);
    return unlocked([&] { return plink4r::null_unpenalised(Xv, r, mv, family, mu_min); });
  });
  m.def("linear_null", &linear);
  m.def("logistic_null", &logistic);
  m.def("cox_null", &cox);
  m.def("bernstein_null", &bernstein);
  m.def("reml_tau_gaussian", &tau_gaussian);
  m.def("reml_tau_binomial", &tau_binomial);
  m.def("reml_tau_cox", &tau_cox);
  m.def("reml_tau_bernstein", &tau_bernstein);
}
