// The result tables of gwas() and gxe(): the names of their columns after CHR, BP, A1, A2, and the numbers of a row,
// the same for every model. A row's numbers follow A1Freq and N, which the scan writes (ResultText, variant_text.h).
#ifndef PLINK4R_ASSOC_TABLE_H
#define PLINK4R_ASSOC_TABLE_H
#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include "coef_fit.h"
#include "p_value.h"

namespace plink4r {

// The two-sided P of BETA / SE: df degrees of freedom of its t distribution, kNormal for the normal.
constexpr double kNormal = std::numeric_limits<double>::infinity();
inline double p_statistic(double z, double df) { return std::isinf(df) ? p_z(z) : p_t(z, df); }

// statistic: the name of BETA / SE (T or Z).
inline std::vector<std::string> gwas_columns(const std::string& statistic, bool robust) {
  std::vector<std::string> c = {"A1Freq", "N", "BETA", "SE", statistic, "P"};
  if (robust) { c.push_back("SE_ROBUST"); c.push_back("P_ROBUST"); }
  return c;
}
// df: as p_statistic().
inline void put_gwas(double* v, double beta, double se, double df) {
  const double z = beta / se;
  v[0] = beta; v[1] = se; v[2] = z; v[3] = p_statistic(z, df);
}
inline void put_gwas_robust(double* v, double beta, double se_robust) {
  v[4] = se_robust; v[5] = p_z(beta / se_robust);
}

// terms: the names of the interaction terms.
inline std::vector<std::string> gxe_columns(const std::vector<std::string>& terms, bool robust) {
  std::vector<std::string> c = {"A1Freq", "N", "BETA_MARGINAL", "SE_MARGINAL", "P_MARGINAL"};
  if (robust) { c.push_back("SE_MARGINAL_ROBUST"); c.push_back("P_MARGINAL_ROBUST"); }
  for (std::size_t q = 0; q <= terms.size(); ++q) {
    const std::string nm = q == 0 ? std::string("G") : "GxE_" + terms[q - 1];
    c.push_back("BETA_" + nm); c.push_back("SE_" + nm);
    if (robust) c.push_back("SE_ROBUST_" + nm);
  }
  c.push_back("P_INT"); c.push_back("P_JOINT");
  if (robust) { c.push_back("P_INT_ROBUST"); c.push_back("P_JOINT_ROBUST"); }
  return c;
}
// The marginal test of g; returns where the coefficients go. se_robust: with robust only. df: as p_statistic().
inline double* put_marginal(double* v, double beta, double se, double df, bool robust, double se_robust) {
  const double z = beta / se;
  *v++ = beta; *v++ = se; *v++ = p_statistic(z, df);
  if (robust) { *v++ = se_robust; *v++ = p_z(beta / se_robust); }
  return v;
}
// A coefficient of the model with interactions; returns where the next goes.
inline double* put_coefficient(double* v, double beta, double se, bool robust, double se_robust) {
  *v++ = beta; *v++ = se;
  if (robust) *v++ = se_robust;
  return v;
}
// The Wald tests of the n_exp exposure terms (P_INT) and of g with them (P_JOINT). z_int: beta / se of the first term as
// written, whose test P_INT is when it is the only one.
inline void put_tests(double* v, const CoefFit& f, int n_exp, double z_int, bool robust) {
  *v++ = p_chisq(n_exp == 1 ? z_int * z_int : wald(f.beta, f.V, 1, n_exp), n_exp);
  *v++ = p_chisq(wald(f.beta, f.V, 0, n_exp + 1), n_exp + 1);
  if (!robust) return;
  *v++ = p_chisq(wald(f.beta, f.Vr, 1, n_exp), n_exp);
  *v++ = p_chisq(wald(f.beta, f.Vr, 0, n_exp + 1), n_exp + 1);
}

}  // namespace plink4r
#endif
