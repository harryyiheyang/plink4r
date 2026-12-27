// gxe_kin_stream_cpp: gene-environment interaction of every variant of a PGEN or BED against the null
// model of gwas_kin_stream.cpp (the plink4r::KinNull of kin_sparse.h: linear, logistic or Cox, with a sparse
// kinship or with no related sample), streamed in blocks; the genotype matrix is never formed and no table of the
// results either: the rows of a group of blocks are written to the result file as soon as they are computed, each
// one CHR, BP, A1, A2 of the variant as its .bim / .pvar line has them, then its statistics (ResultText,
// variant_text.h).
//
// The null model is the one of the association test, with the same kinship parameter; the exposures are columns
// of its design. For a variant g (centred, missing call = mean) and the S columns e_0 = 1, e_1, ..., e_{S-1}
// (exposures, then interaction covariates), Z = [g e_0, ..., g e_{S-1}] and, with Omega, P, r, Q of the null
// model (gwas_kin_stream.cpp),
//   c = Z' r (S),   A = Z' P Z = Z' Omega Z - (Q' Z)' (Q' Z) (S x S),   beta = A^-1 c,   Var(beta) = A^-1:
// one step from the null model for all S coefficients (generalised least squares for the linear model). The
// first entries, c_0 and A_00, are the association test of gwas_kin_stream.cpp (the marginal effect of g); the
// interaction test is the Wald test of the exposure coefficients of beta, the joint test that of g with them.
// Z_j' Omega Z_l has two parts: sum_i om_i e_ij e_il g_i^2 and, for the related samples, u_j' u_l with
// u_j = L^-1 (s_r o g_r o e_j) (S sparse triangular solves per variant with the factor of the null model). The
// n-long sums are entries of L1' G and L2' (G o G) per block: L1 = [Q o e_j | r o e_j], L2 = [om o e_j o e_l]
// (j <= l). A variant whose A_jj lost more than 1 - 1 / kKappaMax of Z_j' Omega Z_j to the subtraction is
// recomputed from Z - Vb Q' Z when the null model has Vb; without it (life-table Cox and Bernstein models) A is kept,
// and A_00 is taken as 0 (no statistics) below kSingular of g' Omega g, as in gwas_kin_stream.cpp. A variant whose
// coefficients cannot be told apart (interaction_rank.h) has the marginal test only.
// A null model with `robust` (kin_sparse.h) also gives the sandwich variance A^-1 B A^-1, with M = Q'Z and
//   B = sum_i (r_i Z_i - Phi_i M)'(r_i Z_i - Phi_i M) = Z'R2 Z - M2'M - M'M2 + M'(Phi'Phi)M,   M2 = (r o Phi)'Z,
// R2 = diag(r^2), from the columns r o Phi o e_j in L1 and r^2 o e_j o e_l in L2.
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "interaction_rank.h"
#include "kin_sparse.h"
#include "la_dispatch.h"
#include "p_value.h"
#include "scan_block.h"
#include "resources.h"

namespace {

using plink4r::kScanRowChunk;
constexpr double kKappaMax = 1e4;        // explicit projection when g' Omega g / A exceeds this
constexpr double kSingular = 1e-9;       // without Vb: A below this share of g' Omega g is taken as 0
constexpr double kRowBytes = 512.0;      // text of a variant while its block is written, for the memory budget

inline double dot(const double* a, const double* b, int len) {
  double s = 0.0;
  for (int i = 0; i < len; ++i) s += a[i] * b[i];
  return s;
}

inline int pair_index(int S, int j, int l) {
  if (j > l) std::swap(j, l);
  return j * S - j * (j - 1) / 2 + (l - j);
}

// The null model and the interaction columns, shared by all threads.
struct Pre {
  int n = 0, k = 0, S = 0, P = 0, m1 = 0, m2 = 0, nr = 0;
  double int_tol = 0;          // interaction_identified()
  const plink4r::KinNull* N = nullptr;
  std::vector<double> L1;      // n x (k S + S): Q o e_j (j = 0..S-1), then r o e_j; robust: then r o Phi o e_j (k S)
  std::vector<double> L2;      // n x P: om o e_j o e_l, j <= l; robust: then r^2 o e_j o e_l (P)
  std::vector<double> E;       // n x S: 1, e_1, ..., e_{S-1}
  Eigen::MatrixXd Er;          // nr x S: s_q e_j of the related samples, in the order of the factor
  const double* Vb = nullptr;  // n x k; nullptr when the null model has no sample-level basis of its columns
  const double* om = nullptr;  // n
};

void build_pre(Pre& pre, const plink4r::KinNull& NM, const Rcpp::NumericMatrix& Ex) {
  const int n = NM.n, k = NM.p, S = Ex.ncol() + 1;
  const std::size_t N = n;
  pre.n = n; pre.k = k; pre.S = S; pre.P = S * (S + 1) / 2; pre.m1 = k * S + S; pre.m2 = pre.P;
  if (NM.robust) { pre.m1 += k * S; pre.m2 += pre.P; }
  pre.nr = NM.K.nr; pre.N = &NM;
  pre.Vb = NM.Vb.empty() ? nullptr : NM.Vb.data(); pre.om = NM.om.data();
  pre.E.resize(N * S);
  for (std::size_t i = 0; i < N; ++i) pre.E[i] = 1.0;
  for (int j = 1; j < S; ++j)
    for (std::size_t i = 0; i < N; ++i) pre.E[j * N + i] = Ex(i, j - 1);
  const double* Q = NM.L1.data();
  const double* r = Q + static_cast<std::size_t>(k) * N;
  pre.L1.resize(N * pre.m1);
  for (int j = 0; j < S; ++j) {
    const double* e = &pre.E[j * N];
    for (int c = 0; c < k; ++c) {
      double* d = &pre.L1[static_cast<std::size_t>(j * k + c) * N];
      const double* q = Q + c * N;
      for (std::size_t i = 0; i < N; ++i) d[i] = q[i] * e[i];
    }
    double* d = &pre.L1[static_cast<std::size_t>(k * S + j) * N];
    for (std::size_t i = 0; i < N; ++i) d[i] = r[i] * e[i];
    if (!NM.robust) continue;
    for (int c = 0; c < k; ++c) {
      double* d2 = &pre.L1[static_cast<std::size_t>(k * S + S + j * k + c) * N];
      const double* f = Q + static_cast<std::size_t>(k + 1 + c) * N;
      for (std::size_t i = 0; i < N; ++i) d2[i] = f[i] * e[i];
    }
  }
  pre.L2.resize(N * pre.m2);
  for (int j = 0; j < S; ++j)
    for (int l = j; l < S; ++l) {
      const double* ej = &pre.E[j * N];
      const double* el = &pre.E[l * N];
      double* d = &pre.L2[static_cast<std::size_t>(pair_index(S, j, l)) * N];
      for (std::size_t i = 0; i < N; ++i) d[i] = pre.om[i] * ej[i] * el[i];
      if (!NM.robust) continue;
      double* d2 = &pre.L2[static_cast<std::size_t>(pre.P + pair_index(S, j, l)) * N];
      for (std::size_t i = 0; i < N; ++i) d2[i] = r[i] * r[i] * ej[i] * el[i];
    }
  pre.Er.resize(pre.nr, S);
  for (int q = 0; q < pre.nr; ++q)
    for (int j = 0; j < S; ++j) pre.Er(q, j) = NM.ss[q] * pre.E[j * N + NM.rs[q]];
}

// Variants of one thread: their compact genotypes (scan_block.h) and the block products.
struct Worker : plink4r::ScanBlock {
  std::vector<double> G, G2, C1, C2, z, Zt;
  std::vector<char> sing;          // the coefficients of the variant are not identified
  Eigen::MatrixXd U;               // nr x S: the related samples' scaled columns of Z, then L^-1 of them
  void init(const Pre& pre, int capacity, bool dos) {
    ScanBlock::init(capacity, pre.n, dos);
    sing.assign(cap, 0);
    const std::size_t R = std::min(kScanRowChunk, n);
    G.assign(R * cap, 0.0); G2.assign(R * cap, 0.0);
    C1.assign(static_cast<std::size_t>(pre.m1) * cap, 0.0);
    C2.assign(static_cast<std::size_t>(pre.m2) * cap, 0.0);
    U.resize(pre.nr, pre.S);
  }
  // U' U of U = L^-1 [s_r o g_r o e_j] for slot s (S x S, the related samples' part of Z' Omega Z)
  void related(const Pre& pre, int s, Eigen::MatrixXd& R) {
    const int* rs = pre.N->rs.data();
    for (int q = 0; q < pre.nr; ++q) U.row(q) = value(s, rs[q]) * pre.Er.row(q);
    pre.N->llt.matrixL().solveInPlace(U);
    R.noalias() = U.transpose() * U;
  }
};

// A (S x S) of slot s from Zt = Z - Vb M (M = Q' Z, k x S): Zt' Omega Zt.
void explicit_projection(const Pre& pre, Worker& wk, int s, const double* M, double* A) {
  const int n = pre.n, k = pre.k, S = pre.S;
  const std::size_t N = n;
  if (wk.z.empty()) { wk.z.resize(N); wk.Zt.resize(N * S); }
  wk.centred(s, 0, n, wk.z.data());
  for (int j = 0; j < S; ++j) {
    double* zt = &wk.Zt[j * N];
    const double* e = &pre.E[j * N];
    for (std::size_t i = 0; i < N; ++i) zt[i] = wk.z[i] * e[i];
    for (int c = 0; c < k; ++c) {
      const double m = M[j * k + c];
      const double* v = pre.Vb + c * N;
      for (std::size_t i = 0; i < N; ++i) zt[i] -= v[i] * m;
    }
  }
  for (int j = 0; j < S; ++j)
    for (int l = j; l < S; ++l) {
      const double* a = &wk.Zt[j * N];
      const double* b = &wk.Zt[l * N];
      double sa = 0.0;
      for (std::size_t i = 0; i < N; ++i) sa += pre.om[i] * a[i] * b[i];
      A[j + l * S] = A[l + j * S] = sa;
    }
  if (pre.nr == 0) return;
  for (int q = 0; q < pre.nr; ++q)
    for (int j = 0; j < S; ++j) wk.U(q, j) = pre.N->ss[q] * wk.Zt[j * N + pre.N->rs[q]];
  pre.N->llt.matrixL().solveInPlace(wk.U);
  Eigen::Map<Eigen::MatrixXd> Am(A, S, S);
  Am.noalias() += wk.U.transpose() * wk.U;
}

// c (S), A (S x S) and (robust) B (S x S) of the nb slots of the worker; returns the number of explicit projections.
int block_stats(const Pre& pre, Worker& wk, int nb, double* cc, double* AA, double* BB) {
  const int n = pre.n, k = pre.k, S = pre.S, m1 = pre.m1, m2 = pre.m2, kS = k * S;
  const plink4r::LaFns& LA = plink4r::la();
  for (int row0 = 0; row0 < n; row0 += kScanRowChunk) {
    const int rows = std::min(kScanRowChunk, n - row0);
    for (int s = 0; s < nb; ++s) {
      double* g = &wk.G[static_cast<std::size_t>(s) * rows];
      double* g2 = &wk.G2[static_cast<std::size_t>(s) * rows];
      wk.centred(s, row0, rows, g);
      for (int i = 0; i < rows; ++i) g2[i] = g[i] * g[i];
    }
    const int beta = row0 > 0;
    LA.dgemm_tn(&pre.L1[row0], rows, m1, n, wk.G.data(), nb, rows, wk.C1.data(), m1, beta);
    LA.dgemm_tn(&pre.L2[row0], rows, m2, n, wk.G2.data(), nb, rows, wk.C2.data(), m2, beta);
  }
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(S, S);
  std::vector<double> zoz(S);
  int nexp = 0;
  for (int s = 0; s < nb; ++s) {
    wk.sing[s] = 0;
    if (wk.mono[s]) continue;
    double* c = cc + static_cast<std::size_t>(s) * S;
    double* A = AA + static_cast<std::size_t>(s) * S * S;
    const double* M = &wk.C1[static_cast<std::size_t>(s) * m1];
    const double* c2 = &wk.C2[static_cast<std::size_t>(s) * m2];
    if (pre.nr > 0) wk.related(pre, s, R);
    bool ill = false;
    for (int j = 0; j < S; ++j) {
      for (int l = 0; l < S; ++l) A[j + l * S] = c2[pair_index(S, j, l)] + R(j, l) - dot(M + j * k, M + l * k, k);
      zoz[j] = c2[pair_index(S, j, j)] + R(j, j);
      if (!(A[j + j * S] > zoz[j] / kKappaMax)) ill = true;
    }
    for (int j = 0; j < S; ++j) c[j] = M[kS + j];
    if (pre.N->robust) {
      const Eigen::Map<const Eigen::MatrixXd> Mm(M, k, S), M2(M + kS + S, k, S);
      Eigen::Map<Eigen::MatrixXd> B(BB + static_cast<std::size_t>(s) * S * S, S, S);
      const Eigen::MatrixXd cross = M2.transpose() * Mm;
      B.noalias() = Mm.transpose() * (pre.N->PhiPhi * Mm);
      B -= cross + cross.transpose();
      for (int j = 0; j < S; ++j)
        for (int l = 0; l < S; ++l) B(j, l) += c2[pre.P + pair_index(S, j, l)];
    }
    if (ill && pre.Vb) { explicit_projection(pre, wk, s, M, A); ++nexp; }
    if (!pre.Vb && !(A[0] > zoz[0] * kSingular)) A[0] = 0.0;
    wk.sing[s] = !plink4r::interaction_identified(A, zoz.data(), S, pre.int_tol);
  }
  return nexp;
}

}  // namespace

// file: the genotype file as opened (geno_table.h; the external pointer of geno_file()): a BED counts A1 = .bim
// column 5, a PGEN the ALT allele of each variant. out: the text file to write: after CHR, BP, A1, A2 of each
// variant A1Freq, N, the association test of g (BETA_MARGINAL, SE_MARGINAL, P_MARGINAL), BETA and SE of G and of each interaction term
// (the columns of Z = [g, g e_1, ...], named by the columns of E), and the Wald tests of the exposure terms (P_INT)
// and of g with them (P_JOINT); with a robust null model also the robust standard errors and tests, in the columns
// of gxe_stream_cpp; NA for a variant without statistics (no variation among the samples), and all but the
// marginal test for one whose coefficients are not identified (int_tol: interaction_identified()).
// sample_idx: 0-based file rows of the analysed
// samples. null: external pointer to the plink4r::KinNull of the analysis samples (in the order of sample_idx),
// projected. E: n x (S - 1), the n_exp exposures first, then the interaction covariates (columns of the design of
// the null model, centred or not), with their names. block: variants per thread (0 = from mem_gb).
// [[Rcpp::export]]
Rcpp::List gxe_kin_stream_cpp(SEXP file,
                             const std::string& out, Rcpp::IntegerVector sample_idx, SEXP null,
                             Rcpp::NumericMatrix E, int n_exp, double int_tol, int threads, double mem_gb, int block) {
  const int T = plink4r::resolve_threads(threads);
  mem_gb = plink4r::resolve_mem_gb(mem_gb, T);
  const Rcpp::XPtr<plink4r::KinNull> np(null);
  const plink4r::KinNull& NM = *np;
  const plink4r::Kin& K = NM.K;
  const int ns = sample_idx.size(), k = NM.p, S = E.ncol() + 1;
  if (NM.n != ns || NM.L1.size() != static_cast<std::size_t>(ns) * (NM.robust ? 2 * k + 1 : k + 1) || E.nrow() != ns)
    Rcpp::stop("the null model does not match the samples");
  if (n_exp < 1 || n_exp > S - 1) Rcpp::stop("n_exp out of range");
  const plink4r::GenoTable& gt = plink4r::geno_table(file);
  plink4r::ScanFile F(gt, sample_idx, T);
  const bool dos = F.dosage;
  const int p = static_cast<int>(F.vi.size());

  const std::size_t N = ns;
  Pre pre;
  build_pre(pre, NM, E);
  pre.int_tol = int_tol;

  // block size from the memory budget
  const double shared = 8.0 * N * (pre.m1 + pre.m2 + S + k + 1.0) + 16.0 * (2.0 * K.pairs + K.nr) * 3 +
                        8.0 * K.nr * S;
  const double per_var = plink4r::ScanBlock::var_bytes(ns, dos) + 16.0 * std::min<int>(kScanRowChunk, ns) +
                         8.0 * (pre.m1 + pre.m2) + 8.0 * (S + 2 * S * S + 4) + kRowBytes;
  const double per_thread = 8.0 * N * (1 + S) + 8.0 * K.nr * S + F.thread_bytes();
  const int b = plink4r::scan_block_size(block, mem_gb, shared, per_thread, per_var, p, ns, T);

  std::vector<std::string> statistics = {"A1Freq", "N", "BETA_MARGINAL", "SE_MARGINAL", "P_MARGINAL"};
  const bool robust = NM.robust;
  if (robust) { statistics.push_back("SE_MARGINAL_ROBUST"); statistics.push_back("P_MARGINAL_ROBUST"); }
  {
    const Rcpp::List dn = E.attr("dimnames");
    if (dn.size() != 2 || Rf_isNull(dn[1])) Rcpp::stop("E has no column names");
    const Rcpp::CharacterVector terms = dn[1];
    for (int q = 0; q < S; ++q) {
      const std::string nm = q == 0 ? std::string("G") : "GxE_" + Rcpp::as<std::string>(terms[q - 1]);
      statistics.push_back("BETA_" + nm); statistics.push_back("SE_" + nm);
      if (robust) statistics.push_back("SE_ROBUST_" + nm);
    }
  }
  statistics.push_back("P_INT"); statistics.push_back("P_JOINT");
  if (robust) { statistics.push_back("P_INT_ROBUST"); statistics.push_back("P_JOINT_ROBUST"); }
  const std::size_t nv = statistics.size() - 1;
  plink4r::ResultText text(gt.variants, out, statistics);
  std::vector<Worker> wk(T);
  std::vector<std::vector<double>> cbuf(T), abuf(T), bbuf(T), nbuf(T), sbuf(T), vbuf(T);
  std::vector<std::string> rows(T);
  for (int t = 0; t < T; ++t) {
    wk[t].init(pre, b, dos);
    cbuf[t].resize(static_cast<std::size_t>(b) * S);
    abuf[t].resize(static_cast<std::size_t>(b) * S * S);
    if (robust) bbuf[t].resize(static_cast<std::size_t>(b) * S * S);
    nbuf[t].resize(b); sbuf[t].resize(b);
    vbuf[t].resize(nv);
  }
  std::vector<int> bad(T, -1);
  int nexp = 0;
  long long n_mono = 0, n_sing = 0;

  for (long long c0 = 0; c0 < p; c0 += static_cast<long long>(b) * T) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(T) reduction(+ : nexp, n_mono, n_sing)
#endif
    for (int t = 0; t < T; ++t) {
      std::string& o = rows[t];
      o.clear();
      const int th = plink4r::thread_id();
      Worker& W = wk[th];
      const long long j0 = c0 + static_cast<long long>(t) * b;
      if (j0 >= p) continue;
      const int nb = static_cast<int>(std::min<long long>(b, p - j0));
      double* n_obs = nbuf[th].data();
      double* a1_sum = sbuf[th].data();
      const long long failed = W.read(F, j0, nb, th, n_obs, a1_sum);
      if (failed >= 0) bad[th] = static_cast<int>(failed);
      double* cc = cbuf[th].data();
      double* AA = abuf[th].data();
      double* BB = robust ? bbuf[th].data() : nullptr;
      nexp += block_stats(pre, W, nb, cc, AA, BB);
      double* v0 = vbuf[th].data();  // A1Freq, then the columns `statistics` after N
      for (int s = 0; s < nb; ++s) {
        const long long j = j0 + s;
        std::fill(v0, v0 + nv, NA_REAL);
        double* v = v0;
        *v++ = a1_sum[s] / (2 * n_obs[s]);
        for (;;) {  // the statistics of the variant, as far as they can be computed
          if (W.mono[s]) { ++n_mono; break; }
          Eigen::Map<const Eigen::MatrixXd> A(AA + static_cast<std::size_t>(s) * S * S, S, S);
          Eigen::Map<const Eigen::VectorXd> c(cc + static_cast<std::size_t>(s) * S, S);
          if (!(A(0, 0) > 0)) { ++n_sing; break; }
          // the association test of g (the model without the interaction terms)
          const double beta_m = c[0] / A(0, 0), se_m = std::sqrt(1.0 / A(0, 0));
          *v++ = beta_m; *v++ = se_m; *v++ = plink4r::p_z(beta_m / se_m);
          if (robust) {
            const double se_r = std::sqrt(BB[static_cast<std::size_t>(s) * S * S]) / A(0, 0);
            *v++ = se_r; *v++ = plink4r::p_z(beta_m / se_r);
          }
          if (W.sing[s]) { ++n_sing; break; }
          const Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
          const Eigen::MatrixXd Ainv = ldlt.solve(Eigen::MatrixXd::Identity(S, S));
          const Eigen::VectorXd bt = Ainv * c;
          Eigen::MatrixXd Vr;
          if (robust) Vr = Ainv * Eigen::Map<const Eigen::MatrixXd>(BB + static_cast<std::size_t>(s) * S * S, S, S) * Ainv;
          for (int q = 0; q < S; ++q) {
            *v++ = bt[q]; *v++ = std::sqrt(Ainv(q, q));
            if (robust) *v++ = std::sqrt(Vr(q, q));
          }
          // Wald tests of the exposure interactions (terms 1..n_exp) and of g with them (0..n_exp)
          const Eigen::VectorXd bi = bt.segment(1, n_exp), bj = bt.head(n_exp + 1);
          auto tests = [&](const Eigen::MatrixXd& Var) {
            *v++ = plink4r::p_chisq(bi.dot(Var.block(1, 1, n_exp, n_exp).ldlt().solve(bi)), n_exp);
            *v++ = plink4r::p_chisq(bj.dot(Var.topLeftCorner(n_exp + 1, n_exp + 1).ldlt().solve(bj)), n_exp + 1);
          };
          tests(Ainv);
          if (robust) tests(Vr);
          break;
        }
        text.row(o, static_cast<std::size_t>(F.vi[j]), static_cast<long long>(n_obs[s]), v0);
      }
    }
    for (int t = 0; t < T; ++t)
      if (bad[t] >= 0) Rcpp::stop(F.failure(bad[t]));
    for (int t = 0; t < T; ++t) text.write(rows[t]);
    Rcpp::checkUserInterrupt();
  }
  text.finish();

  Rcpp::List res;
  res["variants"] = p; res["bytes"] = text.bytes();
  res["monomorphic"] = static_cast<double>(n_mono); res["singular"] = static_cast<double>(n_sing);
  res["explicit"] = nexp; res["block"] = b; res["threads"] = T; res["mem_gb"] = mem_gb; res["dosage"] = dos;
  res["simd"] = std::string(plink4r::la().isa); res["n_related"] = K.nr;
  res["pairs"] = static_cast<double>(K.pairs);
  return res;
}
