// PI 12-14 ("OK，这个你来让fable 5.2出设计，opus 5.5写，sonnet 5.5测试，你验收")
// Pointer-level comparison of two geno objects through plink4r_api.h. Every product is computed by the package's
// kernels into C++ buffers and compared bit for bit (memcmp); R never sees the matrices.
// Used by geno_construct_check.R via Rcpp::sourceCpp.
// [[Rcpp::depends(plink4r)]]
#include <Rcpp.h>
#include <plink4r_api.h>
#include <random>
#include <string>
#include <vector>
#include <cstring>

namespace {

struct Out {
  std::vector<std::string> check, first;
  std::vector<int> pass;
  std::vector<double> va, vb;
  void add(const std::string& name, bool ok, const std::string& f, double a, double b) {
    check.push_back(name); pass.push_back(ok ? 1 : 0); first.push_back(f); va.push_back(a); vb.push_back(b);
  }
};

std::string at(long idx, long nrow) {
  if (nrow > 0) return "i=" + std::to_string(idx % nrow) + ",j=" + std::to_string(idx / nrow);
  return "i=" + std::to_string(idx);
}

// bitwise comparison of two double buffers; first differing element reported
void cmp(Out& o, const std::string& name, const double* a, const double* b, long len, long nrow) {
  if (len == 0 || std::memcmp(a, b, sizeof(double) * len) == 0) { o.add(name, true, "", NA_REAL, NA_REAL); return; }
  long k = 0;
  while (k < len && std::memcmp(a + k, b + k, sizeof(double)) == 0) ++k;
  o.add(name, false, at(k, nrow), a[k], b[k]);
}

void code_fail(Out& o, const std::string& name, int ca, int cb) {
  o.add(name, false, "api code " + std::to_string(ca) + "/" + std::to_string(cb), NA_REAL, NA_REAL);
}

}  // namespace

// [[Rcpp::export]]
Rcpp::DataFrame geno_pair_check(SEXP ptr_a, SEXP ptr_b, int seed, int threads) {
  Out o;
  int na = 0, pa = 0, da = 0, nb = 0, pb = 0, db = 0;
  int ca = plink4r_geno_info(ptr_a, &na, &pa, &da, nullptr, nullptr, nullptr);
  int cb = plink4r_geno_info(ptr_b, &nb, &pb, &db, nullptr, nullptr, nullptr);
  if (ca || cb) { code_fail(o, "info", ca, cb); goto done; }
  if (na != nb || pa != pb || da != db) {
    o.add("info.n_p_dosage", false, "n,p,dosage", na * 1e6 + pa, nb * 1e6 + pb);
    if (na != nb || pa != pb) goto done;
  } else {
    o.add("info.n_p_dosage", true, "", NA_REAL, NA_REAL);
  }
  {
    const int n = na, p = pa;
    const long np = (long) n * p;
    std::vector<double> ma(p), sa(p), xa(p), mb(p), sb(p), xb(p);
    ca = plink4r_geno_info(ptr_a, &na, &pa, &da, ma.data(), sa.data(), xa.data());
    cb = plink4r_geno_info(ptr_b, &nb, &pb, &db, mb.data(), sb.data(), xb.data());
    if (ca || cb) { code_fail(o, "info.stats", ca, cb); goto done; }
    cmp(o, "info.mean", ma.data(), mb.data(), p, 0);
    cmp(o, "info.sd", sa.data(), sb.data(), p, 0);
    cmp(o, "info.n_miss", xa.data(), xb.data(), p, 0);

    std::vector<int> cols(p);
    for (int j = 0; j < p; ++j) cols[j] = j;
    std::vector<double> A(np), B(np);
    for (int sc = 0; sc <= 1; ++sc) {
      std::string s = sc ? "scale1" : "scale0";
      ca = plink4r_geno_cols(ptr_a, sc, cols.data(), p, A.data(), threads);
      cb = plink4r_geno_cols(ptr_b, sc, cols.data(), p, B.data(), threads);
      if (ca || cb) code_fail(o, "cols." + s, ca, cb); else cmp(o, "cols." + s, A.data(), B.data(), np, n);
    }
    {
      const long pp = (long) p * p;
      std::vector<double> XA(pp), XB(pp);
      for (int sc = 0; sc <= 1; ++sc) {
        std::string s = sc ? "scale1" : "scale0";
        ca = plink4r_geno_xtx(ptr_a, sc, XA.data(), threads);
        cb = plink4r_geno_xtx(ptr_b, sc, XB.data(), threads);
        if (ca || cb) code_fail(o, "xtx." + s, ca, cb); else cmp(o, "xtx." + s, XA.data(), XB.data(), pp, p);
      }
    }
    std::mt19937_64 rng((unsigned long long) seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.1, 2.0);
    const int k = 3;
    std::vector<double> Mr((long) n * k), Br((long) p * k), w(n);
    for (auto& v : Mr) v = nd(rng);
    for (auto& v : Br) v = nd(rng);
    for (auto& v : w) v = ud(rng);
    {
      std::vector<double> RA((long) p * k), RB((long) p * k);
      for (int sc = 0; sc <= 1; ++sc) {
        std::string s = sc ? "scale1" : "scale0";
        ca = plink4r_geno_xtm(ptr_a, sc, Mr.data(), k, RA.data(), threads);
        cb = plink4r_geno_xtm(ptr_b, sc, Mr.data(), k, RB.data(), threads);
        if (ca || cb) code_fail(o, "xtm." + s, ca, cb); else cmp(o, "xtm." + s, RA.data(), RB.data(), (long) p * k, p);
      }
    }
    {
      std::vector<double> RA((long) n * k), RB((long) n * k);
      for (int sc = 0; sc <= 1; ++sc) {
        std::string s = sc ? "scale1" : "scale0";
        ca = plink4r_geno_mx(ptr_a, sc, Br.data(), k, RA.data(), threads);
        cb = plink4r_geno_mx(ptr_b, sc, Br.data(), k, RB.data(), threads);
        if (ca || cb) code_fail(o, "mx." + s, ca, cb); else cmp(o, "mx." + s, RA.data(), RB.data(), (long) n * k, n);
      }
    }
    {
      const long pp = (long) p * p;
      std::vector<double> XA(pp), XB(pp), wa(n), wb(n);
      for (int sc = 0; sc <= 1; ++sc) {
        std::string s = sc ? "scale1" : "scale0";
        ca = plink4r_geno_xtwx_bin(ptr_a, sc, w.data(), XA.data(), wa.data(), threads);
        cb = plink4r_geno_xtwx_bin(ptr_b, sc, w.data(), XB.data(), wb.data(), threads);
        if (ca || cb) { code_fail(o, "xtwx_bin." + s, ca, cb); continue; }
        cmp(o, "xtwx_bin." + s, XA.data(), XB.data(), pp, p);
        cmp(o, "xtwx_bin.w." + s, wa.data(), wb.data(), n, 0);
      }
    }
  }
done:
  return Rcpp::DataFrame::create(Rcpp::Named("check") = o.check, Rcpp::Named("pass") = Rcpp::LogicalVector(o.pass.begin(), o.pass.end()),
                                 Rcpp::Named("first") = o.first, Rcpp::Named("a") = o.va, Rcpp::Named("b") = o.vb,
                                 Rcpp::Named("stringsAsFactors") = false);
}

// Calls every table entry once on the R main thread (the header's rule for entries used later).
// [[Rcpp::export]]
int geno_api_warm(SEXP ptr) {
  int n, p, d;
  int c = plink4r_geno_info(ptr, &n, &p, &d, nullptr, nullptr, nullptr);
  plink4r_geno_xtm(ptr, 0, nullptr, 0, nullptr, 1);
  plink4r_geno_mx(ptr, 0, nullptr, 0, nullptr, 1);
  plink4r_geno_cols(ptr, 0, nullptr, 0, nullptr, 1);
  return c;
}
