// Sizes of panel blocks for the choice of the LD fill model in R (.genotype_fill_ld): per eigen.bin file the eigenpairs
// kept under thresh and whether route L (genotype_fill_chainL.cpp) can read it, from the header and the eigenvalues only
// (U is not read).
// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "eigen_bin.h"
#include "la_dispatch.h"

namespace {

// Copy of eigen_bin.h read_eigen_block, edited: reads the header and the eigenvalues, returns the k read_eigen_block keeps
// under thresh; p4r = the plink4r layout (int16 U).
int eigen_k(const std::string& path, double thresh, bool& p4r) {
  std::ifstream in(path.c_str(), std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::uint64_t size = static_cast<std::uint64_t>(in.tellg());
  in.seekg(0);
  int32_t m = 0, kf = 0;
  plink4r::read_n(in, &m, 1, path);
  plink4r::read_n(in, &kf, 1, path);
  if (m <= 0 || kf <= 0 || kf > m) throw std::runtime_error("bad dimensions: " + path);
  const std::uint64_t sz_sbrc = 16ull + 4ull * kf + 4ull * m * kf;
  const std::uint64_t sz_p4r = 20ull + 12ull * kf + 2ull * m * kf;
  double sum_lambda = 0;
  float file_thresh = 0;
  std::vector<double> lam(kf);
  if (size == sz_p4r) {
    p4r = true;
    plink4r::read_n(in, &sum_lambda, 1, path);
    plink4r::read_n(in, &file_thresh, 1, path);
    plink4r::read_n(in, lam.data(), kf, path);
  } else if (size == sz_sbrc) {
    p4r = false;
    float s = 0;
    plink4r::read_n(in, &s, 1, path);
    sum_lambda = s;
    plink4r::read_n(in, &file_thresh, 1, path);
    std::vector<float> lf(kf);
    plink4r::read_n(in, lf.data(), kf, path);
    for (int j = 0; j < kf; ++j) lam[j] = lf[j];
  } else {
    throw std::runtime_error("unknown eigen.bin layout (size mismatch): " + path);
  }
  int k = kf;
  if (thresh > 0) {
    if (thresh > file_thresh + 1e-6) throw std::runtime_error("thresh exceeds the file cutoff: " + path);
    double cum = 0;
    for (int j = 0; j < kf; ++j) {
      cum += lam[j];
      if (cum >= thresh * sum_lambda) { k = j + 1; break; }
    }
  }
  return k;
}

}  // namespace

// files: eigen.bin of the blocks; thresh as genotype_fill_para(). Returns list(k = eigenpairs kept per block, i16 = TRUE
// when the block has the plink4r int16 layout and this build has the int16 kernel of route L (x86 SSE2)).
// [[Rcpp::export]]
Rcpp::List ld_block_k_cpp(Rcpp::CharacterVector files, double thresh) {
  const int n = files.size();
  Rcpp::IntegerVector k(n);
  Rcpp::LogicalVector i16(n);
  const bool kern = plink4r::la().build_C_chainL != nullptr;
  for (int t = 0; t < n; ++t) {
    bool p4r = false;
    k[t] = eigen_k(Rcpp::as<std::string>(files[t]), thresh, p4r);
    i16[t] = p4r && kern;
  }
  return Rcpp::List::create(Rcpp::Named("k") = k, Rcpp::Named("i16") = i16);
}
