// Check of the one-step cross-validation of the single-trait fit: for one value of phi, compare the
// held-out log-likelihood of each fold from the one-step shortcut with the value from a full refit
// on the other folds.
// usage: cv_check_single EIGEN_DIR SNP_TABLE SUMSTATS ANNOT_COLS PHI FOLDS THREADS CLIP_CHI2_MIN
#include <iostream>
#include "../src/fit_flat.hpp"
#include "../src/single_data.hpp"

extern "C" void openblas_set_num_threads(int) __attribute__((weak));
using namespace gcorreml;

int main(int argc, char** argv) try {
  if (argc != 9) throw std::runtime_error("usage: cv_check_single EIGEN_DIR SNP_TABLE SUMSTATS ANNOT_COLS PHI FOLDS THREADS CLIP_CHI2_MIN");
  std::vector<std::string> cols;
  { std::stringstream ss(argv[4]); for (std::string f; std::getline(ss, f, ',');) cols.push_back(f); }
  const double phi = std::stod(argv[5]);
  const int folds = std::stoi(argv[6]), threads = std::stoi(argv[7]);
  if (openblas_set_num_threads) openblas_set_num_threads(1);
  SingleData D = load_single(argv[1], argv[2], argv[3], cols, 0, std::stod(argv[8]), 1000, threads);
  const int B = static_cast<int>(D.blocks.size());
  FlatFit flat = fit_flat(D.lam, D.W, 1, 60, 1e-8, threads);
  SingleOpts o;
  o.threads = threads; o.phi_grid = {phi}; o.cv_folds = folds;
  SingleFit full = fit_strat_single(D.blocks, flat.G(0, 0), flat.E(0, 0), o);
  std::cout.precision(10);
  std::cout << "fold\tone_step\trefit\tdifference\n";
  double s1 = 0, s2 = 0;
  for (int f = 0; f < folds; ++f) {
    std::vector<SingleBlock> train, test;
    for (int b = 0; b < B; ++b) (b % folds == f ? test : train).push_back(std::move(D.blocks[b]));
    SingleFit fit = fit_strat_single(train, flat.G(0, 0), flat.E(0, 0), o);
    double ll = 0;
#pragma omp parallel for schedule(dynamic) num_threads(threads) reduction(+ : ll)
    for (int b = 0; b < static_cast<int>(test.size()); ++b) ll += detail::single_terms(test[b], fit.theta).ll;
    int it = 0, ir = 0;
    for (int b = 0; b < B; ++b) D.blocks[b] = std::move(b % folds == f ? test[it++] : train[ir++]);
    const double one = full.path[0].cv_fold[f];
    std::cout << f << "\t" << one << "\t" << ll << "\t" << one - ll << std::endl;
    s1 += one; s2 += ll;
  }
  std::cout << "sum\t" << s1 << "\t" << s2 << "\t" << s1 - s2 << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "cv_check_single error: " << e.what() << "\n";
  return 1;
}
