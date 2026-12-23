// Published LD pairs (FinnGen tabix layout: chr, pos, variant1, variant2, r, r2; every pair listed both ways) of the SNPs of a panel.
// One pass over the gzip file; a pair is kept once, when both variants are wanted and lie in the same block.
#include <Rcpp.h>
#include <zlib.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// id: variant name in the file per panel SNP ("" when absent); block: block of the SNP. Returned i < j are 1-based panel rows.
// [[Rcpp::export]]
Rcpp::List read_pairs_cpp(const std::string& file, const std::vector<std::string>& id, const std::vector<int>& block) {
  std::unordered_map<std::string, int> row; row.reserve(2 * id.size());
  for (std::size_t s = 0; s < id.size(); ++s) if (!id[s].empty() && !row.emplace(id[s], (int)s).second) Rcpp::stop("variant given twice: " + id[s]);
  gzFile in = gzopen(file.c_str(), "rb"); if (!in) Rcpp::stop("cannot open " + file);
  gzbuffer(in, 1 << 20);
  std::vector<int> oi, oj; std::vector<double> orr; std::vector<char> buf(1 << 16); std::vector<char> seen(id.size(), 0);
  std::string last, key; int lrow = -1; double lines = 0;
  while (gzgets(in, buf.data(), (int)buf.size())) {
    if (buf[0] == '#') continue;
    if (std::fmod(++lines, 5e7) == 0) Rcpp::checkUserInterrupt();
    char* f[6]; int n = 0; f[n++] = buf.data();
    for (char* c = buf.data(); *c && n < 6; ++c) if (*c == '\t') { *c = 0; f[n++] = c + 1; }
    if (n < 5) { gzclose(in); Rcpp::stop("a line with fewer than 5 columns"); }
    if (last != f[2]) { last = f[2]; const auto it = row.find(last); lrow = it == row.end() ? -1 : it->second; if (lrow >= 0) seen[lrow] = 1; }
    if (lrow < 0) continue;
    key = f[3]; const auto it = row.find(key); if (it == row.end()) continue;
    const int a = lrow, b = it->second; seen[b] = 1;
    if (a >= b || block[a] != block[b]) continue;
    oi.push_back(a + 1); oj.push_back(b + 1); orr.push_back(std::atof(f[4]));
  }
  int err = 0; gzerror(in, &err); gzclose(in);
  if (err != Z_OK && err != Z_STREAM_END) Rcpp::stop("the gzip file is damaged or cut short");
  return Rcpp::List::create(Rcpp::Named("i") = oi, Rcpp::Named("j") = oj, Rcpp::Named("r") = orr,
                            Rcpp::Named("found") = Rcpp::LogicalVector(seen.begin(), seen.end()), Rcpp::Named("lines") = lines);
}
