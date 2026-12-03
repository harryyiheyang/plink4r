// annot_subset: the simulation inputs of a set of chromosomes, cut from a genome-wide PartitionPRS annotation
// folder [PI: "你现在做模拟用chr20-chr22三个染色体做"]. Reads DIR/{annot.csr, snps_all.tsv, snp.info,
// blocks_all.txt, c*.csr.tsv} (rows of annot.csr, snps_all.tsv and snp.info in the same SNP order; blocks_all.txt one
// eigen file per block, in block order) and writes the same files for the SNPs of the given chromosomes to OUT; in
// the c*.csr.tsv specs n_snp (non-zero entries) and coverage (n_snp / M) are recounted on the subset.
// usage: annot_subset --dir DIR --chroms 20,21,22 --out OUT
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string f; std::getline(ss, f, sep);) out.push_back(f);
  return out;
}

int main(int argc, char** argv) try {
  std::string dir, out;
  std::set<std::string> chroms;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (i + 1 >= argc) throw std::runtime_error("missing value after " + k);
    if (k == "--dir") dir = argv[++i];
    else if (k == "--out") out = argv[++i];
    else if (k == "--chroms") for (const auto& c : split(argv[++i], ',')) chroms.insert(c);
    else throw std::runtime_error("unknown option " + k);
  }
  if (dir.empty() || out.empty() || chroms.empty())
    throw std::runtime_error("usage: annot_subset --dir DIR --chroms 20,21,22 --out OUT");
  fs::create_directories(out);

  // SNP rows to keep (chromosome = ID before the first ':'), and their blocks
  std::vector<char> keep;
  std::set<long> blocks;
  {
    std::ifstream in(dir + "/snps_all.tsv");
    std::ofstream o(out + "/snps_all.tsv");
    std::string line;
    std::getline(in, line);
    o << line << "\n";
    while (std::getline(in, line)) {
      const std::size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
      const bool k = chroms.count(line.substr(0, line.find(':'))) > 0;
      keep.push_back(k);
      if (k) { o << line << "\n"; blocks.insert(std::stol(line.substr(t1 + 1, t2 - t1 - 1))); }
    }
  }
  const long M = static_cast<long>(keep.size());
  long Ms = 0;
  for (char k : keep) Ms += k;
  {
    std::ifstream in(dir + "/snp.info");
    std::ofstream o(out + "/snp.info");
    std::string line;
    std::getline(in, line);
    o << line << "\n";
    for (long r = 0; std::getline(in, line); ++r)
      if (keep.at(r)) o << line << "\n";
  }
  {
    std::ifstream in(dir + "/blocks_all.txt");
    std::ofstream o(out + "/blocks_all.txt");
    std::string line;
    for (long b = 1; std::getline(in, line); ++b)
      if (blocks.count(b)) o << line << "\n";
  }
  // annot.csr: int64 M, K, nnz; int64 ptr[M+1]; int32 idx[nnz]; float32 val[nnz]
  std::vector<long> nnz_k;
  {
    FILE* f = std::fopen((dir + "/annot.csr").c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + dir + "/annot.csr");
    int64_t h[3];
    if (std::fread(h, 8, 3, f) != 3 || h[0] != M) throw std::runtime_error("annot.csr rows differ from snps_all.tsv");
    std::vector<int64_t> ptr(M + 1);
    std::vector<int32_t> idx(h[2]);
    std::vector<float> val(h[2]);
    if (std::fread(ptr.data(), 8, M + 1, f) != static_cast<std::size_t>(M + 1) ||
        std::fread(idx.data(), 4, h[2], f) != static_cast<std::size_t>(h[2]) ||
        std::fread(val.data(), 4, h[2], f) != static_cast<std::size_t>(h[2]))
      throw std::runtime_error("short read: annot.csr");
    std::fclose(f);
    std::vector<int64_t> p2 = {0};
    std::vector<int32_t> i2;
    std::vector<float> v2;
    nnz_k.assign(h[1], 0);
    for (long r = 0; r < M; ++r) {
      if (!keep[r]) continue;
      for (int64_t e = ptr[r]; e < ptr[r + 1]; ++e) {
        i2.push_back(idx[e]); v2.push_back(val[e]);
        if (val[e] > 0) ++nnz_k[idx[e]];
      }
      p2.push_back(static_cast<int64_t>(i2.size()));
    }
    FILE* g = std::fopen((out + "/annot.csr").c_str(), "wb");
    const int64_t h2[3] = {Ms, h[1], static_cast<int64_t>(i2.size())};
    std::fwrite(h2, 8, 3, g);
    std::fwrite(p2.data(), 8, p2.size(), g);
    std::fwrite(i2.data(), 4, i2.size(), g);
    std::fwrite(v2.data(), 4, v2.size(), g);
    std::fclose(g);
  }
  // specs: every c*.csr.tsv (name causal h2share n_snp coverage), recounted; c*.csr link to annot.csr
  for (const auto& e : fs::directory_iterator(dir)) {
    const std::string nm = e.path().filename().string();
    if (nm.size() < 9 || nm.substr(nm.size() - 8) != ".csr.tsv") continue;
    std::ifstream in(e.path());
    std::ofstream o(out + "/" + nm);
    std::string line;
    std::getline(in, line);
    o << line << "\n";
    for (int k = 0; std::getline(in, line); ++k) {
      auto f = split(line, '\t');
      f[3] = std::to_string(static_cast<double>(nnz_k.at(k)));
      f[4] = std::to_string(static_cast<double>(nnz_k.at(k)) / Ms);
      o << f[0] << "\t" << f[1] << "\t" << f[2] << "\t" << f[3] << "\t" << f[4] << "\n";
    }
    const std::string link = out + "/" + nm.substr(0, nm.size() - 4);
    fs::remove(link);
    fs::create_symlink("annot.csr", link);
  }
  std::cerr << "annot_subset: " << Ms << " of " << M << " SNPs, " << blocks.size() << " blocks -> " << out << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "annot_subset error: " << e.what() << "\n";
  return 1;
}
