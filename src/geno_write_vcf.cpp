// geno_write_vcf_cpp(): the stored cells of a geno object written as the records of a VCF in BGZF blocks (bgzip's
// layout, so bcftools index takes the file): FORMAT GT (hard calls, unphased), DS (dosages) or GT:DS, and with GT
// optionally INFO AC/AN of the hard calls (as bcftools +fill-tags -t AC,AN). The header, the start of each line
// (CHROM .. FILTER) and FORMAT come from R (geno_write()). The records of a batch of variants are
// compressed in parallel and written in order. BGZF by zlib: pgenlib's own BGZF writer needs libdeflate and threads.
#include <Rcpp.h>
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "host.h"
#include "geno_write_cell.h"
#include "resources.h"

namespace {

// x clipped to [0, 2] as text with at most `digits` decimals (1..9), trailing zeros dropped; "." when missing.
inline void put_ds(std::string& s, double x, int digits) {
  if (std::isnan(x)) {
    s.push_back('.');
    return;
  }
  long scale = 1;
  for (int k = 0; k < digits; ++k) scale *= 10;
  const long m = std::lround(std::min(2.0, std::max(0.0, x)) * static_cast<double>(scale));
  s.push_back(static_cast<char>('0' + m / scale));
  long f = m % scale;
  if (!f) return;
  char d[9];
  for (int k = digits - 1; k >= 0; --k) {
    d[k] = static_cast<char>('0' + f % 10);
    f /= 10;
  }
  int e = digits;
  while (d[e - 1] == '0') --e;
  s.push_back('.');
  s.append(d, e);
}

inline void put_u32(std::string& s, std::uint32_t v) {
  for (int k = 0; k < 4; ++k) s.push_back(static_cast<char>((v >> (8 * k)) & 0xffu));
}

// data appended to out as BGZF blocks (gzip members with the BC extra field, at most 0xff00 input bytes each, as
// bgzip writes them); false when zlib fails.
bool bgzf_append(const char* data, std::size_t len, int level, std::string& out) {
  constexpr std::size_t kMaxBlock = 65536, kHead = 18, kFoot = 8;
  std::vector<unsigned char> buf(kMaxBlock);
  std::size_t pos = 0;
  while (pos < len) {
    std::size_t in = std::min<std::size_t>(0xff00, len - pos);
    for (;;) {
      z_stream zs;
      std::memset(&zs, 0, sizeof zs);
      if (deflateInit2(&zs, level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) return false;
      zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(data + pos));
      zs.avail_in = static_cast<uInt>(in);
      zs.next_out = buf.data() + kHead;
      zs.avail_out = static_cast<uInt>(kMaxBlock - kHead - kFoot);
      const int r = deflate(&zs, Z_FINISH);
      const std::size_t clen = zs.total_out;
      deflateEnd(&zs);
      if (r == Z_STREAM_END) {
        const std::size_t bsize = kHead + clen + kFoot;
        const unsigned char head[kHead] = {31, 139, 8, 4, 0, 0, 0, 0, 0, 255, 6, 0, 66, 67, 2, 0,
                                           static_cast<unsigned char>((bsize - 1) & 0xffu),
                                           static_cast<unsigned char>(((bsize - 1) >> 8) & 0xffu)};
        out.append(reinterpret_cast<const char*>(head), kHead);
        out.append(reinterpret_cast<const char*>(buf.data() + kHead), clen);
        const uLong crc = crc32(crc32(0L, Z_NULL, 0), reinterpret_cast<const Bytef*>(data + pos), static_cast<uInt>(in));
        put_u32(out, static_cast<std::uint32_t>(crc));
        put_u32(out, static_cast<std::uint32_t>(in));
        break;
      }
      if ((r != Z_OK && r != Z_BUF_ERROR) || in < 2) return false;
      in /= 2;  // did not fit in one block: compress half as much
    }
    pos += in;
  }
  return true;
}

// The empty BGZF block that ends a BGZF file.
const unsigned char kBgzfEof[28] = {31, 139, 8, 4, 0, 0, 0, 0, 0, 255, 6, 0, 66, 67, 2, 0,
                                    27, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0};

}  // namespace

// ptr: the geno object; path: the .vcf.gz; t: hard-call threshold (< 0: no GT); dosage: write DS with at most
// ds_digits decimals; write_fill: per column, whether its missing cells are written with their fill (else missing);
// ac_an: with GT, write INFO AC (ALT alleles in the called genotypes) and AN (alleles in them), else INFO is ".";
// header: the VCF header; line_start: per column, the line up to FILTER; fmt: the FORMAT field; level: zlib level; block: variants per
// parallel batch. Returns per column the cells written as missing hard calls and as missing dosages.
// [[Rcpp::export]]
Rcpp::List geno_write_vcf_cpp(SEXP ptr, std::string path, double t, bool dosage, Rcpp::LogicalVector write_fill,
                              bool ac_an, std::string header, Rcpp::CharacterVector line_start, std::string fmt,
                              int level, int ds_digits, int block,
                              int threads) {
  const plink4r::GenoView v = plink4r::geno_view(ptr);
  const std::size_t n = v.n, p = v.p;
  threads = plink4r::resolve_threads(threads);
  const bool gt = t >= 0;
  if (static_cast<std::size_t>(write_fill.size()) != p) plink4r::stop("write_fill needs one entry per column.");
  if (static_cast<std::size_t>(line_start.size()) != p) plink4r::stop("line_start needs one entry per column.");
  if (!gt && !dosage) plink4r::stop("nothing to write: no hard calls and no dosages.");
  if (ds_digits < 1 || ds_digits > 9) plink4r::stop("ds_digits must be 1 to 9.");
  if (block < 1) plink4r::stop("block must be at least 1.");
  std::vector<char> wf(p);
  for (std::size_t j = 0; j < p; ++j) wf[j] = write_fill[j] == TRUE;
  std::vector<std::string> ls(p);
  for (std::size_t j = 0; j < p; ++j) ls[j] = Rcpp::as<std::string>(line_start[j]);
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) plink4r::stop("cannot open " + path + " for writing.");
  bool ok = true;
  auto put = [&](const std::string& s) {
    if (ok && !s.empty() && std::fwrite(s.data(), 1, s.size(), f) != s.size()) ok = false;
  };
  {
    std::string h;
    if (!bgzf_append(header.data(), header.size(), level, h)) {
      std::fclose(f);
      plink4r::stop("zlib failed on the VCF header.");
    }
    put(h);
  }
  static const char* const kGt[4] = {"0/0", "0/1", "1/1", "./."};
  Rcpp::NumericVector nm_call(p, NA_REAL), nm_dos(p, NA_REAL);
  std::vector<double> c_call(p, 0.0), c_dos(p, 0.0);
  const std::size_t B = std::min<std::size_t>(static_cast<std::size_t>(block), std::max<std::size_t>(p, 1));
  std::vector<std::string> rec(B);
  for (std::size_t j0 = 0; j0 < p && ok; j0 += B) {
    const std::size_t nb = std::min(B, p - j0);
    int bad = 0;
    #pragma omp parallel num_threads(threads)
    {
      std::vector<double> x(n);
      std::vector<unsigned char> call(gt ? n : 0);
      std::string text;
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t bb = 0; bb < static_cast<std::ptrdiff_t>(nb); ++bb) {
        const std::size_t j = j0 + static_cast<std::size_t>(bb);
        std::string& r = rec[static_cast<std::size_t>(bb)];
        r.clear();
        plink4r::geno_write_column(v, j, wf[j] != 0, x.data());
        std::size_t mc = 0, md = 0, ac = 0;
        for (std::size_t i = 0; i < call.size(); ++i) {
          const unsigned k = plink4r::hard_call(x[i], t);
          call[i] = static_cast<unsigned char>(k);
          if (k == 3u) ++mc; else ac += k;
        }
        text.assign(ls[j]);
        text.reserve(ls[j].size() + fmt.size() + 32 + n * ((gt ? 4 : 0) + (dosage ? 3 + ds_digits : 0)) + 1);
        text.push_back('\t');
        if (gt && ac_an) {
          text.append("AC=").append(std::to_string(ac)).append(";AN=").append(std::to_string(2 * (n - mc)));
        } else {
          text.push_back('.');
        }
        text.push_back('\t');
        text.append(fmt);
        for (std::size_t i = 0; i < n; ++i) {
          text.push_back('\t');
          if (gt) {
            text.append(kGt[call[i]], 3);
            if (dosage) text.push_back(':');
          }
          if (dosage) {
            md += std::isnan(x[i]);
            put_ds(text, x[i], ds_digits);
          }
        }
        text.push_back('\n');
        if (!bgzf_append(text.data(), text.size(), level, r)) {
          #pragma omp atomic write
          bad = 1;
        }
        c_call[j] = static_cast<double>(mc);
        c_dos[j] = static_cast<double>(md);
      }
    }
    if (bad) {
      std::fclose(f);
      plink4r::stop("zlib failed on a VCF record.");
    }
    for (std::size_t b = 0; b < nb; ++b) put(rec[b]);
    plink4r::check_interrupt();
  }
  put(std::string(reinterpret_cast<const char*>(kBgzfEof), sizeof kBgzfEof));
  if (std::fclose(f) != 0) ok = false;
  if (!ok) plink4r::stop("write error in " + path + ".");
  for (std::size_t j = 0; j < p; ++j) {
    if (gt) nm_call[j] = c_call[j];
    if (dosage) nm_dos[j] = c_dos[j];
  }
  return Rcpp::List::create(Rcpp::Named("n_miss_call") = nm_call, Rcpp::Named("n_miss_dosage") = nm_dos);
}
