// geno_write_cpp(): the stored cells of a geno object written variant by variant as the genotype part of a PLINK 1
// .bed, of a PLINK 2 .pgen in a fixed-width storage mode of the PGEN spec (pgenlib/pgenlib_misc.h: 0x02 hard calls,
// 0x03 hard calls + unphased dosages, "designed to be easy to write"), or as the records of a VCF in BGZF blocks. The
// text tables (.bim / .fam, .pvar / .psam), the VCF header and the start of each VCF line come from R (geno_write()).
#include <Rcpp.h>
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include "geno_access.h"
#include "resources.h"

namespace {

enum Format { kBed = 0, kPgen = 1, kVcf = 2 };

// Hard call of a cell value x under threshold t: k = round(x) within 0..2 when |x - k| <= t, else 3 (missing);
// x NaN (a missing cell written as missing) or t < 0 (no hard calls) give 3.
inline unsigned hard_call(double x, double t) {
  if (t < 0 || std::isnan(x)) return 3u;
  const double k = std::min(2.0, std::max(0.0, std::floor(x + 0.5)));
  return std::fabs(x - k) <= t + 1e-9 ? static_cast<unsigned>(k) : 3u;
}

// Dosage of x in 1/16384 steps per allele, clipped to [0, 2] (0..32768); 65535 = missing.
inline std::uint16_t dosage16(double x) {
  if (std::isnan(x)) return 65535u;
  return static_cast<std::uint16_t>(std::lround(std::min(2.0, std::max(0.0, x)) * 16384.0));
}

// x clipped to [0, 2] as text with at most 4 decimals, trailing zeros dropped; "." when missing.
inline void put_ds(std::string& s, double x) {
  if (std::isnan(x)) {
    s.push_back('.');
    return;
  }
  const long m = std::lround(std::min(2.0, std::max(0.0, x)) * 1e4);
  s.push_back(static_cast<char>('0' + m / 10000));
  int f = static_cast<int>(m % 10000);
  if (!f) return;
  char d[4];
  for (int k = 3; k >= 0; --k) {
    d[k] = static_cast<char>('0' + f % 10);
    f /= 10;
  }
  int e = 4;
  while (d[e - 1] == '0') --e;
  s.push_back('.');
  s.append(d, e);
}

inline void put_u16(std::string& s, unsigned v) {
  s.push_back(static_cast<char>(v & 0xffu));
  s.push_back(static_cast<char>((v >> 8) & 0xffu));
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

// ptr: the geno object; path: the .bed / .pgen / .vcf.gz to write; format 0 bed, 1 pgen, 2 vcf; t: hard-call
// threshold (< 0: none); dosage: write dosages (pgen: mode 0x03, the hard calls by t as well; vcf: DS); write_fill: per
// column, whether its missing cells are written with their fill (else missing); header: the VCF header (vcf);
// line_start: per column, the VCF line up to FORMAT (vcf); level: zlib level (vcf). Returns per column the cells
// written as missing hard calls and as missing dosages.
// [[Rcpp::export]]
Rcpp::List geno_write_cpp(SEXP ptr, std::string path, int format, double t, bool dosage, Rcpp::LogicalVector write_fill,
                          std::string header, Rcpp::CharacterVector line_start, int level, int threads) {
  const plink4r::GenoView v = plink4r::geno_view(ptr);
  const std::size_t n = v.n, p = v.p, sb = (n + 3) / 4;
  threads = plink4r::resolve_threads(threads);
  if (static_cast<std::size_t>(write_fill.size()) != p) Rcpp::stop("write_fill needs one entry per column.");
  if (format == kBed && (t < 0 || dosage)) Rcpp::stop("a BED file takes hard calls only.");
  if (format == kPgen && t < 0) Rcpp::stop("a PGEN file needs the hard-call threshold.");
  if (format == kVcf && static_cast<std::size_t>(line_start.size()) != p) Rcpp::stop("line_start needs one entry per column.");
  if (p > std::numeric_limits<std::uint32_t>::max() || n > std::numeric_limits<std::uint32_t>::max())
    Rcpp::stop("too many variants or samples for one file.");
  std::vector<char> wf(p);
  for (std::size_t j = 0; j < p; ++j) wf[j] = write_fill[j] == TRUE;
  std::vector<std::string> ls;
  if (format == kVcf) {
    ls.resize(p);
    for (std::size_t j = 0; j < p; ++j) ls[j] = Rcpp::as<std::string>(line_start[j]);
  }
  const bool gt = t >= 0;
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) Rcpp::stop("cannot open " + path + " for writing.");
  bool ok = true;
  auto put = [&](const std::string& s) {
    if (ok && !s.empty() && std::fwrite(s.data(), 1, s.size(), f) != s.size()) ok = false;
  };
  {
    std::string h;
    if (format == kBed) {
      h = std::string("\x6c\x1b\x01", 3);
    } else if (format == kPgen) {
      h = std::string("\x6c\x1b", 2);
      h.push_back(dosage ? '\x03' : '\x02');
      put_u32(h, static_cast<std::uint32_t>(p));
      put_u32(h, static_cast<std::uint32_t>(n));
      h.push_back('\0');  // header control byte: nonref flags not stored (REF = the file's A2)
    } else if (!bgzf_append(header.data(), header.size(), level, h)) {
      std::fclose(f);
      Rcpp::stop("zlib failed on the VCF header.");
    }
    put(h);
  }
  static const unsigned char kBedCode[4] = {3u, 2u, 0u, 1u};  // A1 count 0 / 1 / 2 / missing -> 11 / 10 / 00 / 01
  static const char* const kGt[4] = {"0/0", "0/1", "1/1", "./."};
  Rcpp::NumericVector nm_call(p, NA_REAL), nm_dos(p, NA_REAL);
  std::vector<double> c_call(p, 0.0), c_dos(p, 0.0);
  const std::size_t B = std::max<std::size_t>(1, 4 * static_cast<std::size_t>(threads));
  std::vector<std::string> rec(B);
  for (std::size_t j0 = 0; j0 < p && ok; j0 += B) {
    const std::size_t nb = std::min(B, p - j0);
    int bad = 0;
    #pragma omp parallel num_threads(threads)
    {
      std::vector<double> x(n);
      std::string text;
      #pragma omp for schedule(dynamic, 1)
      for (std::ptrdiff_t bb = 0; bb < static_cast<std::ptrdiff_t>(nb); ++bb) {
        const std::size_t j = j0 + static_cast<std::size_t>(bb);
        std::string& r = rec[static_cast<std::size_t>(bb)];
        r.clear();
        plink4r::geno_column(v, j, x.data());
        if (!wf[j]) for (std::uint32_t i : plink4r::geno_missing_rows(v, j)) x[i] = std::numeric_limits<double>::quiet_NaN();
        std::size_t mc = 0, md = 0;
        if (format == kBed || format == kPgen) {
          r.assign(sb, '\0');
          for (std::size_t i = 0; i < n; ++i) {
            const unsigned k = hard_call(x[i], t);
            mc += k == 3u;
            const unsigned code = format == kBed ? kBedCode[k] : k;
            r[i >> 2] = static_cast<char>(static_cast<unsigned char>(r[i >> 2]) | (code << (2 * (i & 3u))));
          }
          if (format == kPgen && dosage) {
            r.reserve(sb + 2 * n);
            for (std::size_t i = 0; i < n; ++i) {
              const std::uint16_t d = dosage16(x[i]);
              md += d == 65535u;
              put_u16(r, d);
            }
          }
        } else {
          text.assign(ls[j]);
          text.reserve(ls[j].size() + n * ((gt ? 4 : 0) + (dosage ? 7 : 0)) + 1);
          for (std::size_t i = 0; i < n; ++i) {
            text.push_back('\t');
            if (gt) {
              const unsigned k = hard_call(x[i], t);
              mc += k == 3u;
              text.append(kGt[k], 3);
              if (dosage) text.push_back(':');
            }
            if (dosage) {
              md += std::isnan(x[i]);
              put_ds(text, x[i]);
            }
          }
          text.push_back('\n');
          if (!bgzf_append(text.data(), text.size(), level, r)) {
            #pragma omp atomic write
            bad = 1;
          }
        }
        c_call[j] = static_cast<double>(mc);
        c_dos[j] = static_cast<double>(md);
      }
    }
    if (bad) {
      std::fclose(f);
      Rcpp::stop("zlib failed on a VCF record.");
    }
    for (std::size_t b = 0; b < nb; ++b) put(rec[b]);
    Rcpp::checkUserInterrupt();
  }
  if (format == kVcf) put(std::string(reinterpret_cast<const char*>(kBgzfEof), sizeof kBgzfEof));
  if (std::fclose(f) != 0) ok = false;
  if (!ok) Rcpp::stop("write error in " + path + ".");
  for (std::size_t j = 0; j < p; ++j) {
    if (gt) nm_call[j] = c_call[j];
    if (dosage) nm_dos[j] = c_dos[j];
  }
  return Rcpp::List::create(Rcpp::Named("n_miss_call") = nm_call, Rcpp::Named("n_miss_dosage") = nm_dos);
}
