// Layer 1 of the VCF module: the lines of a bgzip VCF with genotypes (GT) as text. Two readers on BgzfCursor:
//   vcf_header, vcf_scan   the samples, and the sites of the file or of some regions of it (CHROM POS REF ALT and the
//                          place of the genotypes of each line) without inflating the genotypes
//   VcfFile                the genotypes of single lines, one reader per thread, with the calls of PgenFile
//                          (pgen_reader.h): read() a genovec, read_dosage() the dosages (DS), read_haplotypes() the
//                          allele on each haplotype
// How a line is passed over: where FORMAT is GT alone and every sample is written with 3 characters (0|1), the genotypes
// of n samples take 4 n - 1 characters, so the place of the end of the line is known, and only its block is inflated.
// That a "\n" stands there proves the place: any line holds at least 2 n - 1 characters of genotypes besides its first
// nine fields, so two ends of lines are never 4 n - 1 apart or less. A line without a "\n" there (haploid calls, more
// than ten alleles, other fields than GT) is read through to its end, from character 2 n - 1 of its genotypes on.
// The call of a sample: a|b phased, a/b unphased (a homozygote is phased either way), one allele alone (haploid) a
// homozygote as in plink2's import, any missing allele a missing call. The dosage of a sample for the k-th ALT allele is
// the k-th number of DS, twice it for a haploid call; without that number it is the count of the allele in GT.
#ifndef PLINK4R_VCF_FILE_H
#define PLINK4R_VCF_FILE_H

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "host.h"
#include "bgzf_file.h"
#include "pgen_reader.h"
#include "tabix_index.h"
#include "variant_text.h"

namespace plink4r {

// Where the genotypes of a line stand: their first character, and whether they are n cells of 3 characters.
struct VcfLine {
  VOffset gt;
  std::int32_t gt_field = -1, ds_field = -1;  // the places of GT and DS among the fields of FORMAT (-1: not there)
  bool fixed = false;
};

// Positions beg .. end (1-based) of the contig with this chromosome code, or with this label when code < 0.
struct VcfRegion {
  std::string label;
  int code = -1;
  std::int64_t beg = 1, end = 2147483647;
  bool contig(const char* s, std::size_t n) const {
    return code >= 0 ? chr_code(s, n) == code : label.size() == n && std::memcmp(label.data(), s, n) == 0;
  }
};

// What to take of the lines of a file: those in one of the regions (none: all) of which FILTER names one of the values
// of filter (none: all).
struct VcfSelect {
  std::vector<VcfRegion> regions;
  std::vector<std::string> filter;
  bool site(const char* chr, std::size_t n, std::int32_t bp) const {
    if (regions.empty()) return true;
    for (const VcfRegion& r : regions) if (bp >= r.beg && bp <= r.end && r.contig(chr, n)) return true;
    return false;
  }
  bool passes(const char* s, std::size_t n) const {  // s: FILTER, its values separated by ";"
    if (filter.empty()) return true;
    for (std::size_t b = 0; b <= n;) {
      const char* q = b < n ? static_cast<const char*>(std::memchr(s + b, ';', n - b)) : nullptr;
      const std::size_t e = q ? static_cast<std::size_t>(q - s) : n;
      for (const std::string& f : filter) if (f.size() == e - b && std::memcmp(f.data(), s + b, e - b) == 0) return true;
      b = e + 1;
    }
    return false;
  }
};

struct VcfHeader {
  std::vector<std::string> samples;
  VOffset first;  // the first line of a variant
};

// Appends the text up to the next "\n" to out and moves past it; false at the end of the file with nothing read.
inline bool vcf_rest_of_line(BgzfCursor& c, std::string& out) {
  const char* p; std::size_t n;
  bool any = false;
  while (c.text(p, n)) {
    any = true;
    const char* e = static_cast<const char*>(std::memchr(p, '\n', n));
    out.append(p, e ? static_cast<std::size_t>(e - p) : n);
    c.advance(e ? static_cast<std::size_t>(e - p) + 1 : n);
    if (e) break;
  }
  return any;
}

inline VcfHeader vcf_header(BgzfCursor& c, const std::string& path) {
  c.seek(VOffset());
  VcfHeader h;
  std::string s;
  for (;;) {
    s.clear();
    if (!vcf_rest_of_line(c, s) || s.empty() || s[0] != '#') throw std::runtime_error("No #CHROM line before the variants of " + path);
    if (s.compare(0, 6, "#CHROM") == 0) break;
  }
  if (s.back() == '\r') throw std::runtime_error(path + " has Windows line ends: write it with \\n.");
  int k = 0;
  for (std::size_t b = 0; b <= s.size(); ++k) {
    std::size_t e = s.find('\t', b);
    if (e == std::string::npos) e = s.size();
    if (k >= 9) h.samples.emplace_back(s, b, e - b);
    b = e + 1;
  }
  h.first = c.tell();
  return h;
}

// The sites found in a part of the file: their text as lines of a .pvar (CHROM POS . REF ALT), and their genotypes.
struct VcfSites {
  std::string pvar;
  std::vector<VcfLine> line;
};

// The lines that start in [from, to) and are taken by sel, in file order.
// c is left anywhere. n: samples of the file.
inline void vcf_scan_part(BgzfCursor& c, const std::string& path, VOffset from, VOffset to, std::size_t n,
                          const VcfSelect& sel, VcfSites& out) {
  std::string head, rest;
  const char* p; std::size_t have;
  c.seek(from);
  while (!c.eof() && c.tell() < to) {
    head.clear();
    std::size_t f[10] = {0};  // f[k]: start of field k of the line
    int k = 0;
    while (k < 9 && c.text(p, have)) {  // the nine fields before the genotypes, each with its tab
      std::size_t i = 0;
      while (k < 9 && i < have) {
        const char* t = static_cast<const char*>(std::memchr(p + i, '\t', have - i));
        const std::size_t e = t ? static_cast<std::size_t>(t - p) + 1 : have;
        if (std::memchr(p + i, '\n', e - i)) { k = -1; break; }
        head.append(p + i, e - i);
        i = e;
        if (t) f[++k] = head.size();
      }
      if (k < 0) break;
      c.advance(i);
    }
    if (k < 9) {
      if (k == 0 && head.empty() && c.eof()) break;
      throw std::runtime_error(path + ": a line with fewer than ten fields after " +
                               (head.empty() ? std::string("a line end") : head.substr(0, 60)));
    }
    const auto field = [&](int j) { return head.data() + f[j]; };
    const auto len = [&](int j) { return f[j + 1] - f[j] - 1; };
    const std::int32_t bp = parse_bp(field(1), len(1));
    if (bp < 0) throw std::runtime_error(path + ": a line without a position: " + head.substr(0, 60));
    const bool keep = sel.site(field(0), len(0), bp) && sel.passes(field(6), len(6));
    VcfLine L;
    L.gt = c.tell();
    const char* fmt = field(8); const std::size_t fn = len(8);
    int at = 0;
    for (std::size_t b = 0; b <= fn; ++at) {
      const char* q = b < fn ? static_cast<const char*>(std::memchr(fmt + b, ':', fn - b)) : nullptr;
      const std::size_t e = q ? static_cast<std::size_t>(q - fmt) : fn;
      if (e - b == 2 && fmt[b] == 'G' && fmt[b + 1] == 'T') L.gt_field = at;
      if (e - b == 2 && fmt[b] == 'D' && fmt[b + 1] == 'S') L.ds_field = at;
      b = e + 1;
    }
    if (fn == 2 && L.gt_field == 0) {  // GT alone: the end of the line is where 3 characters a sample put it
      if (c.advance(4 * static_cast<std::uint64_t>(n) - 1) == 0) {
        if (!c.text(p, have)) L.fixed = true;  // the last line, without a "\n"
        else if (p[0] == '\n') { L.fixed = true; c.advance(1); }
      }
      if (!L.fixed) c.seek(L.gt);
    }
    if (!L.fixed) {
      c.advance(2 * static_cast<std::uint64_t>(n) - 1);
      while (c.text(p, have)) {
        const char* e = static_cast<const char*>(std::memchr(p, '\n', have));
        c.advance(e ? static_cast<std::size_t>(e - p) + 1 : have);
        if (e) break;
      }
    }
    if (!keep) continue;
    if (L.gt_field < 0 && L.ds_field < 0)
      throw std::runtime_error(path + ": a line with neither GT nor DS in FORMAT: " + head.substr(0, 60));
    out.pvar.append(field(0), f[2]).append(".\t").append(field(3), len(3)).append("\t").append(field(4), len(4)).append("\n");
    out.line.push_back(L);
  }
}

// The sites taken by sel. With an index the parts of the file that hold them
// are read by `threads` threads; without one the file is read from its first line to its last by one thread.
inline std::vector<VcfSites> vcf_scan(const std::string& path, const std::string& index, const VcfHeader& h,
                                      const VcfSelect& sel, int threads) {
  const std::vector<VcfRegion>& regions = sel.regions;
  constexpr std::size_t kPartsPerThread = 8;
  const VOffset end{~std::uint64_t(0), 0};
  std::vector<std::pair<VOffset, VOffset>> part;
  if (index.empty()) {
    part.emplace_back(h.first, end);
  } else {
    const TabixIndex ix(index);
    // the stretches of the file to read, each with the places of lines in it
    std::vector<std::pair<std::vector<VOffset>, VOffset>> stretch;
    std::vector<VOffset> starts, all;
    VOffset to;
    for (std::size_t t = 0; t < ix.size(); ++t) {
      if (regions.empty()) {
        if (ix.range(t, 1, std::int64_t(1) << 40, starts, to)) all.insert(all.end(), starts.begin(), starts.end());
        continue;
      }
      for (const VcfRegion& r : regions)
        if (r.contig(ix.name(t).data(), ix.name(t).size()) && ix.range(t, r.beg, r.end, starts, to))
          stretch.emplace_back(starts, to);
    }
    if (regions.empty()) { all.push_back(h.first); stretch.emplace_back(all, end); }
    // one ascending list of cuts; stretches that overlap are joined, so no line is met twice
    BgzfCursor c(path);
    for (auto& s : stretch) {
      for (VOffset& v : s.first) { c.seek(v); v = c.tell(); }
      if (!(s.second == end)) { c.seek(s.second); s.second = c.tell(); }
      std::sort(s.first.begin(), s.first.end());
    }
    std::sort(stretch.begin(), stretch.end(), [](const auto& a, const auto& b) { return a.first[0] < b.first[0]; });
    std::vector<std::pair<std::vector<VOffset>, VOffset>> joined;
    for (auto& s : stretch) {
      if (joined.empty() || !(s.first[0] < joined.back().second)) { joined.push_back(std::move(s)); continue; }
      auto& b = joined.back();
      b.first.insert(b.first.end(), s.first.begin(), s.first.end());
      b.second = std::max(b.second, s.second);
    }
    for (auto& s : joined) {
      std::vector<VOffset>& v = s.first;
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
      const std::size_t want = std::min(v.size(), kPartsPerThread * static_cast<std::size_t>(threads));
      for (std::size_t i = 0; i < want; ++i) {
        const std::size_t a = i * v.size() / want, b = (i + 1) * v.size() / want;
        part.emplace_back(v[a], b < v.size() ? v[b] : s.second);
      }
    }
  }
  std::vector<VcfSites> out(part.size());
  std::string error;
  #pragma omp parallel num_threads(threads)
  {
    std::unique_ptr<BgzfCursor> c;
    #pragma omp for schedule(dynamic, 1)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(part.size()); ++i) {
      try {
        if (!c) c.reset(new BgzfCursor(path));
        vcf_scan_part(*c, path, part[i].first, part[i].second, h.samples.size(), sel, out[i]);
      } catch (const std::exception& e) {
        #pragma omp critical(plink4r_vcf)
        error = e.what();
      }
    }
  }
  if (!error.empty()) throw std::runtime_error(error);
  return out;
}

// The genotypes of the lines of a VCF. The calls and what they return are those of PgenFile; the lines are those of the
// variant table, and only they are read.
class VcfFile {
 public:
  VcfFile(const std::string& path, std::size_t n, const std::vector<VcfLine>& lines, const std::vector<int>& allele_ct,
          bool dosage, int threads)
      : path_(path), n_(n), dosage_(dosage), lines_(lines), allele_ct_(allele_ct) {
    for (int a : allele_ct)
      if (a > 255) plink4r::stop("A line of " + path + " names more than 254 ALT alleles.");
    for (int t = 0; t < threads; ++t) readers_.emplace_back(new Reader(path, n));
  }
  std::size_t samples() const { return n_; }
  bool dosage() const { return dosage_; }  // whether the file was opened for its DS

  const unsigned char* read(std::size_t line, int alt, int thread) {
    PgenFile::Haplotypes hp;
    if (!read_haplotypes(line, thread, hp)) return nullptr;
    Reader& r = *readers_[thread];
    const unsigned char a = static_cast<unsigned char>(alt);
    const auto code = [&](std::size_t i) -> unsigned {
      return hp.state[i] == PgenFile::kNoCall ? 3u : static_cast<unsigned>(hp.h1[i] == a) + (hp.h2[i] == a);
    };
    std::size_t i = 0;
    unsigned char* g = r.genovec.data();
    for (; i + 4 <= n_; i += 4) *g++ = static_cast<unsigned char>(code(i) | code(i + 1) << 2 | code(i + 2) << 4 | code(i + 3) << 6);
    if (i < n_) { unsigned v = 0; for (std::size_t k = i; k < n_; ++k) v |= code(k) << (2 * (k - i)); *g = static_cast<unsigned char>(v); }
    return r.genovec.data();
  }

  // Dosage of the ALT of (line, alt) of every sample in 1/16384 units, PgenFile::kMissing for a missing one.
  const std::uint16_t* read_dosage(std::size_t line, int alt, int thread) {
    Reader& r = *readers_[thread];
    const VcfLine& L = lines_[line];
    PgenFile::Haplotypes hp;
    if (L.gt_field >= 0 ? !read_haplotypes(line, thread, hp) : !guard(r, [&] { load(r, line); })) return nullptr;
    r.full.resize(n_);
    const unsigned char a = static_cast<unsigned char>(alt);
    const auto of_gt = [&](std::size_t i) -> std::uint16_t {
      if (!hp.h1 || hp.state[i] == PgenFile::kNoCall) return PgenFile::kMissing;
      return static_cast<std::uint16_t>(16384 * ((hp.h1[i] == a) + (hp.h2[i] == a)));
    };
    if (L.ds_field < 0) {
      for (std::size_t i = 0; i < n_; ++i) r.full[i] = of_gt(i);
      return r.full.data();
    }
    const bool ok = guard(r, [&] {
      cells(r.text, [&](std::size_t i, const char* s, const char* e) {
        std::size_t k = 0;
        const char* d = sub_field(s, e, L.ds_field, ':', k);
        d = d ? sub_field(d, d + k, alt - 1, ',', k) : nullptr;
        if (!d || k == 0 || (k == 1 && d[0] == '.')) { r.full[i] = of_gt(i); return; }
        double x = decimal(d, k);
        if (L.gt_field >= 0) {
          const char* g = sub_field(s, e, L.gt_field, ':', k);
          if (g && !std::memchr(g, '|', k) && !std::memchr(g, '/', k)) x *= 2;  // haploid
        }
        if (!(x >= 0 && x <= 2)) throw std::runtime_error("a DS outside 0 to 2: " + std::string(s, std::min<std::size_t>(e - s, 40)));
        r.full[i] = static_cast<std::uint16_t>(x * 16384 + 0.5);
      });
    });
    return ok ? r.full.data() : nullptr;
  }

  // A thread keeps the line it decoded last, so the ALT alleles of one line are served by one read.
  bool read_haplotypes(std::size_t line, int thread, PgenFile::Haplotypes& out) {
    Reader& r = *readers_[thread];
    out.h1 = r.h1.data(); out.h2 = r.h2.data(); out.state = r.state.data();
    if (r.line == static_cast<long long>(line)) return true;
    r.line = -1;
    if (!guard(r, [&] {
          load(r, line);
          if (lines_[line].fixed) decode_fixed(r, allele_ct_[line]);
          else decode_any(r, lines_[line].gt_field, allele_ct_[line]);
        })) return false;
    r.line = static_cast<long long>(line);
    return true;
  }
  std::string failure(std::size_t line) const {
    return "Genotype read failed at variant line " + std::to_string(line + 1) + " of those opened from " + path_ + ": " + error_;
  }

 private:
  struct Reader {
    BgzfCursor c;
    std::string text;
    std::vector<unsigned char> h1, h2, state, genovec;
    std::vector<std::uint16_t> full;
    long long line = -1, text_line = -1;  // the line decoded last, and the one text holds
    Reader(const std::string& path, std::size_t n)
        : c(path), h1(n), h2(n), state(n), genovec(8 * ((n + 31) / 32), 0) {}
  };
  // f(), its error kept for failure(): false when it throws.
  template <class F>
  bool guard(Reader& r, F f) {
    try { f(); return true; } catch (const std::exception& e) {
      #pragma omp critical(plink4r_vcf)
      error_ = e.what();
      r.text_line = -1;
      return false;
    }
  }
  // The genotypes of a line as text; those of a fixed line are followed by one more tab.
  void load(Reader& r, std::size_t line) const {
    if (r.text_line == static_cast<long long>(line)) return;
    r.text_line = -1;
    const VcfLine& L = lines_[line];
    r.c.seek(L.gt);
    if (L.fixed) {
      r.text.resize(4 * n_);
      if (!r.c.take(&r.text[0], 4 * n_ - 1)) throw std::runtime_error("the file ends inside a line");
      r.text[4 * n_ - 1] = '\t';
    } else {
      r.text.clear();
      vcf_rest_of_line(r.c, r.text);
    }
    r.text_line = static_cast<long long>(line);
  }
  // f(i, start, end) for the cell of every sample of a line that is not fixed.
  template <class F>
  void cells(const std::string& text, F f) const {
    const char* p = text.data(); const char* const end = p + text.size();
    for (std::size_t i = 0; i < n_; ++i) {
      if (p > end) throw std::runtime_error("a line with fewer samples than the header");
      const char* e = p < end ? static_cast<const char*>(std::memchr(p, '\t', static_cast<std::size_t>(end - p))) : nullptr;
      if (!e) e = end;
      f(i, p, e);
      p = e + 1;
    }
    if (p <= end) throw std::runtime_error("a line with more samples than the header");
  }
  // Part k of s .. e - 1, parts separated by sep, its length in n; nullptr when there are not so many (trailing fields
  // of a cell may be left out).
  static const char* sub_field(const char* s, const char* e, int k, char sep, std::size_t& n) {
    for (; k > 0; --k) {
      while (s < e && *s != sep) ++s;
      if (s == e) return nullptr;
      ++s;
    }
    const char* q = s;
    while (q < e && *q != sep) ++q;
    n = static_cast<std::size_t>(q - s);
    return s;
  }
  // A number written 0.98 (read digit by digit) or in any other way (strtod).
  static double decimal(const char* s, std::size_t n) {
    static const double ten[10] = {1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9};
    std::uint32_t v = 0;
    std::size_t i = 0, digits = 0, point = n;
    for (; i < n && digits < 10; ++i) {
      if (s[i] == '.' && point == n) point = i;
      else if (s[i] >= '0' && s[i] <= '9' && digits < 9) { v = 10 * v + static_cast<std::uint32_t>(s[i] - '0'); ++digits; }
      else break;
    }
    if (i == n && digits) return point == n ? v : v / ten[n - 1 - point];
    const std::string t(s, n);
    char* end = nullptr;
    const double x = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size()) throw std::runtime_error("not a DS: " + t.substr(0, 20));
    return x;
  }
  // One sample, its GT in s .. s + k - 1, alleles 0 .. na - 1.
  static void call(const char* s, std::size_t k, int na, unsigned char& h1, unsigned char& h2, unsigned char& st) {
    int a[2] = {0, 0};
    bool missing = false, bar = false;
    int m = 0;
    std::size_t i = 0;
    for (;;) {
      if (m == 2) throw std::runtime_error("a genotype of more than two alleles: " + std::string(s, k));
      if (i < k && s[i] == '.') { missing = true; ++i; }
      else {
        const std::size_t b = i;
        int v = 0;
        for (; i < k && s[i] >= '0' && s[i] <= '9' && v < 1000; ++i) v = 10 * v + (s[i] - '0');
        if (i == b || v >= na) throw std::runtime_error("not a genotype of its line: " + std::string(s, std::min<std::size_t>(k, 20)));
        a[m] = v;
      }
      ++m;
      if (i == k) break;
      if (s[i] != '|' && s[i] != '/') throw std::runtime_error("not a genotype: " + std::string(s, std::min<std::size_t>(k, 20)));
      bar = s[i] == '|';
      ++i;
    }
    if (missing) { h1 = h2 = 0; st = PgenFile::kNoCall; return; }
    if (m == 1) { a[1] = a[0]; }
    if (a[0] == a[1] || bar) st = PgenFile::kPhased;
    else { st = PgenFile::kUnphased; if (a[0] > a[1]) std::swap(a[0], a[1]); }
    h1 = static_cast<unsigned char>(a[0]); h2 = static_cast<unsigned char>(a[1]);
  }
  // Cells of 4 characters (the last tab put there by the caller). A group of 32 phased calls of the alleles 0 and 1 is
  // decoded without a branch; any other group sample by sample.
  void decode_fixed(Reader& r, int na) const {
    const char* t = r.text.data();
    unsigned char* h1 = r.h1.data(); unsigned char* h2 = r.h2.data(); unsigned char* st = r.state.data();
    constexpr std::size_t G = 32;
    for (std::size_t b = 0; b < n_; b += G) {
      const std::size_t m = std::min(G, n_ - b);
      const char* q = t + 4 * b;
      std::uint32_t odd = na < 2 ? 1u : 0u;
      for (std::size_t i = 0; i < m; ++i) {
        std::uint32_t w;
        std::memcpy(&w, q + 4 * i, 4);
        odd |= (w & kMask) ^ kPlain;
        h1[b + i] = static_cast<unsigned char>(q[4 * i] & 1);
        h2[b + i] = static_cast<unsigned char>(q[4 * i + 2] & 1);
      }
      if (!odd) { std::memset(st + b, PgenFile::kPhased, m); continue; }
      for (std::size_t i = 0; i < m; ++i) {
        const char* s = q + 4 * i;
        if (s[3] != '\t') throw std::runtime_error("samples of the line are missing or not separated by tabs");
        call(s, 3, na, h1[b + i], h2[b + i], st[b + i]);
      }
    }
  }
  void decode_any(Reader& r, int gt_field, int na) const {
    if (gt_field < 0) throw std::runtime_error("the line holds no GT");
    cells(r.text, [&](std::size_t i, const char* s, const char* e) {
      std::size_t k = 0;
      const char* g = sub_field(s, e, gt_field, ':', k);
      if (!g) { r.h1[i] = r.h2[i] = 0; r.state[i] = PgenFile::kNoCall; }
      else call(g, k, na, r.h1[i], r.h2[i], r.state[i]);
    });
  }
  // "0|0\t" with the lowest bit of each allele left out, in the byte order of the machine.
  static std::uint32_t word(const char* s) { std::uint32_t w; std::memcpy(&w, s, 4); return w; }
  const std::uint32_t kMask = word("\xFE\xFF\xFE\xFF"), kPlain = word("0|0\t");

  std::string path_, error_;
  std::size_t n_;
  bool dosage_;
  const std::vector<VcfLine>& lines_;
  const std::vector<int>& allele_ct_;
  std::vector<std::unique_ptr<Reader>> readers_;
};

}  // namespace plink4r

#endif
