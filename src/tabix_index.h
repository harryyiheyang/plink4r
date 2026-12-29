// Layer 0 of the VCF module: the .tbi / .csi index of a bgzip VCF. What is taken from it: the file offsets where a line
// starts (the first line of every chunk of the index), by contig, and for a range of positions the part of the file that
// holds its lines. Errors are std::runtime_error.
#ifndef PLINK4R_TABIX_INDEX_H
#define PLINK4R_TABIX_INDEX_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "bgzf_file.h"

namespace plink4r {

class TabixIndex {
 public:
  explicit TabixIndex(const std::string& path) : path_(path), d_(gz_all(path)) {
    const unsigned char* m = need(4);
    const bool csi = std::memcmp(m, "CSI\1", 4) == 0;
    if (!csi && std::memcmp(m, "TBI\1", 4) != 0) throw std::runtime_error(path + " is neither a .tbi nor a .csi index");
    std::uint32_t n_ref = 0;
    if (csi) {
      shift_ = static_cast<int>(u32()); depth_ = static_cast<int>(u32());
      const std::size_t aux = u32(), end = at_ + aux;
      if (aux < 28) throw std::runtime_error(path + " names no contigs: not the index of a VCF");
      need(24);
      names(u32());
      at_ = end;
      n_ref = u32();
    } else {
      n_ref = u32();
      need(24);
      names(u32());
    }
    if (shift_ < 1 || depth_ < 0 || shift_ + 3 * depth_ > 60 || name_.size() < n_ref) damaged();
    const std::uint32_t pseudo = first_bin(depth_ + 1) + 1;  // the bin that holds counts, not chunks
    ref_.resize(n_ref);
    for (Ref& r : ref_) {
      const std::uint32_t n_bin = u32();
      for (std::uint32_t b = 0; b < n_bin; ++b) {
        const std::uint32_t id = u32();
        Bin bin;
        if (csi) bin.loff = voffset(u64());
        const std::uint32_t n_chunk = u32();
        for (std::uint32_t c = 0; c < n_chunk; ++c) {
          const VOffset x = voffset(u64()), y = voffset(u64());
          bin.chunk.emplace_back(x, y);
        }
        if (id != pseudo) r.bin.emplace(id, std::move(bin));
      }
      if (!csi) {
        const std::uint32_t n = u32();
        for (std::uint32_t i = 0; i < n; ++i) r.linear.push_back(voffset(u64()));
      }
    }
  }
  std::size_t size() const { return ref_.size(); }
  const std::string& name(std::size_t t) const { return name_[t]; }

  // The lines of contig t with a position in [beg, end] (1-based) lie in [from, to); starts: places in between where a
  // line starts, ascending; the first of them is from. False when there are none.
  bool range(std::size_t t, std::int64_t beg, std::int64_t end, std::vector<VOffset>& starts, VOffset& to) const {
    const Ref& r = ref_[t];
    const std::int64_t top = (std::int64_t(1) << (shift_ + 3 * depth_)) - 1;
    const std::int64_t b = std::min(std::max<std::int64_t>(beg - 1, 0), top), e = std::min(end - 1, top);
    starts.clear();
    if (b > e) return false;
    const VOffset lo = lower(r, b);
    std::vector<VOffset> cut;
    to = VOffset();
    for (const auto& kv : r.bin) {
      const int l = level(kv.first);
      const std::int64_t w = std::int64_t(1) << (shift_ + 3 * (depth_ - l));
      const std::int64_t x = (static_cast<std::int64_t>(kv.first) - first_bin(l)) * w;
      if (x > e || x + w <= b) continue;
      for (const auto& c : kv.second.chunk) {
        if (!(lo < c.second)) continue;
        const VOffset s = std::max(c.first, lo);
        to = std::max(to, c.second);
        cut.push_back(s);
      }
    }
    if (cut.empty()) return false;
    std::sort(cut.begin(), cut.end());
    cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
    starts = std::move(cut);
    return true;
  }

 private:
  struct Bin { VOffset loff; std::vector<std::pair<VOffset, VOffset>> chunk; };
  struct Ref { std::map<std::uint32_t, Bin> bin; std::vector<VOffset> linear; };

  static std::uint32_t first_bin(int level) { return static_cast<std::uint32_t>(((std::uint64_t(1) << (3 * level)) - 1) / 7); }
  int level(std::uint32_t bin) const { int l = 0; while (l < depth_ && bin >= first_bin(l + 1)) ++l; return l; }
  // No line that reaches position b (0-based) starts before this place.
  VOffset lower(const Ref& r, std::int64_t b) const {
    if (!r.linear.empty()) return r.linear[std::min<std::size_t>(static_cast<std::size_t>(b >> 14), r.linear.size() - 1)];
    for (int l = depth_; l >= 0; --l) {  // .csi: the smallest bin over b that the file has
      const auto it = r.bin.find(first_bin(l) + static_cast<std::uint32_t>(b >> (shift_ + 3 * (depth_ - l))));
      if (it != r.bin.end()) return it->second.loff;
    }
    return VOffset();
  }
  void names(std::uint32_t bytes) {
    const char* p = reinterpret_cast<const char*>(need(bytes));
    const char* const e = p + bytes;
    while (p < e) {
      const char* q = static_cast<const char*>(std::memchr(p, 0, static_cast<std::size_t>(e - p)));
      if (!q) damaged();
      name_.emplace_back(p, q);
      p = q + 1;
    }
  }
  const unsigned char* need(std::size_t n) {
    if (n > d_.size() - at_) damaged();
    const unsigned char* p = d_.data() + at_;
    at_ += n;
    return p;
  }
  std::uint32_t u32() { return le32(need(4)); }
  std::uint64_t u64() { return le64(need(8)); }
  [[noreturn]] void damaged() const { throw std::runtime_error(path_ + " is a damaged index"); }

  std::string path_;
  std::vector<unsigned char> d_;
  std::size_t at_ = 0;
  int shift_ = 14, depth_ = 5;
  std::vector<std::string> name_;
  std::vector<Ref> ref_;
};

}  // namespace plink4r

#endif
