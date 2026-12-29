// Layer 0 of the VCF module: a bgzip file as blocks. A BGZF file is a chain of gzip members of at most 64 KiB of text;
// a member names its own compressed size in its header and the size of its text in its last four bytes, so a reader can
// pass over a block without inflating it. A place in the text is (coff, uoff): the file offset of a block and the byte
// within its text, the virtual offset of the .tbi / .csi index. Nothing of R is called: errors are std::runtime_error,
// so a cursor may be used in any thread (one cursor per thread).
#ifndef PLINK4R_BGZF_FILE_H
#define PLINK4R_BGZF_FILE_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>

namespace plink4r {

struct VOffset {
  std::uint64_t coff = 0;
  std::uint32_t uoff = 0;
  bool operator<(const VOffset& o) const { return coff != o.coff ? coff < o.coff : uoff < o.uoff; }
  bool operator==(const VOffset& o) const { return coff == o.coff && uoff == o.uoff; }
};
inline VOffset voffset(std::uint64_t v) { return VOffset{v >> 16, static_cast<std::uint32_t>(v & 0xFFFFu)}; }

inline std::uint32_t le32(const unsigned char* p) {
  return static_cast<std::uint32_t>(p[0]) | static_cast<std::uint32_t>(p[1]) << 8 |
         static_cast<std::uint32_t>(p[2]) << 16 | static_cast<std::uint32_t>(p[3]) << 24;
}
inline std::uint64_t le64(const unsigned char* p) { return le32(p) | static_cast<std::uint64_t>(le32(p + 4)) << 32; }

// A place in the text of a bgzip file that moves forward by reading (text(), take()) or by passing over text
// (advance()): only the blocks whose text is read are inflated.
class BgzfCursor {
 public:
  explicit BgzfCursor(const std::string& path) : path_(path), f_(path, std::ios::binary | std::ios::ate) {
    if (!f_) throw std::runtime_error("Cannot open " + path);
    size_ = static_cast<std::uint64_t>(f_.tellg());
    std::memset(&z_, 0, sizeof z_);
    if (inflateInit2(&z_, -15) != Z_OK) throw std::runtime_error("zlib could not be started");
    in_.resize(kWindow);
    text_.resize(kBlockMax);
    head_ok();
  }
  ~BgzfCursor() { inflateEnd(&z_); }
  BgzfCursor(const BgzfCursor&) = delete;
  BgzfCursor& operator=(const BgzfCursor&) = delete;

  void seek(VOffset v) { at_ = v; known_ = false; settle(); }
  bool eof() const { return at_.coff >= size_; }
  // The current place; the end of a block is given as the start of the next.
  VOffset tell() const { return at_; }
  // The rest of the text of the current block (inflated when it is not): false at the end of the file.
  bool text(const char*& p, std::size_t& n) {
    if (eof()) return false;
    if (loaded_ != at_.coff) inflate_block();
    p = text_.data() + at_.uoff;
    n = usize_ - at_.uoff;
    return true;
  }
  // Moves k bytes of text forward; a block passed over is not inflated. Returns the bytes that the file lacks (0 when
  // the place exists or is the end of the file).
  std::uint64_t advance(std::uint64_t k) {
    while (k && !eof()) {
      const std::uint64_t left = usize_ - at_.uoff;
      if (k < left) { at_.uoff += static_cast<std::uint32_t>(k); return 0; }
      k -= left;
      at_.uoff = usize_;
      settle();
    }
    return k;
  }
  // The next n bytes of text into dst; false when the file ends before.
  bool take(char* dst, std::size_t n) {
    const char* p; std::size_t have;
    while (n) {
      if (!text(p, have)) return false;
      const std::size_t m = std::min(n, have);
      std::memcpy(dst, p, m);
      dst += m; n -= m;
      advance(m);
    }
    return true;
  }
  std::uint64_t inflated() const { return inflated_; }  // blocks inflated so far

 private:
  static constexpr std::size_t kBlockMax = 65536, kWindow = std::size_t(1) << 18;
  [[noreturn]] void bad(const std::string& what) const {
    throw std::runtime_error(path_ + ": " + what + " at byte " + std::to_string(at_.coff));
  }
  // n bytes of the file from offset off, valid until the next call.
  const unsigned char* bytes(std::uint64_t off, std::size_t n) {
    if (off < in_off_ || off + n > in_off_ + in_n_) {
      if (off + n > size_) bad("the file ends inside a block");
      f_.clear();
      f_.seekg(static_cast<std::streamoff>(off));
      in_n_ = static_cast<std::size_t>(std::min<std::uint64_t>(kWindow, size_ - off));
      in_off_ = off;
      if (!f_.read(reinterpret_cast<char*>(in_.data()), static_cast<std::streamsize>(in_n_))) { in_n_ = 0; bad("read error"); }
    }
    return in_.data() + (off - in_off_);
  }
  void head_ok() {
    if (size_ < 18) bad("not a bgzip file");
    const unsigned char* h = bytes(0, 18);
    if (h[0] != 31 || h[1] != 139 || h[2] != 8 || !(h[3] & 4) || h[12] != 'B' || h[13] != 'C')
      throw std::runtime_error(path_ + " is not compressed with bgzip (a plain or gzip VCF: bgzip it first).");
  }
  // Sizes of the block at at_.coff, from its header and its last four bytes.
  void sizes() {
    const unsigned char* h = bytes(at_.coff, 12);
    if (h[0] != 31 || h[1] != 139 || h[2] != 8 || !(h[3] & 4)) bad("no bgzip block");
    const std::size_t xlen = h[10] | static_cast<std::size_t>(h[11]) << 8;
    h = bytes(at_.coff + 12, xlen);
    csize_ = 0;
    for (std::size_t i = 0; i + 4 <= xlen;) {
      const std::size_t len = h[i + 2] | static_cast<std::size_t>(h[i + 3]) << 8;
      if (h[i] == 'B' && h[i + 1] == 'C' && len == 2 && i + 6 <= xlen)
        csize_ = (h[i + 4] | static_cast<std::uint32_t>(h[i + 5]) << 8) + 1u;
      i += 4 + len;
    }
    data_ = static_cast<std::uint32_t>(12 + xlen);
    if (csize_ < data_ + 8) bad("no bgzip block");
    usize_ = le32(bytes(at_.coff + csize_ - 4, 4));
    if (usize_ > kBlockMax) bad("a block of more than 64 KiB");
    known_ = true;
  }
  // at_ is a byte that exists, or the end of the file: past the end of a block means the next one with text.
  void settle() {
    while (!eof()) {
      if (!known_) sizes();
      if (at_.uoff < usize_) return;
      if (at_.uoff > usize_) bad("an offset past the end of a block");
      at_.coff += csize_;
      at_.uoff = 0;
      known_ = false;
    }
  }
  void inflate_block() {
    const unsigned char* b = bytes(at_.coff, csize_);
    z_.next_in = const_cast<unsigned char*>(b + data_);
    z_.avail_in = csize_ - data_ - 8;
    z_.next_out = reinterpret_cast<unsigned char*>(text_.data());
    z_.avail_out = static_cast<unsigned>(kBlockMax);
    loaded_ = kNone;
    if (inflateReset(&z_) != Z_OK || inflate(&z_, Z_FINISH) != Z_STREAM_END || z_.total_out != usize_)
      bad("a damaged block");
    if (crc32(crc32(0, nullptr, 0), reinterpret_cast<const unsigned char*>(text_.data()), usize_) != le32(b + csize_ - 8))
      bad("a damaged block (checksum)");
    loaded_ = at_.coff;
    ++inflated_;
  }

  static constexpr std::uint64_t kNone = ~static_cast<std::uint64_t>(0);
  std::string path_;
  std::ifstream f_;
  z_stream z_;
  std::uint64_t size_ = 0, in_off_ = 0, loaded_ = kNone, inflated_ = 0;
  std::size_t in_n_ = 0;
  std::vector<unsigned char> in_;
  std::vector<char> text_;
  VOffset at_;
  std::uint32_t csize_ = 0, usize_ = 0, data_ = 0;
  bool known_ = false;
};

// The whole text of a small bgzip (or gzip) file: an index.
inline std::vector<unsigned char> gz_all(const std::string& path) {
  gzFile f = gzopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("Cannot open " + path);
  std::vector<unsigned char> out;
  std::size_t n = 0;
  for (;;) {
    out.resize(n + (std::size_t(1) << 20));
    const int got = gzread(f, out.data() + n, 1u << 20);
    if (got < 0) { gzclose(f); throw std::runtime_error("Read error in " + path); }
    if (got == 0) break;
    n += static_cast<std::size_t>(got);
  }
  gzclose(f);
  out.resize(n);
  return out;
}

}  // namespace plink4r

#endif
