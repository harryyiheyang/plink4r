// The class of a variant by its two alleles, free of Rcpp types: SNV or nonSNV.
//
// A variant (chromosome, position, A1, A2) is a SNV when A1 and A2 are each one base A, C, G or T (either case);
// every other variant is a nonSNV: an insertion or deletion in any coding (TC/T, I/D, -/C), a substitution of
// several bases, a symbolic allele (<DEL>, *), a missing code. The two alleles of a SNV may be exchanged when
// two tables are matched (the same variant, counted on the other allele). The alleles of a nonSNV are never
// exchanged: T/TC and TC/T are two variants, so a nonSNV is matched only as written.
#ifndef PLINK4R_VARIANT_CLASS_H
#define PLINK4R_VARIANT_CLASS_H

#include <string>

namespace plink4r {

inline bool is_base(const std::string& a) {
  if (a.size() != 1) return false;
  switch (a[0]) {
    case 'A': case 'C': case 'G': case 'T': case 'a': case 'c': case 'g': case 't': return true;
    default: return false;
  }
}

inline bool is_snv(const std::string& a1, const std::string& a2) { return is_base(a1) && is_base(a2); }

}  // namespace plink4r
#endif
