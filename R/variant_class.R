#' Class of a variant by its two alleles: SNV or nonSNV
#'
#' A variant is a `"SNV"` when `A1` and `A2` are each one base A, C, G or T (either case). Every other variant is
#' a `"nonSNV"`: an insertion or deletion in any coding (TC/T, I/D, -/C), a substitution of several bases, a
#' symbolic allele, a missing code.
#'
#' Every matching of two variant tables in the package ([summarystat_tidy()], [weight_condition()],
#' [geno_score()], [geno_harmonise()], the alignment of an LD panel to a genotype file, [ld_panel_build()]) uses
#' this class. A SNV whose alleles are those of the other table exchanged is the same variant, counted on the
#' other allele, and is matched with its sign flipped. The alleles of a nonSNV are never exchanged (T/TC and TC/T
#' are two variants): it is matched only as written.
#' @param A1,A2 character vectors of alleles, of one length.
#' @return character vector, `"SNV"` or `"nonSNV"`.
#' @export
variant_class <- function(A1, A2) ifelse(.is_snv(A1, A2), "SNV", "nonSNV")

# TRUE for SNV rows (the alleles of these rows may be exchanged in a match).
.is_snv <- function(A1, A2) variant_is_snv_cpp(as.character(A1), as.character(A2))
