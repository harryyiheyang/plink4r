#' plink4r: genotype files in R, their products, and the analyses made of them
#'
#' - Files: [geno_file()], [geno_open()], [geno_write()]; haplotypes: [hap_open()], [hap_table()], [geno_haplotype()].
#' - Products of a genotype matrix: [geno_crossprod()], [geno_multiply()], [geno_wcrossprod()], [geno_cor()].
#' - Editing: [geno_construct()], [geno_subset()], [geno_harmonise()], [geno_merge()], [genotype_fill()].
#' - Association: [null_fit()] or [null_model()], then [gwas()] or [gxe()]; many outcomes: [xqtl()].
#' - Scores: [geno_score()]; weights from summary statistics: [sbayesrc()].
#' - Summary statistics: [summarystat_tidy()], [sumstat_flip()], [sumstat_impute()]; LD panels: [ld_panel_build()].
#'
#' @keywords internal
"_PACKAGE"

# The columns that data.table expressions name.
utils::globalVariables(c(".", "A1", "A1Freq", "A2", "AF", "BETA", "BP", "BP37", "BP38", "Block", "CHR", "Chrom", "EndBP", "INFO",
                         "Index", "N", "NumSNP", "P", "POS", "SE", "StartBP", "Z", "cid", "end", "est_gb", "g", "i", "i.i",
                         "members", "mk", "n_flip", "palindromic", "prefix", "ref_row", "several", "sgn", "src", "start", "x.row"))
