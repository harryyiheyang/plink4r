# sldscCS 0.2.6.2

`cache <- ldsc_cs_prepare(gwas, ldscore, ld_dir)`，然后 `ldsc_cs_refit(cache)`。每块取原始 |Z| 最大的 SNP，eigen.bin 只在 prepare 读一次（OpenMP 按块并行）。模型、重参数化、标准误见 inst/README_zh.md 与 inst/SE_NOTE.md，验证见 inst/VALIDATION.md。
