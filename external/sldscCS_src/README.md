# sldscCS 0.4.1

`cache <- ldsc_cs_prepare(gwas, ldscore, ld_dir)`，然后 `ldsc_cs_refit(cache)`。驻点默认用 CoJo 选；换成 SuSiE 用 `ldsc_cs_prepare_susie()`。两部分：S-LDSC 初值，S-LDSC-LMM。模型与参数见 inst/README_zh.md，标准误见 inst/SE_NOTE.md，验证见 inst/VALIDATION.md。
