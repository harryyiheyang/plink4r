# sldscCS 0.2.1

需要 R、C++ 编译器和 data.table、Rcpp、RcppEigen。读取 Parquet 时需要 arrow。该独立包不修改 plink4r。

```r
install.packages("sldscCS_0.2.0.tar.gz", repos=NULL, type="source")
library(sldscCS)
fit <- ldsc_strat_cs(gwas, ldscore, ld_dir=ld_dir)
fit[c("status","iter","background_h2","local_h2","total_h2","gamma")]
fit$Annotation_summary
head(fit$Block_summary[order(-abs(fit$Block_summary$Local_h2)), ])
```

如需多次拟合，首次就用以下入口，避免重复读面板。

```r
cache <- ldsc_cs_prepare(gwas, ldscore, ld_dir)
saveRDS(cache,"HDL_cs_cache.rds")
fit <- ldsc_cs_refit(cache)
jk <- ldsc_cs_refit(readRDS("HDL_cs_cache.rds"),jackknife=TRUE)
```

## 0.2.1 的三处改动（PI 决定，范围不扩大）

1. 收敛准则：只监测 REML 方差分量，max(|Δlog Vg|, |Δlog σ²|) < tol；默认 tol=1e-5，max_iter=300。不再要求所有注释和块的局部尺度同时收敛，局部尺度的最大对数变化仍记录在 history$change 和 local_change 作诊断。零方差边界单独以 status="zero_variance" 停止。control=list(local_convergence=TRUE) 恢复 0.2.0 的旧准则。
2. gamma_fixed：ldsc_strat_cs() 和 ldsc_cs_refit() 新增 gamma_fixed=NULL。NULL 为 REML 联合优化 γ 与 λ；0 严格固定 γ=0，只做一维 λ 优化。两者同一计算核心、先验、权重和缓存。run_sldsc_cs.R 加 --gamma-fixed=0。
3. SE 诊断（公式未改）：输出 se_decomposition，把总 h² 的三明治方差精确拆为 var_background=‖I_bg‖²、var_local=‖I_local‖²、cov_background_local；I_local = u − I_corr 再拆为 var_u_self=‖u‖²、var_u_correction=‖I_corr‖²、cov_u_correction。另给两个诊断量：var_u_centered=Σ((1−frac_b)u_b)²（用完整残差 y−Xβ−d·u 做 CR0 局部 score 时的值）和 var_u_conditional_model=σ²Σfrac_b²sc_b²（固定 u* 下 Σu 的模型条件方差）。推导见 inst/SANDWICH_NOTE.md。

## 输入和计算

- gwas 包含 Block、Index、Z、N。ldscore 为全参考表，含 Block、Index、L2、A_name、L2_name 配对列。支持数据框、文本、gzip 和 Parquet。对齐键是同一面板的 Block 和 Index。两表均提供 A1、A2 时核对方向。索引在块内从 0 开始，ldscore 需要每个块的完整参考行。请先选定目标染色体和人群。无效 GWAS 行和未匹配记录计入 qc。
- ld_dir 指向 block<N>.eigen.bin 所在目录。每个参与回归的块在有效匹配行中选择原始 |Z| 最大的 SNP，并列时取 Index 最小者。默认 z_max=Inf。显式截断只影响拟合的响应和预估权重。thresh 与生成 LD score 时保持一致，默认保留全部已存特征对。未传入 ld_dir 的旧调用保留 0.1.0 的全局拟合。
- 默认先用全局 WLS 重加权三轮，再冻结权重。预估步骤不读 eigen.bin。若要复现早期原型的固定权重，可设 h2_init 为已有估计、n_reweight=0。每块只读一次 eigen.bin 来计算 d = (U diag(lambda) U[lead,]') 的逐项平方。采用与 plink4r 相同的截断 LD 约定。新性状、面板、LD 截断阈值、注释、样本量、匹配集合或工作权重变化时，需要重建缓存。
- 缓存只保留拟合所需汇总数据，包含每块 Lead_index 和 Lead_absZ，按研究数据要求管理。没有匹配行的参考块参与参考统计，其局部偏离记为零，截距为外推值。缓存中保存分块交叉积的上三角以支持条件标准误和删除重拟合。

## 解释

    E[Z_j² / N_j] = (a + gamma Q_b' tau)/N_j + tau0 L2_j + X_j' tau + d_j u_b

Q 是参考块注释均值减全局均值。a 和 tau0 不收缩。全局注释 tau 共用一个 Vg，按注释方差标准化。每块有一个独立先验的局部遗传偏离 u_b。其条件方差为 sigma² kappa² psi_b / (d_b' W_b d_b)，kappa = sparsity/(B-sparsity)，B 为有回归数据的块数。默认 sparsity=3 只控制先验尺度。全局注释和各块均用 gamma-gamma 局部尺度，所有块从相同的强收缩状态开始。REML 优化 gamma 和 lambda=sigma²/Vg，剖面估计残差尺度。局部精度用条件高斯二阶矩做变分更新。

- 检查 status、converged、history 和 qc。局部效应可以为负。Fraction 表示给定精度的块更新比例，不能当 PIP 或显著性。Block_summary$Local_h2 为块的额外遗传力。total_h2 = background_h2 + local_h2。H2_summary 中 Total 之外各行相加即为总遗传力。
- Annotation_summary 里 Background_enrichment 仅用全局部分，Enrichment 加上局部贡献。Local_h2 按选中 SNP 的注释归属计算。类别允许重叠，类别遗传力不宜直接相加。类别富集只对二元注释计算。
- 这是同一 GWAS 选点和拟合的研究估计，可能产生选择偏差。代理 SNP 注释错误、同块多信号和 LD 错配仍需验证。CR0 条件标准误和可选 jackknife 都没有校正选点偏差。jackknife 固定原始权重、参考集合和先验比例，去掉被删块的局部贡献，重新拟合剩余参数，成本约为逐块重拟合。单独查看 jackknife$status 和 jackknife$se。

## 文件入口

通过 system.file("run_sldsc_cs.R",package="sldscCS") 找到安装脚本。脚本在 LD 表有 CHR 时仅取常染色体。缺少 Block、Index 时，按 SNP、A1、A2 精确匹配。

```sh
Rscript run_sldsc_cs.R HDL.tsv ldscore.tsv.gz HDL_fit.rds --ld-dir=/path/to/panel --cache=HDL_cache.rds
```
