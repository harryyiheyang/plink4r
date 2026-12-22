# sldscCS 0.2.7

需要 R、C++ 编译器（OpenMP 可选）和 data.table、Rcpp、RcppEigen。读取 Parquet 时需要 arrow。该独立包不修改 plink4r。

```r
install.packages("sldscCS_0.2.7.tar.gz", repos=NULL, type="source")
library(sldscCS)
cache <- ldsc_cs_prepare(gwas, ldscore, ld_dir, control=list(threads=16L))   # 一次读 LD
fit   <- ldsc_cs_refit(cache, sparsity=3)                                   # < 1 秒，可反复
fit[c("status","iter","total_h2","background_h2","local_h2","lambda","Vg")]
fit$H2_summary; fit$Annotation_summary
head(fit$Block_summary[order(-abs(fit$Block_summary$Local_h2)), ])
fit$timing      # prepare 各阶段与 refit 的耗时
```

`ldsc_strat_cs(gwas, ldscore, ld_dir=...)` 等价于 prepare + refit。不给 ld_dir 时是普通的分层 LD score 回归（没有块斜率），同一套代码。命令行入口 `system.file("run_sldsc_cs.R", package="sldscCS")`，支持 `--ld-dir= --cache= --threads= --sparsity= --jackknife`。

## 唯一模型

    Z_j²/N_j = a/N_j + τ0 L2_j + X_jᵀτ + d_bj u_b + ε_j

- a、τ0：不收缩的固定效应。
- τ：每个注释一个 gamma-gamma 连续收缩（CS）局部尺度，共用一个 Vg。
- u_b：每个 LD block 一个独立 CS 随机斜率，d_b = r_b∘r_b，r_b = U_b Λ_b U_b[s_b,:]ᵀ，s_b 为块内原始 |Z| 最大的 SNP。先验尺度 σ²κ²ψ_b/(d_bᵀW_bd_b)，κ = sparsity/(B − sparsity)。
- REML 只优化一个方差比 λ̃（log 尺度），残差方差解析 profile。
- 背景初值：快速 S-LDSC，Z² 截断在 init_cap（30），ridge init_lambda（0.5，只罚注释，不 CV），单一截距。E_j = max(1, a + N_j/M(τ̃0 L2_j + Σ τ̃_c L_cj))。只用来选信号，不进最终模型。系数存在 cache$stats$background。
- 块内多信号：第 1 个是 |Z| 最大的 SNP。其后按条件 Z²/E_j 从大到小加，最多 max_signals = 3 个，须同时满足：条件 Z²/E_j 和自己的 Z²/E_j 都过 p_signal（5e-8）；加入后没有任何信号的联合效应与自己的 Z 反号；给定已选信号后的方差不小于 min_cond_var（0.1）。联合效应 b = R_SS⁻¹(z_S/√N_S)，合成形状 d_j = (R_jS b)²/(bᵀR_SS b)，u_b 是这些信号的联合 h²。总富集里 u_b 按 b_k(R_SS b)_k 的份额分给各信号的注释，份额为正、和为 1。改这些参数需重建缓存。
- 残差：Var(ε_j) = σ² φ_b / W_j，φ_b ≥ 1。对 x_b = log(块平均加权残差平方) − 中位数，设 x_b ~ N(δ_b, s²)、s = MAD、δ_b 用同一 sparsity 的 CS 先验，log φ_b 取 δ_b 的后验均值（只取正偏离）。普通块 φ_b ≈ 1，GPT 这类块自己承担残差，不再抬高全局 σ²。
- 起点：lead |Z| 最大的 n_start = 13 个块中，Z² / (截距 + N·L'τ) 仍达 p_start = 5e-8 的从"不收缩"开始，其余从强收缩开始。
- 拟合分多轮（max_pass 30）：每轮用上一轮的拟合更新 φ_b 和起点再拟合，φ_b 的 log 变化 < tol_pass（1e-3）且起点不变时停。max_pass = 1 即 0.2.4 的单一残差方差模型。只在给了 ld_dir 时启用。
- 收敛：至少 min_iter = 30 次迭代，且外层 max(|Δlog Vg|, |Δlog σ²|) < tol（1e-5）、内层所有局部 CS 尺度的最大 |Δlog| < tol_local（1e-5）同时满足；上限 max_iter = 2000。内层看 log 变化，因为尚未打开的 block 局部 h² 接近 0，外层看不到它。λ̃ 碰到搜索上界时 status = "zero_variance"（注释方差为 0），块斜率照常拟合。history 的 local_change、outer_change 为两层的变化量。

0.2.1 中的 γ、Q、gamma_fixed、角度搜索及其输出已全部删除。0.2.1 固定 γ=0 的结果与 0.2.2 数值相同（tests/maxz.R 对照到 1e-9）。

## 重参数化（0.2.2）

内部统一用 τ̃ = Mτ、X̃ = X/M（baseline 与注释同样缩放），Ṽg = M²Vg，λ̃ = λ/M²，M 为完整参考面板 SNP 数（qc["reference"]）。
- 输出 `lambda`、`Vg` 为新尺度。以 M = 6,487,544 为例，HDL 的 Vg 应从 4.48e-16 变为约 0.01886。
- Parameter_summary 的 τ 与 SE 已转回原始每 SNP 单位（除以 M）；intercept、u_b、局部 CS 尺度定义不变。
- 先验、似然、收缩强度、拟合结果不变。

## 缓存与并行

prepare 在同一遍里按块并行（OpenMP，dynamic 调度，大块优先），每块 eigen.bin 只读一次，只算 r_b = U Λ U[s,:]ᵀ、d_b、块 Gram 以及 SE 需要的 NC_b、PG_b、CT_b（见 SE_NOTE.md），不构造全块 LD。每个线程有独立工作空间；Eigen 内部并行已关闭（EIGEN_DONT_PARALLELIZE），不与 BLAS 嵌套。
`cache$timing`：table_read、match、setup、pilot、blocks_wall、eigen_read_cpu、ld_cpu、gram_cpu（后三者为各线程 CPU 时间之和）、threads。
refit、jackknife、EM、REML 读 LD 的次数为零。

## 标准误

- 背景（β̂ 的所有泛函）：LD block CR0 三明治，score 用完整残差。
- 块偏离 u_b 的直接部分与其同 β̂ 的协方差：高斯二阶矩恒等式 Cov(Z_i²,Z_j²) = 2Σ_ij² + 4μ_iμ_jΣ_ij，Σ = aR + √N R D R √N（参考 LD、残差尺度 a、随机多基因背景 D = diag(v_j)），μ = r√(N u_b)（signed LD）。非中心统计量 O(m_bK_b) 在 prepare 一次算出。
- 不再使用 Σû_b²（0.2.1 查明的 4 倍膨胀来源）。
- `se_decomposition` 给出 var_background、var_local、cov_background_local 和 cr0/非中心/中心分量；`H2_summary` 的 SE 为各泛函的完整 SE；`Block_summary$Local_SE` 为各块直接部分的 SE。
- **局部 SE 不准，仅供参考**：`H2_summary` 的 Block_deviation SE 与 `Block_summary$Local_SE` 在本地 1 个和 3 个位点的模拟里准确，8 个中等位点时低估约 1.6 倍（SE_NOTE.md 第 6 节）。
- 推导、近似与本地模拟校准见 inst/SE_NOTE.md。

## 控制参数（ldsc_cs_control）

a_cs, b_cs, min_iter, max_iter, tol, tol_local, opt_tol, rank_tol, relax, log_grid, log_range, weight_intercept, chunk, ld_floor（CT_b 的 r² 下限，默认 0.01）, threads（0 = 全部）, n_start, p_start, open_start, max_pass, tol_pass, quad_grid, max_signals, p_signal, min_cond_var, init_lambda, init_cap。改 weight_intercept 或 ld_floor 需重建缓存。

## 文件

R/ldsc_strat_cs.R（接口与结果整理）；src/sldsc_profile.h（控制参数、REML profile、高斯更新、GIG）、src/ldsc_moments.h（面板统计、行、权重、块 Gram）、src/ldsc_cache.cpp（并行 prepare）、src/ldsc_fit.cpp（CS-REML 迭代、SE、报告、jackknife）、src/eigen_bin.h（plink4r 的 eigen.bin 读取器）。tests/validation.R（全局路径稠密对照）、tests/maxz.R（块路径稠密对照、SE 统计量、缓存、删块、线程一致性、0.2.1 等价）、inst/sim_check.R（重复 GWAS 模拟）。历史记录在 VALIDATION_010.md、VALIDATION_020.md、VALIDATION_021.md。
