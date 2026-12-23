# sldscCS 0.2.8.1

需要 R、C++ 编译器（OpenMP 可选）和 data.table、Rcpp、RcppEigen；读 Parquet 时需要 arrow。

```r
install.packages("sldscCS_0.2.8.1.tar.gz", repos=NULL, type="source")
library(sldscCS)
cache <- ldsc_cs_prepare(gwas, ldscore, ld_dir, control=list(threads=16L))   # 数据只读一次
fit   <- ldsc_cs_refit(cache)                                               # 不再读任何文件
fit[c("status","iter","n_open","total_h2","background_h2","local_h2")]
fit$H2_summary; fit$Annotation_summary
fit$Block_summary[fit$Block_summary$Open, ]
```

命令行入口：`system.file("run_sldsc_cs.R", package="sldscCS")`，参数 `--ld-dir= --cache= --threads= --n-reweight=`。

## 第 1 部分：S-LDSC 初值

    min(Z_j², 30) / g_j = a + N_j (τ0 L2_j + X_jᵀτ) + e_j

- 单一截距；ridge init_lambda = 0.25，只罚注释；不做 CV。
- 权重 1/(max(1, L2) (1/N + h² L2/M)²)。第一步用 h2_init = 0.1，之后做 n_reweight = 2 步，每步用上一步的 h²。
- g_j 是截断的修正：E_j 为上一步的预期 Z²，g_j = E[min(E_j χ²₁, 30)] / E_j。第一步 g = 1。
- 初值只做两件事：给主模型的权重提供 h²；给出每个 SNP 的背景 E_j = max(1, a + N_j(τ0 L2_j + X_jᵀτ))。

## 第 2 部分：S-LDSC-LMM

    Z_j²/N_j = a/N_j + τ0 L2_j + X_jᵀτ + d_bj u_b + ε_j,   Var(ε_j) = σ² φ_b / W_j

- a、τ0：固定效应。τ：gamma-gamma 连续收缩（CS），共用一个 Vg，REML 只优化一个方差比。
- **每块的 anchor**（最多 max_signals = 3 个）：第 1 个是 |Z| 最大的 SNP；之后按条件 Z²/E_j 从大到小加。加入的条件：条件 Z²/E_j 和自己的 Z²/E_j 都过 p_signal = 5e-8；没有任何信号的联合效应与自己的 Z 反号；给定已选信号后剩下的方差 ≥ min_cond_var = 0.1（即与已选信号的 R² ≤ 0.9）。
- 形状 d_j = (R_jS b)² / (bᵀ R_SS b)，b = R_SS⁻¹(z_S/√N_S)，u_b 是这些信号的联合 h²；算注释富集时按 b_k (R_SS b)_k 的份额分给各信号的注释。
- **打开的块**：最大 Z² > qchisq(1 − p_signal) × 各块最大 SNP 处 E 的平均值。最多 max_open = 10% 的块，超出时留 |Z| 最大的。打开的块 u_b 不收缩，其余 u_b = 0。拟合之前就定好，所以结果没有起点问题。
- **φ_b ≥ 1**：块的残差尺度。x_b = log(块平均加权残差平方) − 中位数，x_b ~ N(δ_b, MAD²)，δ_b 用 CS 先验（κ = phi_sparsity/(B − phi_sparsity)，phi_sparsity = 3），log φ_b 为后验均值，只取正的偏离。
- 一个循环同时更新系数、CS 尺度和 φ_b。至少 min_iter = 30 次；σ²、Vg 的 log 变化 < tol = 1e-5，且 CS 尺度和 φ_b 的 log 变化 < tol_local = 1e-5 时停止。φ_b 每次只走 phi_step = 0.1，走满步会在两个状态之间来回跳。
- status = "zero_variance" 表示注释方差估计为 0，块斜率照常拟合。

总 h² = 背景 h²（τ0、τ）+ 局部 h²（Σ u_b）。

## 数据只建立一次

prepare 把 GWAS、LD score、注释各读一次，按 LD block 建好回归矩阵 [L2/M, L_c/M]；初值、选 anchor、主模型的块 Gram 都用这一份。每块的 eigen.bin 读一次。按块 OpenMP 并行。`cache$timing` 给出各步耗时。只有 ld_floor、max_signals、p_signal、min_cond_var、init_lambda、init_cap、h2_init、n_reweight 需要重建缓存。

内部系数为 τ̃ = Mτ（M 为参考面板 SNP 数），`lambda`、`Vg` 在这个尺度上；Parameter_summary 已换回每 SNP 单位。

## 标准误

背景：LD block CR0 三明治。局部：高斯二阶矩恒等式加 signed LD。推导和模拟见 SE_NOTE.md。anchor 与打开的块当作已知，选择误差没有计入。

## 文件

- R/ldsc_strat_cs.R：接口与结果整理
- src/sldsc_profile.h：参数、REML、高斯更新
- src/ldsc_moments.h：面板统计、回归数据、权重、块 Gram
- src/ldsc_background.h：第 1 部分
- src/block_signals.h：anchor 与形状
- src/ldsc_cache.cpp：prepare
- src/block_state.h：φ_b
- src/ldsc_fit.cpp：第 2 部分、标准误
- tests/prepare.R、tests/fit.R：与稠密公式的对照
