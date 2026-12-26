# sldscCS 0.4.1

需要 R、C++ 编译器（OpenMP 可选）和 data.table、Rcpp、RcppEigen；读 Parquet 时需要 arrow。

```r
install.packages("sldscCS_0.4.1.tar.gz", repos=NULL, type="source")
library(sldscCS)
cache <- ldsc_cs_prepare(gwas, ldscore, ld_dir, control=list(threads=16L))   # 数据只读一次
fit   <- ldsc_cs_refit(cache)                                               # 不再读任何文件
fit[c("status","iter","n_open","total_h2","background_h2","local_h2")]
fit$H2_summary; fit$Annotation_summary
fit$Block_summary[fit$Block_summary$Open, ]
```

命令行入口：`system.file("run_sldsc_cs.R", package="sldscCS")`，参数 `--ld-dir= --cache= --threads= --n-reweight= --anchors=cojo|susie`。

## 单步接口

每一步都可以单独调用，用的就是主流程的同一份代码。

| R 函数 | 做什么 | 输入 |
|---|---|---|
| `ldsc_cs_initial(gwas, ldscore)` | 第 1 部分：S-LDSC 初值，给 h²、系数、每个 SNP 的背景 E_j | 不需要 LD 文件 |
| `ldsc_cs_signals(z, N, R, expected)`、`ldsc_cs_signals_susie(...)` | 一个 block 的 anchor 和局部形状 d_j，CoJo 或 SuSiE | 该块的 LD 矩阵 |
| `ldsc_cs_open(cache)` | 哪些 block 打开 | 缓存 |
| `ldsc_cs_residual_scale(rss, count, sigma2)` | 每个 block 的降权系数 φ_b | 每块的平均加权残差平方 |

别的包从 C++ 调用：DESCRIPTION 里写 `Imports: sldscCS` 和 `LinkingTo: Rcpp, RcppEigen, sldscCS`，NAMESPACE 里导入 sldscCS，然后

```cpp
#include <sldscCS.h>
Eigen::VectorXd phi = sldscCS::ldsc_residual_scale_cpp(rss, count, sigma2, control);
```

C++ 接口共八个：`ldsc_prepare_cpp`、`ldsc_prepare_susie_cpp`、`ldsc_refit_cpp`、`ldsc_initial_cpp`、`ldsc_signals_cpp`、`ldsc_signals_susie_cpp`、`ldsc_open_cpp`、`ldsc_residual_scale_cpp`。`control` 传 `ldsc_cs_control()` 的结果。

## 第 1 部分：S-LDSC 初值

    min(Z_j², 50) = a + N_j (τ0 L2_j + X_jᵀτ) + e_j

- 单一截距；ridge init_lambda = 0.25，只罚注释；不做 CV。
- 权重 1/(max(1, L2) (1/N + h² L2/M)²)。第一步用 h2_init = 0.1，之后做 n_reweight = 1 步，每步用上一步的 h²。
- Z² 截断在 init_cap = 50，不做修正，所以初值 h² 偏低。
- 初值不进入最终估计，只做两件事：给主模型的权重提供 h²（只影响效率）；给出每个 SNP 的背景 E_j = max(1, a + N_j(τ0 L2_j + X_jᵀτ))，用来判断信号是否过线。

## 第 2 部分：S-LDSC-LMM

    Z_j²/N_j = a/N_j + τ0 L2_j + X_jᵀτ + d_bj u_b + ε_j,   Var(ε_j) = σ² φ_b / W_j

- a、τ0：固定效应。τ：gamma-gamma 连续收缩（CS），共用一个 Vg，REML 只优化一个方差比。
- **每块的 anchor（驻点）**：有两种选法，各是一个函数，后面的步骤完全一样。
  - `ldsc_cs_prepare()`，CoJo（默认用这个），最多 max_signals = 3 个：第 1 个是 |Z| 最大的 SNP；之后按条件 Z²/E_j 从大到小加，条件 Z²/E_j 也要过 p_signal = 5e-8。
  - `ldsc_cs_prepare_susie()`，SuSiE，最多 susie_effects = 5 个：块里有 SNP 的 Z²/E_j 过 p_signal 才跑，模型是 z ~ N(R b, E R)；单效应的先验方差是 V E_j，V 在 1 到 susie_vmax 的网格上选。纯化：susie_coverage = 95% 的可信集内最小 |r| ≥ susie_min_r = 0.5 的单效应才算。每个单效应取后验权重最大的 SNP 作候选，按边际 Z²/E_j 从大到小加入；没有候选进入时用 |Z| 最大的 SNP。
  - 两种选法共同的条件：自己的 Z²/E_j 过 p_signal；没有任何 anchor 的联合效应与自己的 Z 反号；给定已选 anchor 后剩下的方差 ≥ min_cond_var = 0.1（即与已选 anchor 的 R² ≤ 0.9）。
- 形状 d_j = (R_jS b)² / (bᵀ R_SS b)，b = R_SS⁻¹(z_S/√N_S)，u_b 是这些信号的联合 h²；算注释富集时按 b_k (R_SS b)_k 的份额分给各信号的注释。
- **打开的块**：最大 Z² > qchisq(1 − p_signal) × 各块最大 SNP 处 E 的平均值。最多 max_open = 10% 的块，超出时留 |Z| 最大的。打开的块 u_b 不收缩，其余 u_b = 0。拟合之前就定好，所以结果没有起点问题。
- **φ_b**：只用来给拟合得差的块降权，权重除以 φ_b。残差方差 = σ² λ_b / W，λ_b 用 inverse-gamma 形式的 CS 先验（Hamura 等，arXiv 2203.08440）：λ_b | u_b ~ IG(1 + k u_b, k u_b)，u_b ~ scaled-beta(a_cs, b_cs)，k = ((B − phi_sparsity)/phi_sparsity)²，phi_sparsity = 3（设为 0 即不降权）。大部分块 λ_b ≈ 1，少数可以很大。给定 u_b，E[1/λ_b] 是闭式，u_b 用一维数值积分；1/φ_b = E[1/λ_b]。
- 块内的 SNP 相关，所以 χ² 自由度 ν 不用 SNP 数，而由各块残差的离散程度估计：trigamma(ν/2) = MAD(log 块平均加权残差平方)²，全基因组一个 ν。
- 一个循环同时更新系数、CS 尺度和 φ_b。至少 min_iter = 30 次；σ²、Vg 的 log 变化 < tol = 1e-5，且 CS 尺度和 φ_b 的 log 变化 < tol_local = 1e-5 时停止。
- status = "zero_variance" 表示注释方差估计为 0，块斜率照常拟合。

总 h² = 背景 h²（τ0、τ）+ 局部 h²（Σ u_b）。

## 数据只建立一次

prepare 把 GWAS、LD score、注释各读一次，按 LD block 建好回归矩阵 [L2/M, L_c/M]；初值、选 anchor、主模型的块 Gram 都用这一份。每块的 eigen.bin 读一次。按块 OpenMP 并行。`cache$timing` 给出各步耗时。只有 ld_floor、max_signals、p_signal、min_cond_var、susie_*、init_lambda、init_cap、h2_init、n_reweight 需要重建缓存。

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
