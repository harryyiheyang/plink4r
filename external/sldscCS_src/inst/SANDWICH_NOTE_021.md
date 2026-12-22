# 0.2.1 三明治 SE 的拆解与条件推导（只诊断，不改公式）

## 记号

块 b 内回归行 y_b = Z²/N，工作权重 W_b（对角，由预估 h² 固定）。
X̃_b = [1/N, L2, L + γQ_b/N]（固定 γ、λ、局部尺度），d_b 为 lead SNP 的 LD 剖面（r²），
sc_b² = 1/(d_bᵀ W_b d_b)，frac_b = 1/(1 + prec_b/r)。

估计量（权重、λ、γ、局部尺度全部固定后都是 y 的线性函数）：

- β̂ = H⁻¹ Σ_b X̃_bᵀ W_b (I − frac_b P_b) y_b，P_b = d_b d_bᵀ W_b sc_b²，H 为吸收局部项后的罚正规方程矩阵（代码 g.inv = H⁻¹）。
- û_b = frac_b sc_b² d_bᵀ W_b (y_b − X̃_b β̂)。
- ĥ² = tᵀβ̂ + Σ_b û_b，t = (0, M, Σ_j A_j)。

## 代码中的方差（ldsc_maxz.cpp, report）

influence_b = score_bᵀ H⁻¹，其中 score_b = X̃_bᵀ W_b ε̂_b，ε̂_b = y_b − X̃_b β̂ − d_b û_b（背景部分用的是完整残差，已中心化）。

    I_bg  = influence · t
    I_corr = influence · (Uᵀ w),   w_b = sc_b frac_b,   U_b = sc_b X̃_bᵀ W_b d_b
    I_local = u − I_corr
    Var(ĥ²) = ‖I_bg + I_local‖² = ‖I_bg‖² + ‖I_local‖² + 2 I_bgᵀ I_local
    ‖I_local‖² = ‖u‖² + ‖I_corr‖² − 2 uᵀ I_corr

这些量在 se_decomposition 中逐项输出。

## 条件三明治（固定遗传结构、重复 GWAS 抽样）

条件模型：y_b = X̃_b β + d_b u*_b + ε_b，u*_b 固定（模拟里 8 个大位点效应量固定为 ±√(0.06/8·n)），
E ε_b = 0，Cov ε_b = Σ_b。则

    Var(ĥ²) = Σ_b ℓ_bᵀ Σ_b ℓ_b,   ℓ_b = 对 y_b 的总影响向量
            = W_b (I − frac_b P_b) X̃_b H⁻¹ (t − Uᵀw) + frac_b sc_b² W_b d_b.

CR0 的做法是用 ε̂_b ε̂_bᵀ 代替 Σ_b。关键在于 ε̂_b 必须是完整残差。

- 背景部分：代码 score_b = X̃_bᵀ W_b ε̂_b 用的是完整残差，E[score_b | u*] ≈ 0，正确。
- 局部部分：代码直接用 û_b 作为块 b 对 Σû 的"score"。而
  û_b = frac_b sc_b² d_bᵀ W_b r_b，r_b = y_b − X̃_b β̂ 是去掉局部项之前的残差，
  E[r_b | u*] = d_b u*_b ≠ 0，所以 E[û_b | u*] = frac_b u*_b，
  ‖u‖² = Σ_b û_b² ≈ Σ_b (frac_b u*_b)² + 噪声。
  这一项把固定的大位点遗传贡献本身当成了抽样方差。

数值预期（模拟）：8 个大位点块 frac_b ≈ 1，u*_b = 0.0075，
Σ û_b² ≈ 8 × 0.0075² = 4.5e-4，√ = 0.021，与观察到的 SE 0.022 一致；
重复间实际 SD 0.0055 对应的是 ‖I_bg‖² + ‖I_corr‖² 一级的量。

若局部 score 也用完整残差：d_bᵀ W_b ε̂_b = d_bᵀ W_b r_b − d_bᵀ W_b d_b û_b = (1 − frac_b) d_bᵀ W_b r_b，
于是 CR0 局部 score = (1 − frac_b) û_b（输出 var_u_centered）。
对 frac_b → 1 的大位点块它趋于 0，对 frac_b → 0 的空块也趋于 0，
这是 CR0 在高杠杆点的已知向下偏差（HC2/HC3 用 (1−h) 修正；现有公式恰好等价于 HC3 形式，而在 u* 固定时 HC3 把固定信号放了回去）。
固定 u* 下的模型条件方差是 Var(û_b) = frac_b² sc_b² σ²（输出 var_u_conditional_model），介于两者之间，可与重复模拟的 SD 对照。

## 结论（待 hpc7 模拟验证）

四倍膨胀的来源预计是 ‖u‖²（var_u_self）这一项，即把大位点的固定遗传贡献计入了抽样方差。
未经模拟验证前不删除 f.u 项；0.2.1 只输出拆解，供对照 var_u_self、var_u_centered、var_u_conditional_model 与重复 SD。
