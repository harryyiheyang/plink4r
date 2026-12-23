# 标准误的推导与实现（0.2.8.1）

## 1. 模型与估计量

块 b 内回归 SNP j，y_j = Z_j²/N_j，

    y_j = a/N_j + τ̃0 L2_j/M + (X_j/M)ᵀτ̃ + d_bj u_b + ε_j,   d_bj = r_bj²

r_b 为块内 anchor 的合成形状（单个 anchor 时 r_b = R_{·s}，多个时 r_b = R_{·S}b/√(bᵀR_SS b)）。固定工作权重 W/φ_b（下面仍记作 W）、λ̃、CS 局部尺度后，所有估计量都是 y 的线性函数：

- β̂ = H⁻¹ Σ_b X̃_bᵀ W_b (I − frac_b P_b) y_b，P_b = d_b d_bᵀ W_b sc_b²，sc_b² = 1/(d_bᵀW_b d_b)，frac_b 在打开的块为 1，其余为 0
- û_b = frac_b sc_b² d_bᵀ W_b (y_b − X̃_b β̂)
- 任一遗传力型泛函：T = tᵀβ̂ + Σ_b w_b û_b（总 h²：t = (0, 1, mean(A))，w ≡ 1；背景：w ≡ 0；块偏离：t = 0；类别 c：t = (0, mean_c, AᵀA_c/M)，w_b = Σ_k share_k A_{k,c}）

写成 T = Σ_b ℓ_bᵀ y_b，ℓ_b 分两部分：

    ℓ_b^β = W_b X̃_b H⁻¹ c − frac_b sc_b (U_b·H⁻¹c) W_b d_b,   c = t − Σ_b w_b sc_b frac_b U_b,  U_b = sc_b X̃_bᵀ W_b d_b
    ℓ_b^u = w_b frac_b sc_b² W_b d_b

（ℓ^β 是 β̂ 经由 c 传到 T 的影响，其中 c 已含 Σû 对 β̂ 的依赖 −Σ w sc frac U；ℓ^u 是 û_b 的直接部分。）

## 2. 目标抽样方差

重复 GWAS 抽样，固定的是：参考 LD、大位点效应（模拟中每个大位点 h² 固定）、注释结构。背景效应 β_j ~ N(0, v_j) 每次重抽（RC 的 sim_blocks.cpp 如此；真实数据中它是"多基因背景作为随机效应"的通常解释）。于是在块 b 内

    Z_b = √N R_b β_b^* + ξ_b,  ξ_b ~ N(0, Σ_b),  Σ_b = a R_b + R_b diag(√N) D_b diag(√N) R_b,  D_b = diag(v_j),  v_j = (τ̃0 + A_jᵀτ̃)/M

均值 μ_b = √N R_b β_b^*。只考虑 anchor 的固定效应时 μ_bj = r_bj √(N_j u_b)（signed r，不是 r²），u_b = bᵀR_SS b。

高斯二阶矩恒等式：Cov(Z_i², Z_j²) = 2Σ_ij² + 4 μ_i μ_j Σ_ij。令 q_j = ℓ_bj / N_j，

    Var(Σ_j ℓ_bj y_j) = 2 Σ_ij q_i q_j Σ_ij²  +  4 (q∘μ)ᵀ Σ_b (q∘μ)
                      = 中心项                +  非中心项

## 3. 非中心项：O(m_b K_b)，prepare 阶段一次算完

q∘μ = (ℓ_b/N) ∘ r √(N u_b) = √u_b · ℓ_b ∘ r /√N。ℓ_b 是列基 [W x_j, W d_j]（k+1 列）的线性组合，系数 θ_b = θ_b^β + θ_b^u：

    θ_b^β = ( H⁻¹c ;  −frac_b sc_b (U_b·H⁻¹c) ),    θ_b^u = ( 0 ; w_b frac_b sc_b² )

所以 4(q∘μ)ᵀΣ(q∘μ) = 4 u_b θ_bᵀ K_b θ_b，其中 K_b 是 (k+1)×(k+1) 的核：

    K_b = a · NC_b + (1/M) Σ_{c''∈{baseline, A_1..A_p}} τ̃_{c''} PG_{b,c''}
    NC_b   = Gᵀ G,            G = Λ_b^{1/2} U_bᵀ V_b,          V_b 的列 = (W x_j 或 W d_j) · r_bj / √N_j   （m_b × (k+1)）
    PG_b,c'' = ρᵀ diag(A_c'') ρ,   ρ = R_b diag(√N) V_b = U_b Λ_b (U_bᵀ V_b) 再按行乘 √N_j

NC_b 用 signed LD（r，不是 r²），一次 U_bᵀV_b 乘法 O(m_b K_b (k+1))；PG 再加一次 U_b(Λ T)。全部在 prepare 读 eigen.bin 的同一遍里完成，存入缓存（每块 (k+1)(k+2)/2 × (p+2) 个数）。refit 不再读 LD。

多基因部分的系数 τ̃ 在 refit 时才知道，所以按注释拆开存；refit 时把 Σ τ̃ PG 组合并投影到半正定锥（负特征值只能来自估计噪声）。

## 4. 中心项

2 Σ_ij q_i q_j Σ_ij²，只取 Σ = aR 的部分：2a² (frac sc²)² w_b² Σ_ij c_i c_j R_ij²，c_j = W_j d_j/N_j。
只在 d_j ≥ ld_floor（默认 0.01）的 SNP 子集 S 上算 R_SS = U_S Λ U_Sᵀ 再求 Σ c_i c_j R_ij²，O(|S|² K_b)，不构造全块 LD。缓存里记录 S 承载的 c 质量比例（ct_mass）。

大位点块里非中心项 ≈ 中心项 × 2N u/a（NCP 量级，10²–10⁴），中心项可忽略；未打开的块没有直接项。模拟中中心项对 SE 的贡献 < 1e-4。

## 5. 组装与双重计数

    Var(T) = Σ_b (influence_b · c)²                      [背景与 β̂ 传播部分，CR0 三明治，用完整残差 y − X̃β̂ − d û]
           + Σ_b 4 u_b⁺ (θ^uᵀ K_b θ^u + 2 θ^βᵀ K_b θ^u)   [直接部分及其与 β̂ 部分的协方差，解析]
           + Σ_b 2a² (w_b frac_b sc_b²)² CT_b             [中心项]

- 背景部分用 CR0。CR0 的 score 用完整残差，期望为 0，不含固定信号。
- 交叉协方差 Cov(ĥ²_bg, ĥ²_local) 自动包含在上式：CR0 部分通过 c = t − Σ w sc frac U 的组合，解析部分通过 2θ^βᵀKθ^u。输出 se_decomposition 给出 var_background、var_local、cov_background_local 及 cr0/非中心/中心分量。
- 未包含：中心项中多基因部分与交叉中心项（量级分析可忽略）；anchor 与打开块的选择误差；φ_b 的估计误差。

## 6. 本地验证

inst/sim_check.R：300 块 × 50 SNP，N = 2 万，背景 h² 0.10 每次重抽，大位点合计 h² 0.06 固定，各 100 次，全部收敛。

| 位点数 | 打开的块 | 总 h² 偏差 | 总 h² SD / 平均 SE | 覆盖 | 局部 h² 偏差 | 局部 SD / 平均 SE | 覆盖 |
|---|---|---|---|---|---|---|---|
| 0 | 0 | +0.0018 | 0.0204 / 0.0207 | 0.95 | 0 | – | – |
| 1（Z≈35）| 1 | +0.0018 | 0.0219 / 0.0216 | 0.95 | −0.0003 | 0.0045 / 0.0043 | 0.95 |
| 3（Z≈20）| 3 | −0.0016 | 0.0219 / 0.0217 | 0.96 | 0.0000 | 0.0041 / 0.0043 | 0.96 |
| 8（Z≈12）| 8 | −0.0005 | 0.0206 / 0.0218 | 0.97 | −0.0003 | 0.0043 / 0.0044 | 0.94 |

位点很多、背景稀疏时局部 h² 含有背景里的大效应，"局部"与"背景"的划分不再对应模拟里的真值，此时看总 h²（见 VALIDATION.md）。
