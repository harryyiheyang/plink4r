# 0.2.2 标准误：条件三明治的推导与实现

## 1. 模型与估计量

块 b 内回归 SNP j，y_j = Z_j²/N_j，

    y_j = a/N_j + τ̃0 L2_j/M + (X_j/M)ᵀτ̃ + d_bj u_b + ε_j,   d_bj = r_bj²,  r_b = U_b Λ_b U_b[s_b,:]ᵀ

s_b 为块内 |Z| 最大的 SNP。固定工作权重 W、λ̃、CS 局部尺度后，所有估计量都是 y 的线性函数：

- β̂ = H⁻¹ Σ_b X̃_bᵀ W_b (I − frac_b P_b) y_b，P_b = d_b d_bᵀ W_b sc_b²，sc_b² = 1/(d_bᵀW_b d_b)，frac_b = 1/(1 + prec_b/κ²)
- û_b = frac_b sc_b² d_bᵀ W_b (y_b − X̃_b β̂)
- 任一遗传力型泛函：T = tᵀβ̂ + Σ_b w_b û_b（总 h²：t = (0, 1, mean(A))，w ≡ 1；背景：w ≡ 0；块偏离：t = 0；类别 c：t = (0, mean_c, AᵀA_c/M)，w_b = A_{s_b,c}）

写成 T = Σ_b ℓ_bᵀ y_b，ℓ_b 分两部分：

    ℓ_b^β = W_b X̃_b H⁻¹ c − frac_b sc_b (U_b·H⁻¹c) W_b d_b,   c = t − Σ_b w_b sc_b frac_b U_b,  U_b = sc_b X̃_bᵀ W_b d_b
    ℓ_b^u = w_b frac_b sc_b² W_b d_b

（ℓ^β 是 β̂ 经由 c 传到 T 的影响，其中 c 已含 Σû 对 β̂ 的依赖 −Σ w sc frac U；ℓ^u 是 û_b 的直接部分。）

## 2. 目标抽样方差

重复 GWAS 抽样，固定的是：参考 LD、大位点效应（模拟中每个大位点 h² 固定）、注释结构。背景效应 β_j ~ N(0, v_j) 每次重抽（RC 的 sim_blocks.cpp 如此；真实数据中它是"多基因背景作为随机效应"的通常解释）。于是在块 b 内

    Z_b = √N R_b β_b^* + ξ_b,  ξ_b ~ N(0, Σ_b),  Σ_b = a R_b + R_b diag(√N) D_b diag(√N) R_b,  D_b = diag(v_j),  v_j = (τ̃0 + A_jᵀτ̃)/M

均值 μ_b = √N R_b β_b^*。只考虑 lead SNP 的固定效应时 μ_bj = r_bj √(N_j u_b)（signed r，不是 r²），u_b = β_s²。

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

NC_b 用 signed LD（r，不是 r²），一次 U_bᵀV_b 乘法 O(m_b K_b (k+1))；PG 再加一次 U_b(Λ T)。全部在 prepare 读 eigen.bin 的同一遍里完成，存入缓存（每块 (k+1)(k+2)/2 × (p+2) 个数）。refit、jackknife、EM 不再读 LD。

多基因部分的系数 τ̃ 在 refit 时才知道，所以按注释拆开存；refit 时把 Σ τ̃ PG 组合并投影到半正定锥（负特征值只能来自估计噪声）。

## 4. 中心项

2 Σ_ij q_i q_j Σ_ij²，只取 Σ = aR 的部分：2a² (frac sc²)² w_b² Σ_ij c_i c_j R_ij²，c_j = W_j d_j/N_j。
只在 d_j ≥ ld_floor（默认 0.01）的 SNP 子集 S 上算 R_SS = U_S Λ U_Sᵀ 再求 Σ c_i c_j R_ij²，O(|S|² K_b)，不构造全块 LD。缓存里记录 S 承载的 c 质量比例（ct_mass）。

大位点块里非中心项 ≈ 中心项 × 2N u/a（NCP 量级，10²–10⁴），中心项可忽略；无信号块 frac → 0 使整个直接项消失。模拟中中心项对 SE 的贡献 < 1e-4。

## 5. 组装与双重计数

    Var(T) = Σ_b (influence_b · c)²                      [背景与 β̂ 传播部分，CR0 三明治，用完整残差 y − X̃β̂ − d û]
           + Σ_b 4 u_b⁺ (θ^uᵀ K_b θ^u + 2 θ^βᵀ K_b θ^u)   [直接部分及其与 β̂ 部分的协方差，解析]
           + Σ_b 2a² (w_b frac_b sc_b²)² CT_b             [中心项]

- 背景部分继续用 CR0（PI 要求）。CR0 的 score 用完整残差，期望为 0，不含固定信号。
- 0.2.0/0.2.1 把 û_b 本身当 score，其期望 frac_b u_b* ≠ 0，所以 Σû_b² 把固定大位点遗传力计入方差（4 倍膨胀的来源，0.2.1 已验证）。0.2.2 不再用 Σû_b²。
- 交叉协方差 Cov(ĥ²_bg, ĥ²_local) 自动包含在上式：CR0 部分通过 c = t − Σ w sc frac U 的组合，解析部分通过 2θ^βᵀKθ^u。输出 se_decomposition 给出 var_background、var_local、cov_background_local 及 cr0/非中心/中心分量。
- 未包含：中心项中多基因部分与交叉中心项（量级分析可忽略）；lead SNP 选择的随机性（强位点下 lead 几乎确定）；同块多信号。

## 6. 本地验证（inst/sim_check.R，300 块 × 50 SNP，N = 20000，背景 h² 0.10 每次重抽，大位点合计 h² 0.06 固定）

0.2.4 的停止规则（至少 30 次，内外层 1e-5），各 100 次：

| 位点数 | 收敛 | 局部 h² 均值（真值 0.06）| 经验 SD | √mean(SE²) | 95% 覆盖 |
|---|---|---|---|---|---|
| 1（Z≈35）| 100/100 | 0.0597 | 0.0045 | 0.0043 | 0.95 |
| 3（Z≈20）| 100/100 | 0.0600 | 0.0041 | 0.0043 | 0.96 |
| 8（Z≈12）| 100/100 | 0.0572 | 0.0069 | 0.0043 | 0.80 |

0.2.2 只看外层变化，会在 block 打开之前停止；3 个位点时局部 SE 曾低估约 6 倍（0.0243 对 0.0039），新规则下消失。8 个位点时仍低估约 1.6 倍：即使完全收敛，仍有少数 block 停在强收缩的解上。N = 10 万、20 个位点（Z≈17）时这一现象更明显：完全收敛后平均只打开约 4 个。中性初值（frac=1/2）与直接最大化边际似然都会在无位点时产生假局部 h²（本地约 0.02–0.03），已否决。
