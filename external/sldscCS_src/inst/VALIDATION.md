# 0.2.7 验证记录

- tests/validation.R（无 ld_dir 的全局路径）：稠密 GLS/BLUP、REML、profile 尺度、CR0 三明治、类别遗传力与富集，与 R 的 n×n 参考实现一致（误差 1e-12 以下）；一维 log(λ) 优化与 optimize() 一致；gzip 输入一致。
- tests/maxz.R（ld_dir 路径）：与显式稠密混合模型正规方程一致（系数与 u_b 1e-6 内）；NC_b 与 Fᵀdiag(W x r/√N) 的直接计算一致（相对 1e-6，float GEMM）；CT_b 与子集 LD 直接计算一致；se_decomposition 的恒等式；1 线程与 2 线程的缓存完全相同；删块重拟合等于缩小 GWAS 的拟合；停止规则：至少 30 次，且在内外层变化首次同时低于容差时停止；**与 0.2.1 固定 γ=0 的参考值（同 tol）在 1e-9 内相同**，Vg×M² 与 λ/M² 相同到 1e-7。
- tests/maxz.R 另含：带块残差尺度的稠密正规方程一致；φ_b 与 CS 后验均值的直接数值积分一致。上面的对照用 max_pass = 1。1–3 个信号的选择、份额、注释载荷和合成形状与稠密公式一致（N 不等）。
- inst/sim_check.R（重复 GWAS，背景效应每次重抽，大位点效应固定）：见 SE_NOTE.md 第 6 节。
- R CMD check 结果与 hpc7 的真实数据、性能表见随附报告。
背景初值的系数、两种假信号的拒绝规则（自己的 Z 不过线、联合效应反号）与稠密计算一致，并验证去掉规则后这两个 SNP 会被选中。
