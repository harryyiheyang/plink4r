# 0.2.1 验证记录

- tests/maxz.R 在 0.2.0 的检查之外新增：gamma_fixed=0 的拟合与去掉 Q 列的稠密正规方程一致（固定效应和 BLUP 最大绝对差 < 1e-6）；history$gamma 全为 0；
  se_decomposition 的恒等式 var_total = var_background + var_local + 2 cov、var_local = var_u_self + var_u_correction − 2 cov_u_correction、√var_total = H2_summary 的总 SE，均在 1e-10 内成立；
  旧准则（local_convergence=TRUE，max_iter=1000）与新准则的点估计差 < 1e-4；gamma_fixed=NA 或超出 gamma_limit 被拒绝；无 ld_dir 的全局路径也支持 gamma_fixed。
- tests/validation.R（0.1.0 全局路径）继续通过。
- 真实数据与 300 块模拟上的新旧准则、γ 自由/γ=0、SE 拆解结果见随附报告；0.2.0 的记录在 VALIDATION_020.md。
