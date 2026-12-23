# ldanchor 0.1.0

用研究自己公布的部分 LD（锚点）加参考面板，拼出这个研究的 LD 面板。计算全部在 C++ 里。

1. `read_pairs()`：读一遍 FinnGen 的 LD 文件，取出面板 SNP 之间的 r。
2. `complete_panel()`：逐块拼，写成 eigen 文件，gcorreml 可以直接读。单独一块用 `complete_block()`。

规则：从面板 LD 出发，改动最小（Kullback-Leibler），使得

- 公布了的 r 对上；
- 研究里有、但没公布的 SNP 对，|r| 不超过公布门槛（`bound`）；
- 研究里没有的 SNP，跟着面板走。

结果自动正定。FinnGen 的 r 按主要等位基因算正负；`align` 用面板把每个 SNP 的正负对齐。
