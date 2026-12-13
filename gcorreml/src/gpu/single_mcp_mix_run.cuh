// Top layer, GPU over MPI ranks: the single-trait MCP fit of the block-mixture intercept models (main_single_mcp_emix*_gpu.cu).
// The run of single_mcp_run.cuh, copied and edited [rule: one more model in the same layer is a copy, then edited]: the
// pass is MixPass (mix_pass.cuh) around RankPass, so every block's likelihood is the mixture over the intercept grid with
// fixed prior weights (--e-grid, --e-prior); the start sees the prior mean intercept (StartInput::e_mean); after the fit
// one more pass gives each block's posterior class probabilities: <out>_mix.tsv (scale, prior, mean posterior weight,
// blocks whose largest posterior is that class) and <out>_block_post.tsv (per block: ll, ll per class, posterior per
// class, posterior mean intercept). Reading, kernels, ranks, the driver and the other outputs as single_mcp_run.cuh;
// the summary's loglik is the mixture log-likelihood and its intercept the fixed intercept parameter (1: the class
// intercepts are the scales).
#ifndef GCORREML_SINGLE_MCP_MIX_RUN_CUH
#define GCORREML_SINGLE_MCP_MIX_RUN_CUH

#include "single_mcp_run.cuh"
#include "mix_pass.cuh"

namespace gcorreml {

inline int run_single_mcp_mix_ranks(int argc, char** argv, const SingleMcpModel& model, MPI_Comm comm) try {
  using namespace single_mcp_detail;
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
  // options
  std::string eigen_dir, snps, kernels, out = model.program;
  std::vector<std::string> sumstats, annot_cols;
  double thresh = 0.995;  // eigenpairs kept per block [PI: "那我们默认0.995"]; 0 keeps every stored eigenpair
  int threads = 0;
  double start_h2 = 0.15;  // flat start: h2 used when the flat fit gives v_0 <= 0
  McpOpts ao;
  GpuPassOpts go;
  std::vector<double> grid = {1, 1.3, 1.8, 2.5, 5};       // intercept scales [PI: "我觉得就是1/1.3/1.8/2.5/5"]
  std::vector<double> prior = {0.40, 0.30, 0.17, 0.10, 0.03};  // prior weights, guessed, never from the data, the last the
                                                         // rarest [PI: "比例是xxx（最后最稀有）"; values: candidate]
  std::map<std::string, double> opt;
  auto need = [&](int& i) -> std::string {
    if (++i >= argc) throw std::runtime_error("missing value after " + std::string(argv[i - 1]));
    return argv[i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    bool own = false;
    for (const auto& mo : model.options) if (k == mo.first) { opt[k] = std::stod(need(i)); own = true; }
    if (own) continue;
    if (k == "--eigen") eigen_dir = need(i);
    else if (k == "--snps") snps = need(i);
    else if (k == "--sumstats") sumstats = split(need(i));
    else if (k == "--kernels") kernels = need(i);
    else if (k == "--annot-cols") annot_cols = split(need(i));
    else if (k == "--out") out = need(i);
    else if (k == "--thresh") thresh = std::stod(need(i));
    else if (k == "--threads") threads = std::stoi(need(i));
    else if (k == "--maxit") ao.maxit = std::stoi(need(i));
    else if (k == "--newton-tol") ao.newton_tol = std::stod(need(i));
    else if (k == "--start-h2") start_h2 = std::stod(need(i));
    else if (k == "--mcp-gamma") ao.gamma = std::stod(need(i));
    else if (k == "--threshold") ao.threshold = need(i);
    else if (k == "--alpha") ao.alpha = std::stod(need(i));
    else if (k == "--cbh-rounds") ao.cbh_rounds = std::stoi(need(i));
    else if (k == "--cd-sweeps") ao.cd_sweeps = std::stoi(need(i));
    else if (k == "--step-init") ao.step_init = std::stod(need(i));
    else if (k == "--step-min") ao.step_min = std::stod(need(i));
    else if (k == "--step-max") ao.step_max = std::stod(need(i));
    else if (k == "--gpu-mem-gb") go.gpu_mem_gb = std::stod(need(i));
    else if (k == "--streams") go.n_streams = std::stoi(need(i));
    else if (k == "--profile-pass") go.profile = true;
    else if (k == "--f16-exp") go.f16_exp = std::stoi(need(i));
    else if (k == "--e-grid" || k == "--e-prior") {
      std::vector<double> v;
      for (const std::string& f : split(need(i))) v.push_back(std::stod(f));
      (k == "--e-grid" ? grid : prior) = v;
    }
    else throw std::runtime_error("unknown option " + k);
  }
  if (eigen_dir.empty() || snps.empty() || sumstats.empty() || kernels.empty() || annot_cols.empty()) {
    std::string u = "usage: " + model.program +
        " --eigen DIR --snps snp_table.tsv --sumstats t1.ma[,t2.ma,...] --kernels XK_DIR --annot-cols c1,c2,...\n"
        "        [--out prefix] [--thresh 0.995 (0: all stored)] [--threads n] [--maxit 100] [--newton-tol 1e-3]\n"
        "        [--start-h2 0.15 (start h2 when the flat fit gives v_0 <= 0)]\n"
        "        [--threshold by|bh|bonferroni|universal] [--alpha 0.1] [--mcp-gamma 2] [--cbh-rounds 10]\n"
        "        [--cd-sweeps 200] [--step-init 1] [--step-min 0.1] [--step-max 1]\n"
        "        [--gpu-mem-gb 24] [--streams 3] [--f16-exp 14] [--profile-pass]\n"
        "        [--e-grid 1,1.3,1.8,2.5,5] [--e-prior 0.40,0.30,0.17,0.10,0.03 (fixed prior weights, sum 1)]\n"
        "        (MPI: srun -n R, one GPU per rank: node-local rank mod GPUs on the node)";
    for (const auto& mo : model.options) u += "\n        " + mo.second;
    throw std::runtime_error(u);
  }
  if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
  ao.threads = threads;
  int rank = 0, size = 1, lrank = 0;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  {
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &lrank);
    MPI_Comm_free(&local);
  }
  const bool root = rank == 0;
  std::ostringstream quiet;
  std::ostream& log = root ? static_cast<std::ostream&>(std::cerr) : static_cast<std::ostream&>(quiet);
  int ngpu = 0;
  if (cudaGetDeviceCount(&ngpu) != cudaSuccess || ngpu == 0) throw std::runtime_error("rank " + std::to_string(rank) + ": no GPU visible");
  go.device = lrank % ngpu;

  Panel panel = read_panel(snps, annot_cols);
  const int B = static_cast<int>(panel.blocks.size()), K = static_cast<int>(annot_cols.size());
  const int T = static_cast<int>(sumstats.size()), J = static_cast<int>(model.diag.size());
  log << "read_panel: " << mem_now() << "\n";
  std::vector<Sumstats> ss;
  for (int tr = 0; tr < T; ++tr) {
    ss.push_back(read_sumstats(sumstats[tr], panel));
    log << sumstats[tr] << ": matched " << ss[tr].matched << ", missing " << ss[tr].missing << " (z=0), median N "
              << ss[tr].n_median << "\n";
  }
  double m_tot = 0;
  VectorXd sumA = VectorXd::Zero(K);
  for (int b = 0; b < B; ++b)
    for (std::size_t i = 0; i < panel.snp[b].size(); ++i) {
      m_tot += 1;
      for (int c = 0; c < K; ++c) sumA[c] += panel.annot[b][i][c];
    }
  // the blocks dealt to the ranks by cost (sum of k^3, largest first, to the least loaded rank)
  std::vector<int> kk(B);
  for (int b = 0; b < B; ++b) {
    const std::string path = eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    kk[b] = read_eigen_head(in, path, thresh).k;
  }
  std::vector<int> owner(B), bord(B);
  std::iota(bord.begin(), bord.end(), 0);
  std::sort(bord.begin(), bord.end(), [&](int x, int y) { return kk[x] > kk[y]; });
  std::vector<double> load(size, 0.0);
  for (int b : bord) {
    const int r = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
    owner[b] = r;
    load[r] += std::pow(static_cast<double>(kk[b]), 3);
  }
  std::vector<int> lb;  // this rank's blocks
  for (int b = 0; b < B; ++b) if (owner[b] == rank) lb.push_back(b);
  // this rank's blocks: eigen files, projections, kernels; (lambda, w of every trait) of every block and tr F_0 summed
  // over the ranks
  std::vector<AddBlock> blocks(B);
  std::vector<long> boff(B + 1, 0);
  for (int b = 0; b < B; ++b) boff[b + 1] = boff[b] + static_cast<long>(kk[b]) * (T + 1);
  std::vector<double> buf(boff[B] + 2, 0.0);  // the last two entries: tr F_0, the log-Jacobian of lam_adjust
  if (buf.size() > static_cast<std::size_t>(INT_MAX)) throw std::runtime_error("(lambda, w) exceed one MPI message");
  std::vector<std::vector<int>> nbr_no(B);
  std::vector<double> trf(B, 0.0), ljac(B, 0.0);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int i = 0; i < static_cast<int>(lb.size()); ++i) oe.run([&] {
    const int b = lb[i];
    EigenBlock16 eb = read_eigen_block16(eigen_dir + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    if (eb.m != static_cast<int>(panel.snp[b].size()))
      throw std::runtime_error("block " + std::to_string(panel.blocks[b]) + ": eigen.bin rows " + std::to_string(eb.m) +
                               " != snp table rows " + std::to_string(panel.snp[b].size()));
    MatrixXd z(eb.m, T);
    for (int tr = 0; tr < T; ++tr) for (int l = 0; l < eb.m; ++l) z(l, tr) = ss[tr].z[b][l];
    const MatrixXd w = project16(eb, z);
    nbr_no[b] = read_xkern(kernels + "/block" + std::to_string(panel.blocks[b]) + ".xk.bin", panel.blocks[b], eb.k, K,
                           thresh, blocks[b]);
    make_packr(blocks[b]);
    // the model's eigenvalues (default: as stored); lambda -> lambda' rescales w by sqrt(lambda / lambda') and the
    // kernels by s = sqrt(lambda' / lambda) on both sides
    VectorXd lam_b = eb.lam;
    if (model.lam_adjust) {
      const VectorXd la = model.lam_adjust(lam_b, eb.m, opt);
      const VectorXd sc = (la.array() / lam_b.array()).sqrt();
      scale_kernels(blocks[b], sc);
      lam_b = la;
      ljac[b] = 0.5 * (eb.lam.array() / la.array()).log().sum();  // w' = w sqrt(lambda / lambda'): log |dw'/dw|
    }
    double* p = buf.data() + boff[b];
    for (int l = 0; l < eb.k; ++l) p[l] = lam_b[l];
    for (int tr = 0; tr < T; ++tr)
      for (int l = 0; l < eb.k; ++l) p[eb.k * (1 + tr) + l] = w(l, tr) * std::sqrt(eb.lam[l] / lam_b[l]);
    for (float rl : blocks[b].r) trf[b] += static_cast<double>(rl) * rl;
  });
  oe.rethrow();
  for (int b : lb) { buf[boff[B]] += trf[b]; buf[boff[B] + 1] += ljac[b]; }
  MPI_Allreduce(MPI_IN_PLACE, buf.data(), static_cast<int>(buf.size()), MPI_DOUBLE, MPI_SUM, comm);
  const double trF0 = buf[boff[B]];
  const double log_jac = buf[boff[B] + 1];  // loglik of the stored-eigenvalue w = loglik + log_jac (0 without lam_adjust)
  std::vector<VectorXd> lam(B);
  std::vector<std::vector<MatrixXd>> Wt(T, std::vector<MatrixXd>(B));
  for (int b = 0; b < B; ++b) {
    const double* p = buf.data() + boff[b];
    lam[b] = Eigen::Map<const VectorXd>(p, kk[b]);
    for (int tr = 0; tr < T; ++tr) Wt[tr][b] = Eigen::Map<const VectorXd>(p + static_cast<long>(kk[b]) * (1 + tr), kk[b]);
  }
  std::vector<double>().swap(buf);
  {  // the neighbour lists of every block, from the kernel files of its rank: [b, n, n neighbours] per block
    std::vector<int> nl;
    for (int b : lb) {
      nl.push_back(b);
      nl.push_back(static_cast<int>(nbr_no[b].size()));
      nl.insert(nl.end(), nbr_no[b].begin(), nbr_no[b].end());
    }
    const int nn = static_cast<int>(nl.size());
    std::vector<int> cnt(size), dsp(size, 0);
    MPI_Allgather(&nn, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
    for (int r = 1; r < size; ++r) dsp[r] = dsp[r - 1] + cnt[r - 1];
    std::vector<int> all(dsp[size - 1] + cnt[size - 1]);
    MPI_Allgatherv(nl.data(), nn, MPI_INT, all.data(), cnt.data(), dsp.data(), MPI_INT, comm);
    for (std::size_t q = 0; q < all.size();) {
      const int b = all[q], m = all[q + 1];
      nbr_no[b].assign(all.begin() + q + 2, all.begin() + q + 2 + m);
      q += 2 + m;
    }
  }
  std::vector<std::vector<int>> nbr(B);
  {
    std::map<int, int> at;
    for (int b = 0; b < B; ++b) at[panel.blocks[b]] = b;
    for (int b = 0; b < B; ++b)
      for (int v : nbr_no[b]) {
        const auto it = at.find(v);
        if (it == at.end()) throw std::runtime_error("block " + std::to_string(v) + " of the kernels is not in the snp table");
        nbr[b].push_back(it->second);
      }
  }
  log << "read+project+kernels: " << secs(t_start) << " s; " << size << " rank(s)\n";
  // this rank's blocks to its GPU, with the model's diagonal components
  const int nb = static_cast<int>(lb.size());
  std::vector<AddBlock> myb(nb);
  for (int i = 0; i < nb; ++i) {
    myb[i] = std::move(blocks[lb[i]]);
    myb[i].w = Wt[0][lb[i]].col(0);  // the block's size k for the device (w is set again per trait)
  }
  DiagComponents diag(J, std::vector<std::vector<float>>(nb));
  for (int j = 0; j < J; ++j)
    for (int i = 0; i < nb; ++i) {
      const int b = lb[i];
      diag[j][i] = model.diag[j].d(lam[b], static_cast<int>(panel.snp[b].size()), opt);
    }
  if (root && model.block_info) {  // the per-block audit of the model's diagonal components
    std::ofstream fb(out + "_blocks.tsv");
    fb << "block\tp\tk\t" << model.block_header << "\n";
    for (int b = 0; b < B; ++b)
      fb << panel.blocks[b] << "\t" << panel.snp[b].size() << "\t" << lam[b].size() << "\t"
         << model.block_info(lam[b], static_cast<int>(panel.snp[b].size()), opt) << "\n";
  }
  const auto tg = clk::now();
  RankPass rdev(myb, lb, B, K, diag, go, comm);
  int je = -1;  // the intercept's diagonal component: the one the grid scales
  for (int j = 0; j < J; ++j) if (model.diag[j].intercept) je = j;
  if (je < 0) throw std::runtime_error(model.program + ": the model has no intercept component");
  MixPass<RankPass> dev(rdev, je, diag[je], grid, prior, B);
  double e_mean = 0;
  for (std::size_t k = 0; k < grid.size(); ++k) e_mean += prior[k] * grid[k];
  log << "block mixture of the intercept: scales";
  for (double s : grid) log << " " << s;
  log << "; prior weights (fixed)";
  for (double p : prior) log << " " << p;
  log << "; prior mean " << e_mean << "\n";
  const double ltot = std::accumulate(load.begin(), load.end(), 0.0);
  for (int r = 0; r < size; ++r) {
    if (r == rank)
      std::cerr << "rank " << rank << " (GPU " << go.device << "): " << nb << " of " << B << " blocks, cost share "
                << load[rank] / ltot << "; device: " << dev.n_resident() << " resident, kernels " << dev.kernel_gb()
                << " GB, workspace " << dev.workspace_gb() << " GB, " << go.n_streams << " streams; upload " << secs(tg)
                << " s; " << mem_now() << "\n";
    MPI_Barrier(comm);
  }
  const int np = K + 1 + J;
  for (int tr = 0; tr < T; ++tr) {
    const std::string outp = T == 1 ? out : out + "_" + stem(sumstats[tr]);
    const double n = ss[tr].n_median;
    const std::vector<MatrixXd>& W = Wt[tr];
    for (int b = 0; b < B; ++b) blocks[b].w = W[b].col(0);
    for (int i = 0; i < nb; ++i) myb[i].w = W[lb[i]].col(0);
    dev.set_w(myb);
    log << "== trait " << sumstats[tr] << "\n";
    const auto t0 = clk::now();
    StartInput si{blocks, lam, W, m_tot, n, K, threads, ao.maxit, opt, trF0, start_h2, e_mean};
    ModelStart st = model.start(si);
    MPI_Bcast(st.theta0.data(), static_cast<int>(st.theta0.size()), MPI_DOUBLE, 0, comm);  // the same start everywhere
    log << st.note << " (" << secs(t0) << " s)\n";
    // the parameter table: baseline, the K annotations (MCP), then the model's diagonal parameters
    std::vector<ParamSpec> spec(np);
    spec[0].name = "baseline"; spec[0].role = ParamSpec::BASELINE;
    for (int c = 0; c < K; ++c) { spec[1 + c].name = annot_cols[c]; spec[1 + c].role = ParamSpec::ANNOT; spec[1 + c].penalised = true; }
    for (int j = 0; j < J; ++j) spec[K + 1 + j] = st.diag_spec[j];
    int ie = -1;  // the intercept
    for (int j = 0; j < J; ++j) if (model.diag[j].intercept) ie = K + 1 + j;
    const auto t1 = clk::now();
    McpFit fit;
    try {
      fit = fit_mcp_gpu(blocks, nbr, spec, st.theta0, st.pre, ao, dev);
    } catch (const std::exception& ex) {
      throw std::runtime_error(sumstats[tr] + ": " + ex.what());
    }
    int nsel = 0;
    for (char c : fit.selected) nsel += c;
    log << "after fit: " << mem_now() << "\n";
    log << "MCP fit: " << secs(t1) << " s (" << fit.pre_steps << " start steps, " << fit.iters << " steps, " << fit.passes
              << " passes over the data), " << nsel << " of " << K << " annotations selected; lambda " << fit.lambda << ", gamma "
              << fit.gamma << ", c_min " << fit.c_min << ", threshold " << ao.threshold << ", standard error conditional"
              << "; conditional BH cutoff " << fit.lambda_c << " after " << fit.cbh_rounds << " refits (passes per fit:";
    for (int r : fit.round_passes) log << " " << r;
    log << "; " << fit.pass_secs << " s in the passes); log-likelihood " << fit.ll;
    for (int j = 0; j < J; ++j) log << "; " << spec[K + 1 + j].name << " " << fit.theta[K + 1 + j];
    log << "\n";
    // derived: h2, intercept, h2_baseline, h2_1..h2_K, then every diagonal parameter (linear in theta)
    auto derive = [&](const VectorXd& th) {
      VectorXd d(K + 3 + J);
      d[2] = th[0] * m_tot / n;
      double h2 = d[2];
      for (int c = 0; c < K; ++c) { d[3 + c] = th[1 + c] * sumA[c] / n; h2 += d[3 + c]; }
      d[0] = h2;
      d[1] = ie >= 0 ? th[ie] : 1.0;
      for (int j = 0; j < J; ++j) d[K + 3 + j] = th[K + 1 + j];
      return d;
    };
    const VectorXd hat = derive(fit.theta);
    VectorXd sums(K + 1);
    sums[0] = m_tot;
    sums.tail(K) = sumA;
    const VectorXd th_alloc = allocate_baseline(fit.theta, fit.score, fit.info, sums, spec);
    const VectorXd hat_alloc = derive(th_alloc);
    log << "baseline allocation: baseline h2 " << hat[2] << " -> " << hat_alloc[2] << " ("
              << 100.0 * (1 - hat_alloc[2] / hat[2]) << "% moved to the annotations; total h2 held)\n";
    MatrixXd D(K + 3 + J, np);
    for (int i = 0; i < np; ++i) D.col(i) = derive(VectorXd::Unit(np, i));
    const VectorXd se = (D * fit.cov * D.transpose()).diagonal().cwiseMax(0.0).cwiseSqrt();
    auto se_or_na = [&](int param, int drow) {
      std::ostringstream o;
      if (param < 0 || spec[param].fixed) o << "NA"; else o << se[drow];
      return o.str();
    };
    if (root) {
    std::ofstream sum(outp + "_summary.tsv");
    sum << "h2\th2_se\tintercept\tintercept_se\tloglik\tobjective\titers\tpasses\tn_selected\tlambda\tgamma\tc_min\tthreshold\tlambda_cond\tcbh_rounds";
    for (int j = 0; j < J; ++j) if (K + 1 + j != ie) sum << "\t" << spec[K + 1 + j].name << "\t" << spec[K + 1 + j].name << "_se";
    std::vector<Derived> dv;
    if (model.derived) dv = model.derived(fit.theta, fit.cov, K);
    for (const Derived& x : dv) sum << "\t" << x.name << "\t" << x.name << "_se";
    sum << "\tloglik_w";
    sum << std::setprecision(12);
    sum << "\n" << hat[0] << "\t" << se[0] << "\t" << hat[1] << "\t" << se_or_na(ie, 1) << "\t" << fit.ll << "\t" << fit.obj
        << "\t" << fit.iters << "\t" << fit.passes << "\t" << nsel << "\t" << fit.lambda << "\t" << fit.gamma << "\t"
        << fit.c_min << "\t" << ao.threshold << "\t" << fit.lambda_c << "\t" << fit.cbh_rounds;
    for (int j = 0; j < J; ++j)
      if (K + 1 + j != ie) sum << "\t" << hat[K + 3 + j] << "\t" << se_or_na(K + 1 + j, K + 3 + j);
    for (const Derived& x : dv) sum << "\t" << x.value << "\t" << x.se;
    sum << "\t" << fit.ll + log_jac << "\n";
    std::ofstream co(outp + "_components.tsv");
    co << "component\tsigma2\tv\th2\th2_se\tselected\tscale_conditional\tscale_marginal\tsigma2_alloc\th2_alloc\tz0\tzc\n";
    co << "baseline\t" << fit.theta[0] / n << "\t" << fit.theta[0] << "\t" << hat[2] << "\t" << se[2] << "\tNA"
       << "\tNA\tNA\t" << th_alloc[0] / n << "\t" << hat_alloc[2] << "\tNA\tNA\n";
    for (int c = 0; c < K; ++c) {
      co << annot_cols[c] << "\t" << fit.theta[1 + c] / n << "\t" << fit.theta[1 + c] << "\t" << hat[3 + c] << "\t";
      if (fit.selected[c]) co << se[3 + c]; else co << "NA";
      co << "\t" << int(fit.selected[c]) << "\t" << fit.se_cond[c] << "\t" << fit.se_marg[c] << "\t"
         << th_alloc[1 + c] / n << "\t" << hat_alloc[3 + c] << "\t" << fit.z0[c] << "\t";
      if (fit.zc.size() == K) co << fit.zc[c]; else co << "NA";
      co << "\n";
    }
    }
    {  // posterior class probabilities of every block at the fit (one more mixture pass)
      std::vector<detail::AddTerms> bt;
      dev.pass(fit.theta, nullptr, bt);
      const int C = dev.n_classes();
      std::vector<double> mpost(C, 0.0);
      std::vector<int> nmap(C, 0);
      double emean = 0;
      for (int b = 0; b < B; ++b) {
        int best = 0;
        for (int k = 0; k < C; ++k) {
          mpost[k] += dev.post(b, k) / B;
          emean += dev.post(b, k) * grid[k] / B;
          if (dev.post(b, k) > dev.post(b, best)) best = k;
        }
        ++nmap[best];
      }
      log << "block classes at the fit: mean posterior weight";
      for (double p : mpost) log << " " << p;
      log << "; blocks by largest posterior";
      for (int c : nmap) log << " " << c;
      log << "; mean posterior intercept " << emean << "\n";
      if (root) {
        std::ofstream fm(outp + "_mix.tsv");
        fm << "scale\tprior\tmean_posterior\tn_blocks_map\n" << std::setprecision(10);
        for (int k = 0; k < C; ++k) fm << grid[k] << "\t" << prior[k] << "\t" << mpost[k] << "\t" << nmap[k] << "\n";
        std::ofstream fb(outp + "_block_post.tsv");
        fb << "block\tp\tk\tll";
        for (int k = 0; k < C; ++k) fb << "\tll_s" << grid[k];
        for (int k = 0; k < C; ++k) fb << "\tpost_s" << grid[k];
        fb << "\te_post_mean\n" << std::setprecision(10);
        for (int b = 0; b < B; ++b) {
          double eb = 0;
          for (int k = 0; k < C; ++k) eb += dev.post(b, k) * grid[k];
          fb << panel.blocks[b] << "\t" << panel.snp[b].size() << "\t" << lam[b].size() << "\t" << bt[b].ll;
          for (int k = 0; k < C; ++k) fb << "\t" << dev.ll_class(b, k);
          for (int k = 0; k < C; ++k) fb << "\t" << dev.post(b, k);
          fb << "\t" << eb << "\n";
        }
      }
    }
    log << "trait done: " << secs(t0) << " s; outputs " << outp << "_summary.tsv, _components.tsv, _mix.tsv, _block_post.tsv\n";
  }
  log << "total: " << secs(t_start) << " s\n";
  return 0;
} catch (const std::exception& e) {
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  std::cerr << model.program << " error (rank " << rank << "): " << e.what() << "\n";
  return 1;
}

// the entry: MPI around the ranks' run (one rank: srun -n 1 or the program alone)
inline int run_single_mcp_mix(int argc, char** argv, const SingleMcpModel& model) {
  MPI_Init(&argc, &argv);
  const int rc = run_single_mcp_mix_ranks(argc, argv, model, MPI_COMM_WORLD);
  if (rc != 0) MPI_Abort(MPI_COMM_WORLD, rc);
  MPI_Finalize();
  return 0;
}

}  // namespace gcorreml
#endif
