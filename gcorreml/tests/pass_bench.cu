// Timing of the device pass (src/gpu/add_terms_gpu.cuh) on a whole panel: the blocks are read as gcorreml_single_mcp_gpu
// reads them; at a fixed theta (--theta v_0,v_1..v_K,e), with the annotations at 0 inactive (a selection pass) and with
// every annotation active, 3 passes per setting: profile on with 1 stream; profile off with 1, 2, 4, 8, 16 streams
// (--streams-list). Prints seconds per pass, the device line per setting and wall-clock marks for the nvidia-smi log.
// usage: pass_bench --eigen DIR --snps snp_table.tsv --sumstats trait.tsv --kernels XK_DIR --annot-cols c1,...
//        --theta v0,v1,..,vK,e [--thresh 0.995] [--threads 4] [--gpu-mem-gb 24] [--passes 3] [--streams-list 1,2,4,8,16] [--f16-exp 14]
#include <chrono>
#include <ctime>
#include <iostream>
#include <map>
#include <sstream>
#include "../src/omp_err.hpp"
#include "../src/eigen_bin.hpp"
#include "../src/io.hpp"
#include "../src/xkern.hpp"
#include "../src/gpu/add_terms_gpu.cuh"

using namespace gcorreml;

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string f; std::getline(ss, f, ',');) out.push_back(f);
  return out;
}
static std::string now_str() {
  std::time_t t = std::time(nullptr);
  char b[32];
  std::strftime(b, sizeof b, "%Y/%m/%d %H:%M:%S", std::localtime(&t));
  return b;
}

int main(int argc, char** argv) try {
  using clk = std::chrono::steady_clock;
  std::map<std::string, std::string> o;
  for (int i = 1; i + 1 < argc; i += 2) o[argv[i]] = argv[i + 1];
  for (const char* k : {"--eigen", "--snps", "--sumstats", "--kernels", "--annot-cols", "--theta"})
    if (!o.count(k)) throw std::runtime_error(std::string("missing ") + k);
  const double thresh = o.count("--thresh") ? std::stod(o["--thresh"]) : 0.995;
  const int threads = o.count("--threads") ? std::stoi(o["--threads"]) : 4;
  const int npass = o.count("--passes") ? std::stoi(o["--passes"]) : 3;
  const double mem = o.count("--gpu-mem-gb") ? std::stod(o["--gpu-mem-gb"]) : 24;
  const int f16e = o.count("--f16-exp") ? std::stoi(o["--f16-exp"]) : 14;
  std::vector<int> slist;
  for (const auto& s : split(o.count("--streams-list") ? o["--streams-list"] : "1,2,4,8,16")) slist.push_back(std::stoi(s));
  const std::vector<std::string> cols = split(o["--annot-cols"]);
  const int K = static_cast<int>(cols.size()), np = K + 2;
  const std::vector<std::string> ts = split(o["--theta"]);
  if (static_cast<int>(ts.size()) != np) throw std::runtime_error("--theta needs K + 2 values");
  VectorXd th(np);
  for (int i = 0; i < np; ++i) th[i] = std::stod(ts[i]);
  std::vector<char> act(K);
  for (int c = 0; c < K; ++c) act[c] = th[1 + c] > 0;

  const auto t0 = clk::now();
  Panel panel = read_panel(o["--snps"], cols);
  Sumstats ss = read_sumstats(o["--sumstats"], panel);
  const int B = static_cast<int>(panel.blocks.size());
  std::vector<AddBlock> blocks(B);
  OmpErr oe;
#pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (int b = 0; b < B; ++b) oe.run([&] {
    EigenBlock16 eb = read_eigen_block16(o["--eigen"] + "/block" + std::to_string(panel.blocks[b]) + ".eigen.bin", thresh);
    MatrixXd z(eb.m, 1);
    for (int i = 0; i < eb.m; ++i) z(i, 0) = ss.z[b][i];
    blocks[b].w = project16(eb, z).col(0);
    read_xkern(o["--kernels"] + "/block" + std::to_string(panel.blocks[b]) + ".xk.bin", panel.blocks[b], eb.k, K, thresh, blocks[b]);
    make_packr(blocks[b]);
  });
  oe.rethrow();
  std::cout << "read+project+kernels: " << std::chrono::duration<double>(clk::now() - t0).count() << " s; " << B << " blocks\n";
  int nact = 0;
  for (char c : act) nact += c;
  struct Setting { int streams; bool profile; };
  std::vector<Setting> set = {{1, true}};
  for (int s : slist) set.push_back({s, false});
  for (const Setting& st : set) {
    GpuPassOpts go;
    go.n_streams = st.streams;
    go.profile = st.profile;
    go.gpu_mem_gb = mem;
    go.f16_exp = f16e;
    const auto tu = clk::now();
    DiagComponents d1(1);  // the identity (intercept e)
    for (int b = 0; b < B; ++b) d1[0].push_back(std::vector<float>(blocks[b].w.size(), 1.0f));
    AddTermsGpu dev(blocks, K, d1, go);
    std::cout << "== streams " << st.streams << (st.profile ? ", profile on" : ", profile off") << ": device " << dev.n_resident()
              << " of " << B << " blocks resident, kernels " << dev.kernel_gb() << " GB, workspace " << dev.workspace_gb()
              << " GB; upload " << std::chrono::duration<double>(clk::now() - tu).count() << " s\n";
    for (int a = 0; a < 2; ++a) {
      std::vector<char> act_p(np, 1);
      for (int c = 0; c < K; ++c) act_p[1 + c] = act[c];
      const std::vector<char>* ap = a == 0 ? &act_p : nullptr;
      std::vector<detail::AddTerms> out;
      std::cout << "smi mark start " << now_str() << " streams " << st.streams << " " << (a == 0 ? "selected" : "all") << "\n" << std::flush;
      double sec = 0, ll = 0;
      for (int p = 0; p < npass; ++p) {
        const auto tp = clk::now();
        dev.pass(th, ap, out);
        sec += std::chrono::duration<double>(clk::now() - tp).count();
        ll = 0;
        for (const auto& r : out) ll += r.ll;
      }
      std::cout << "smi mark end " << now_str() << "\n";
      std::cout << "streams " << st.streams << (st.profile ? " (profile)" : "") << ", "
                << (a == 0 ? std::to_string(nact) + " annotations active" : std::string("all annotations active"))
                << ": " << sec / npass << " s per pass (" << npass << " passes), log-likelihood " << ll << "\n" << std::flush;
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "pass_bench error: " << e.what() << "\n";
  return 2;
}
