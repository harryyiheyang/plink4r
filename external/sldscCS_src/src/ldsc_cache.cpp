#include "block_signals.h"
#include "ldsc_background.h"
#include <chrono>
// [[Rcpp::interfaces(r, cpp)]]

// One pass over the data. The regression rows are built once, by LD block (Rows), and
// used three times: initial S-LDSC, choice of the signals, block Gram matrices.
// Blocks run in parallel under OpenMP (dynamic schedule, largest first), each reading
// its eigen.bin exactly once. The fit itself reads no file.
//
// Per block b (regression rows j, signals chosen by block_signals.h):
//   r_b                                 signed LD shape of the signals (m_b vector)
//   d_bj = r_bj^2                       local design column
//   Gram of the weighted rows [1/N, L2/M, X/M, d, y]
// and, for the sampling variance of the local term (SE_NOTE.md):
//   NC_b = G' G,  G = Lambda^{1/2} U' diag(r / sqrt(N)) [W x_j | W d_j]   ((k+1) x (k+1))
//   CT_b = sum_{i,j in S} c_i c_j R_ij^2,  c = W d, S = {j : d_j >= ld_floor}
namespace scs {
namespace {
struct Clock {
  std::chrono::steady_clock::time_point t0=std::chrono::steady_clock::now();
  double lap() { auto t=std::chrono::steady_clock::now(); double s=std::chrono::duration<double>(t-t0).count(); t0=t; return s; }
};
} // namespace
} // namespace scs

// [[Rcpp::export]]
Rcpp::List ldsc_prepare_cpp(Rcpp::NumericVector z,Rcpp::NumericVector N,
    Rcpp::List L,Rcpp::List A,Rcpp::IntegerVector rb_in,Rcpp::IntegerVector index,
    Rcpp::IntegerVector panel_index,Rcpp::CharacterVector files,double thresh,
    double h2_init,int n_reweight,Rcpp::List control) {
  using namespace scs;
  Control ctl(control);
  Clock clock;
  const int p=A.size(),n=z.size(),m=rb_in.size(),nb=files.size();
  std::vector<int> rb(rb_in.begin(),rb_in.end()),pidx(panel_index.begin(),panel_index.end());
  ensure(p>0 && L.size()==p+1 && N.size()==n && index.size()==n && n>p+2 && nb>1 && nb<=m && n<=m &&
         int(pidx.size())==m && h2_init>=0 && n_reweight>=0 && std::isfinite(thresh),
         "Invalid input dimensions or settings.");
  int threads=1;
#ifdef _OPENMP
  threads=ctl.threads>0?ctl.threads:omp_get_max_threads();
#endif
  Panel ref(A,rb,nb,ctl.chunk);
  for(int i=0;i<m;i++) ensure(pidx[i]>=0 && pidx[i]<ref.refn[rb[i]],"Panel Index must be zero-based within each block.");
  std::vector<Col> l,ann;
  for(int j=0;j<L.size();j++) l.emplace_back(L[j],m);
  for(int j=0;j<p;j++) ann.emplace_back(A[j],m);
  const int k=p+2,width=k+2,psz=pack_size(width),ncw=k+1,ncsz=pack_size(ncw);
  double t_panel=clock.lap();
  Rows rows(z,N,index,rb,nb,l,threads);
  double t_rows=clock.lap();
  const Background init=background(ref,rows,h2_init,n_reweight,threads,ctl);
  const double h=init.h2;
  double t_init=clock.lap();

  V nsig=V::Zero(nb); M sig_index=M::Constant(nb,ctl.max_signals,NA_REAL),sig_share=sig_index;
  M gram=M::Zero(nb,psz),nc=M::Zero(nb,ncsz),load=M::Zero(nb,p);
  std::vector<M> pg(p+1,M::Zero(nb,ncsz));
  V count=V::Zero(nb),logw=V::Zero(nb),ct=V::Zero(nb),ctmass=V::Constant(nb,NA_REAL),
    lead_expected=V::Constant(nb,NA_REAL),absz=V::Constant(nb,NA_REAL);
  std::vector<std::string> paths(nb);
  for(int b=0;b<nb;b++) paths[b]=Rcpp::as<std::string>(files[b]);
  // Largest blocks first keeps the dynamic schedule balanced.
  std::vector<int> order; for(int b=0;b<nb;b++) if(rows.count(b)) order.push_back(b);
  std::sort(order.begin(),order.end(),[&](int x,int y){ return ref.refn[x]>ref.refn[y]; });
  const int nblk=order.size();
  ensure(nblk>1,"At least two represented blocks are required.");
  std::vector<std::string> errors(nblk);
  double t_read=0,t_ld=0,t_gram=0;
  Clock wall;
#pragma omp parallel for schedule(dynamic,1) num_threads(threads) reduction(+:t_read,t_ld,t_gram)
  for(int q=0;q<nblk;q++) {
    const int b=order[q];
    try {
      Clock tk;
      const int from=rows.start[b],end=rows.start[b+1],nr=end-from;
      int best=from;
      for(int j=from;j<end;j++) {
        int ix=pidx[rows.ref[j]];
        ensure(j==from || ix>pidx[rows.ref[j-1]],"Panel Index must be distinct and increasing within each block.");
        if(std::abs(rows.z[j])>std::abs(rows.z[best])) best=j;
      }
      const auto ld=plink4r::read_eigen_block(paths[b],thresh);
      t_read+=tk.lap();
      if(ld.m!=int(ref.refn[b])) throw std::runtime_error("Reference block size disagrees with "+paths[b]);
      const int mb=ld.m,K=ld.k;
      // signed LD shape of the block's signals; column s of R is U (lambda .* U[s,:])
      std::vector<double> zb(rows.z.begin()+from,rows.z.begin()+end),Nb(rows.N.begin()+from,rows.N.begin()+end);
      std::vector<int> pos(nr); for(int j=from;j<end;j++) pos[j-from]=pidx[rows.ref[j]];
      const V ez=init.expected(rows,b);
      const auto sg=block_signals(zb,Nb,ez,pos,best-from,[&](int t)->M {
        Eigen::VectorXf a=ld.lambda.cwiseProduct(ld.U.row(t).transpose());
        return (ld.U*a).cast<double>();
      },ctl);
      const V& r=sg.r;
      std::vector<double> d(nr);
      for(int j=from;j<end;j++) { double v=r[pidx[rows.ref[j]]]; d[j-from]=v*v; }
      ensure(std::all_of(d.begin(),d.end(),[](double v){return std::isfinite(v);}) && *std::max_element(d.begin(),d.end())>0,
             "Non-finite or empty LD profile.");
      absz[b]=std::abs(rows.z[best]); lead_expected[b]=ez[best-from];
      nsig[b]=sg.at.size();
      for(size_t t=0;t<sg.at.size();t++) {
        sig_index(b,t)=pos[sg.at[t]]; sig_share(b,t)=sg.share[t];
        for(int c=0;c<p;c++) load(b,c)+=sg.share[t]*ann[c].get(rows.ref[from+sg.at[t]]);
      }
      // Non-central SE statistic: columns W x_j and W d_j, each times r_j / sqrt(N_j),
      // placed at the panel position of the row, then G = Lambda^{1/2} U' V.
      const M& x=rows.x[b];
      M Vm=M::Zero(mb,ncw);
      std::vector<int> sel; std::vector<double> csel;
      double cmass=0,cmass_kept=0;
      for(int j=from;j<end;j++) {
        int pi=pidx[rows.ref[j]];
        double Nj=rows.N[j],sw=sqrt_weight(x(j-from,0),Nj,h,ref.m),w=sw*sw,f=w*r[pi]/std::sqrt(Nj);
        Vm(pi,0)=f/Nj; Vm.block(pi,1,1,p+1)=f*x.row(j-from);
        Vm(pi,k)=f*d[j-from];
        double cj=w*d[j-from]/Nj;
        cmass+=cj;
        if(d[j-from]>=ctl.ld_floor) { sel.push_back(pi); csel.push_back(cj); cmass_kept+=cj; }
      }
      Eigen::MatrixXf T=ld.U.transpose()*Vm.cast<float>();        // K x (k+1)
      M G=T.cast<double>();
      G.array().colwise()*=ld.lambda.cast<double>().array().sqrt();
      M ncb=G.transpose()*G;
      V ncp(ncsz); pack_upper(ncb,ncp.data()); nc.row(b)=ncp.transpose();
      // Polygenic part of Cov(Z): sqrt(N_i N_j) (R D R)_ij with D = diag(v_j), v_j = (tau0~ + A_j' tau~)/M.
      // rho = R diag(sqrt N) V is stored through the (p+1) matrices rho' diag(1 or A_c) rho.
      M rho=(ld.U*(ld.lambda.asDiagonal()*T)).cast<double>();      // m x (k+1), R V
      for(int j=from;j<end;j++) { int pi=pidx[rows.ref[j]]; rho.row(pi)*=std::sqrt(rows.N[j]); }
      for(int c=0;c<=p;c++) {
        M pgm=M::Zero(ncw,ncw);
        for(int j=from;j<end;j++) {
          int i=rows.ref[j],pi=pidx[i];
          double av=c?ann[c-1].get(i):1.0;
          if(av!=0) pgm.noalias()+=av*rho.row(pi).transpose()*rho.row(pi);
        }
        V pgp(ncsz); pack_upper(pgm,pgp.data()); pg[c].row(b)=pgp.transpose();
      }
      // Central SE statistic on the SNPs that carry the local column.
      const int ns=sel.size();
      if(ns) {
        Eigen::MatrixXf Us(ns,K);
        for(int t=0;t<ns;t++) Us.row(t)=ld.U.row(sel[t]);
        M Rss=(Us*ld.lambda.asDiagonal()*Us.transpose()).cast<double>();
        Eigen::Map<V> cv(csel.data(),ns);
        ct[b]=cv.dot(Rss.array().square().matrix()*cv);
      }
      ctmass[b]=cmass>0?cmass_kept/cmass:NA_REAL;
      t_ld+=tk.lap();
      double lw=0;
      const auto zz=Eigen::Map<const V>(rows.z.data()+from,nr).array();
      M gb=block_gram(rows,b,ref.m,h,zz.square().matrix(),d.data(),&lw);
      V gp(psz); pack_upper(gb,gp.data()); gram.row(b)=gp.transpose();
      logw[b]=lw; count[b]=nr;
      t_gram+=tk.lap();
    } catch(const std::exception& ex) { errors[q]=ex.what(); }
  }
  double t_wall=wall.lap();
  for(const std::string& e:errors) if(!e.empty()) throw std::runtime_error(e);
  Rcpp::List timing=Rcpp::List::create(Rcpp::Named("panel")=t_panel,Rcpp::Named("rows")=t_rows,Rcpp::Named("initial_fit")=t_init,
    Rcpp::Named("blocks_wall")=t_wall,Rcpp::Named("eigen_read_cpu")=t_read,Rcpp::Named("ld_cpu")=t_ld,
    Rcpp::Named("gram_cpu")=t_gram,Rcpp::Named("threads")=threads);
  Rcpp::List out;
  out["m"]=m; out["p"]=p;out["B"]=nb;out["ata"]=ref.ata;out["refn"]=ref.refn;
  out["mean"]=ref.mean;out["var"]=ref.var;out["total"]=ref.total;out["binary"]=ref.binary;
  out["gram"]=gram;out["n"]=count;out["logw"]=logw.sum();out["init_h2"]=init.path;out["init_beta"]=init.beta;
  out["absZ"]=absz;out["load"]=load;out["lead_expected"]=lead_expected;out["n_signals"]=nsig;out["signal_index"]=sig_index;out["signal_share"]=sig_share;out["nc"]=nc;out["ct"]=ct;out["ct_mass"]=ctmass;
  Rcpp::List pgl(p+1); for(int c=0;c<=p;c++) pgl[c]=pg[c];
  out["pg"]=pgl;
  out["timing"]=timing;
  return out;
}
