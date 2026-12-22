#ifndef SCS_LDSC_MOMENTS_H
#define SCS_LDSC_MOMENTS_H
// [[Rcpp::depends(RcppEigen)]]
#include "sldsc_profile.h"
#include "eigen_bin.h"
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace scs {
// Read-only view of an R column without copying a 6M-row panel.
struct Col {
  const double* r=nullptr;
  const int* i=nullptr;
  Col(SEXP x,int n) {
    ensure(Rf_xlength(x)==n,"Input column lengths differ.");
    if(TYPEOF(x)==REALSXP && !Rf_inherits(x,"integer64")) r=REAL(x);
    else if(TYPEOF(x)==INTSXP && !Rf_isFactor(x)) i=INTEGER(x);
    else if(TYPEOF(x)==LGLSXP) i=LOGICAL(x);
    else Rcpp::stop("Expected ordinary numeric, logical or integer LD and annotation columns.");
  }
  double get(int j) const { return r?r[j]:(i[j]==NA_INTEGER?NA_REAL:double(i[j])); }
};

// Reference-panel summaries of the annotations: block sizes, means, variances,
// the p x p cross product and the per-annotation totals. M = m is the scale of
// the reparameterisation tau~ = M tau.
struct Panel {
  int m,p,B;
  M ata;
  V refn,mean,var,total;
  std::vector<int> binary;
  explicit Panel(const Rcpp::List& cache) :
    m(cache["m"]),p(cache["p"]),B(cache["B"]),ata(Rcpp::as<M>(cache["ata"])),
    refn(Rcpp::as<V>(cache["refn"])),mean(Rcpp::as<V>(cache["mean"])),var(Rcpp::as<V>(cache["var"])),
    total(Rcpp::as<V>(cache["total"])),binary(Rcpp::as<std::vector<int>>(cache["binary"])) {
    ensure(B>1 && p>0 && m>=B && ata.rows()==p && ata.cols()==p && refn.size()==B &&
           mean.size()==p && total.size()==p && var.size()==p && int(binary.size())==p &&
           (var.array()>0).all() && refn.sum()==m && ata.allFinite(),"Inconsistent LD reference cache.");
  }
  Panel(const Rcpp::List& A,const std::vector<int>& rb,int nb,int chunk):
    m(rb.size()),p(A.size()),B(nb),ata(M::Zero(p,p)),refn(V::Zero(B)),total(V::Zero(p)),binary(p,1) {
    std::vector<Col> cols;
    for(int j=0;j<p;j++) cols.emplace_back(A[j],m);
    M buf(std::min(chunk,m),p);
    for(int from=0;from<m;from+=buf.rows()) {
      Rcpp::checkUserInterrupt();
      int count=std::min<int>(buf.rows(),m-from);
      for(int j=0;j<p;j++)
        for(int t=0;t<count;t++) {
          int row=from+t,g=rb[row];
          ensure(g>=0 && g<B,"Invalid LD block mapping.");
          if(!j) ++refn[g];
          double val=cols[j].get(row);
          ensure(std::isfinite(val),"Nonfinite reference annotation.");
          if(val!=0 && val!=1) binary[j]=0;
          buf(t,j)=val; total[j]+=val;
        }
      ata.noalias()+=buf.topRows(count).transpose()*buf.topRows(count);
    }
    ensure(refn.minCoeff()>0,"Empty LD reference block.");
    mean=total/m;
    var=ata.diagonal()/m-mean.cwiseProduct(mean);
    ensure((var.array()>0).all(),"Constant annotation. Remove duplicate baselines or empty columns.");
  }
};

// The regression data, built once and shared by the initial S-LDSC, the choice of
// signals and the block Gram matrices. Rows of block b are [start[b], start[b+1]);
// x[b] holds their scaled LD scores [L2/M, L_1/M .. L_p/M].
struct Rows {
  std::vector<double> z,N;
  std::vector<int> ref;        // 0-based reference row of each regression row
  std::vector<int> start;
  std::vector<M> x;
  int n=0;
  Rows(const Rcpp::NumericVector& zz,const Rcpp::NumericVector& NN,const Rcpp::IntegerVector& index,
       const std::vector<int>& rb,int B,const std::vector<Col>& L,int threads) :
    z(zz.begin(),zz.end()),N(NN.begin(),NN.end()),ref(zz.size()),start(B+1,0),x(B),n(zz.size()) {
    int last=-1;
    for(int j=0;j<n;j++) {
      ensure(index[j]>=1 && index[j]<=int(rb.size()) && std::isfinite(z[j]) && std::isfinite(N[j]) && N[j]>0,"Invalid regression row.");
      ref[j]=index[j]-1;
      int b=rb[ref[j]];
      ensure(b>=last,"GWAS rows need to be grouped in increasing block order.");
      if(b>last) { for(int t=last+1;t<=b;t++) start[t]=j; last=b; }
    }
    for(int t=last+1;t<=B;t++) start[t]=n;
    const double Mref=rb.size();
    bool ok=true;
#pragma omp parallel for schedule(dynamic,8) num_threads(threads) reduction(&&:ok)
    for(int b=0;b<B;b++) {
      const int from=start[b],nr=start[b+1]-from;
      x[b].resize(nr,L.size());
      for(size_t c=0;c<L.size();c++) for(int t=0;t<nr;t++) x[b](t,c)=L[c].get(ref[from+t])/Mref;
      ok=ok && x[b].allFinite() && (nr==0 || x[b].col(0).minCoeff()>=0);
    }
    ensure(ok,"Invalid LD score in regression sample.");
  }
  int count(int b) const { return start[b+1]-start[b]; }
};

// S-LDSC weight of one row, 1 / ( max(1,L2) * (1/N + h L2/M)^2 ), as sqrt; x = L2/M.
inline double sqrt_weight(double x,double N,double h,int Mref) {
  return 1/(std::sqrt(std::max(1.,x*Mref))*(1/N+h*x));
}

// Weighted Gram of block b with columns [1/N, L2/M, L_1/M .. L_p/M, (d), z2/N].
// d is optional (nullptr: a zero column).
inline M block_gram(const Rows& rows,int b,int Mref,double h,const V& z2,const double* d,double* logw=nullptr) {
  const int from=rows.start[b],nr=rows.count(b),q=rows.x[b].cols();
  M data(nr,q+3);
  V sw(nr);
  for(int t=0;t<nr;t++) {
    const double N=rows.N[from+t];
    sw[t]=sqrt_weight(rows.x[b](t,0),N,h,Mref);
    data(t,0)=1/N; data(t,q+1)=d?d[t]:0.0; data(t,q+2)=z2[t]/N;
    if(logw) *logw+=2*std::log(sw[t]);
  }
  data.middleCols(1,q)=rows.x[b];
  data.array().colwise()*=sw.array();
  M g=M::Zero(q+3,q+3);
  g.selfadjointView<Eigen::Lower>().rankUpdate(data.transpose());
  g.triangularView<Eigen::StrictlyUpper>()=g.transpose();
  return g;
}

inline int pack_size(int w) { return w*(w+1)/2; }
inline void pack_upper(const M& g,double* out) {
  int t=0;
  for(int col=0;col<g.cols();++col) for(int row=0;row<=col;++row) out[t++]=g(row,col);
}
inline M unpack_upper(const double* in,int w) {
  M g(w,w); int t=0;
  for(int col=0;col<w;++col) for(int row=0;row<=col;++row) { g(row,col)=g(col,row)=in[t++]; }
  return g;
}
} // namespace scs
#endif
