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

// Regression rows, copied out of R objects so that OpenMP threads never touch R.
struct Rows {
  std::vector<double> z,zraw,zsign,N; // |Z| capped for the response, raw |Z| for lead selection, and N
  std::vector<int> ref;        // 0-based reference row of each regression row
  std::vector<int> start;      // B+1 offsets: rows of block b are [start[b], start[b+1])
  int n=0,truncated=0;
  Rows(const Rcpp::NumericVector& zz,const Rcpp::NumericVector& NN,const Rcpp::IntegerVector& index,
       const std::vector<int>& rb,int B,double zmax) : z(zz.size()),zraw(zz.size()),zsign(zz.size()),N(zz.size()),ref(zz.size()),start(B+1,0),n(zz.size()) {
    int last=-1;
    for(int j=0;j<n;j++) {
      ensure(index[j]>=1 && index[j]<=int(rb.size()) && std::isfinite(zz[j]) && std::isfinite(NN[j]) && NN[j]>0,"Invalid regression row.");
      ref[j]=index[j]-1;
      int b=rb[ref[j]];
      ensure(b>=last,"GWAS rows need to be grouped in increasing block order.");
      if(b>last) { for(int t=last+1;t<=b;t++) start[t]=j; last=b; }
      double a=std::abs(zz[j]);
      zraw[j]=a; zsign[j]=zz[j];
      if(a>zmax) { a=zmax; truncated++; }
      z[j]=a; N[j]=NN[j];
    }
    for(int t=last+1;t<=B;t++) start[t]=n;
  }
  int count(int b) const { return start[b+1]-start[b]; }
};

// S-LDSC weight of one row: 1 / ( max(1,L2) * (a_w/N + h L2/M)^2 ), as sqrt.
inline double sqrt_weight(double l,double N,double h,int Mref,const Control& ctl) {
  ensure(std::isfinite(l) && l>=0,"Invalid L2 in regression sample.");
  double den=ctl.weight_a/N+h*l/Mref;
  double sw=1/(std::sqrt(std::max(1.,l))*den);
  ensure(sw>0 && std::isfinite(sw),"Invalid S-LDSC weight.");
  return sw;
}

// Fill the weighted design rows of block b: columns [1/N, L2/M, L_1/M .. L_p/M, (d), y].
// d is optional (nullptr: no local column); Z^2 enters the response capped at cap. Returns the block's full Gram.
inline M block_gram(const Rows& rows,int b,const std::vector<Col>& L,int Mref,double h,const Control& ctl,
                    const double* d,double* logw,
                    double cap=std::numeric_limits<double>::infinity()) {
  const int p=L.size()-1,k=p+2,width=k+2;
  const int from=rows.start[b],end=rows.start[b+1];
  M gram=M::Zero(width,width);
  M data(std::min(end-from,ctl.chunk),width);
  for(int at=from;at<end;) {
    int nr=std::min<int>(end-at,data.rows());
    for(int t=0;t<nr;t++) {
      int j=at+t,i=rows.ref[j];
      double N=rows.N[j],l=L[0].get(i),sw=sqrt_weight(l,N,h,Mref,ctl);
      data(t,0)=sw/N; data(t,1)=sw*l/Mref;
      for(int c=1;c<=p;c++) {
        double val=L[c].get(i);
        ensure(std::isfinite(val),"Nonfinite stratified LD score in regression sample.");
        data(t,c+1)=sw*val/Mref;
      }
      data(t,k)=d?sw*d[j-from]:0.0;
      data(t,k+1)=sw*std::min(rows.z[j]*rows.z[j],cap)/N;
      if(logw) *logw+=2*std::log(sw);
    }
    gram.noalias()+=data.topRows(nr).transpose()*data.topRows(nr);
    at+=nr;
  }
  return gram;
}

// Unpenalised WLS pilot of total h2 to set the working weights, as in S-LDSC.
inline V pilot(const Panel& ref,const Rows& rows,const std::vector<Col>& L,double h2_init,int n_reweight,const Control& ctl) {
  int p=ref.p,k=p+2;
  double h=h2_init;
  V weights(n_reweight+1); weights[0]=h;
  V tot(k); tot<<0.,1.,ref.mean;
  for(int step=0;step<n_reweight;step++) {
    M all=M::Zero(k+2,k+2);
    for(int b=0;b<ref.B;b++) if(rows.count(b)) {
      Rcpp::checkUserInterrupt();
      all+=block_gram(rows,b,L,ref.m,h,ctl,nullptr,nullptr);
    }
    V beta=invpd(all.topLeftCorner(k,k),ctl.rank)*all.col(k+1).head(k);
    double next=tot.dot(beta);
    ensure(std::isfinite(next),"Nonfinite weight pilot.");
    h=std::max(0.,next);
    weights[step+1]=h;
  }
  return weights;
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
