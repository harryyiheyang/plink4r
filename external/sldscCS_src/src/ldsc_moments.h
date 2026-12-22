#ifndef SCS_LDSC_MOMENTS_H
#define SCS_LDSC_MOMENTS_H
// [[Rcpp::depends(RcppEigen)]]
#include "sldsc_profile.h"
#include "eigen_bin.h"

namespace scs {
// Capture table columns without converting a whole reference panel to matrices.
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
struct Panel {
  int m,p,B;
  M q,ata;
  V refn,mean,var,total;
  std::vector<int> binary;
  explicit Panel(const Rcpp::List& cache) :
    m(cache["m"]),p(cache["p"]),B(cache["B"]),q(Rcpp::as<M>(cache["Q"])),
    ata(Rcpp::as<M>(cache["ata"])),refn(Rcpp::as<V>(cache["refn"])),
    mean(Rcpp::as<V>(cache["mean"])),var(Rcpp::as<V>(cache["var"])),
    total(Rcpp::as<V>(cache["total"])),binary(Rcpp::as<std::vector<int>>(cache["binary"])) {
    ensure(B>1 && p>0 && m>=B && q.rows()==B && q.cols()==p && ata.rows()==p && ata.cols()==p &&
           refn.size()==B && mean.size()==p && total.size()==p && var.size()==p && int(binary.size())==p &&
           (var.array()>0).all() && refn.sum()==m && q.allFinite() && ata.allFinite(),
           "Inconsistent LD reference cache.");
  }
  Panel(const Rcpp::List& A,const Rcpp::IntegerVector& rb,int nb,const Control& ctl):
    m(rb.size()),p(A.size()),B(nb),q(M::Zero(B,p)),ata(M::Zero(p,p)),refn(V::Zero(B)),
    binary(p,1) {
    std::vector<Col> cols;
    for(int j=0;j<p;j++) cols.emplace_back(A[j],m);
    M buf(std::min(ctl.chunk,m),p);
    for(int from=0;from<m;from+=buf.rows()) {
      Rcpp::checkUserInterrupt();
      int count=std::min<int>(buf.rows(),m-from);
      for(int j=0;j<p;j++) {
        for(int t=0;t<count;t++) {
          int row=from+t,g=rb[row];
          ensure(g>=0 && g<B,"Invalid LD block mapping.");
          if(!j) ++refn[g];
          double val=cols[j].get(row);
          ensure(std::isfinite(val),"Nonfinite reference annotation.");
          if(val!=0 && val!=1) binary[j]=0;
          buf(t,j)=val; q(g,j)+=val;
        }
      }
      ata.noalias()+=buf.topRows(count).transpose()*buf.topRows(count);
    }
    ensure(refn.minCoeff()>0,"Empty LD reference block.");
    total=q.colwise().sum().transpose();
    mean=total/m;
    var=ata.diagonal()/m-mean.cwiseProduct(mean);
    ensure((var.array()>0).all(),"Constant annotation. Remove duplicate baselines or empty columns.");
    for(int g=0;g<B;g++) q.row(g)=q.row(g)/refn[g]-mean.transpose();
  }
};

// Cache the symmetric cross-products of [1/N, L2, X, y, d] before
// expanding Q. This also allows complete deletion refits without the panel.
struct BlockCache {
  M packed,load;
  V lead,absz;
  Rcpp::IntegerVector panel_index;
  Rcpp::CharacterVector files;
  double thresh;
  BlockCache(int B,int p,Rcpp::IntegerVector ix,Rcpp::CharacterVector paths,double cut):
    packed(M::Zero(B,(p+4)*(p+5)/2)),load(M::Zero(B,p)),lead(V::Constant(B,NA_REAL)),
    absz(V::Constant(B,NA_REAL)),panel_index(ix),files(paths),thresh(cut) {}
  V profile(const Panel& ref,int b,int start,int end,const Rcpp::IntegerVector& index,
            const Rcpp::NumericVector& z,const std::vector<Col>& ann) {
    int best=start;
    for(int i=start;i<end;i++){
      int ix=panel_index[index[i]-1];
      ensure(ix>=0 && ix<ref.refn[b] && (i==start || ix>panel_index[index[i-1]-1]),
             "Panel Index must be distinct and zero-based within each block.");
      if(std::abs(z[i])>std::abs(z[best])) best=i;
    }
    int row=index[best]-1, k=panel_index[row];
    lead[b]=k;absz[b]=std::abs(z[best]);
    for(int j=0;j<ref.p;++j)load(b,j)=ann[j].get(row);
    std::string file=Rcpp::as<std::string>(files[b]);
    const auto ld=plink4r::read_eigen_block(file,thresh);
    if(ld.m!=ref.refn[b]) throw std::runtime_error("Reference block size disagrees with "+file);
    V a=ld.lambda.cast<double>().cwiseProduct(ld.U.row(k).transpose().cast<double>());
    V r=ld.U.cast<double>()*a;
    V d(end-start);
    for(int i=start;i<end;++i) {double v=r[panel_index[index[i]-1]];d[i-start]=v*v;}
    ensure(d.allFinite() && d.maxCoeff()>0,"Non-finite or empty LD profile.");
    return d;
  }
};
struct Moments {
  M all;
  std::vector<M> by;
  V n;
  double logw=0;
  int truncated=0,active=0;
};
// Each block is represented by [1/N,L2,L,y]. The additional Q/N columns
// are exact multiples of its first column and are expanded only after summing.
inline Moments accumulate(const Panel& ref,const Rcpp::IntegerVector& rb,const Rcpp::IntegerVector& index,
                   const std::vector<Col>& L,const Rcpp::NumericVector& z,const Rcpp::NumericVector& N,
                   double zmax,double h,const Control& ctl,bool final,BlockCache* cache=nullptr,const std::vector<Col>* ann=nullptr) {
  int p=ref.p,n=z.size(),k=p+3,wid=final?2*p+3:k;
  Moments out;
  out.all=M::Zero(wid,wid);
  out.n=V::Zero(ref.B);
  if(final) out.by.resize(ref.B);
  int width=k+(cache?1:0);
  M data(std::min(n,ctl.chunk),width);
  int from=0,last=-1;
  while(from<n) {
    int b=rb[index[from]-1];
    ensure(b>last,"GWAS rows need to be grouped in increasing block order.");
    last=b;
    int end=from+1;
    while(end<n && rb[index[end]-1]==b) ++end;
    out.n[b]=end-from;
    out.active++;
    int start=from;
    V d;
    if(cache) d=cache->profile(ref,b,start,end,index,z,*ann);
    M gram=M::Zero(width,width);
    while(from<end) {
      Rcpp::checkUserInterrupt();
      int nr=std::min<int>(end-from,data.rows());
      for(int t=0;t<nr;t++) {
        int j=from+t,i=index[j]-1;
        double v=1/N[j],l=L[0].get(i),a=std::abs(z[j]);
        ensure(std::isfinite(l) && l>=0,"Invalid L2 in regression sample.");
        double den=ctl.weight_a*v+h*l/ref.m;
        double sw=1/(std::sqrt(std::max(1.,l))*den);
        ensure(sw>0 && std::isfinite(sw),"Invalid S-LDSC weight.");
        if(a>zmax) { a=zmax; out.truncated++; }
        data(t,0)=sw*v; data(t,1)=sw*l; data(t,k-1)=a*a*data(t,0);
        if(cache) data(t,k)=sw*d[j-start];
        if(final) out.logw+=2*std::log(sw);
      }
      for(int j=1;j<=p;j++)
        for(int t=0;t<nr;t++) {
          double val=L[j].get(index[from+t]-1);
          ensure(std::isfinite(val),"Nonfinite stratified LD score in regression sample.");
          data(t,j+1)=val*data(t,0)*N[from+t];
        }
      gram.noalias()+=data.topRows(nr).transpose()*data.topRows(nr);
      from+=nr;
    }
    if(cache) {
      int h=0;
      for(int col=0;col<width;++col)for(int row=0;row<=col;++row)
        cache->packed(b,h++)=gram(row,col);
    } else if(final) {
      M expand=M::Zero(k,wid);
      expand.topLeftCorner(k-1,k-1).setIdentity();
      expand.block(0,k-1,1,p)=ref.q.row(b);
      expand(k-1,wid-1)=1;
      out.by[b]=sym(expand.transpose()*gram*expand);
      out.all+=out.by[b];
    } else out.all+=gram;
  }
  return out;
}


inline V pilot(const Panel& ref,const Rcpp::IntegerVector& rb,const Rcpp::IntegerVector& index,
               const std::vector<Col>& l,const Rcpp::NumericVector& z,const Rcpp::NumericVector& N,
               double z_max,double h2_init,int n_reweight,const Control& ctl){
  int p=ref.p,m=ref.m;
  double h=h2_init;
  V weights(n_reweight+1); weights[0]=h;
  for(int step=0;step<n_reweight;step++) {
    Moments s=accumulate(ref,rb,index,l,z,N,z_max,h,ctl,false);
    V beta=invpd(s.all.topLeftCorner(p+2,p+2),ctl.rank)*s.all.col(p+2).head(p+2);
    double next=beta[1]*m+ref.total.dot(beta.tail(p));
    ensure(std::isfinite(next),"Nonfinite weight pilot.");
    h=std::max(0.,next);
    weights[step+1]=h;
  }
  return weights;
}
} // namespace scs
#endif
