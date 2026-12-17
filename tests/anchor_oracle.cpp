// Independent small-panel checks. No package headers or sampler routines.
#include <Rcpp.h>
#include <fstream>
#include <cmath>
#include <cstdint>
using namespace Rcpp;

template<class T> void put(std::ofstream& f, T x) {
  f.write(reinterpret_cast<const char*>(&x),sizeof(x));
  if (!f) stop("could not write synthetic LD");
}

// Identity eigenvectors. Only the first SNP of adjacent blocks is linked.
// [[Rcpp::export]]
List synthetic_panel(std::string path, NumericVector z, int m, double rho=0.5, int n=10000,
                     double af=0.25, int quant=16384) {
  const int p=z.size();
  if (m<1 || p%m || std::abs(rho)>=1 || quant<=0 || quant>INT16_MAX) stop("bad synthetic panel");
  IntegerVector pos(p), block(p), index(p);
  CharacterVector a1(p,"A"), a2(p,"G");
  for (int j=0;j<p;++j) {pos[j]=j+1; block[j]=1+j/m; index[j]=j%m;}
  for (int b=1;b<=p/m;++b) {
    std::ofstream f(path+"/block"+std::to_string(b)+".eigen.bin",std::ios::binary);
    put(f,int32_t(m)); put(f,int32_t(m)); put(f,double(m)); put(f,1.f);
    for (int t=0;t<m;++t) put(f,1.);
    for (int t=0;t<m;++t) put(f,float(1./quant));
    for (int i=0;i<m*m;++i) put(f,int16_t(i/m==i%m ? quant : 0));
    if (b==p/m || !rho) continue;
    std::ofstream h(path+"/H_"+std::to_string(b)+"_"+std::to_string(b+1)+".bin",std::ios::binary);
    for (int v:{b,b+1,m,m}) put(h,int32_t(v));
    for (int t=0;t<m;++t) put(h,float(rho/quant));
    for (int i=0;i<m*m;++i) put(h,int16_t(i ? 0 : quant));
  }
  return List::create(_["ref"]=DataFrame::create(_["CHR"]=IntegerVector(p,1),_["BP37"]=pos,_["BP38"]=pos,
    _["A1"]=a1,_["A2"]=a2,_["A1Freq"]=NumericVector(p,af),_["Block"]=block,_["Index"]=index),
    _["ss"]=DataFrame::create(_["A1"]=a1,_["A2"]=a2,_["Block"]=block,_["Index"]=index,
      _["Z"]=z,_["N"]=NumericVector(p,double(n))));
}

void near(double a, double b, double tol, const char* name) {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a-b)>tol)
    stop("%s: %.12g vs %.12g",name,a,b);
}

// [[Rcpp::export]]
void check_rows(NumericMatrix prob, NumericVector resid, bool frozen, double tol=1e-10) {
  for (int i=0;i<prob.nrow();++i) {
    double s=0;
    for (int j=0;j<prob.ncol();++j) {
      if (prob(i,j)<0 || prob(i,j)>1+tol) stop("invalid probability");
      s+=prob(i,j);
    }
    near(s,1,tol,"probability sum");
    if (frozen) near(prob(i,0),1,tol,"frozen component");
  }
  if (resid.size()==0 || !std::isfinite(sum(resid)) || sum(resid)<=0) stop("missing residual diagnostics");
}

// Reconstruct C entry by entry, independently of the two-pass recursions.
// [[Rcpp::export]]
void check_accounting(DataFrame fit, DataFrame ss, int m, double rho, int burn, int thin,
                      double tol=1e-9) {
  List rec=fit.attr("record"), noise=fit.attr("noise");
  DataFrame trace=fit.attr("trace"), rs=noise["resid"];
  NumericVector z=ss["Z"], N=ss["N"], w=fit["BETA_STD"], vg=trace["vg"], bb=trace["beta_bhat"];
  NumericVector target=rs["std_resid2"], large=fit["BETA_STD_LARGE"];
  NumericMatrix draw=rec["beta"], rb=rec["rb"], diffuse=rec["rb_diffuse"];
  int p=w.size(), nsave=0;
  if (target.size()!=p || draw.ncol()!=p || draw.nrow()!=vg.size()) stop("record dimension");
  NumericVector residual(p), mean(p), anchor(p);
  auto C=[&](int i,int j) {
    return i==j ? 1. : (i%m || j%m) ? 0. : std::pow(rho,std::abs(i/m-j/m));
  };
  double vmean=0;
  for (int i=0;i<p;++i) for (int j=0;j<p;++j) vmean+=w[i]*C(i,j)*w[j];
  near(as<double>(fit.attr("vg_beta")),vmean,tol,"PRS variance");
  for (int it=0;it<draw.nrow();++it) {
    double v=0, cross=0;
    bool keep=it>=burn && !((it-burn)%thin);
    nsave+=keep;
    for (int i=0;i<p;++i) {
      double f=0, y=z[i]/std::sqrt(N[i]+z[i]*z[i]);
      for (int j=0;j<p;++j) f+=C(i,j)*draw(it,j);
      v+=draw(it,i)*f; cross+=draw(it,i)*y;
      if (keep) {
        residual[i]+=N[i]*(y-f)*(y-f);
        mean[i]+=rb(it,i); anchor[i]+=rb(it,i)-diffuse(it,i);
      }
    }
    near(v,vg[it],tol,"draw variance");
    near(cross,bb[it],tol,"beta times marginal");
  }
  for (int i=0;i<p;++i) {
    near(residual[i]/nsave,target[i],tol,"residual");
    near(mean[i]/nsave,w[i],tol,"posterior mean");
    near(anchor[i]/nsave,large[i],tol,"anchor mean");
  }
}

// Enumerate diffuse spike/slab pairs and a single anchor (none,1,2).
// Integrate sigma2 and V with midpoint quadrature on log variance, using
// the full 2x2 marginal Gaussian, including double occupancy. Both inverse
// gamma priors have shape two and the same scale in this test.
// [[Rcpp::export]]
NumericVector check_posterior(DataFrame fit, DataFrame ss, double rho=0.5, double scale=0.0008,
                              double spike=0.75, int grid=180, double range=12,
                              double pip_tol=0.03, double beta_tol=0.001) {
  NumericVector z=ss["Z"], N=ss["N"], pip=fit["PIP"], large=fit["PIP_LARGE"], beta=fit["BETA_STD"];
  double x=z[0]/std::sqrt(N[0]+z[0]*z[0]), y=z[1]/std::sqrt(N[1]+z[1]*z[1]);
  double norm=0;
  NumericVector out(6);
  for (int i=0;i<grid;++i) for (int j=0;j<grid;++j) {
    double s=std::exp(range*(2.*(i+0.5)/grid-1)), v=std::exp(range*(2.*(j+0.5)/grid-1));
    double ig=std::exp(-1/s-1/v)/(s*s*v*v);
    for (int a=0;a<3;++a) for (int b=0;b<2;++b) for (int c=0;c<2;++c) {
      double s1=scale*(s*b+v*(a==1)), s2=scale*(s*c+v*(a==2));
      double A=1/N[0]+s1+rho*rho*s2, D=1/N[1]+s2+rho*rho*s1, B=rho*(s1+s2);
      double det=A*D-B*B, u=(D*x-B*y)/det, w=(A*y-B*x)/det;
      double wt=ig*(a ? .25 : .5)*(b ? 1-spike : spike)*(c ? 1-spike : spike)
                *std::exp(-(x*u+y*w)/2)/std::sqrt(det);
      norm+=wt;
      out[0]+=wt*b; out[1]+=wt*c;
      out[2]+=wt*(a==1); out[3]+=wt*(a==2);
      out[4]+=wt*s1*(u+rho*w); out[5]+=wt*s2*(rho*u+w);
    }
  }
  for (auto& v:out) v/=norm;
  for (int i=0;i<2;++i) {
    near(pip[i],out[i],pip_tol,"diffuse PIP");
    near(large[i],out[2+i],pip_tol,"large PIP");
    near(beta[i],out[4+i],beta_tol,"total posterior mean");
  }
  return out;
}
