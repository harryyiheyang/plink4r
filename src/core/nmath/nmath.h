/* What the distribution functions of this folder share. The .c files and dpq.h are those of R 4.3.3 (src/nmath; GPL >= 2,
 * the authors are named in each file), unchanged: the P values of plink4r are R's, bit for bit, in a program without R.
 * This header stands for R's nmath.h, Rmath.h and config.h. Every external name gets the prefix p4r_, so nothing meets the
 * same function of a running R. Warnings are not raised: the callers (p_value.h, spa.h) answer the arguments that are
 * outside the domain. */
#ifndef PLINK4R_NMATH_H
#define PLINK4R_NMATH_H

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>

#define HAVE_LONG_DOUBLE 1
#define LDOUBLE long double
#define R_forceint(x) nearbyint(x)
#define R_nonint(x) (fabs((x) - R_forceint(x)) > 1e-7 * fmax2(1., fabs(x)))

typedef enum { FALSE = 0, TRUE } Rboolean;
#define attribute_hidden
#define ISNAN(x) (isnan(x) != 0)
#define R_FINITE(x) isfinite(x)
#define ML_POSINF INFINITY
#define ML_NEGINF (-INFINITY)
#define ML_NAN NAN
#define ML_VALID(x) (!ISNAN(x))
#define ML_WARN_return_NAN return ML_NAN;
#define ML_WARNING(x, s)
#define MATHLIB_WARNING(fmt, x)
#define MATHLIB_WARNING2(fmt, x, x2)
#define MATHLIB_WARNING3(fmt, x, x2, x3)
#define MATHLIB_WARNING4(fmt, x, x2, x3, x4)
#define MATHLIB_WARNING5(fmt, x, x2, x3, x4, x5)
#define MATHLIB_WARNING6(fmt, x, x2, x3, x4, x5, x6)
#define REprintf(...)
#define _(String) String

#ifndef M_LN2
#define M_LN2 0.693147180559945309417232121458
#endif
#ifndef M_PI
#define M_PI 3.141592653589793238462643383280
#endif
#define M_2PI 6.283185307179586476925286766559
#define M_SQRT_PI 1.772453850905516027298167483341
#ifndef M_SQRT2
#define M_SQRT2 1.41421356237309504880168872421
#endif
#define M_SQRT_32 5.656854249492380195206754896838
#define M_1_SQRT_2PI 0.398942280401432677939946059934
#define M_SQRT_2dPI 0.797884560802865355879892119869
#define M_LN_2PI 1.837877066409345483560659472811
#define M_LN_SQRT_2PI 0.918938533204672741780329736406
#define M_LN_SQRT_PId2 0.225791352644727432363097614947

#define pnorm5 p4r_pnorm5
#define pnorm pnorm5
#define dnorm dnorm4
#define qnorm qnorm5
#define pnorm_both p4r_pnorm_both
#define qnorm5 p4r_qnorm5
#define dnorm4 p4r_dnorm4
#define pt p4r_pt
#define pbeta p4r_pbeta
#define pbeta_raw p4r_pbeta_raw
#define bratio p4r_bratio
#define pchisq p4r_pchisq
#define pgamma p4r_pgamma
#define pgamma_raw p4r_pgamma_raw
#define log1pmx p4r_log1pmx
#define lgamma1p p4r_lgamma1p
#define logspace_add p4r_logspace_add
#define logspace_sub p4r_logspace_sub
#define logspace_sum p4r_logspace_sum
#define dpois p4r_dpois
#define dpois_raw p4r_dpois_raw
#define stirlerr p4r_stirlerr
#define bd0 p4r_bd0
#define ebd0 p4r_ebd0
#define gammafn p4r_gammafn
#define lgammafn p4r_lgammafn
#define lgammafn_sign p4r_lgammafn_sign
#define lgammacor p4r_lgammacor
#define lbeta p4r_lbeta
#define chebyshev_init p4r_chebyshev_init
#define chebyshev_eval p4r_chebyshev_eval
#define cospi p4r_cospi
#define sinpi p4r_sinpi
#define tanpi p4r_tanpi
#define Rtanpi p4r_Rtanpi

#ifdef __cplusplus
extern "C" {
#endif

double pnorm5(double x, double mu, double sigma, int lower_tail, int log_p);
void pnorm_both(double x, double* cum, double* ccum, int i_tail, int log_p);
double qnorm5(double p, double mu, double sigma, int lower_tail, int log_p);
double dnorm4(double x, double mu, double sigma, int give_log);
double pt(double x, double n, int lower_tail, int log_p);
double pbeta(double x, double a, double b, int lower_tail, int log_p);
double pbeta_raw(double x, double a, double b, int lower_tail, int log_p);
void bratio(double a, double b, double x, double y, double* w, double* w1, int* ierr, int log_p);
double pchisq(double x, double df, int lower_tail, int log_p);
double pgamma(double x, double alph, double scale, int lower_tail, int log_p);
double pgamma_raw(double x, double alph, int lower_tail, int log_p);
double log1pmx(double x);
double lgamma1p(double a);
double logspace_add(double logx, double logy);
double logspace_sub(double logx, double logy);
double logspace_sum(const double* logx, int n);
double dpois(double x, double lambda, int give_log);
double dpois_raw(double x, double lambda, int give_log);
double stirlerr(double n);
double bd0(double x, double np);
void ebd0(double x, double M, double* yh, double* yl);
double gammafn(double x);
double lgammafn(double x);
double lgammafn_sign(double x, int* sgn);
double lgammacor(double x);
double lbeta(double a, double b);
int chebyshev_init(double* dos, int nos, double eta);
double chebyshev_eval(double x, const double* a, const int n);
double cospi(double x);
double sinpi(double x);
double tanpi(double x);

#ifdef __cplusplus
}
#endif

static inline double fmax2(double x, double y) { return isnan(x) || isnan(y) ? x + y : (x < y ? y : x); }
static inline double fmin2(double x, double y) { return isnan(x) || isnan(y) ? x + y : (x < y ? x : y); }
static inline double R_Log1_Exp(double x) { return x > -M_LN2 ? log(-expm1(x)) : log1p(-exp(x)); }

/* The machine constants that toms708.c and pgamma.c ask for by number. */
static inline double Rf_d1mach(int i) {
  return i == 1 ? DBL_MIN : i == 2 ? DBL_MAX : i == 3 ? 0.5 * DBL_EPSILON : i == 4 ? DBL_EPSILON : 0.301029995663981195213738894724;
}
static inline int Rf_i1mach(int i) {
  return i == 9 ? INT_MAX : i == 10 ? FLT_RADIX : i == 14 ? DBL_MANT_DIG : i == 15 ? DBL_MIN_EXP : i == 16 ? DBL_MAX_EXP : 0;
}

#endif
