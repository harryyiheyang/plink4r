// The distribution functions of this folder as C++ calls them (nmath.h is for the .c files only: its macros rename pnorm,
// pt, TRUE and more). Arguments as in R: lower_tail and log_p are 0 or 1.
#ifndef PLINK4R_DIST_H
#define PLINK4R_DIST_H

extern "C" {
double p4r_pnorm5(double x, double mu, double sigma, int lower_tail, int log_p);
double p4r_qnorm5(double p, double mu, double sigma, int lower_tail, int log_p);
double p4r_pt(double x, double df, int lower_tail, int log_p);
double p4r_pchisq(double x, double df, int lower_tail, int log_p);
}

#endif
