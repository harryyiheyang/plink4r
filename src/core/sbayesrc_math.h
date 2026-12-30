// Random numbers and normal-distribution functions of the SBayesRC sampler (sbayesrc.cpp).
//  1. Counter-based random numbers: a draw is a function of (seed, iteration, block, SNP, slot), so a chain depends neither
//     on the number of threads nor on their scheduling, nor on the traits it is run with.
//  2. Standard normal cdf and quantile (erfc; Wichura's AS241).
//  3. log Phi and Phi from a table with cubic Hermite interpolation (nodes every 1/128 on [-12, 12]; exact outside).
//  4. Truncated normal draws.
#ifndef PLINK4R_SBAYESRC_MATH_H
#define PLINK4R_SBAYESRC_MATH_H

#include <cstdint>
#include <cmath>
#include <limits>

namespace plink4r {
namespace sb {

// ---------------------------------------------------------------- counter-based RNG
inline uint64_t mix64(uint64_t x){            // splitmix64 finaliser (full avalanche)
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
inline uint64_t keyIter(uint64_t seed, uint64_t iter){
    return mix64(mix64(seed ^ 0x5BA7E5C0FFEE1234ULL) + iter * 0xD6E8FEB86659FD93ULL);
}
inline uint64_t keyBlock(uint64_t kIter, uint64_t block){
    return mix64(kIter ^ ((block + 1) * 0xA0761D6478BD642FULL));
}
inline uint64_t keySnp(uint64_t kBlock, uint64_t snp){
    return mix64(kBlock + (snp + 1) * 0xE7037ED1A0B428DBULL);
}
// uniform on the open interval (0, 1)
inline double u01(uint64_t kSnp, uint64_t slot){
    uint64_t h = mix64(kSnp ^ ((slot + 1) * 0x8EBC6AF09C88C6E3ULL));
    return ((double)(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// slots of one (iteration, block, SNP)
enum : uint64_t { SLOT_DELTA = 0, SLOT_BETA = 1, SLOT_LATENT = 16, SLOT_LATENT_STRIDE = 4096 };
// "blocks" used for draws that do not belong to a SNP (far above any real block index)
enum : uint64_t { TAG_VARE = 1ULL << 40, TAG_PI, TAG_ANNO_ALPHA, TAG_ANNO_SIGMA, TAG_PSEUDO };

// ---------------------------------------------------------------- normal cdf / quantile
inline double pnorm01(double x){ return 0.5 * std::erfc(-x * 0.70710678118654752440); }

// Wichura (1988) AS241 PPND16, relative accuracy ~1e-16; same algorithm as R's qnorm()
inline double qnorm01(double p){
    if(p <= 0.0) return -std::numeric_limits<double>::infinity();
    if(p >= 1.0) return std::numeric_limits<double>::infinity();
    double q = p - 0.5, r, val;
    if(std::fabs(q) <= 0.425){
        r = 0.180625 - q * q;
        val = q * (((((((r * 2509.0809287301226727 +
                       33430.575583588128105) * r + 67265.770927008700853) * r +
                     45921.953931549871457) * r + 13731.693765509461125) * r +
                   1971.5909503065514427) * r + 133.14166789178437745) * r +
                 3.387132872796366608)
            / (((((((r * 5226.495278852545925 +
                     28729.085735721942674) * r + 39307.89580009271061) * r +
                   21213.794301586595867) * r + 5394.1960214247511077) * r +
                 687.1870074920579083) * r + 42.313330701600911252) * r + 1.0);
        return val;
    }
    r = (q < 0) ? p : 1.0 - p;
    r = std::sqrt(-std::log(r));
    if(r <= 5.0){
        r -= 1.6;
        val = (((((((r * 7.7454501427834140764e-4 +
                     .0227238449892691845833) * r + .24178072517745061177) *
                   r + 1.27045825245236838258) * r +
                  3.64784832476320460504) * r + 5.7694972214606914055) *
                r + 4.6303378461565452959) * r +
               1.42343711074968357734)
            / (((((((r *
                     1.05075007164441684324e-9 + 5.475938084995344946e-4) *
                    r + .0151986665636164571966) * r +
                   .14810397642748007459) * r + .68976733498510000455) *
                 r + 1.6763848301838038494) * r +
                2.05319162663775882187) * r + 1.0);
    }else{
        r -= 5.0;
        val = (((((((r * 2.01033439929228813265e-7 +
                     2.71155556874348757815e-5) * r +
                    .0012426609473880784386) * r + .026532189526576123093) *
                  r + .29656057182850489123) * r +
                 1.7848265399172913358) * r + 5.4637849111641143699) *
               r + 6.6579046435011037772)
            / (((((((r *
                     2.04426310338993978564e-15 + 1.4215117583164458887e-7) *
                    r + 1.8463183175100546818e-5) * r +
                   7.868691311456132591e-4) * r + .0148753612908506148525)
                 * r + .13692988092273580531) * r +
                .59983220655588793769) * r + 1.0);
    }
    if(q < 0.0) val = -val;
    return val;
}

// ---------------------------------------------------------------- log Phi / Phi table
inline double logPhiExact(double x){
    if(x < -37.0){                       // erfc underflows: asymptotic series of the Mills ratio
        double x2 = x * x;
        return -0.5 * x2 - std::log(-x) - 0.91893853320467274178 + std::log1p(-1.0 / x2 + 3.0 / (x2 * x2));
    }
    if(x < 0.0) return std::log(0.5 * std::erfc(-x * 0.70710678118654752440));
    return std::log1p(-0.5 * std::erfc(x * 0.70710678118654752440));
}

struct PhiTable {
    static constexpr double XMAX = 12.0;
    static constexpr int PER = 128;                  // nodes per unit
    static constexpr int N = 2 * 12 * PER + 1;
    // per node: log Phi, h * d/dx log Phi, Phi, h * phi
    double t[N][4];
    PhiTable(){
        const double h = 1.0 / PER;
        for(int i = 0; i < N; i++){
            double x = -XMAX + i * h;
            double lp = logPhiExact(x);
            double P = (x < 0) ? 0.5 * std::erfc(-x * 0.70710678118654752440) : 1.0 - 0.5 * std::erfc(x * 0.70710678118654752440);
            double logphi = -0.5 * x * x - 0.91893853320467274178;
            t[i][0] = lp;
            t[i][1] = h * std::exp(logphi - lp);
            t[i][2] = P;
            t[i][3] = h * std::exp(logphi);
        }
    }
};
inline const PhiTable &phiTable(){ static const PhiTable T; return T; }

// log Phi(x) only
inline double logPhiTab(const PhiTable &T, double x){
    if(!(std::fabs(x) < PhiTable::XMAX)) return logPhiExact(x);
    double s = (x + PhiTable::XMAX) * PhiTable::PER;
    int i = (int)s;
    double f = s - i, g = 1.0 - f;
    const double *a = T.t[i], *b = T.t[i + 1];
    return g * g * ((1.0 + 2.0 * f) * a[0] + f * a[1]) + f * f * ((3.0 - 2.0 * f) * b[0] - g * b[1]);
}
// log Phi(x) and Phi(x)
inline void logPhiAndPhiTab(const PhiTable &T, double x, double &lp, double &P){
    if(!(std::fabs(x) < PhiTable::XMAX)){ lp = logPhiExact(x); P = pnorm01(x); return; }
    double s = (x + PhiTable::XMAX) * PhiTable::PER;
    int i = (int)s;
    double f = s - i, g = 1.0 - f;
    const double *a = T.t[i], *b = T.t[i + 1];
    double g2 = g * g, f2 = f * f, h00 = g2 * (1.0 + 2.0 * f), h10 = g2 * f, h01 = f2 * (3.0 - 2.0 * f), h11 = -f2 * g;
    lp = h00 * a[0] + h10 * a[1] + h01 * b[0] + h11 * b[1];
    P  = h00 * a[2] + h10 * a[3] + h01 * b[2] + h11 * b[3];
}

// ---------------------------------------------------------------- truncated normal
// a < x < inf for a standard normal, rejection sampler; uniforms n0, n0+1, ... of the slot family
inline double tail01(double a, uint64_t kSnp, uint64_t slot0){
    double b = 0.5 * a * a, w, v;
    uint64_t n = 1;
    do{
        w = b - std::log(u01(kSnp, slot0 + n));
        v = u01(kSnp, slot0 + n + 1);
        n += 2;
    }while(v > w / b);
    return std::sqrt(2.0 * w);
}
// N(mean, 1) truncated to (0, inf); pm = Phi(-mean)
inline double rtnormLower0(double mean, double pm, uint64_t kSnp, uint64_t slot0){
    if(-mean > 5.0) return mean + tail01(-mean, kSnp, slot0);
    return mean + qnorm01(pm + (1.0 - pm) * u01(kSnp, slot0));
}
// N(mean, 1) truncated to (-inf, 0); pm = Phi(-mean)
inline double rtnormUpper0(double mean, double pm, uint64_t kSnp, uint64_t slot0){
    if(mean > 5.0) return mean - tail01(mean, kSnp, slot0);
    return mean + qnorm01(pm * u01(kSnp, slot0));
}

// ---------------------------------------------------------------- sequential stream for the few global draws
struct Stream {
    uint64_t key, n;
    Stream(uint64_t seed, uint64_t iter, uint64_t tag, uint64_t idx) : key(keySnp(keyBlock(keyIter(seed, iter), tag), idx)), n(0) {}
    double unif(){ return u01(key, n++); }
    double norm(){ return qnorm01(unif()); }
    double gamma(double shape){                     // Marsaglia & Tsang (2000), scale 1
        if(shape < 1.0){ double u = unif(); return gamma(shape + 1.0) * std::pow(u, 1.0 / shape); }
        double d = shape - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
        for(;;){
            double x, v;
            do{ x = norm(); v = 1.0 + c * x; }while(v <= 0.0);
            v = v * v * v;
            double u = unif(), x2 = x * x;
            if(u < 1.0 - 0.0331 * x2 * x2) return d * v;
            if(std::log(u) < 0.5 * x2 + d * (1.0 - v + std::log(v))) return d * v;
        }
    }
    // scaled inverse chi-square: scale / (2 * Gamma(df/2, 1))
    double invChiSq(double df, double scale){ return scale / (2.0 * gamma(0.5 * df)); }
};

}  // namespace sb
}  // namespace plink4r
#endif
