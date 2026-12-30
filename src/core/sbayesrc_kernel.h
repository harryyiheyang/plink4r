// The inner loops of the SBayesRC sampler (sbayesrc.cpp), compiled once per instruction set by la_kernel.cpp.
//
// All traits are computed by one instruction: a lane is one chain (a trait at an eigen cutoff), and kSbLanes chains (16 with
// AVX-512, 8 otherwise) lie side by side in W, so that a value of the LD, read once, meets the residuals of all of them.
// The LD and the annotations are int16 codes, the arithmetic is fp32. The operations of a lane do not depend on what is in
// the other lanes (4 partial sums over row mod 4 in the products), so neither does its result.
//   sb_anno_eta  out[c] = sum_a x[a] A[a nc + c]                (annotation codes of one SNP)
//   sb_anno_add  acc[a nl + t] += x[a] l[t]
//   sb_floats    qf[i] = q[i]                                   (one LD column, converted once for all lane groups)
//   sb_scale     cq[i] = c2[i] qf[i]
//   sb_dot       out[t] = sum_i qf[i] W[i kSbLanes + t]         (one lane group)
//   sb_update    W[i kSbLanes + t] += cq[i] D[t], i0 <= i < i1  (one lane group)
#ifndef PLINK4R_SBAYESRC_KERNEL_H
#define PLINK4R_SBAYESRC_KERNEL_H

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define SB_K512 1
#elif defined(__AVX2__) && defined(__FMA__)
#define SB_K256 1
#endif

// indices of the non-zero codes of x[a0 .. a0+n), n <= 256, without data-dependent branches
inline int sb_nonzero(const int16_t *x, int a0, int n, int *nz){
    int c = 0;
    for(int a = 0; a < n; a++){ nz[c] = a0 + a; c += (x[a0 + a] != 0); }
    return c;
}

// =====================================================================================================
#if defined(SB_K512)
// ------------------------------------------------------------------------------------------- AVX-512
constexpr int kSbLanes = 16;

inline __m512 sb_ld16(const int16_t *p){ return _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)p))); }

void sb_anno_eta(const int16_t *x, const float *A, int numAnno, int nc, float *out){
    for(int c = 0; c < nc; c++) out[c] = 0.0f;
    int nz[256];
    for(int a0 = 0; a0 < numAnno; a0 += 256){
      const int nn = sb_nonzero(x, a0, numAnno - a0 < 256 ? numAnno - a0 : 256, nz);
      for(int p = 0; p < nn; p++){
        const int a = nz[p];
        const float xa = (float)x[a];
        const float *r = A + (size_t)a * nc;
        int c = 0;
        const __m512 v = _mm512_set1_ps(xa);
        for(; c + 16 <= nc; c += 16) _mm512_storeu_ps(out + c, _mm512_fmadd_ps(v, _mm512_loadu_ps(r + c), _mm512_loadu_ps(out + c)));
        for(; c + 4 <= nc; c += 4) _mm_storeu_ps(out + c, _mm_fmadd_ps(_mm512_castps512_ps128(v), _mm_loadu_ps(r + c), _mm_loadu_ps(out + c)));
        for(; c < nc; c++) out[c] = std::fmaf(xa, r[c], out[c]);
      }
    }
}

void sb_anno_add(const int16_t *x, int numAnno, const double *l, int nl, double *acc){
    if(nl == 1){ 
        const __m512d v = _mm512_set1_pd(l[0]); int a = 0;
        for(; a + 8 <= numAnno; a += 8){
            __m512d xd = _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(x + a))));
            _mm512_storeu_pd(acc + a, _mm512_fmadd_pd(xd, v, _mm512_loadu_pd(acc + a)));
        }
        for(; a < numAnno; a++) acc[a] = std::fma((double)x[a], l[0], acc[a]);
        return; }
    int nz[256];
    for(int a0 = 0; a0 < numAnno; a0 += 256){
      const int nn = sb_nonzero(x, a0, numAnno - a0 < 256 ? numAnno - a0 : 256, nz);
      for(int p = 0; p < nn; p++){
        const int a = nz[p];
        const double xa = (double)x[a];
        double *r = acc + (size_t)a * nl;
        int t = 0;
        const __m512d v = _mm512_set1_pd(xa);
        for(; t + 8 <= nl; t += 8) _mm512_storeu_pd(r + t, _mm512_fmadd_pd(v, _mm512_loadu_pd(l + t), _mm512_loadu_pd(r + t)));
        for(; t < nl; t++) r[t] = std::fma(xa, l[t], r[t]);
      }
    }
}

void sb_floats(const int16_t *q, float *qf, int n){
    int i = 0;
    for(; i + 16 <= n; i += 16) _mm512_storeu_ps(qf + i, sb_ld16(q + i));
    for(; i < n; i++) qf[i] = (float)q[i];
}

void sb_scale(const float *qf, const float *c2, float *cq, int n){
    int i = 0;
    for(; i + 16 <= n; i += 16) _mm512_storeu_ps(cq + i, _mm512_mul_ps(_mm512_loadu_ps(c2 + i), _mm512_loadu_ps(qf + i)));
    for(; i < n; i++) cq[i] = c2[i] * qf[i];
}

void sb_dot(const float *qf, const float *W, int k, float *out){
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const int k4 = k & ~3;
    const float *r = W;
    for(int i = 0; i < k4; i += 4, r += 64){
        a0 = _mm512_fmadd_ps(_mm512_set1_ps(qf[i]),     _mm512_loadu_ps(r),      a0);
        a1 = _mm512_fmadd_ps(_mm512_set1_ps(qf[i + 1]), _mm512_loadu_ps(r + 16), a1);
        a2 = _mm512_fmadd_ps(_mm512_set1_ps(qf[i + 2]), _mm512_loadu_ps(r + 32), a2);
        a3 = _mm512_fmadd_ps(_mm512_set1_ps(qf[i + 3]), _mm512_loadu_ps(r + 48), a3);
    }
    if(k4 < k)     a0 = _mm512_fmadd_ps(_mm512_set1_ps(qf[k4]),     _mm512_loadu_ps(r),      a0);
    if(k4 + 1 < k) a1 = _mm512_fmadd_ps(_mm512_set1_ps(qf[k4 + 1]), _mm512_loadu_ps(r + 16), a1);
    if(k4 + 2 < k) a2 = _mm512_fmadd_ps(_mm512_set1_ps(qf[k4 + 2]), _mm512_loadu_ps(r + 32), a2);
    _mm512_storeu_ps(out, _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
}

void sb_update(const float *cq, float *W, int i0, int i1, const float *D){
    const __m512 d = _mm512_loadu_ps(D);
    for(int i = i0; i < i1; i++){
        float *r = W + (size_t)i * 16;
        _mm512_storeu_ps(r, _mm512_fmadd_ps(_mm512_set1_ps(cq[i]), d, _mm512_loadu_ps(r)));
    }
}

#elif defined(SB_K256)
// ------------------------------------------------------------------------------------------- AVX2 + FMA
constexpr int kSbLanes = 8;

inline __m256 sb_ld16(const int16_t *p){ return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)p))); }

void sb_anno_eta(const int16_t *x, const float *A, int numAnno, int nc, float *out){
    for(int c = 0; c < nc; c++) out[c] = 0.0f;
    int nz[256];
    for(int a0 = 0; a0 < numAnno; a0 += 256){
      const int nn = sb_nonzero(x, a0, numAnno - a0 < 256 ? numAnno - a0 : 256, nz);
      for(int p = 0; p < nn; p++){
        const int a = nz[p];
        const float xa = (float)x[a];
        const float *r = A + (size_t)a * nc;
        int c = 0;
        const __m256 v = _mm256_set1_ps(xa);
        for(; c + 8 <= nc; c += 8) _mm256_storeu_ps(out + c, _mm256_fmadd_ps(v, _mm256_loadu_ps(r + c), _mm256_loadu_ps(out + c)));
        for(; c + 4 <= nc; c += 4) _mm_storeu_ps(out + c, _mm_fmadd_ps(_mm256_castps256_ps128(v), _mm_loadu_ps(r + c), _mm_loadu_ps(out + c)));
        for(; c < nc; c++) out[c] = std::fmaf(xa, r[c], out[c]);
      }
    }
}

void sb_anno_add(const int16_t *x, int numAnno, const double *l, int nl, double *acc){
    if(nl == 1){ 
        const __m256d v = _mm256_set1_pd(l[0]); int a = 0;
        for(; a + 4 <= numAnno; a += 4){
            __m256d xd = _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(x + a))));
            _mm256_storeu_pd(acc + a, _mm256_fmadd_pd(xd, v, _mm256_loadu_pd(acc + a)));
        }
        for(; a < numAnno; a++) acc[a] = std::fma((double)x[a], l[0], acc[a]);
        return; }
    int nz[256];
    for(int a0 = 0; a0 < numAnno; a0 += 256){
      const int nn = sb_nonzero(x, a0, numAnno - a0 < 256 ? numAnno - a0 : 256, nz);
      for(int p = 0; p < nn; p++){
        const int a = nz[p];
        const double xa = (double)x[a];
        double *r = acc + (size_t)a * nl;
        int t = 0;
        const __m256d v = _mm256_set1_pd(xa);
        for(; t + 4 <= nl; t += 4) _mm256_storeu_pd(r + t, _mm256_fmadd_pd(v, _mm256_loadu_pd(l + t), _mm256_loadu_pd(r + t)));
        for(; t < nl; t++) r[t] = std::fma(xa, l[t], r[t]);
      }
    }
}

void sb_floats(const int16_t *q, float *qf, int n){
    int i = 0;
    for(; i + 8 <= n; i += 8) _mm256_storeu_ps(qf + i, sb_ld16(q + i));
    for(; i < n; i++) qf[i] = (float)q[i];
}

void sb_scale(const float *qf, const float *c2, float *cq, int n){
    int i = 0;
    for(; i + 8 <= n; i += 8) _mm256_storeu_ps(cq + i, _mm256_mul_ps(_mm256_loadu_ps(c2 + i), _mm256_loadu_ps(qf + i)));
    for(; i < n; i++) cq[i] = c2[i] * qf[i];
}

void sb_dot(const float *qf, const float *W, int k, float *out){
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const int k4 = k & ~3;
    const float *r = W;
    for(int i = 0; i < k4; i += 4, r += 32){
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(qf + i),     _mm256_loadu_ps(r),      a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(qf + i + 1), _mm256_loadu_ps(r + 8),  a1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(qf + i + 2), _mm256_loadu_ps(r + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(qf + i + 3), _mm256_loadu_ps(r + 24), a3);
    }
    if(k4 < k)     a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(qf + k4),     _mm256_loadu_ps(r),      a0);
    if(k4 + 1 < k) a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(qf + k4 + 1), _mm256_loadu_ps(r + 8),  a1);
    if(k4 + 2 < k) a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(qf + k4 + 2), _mm256_loadu_ps(r + 16), a2);
    _mm256_storeu_ps(out, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

void sb_update(const float *cq, float *W, int i0, int i1, const float *D){
    const __m256 d = _mm256_loadu_ps(D);
    for(int i = i0; i < i1; i++){
        float *r = W + (size_t)i * 8;
        _mm256_storeu_ps(r, _mm256_fmadd_ps(_mm256_broadcast_ss(cq + i), d, _mm256_loadu_ps(r)));
    }
}

#else
// ------------------------------------------------------------------------------------------- generic
constexpr int kSbLanes = 8;

void sb_anno_eta(const int16_t *x, const float *A, int numAnno, int nc, float *out){
    for(int c = 0; c < nc; c++) out[c] = 0.0f;
    int nz[256];
    for(int a0 = 0; a0 < numAnno; a0 += 256){
      const int nn = sb_nonzero(x, a0, numAnno - a0 < 256 ? numAnno - a0 : 256, nz);
      for(int p = 0; p < nn; p++){
        const int a = nz[p];
        const float xa = (float)x[a];
        const float *r = A + (size_t)a * nc;
        for(int c = 0; c < nc; c++) out[c] += xa * r[c];
      }
    }
}

void sb_anno_add(const int16_t *x, int numAnno, const double *l, int nl, double *acc){
    if(nl == 1){  for(int a = 0; a < numAnno; a++) acc[a] += (double)x[a] * l[0];  return; }
    int nz[256];
    for(int a0 = 0; a0 < numAnno; a0 += 256){
      const int nn = sb_nonzero(x, a0, numAnno - a0 < 256 ? numAnno - a0 : 256, nz);
      for(int p = 0; p < nn; p++){
        const int a = nz[p];
        const double xa = (double)x[a];
        double *r = acc + (size_t)a * nl;
        for(int t = 0; t < nl; t++) r[t] += xa * l[t];
      }
    }
}

void sb_floats(const int16_t *q, float *qf, int n){
    for(int i = 0; i < n; i++) qf[i] = (float)q[i];
}

void sb_scale(const float *qf, const float *c2, float *cq, int n){
    for(int i = 0; i < n; i++) cq[i] = c2[i] * qf[i];
}

void sb_dot(const float *qf, const float *W, int k, float *out){
    float s[4][8];
    for(int r = 0; r < 4; r++) for(int t = 0; t < 8; t++) s[r][t] = 0.0f;
    for(int i = 0; i < k; i++){
        const float qi = qf[i];
        const float *r = W + (size_t)i * 8;
        float *si = s[i & 3];
        for(int t = 0; t < 8; t++) si[t] += qi * r[t];
    }
    for(int t = 0; t < 8; t++) out[t] = (s[0][t] + s[1][t]) + (s[2][t] + s[3][t]);
}

void sb_update(const float *cq, float *W, int i0, int i1, const float *D){
    for(int i = i0; i < i1; i++){
        const float co = cq[i];
        float *r = W + (size_t)i * 8;
        for(int t = 0; t < 8; t++) r[t] += co * D[t];
    }
}
#endif

#endif
