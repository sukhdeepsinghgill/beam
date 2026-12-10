/*===========================================================================
 *  beam_simd.inc: Tile-contiguous memory packers and 2D register-blocked
 *  AVX2+FMA triple-product micro-kernels (f32, bfp16, f64, real-p0, theory).
 *
 *  Tile layout (BLM_TW = 64 pixels per tile):
 *  - Standard f32 pool:
 *      Plane p has `nr_p` active rings and `ntile = M2p / BLM_TW` tiles.
 *      Offset for (tile t, local ring rl):
 *         base + ((size_t)t * nr_p + rl) * (2 * BLM_TW)
 *      First 64 floats = Re[0..63], next 64 floats = Im[0..63] (512 bytes,
 *      64-byte cache-line aligned).
 *      Eliminates power-of-2 Re/Im cache-set conflict misses and halves dTLB
 *      entries; all active rings of plane p at tile t sit contiguously in L1/L2.
 *
 *  - Compressed bfp16 (Tile Block-Floating-Point 16-bit) pool:
 *      Quantized int16 data at:
 *         qbase + ((size_t)t * nr_p + rl) * (2 * BLM_TW)   [256 bytes/ring/tile]
 *      Shared per-(tile, ring) float32 scale at:
 *         sbase + (size_t)t * nr_p + rl                    [4 bytes/ring/tile]
 *      Total = 4.0625 bytes/pixel (about 2x RAM reduction, ~15-bit integer precision
 *      per tile; lossy errors depend on the field and cancellation).
 *
 *  - Exact f64 pool:
 *      Same tile-major layout in double: 1024 bytes per (tile, ring).
 *===========================================================================*/

#ifndef BEAM_SIMD_INC
#define BEAM_SIMD_INC

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define BLM_HAS_AVX2 1
#else
#define BLM_HAS_AVX2 0
#endif

/* Horizontal float32 reduction, then widened to double for inter-tile accumulation */
#if BLM_HAS_AVX2
static inline double hsum256_ps_to_f64(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    s2 = _mm_add_ss(s2, _mm_movehl_ps(s2, s2));
    return (double)_mm_cvtss_f32(s2);
}

/* Reduce 4 __m256 accumulators simultaneously to 4 doubles in 5 SIMD ops! */
static inline void hsum4x256_add_f64(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                                     double *restrict S, const int32_t *restrict idx4)
{
    __m256 h01 = _mm256_hadd_ps(v0, v1);
    __m256 h23 = _mm256_hadd_ps(v2, v3);
    __m256 h = _mm256_hadd_ps(h01, h23);
    __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    double d[4] __attribute__((aligned(32)));
    _mm256_store_pd(d, _mm256_cvtps_pd(sum4));
    S[idx4[0]] += d[0];
    S[idx4[1]] += d[1];
    S[idx4[2]] += d[2];
    S[idx4[3]] += d[3];
}

static inline double hsum256_pd(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s2, s2);
    return _mm_cvtsd_f64(_mm_add_sd(s2, sh));
}
#endif

/*---------------------------------------------------------------------------
 *  Tile Packers: scatter one transformed ring buffer into tile-major plane pool
 *-------------------------------------------------------------------------*/
static inline void pack_ring_f32(const float *restrict src_interleaved, int64_t M2,
                                 int64_t ntile, int nr_p, int rl, float *restrict pbase)
{
    const int64_t full_tiles = M2 / BLM_TW;
    for (int64_t t = 0; t < full_tiles; ++t) {
        float *restrict dst = pbase + ((size_t)t * (size_t)nr_p + (size_t)rl) * (2 * BLM_TW);
        float *restrict dre = dst;
        float *restrict dim = dst + BLM_TW;
        const float *restrict s = src_interleaved + t * (2 * BLM_TW);
#pragma omp simd
        for (int i = 0; i < BLM_TW; ++i) {
            dre[i] = s[2 * i];
            dim[i] = s[2 * i + 1];
        }
    }
    if (full_tiles < ntile) {
        const int64_t t = full_tiles;
        const int rem = (int)(M2 - t * BLM_TW);
        float *restrict dst = pbase + ((size_t)t * (size_t)nr_p + (size_t)rl) * (2 * BLM_TW);
        float *restrict dre = dst;
        float *restrict dim = dst + BLM_TW;
        const float *restrict s = src_interleaved + t * (2 * BLM_TW);
        for (int i = 0; i < rem; ++i) {
            dre[i] = s[2 * i];
            dim[i] = s[2 * i + 1];
        }
        for (int i = rem; i < BLM_TW; ++i) {
            dre[i] = 0.0f;
            dim[i] = 0.0f;
        }
    }
}

/* Real-only ring packer (for p = 0 c2r or real indicator/model transforms where Im = 0) */
static inline void pack_ring_real_pair_f32(const float *restrict src_a,
                                           const float *restrict src_b, int64_t M2,
                                           int64_t ntile, int nr_p, int rl,
                                           float *restrict pbase)
{
    const int64_t full_tiles = M2 / BLM_TW;
    for (int64_t t = 0; t < full_tiles; ++t) {
        float *restrict dst = pbase + ((size_t)t * (size_t)nr_p + (size_t)rl) * (2 * BLM_TW);
        const float *restrict sa = src_a + t * BLM_TW;
        memcpy(dst, sa, sizeof(float) * BLM_TW);
        if (src_b) {
            memcpy(dst + BLM_TW, src_b + t * BLM_TW, sizeof(float) * BLM_TW);
        } else {
            memset(dst + BLM_TW, 0, sizeof(float) * BLM_TW);
        }
    }
    if (full_tiles < ntile) {
        const int64_t t = full_tiles;
        const int rem = (int)(M2 - t * BLM_TW);
        float *restrict dst = pbase + ((size_t)t * (size_t)nr_p + (size_t)rl) * (2 * BLM_TW);
        memset(dst, 0, sizeof(float) * 2 * BLM_TW);
        memcpy(dst, src_a + t * BLM_TW, sizeof(float) * (size_t)rem);
        if (src_b) memcpy(dst + BLM_TW, src_b + t * BLM_TW, sizeof(float) * (size_t)rem);
    }
}

static inline void pack_ring_bfp16(const float *restrict src_interleaved, int64_t M2,
                                   int64_t ntile, int nr_p, int rl, int16_t *restrict qbase,
                                   float *restrict sbase)
{
    for (int64_t t = 0; t < ntile; ++t) {
        const int64_t pix0 = t * BLM_TW;
        const int lim = (pix0 + BLM_TW <= M2) ? BLM_TW : (int)(M2 - pix0);
        const float *restrict s = src_interleaved + pix0 * 2;
        float re_tmp[BLM_TW] __attribute__((aligned(64)));
        float im_tmp[BLM_TW] __attribute__((aligned(64)));
        float vmax = 0.0f;
        for (int i = 0; i < lim; ++i) {
            float r = s[2 * i], m = s[2 * i + 1];
            re_tmp[i] = r;
            im_tmp[i] = m;
            float ar = fabsf(r), am = fabsf(m);
            if (ar > vmax) vmax = ar;
            if (am > vmax) vmax = am;
        }
        for (int i = lim; i < BLM_TW; ++i) {
            re_tmp[i] = 0.0f;
            im_tmp[i] = 0.0f;
        }
        const size_t idx = (size_t)t * (size_t)nr_p + (size_t)rl;
        int16_t *restrict qdst = qbase + idx * (2 * BLM_TW);
        int16_t *restrict qre = qdst;
        int16_t *restrict qim = qdst + BLM_TW;
        if (vmax > 0.0f) {
            const float scale = vmax * (1.0f / 32767.0f);
            const float inv = 32767.0f / vmax;
            sbase[idx] = scale;
#pragma omp simd
            for (int i = 0; i < BLM_TW; ++i) {
                qre[i] = (int16_t)lrintf(re_tmp[i] * inv);
                qim[i] = (int16_t)lrintf(im_tmp[i] * inv);
            }
        } else {
            sbase[idx] = 0.0f;
            memset(qdst, 0, sizeof(int16_t) * 2 * BLM_TW);
        }
    }
}

static inline void pack_ring_f64(const double *restrict src_interleaved, int64_t M2,
                                 int64_t ntile, int nr_p, int rl, double *restrict pbase)
{
    const int64_t full_tiles = M2 / BLM_TW;
    for (int64_t t = 0; t < full_tiles; ++t) {
        double *restrict dst = pbase + ((size_t)t * (size_t)nr_p + (size_t)rl) * (2 * BLM_TW);
        double *restrict dre = dst;
        double *restrict dim = dst + BLM_TW;
        const double *restrict s = src_interleaved + t * (2 * BLM_TW);
#pragma omp simd
        for (int i = 0; i < BLM_TW; ++i) {
            dre[i] = s[2 * i];
            dim[i] = s[2 * i + 1];
        }
    }
    if (full_tiles < ntile) {
        const int64_t t = full_tiles;
        const int rem = (int)(M2 - t * BLM_TW);
        double *restrict dst = pbase + ((size_t)t * (size_t)nr_p + (size_t)rl) * (2 * BLM_TW);
        double *restrict dre = dst;
        double *restrict dim = dst + BLM_TW;
        const double *restrict s = src_interleaved + t * (2 * BLM_TW);
        for (int i = 0; i < rem; ++i) {
            dre[i] = s[2 * i];
            dim[i] = s[2 * i + 1];
        }
        for (int i = rem; i < BLM_TW; ++i) {
            dre[i] = 0.0;
            dim[i] = 0.0;
        }
    }
}

/*---------------------------------------------------------------------------
 *  2D Super-Group Descriptor:
 *  Groups 4 consecutive (r1, r2) pairs that share a common list of `nshared`
 *  corner-3 rings `r3`.  Inside the shared list, every r3 load from L2/L3
 *  feeds all 4 pairs simultaneously (4x3 / 4x2 AVX2+FMA register blocking).
 *  Any non-shared edge r3 entries fall through to the 1-pair x 4-single path.
 *-------------------------------------------------------------------------*/
typedef struct {
    int32_t pair_idx[4];   /* indices into the 1D pair groups g = 0..ngrp-1 */
    int32_t s_off;         /* start in shared_r3[] and shared_out[] (stride 4 in out) */
    int32_t nshared;       /* number of shared r3 rings */
} sgrp4_t;

/*---------------------------------------------------------------------------
 *  High-Throughput 2D Register-Blocked f32 Kernel (Tile-Contiguous Layout)
 *
 *  Mathematical operation per active triplet j = (pair=(r1,r2), single=r3):
 *     Qr = a1*a2 - (sg1*sg2)*b1*b2
 *     Qi = (sg2*sg3)*a1*b2 + (sg1*sg3)*b1*a2
 *     S[j] += sum_{x in tiles} (a3 * Qr - is_sub * b3 * Qi)
 *  where `is_sub = +1.0f` for standard complex Re[D1*D2*D3], and
 *  for exact theory (`mode_theory = 1`), Qr = P_ff = f1*f2,
 *  Qi = P_fg = f1*g2 + g1*f2, and S[j] += a3(g3)*P_ff + b3(f3)*P_fg!
 *-------------------------------------------------------------------------*/
static void kernel_tilemajor_f32(
    const float *restrict base1, int nr1,
    const float *restrict base2, int nr2,
    const float *restrict base3, int nr3,
    int64_t t_begin, int64_t t_end,
    int sg1, int sg2, int sg3, int p3_is_zero, int all_real_p0, int mode_theory,
    int64_t ngrp, const int32_t *restrict gs1, const int32_t *restrict gs2,
    int64_t nsgrp4, const sgrp4_t *restrict sgrp4,
    const int32_t *restrict shared_r3, const int32_t *restrict shared_out,
    const int64_t *restrict rem_start, const int32_t *restrict rem_r3,
    const int32_t *restrict rem_out,
    double *restrict S)
{
    const float f12 = (float)(sg1 * sg2);
    const float f23 = (float)(sg2 * sg3);
    const float f13 = (float)(sg1 * sg3);
    float Qr[4][BLM_TW] __attribute__((aligned(64)));
    float Qi[4][BLM_TW] __attribute__((aligned(64)));

    /* Fast path when p1 == 0 && p2 == 0 && p3 == 0 (all three transforms purely real!) */
    if (all_real_p0 && !mode_theory) {
        for (int64_t t = t_begin; t < t_end; ++t) {
            const float *restrict p1t = base1 + (size_t)t * (size_t)nr1 * (2 * BLM_TW);
            const float *restrict p2t = base2 + (size_t)t * (size_t)nr2 * (2 * BLM_TW);
            const float *restrict p3t = base3 + (size_t)t * (size_t)nr3 * (2 * BLM_TW);

            for (int64_t sg = 0; sg < nsgrp4; ++sg) {
                for (int p = 0; p < 4; ++p) {
                    const int g = sgrp4[sg].pair_idx[p];
                    const float *restrict a1 = p1t + (size_t)gs1[g] * (2 * BLM_TW);
                    const float *restrict a2 = p2t + (size_t)gs2[g] * (2 * BLM_TW);
#pragma omp simd
                    for (int i = 0; i < BLM_TW; ++i) Qr[p][i] = a1[i] * a2[i];
                }
                const int32_t off = sgrp4[sg].s_off, ns = sgrp4[sg].nshared;
                for (int k = 0; k < ns; ++k) {
                    const float *restrict a3 = p3t + (size_t)shared_r3[off + k] * (2 * BLM_TW);
                    const int32_t *restrict o4 = shared_out + (size_t)(off + k) * 4;
#if BLM_HAS_AVX2
                    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                    for (int i = 0; i < BLM_TW; i += 8) {
                        __m256 w = _mm256_load_ps(a3 + i);
                        c0 = _mm256_fmadd_ps(w, _mm256_load_ps(Qr[0] + i), c0);
                        c1 = _mm256_fmadd_ps(w, _mm256_load_ps(Qr[1] + i), c1);
                        c2 = _mm256_fmadd_ps(w, _mm256_load_ps(Qr[2] + i), c2);
                        c3 = _mm256_fmadd_ps(w, _mm256_load_ps(Qr[3] + i), c3);
                    }
                    S[o4[0]] += hsum256_ps_to_f64(c0);
                    S[o4[1]] += hsum256_ps_to_f64(c1);
                    S[o4[2]] += hsum256_ps_to_f64(c2);
                    S[o4[3]] += hsum256_ps_to_f64(c3);
#else
                    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp simd reduction(+ : c0, c1, c2, c3)
                    for (int i = 0; i < BLM_TW; ++i) {
                        float w = a3[i];
                        c0 += w * Qr[0][i]; c1 += w * Qr[1][i];
                        c2 += w * Qr[2][i]; c3 += w * Qr[3][i];
                    }
                    S[o4[0]] += (double)c0; S[o4[1]] += (double)c1;
                    S[o4[2]] += (double)c2; S[o4[3]] += (double)c3;
#endif
                }
            }
            for (int64_t g = 0; g < ngrp; ++g) {
                int64_t j = rem_start[g], je = rem_start[g + 1];
                if (j == je) continue;
                const float *restrict a1 = p1t + (size_t)gs1[g] * (2 * BLM_TW);
                const float *restrict a2 = p2t + (size_t)gs2[g] * (2 * BLM_TW);
#pragma omp simd
                for (int i = 0; i < BLM_TW; ++i) Qr[0][i] = a1[i] * a2[i];
                for (; j < je; ++j) {
                    const float *restrict a3 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    float c0 = 0.0f;
#pragma omp simd reduction(+ : c0)
                    for (int i = 0; i < BLM_TW; ++i) c0 += a3[i] * Qr[0][i];
                    S[rem_out[j]] += (double)c0;
                }
            }
        }
        return;
    }

#if BLM_HAS_AVX2
    const __m256 vf12 = _mm256_set1_ps(f12);
    const __m256 vf23 = _mm256_set1_ps(f23);
    const __m256 vf13 = _mm256_set1_ps(f13);
#endif

    for (int64_t t = t_begin; t < t_end; ++t) {
        const float *restrict p1t = base1 + (size_t)t * (size_t)nr1 * (2 * BLM_TW);
        const float *restrict p2t = base2 + (size_t)t * (size_t)nr2 * (2 * BLM_TW);
        const float *restrict p3t = base3 + (size_t)t * (size_t)nr3 * (2 * BLM_TW);

        /* --- Part 1: 4-Pair x 3-Single 2D Register-Blocked Super-Groups --- */
        for (int64_t sg = 0; sg < nsgrp4; ++sg) {
            for (int p = 0; p < 4; ++p) {
                const int g = sgrp4[sg].pair_idx[p];
                const float *restrict a1 = p1t + (size_t)gs1[g] * (2 * BLM_TW);
                const float *restrict b1 = a1 + BLM_TW;
                const float *restrict a2 = p2t + (size_t)gs2[g] * (2 * BLM_TW);
                const float *restrict b2 = a2 + BLM_TW;
                if (mode_theory) {
                    /* Exact theory: slot holds (Df, Dg). Qr = f1*f2, Qi = f1*g2 + g1*f2 */
#pragma omp simd
                    for (int i = 0; i < BLM_TW; ++i) {
                        Qr[p][i] = a1[i] * a2[i];
                        Qi[p][i] = a1[i] * b2[i] + b1[i] * a2[i];
                    }
                } else if (p3_is_zero) {
#pragma omp simd
                    for (int i = 0; i < BLM_TW; ++i)
                        Qr[p][i] = a1[i] * a2[i] - f12 * b1[i] * b2[i];
                } else {
#if BLM_HAS_AVX2
                    for (int i = 0; i < BLM_TW; i += 8) {
                        __m256 va1 = _mm256_load_ps(a1 + i), vb1 = _mm256_load_ps(b1 + i);
                        __m256 va2 = _mm256_load_ps(a2 + i), vb2 = _mm256_load_ps(b2 + i);
                        __m256 qr = _mm256_fnmadd_ps(vf12, _mm256_mul_ps(vb1, vb2),
                                                     _mm256_mul_ps(va1, va2));
                        __m256 qi = _mm256_fmadd_ps(vf23, _mm256_mul_ps(va1, vb2),
                                                    _mm256_mul_ps(vf13, _mm256_mul_ps(vb1, va2)));
                        _mm256_store_ps(Qr[p] + i, qr);
                        _mm256_store_ps(Qi[p] + i, qi);
                    }
#else
#pragma omp simd
                    for (int i = 0; i < BLM_TW; ++i) {
                        Qr[p][i] = a1[i] * a2[i] - f12 * b1[i] * b2[i];
                        Qi[p][i] = f23 * a1[i] * b2[i] + f13 * b1[i] * a2[i];
                    }
#endif
                }
            }

            const int32_t off = sgrp4[sg].s_off, ns = sgrp4[sg].nshared;
            int k = 0;
            if (p3_is_zero && !mode_theory) {
                for (; k < ns; ++k) {
                    const float *restrict a3 = p3t + (size_t)shared_r3[off + k] * (2 * BLM_TW);
                    const int32_t *restrict o4 = shared_out + (size_t)(off + k) * 4;
#if BLM_HAS_AVX2
                    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                    for (int i = 0; i < BLM_TW; i += 8) {
                        __m256 w = _mm256_load_ps(a3 + i);
                        c0 = _mm256_fmadd_ps(w, _mm256_load_ps(Qr[0] + i), c0);
                        c1 = _mm256_fmadd_ps(w, _mm256_load_ps(Qr[1] + i), c1);
                        c2 = _mm256_fmadd_ps(w, _mm256_load_ps(Qr[2] + i), c2);
                        c3 = _mm256_fmadd_ps(w, _mm256_load_ps(Qr[3] + i), c3);
                    }
                    S[o4[0]] += hsum256_ps_to_f64(c0);
                    S[o4[1]] += hsum256_ps_to_f64(c1);
                    S[o4[2]] += hsum256_ps_to_f64(c2);
                    S[o4[3]] += hsum256_ps_to_f64(c3);
#else
                    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp simd reduction(+ : c0, c1, c2, c3)
                    for (int i = 0; i < BLM_TW; ++i) {
                        float w = a3[i];
                        c0 += w * Qr[0][i]; c1 += w * Qr[1][i];
                        c2 += w * Qr[2][i]; c3 += w * Qr[3][i];
                    }
                    S[o4[0]] += (double)c0; S[o4[1]] += (double)c1;
                    S[o4[2]] += (double)c2; S[o4[3]] += (double)c3;
#endif
                }
                continue;
            }

#if BLM_HAS_AVX2
            if (!mode_theory) {
                /* Zero-spill 16-YMM register-allocated 4-pair x 2-single AVX2+FMA loop:
                 *   8 YMMs: acc00..acc30, acc01..acc31
                 *   7 YMMs: qr0, qi0, qr1, qi1, qr2, qi2, qr3 (loaded ONCE per i!)
                 *   1 YMM : w (streamed across a30, b30, a31, b31) -> 16 YMMs exact! */
                for (; k + 2 <= ns; k += 2) {
                    const float *restrict a30 = p3t + (size_t)shared_r3[off + k] * (2 * BLM_TW);
                    const float *restrict a31 = p3t + (size_t)shared_r3[off + k + 1] * (2 * BLM_TW);
                    const float *restrict b30 = a30 + BLM_TW;
                    const float *restrict b31 = a31 + BLM_TW;

                    __m256 acc00 = _mm256_setzero_ps(), acc10 = _mm256_setzero_ps();
                    __m256 acc20 = _mm256_setzero_ps(), acc30 = _mm256_setzero_ps();
                    __m256 acc01 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
                    __m256 acc21 = _mm256_setzero_ps(), acc31 = _mm256_setzero_ps();

                    for (int i = 0; i < BLM_TW; i += 8) {
                        const __m256 qr0 = _mm256_load_ps(Qr[0] + i), qi0 = _mm256_load_ps(Qi[0] + i);
                        const __m256 qr1 = _mm256_load_ps(Qr[1] + i), qi1 = _mm256_load_ps(Qi[1] + i);
                        const __m256 qr2 = _mm256_load_ps(Qr[2] + i), qi2 = _mm256_load_ps(Qi[2] + i);
                        const __m256 qr3 = _mm256_load_ps(Qr[3] + i);
                        __m256 w;

                        w = _mm256_load_ps(a30 + i);
                        acc00 = _mm256_fmadd_ps(w, qr0, acc00);
                        acc10 = _mm256_fmadd_ps(w, qr1, acc10);
                        acc20 = _mm256_fmadd_ps(w, qr2, acc20);
                        acc30 = _mm256_fmadd_ps(w, qr3, acc30);

                        w = _mm256_load_ps(b30 + i);
                        acc00 = _mm256_fnmadd_ps(w, qi0, acc00);
                        acc10 = _mm256_fnmadd_ps(w, qi1, acc10);
                        acc20 = _mm256_fnmadd_ps(w, qi2, acc20);
                        acc30 = _mm256_fnmadd_ps(w, _mm256_load_ps(Qi[3] + i), acc30);

                        w = _mm256_load_ps(a31 + i);
                        acc01 = _mm256_fmadd_ps(w, qr0, acc01);
                        acc11 = _mm256_fmadd_ps(w, qr1, acc11);
                        acc21 = _mm256_fmadd_ps(w, qr2, acc21);
                        acc31 = _mm256_fmadd_ps(w, qr3, acc31);

                        w = _mm256_load_ps(b31 + i);
                        acc01 = _mm256_fnmadd_ps(w, qi0, acc01);
                        acc11 = _mm256_fnmadd_ps(w, qi1, acc11);
                        acc21 = _mm256_fnmadd_ps(w, qi2, acc21);
                        acc31 = _mm256_fnmadd_ps(w, _mm256_load_ps(Qi[3] + i), acc31);
                    }
                    const int32_t *restrict o0 = shared_out + (size_t)(off + k) * 4;
                    const int32_t *restrict o1 = o0 + 4;
                    hsum4x256_add_f64(acc00, acc10, acc20, acc30, S, o0);
                    hsum4x256_add_f64(acc01, acc11, acc21, acc31, S, o1);
                }
            }
#endif
            for (; k < ns; ++k) {
                const float *restrict a3 = p3t + (size_t)shared_r3[off + k] * (2 * BLM_TW);
                const float *restrict b3 = a3 + BLM_TW;
                const int32_t *restrict o4 = shared_out + (size_t)(off + k) * 4;
                if (mode_theory) {
                    /* Corner 3: a3 = Df_3, b3 = Dg_3; sum = b3*Qr + a3*Qi */
                    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp simd reduction(+ : c0, c1, c2, c3)
                    for (int i = 0; i < BLM_TW; ++i) {
                        float f3 = a3[i], g3 = b3[i];
                        c0 += g3 * Qr[0][i] + f3 * Qi[0][i];
                        c1 += g3 * Qr[1][i] + f3 * Qi[1][i];
                        c2 += g3 * Qr[2][i] + f3 * Qi[2][i];
                        c3 += g3 * Qr[3][i] + f3 * Qi[3][i];
                    }
                    S[o4[0]] += (double)c0; S[o4[1]] += (double)c1;
                    S[o4[2]] += (double)c2; S[o4[3]] += (double)c3;
                } else {
#if BLM_HAS_AVX2
                    __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
                    __m256 d0 = c0, d1 = c0, d2 = c0, d3 = c0;
                    for (int i = 0; i < BLM_TW; i += 8) {
                        __m256 wr = _mm256_load_ps(a3 + i), wi = _mm256_load_ps(b3 + i);
                        c0 = _mm256_fmadd_ps(wr, _mm256_load_ps(Qr[0] + i), c0);
                        d0 = _mm256_fmadd_ps(wi, _mm256_load_ps(Qi[0] + i), d0);
                        c1 = _mm256_fmadd_ps(wr, _mm256_load_ps(Qr[1] + i), c1);
                        d1 = _mm256_fmadd_ps(wi, _mm256_load_ps(Qi[1] + i), d1);
                        c2 = _mm256_fmadd_ps(wr, _mm256_load_ps(Qr[2] + i), c2);
                        d2 = _mm256_fmadd_ps(wi, _mm256_load_ps(Qi[2] + i), d2);
                        c3 = _mm256_fmadd_ps(wr, _mm256_load_ps(Qr[3] + i), c3);
                        d3 = _mm256_fmadd_ps(wi, _mm256_load_ps(Qi[3] + i), d3);
                    }
                    hsum4x256_add_f64(_mm256_sub_ps(c0, d0), _mm256_sub_ps(c1, d1),
                                      _mm256_sub_ps(c2, d2), _mm256_sub_ps(c3, d3), S, o4);
#else
                    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp simd reduction(+ : c0, c1, c2, c3)
                    for (int i = 0; i < BLM_TW; ++i) {
                        float wr = a3[i], wi = b3[i];
                        c0 += wr * Qr[0][i] - wi * Qi[0][i];
                        c1 += wr * Qr[1][i] - wi * Qi[1][i];
                        c2 += wr * Qr[2][i] - wi * Qi[2][i];
                        c3 += wr * Qr[3][i] - wi * Qi[3][i];
                    }
                    S[o4[0]] += (double)c0; S[o4[1]] += (double)c1;
                    S[o4[2]] += (double)c2; S[o4[3]] += (double)c3;
#endif
                }
            }
        }

        /* --- Part 2: Remainder Triplets (1-Pair x 4-Single Vectorized Loop) --- */
        for (int64_t g = 0; g < ngrp; ++g) {
            int64_t j = rem_start[g];
            const int64_t je = rem_start[g + 1];
            if (j == je) continue;
            const float *restrict a1 = p1t + (size_t)gs1[g] * (2 * BLM_TW);
            const float *restrict b1 = a1 + BLM_TW;
            const float *restrict a2 = p2t + (size_t)gs2[g] * (2 * BLM_TW);
            const float *restrict b2 = a2 + BLM_TW;
            if (mode_theory) {
#pragma omp simd
                for (int i = 0; i < BLM_TW; ++i) {
                    Qr[0][i] = a1[i] * a2[i];
                    Qi[0][i] = a1[i] * b2[i] + b1[i] * a2[i];
                }
#if BLM_HAS_AVX2
                for (; j + 4 <= je; j += 4) {
                    const float *restrict a30 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const float *restrict a31 = p3t + (size_t)rem_r3[j + 1] * (2 * BLM_TW);
                    const float *restrict a32 = p3t + (size_t)rem_r3[j + 2] * (2 * BLM_TW);
                    const float *restrict a33 = p3t + (size_t)rem_r3[j + 3] * (2 * BLM_TW);
                    __m256 r0 = _mm256_setzero_ps(), r1 = r0, r2 = r0, r3 = r0;
                    __m256 m0 = r0, m1 = r0, m2 = r0, m3 = r0;
                    for (int i = 0; i < BLM_TW; i += 8) {
                        const __m256 qr = _mm256_load_ps(Qr[0] + i), qi = _mm256_load_ps(Qi[0] + i);
                        r0 = _mm256_fmadd_ps(_mm256_load_ps(a30 + BLM_TW + i), qr, r0);
                        m0 = _mm256_fmadd_ps(_mm256_load_ps(a30 + i), qi, m0);
                        r1 = _mm256_fmadd_ps(_mm256_load_ps(a31 + BLM_TW + i), qr, r1);
                        m1 = _mm256_fmadd_ps(_mm256_load_ps(a31 + i), qi, m1);
                        r2 = _mm256_fmadd_ps(_mm256_load_ps(a32 + BLM_TW + i), qr, r2);
                        m2 = _mm256_fmadd_ps(_mm256_load_ps(a32 + i), qi, m2);
                        r3 = _mm256_fmadd_ps(_mm256_load_ps(a33 + BLM_TW + i), qr, r3);
                        m3 = _mm256_fmadd_ps(_mm256_load_ps(a33 + i), qi, m3);
                    }
                    hsum4x256_add_f64(_mm256_add_ps(r0, m0), _mm256_add_ps(r1, m1),
                                      _mm256_add_ps(r2, m2), _mm256_add_ps(r3, m3), S, rem_out + j);
                }
#endif
                for (; j < je; ++j) {
                    const float *restrict a3 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const float *restrict b3 = a3 + BLM_TW;
                    float c0 = 0.0f;
#pragma omp simd reduction(+ : c0)
                    for (int i = 0; i < BLM_TW; ++i) c0 += b3[i] * Qr[0][i] + a3[i] * Qi[0][i];
                    S[rem_out[j]] += (double)c0;
                }
            } else if (p3_is_zero) {
#pragma omp simd
                for (int i = 0; i < BLM_TW; ++i)
                    Qr[0][i] = a1[i] * a2[i] - f12 * b1[i] * b2[i];
                for (; j < je; ++j) {
                    const float *restrict a3 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    float c0 = 0.0f;
#pragma omp simd reduction(+ : c0)
                    for (int i = 0; i < BLM_TW; ++i) c0 += a3[i] * Qr[0][i];
                    S[rem_out[j]] += (double)c0;
                }
            } else {
#pragma omp simd
                for (int i = 0; i < BLM_TW; ++i) {
                    Qr[0][i] = a1[i] * a2[i] - f12 * b1[i] * b2[i];
                    Qi[0][i] = f23 * a1[i] * b2[i] + f13 * b1[i] * a2[i];
                }
#if BLM_HAS_AVX2
                /* 1 pair x 4 singles with split real/imag accumulators: eight independent
                 * FMA chains (no fmadd->fnmadd dependency), Q held in two registers. */
                const __m256 *qrv = (const __m256 *)Qr[0];
                const __m256 *qiv = (const __m256 *)Qi[0];
                for (; j + 4 <= je; j += 4) {
                    const float *restrict a30 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const float *restrict a31 = p3t + (size_t)rem_r3[j + 1] * (2 * BLM_TW);
                    const float *restrict a32 = p3t + (size_t)rem_r3[j + 2] * (2 * BLM_TW);
                    const float *restrict a33 = p3t + (size_t)rem_r3[j + 3] * (2 * BLM_TW);
                    __m256 r0 = _mm256_setzero_ps(), r1 = r0, r2 = r0, r3 = r0;
                    __m256 m0 = r0, m1 = r0, m2 = r0, m3 = r0;
                    for (int i = 0; i < BLM_TW; i += 8) {
                        const __m256 qr = qrv[i >> 3], qi = qiv[i >> 3];
                        r0 = _mm256_fmadd_ps(_mm256_load_ps(a30 + i), qr, r0);
                        m0 = _mm256_fmadd_ps(_mm256_load_ps(a30 + BLM_TW + i), qi, m0);
                        r1 = _mm256_fmadd_ps(_mm256_load_ps(a31 + i), qr, r1);
                        m1 = _mm256_fmadd_ps(_mm256_load_ps(a31 + BLM_TW + i), qi, m1);
                        r2 = _mm256_fmadd_ps(_mm256_load_ps(a32 + i), qr, r2);
                        m2 = _mm256_fmadd_ps(_mm256_load_ps(a32 + BLM_TW + i), qi, m2);
                        r3 = _mm256_fmadd_ps(_mm256_load_ps(a33 + i), qr, r3);
                        m3 = _mm256_fmadd_ps(_mm256_load_ps(a33 + BLM_TW + i), qi, m3);
                    }
                    hsum4x256_add_f64(_mm256_sub_ps(r0, m0), _mm256_sub_ps(r1, m1),
                                      _mm256_sub_ps(r2, m2), _mm256_sub_ps(r3, m3), S, rem_out + j);
                }
                for (; j < je; ++j) {
                    const float *restrict a3 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    __m256 r0 = _mm256_setzero_ps(), r1 = r0, m0 = r0, m1 = r0;
                    for (int i = 0; i < BLM_TW; i += 16) {
                        r0 = _mm256_fmadd_ps(_mm256_load_ps(a3 + i), qrv[i >> 3], r0);
                        m0 = _mm256_fmadd_ps(_mm256_load_ps(a3 + BLM_TW + i), qiv[i >> 3], m0);
                        r1 = _mm256_fmadd_ps(_mm256_load_ps(a3 + i + 8), qrv[(i >> 3) + 1], r1);
                        m1 = _mm256_fmadd_ps(_mm256_load_ps(a3 + BLM_TW + i + 8), qiv[(i >> 3) + 1], m1);
                    }
                    S[rem_out[j]] += hsum256_ps_to_f64(_mm256_sub_ps(_mm256_add_ps(r0, r1), _mm256_add_ps(m0, m1)));
                }
#else
                for (; j + 4 <= je; j += 4) {
                    const float *restrict a30 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const float *restrict a31 = p3t + (size_t)rem_r3[j + 1] * (2 * BLM_TW);
                    const float *restrict a32 = p3t + (size_t)rem_r3[j + 2] * (2 * BLM_TW);
                    const float *restrict a33 = p3t + (size_t)rem_r3[j + 3] * (2 * BLM_TW);
                    const float *restrict b30 = a30 + BLM_TW, *restrict b31 = a31 + BLM_TW;
                    const float *restrict b32 = a32 + BLM_TW, *restrict b33 = a33 + BLM_TW;
                    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp simd reduction(+ : c0, c1, c2, c3)
                    for (int i = 0; i < BLM_TW; ++i) {
                        float qr = Qr[0][i], qi = Qi[0][i];
                        c0 += a30[i] * qr - b30[i] * qi;
                        c1 += a31[i] * qr - b31[i] * qi;
                        c2 += a32[i] * qr - b32[i] * qi;
                        c3 += a33[i] * qr - b33[i] * qi;
                    }
                    S[rem_out[j]] += (double)c0; S[rem_out[j + 1]] += (double)c1;
                    S[rem_out[j + 2]] += (double)c2; S[rem_out[j + 3]] += (double)c3;
                }
                for (; j < je; ++j) {
                    const float *restrict a3 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const float *restrict b3 = a3 + BLM_TW;
                    float c0 = 0;
#pragma omp simd reduction(+ : c0)
                    for (int i = 0; i < BLM_TW; ++i) c0 += a3[i] * Qr[0][i] - b3[i] * Qi[0][i];
                    S[rem_out[j]] += (double)c0;
                }
#endif
            }
        }
    }
}

/*---------------------------------------------------------------------------
 *  Compressed bfp16 Kernel (2x Memory & Bandwidth Reduction, AVX2 Unpack)
 *-------------------------------------------------------------------------*/
static inline void unpack_bfp16_tile_unscaled(const int16_t *restrict qsrc,
                                              float *restrict dre,
                                              float *restrict dim)
{
#if BLM_HAS_AVX2
    const int16_t *restrict qr = qsrc;
    const int16_t *restrict qi = qsrc + BLM_TW;
    for (int i = 0; i < BLM_TW; i += 8) {
        __m128i ir = _mm_load_si128((const __m128i *)(qr + i));
        __m128i ii = _mm_load_si128((const __m128i *)(qi + i));
        _mm256_store_ps(dre + i, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(ir)));
        _mm256_store_ps(dim + i, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(ii)));
    }
#else
    for (int i = 0; i < BLM_TW; ++i) {
        dre[i] = (float)qsrc[i];
        dim[i] = (float)qsrc[BLM_TW + i];
    }
#endif
}

static void kernel_tilemajor_bfp16(
    const int16_t *restrict qbase1, const float *restrict sbase1, int nr1,
    const int16_t *restrict qbase2, const float *restrict sbase2, int nr2,
    const int16_t *restrict qbase3, const float *restrict sbase3, int nr3,
    int64_t t_begin, int64_t t_end,
    int sg1, int sg2, int sg3,
    int64_t ngrp, const int32_t *restrict gs1, const int32_t *restrict gs2,
    int64_t nsgrp4, const sgrp4_t *restrict sgrp4,
    const int32_t *restrict shared_r3, const int32_t *restrict shared_out,
    const int64_t *restrict rem_start, const int32_t *restrict rem_r3,
    const int32_t *restrict rem_out,
    double *restrict S)
{
    const float f12 = (float)(sg1 * sg2);
    const float f23 = (float)(sg2 * sg3);
    const float f13 = (float)(sg1 * sg3);
    float Qr[4][BLM_TW] __attribute__((aligned(64)));
    float Qi[4][BLM_TW] __attribute__((aligned(64)));
    float a1[BLM_TW] __attribute__((aligned(64))), b1[BLM_TW] __attribute__((aligned(64)));
    float a2[BLM_TW] __attribute__((aligned(64))), b2[BLM_TW] __attribute__((aligned(64)));
    float a3[BLM_TW] __attribute__((aligned(64))), b3[BLM_TW] __attribute__((aligned(64)));

    for (int64_t t = t_begin; t < t_end; ++t) {
        const int16_t *restrict q1t = qbase1 + (size_t)t * (size_t)nr1 * (2 * BLM_TW);
        const int16_t *restrict q2t = qbase2 + (size_t)t * (size_t)nr2 * (2 * BLM_TW);
        const int16_t *restrict q3t = qbase3 + (size_t)t * (size_t)nr3 * (2 * BLM_TW);
        const float *restrict s1t = sbase1 + (size_t)t * (size_t)nr1;
        const float *restrict s2t = sbase2 + (size_t)t * (size_t)nr2;
        const float *restrict s3t = sbase3 + (size_t)t * (size_t)nr3;

        for (int64_t sg = 0; sg < nsgrp4; ++sg) {
            double sc12[4];
            for (int p = 0; p < 4; ++p) {
                const int g = sgrp4[sg].pair_idx[p];
                const int r1 = gs1[g], r2 = gs2[g];
                sc12[p] = (double)s1t[r1] * (double)s2t[r2];
                unpack_bfp16_tile_unscaled(q1t + (size_t)r1 * (2 * BLM_TW), a1, b1);
                unpack_bfp16_tile_unscaled(q2t + (size_t)r2 * (2 * BLM_TW), a2, b2);
#pragma omp simd
                for (int i = 0; i < BLM_TW; ++i) {
                    Qr[p][i] = a1[i] * a2[i] - f12 * b1[i] * b2[i];
                    Qi[p][i] = f23 * a1[i] * b2[i] + f13 * b1[i] * a2[i];
                }
            }
            const int32_t off = sgrp4[sg].s_off, ns = sgrp4[sg].nshared;
            for (int k = 0; k < ns; ++k) {
                const int r3 = shared_r3[off + k];
                const double sc3 = (double)s3t[r3];
                if (sc3 == 0.0) continue;
                unpack_bfp16_tile_unscaled(q3t + (size_t)r3 * (2 * BLM_TW), a3, b3);
                const int32_t *restrict o4 = shared_out + (size_t)(off + k) * 4;
#if BLM_HAS_AVX2
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                for (int i = 0; i < BLM_TW; i += 8) {
                    __m256 wr = _mm256_load_ps(a3 + i), wi = _mm256_load_ps(b3 + i);
                    c0 = _mm256_fmadd_ps(wr, _mm256_load_ps(Qr[0] + i), _mm256_fnmadd_ps(wi, _mm256_load_ps(Qi[0] + i), c0));
                    c1 = _mm256_fmadd_ps(wr, _mm256_load_ps(Qr[1] + i), _mm256_fnmadd_ps(wi, _mm256_load_ps(Qi[1] + i), c1));
                    c2 = _mm256_fmadd_ps(wr, _mm256_load_ps(Qr[2] + i), _mm256_fnmadd_ps(wi, _mm256_load_ps(Qi[2] + i), c2));
                    c3 = _mm256_fmadd_ps(wr, _mm256_load_ps(Qr[3] + i), _mm256_fnmadd_ps(wi, _mm256_load_ps(Qi[3] + i), c3));
                }
                S[o4[0]] += hsum256_ps_to_f64(c0) * (sc12[0] * sc3);
                S[o4[1]] += hsum256_ps_to_f64(c1) * (sc12[1] * sc3);
                S[o4[2]] += hsum256_ps_to_f64(c2) * (sc12[2] * sc3);
                S[o4[3]] += hsum256_ps_to_f64(c3) * (sc12[3] * sc3);
#else
                float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp simd reduction(+ : c0, c1, c2, c3)
                for (int i = 0; i < BLM_TW; ++i) {
                    float wr = a3[i], wi = b3[i];
                    c0 += wr * Qr[0][i] - wi * Qi[0][i];
                    c1 += wr * Qr[1][i] - wi * Qi[1][i];
                    c2 += wr * Qr[2][i] - wi * Qi[2][i];
                    c3 += wr * Qr[3][i] - wi * Qi[3][i];
                }
                S[o4[0]] += (double)c0 * (sc12[0] * sc3);
                S[o4[1]] += (double)c1 * (sc12[1] * sc3);
                S[o4[2]] += (double)c2 * (sc12[2] * sc3);
                S[o4[3]] += (double)c3 * (sc12[3] * sc3);
#endif
            }
        }

        for (int64_t g = 0; g < ngrp; ++g) {
            int64_t j = rem_start[g];
            const int64_t je = rem_start[g + 1];
            if (j == je) continue;
            const int r1 = gs1[g], r2 = gs2[g];
            const double sc12 = (double)s1t[r1] * (double)s2t[r2];
            if (sc12 == 0.0) continue;
            unpack_bfp16_tile_unscaled(q1t + (size_t)r1 * (2 * BLM_TW), a1, b1);
            unpack_bfp16_tile_unscaled(q2t + (size_t)r2 * (2 * BLM_TW), a2, b2);
#pragma omp simd
            for (int i = 0; i < BLM_TW; ++i) {
                Qr[0][i] = a1[i] * a2[i] - f12 * b1[i] * b2[i];
                Qi[0][i] = f23 * a1[i] * b2[i] + f13 * b1[i] * a2[i];
            }
            for (; j < je; ++j) {
                const int r3 = rem_r3[j];
                const double sc3 = (double)s3t[r3];
                if (sc3 == 0.0) continue;
                unpack_bfp16_tile_unscaled(q3t + (size_t)r3 * (2 * BLM_TW), a3, b3);
#if BLM_HAS_AVX2
                __m256 c0 = _mm256_setzero_ps();
                for (int i = 0; i < BLM_TW; i += 8) {
                    c0 = _mm256_fmadd_ps(_mm256_load_ps(a3 + i), _mm256_load_ps(Qr[0] + i),
                                         _mm256_fnmadd_ps(_mm256_load_ps(b3 + i), _mm256_load_ps(Qi[0] + i), c0));
                }
                S[rem_out[j]] += hsum256_ps_to_f64(c0) * (sc12 * sc3);
#else
                float c0 = 0;
#pragma omp simd reduction(+ : c0)
                for (int i = 0; i < BLM_TW; ++i) c0 += a3[i] * Qr[0][i] - b3[i] * Qi[0][i];
                S[rem_out[j]] += (double)c0 * (sc12 * sc3);
#endif
            }
        }
    }
}

/*---------------------------------------------------------------------------
 *  Double-Precision Tile-Major 2D Kernel (f64 exact reference mode)
 *-------------------------------------------------------------------------*/
static void kernel_tilemajor_f64(
    const double *restrict base1, int nr1,
    const double *restrict base2, int nr2,
    const double *restrict base3, int nr3,
    int64_t t_begin, int64_t t_end,
    int sg1, int sg2, int sg3, int mode_theory,
    int64_t ngrp, const int32_t *restrict gs1, const int32_t *restrict gs2,
    int64_t nsgrp4, const sgrp4_t *restrict sgrp4,
    const int32_t *restrict shared_r3, const int32_t *restrict shared_out,
    const int64_t *restrict rem_start, const int32_t *restrict rem_r3,
    const int32_t *restrict rem_out,
    double *restrict S)
{
    const double f12 = (double)(sg1 * sg2);
    const double f23 = (double)(sg2 * sg3);
    const double f13 = (double)(sg1 * sg3);
    double Qr[4][BLM_TW] __attribute__((aligned(64)));
    double Qi[4][BLM_TW] __attribute__((aligned(64)));

    for (int64_t t = t_begin; t < t_end; ++t) {
        const double *restrict p1t = base1 + (size_t)t * (size_t)nr1 * (2 * BLM_TW);
        const double *restrict p2t = base2 + (size_t)t * (size_t)nr2 * (2 * BLM_TW);
        const double *restrict p3t = base3 + (size_t)t * (size_t)nr3 * (2 * BLM_TW);

        for (int64_t sg = 0; sg < nsgrp4; ++sg) {
            for (int p = 0; p < 4; ++p) {
                const int g = sgrp4[sg].pair_idx[p];
                const double *restrict a1 = p1t + (size_t)gs1[g] * (2 * BLM_TW);
                const double *restrict b1 = a1 + BLM_TW;
                const double *restrict a2 = p2t + (size_t)gs2[g] * (2 * BLM_TW);
                const double *restrict b2 = a2 + BLM_TW;
                if (mode_theory) {
#pragma omp simd
                    for (int i = 0; i < BLM_TW; ++i) {
                        Qr[p][i] = a1[i] * a2[i];
                        Qi[p][i] = a1[i] * b2[i] + b1[i] * a2[i];
                    }
                } else {
#pragma omp simd
                    for (int i = 0; i < BLM_TW; ++i) {
                        Qr[p][i] = a1[i] * a2[i] - f12 * b1[i] * b2[i];
                        Qi[p][i] = f23 * a1[i] * b2[i] + f13 * b1[i] * a2[i];
                    }
                }
            }
            const int32_t off = sgrp4[sg].s_off, ns = sgrp4[sg].nshared;
            for (int k = 0; k < ns; ++k) {
                const double *restrict a3 = p3t + (size_t)shared_r3[off + k] * (2 * BLM_TW);
                const double *restrict b3 = a3 + BLM_TW;
                const int32_t *restrict o4 = shared_out + (size_t)(off + k) * 4;
                if (mode_theory) {
                    double c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp simd reduction(+ : c0, c1, c2, c3)
                    for (int i = 0; i < BLM_TW; ++i) {
                        double f3 = a3[i], g3 = b3[i];
                        c0 += g3 * Qr[0][i] + f3 * Qi[0][i];
                        c1 += g3 * Qr[1][i] + f3 * Qi[1][i];
                        c2 += g3 * Qr[2][i] + f3 * Qi[2][i];
                        c3 += g3 * Qr[3][i] + f3 * Qi[3][i];
                    }
                    S[o4[0]] += c0; S[o4[1]] += c1; S[o4[2]] += c2; S[o4[3]] += c3;
                } else {
#if BLM_HAS_AVX2
                    /* split real/imag accumulators: eight independent FMA chains */
                    __m256d c0 = _mm256_setzero_pd(), c1 = c0, c2 = c0, c3 = c0;
                    __m256d d0 = c0, d1 = c0, d2 = c0, d3 = c0;
                    for (int i = 0; i < BLM_TW; i += 4) {
                        __m256d wr = _mm256_load_pd(a3 + i), wi = _mm256_load_pd(b3 + i);
                        c0 = _mm256_fmadd_pd(wr, _mm256_load_pd(Qr[0] + i), c0);
                        d0 = _mm256_fmadd_pd(wi, _mm256_load_pd(Qi[0] + i), d0);
                        c1 = _mm256_fmadd_pd(wr, _mm256_load_pd(Qr[1] + i), c1);
                        d1 = _mm256_fmadd_pd(wi, _mm256_load_pd(Qi[1] + i), d1);
                        c2 = _mm256_fmadd_pd(wr, _mm256_load_pd(Qr[2] + i), c2);
                        d2 = _mm256_fmadd_pd(wi, _mm256_load_pd(Qi[2] + i), d2);
                        c3 = _mm256_fmadd_pd(wr, _mm256_load_pd(Qr[3] + i), c3);
                        d3 = _mm256_fmadd_pd(wi, _mm256_load_pd(Qi[3] + i), d3);
                    }
                    S[o4[0]] += hsum256_pd(_mm256_sub_pd(c0, d0)); S[o4[1]] += hsum256_pd(_mm256_sub_pd(c1, d1));
                    S[o4[2]] += hsum256_pd(_mm256_sub_pd(c2, d2)); S[o4[3]] += hsum256_pd(_mm256_sub_pd(c3, d3));
#else
                    double c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma omp simd reduction(+ : c0, c1, c2, c3)
                    for (int i = 0; i < BLM_TW; ++i) {
                        double wr = a3[i], wi = b3[i];
                        c0 += wr * Qr[0][i] - wi * Qi[0][i];
                        c1 += wr * Qr[1][i] - wi * Qi[1][i];
                        c2 += wr * Qr[2][i] - wi * Qi[2][i];
                        c3 += wr * Qr[3][i] - wi * Qi[3][i];
                    }
                    S[o4[0]] += c0; S[o4[1]] += c1; S[o4[2]] += c2; S[o4[3]] += c3;
#endif
                }
            }
        }

        for (int64_t g = 0; g < ngrp; ++g) {
            int64_t j = rem_start[g];
            const int64_t je = rem_start[g + 1];
            if (j == je) continue;
            const double *restrict a1 = p1t + (size_t)gs1[g] * (2 * BLM_TW);
            const double *restrict b1 = a1 + BLM_TW;
            const double *restrict a2 = p2t + (size_t)gs2[g] * (2 * BLM_TW);
            const double *restrict b2 = a2 + BLM_TW;
            if (mode_theory) {
#pragma omp simd
                for (int i = 0; i < BLM_TW; ++i) {
                    Qr[0][i] = a1[i] * a2[i];
                    Qi[0][i] = a1[i] * b2[i] + b1[i] * a2[i];
                }
#if BLM_HAS_AVX2
                /* 1 pair x 4 singles: theory corner 3 holds (Df3, Dg3); sum = g3*Qr + f3*Qi */
                for (; j + 4 <= je; j += 4) {
                    const double *restrict a30 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const double *restrict a31 = p3t + (size_t)rem_r3[j + 1] * (2 * BLM_TW);
                    const double *restrict a32 = p3t + (size_t)rem_r3[j + 2] * (2 * BLM_TW);
                    const double *restrict a33 = p3t + (size_t)rem_r3[j + 3] * (2 * BLM_TW);
                    __m256d r0 = _mm256_setzero_pd(), r1 = r0, r2 = r0, r3 = r0;
                    __m256d m0 = r0, m1 = r0, m2 = r0, m3 = r0;
                    for (int i = 0; i < BLM_TW; i += 4) {
                        const __m256d qr = _mm256_load_pd(Qr[0] + i), qi = _mm256_load_pd(Qi[0] + i);
                        r0 = _mm256_fmadd_pd(_mm256_load_pd(a30 + BLM_TW + i), qr, r0);
                        m0 = _mm256_fmadd_pd(_mm256_load_pd(a30 + i), qi, m0);
                        r1 = _mm256_fmadd_pd(_mm256_load_pd(a31 + BLM_TW + i), qr, r1);
                        m1 = _mm256_fmadd_pd(_mm256_load_pd(a31 + i), qi, m1);
                        r2 = _mm256_fmadd_pd(_mm256_load_pd(a32 + BLM_TW + i), qr, r2);
                        m2 = _mm256_fmadd_pd(_mm256_load_pd(a32 + i), qi, m2);
                        r3 = _mm256_fmadd_pd(_mm256_load_pd(a33 + BLM_TW + i), qr, r3);
                        m3 = _mm256_fmadd_pd(_mm256_load_pd(a33 + i), qi, m3);
                    }
                    S[rem_out[j]] += hsum256_pd(_mm256_add_pd(r0, m0));
                    S[rem_out[j + 1]] += hsum256_pd(_mm256_add_pd(r1, m1));
                    S[rem_out[j + 2]] += hsum256_pd(_mm256_add_pd(r2, m2));
                    S[rem_out[j + 3]] += hsum256_pd(_mm256_add_pd(r3, m3));
                }
#endif
                for (; j < je; ++j) {
                    const double *restrict a3 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const double *restrict b3 = a3 + BLM_TW;
                    double c0 = 0.0;
#pragma omp simd reduction(+ : c0)
                    for (int i = 0; i < BLM_TW; ++i) c0 += b3[i] * Qr[0][i] + a3[i] * Qi[0][i];
                    S[rem_out[j]] += c0;
                }
            } else {
#pragma omp simd
                for (int i = 0; i < BLM_TW; ++i) {
                    Qr[0][i] = a1[i] * a2[i] - f12 * b1[i] * b2[i];
                    Qi[0][i] = f23 * a1[i] * b2[i] + f13 * b1[i] * a2[i];
                }
#if BLM_HAS_AVX2
                /* 1 pair x 4 singles with split real/imag accumulators (8 independent chains) */
                for (; j + 4 <= je; j += 4) {
                    const double *restrict a30 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const double *restrict a31 = p3t + (size_t)rem_r3[j + 1] * (2 * BLM_TW);
                    const double *restrict a32 = p3t + (size_t)rem_r3[j + 2] * (2 * BLM_TW);
                    const double *restrict a33 = p3t + (size_t)rem_r3[j + 3] * (2 * BLM_TW);
                    __m256d r0 = _mm256_setzero_pd(), r1 = r0, r2 = r0, r3 = r0;
                    __m256d m0 = r0, m1 = r0, m2 = r0, m3 = r0;
                    for (int i = 0; i < BLM_TW; i += 4) {
                        const __m256d qr = _mm256_load_pd(Qr[0] + i), qi = _mm256_load_pd(Qi[0] + i);
                        r0 = _mm256_fmadd_pd(_mm256_load_pd(a30 + i), qr, r0);
                        m0 = _mm256_fmadd_pd(_mm256_load_pd(a30 + BLM_TW + i), qi, m0);
                        r1 = _mm256_fmadd_pd(_mm256_load_pd(a31 + i), qr, r1);
                        m1 = _mm256_fmadd_pd(_mm256_load_pd(a31 + BLM_TW + i), qi, m1);
                        r2 = _mm256_fmadd_pd(_mm256_load_pd(a32 + i), qr, r2);
                        m2 = _mm256_fmadd_pd(_mm256_load_pd(a32 + BLM_TW + i), qi, m2);
                        r3 = _mm256_fmadd_pd(_mm256_load_pd(a33 + i), qr, r3);
                        m3 = _mm256_fmadd_pd(_mm256_load_pd(a33 + BLM_TW + i), qi, m3);
                    }
                    S[rem_out[j]] += hsum256_pd(_mm256_sub_pd(r0, m0));
                    S[rem_out[j + 1]] += hsum256_pd(_mm256_sub_pd(r1, m1));
                    S[rem_out[j + 2]] += hsum256_pd(_mm256_sub_pd(r2, m2));
                    S[rem_out[j + 3]] += hsum256_pd(_mm256_sub_pd(r3, m3));
                }
#endif
                for (; j < je; ++j) {
                    const double *restrict a3 = p3t + (size_t)rem_r3[j] * (2 * BLM_TW);
                    const double *restrict b3 = a3 + BLM_TW;
                    double c0 = 0.0;
#pragma omp simd reduction(+ : c0)
                    for (int i = 0; i < BLM_TW; ++i) c0 += a3[i] * Qr[0][i] - b3[i] * Qi[0][i];
                    S[rem_out[j]] += c0;
                }
            }
        }
    }
}

#endif /* BEAM_SIMD_INC */
