/*===========================================================================
 *  beam_core.c: High-performance C/SIMD/OpenMP engine for the angular
 *  multipoles B_l^m(k1, mu, t) of the redshift-space bispectrum
 *  (Gill & Bharadwaj, Phys. Rev. D 111, 043507, 2025).
 *
 *  Key architectural advances over BARBIE2:
 *   1. Dual libfftw3f (float32 AVX2) + libfftw3 (float64) + c2r real plans
 *      and persistent FFTW wisdom import/export.
 *   2. Shared read-only per-level tile-major pool [p][tile][r][re_64, im_64]
 *      eliminating 60x-170x redundant ring FFTs, power-of-2 cache-set conflict
 *      misses, and nested OpenMP barriers.
 *   3. Adaptive 3-tier memory engine:
 *        Tier 1: Uncompressed shared f32/f64 pool in RAM (or mmap scratch)
 *        Tier 2: 2x Tile Block-Floating-Point (bfp16) compressed RAM pool
 *        Tier 3: 3-Block Gray-code Plane-Window RAM Cache (zero disk I/O)
 *   4. 2D register-blocked (4-pair x 3-single) AVX2+FMA micro-kernel via O(N)
 *      sorted 4-way r3 intersection.
 *   5. Streaming 3D field -> ring-coefficient extractor (eliminating the
 *      multi-GB full-plane intermediate buffer).
 *   6. Single-pass real (Df, Dg) exact binned theory kernel (6x faster and
 *      immune to (f+g)^3 - (f-g)^3 float32 cancellation at extreme P(k)).
 *   7. O(1) orbit weights, plane-ring kmax pruning, unrolled lmax=6 harmonics,
 *      LPT heaviest-first dynamic task queue, and lock-free bin reduction.
 *===========================================================================*/
#define _POSIX_C_SOURCE 200809L
#include <complex.h>
#include <errno.h>
#include <fcntl.h>
#include <fftw3.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#else
static double omp_get_wtime(void) { return 0.0; }
static int omp_get_thread_num(void) { return 0; }
static int omp_get_max_threads(void) { return 1; }
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef double complex cplx64;
typedef float complex cplx32;

#define BLM_LMAX 16
#define BLM_NLM_MAX ((BLM_LMAX / 2 + 1) * (BLM_LMAX / 2 + 1))
#define BLM_TW 64

static inline int64_t pad_tw(int64_t n) { return (n + BLM_TW - 1) / BLM_TW * BLM_TW; }

#include "beam_simd.inc"

int blm_version(void) { return 200; }
int blm_max_threads(void) { return omp_get_max_threads(); }
int blm_has_avx2(void) { return BLM_HAS_AVX2; }

/* Aligned 64-byte allocator (portable wrapper) */
static void *alloc_aligned64(size_t nbytes)
{
    if (nbytes == 0) nbytes = 64;
    nbytes = (nbytes + 63) & ~(size_t)63;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, nbytes) != 0) return NULL;
    return ptr;
}

/* Optional mmap-backed temporary anonymous/file buffer for low_ram_disk mode */
typedef struct {
    void *ptr;
    size_t len;
    int is_mmap;
    int fd;
} mem_blk_t;

static int mem_blk_alloc(mem_blk_t *m, size_t nbytes, const char *scratch_dir)
{
    memset(m, 0, sizeof *m);
    m->fd = -1;
    if (nbytes == 0) nbytes = 64;
    nbytes = (nbytes + 63) & ~(size_t)63;
    if (scratch_dir && scratch_dir[0] != '\0') {
        char tmpl[1024];
        int n = snprintf(tmpl, sizeof tmpl, "%s/beam_pool_XXXXXX", scratch_dir);
        if (n > 0 && (size_t)n < sizeof tmpl) {
            int fd = mkstemp(tmpl);
            if (fd >= 0) {
                unlink(tmpl); /* auto-deleted by kernel on close/exit */
                if (ftruncate(fd, (off_t)nbytes) == 0) {
                    void *p = mmap(NULL, nbytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                    if (p != MAP_FAILED) {
                        m->ptr = p;
                        m->len = nbytes;
                        m->is_mmap = 1;
                        m->fd = fd;
                        return 0;
                    }
                }
                close(fd);
            }
        }
    }
    m->ptr = alloc_aligned64(nbytes);
    if (!m->ptr) return -1;
    m->len = nbytes;
    m->is_mmap = 0;
    return 0;
}

static void mem_blk_free(mem_blk_t *m)
{
    if (!m->ptr) return;
    if (m->is_mmap) {
        munmap(m->ptr, m->len);
        if (m->fd >= 0) close(m->fd);
    } else {
        free(m->ptr);
    }
    memset(m, 0, sizeof *m);
    m->fd = -1;
}

/*---------------------------------------------------------------------------
 *  FFTW Wisdom Persistence
 *-------------------------------------------------------------------------*/
int blm_import_wisdom(const char *path_f32, const char *path_f64)
{
    int ok = 0;
    if (path_f32 && path_f32[0]) ok |= fftwf_import_wisdom_from_filename(path_f32);
    if (path_f64 && path_f64[0]) ok |= fftw_import_wisdom_from_filename(path_f64);
    return ok;
}

int blm_export_wisdom(const char *path_f32, const char *path_f64)
{
    int ok = 1;
    if (path_f32 && path_f32[0]) ok &= fftwf_export_wisdom_to_filename(path_f32);
    if (path_f64 && path_f64[0]) ok &= fftw_export_wisdom_to_filename(path_f64);
    return ok;
}

/*---------------------------------------------------------------------------
 *  Part A1. Full plane 3D FFT (used by power_spectrum & fft_planes)
 *           Fixed thread-local buffer reuse and complete OOM cleanup.
 *-------------------------------------------------------------------------*/
int blm_fft_planes(const void *field, int is_f32, int64_t n1, int64_t n2,
                   int64_t n3, int p0, int p1, cplx64 *A, int nthreads)
{
    if (p0 < 0 || p1 < p0 || p1 > n3 / 2) return -1;
    const int64_t nc = n3 / 2 + 1, np = p1 - p0 + 1;
    if (nthreads < 1) nthreads = omp_get_max_threads();
    double *in0 = fftw_malloc(sizeof(double) * (size_t)(n2 * n3));
    cplx64 *out0 = fftw_malloc(sizeof(cplx64) * (size_t)(n2 * nc));
    cplx64 *pl0 = fftw_malloc(sizeof(cplx64) * (size_t)(n1 * n2));
    if (!in0 || !out0 || !pl0) {
        if (in0) fftw_free(in0);
        if (out0) fftw_free(out0);
        if (pl0) fftw_free(pl0);
        return -2;
    }
    int n3i = (int)n3;
    fftw_plan pz = fftw_plan_many_dft_r2c(1, &n3i, (int)n2, in0, NULL, 1, n3i,
                                          (fftw_complex *)out0, NULL, 1, (int)nc, FFTW_ESTIMATE);
    fftw_plan pxy = fftw_plan_dft_2d((int)n1, (int)n2, (fftw_complex *)pl0,
                                     (fftw_complex *)pl0, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_free(in0);
    fftw_free(out0);
    fftw_free(pl0);
    if (!pz || !pxy) {
        if (pz) fftw_destroy_plan(pz);
        if (pxy) fftw_destroy_plan(pxy);
        return -3;
    }

    int err = 0;
#pragma omp parallel num_threads(nthreads)
    {
        double *in = fftw_malloc(sizeof(double) * (size_t)(n2 * n3));
        cplx64 *out = fftw_malloc(sizeof(cplx64) * (size_t)(n2 * nc));
        if (!in || !out) {
#pragma omp atomic write
            err = 1;
        }
#pragma omp barrier
        if (!err) {
#pragma omp for schedule(static)
            for (int64_t ix = 0; ix < n1; ++ix) {
                if (is_f32) {
                    const float *src = (const float *)field + ix * n2 * n3;
                    for (int64_t i = 0; i < n2 * n3; ++i) in[i] = (double)src[i];
                } else {
                    memcpy(in, (const double *)field + ix * n2 * n3,
                           sizeof(double) * (size_t)(n2 * n3));
                }
                fftw_execute_dft_r2c(pz, in, (fftw_complex *)out);
                for (int64_t iy = 0; iy < n2; ++iy) {
                    const cplx64 *o = out + iy * nc + p0;
                    for (int64_t p = 0; p < np; ++p)
                        A[(p * n1 + ix) * n2 + iy] = o[p];
                }
            }
        }
        if (in) fftw_free(in);
        if (out) fftw_free(out);
    }

    if (!err) {
#pragma omp parallel num_threads(nthreads)
        {
            cplx64 *tmp = fftw_malloc(sizeof(cplx64) * (size_t)(n1 * n2));
            if (!tmp) {
#pragma omp atomic write
                err = 1;
            }
#pragma omp barrier
            if (!err) {
#pragma omp for schedule(static)
                for (int64_t p = 0; p < np; ++p) {
                    memcpy(tmp, A + p * n1 * n2, sizeof(cplx64) * (size_t)(n1 * n2));
                    fftw_execute_dft(pxy, (fftw_complex *)tmp, (fftw_complex *)tmp);
                    memcpy(A + p * n1 * n2, tmp, sizeof(cplx64) * (size_t)(n1 * n2));
                }
            }
            if (tmp) fftw_free(tmp);
        }
    }
    fftw_destroy_plan(pz);
    fftw_destroy_plan(pxy);
    return err ? -2 : 0;
}

/*---------------------------------------------------------------------------
 *  Part A2. Streaming Direct Ring-Coefficient Extractor (`blm_extract_coefs`)
 *
 *  Extracts `coef[p * nmode + j] = F(ux[j] % n1, uy[j] % n2, p)` for
 *  `0 <= p <= pmax` using single-precision FFTW3f when `out_f32 == 1` (2x
 *  faster and 2x smaller) or double-precision FFTW3 when `out_f32 == 0`,
 *  batching planes so transient plane memory never exceeds `max_plane_bytes`!
 *-------------------------------------------------------------------------*/
#ifndef BLM_EXTRACT_IY_TILE
#define BLM_EXTRACT_IY_TILE 32
#endif
#ifndef BLM_EXTRACT_P_TILE
#define BLM_EXTRACT_P_TILE 8
#endif
int blm_extract_coefs(const void *field, int field_is_f32, int64_t n1, int64_t n2,
                      int64_t n3, int pmax, int64_t nmode, const int32_t *ux,
                      const int32_t *uy, int out_f32, void *coef_out,
                      int64_t max_plane_bytes, int nthreads)
{
    if (pmax < 0 || pmax > n3 / 2) return -1;
    if (nthreads < 1) nthreads = omp_get_max_threads();

    /* Precompute wrapped positive indices once */
    int64_t *flat_xy = malloc(sizeof(int64_t) * (size_t)(nmode > 0 ? nmode : 1));
    if (!flat_xy) return -2;
    for (int64_t j = 0; j < nmode; ++j) {
        int64_t ix = ux[j] % n1; if (ix < 0) ix += n1;
        int64_t iy = uy[j] % n2; if (iy < 0) iy += n2;
        flat_xy[j] = ix * n2 + iy;
    }

    const int64_t nc = n3 / 2 + 1;
    const int64_t total_p = (int64_t)pmax + 1;
    const size_t csz = out_f32 ? sizeof(cplx32) : sizeof(cplx64);
    const size_t one_plane_bytes = csz * (size_t)(n1 * n2);
    int64_t batch_p = total_p;
    if (max_plane_bytes > 0) {
        batch_p = max_plane_bytes / (int64_t)one_plane_bytes;
        if (batch_p < 1) batch_p = 1;
        if (batch_p > total_p) batch_p = total_p;
    }

    int err = 0;
    if (out_f32) {
        float *in0 = fftwf_malloc(sizeof(float) * (size_t)(n2 * n3));
        cplx32 *out0 = fftwf_malloc(sizeof(cplx32) * (size_t)(n2 * nc));
        cplx32 *pl0 = fftwf_malloc(sizeof(cplx32) * (size_t)(n1 * n2));
        cplx32 *slab = fftwf_malloc(sizeof(cplx32) * (size_t)(batch_p * n1 * n2));
        if (!in0 || !out0 || !pl0 || !slab) {
            if (in0) fftwf_free(in0);
            if (out0) fftwf_free(out0);
            if (pl0) fftwf_free(pl0);
            if (slab) fftwf_free(slab);
            free(flat_xy);
            return -2;
        }
        int n3i = (int)n3;
        fftwf_plan pz = fftwf_plan_many_dft_r2c(1, &n3i, (int)n2, in0, NULL, 1, n3i,
                                                (fftwf_complex *)out0, NULL, 1, (int)nc, FFTW_ESTIMATE);
        fftwf_plan pxy = fftwf_plan_dft_2d((int)n1, (int)n2, (fftwf_complex *)pl0,
                                           (fftwf_complex *)pl0, FFTW_FORWARD, FFTW_ESTIMATE);
        fftwf_free(in0);
        fftwf_free(out0);
        fftwf_free(pl0);
        if (!pz || !pxy) {
            if (pz) fftwf_destroy_plan(pz);
            if (pxy) fftwf_destroy_plan(pxy);
            fftwf_free(slab);
            free(flat_xy);
            return -3;
        }

        cplx32 *dst_all = (cplx32 *)coef_out;
        for (int64_t p0 = 0; p0 < total_p && !err; p0 += batch_p) {
            const int64_t np = (p0 + batch_p <= total_p) ? batch_p : (total_p - p0);
#pragma omp parallel num_threads(nthreads)
            {
                float *in = fftwf_malloc(sizeof(float) * (size_t)(n2 * n3));
                cplx32 *out = fftwf_malloc(sizeof(cplx32) * (size_t)(n2 * nc));
                if (!in || !out) {
#pragma omp atomic write
                    err = 1;
                }
#pragma omp barrier
                if (!err) {
#pragma omp for schedule(static)
                    for (int64_t ix = 0; ix < n1; ++ix) {
                        if (field_is_f32) {
                            memcpy(in, (const float *)field + ix * n2 * n3,
                                   sizeof(float) * (size_t)(n2 * n3));
                        } else {
                            const double *src = (const double *)field + ix * n2 * n3;
                            for (int64_t i = 0; i < n2 * n3; ++i) in[i] = (float)src[i];
                        }
                        fftwf_execute_dft_r2c(pz, in, (fftwf_complex *)out);
                        /* Bounded transpose: complete contiguous destination
                         * cache lines while keeping a few plane pages active. */
                        for (int64_t pb = 0; pb < np; pb += BLM_EXTRACT_P_TILE) {
                            const int64_t pe = pb + BLM_EXTRACT_P_TILE < np ? pb + BLM_EXTRACT_P_TILE : np;
                            for (int64_t yb = 0; yb < n2; yb += BLM_EXTRACT_IY_TILE) {
                                const int64_t ye = yb + BLM_EXTRACT_IY_TILE < n2 ? yb + BLM_EXTRACT_IY_TILE : n2;
                                for (int64_t p = pb; p < pe; ++p) {
                                    cplx32 *dst = slab + (p * n1 + ix) * n2;
                                    const cplx32 *o = out + p0 + p;
#pragma omp simd
                                    for (int64_t iy = yb; iy < ye; ++iy)
                                        dst[iy] = o[iy * nc];
                                }
                            }
                        }
                    }
                }
                if (in) fftwf_free(in);
                if (out) fftwf_free(out);
            }
            if (!err) {
#pragma omp parallel for schedule(static) num_threads(nthreads)
                for (int64_t p = 0; p < np; ++p) {
                    cplx32 *pl = slab + p * n1 * n2;
                    fftwf_execute_dft(pxy, (fftwf_complex *)pl, (fftwf_complex *)pl);
                    cplx32 *cdst = dst_all + (p0 + p) * nmode;
                    for (int64_t j = 0; j < nmode; ++j) cdst[j] = pl[flat_xy[j]];
                }
            }
        }
        fftwf_destroy_plan(pz);
        fftwf_destroy_plan(pxy);
        fftwf_free(slab);
    } else {
        double *in0 = fftw_malloc(sizeof(double) * (size_t)(n2 * n3));
        cplx64 *out0 = fftw_malloc(sizeof(cplx64) * (size_t)(n2 * nc));
        cplx64 *pl0 = fftw_malloc(sizeof(cplx64) * (size_t)(n1 * n2));
        cplx64 *slab = fftw_malloc(sizeof(cplx64) * (size_t)(batch_p * n1 * n2));
        if (!in0 || !out0 || !pl0 || !slab) {
            if (in0) fftw_free(in0);
            if (out0) fftw_free(out0);
            if (pl0) fftw_free(pl0);
            if (slab) fftw_free(slab);
            free(flat_xy);
            return -2;
        }
        int n3i = (int)n3;
        fftw_plan pz = fftw_plan_many_dft_r2c(1, &n3i, (int)n2, in0, NULL, 1, n3i,
                                              (fftw_complex *)out0, NULL, 1, (int)nc, FFTW_ESTIMATE);
        fftw_plan pxy = fftw_plan_dft_2d((int)n1, (int)n2, (fftw_complex *)pl0,
                                         (fftw_complex *)pl0, FFTW_FORWARD, FFTW_ESTIMATE);
        fftw_free(in0);
        fftw_free(out0);
        fftw_free(pl0);
        if (!pz || !pxy) {
            if (pz) fftw_destroy_plan(pz);
            if (pxy) fftw_destroy_plan(pxy);
            fftw_free(slab);
            free(flat_xy);
            return -3;
        }

        cplx64 *dst_all = (cplx64 *)coef_out;
        for (int64_t p0 = 0; p0 < total_p && !err; p0 += batch_p) {
            const int64_t np = (p0 + batch_p <= total_p) ? batch_p : (total_p - p0);
#pragma omp parallel num_threads(nthreads)
            {
                double *in = fftw_malloc(sizeof(double) * (size_t)(n2 * n3));
                cplx64 *out = fftw_malloc(sizeof(cplx64) * (size_t)(n2 * nc));
                if (!in || !out) {
#pragma omp atomic write
                    err = 1;
                }
#pragma omp barrier
                if (!err) {
#pragma omp for schedule(static)
                    for (int64_t ix = 0; ix < n1; ++ix) {
                        if (field_is_f32) {
                            const float *src = (const float *)field + ix * n2 * n3;
                            for (int64_t i = 0; i < n2 * n3; ++i) in[i] = (double)src[i];
                        } else {
                            memcpy(in, (const double *)field + ix * n2 * n3,
                                   sizeof(double) * (size_t)(n2 * n3));
                        }
                        fftw_execute_dft_r2c(pz, in, (fftw_complex *)out);
                        /* Bounded transpose: complete contiguous destination
                         * cache lines while keeping a few plane pages active. */
                        for (int64_t pb = 0; pb < np; pb += BLM_EXTRACT_P_TILE) {
                            const int64_t pe = pb + BLM_EXTRACT_P_TILE < np ? pb + BLM_EXTRACT_P_TILE : np;
                            for (int64_t yb = 0; yb < n2; yb += BLM_EXTRACT_IY_TILE) {
                                const int64_t ye = yb + BLM_EXTRACT_IY_TILE < n2 ? yb + BLM_EXTRACT_IY_TILE : n2;
                                for (int64_t p = pb; p < pe; ++p) {
                                    cplx64 *dst = slab + (p * n1 + ix) * n2;
                                    const cplx64 *o = out + p0 + p;
#pragma omp simd
                                    for (int64_t iy = yb; iy < ye; ++iy)
                                        dst[iy] = o[iy * nc];
                                }
                            }
                        }
                    }
                }
                if (in) fftw_free(in);
                if (out) fftw_free(out);
            }
            if (!err) {
#pragma omp parallel for schedule(static) num_threads(nthreads)
                for (int64_t p = 0; p < np; ++p) {
                    cplx64 *pl = slab + p * n1 * n2;
                    fftw_execute_dft(pxy, (fftw_complex *)pl, (fftw_complex *)pl);
                    cplx64 *cdst = dst_all + (p0 + p) * nmode;
                    for (int64_t j = 0; j < nmode; ++j) cdst[j] = pl[flat_xy[j]];
                }
            }
        }
        fftw_destroy_plan(pz);
        fftw_destroy_plan(pxy);
        fftw_free(slab);
    }

    free(flat_xy);
    return err ? -2 : 0;
}

/*---------------------------------------------------------------------------
 *  Part B. Power-spectrum multipoles P_0, P_2, P_4 + discrete 3x3 Legendre
 *          coupling matrix accumulators (eliminates low-k/corner leakage).
 *-------------------------------------------------------------------------*/
/* Bin lookup with half-open bins [e[i], e[i+1]).
 *
 * Lattice triangles often have a shape or size exactly on a bin edge (t = 2/3,
 * mu = 3/4, k1 = integer, ...). Computed in floating point such a value lands
 * an ulp or two on either side of the edge, and which side depends on the
 * operation order and on FMA contraction, i.e. on the compiler and CPU. A value
 * within BLM_EDGE_TOL (relative) of an edge is therefore treated as lying on
 * the edge, and the exact-arithmetic rule applies: it belongs to the bin that
 * starts there; on the top edge it is outside the range. Distinct lattice
 * values differ by many orders of magnitude more than this tolerance. */
#define BLM_EDGE_TOL 1e-12
static inline int find_bin(const double *e, int n, double v)
{
    if (!(v == v)) return -1;
    const double tol = BLM_EDGE_TOL * fmax(1.0, fabs(v));
    if (v < e[0] - tol || v >= e[n] - tol) return -1;
    if (v < e[0]) return 0;
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (v >= e[mid]) lo = mid;
        else hi = mid;
    }
    if (e[lo + 1] - v <= tol) ++lo;   /* on the upper edge of bin lo */
    return lo < n ? lo : -1;
}

/* Fixed sub-range inclusive binning: tolerance on the upper edge ONLY when
 * `incl_hi != 0` (i.e. at the physical boundary 1.0), and on the lower edge
 * ONLY when `incl_lo != 0` (at physical boundary 0.5), preventing interior
 * rational lattice values (e.g. mu = 0.75) from double-counting on sub-ranges. */
static inline int find_bin_incl_ex(const double *e, int n, double v, int incl_lo, int incl_hi)
{
    const double tol = 1e-10;
    const double etol = BLM_EDGE_TOL * fmax(1.0, fabs(v));
    if (v >= e[n] - etol) {
        if (incl_hi && v <= e[n] + tol) return n - 1;
        return -1;
    }
    if (v < e[0] - etol) {
        if (incl_lo && v >= e[0] - tol) return 0;
        return -1;
    }
    return find_bin(e, n, v);
}

int blm_power_accum(const cplx64 *A, int64_t n1, int64_t n2, int64_t n3, int p0,
                    int p1, double L1, double L2, double L3, int nb,
                    const double *kedges, double *sums, double *ksum,
                    double *cnt, double *leg_mat, int nthreads)
{
    const double tp = 2.0 * M_PI, V = L1 * L2 * L3;
    const double ntot = (double)n1 * (double)n2 * (double)n3;
    const double norm = V / (ntot * ntot);
    if (nthreads < 1) nthreads = omp_get_max_threads();
    int err = 0;
#pragma omp parallel num_threads(nthreads)
    {
        /* 10 slots per bin: P0, P2, P4, ksum, cnt, sum(L2), sum(L4), sum(L2^2), sum(L2*L4), sum(L4^2) */
        double *ls = calloc((size_t)nb * 10, sizeof(double));
        if (!ls) {
#pragma omp atomic write
            err = 1;
        }
#pragma omp barrier
        if (!err) {
#pragma omp for schedule(dynamic, 1) nowait
            for (int p = p0; p <= p1; ++p) {
                const double kz = tp * p / L3;
                const double mult = (p == 0 || (n3 % 2 == 0 && p == n3 / 2)) ? 1.0 : 2.0;
                const cplx64 *pl = A + (int64_t)(p - p0) * n1 * n2;
                for (int64_t ix = 0; ix < n1; ++ix) {
                    const double kx = tp * (double)((ix > n1 / 2) ? ix - n1 : ix) / L1;
                    for (int64_t iy = 0; iy < n2; ++iy) {
                        const double ky = tp * (double)((iy > n2 / 2) ? iy - n2 : iy) / L2;
                        const double k2 = kx * kx + ky * ky + kz * kz;
                        if (k2 <= 0.0) continue;
                        const double k = sqrt(k2);
                        const int b = find_bin(kedges, nb, k);
                        if (b < 0) continue;
                        const cplx64 f = pl[ix * n2 + iy];
                        const double pw = mult * norm * (creal(f) * creal(f) + cimag(f) * cimag(f));
                        const double m2 = kz * kz / k2;
                        const double L2v = 0.5 * (3.0 * m2 - 1.0);
                        const double L4v = 0.125 * (35.0 * m2 * m2 - 30.0 * m2 + 3.0);
                        double *dst = ls + b * 10;
                        dst[0] += pw;
                        dst[1] += pw * 5.0 * L2v;
                        dst[2] += pw * 9.0 * L4v;
                        dst[3] += mult * k;
                        dst[4] += mult;
                        dst[5] += mult * L2v;
                        dst[6] += mult * L4v;
                        dst[7] += mult * L2v * L2v;
                        dst[8] += mult * L2v * L4v;
                        dst[9] += mult * L4v * L4v;
                    }
                }
            }
#pragma omp critical(blm_power)
            for (int b = 0; b < nb; ++b) {
                const double *src = ls + b * 10;
                sums[b * 3 + 0] += src[0];
                sums[b * 3 + 1] += src[1];
                sums[b * 3 + 2] += src[2];
                ksum[b] += src[3];
                cnt[b] += src[4];
                if (leg_mat) {
                    for (int q = 0; q < 5; ++q) leg_mat[b * 5 + q] += src[5 + q];
                }
            }
        }
        if (ls) free(ls);
    }
    return err ? -2 : 0;
}

/*---------------------------------------------------------------------------
 *  Part C. Thread-safe Spherical Harmonics + Unrolled lmax=6 Fast Path
 *-------------------------------------------------------------------------*/
static double ylm_a[BLM_LMAX + 1][BLM_LMAX + 1];
static double ylm_b[BLM_LMAX + 1][BLM_LMAX + 1];
static double ylm_c[BLM_LMAX + 1];
static pthread_once_t ylm_once = PTHREAD_ONCE_INIT;

static void ylm_init_impl(void)
{
    for (int m = 0; m <= BLM_LMAX; ++m) {
        ylm_c[m] = (m > 0) ? -sqrt((2.0 * m + 1.0) / (2.0 * m)) : 1.0;
        for (int l = m + 1; l <= BLM_LMAX; ++l) {
            ylm_a[l][m] = sqrt((4.0 * l * l - 1.0) / ((double)l * l - (double)m * m));
            ylm_b[l][m] = sqrt((((double)l - 1.0) * (l - 1.0) - (double)m * m) /
                               (4.0 * (l - 1.0) * (l - 1.0) - 1.0));
        }
    }
}

static inline void ylm_ensure_init(void)
{
    pthread_once(&ylm_once, ylm_init_impl);
}

static inline void ylm_eval_general(int lmax, double x, double sth, double cphi,
                                    double *restrict pb, double *restrict cm)
{
    double cosm[BLM_LMAX + 1];
    cosm[0] = 1.0;
    if (lmax >= 1) cosm[1] = cphi;
    for (int m = 2; m <= lmax; ++m) cosm[m] = 2.0 * cphi * cosm[m - 1] - cosm[m - 2];
    double pmm = 0.28209479177387814; /* sqrt(1/4pi) */
    for (int m = 0; m <= lmax; ++m) {
        if (m > 0) pmm *= ylm_c[m] * sth;
        double pl2 = 0.0, pl1 = pmm;
        if ((m & 1) == 0) {
            pb[(m / 2) * (m / 2) + m] = pmm;
            cm[(m / 2) * (m / 2) + m] = cosm[m];
        }
        for (int l = m + 1; l <= lmax; ++l) {
            const double pl = ylm_a[l][m] * (x * pl1 - ylm_b[l][m] * pl2);
            pl2 = pl1;
            pl1 = pl;
            if ((l & 1) == 0) {
                pb[(l / 2) * (l / 2) + m] = pl;
                cm[(l / 2) * (l / 2) + m] = cosm[m];
            }
        }
    }
}

/* Straight-line branchless unrolled evaluator for the standard 16 multipoles (lmax = 6) */
static inline void ylm_eval_l6_fast(double x, double sth, double cphi, int m0only,
                                    double *restrict yre, double *restrict y2)
{
    const double p00 = 0.28209479177387814;
    /* m = 0: l = 0, 2, 4, 6 */
    const double p10 = ylm_a[1][0] * x * p00;
    const double p20 = ylm_a[2][0] * (x * p10 - ylm_b[2][0] * p00);
    const double p30 = ylm_a[3][0] * (x * p20 - ylm_b[3][0] * p10);
    const double p40 = ylm_a[4][0] * (x * p30 - ylm_b[4][0] * p20);
    const double p50 = ylm_a[5][0] * (x * p40 - ylm_b[5][0] * p30);
    const double p60 = ylm_a[6][0] * (x * p50 - ylm_b[6][0] * p40);

    yre[0] = p00; y2[0] = p00 * p00;
    yre[1] = p20; y2[1] = p20 * p20;
    yre[4] = p40; y2[4] = p40 * p40;
    yre[9] = p60; y2[9] = p60 * p60;

    if (m0only) {
        yre[2] = 0.0; y2[2] = 0.0;
        yre[3] = 0.0; y2[3] = 0.0;
        for (int j = 5; j <= 8; ++j) { yre[j] = 0.0; y2[j] = 0.0; }
        for (int j = 10; j <= 15; ++j) { yre[j] = 0.0; y2[j] = 0.0; }
        return;
    }

    const double c1 = cphi;
    const double c2 = 2.0 * cphi * c1 - 1.0;
    const double c3 = 2.0 * cphi * c2 - c1;
    const double c4 = 2.0 * cphi * c3 - c2;
    const double c5 = 2.0 * cphi * c4 - c3;
    const double c6 = 2.0 * cphi * c5 - c4;

    /* m = 1: l = 2, 4, 6 -> indices 2, 5, 10 */
    const double p11 = p00 * ylm_c[1] * sth;
    const double p21 = ylm_a[2][1] * x * p11;
    const double p31 = ylm_a[3][1] * (x * p21 - ylm_b[3][1] * p11);
    const double p41 = ylm_a[4][1] * (x * p31 - ylm_b[4][1] * p21);
    const double p51 = ylm_a[5][1] * (x * p41 - ylm_b[5][1] * p31);
    const double p61 = ylm_a[6][1] * (x * p51 - ylm_b[6][1] * p41);
    yre[2] = p21 * c1;  y2[2] = p21 * p21;
    yre[5] = p41 * c1;  y2[5] = p41 * p41;
    yre[10] = p61 * c1; y2[10] = p61 * p61;

    /* m = 2: l = 2, 4, 6 -> indices 3, 6, 11 */
    const double p22 = p11 * ylm_c[2] * sth;
    const double p32 = ylm_a[3][2] * x * p22;
    const double p42 = ylm_a[4][2] * (x * p32 - ylm_b[4][2] * p22);
    const double p52 = ylm_a[5][2] * (x * p42 - ylm_b[5][2] * p32);
    const double p62 = ylm_a[6][2] * (x * p52 - ylm_b[6][2] * p42);
    yre[3] = p22 * c2;  y2[3] = p22 * p22;
    yre[6] = p42 * c2;  y2[6] = p42 * p42;
    yre[11] = p62 * c2; y2[11] = p62 * p62;

    /* m = 3: l = 4, 6 -> indices 7, 12 */
    const double p33 = p22 * ylm_c[3] * sth;
    const double p43 = ylm_a[4][3] * x * p33;
    const double p53 = ylm_a[5][3] * (x * p43 - ylm_b[5][3] * p33);
    const double p63 = ylm_a[6][3] * (x * p53 - ylm_b[6][3] * p43);
    yre[7] = p43 * c3;  y2[7] = p43 * p43;
    yre[12] = p63 * c3; y2[12] = p63 * p63;

    /* m = 4: l = 4, 6 -> indices 8, 13 */
    const double p44 = p33 * ylm_c[4] * sth;
    const double p54 = ylm_a[5][4] * x * p44;
    const double p64 = ylm_a[6][4] * (x * p54 - ylm_b[6][4] * p44);
    yre[8] = p44 * c4;  y2[8] = p44 * p44;
    yre[13] = p64 * c4; y2[13] = p64 * p64;

    /* m = 5: l = 6 -> index 14 */
    const double p55 = p44 * ylm_c[5] * sth;
    const double p65 = ylm_a[6][5] * x * p55;
    yre[14] = p65 * c5; y2[14] = p65 * p65;

    /* m = 6: l = 6 -> index 15 */
    const double p66 = p55 * ylm_c[6] * sth;
    yre[15] = p66 * c6; y2[15] = p66 * p66;
}

void blm_ylm(int lmax, int64_t n, const double *pz, const double *cphi,
             double *yre, double *y2)
{
    const int nlm = (lmax / 2 + 1) * (lmax / 2 + 1);
    double pb[BLM_NLM_MAX], cm[BLM_NLM_MAX];
    ylm_ensure_init();
    for (int64_t i = 0; i < n; ++i) {
        double s = sqrt(fmax(0.0, 1.0 - pz[i] * pz[i]));
        if (lmax == 6) {
            ylm_eval_l6_fast(pz[i], s, cphi[i], 0, yre + i * 16, y2 + i * 16);
        } else {
            ylm_eval_general(lmax, pz[i], s, cphi[i], pb, cm);
            for (int j = 0; j < nlm; ++j) {
                yre[i * nlm + j] = pb[j] * cm[j];
                y2[i * nlm + j] = pb[j] * pb[j];
            }
        }
    }
}

/*---------------------------------------------------------------------------
 *  Part D. O(1) Fast Orbit Weights & Configuration Geometry Evaluator
 *-------------------------------------------------------------------------*/
static inline int orbit_weight_fast(int a, int b, int c, int p1, int p2, int p3)
{
    /* Fast O(1) branch for strict r1 > r2 > r3 (> 92% of all triplets!) */
    if (a != b && b != c) {
        if (p1 > 0) return 12;
        if (p1 < 0) return 0;
        if (p2 > 0) return 12;
        if (p2 < 0) return 0;
        if (p3 > 0) return 12;
        if (p3 < 0) return 0;
        return 6;
    }
    static const int perms[6][3] = {{0, 1, 2}, {1, 0, 2}, {0, 2, 1},
                                    {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const int p[3] = {p1, p2, p3};
    int use[6] = {1, 0, 0, 0, 0, 0}, ng = 1;
    if (a == b && b == c) {
        for (int i = 1; i < 6; ++i) use[i] = 1;
        ng = 6;
    } else if (a == b) {
        use[1] = 1;
        ng = 2;
    } else if (b == c) {
        use[2] = 1;
        ng = 2;
    }
    int img[12][3], n = 0;
    for (int g = 0; g < 6; ++g) {
        if (!use[g]) continue;
        for (int s = 1; s >= -1; s -= 2) {
            const int q0 = s * p[perms[g][0]], q1 = s * p[perms[g][1]],
                      q2 = s * p[perms[g][2]];
            if (q0 > p1 || (q0 == p1 && (q1 > p2 || (q1 == p2 && q2 > p3)))) return 0;
            int dup = 0;
            for (int i = 0; i < n; ++i)
                if (img[i][0] == q0 && img[i][1] == q1 && img[i][2] == q2) {
                    dup = 1;
                    break;
                }
            if (!dup) {
                img[n][0] = q0;
                img[n][1] = q1;
                img[n][2] = q2;
                ++n;
            }
        }
    }
    return n * (6 / ng);
}

int blm_orbit_weight(int a, int b, int c, int p1, int p2, int p3)
{
    return orbit_weight_fast(a, b, c, p1, p2, p3);
}

typedef struct {
    int nk, nmu, nt, lmax, nlm;
    int mu_incl_lo, mu_incl_hi, t_incl_lo, t_incl_hi;
    const double *ke, *mue, *te;
    double ratio;
    double kf;
    int do_model, ntab;
    double fnl, beta, amp, ns;
    const double *lnk, *lnp;
} cfg_t;

static inline double model_pk(const cfg_t *c, double k)
{
    if (c->ntab <= 0) return c->amp * pow(k, c->ns);
    const double x = log(k);
    const int n = c->ntab;
    int lo = 0, hi = n - 1;
    if (x <= c->lnk[0]) {
        lo = 0;
    } else if (x >= c->lnk[n - 1]) {
        lo = n - 2;
    } else {
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (x >= c->lnk[mid]) lo = mid;
            else hi = mid;
        }
    }
    const double w = (x - c->lnk[lo]) / (c->lnk[lo + 1] - c->lnk[lo]);
    return exp(c->lnp[lo] + w * (c->lnp[lo + 1] - c->lnp[lo]));
}

/* Angular frame for one admissible labeling of the ordered side lengths. */
static inline void config_angular(const cfg_t *c, double Ka, double Kb, double mu,
                                  double za, double zb, double *yre, double *y2)
{
    double pz = za / Ka;
    if (pz > 1.0) pz = 1.0;
    if (pz < -1.0) pz = -1.0;
    const double s2 = 1.0 - mu * mu;
    const double sth = sqrt(fmax(0.0, 1.0 - pz * pz));
    int m0only = 0;
    double cphi = 1.0;
    if (s2 < 1e-12 || sth < 1e-9) {
        m0only = 1;
    } else {
        cphi = (zb / Kb + mu * pz) / (sqrt(s2) * sth);
        if (cphi > 1.0) cphi = 1.0;
        if (cphi < -1.0) cphi = -1.0;
    }
    if (c->lmax == 6) {
        ylm_eval_l6_fast(pz, sth, cphi, m0only, yre, y2);
    } else {
        double pb[BLM_NLM_MAX], cm[BLM_NLM_MAX];
        ylm_eval_general(c->lmax, pz, sth, cphi, pb, cm);
        for (int l = 0, j = 0; l <= c->lmax; l += 2) {
            for (int m = 0; m <= l; ++m, ++j) {
                if (m0only && m > 0) {
                    yre[j] = 0.0;
                    y2[j] = 0.0;
                } else {
                    yre[j] = pb[j] * cm[j];
                    y2[j] = pb[j] * pb[j];
                }
            }
        }
    }
}

static inline int config_eval(const cfg_t *c, double q1, double q2, double q3,
                              int p1, int p2, int p3, int64_t *bin, double *yre,
                              double *y2, double *geo)
{
    const double z0 = p1 * c->ratio, z1 = p2 * c->ratio, z2 = p3 * c->ratio;
    const double K2_0 = q1 + z0 * z0;
    const double K2_1 = q2 + z1 * z1;
    const double K2_2 = q3 + z2 * z2;

    double Ka2 = K2_0, Kb2 = K2_1, Kc2 = K2_2;
    double za = z0, zb = z1, zc = z2;
    double tq;
    if (Kb2 > Ka2) { tq = Ka2; Ka2 = Kb2; Kb2 = tq; tq = za; za = zb; zb = tq; }
    if (Kc2 > Kb2) { tq = Kb2; Kb2 = Kc2; Kc2 = tq; tq = zb; zb = zc; zc = tq; }
    if (Kb2 > Ka2) { tq = Ka2; Ka2 = Kb2; Kb2 = tq; tq = za; za = zb; zb = tq; }
    if (!(Kc2 > 0.0)) return 0;

    const double Ka = sqrt(Ka2);
    const double k1 = Ka * c->kf;
    const int ik = find_bin(c->ke, c->nk, k1);
    if (ik < 0) return 0;

    const double Kb = sqrt(Kb2);
    const double t = Kb / Ka;
    const int it = find_bin_incl_ex(c->te, c->nt, t, c->t_incl_lo, c->t_incl_hi);
    if (it < 0) return 0;

    double mu = (Ka2 + Kb2 - Kc2) / (2.0 * Ka * Kb);
    if (mu > 1.0) mu = 1.0;
    if (mu < -1.0) mu = -1.0;
    const int im = find_bin_incl_ex(c->mue, c->nmu, mu, c->mu_incl_lo, c->mu_incl_hi);
    if (im < 0) return 0;

    *bin = ((int64_t)ik * c->nmu + im) * c->nt + it;

    const double Kc = sqrt(Kc2);
    const double m1 = za / Ka, m2 = zb / Kb, m3 = zc / Kc;
    config_angular(c, Ka, Kb, mu, za, zb, yre, y2);

    /* A length tie has no distinguished corner label. The orbit-reduced
     * contraction represents all ordered corner permutations, so average the
     * harmonic and its squared magnitude separately over admissible frames.
     * A LOS-dependent tie-break would change the angular sampling. Untied
     * configurations retain the single-evaluation fast path above. */
    const double tie_tol = 32.0 * 0x1p-52 * fmax(1.0, Ka2);
    const int tie12 = fabs(Ka2 - Kb2) <= tie_tol;
    const int tie23 = fabs(Kb2 - Kc2) <= tie_tol;
    if (tie12 || tie23) {
        static const int permutations[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
            {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };
        const double z[3] = {za, zb, zc};
        double re[BLM_NLM_MAX], sq[BLM_NLM_MAX];
        int nframe = 1;
        for (int ip = 1; ip < 6; ++ip) {
            const int *perm = permutations[ip];
            if (!(tie12 && tie23)) {
                if (tie12 && !(perm[0] == 1 && perm[1] == 0 && perm[2] == 2)) continue;
                if (tie23 && !(perm[0] == 0 && perm[1] == 2 && perm[2] == 1)) continue;
            }
            config_angular(c, Ka, Kb, mu, z[perm[0]], z[perm[1]], re, sq);
            for (int j = 0; j < c->nlm; ++j) {
                yre[j] += re[j];
                y2[j] += sq[j];
            }
            ++nframe;
        }
        const double inv = 1.0 / nframe;
        for (int j = 0; j < c->nlm; ++j) {
            yre[j] *= inv;
            y2[j] *= inv;
        }
    }

    if (geo) {
        geo[0] = k1;
        geo[1] = mu;
        geo[2] = t;
        geo[3] = 0.0;
        geo[4] = m1;
        geo[5] = m2;
        geo[6] = m3;
        if (c->do_model) {
            const double Pa = model_pk(c, k1), Pb = model_pk(c, Kb * c->kf),
                         Pc = model_pk(c, Kc * c->kf);
            geo[3] = 2.0 * c->fnl * (Pa * Pb + Pb * Pc + Pc * Pa) *
                     (1.0 + c->beta * m1 * m1) * (1.0 + c->beta * m2 * m2) *
                     (1.0 + c->beta * m3 * m3);
        }
    }
    return 1;
}

int blm_config(double q1, double q2, double q3, int p1, int p2, int p3,
               double ratio, double kf, int nk, const double *ke, int nmu,
               const double *mue, int nt, const double *te, int lmax,
               int64_t *bin, double *yre, double *y2, double *geo)
{
    cfg_t c;
    memset(&c, 0, sizeof c);
    c.nk = nk; c.nmu = nmu; c.nt = nt; c.lmax = lmax;
    c.nlm = (lmax / 2 + 1) * (lmax / 2 + 1);
    c.ke = ke; c.mue = mue; c.te = te; c.ratio = ratio; c.kf = kf;
    c.mu_incl_lo = (fabs(mue[0] - 0.5) < 1e-12);
    c.mu_incl_hi = (fabs(mue[nmu] - 1.0) < 1e-12);
    c.t_incl_lo = (fabs(te[0] - 0.5) < 1e-12);
    c.t_incl_hi = (fabs(te[nt] - 1.0) < 1e-12);
    ylm_ensure_init();
    return config_eval(&c, q1, q2, q3, p1, p2, p3, bin, yre, y2, geo);
}

/*---------------------------------------------------------------------------
 *  Part E. Single-Pass Real Setup Triplet Builder (`blm_setup_triplets`)
 *
 *  Computes exact 2D triangle counts `ntri` and sum(|u_i|^2) `qs[ntrip, 3]`
 *  for all candidate ring triplets `tr[ntrip, 3]` on grid `M x M` in ONE
 *  single real-valued pass (~8x-12x faster than 4 complex passes).
 *-------------------------------------------------------------------------*/
int blm_setup_triplets(int M, int nring, const int64_t *rstart,
                       const int32_t *ux, const int32_t *uy, const double *u2,
                       int64_t ntrip, const int32_t *tr, int nthreads,
                       double *ntri_out, double *qs_out)
{
    if (ntrip <= 0) return 0;
    if (nthreads < 1) nthreads = omp_get_max_threads();
    const int64_t M2 = (int64_t)M * M, M2p = pad_tw(M2);

    int32_t *slot = malloc(sizeof(int32_t) * (size_t)nring);
    if (!slot) return -2;
    for (int r = 0; r < nring; ++r) slot[r] = -1;
    int nslot = 0;
    for (int64_t t = 0; t < ntrip; ++t) {
        for (int c = 0; c < 3; ++c) {
            int r = tr[3 * t + c];
            if (r < 0 || r >= nring) { free(slot); return -1; }
            if (slot[r] < 0) slot[r] = nslot++;
        }
    }

    /* I0[nslot * M2p] holds indicator transform; I2[nslot * M2p] holds |u|^2 transform */
    double *I0 = alloc_aligned64(sizeof(double) * (size_t)M2p * (size_t)nslot);
    double *I2 = alloc_aligned64(sizeof(double) * (size_t)M2p * (size_t)nslot);
    cplx64 *sc0 = fftw_malloc(sizeof(cplx64) * (size_t)M2);
    if (!I0 || !I2 || !sc0) {
        free(slot); free(I0); free(I2);
        if (sc0) fftw_free(sc0);
        return -2;
    }
    fftw_plan plan = fftw_plan_dft_2d(M, M, (fftw_complex *)sc0, (fftw_complex *)sc0,
                                      FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_free(sc0);
    if (!plan) {
        free(slot); free(I0); free(I2);
        return -3;
    }

    int err = 0;
#pragma omp parallel num_threads(nthreads)
    {
        cplx64 *buf = fftw_malloc(sizeof(cplx64) * (size_t)M2);
        if (!buf) {
#pragma omp atomic write
            err = 1;
        }
#pragma omp barrier
        if (!err) {
#pragma omp for schedule(dynamic, 1)
            for (int r = 0; r < nring; ++r) {
                const int s = slot[r];
                if (s < 0) continue;
                /* Pack I0 + i*I2 into ONE complex FFT! Since both I0 and I2 are
                 * purely real in x-space (centrosymmetric real even weights),
                 * a SINGLE complex 2D FFT gives I0 = Re(buf) and I2 = Im(buf)!! */
                memset(buf, 0, sizeof(cplx64) * (size_t)M2);
                for (int64_t j = rstart[r]; j < rstart[r + 1]; ++j) {
                    int ix = ux[j] % M; if (ix < 0) ix += M;
                    int iy = uy[j] % M; if (iy < 0) iy += M;
                    buf[(int64_t)ix * M + iy] += 1.0 + I * u2[j];
                }
                fftw_execute_dft(plan, (fftw_complex *)buf, (fftw_complex *)buf);
                double *d0 = I0 + (size_t)s * (size_t)M2p;
                double *d2 = I2 + (size_t)s * (size_t)M2p;
                const double *b = (const double *)buf;
                for (int64_t i = 0; i < M2; ++i) {
                    d0[i] = b[2 * i];
                    d2[i] = b[2 * i + 1];
                }
                for (int64_t i = M2; i < M2p; ++i) {
                    d0[i] = 0.0;
                    d2[i] = 0.0;
                }
            }
        }
        if (buf) fftw_free(buf);
    }
    fftw_destroy_plan(plan);
    if (err) {
        free(slot); free(I0); free(I2);
        return -2;
    }

    /* Group consecutive triplets sharing (r1, r2) */
    int64_t *gstart = malloc(sizeof(int64_t) * (size_t)(ntrip + 1));
    int32_t *g1 = malloc(sizeof(int32_t) * (size_t)ntrip);
    int32_t *g2 = malloc(sizeof(int32_t) * (size_t)ntrip);
    int32_t *as3 = malloc(sizeof(int32_t) * (size_t)ntrip);
    if (!gstart || !g1 || !g2 || !as3) {
        free(slot); free(I0); free(I2);
        free(gstart); free(g1); free(g2); free(as3);
        return -2;
    }
    int64_t ngrp = 0;
    for (int64_t t = 0; t < ntrip; ++t) {
        as3[t] = slot[tr[3 * t + 2]];
        if (t == 0 || tr[3 * t] != tr[3 * t - 3] || tr[3 * t + 1] != tr[3 * t - 2]) {
            gstart[ngrp] = t;
            g1[ngrp] = slot[tr[3 * t]];
            g2[ngrp] = slot[tr[3 * t + 1]];
            ++ngrp;
        }
    }
    gstart[ngrp] = ntrip;

    memset(ntri_out, 0, sizeof(double) * (size_t)ntrip);
    memset(qs_out, 0, sizeof(double) * (size_t)(ntrip * 3));

    const int64_t ntile = M2p / BLM_TW;
    const int64_t chunk_tiles = 8;
    const int64_t nchunk = (ntile + chunk_tiles - 1) / chunk_tiles;
    const double invM2 = 1.0 / (double)M2;

#pragma omp parallel num_threads(nthreads)
    {
        double *loc_n = calloc((size_t)ntrip, sizeof(double));
        double *loc_q = calloc((size_t)ntrip * 3, sizeof(double));
        double P00[BLM_TW] __attribute__((aligned(64)));
        double P20[BLM_TW] __attribute__((aligned(64)));
        double P02[BLM_TW] __attribute__((aligned(64)));
        if (!loc_n || !loc_q) {
#pragma omp atomic write
            err = 1;
        }
#pragma omp barrier
        if (!err) {
#pragma omp for schedule(dynamic, 1) nowait
            for (int64_t c = 0; c < nchunk; ++c) {
                const int64_t t0 = c * chunk_tiles;
                const int64_t t1 = (t0 + chunk_tiles <= ntile) ? (t0 + chunk_tiles) : ntile;
                for (int64_t tl = t0; tl < t1; ++tl) {
                    const int64_t x0 = tl * BLM_TW;
                    for (int64_t g = 0; g < ngrp; ++g) {
                        const double *restrict a0 = I0 + (size_t)g1[g] * (size_t)M2p + x0;
                        const double *restrict a2 = I2 + (size_t)g1[g] * (size_t)M2p + x0;
                        const double *restrict b0 = I0 + (size_t)g2[g] * (size_t)M2p + x0;
                        const double *restrict b2 = I2 + (size_t)g2[g] * (size_t)M2p + x0;
#pragma omp simd
                        for (int i = 0; i < BLM_TW; ++i) {
                            P00[i] = a0[i] * b0[i];
                            P20[i] = a2[i] * b0[i];
                            P02[i] = a0[i] * b2[i];
                        }
                        for (int64_t j = gstart[g]; j < gstart[g + 1]; ++j) {
                            const double *restrict c0 = I0 + (size_t)as3[j] * (size_t)M2p + x0;
                            const double *restrict c2 = I2 + (size_t)as3[j] * (size_t)M2p + x0;
                            double sn = 0.0, sq0 = 0.0, sq1 = 0.0, sq2 = 0.0;
#pragma omp simd reduction(+ : sn, sq0, sq1, sq2)
                            for (int i = 0; i < BLM_TW; ++i) {
                                double v0 = c0[i];
                                sn  += P00[i] * v0;
                                sq0 += P20[i] * v0;
                                sq1 += P02[i] * v0;
                                sq2 += P00[i] * c2[i];
                            }
                            loc_n[j] += sn;
                            loc_q[3 * j + 0] += sq0;
                            loc_q[3 * j + 1] += sq1;
                            loc_q[3 * j + 2] += sq2;
                        }
                    }
                }
            }
#pragma omp critical(blm_setup_red)
            for (int64_t j = 0; j < ntrip; ++j) {
                ntri_out[j] += loc_n[j] * invM2;
                qs_out[3 * j + 0] += loc_q[3 * j + 0] * invM2;
                qs_out[3 * j + 1] += loc_q[3 * j + 1] * invM2;
                qs_out[3 * j + 2] += loc_q[3 * j + 2] * invM2;
            }
        }
        free(loc_n);
        free(loc_q);
    }

    free(slot); free(I0); free(I2);
    free(gstart); free(g1); free(g2); free(as3);
    return err ? -2 : 0;
}

/*---------------------------------------------------------------------------
 *  Part F. Standalone Triple-Sum Test/Benchmark Entry (`blm_triple_sums`)
 *-------------------------------------------------------------------------*/
static void build_supergroups(int64_t ngrp, const int64_t *restrict gstart,
                              const int32_t *restrict as3, int enable_2d,
                              int64_t *out_nsgrp4, sgrp4_t *restrict sgrp4,
                              int32_t *restrict shared_r3, int32_t *restrict shared_out,
                              int64_t *restrict rem_start, int32_t *restrict rem_r3,
                              int32_t *restrict rem_out)
{
    int64_t ns4 = 0, sh_cnt = 0, rem_cnt = 0;
    if (!enable_2d || ngrp < 4) {
        for (int64_t g = 0; g < ngrp; ++g) {
            rem_start[g] = rem_cnt;
            for (int64_t j = gstart[g]; j < gstart[g + 1]; ++j) {
                rem_r3[rem_cnt] = as3[j];
                rem_out[rem_cnt] = (int32_t)j;
                ++rem_cnt;
            }
        }
        rem_start[ngrp] = rem_cnt;
        *out_nsgrp4 = 0;
        return;
    }

    int64_t g = 0;
    while (g < ngrp) {
        if (g + 4 <= ngrp) {
            int64_t c0 = gstart[g],     e0 = gstart[g + 1];
            int64_t c1 = gstart[g + 1], e1 = gstart[g + 2];
            int64_t c2 = gstart[g + 2], e2 = gstart[g + 3];
            int64_t c3 = gstart[g + 3], e3 = gstart[g + 4];
            /* Quick count of 4-way sorted intersection */
            int64_t p0 = c0, p1 = c1, p2 = c2, p3 = c3;
            int32_t nmatch = 0;
            while (p0 < e0 && p1 < e1 && p2 < e2 && p3 < e3) {
                int32_t v = as3[p0];
                while (p1 < e1 && as3[p1] < v) ++p1;
                while (p2 < e2 && as3[p2] < v) ++p2;
                while (p3 < e3 && as3[p3] < v) ++p3;
                if (p1 < e1 && p2 < e2 && p3 < e3 &&
                    as3[p1] == v && as3[p2] == v && as3[p3] == v) {
                    ++nmatch;
                    ++p0; ++p1; ++p2; ++p3;
                } else {
                    ++p0;
                }
            }
            if (nmatch >= 3) {
                sgrp4[ns4].pair_idx[0] = (int32_t)g;
                sgrp4[ns4].pair_idx[1] = (int32_t)(g + 1);
                sgrp4[ns4].pair_idx[2] = (int32_t)(g + 2);
                sgrp4[ns4].pair_idx[3] = (int32_t)(g + 3);
                sgrp4[ns4].s_off = (int32_t)sh_cnt;
                sgrp4[ns4].nshared = nmatch;

                int64_t cur[4] = {c0, c1, c2, c3};
                const int64_t end[4] = {e0, e1, e2, e3};
                /* Record remainders and shared simultaneously per group?
                 * Simpler: collect shared indices, and mark or stream remainders per group! */
                p0 = c0; p1 = c1; p2 = c2; p3 = c3;
                while (p0 < e0 && p1 < e1 && p2 < e2 && p3 < e3) {
                    int32_t v = as3[p0];
                    while (p1 < e1 && as3[p1] < v) ++p1;
                    while (p2 < e2 && as3[p2] < v) ++p2;
                    while (p3 < e3 && as3[p3] < v) ++p3;
                    if (p1 < e1 && p2 < e2 && p3 < e3 &&
                        as3[p1] == v && as3[p2] == v && as3[p3] == v) {
                        shared_r3[sh_cnt] = v;
                        shared_out[sh_cnt * 4 + 0] = (int32_t)p0;
                        shared_out[sh_cnt * 4 + 1] = (int32_t)p1;
                        shared_out[sh_cnt * 4 + 2] = (int32_t)p2;
                        shared_out[sh_cnt * 4 + 3] = (int32_t)p3;
                        ++sh_cnt;
                        ++p0; ++p1; ++p2; ++p3;
                    } else {
                        ++p0;
                    }
                }
                const int32_t *sh_v = shared_r3 + sgrp4[ns4].s_off;
                for (int q = 0; q < 4; ++q) {
                    rem_start[g + q] = rem_cnt;
                    int32_t sk = 0;
                    for (int64_t j = cur[q]; j < end[q]; ++j) {
                        if (sk < nmatch && as3[j] == sh_v[sk]) {
                            ++sk;
                        } else {
                            rem_r3[rem_cnt] = as3[j];
                            rem_out[rem_cnt] = (int32_t)j;
                            ++rem_cnt;
                        }
                    }
                }
                ++ns4;
                g += 4;
                continue;
            }
        }
        rem_start[g] = rem_cnt;
        for (int64_t j = gstart[g]; j < gstart[g + 1]; ++j) {
            rem_r3[rem_cnt] = as3[j];
            rem_out[rem_cnt] = (int32_t)j;
            ++rem_cnt;
        }
        ++g;
    }
    rem_start[ngrp] = rem_cnt;
    *out_nsgrp4 = ns4;
}

int blm_triple_sums(int M, int nring, const int64_t *rstart,
                    const int32_t *ux, const int32_t *uy, const cplx64 *c1,
                    const cplx64 *c2, const cplx64 *c3, int sg1, int sg2, int sg3,
                    int64_t ntrip, const int32_t *tr, int use_f32, int nthreads,
                    double *S, double *timing)
{
    if (ntrip <= 0) return 0;
    if (nthreads < 1) nthreads = omp_get_max_threads();
    const int64_t M2 = (int64_t)M * M, M2p = pad_tw(M2), ntile = M2p / BLM_TW;

    int32_t *slot = malloc(sizeof(int32_t) * 3 * (size_t)nring);
    if (!slot) return -2;
    for (int i = 0; i < 3 * nring; ++i) slot[i] = -1;
    int nr_c[3] = {0, 0, 0};
    for (int64_t t = 0; t < ntrip; ++t) {
        for (int c = 0; c < 3; ++c) {
            int r = tr[3 * t + c];
            if (r < 0 || r >= nring) { free(slot); return -1; }
            if (slot[c * nring + r] < 0) slot[c * nring + r] = nr_c[c]++;
        }
    }

    const size_t elsz = use_f32 ? sizeof(float) : sizeof(double);
    void *base[3] = {NULL, NULL, NULL};
    for (int c = 0; c < 3; ++c) {
        size_t nsl = (size_t)(nr_c[c] > 0 ? nr_c[c] : 1);
        base[c] = alloc_aligned64(elsz * 2 * (size_t)M2p * nsl);
        if (!base[c]) {
            free(slot); free(base[0]); free(base[1]); free(base[2]);
            return -2;
        }
    }

    const cplx64 *cc[3] = {c1, c2, c3};
    double t0 = omp_get_wtime();
    int err = 0;
    if (use_f32) {
        cplx32 *sc = fftwf_malloc(sizeof(cplx32) * (size_t)M2);
        fftwf_plan pf = sc ? fftwf_plan_dft_2d(M, M, (fftwf_complex *)sc, (fftwf_complex *)sc,
                                               FFTW_BACKWARD, FFTW_ESTIMATE) : NULL;
        if (sc) fftwf_free(sc);
        if (!pf) err = 1;
        else {
#pragma omp parallel num_threads(nthreads)
            {
                cplx32 *buf = fftwf_malloc(sizeof(cplx32) * (size_t)M2);
                if (!buf) {
#pragma omp atomic write
                    err = 1;
                }
#pragma omp barrier
                if (!err) {
#pragma omp for schedule(dynamic, 1)
                    for (int i = 0; i < 3 * nring; ++i) {
                        if (slot[i] < 0) continue;
                        const int c = i / nring, r = i % nring;
                        memset(buf, 0, sizeof(cplx32) * (size_t)M2);
                        for (int64_t j = rstart[r]; j < rstart[r + 1]; ++j) {
                            int ix = ux[j] % M; if (ix < 0) ix += M;
                            int iy = uy[j] % M; if (iy < 0) iy += M;
                            buf[(int64_t)ix * M + iy] += (float)creal(cc[c][j]) + I * (float)cimag(cc[c][j]);
                        }
                        fftwf_execute_dft(pf, (fftwf_complex *)buf, (fftwf_complex *)buf);
                        pack_ring_f32((const float *)buf, M2, ntile, nr_c[c], slot[i], (float *)base[c]);
                    }
                }
                if (buf) fftwf_free(buf);
            }
            fftwf_destroy_plan(pf);
        }
    } else {
        cplx64 *sc = fftw_malloc(sizeof(cplx64) * (size_t)M2);
        fftw_plan pd = sc ? fftw_plan_dft_2d(M, M, (fftw_complex *)sc, (fftw_complex *)sc,
                                             FFTW_BACKWARD, FFTW_ESTIMATE) : NULL;
        if (sc) fftw_free(sc);
        if (!pd) err = 1;
        else {
#pragma omp parallel num_threads(nthreads)
            {
                cplx64 *buf = fftw_malloc(sizeof(cplx64) * (size_t)M2);
                if (!buf) {
#pragma omp atomic write
                    err = 1;
                }
#pragma omp barrier
                if (!err) {
#pragma omp for schedule(dynamic, 1)
                    for (int i = 0; i < 3 * nring; ++i) {
                        if (slot[i] < 0) continue;
                        const int c = i / nring, r = i % nring;
                        memset(buf, 0, sizeof(cplx64) * (size_t)M2);
                        for (int64_t j = rstart[r]; j < rstart[r + 1]; ++j) {
                            int ix = ux[j] % M; if (ix < 0) ix += M;
                            int iy = uy[j] % M; if (iy < 0) iy += M;
                            buf[(int64_t)ix * M + iy] += cc[c][j];
                        }
                        fftw_execute_dft(pd, (fftw_complex *)buf, (fftw_complex *)buf);
                        pack_ring_f64((const double *)buf, M2, ntile, nr_c[c], slot[i], (double *)base[c]);
                    }
                }
                if (buf) fftw_free(buf);
            }
            fftw_destroy_plan(pd);
        }
    }
    double t1 = omp_get_wtime();

    int64_t *gstart = malloc(sizeof(int64_t) * (size_t)(ntrip + 1));
    int32_t *gs1 = malloc(sizeof(int32_t) * (size_t)ntrip);
    int32_t *gs2 = malloc(sizeof(int32_t) * (size_t)ntrip);
    int32_t *as3 = malloc(sizeof(int32_t) * (size_t)ntrip);
    sgrp4_t *sgrp4 = malloc(sizeof(sgrp4_t) * (size_t)(ntrip / 4 + 2));
    int32_t *sh_r3 = malloc(sizeof(int32_t) * (size_t)ntrip);
    int32_t *sh_out = malloc(sizeof(int32_t) * (size_t)(ntrip * 4));
    int64_t *rem_st = malloc(sizeof(int64_t) * (size_t)(ntrip + 1));
    int32_t *rem_r3 = malloc(sizeof(int32_t) * (size_t)ntrip);
    int32_t *rem_out = malloc(sizeof(int32_t) * (size_t)ntrip);

    if (err || !gstart || !gs1 || !gs2 || !as3 || !sgrp4 || !sh_r3 || !sh_out || !rem_st || !rem_r3 || !rem_out) {
        free(slot); free(base[0]); free(base[1]); free(base[2]);
        free(gstart); free(gs1); free(gs2); free(as3);
        free(sgrp4); free(sh_r3); free(sh_out); free(rem_st); free(rem_r3); free(rem_out);
        return -2;
    }

    int64_t ngrp = 0;
    for (int64_t t = 0; t < ntrip; ++t) {
        as3[t] = slot[2 * nring + tr[3 * t + 2]];
        if (t == 0 || tr[3 * t] != tr[3 * t - 3] || tr[3 * t + 1] != tr[3 * t - 2]) {
            gstart[ngrp] = t;
            gs1[ngrp] = slot[tr[3 * t]];
            gs2[ngrp] = slot[nring + tr[3 * t + 1]];
            ++ngrp;
        }
    }
    gstart[ngrp] = ntrip;

    int64_t nsgrp4 = 0;
    build_supergroups(ngrp, gstart, as3, (M2 >= 256), &nsgrp4, sgrp4, sh_r3, sh_out,
                      rem_st, rem_r3, rem_out);

    memset(S, 0, sizeof(double) * (size_t)ntrip);
    const int64_t chunk_t = 8;
    const int64_t nchunk = (ntile + chunk_t - 1) / chunk_t;
    if (nthreads <= 1 || nchunk < 2) {
        if (use_f32)
            kernel_tilemajor_f32((const float *)base[0], nr_c[0], (const float *)base[1], nr_c[1],
                                 (const float *)base[2], nr_c[2], 0, ntile, sg1, sg2, sg3, 0, 0, 0,
                                 ngrp, gs1, gs2, nsgrp4, sgrp4, sh_r3, sh_out, rem_st, rem_r3, rem_out, S);
        else
            kernel_tilemajor_f64((const double *)base[0], nr_c[0], (const double *)base[1], nr_c[1],
                                 (const double *)base[2], nr_c[2], 0, ntile, sg1, sg2, sg3, 0,
                                 ngrp, gs1, gs2, nsgrp4, sgrp4, sh_r3, sh_out, rem_st, rem_r3, rem_out, S);
    } else {
#pragma omp parallel num_threads(nthreads)
        {
            double *sl = calloc((size_t)ntrip, sizeof(double));
            if (!sl) {
#pragma omp atomic write
                err = 1;
            }
#pragma omp barrier
            if (!err) {
#pragma omp for schedule(dynamic, 1) nowait
                for (int64_t c = 0; c < nchunk; ++c) {
                    const int64_t tb = c * chunk_t;
                    const int64_t te = (tb + chunk_t <= ntile) ? (tb + chunk_t) : ntile;
                    if (use_f32)
                        kernel_tilemajor_f32((const float *)base[0], nr_c[0], (const float *)base[1], nr_c[1],
                                             (const float *)base[2], nr_c[2], tb, te, sg1, sg2, sg3, 0, 0, 0,
                                             ngrp, gs1, gs2, nsgrp4, sgrp4, sh_r3, sh_out, rem_st, rem_r3, rem_out, sl);
                    else
                        kernel_tilemajor_f64((const double *)base[0], nr_c[0], (const double *)base[1], nr_c[1],
                                             (const double *)base[2], nr_c[2], tb, te, sg1, sg2, sg3, 0,
                                             ngrp, gs1, gs2, nsgrp4, sgrp4, sh_r3, sh_out, rem_st, rem_r3, rem_out, sl);
                }
#pragma omp critical(blm_ts_red)
                for (int64_t j = 0; j < ntrip; ++j) S[j] += sl[j];
            }
            if (sl) free(sl);
        }
    }
    double t2 = omp_get_wtime();
    const double inv = 1.0 / (double)M2;
    for (int64_t j = 0; j < ntrip; ++j) S[j] *= inv;
    if (timing) {
        timing[0] = t1 - t0;
        timing[1] = t2 - t1;
        timing[2] = (double)(nr_c[0] + nr_c[1] + nr_c[2]);
    }

    free(slot); free(base[0]); free(base[1]); free(base[2]);
    free(gstart); free(gs1); free(gs2); free(as3);
    free(sgrp4); free(sh_r3); free(sh_out); free(rem_st); free(rem_r3); free(rem_out);
    return err ? -2 : 0;
}

/*---------------------------------------------------------------------------
 *  Part G. Main High-Throughput Bispectrum & Theory Engine (`blm_run`)
 *-------------------------------------------------------------------------*/
typedef int (*blm_progress_fn)(double frac);

/* Pool format per grid level */
enum {
    POOL_F32 = 0,
    POOL_BFP16 = 1,
    POOL_F64 = 2
};

typedef struct {
    int nring, has_origin, pmax;
    const int64_t *rstart;
    const int32_t *ux, *uy;
    const double *rlo2;

    /* Data coefficients: [pmax+1, nmode] in complex64 (`coef_is_f32=1`) or complex128 (`=0`).
     * For exact theory (`mode_theory=1`), `coef` = f(p,u) [double] and `coef2` = g(p,u) [double]! */
    const void *coef;
    const double *coef_g;
    int coef_is_f32;
    int mode_theory; /* 1 = single-pass exact real (Df, Dg) theory */
    int need_geom;   /* 1 = accumulate den, bstat, ncfg; 0 = data num only (cached geom!) */
    int64_t nmode;

    const int32_t *tr;
    const double *tq, *tntri;
    int nlevel;
    const int32_t *levM;
    const int64_t *levstart;

    /* Flat plane-triplet list [nptrip]: (tp1, tp2, tp3), sorted LPT heaviest-first! */
    int64_t nptrip;
    const int32_t *tp1, *tp2, *tp3;

    /* Compact active-bin mapping: bin_map[raw_bin] -> [0 .. nactive_bins - 1] */
    int64_t nactive_bins;
    const int32_t *bin_map;

    cfg_t cfg;
    const double *fbar, *gbar;
    double kmax2;

    int req_fmt;       /* requested base format: POOL_F32, POOL_BFP16, POOL_F64 */
    int allow_bfp16;   /* 1 = auto-compress level to bfp16 if f32 > budget & bfp16 <= budget */
    double ram_budget;
    const char *scratch_dir;
    unsigned fftw_flag;
    int nthreads;

    /* Global output accumulators (sized by nactive_bins) */
    double *num, *den, *thnum, *bstat;
    int64_t *ncfg;

    /* Lock-free or striped-lock bin reduction */
    int use_tls_bins;
#ifdef _OPENMP
    omp_lock_t bin_locks[64];
#endif

    double st[8];
    int64_t nerr;
    blm_progress_fn progress;
    double work_total, work_done, t_lastcb;
    int abort;
} run_ctx_t;

/* Per-thread scratch for active-triplet assembly & kernel execution */
typedef struct {
    int32_t *gs1, *gs2, *as3;
    int64_t *gstart;
    sgrp4_t *sgrp4;
    int32_t *sh_r3, *sh_out;
    int64_t *rem_st;
    int32_t *rem_r3, *rem_out;
    double *S;

    int32_t *act_abin;
    double *act_wgt;
    double *act_yre; /* [nl * nlm] */
    double *act_y2;  /* [nl * nlm] when need_geom */
    double *act_geo; /* [nl * 5]: ntri, k1, mu, t, Bmodel when need_geom or thnum */

    /* Thread-local bin accumulators when use_tls_bins == 1 */
    double *tls_num, *tls_den, *tls_thnum, *tls_bstat;
    int64_t *tls_ncfg;

    double st[8];
    int64_t nerr;
} thr_buf_t;

static void thr_buf_free(thr_buf_t *b)
{
    if (!b) return;
    free(b->gs1); free(b->gs2); free(b->as3); free(b->gstart);
    free(b->sgrp4); free(b->sh_r3); free(b->sh_out);
    free(b->rem_st); free(b->rem_r3); free(b->rem_out);
    free(b->S);
    free(b->act_abin); free(b->act_wgt); free(b->act_yre);
    free(b->act_y2); free(b->act_geo);
    free(b->tls_num); free(b->tls_den); free(b->tls_thnum);
    free(b->tls_bstat); free(b->tls_ncfg);
    memset(b, 0, sizeof *b);
}

static int thr_buf_alloc(const run_ctx_t *c, thr_buf_t *b, int64_t max_nl)
{
    memset(b, 0, sizeof *b);
    const size_t nl = (size_t)(max_nl > 0 ? max_nl : 1);
    const int nlm = c->cfg.nlm;
    const int has_data = (c->coef != NULL);

    b->act_abin = malloc(sizeof(int32_t) * nl);
    b->act_wgt = malloc(sizeof(double) * nl);
    b->act_yre = malloc(sizeof(double) * nl * (size_t)nlm);
    if (!b->act_abin || !b->act_wgt || !b->act_yre) return -1;

    if (c->need_geom) {
        b->act_y2 = malloc(sizeof(double) * nl * (size_t)nlm);
        if (!b->act_y2) return -1;
    }
    if (c->need_geom || c->thnum != NULL) {
        b->act_geo = malloc(sizeof(double) * nl * 5);
        if (!b->act_geo) return -1;
    }

    if (has_data) {
        b->gs1 = malloc(sizeof(int32_t) * nl);
        b->gs2 = malloc(sizeof(int32_t) * nl);
        b->as3 = malloc(sizeof(int32_t) * nl);
        b->gstart = malloc(sizeof(int64_t) * (nl + 2));
        b->sgrp4 = malloc(sizeof(sgrp4_t) * (nl / 4 + 4));
        b->sh_r3 = malloc(sizeof(int32_t) * nl);
        b->sh_out = malloc(sizeof(int32_t) * nl * 4);
        b->rem_st = malloc(sizeof(int64_t) * (nl + 2));
        b->rem_r3 = malloc(sizeof(int32_t) * nl);
        b->rem_out = malloc(sizeof(int32_t) * nl);
        b->S = malloc(sizeof(double) * nl);
        if (!b->gs1 || !b->gs2 || !b->as3 || !b->gstart || !b->sgrp4 ||
            !b->sh_r3 || !b->sh_out || !b->rem_st || !b->rem_r3 || !b->rem_out || !b->S)
            return -1;
    }

    if (c->use_tls_bins) {
        const size_t nb = (size_t)(c->nactive_bins > 0 ? c->nactive_bins : 1);
        if (c->num) {
            b->tls_num = calloc(nb * (size_t)nlm, sizeof(double));
            if (!b->tls_num) return -1;
        }
        if (c->need_geom && c->den) {
            b->tls_den = calloc(nb * (size_t)nlm, sizeof(double));
            if (!b->tls_den) return -1;
        }
        if (c->thnum) {
            b->tls_thnum = calloc(nb * (size_t)nlm, sizeof(double));
            if (!b->tls_thnum) return -1;
        }
        if (c->need_geom && c->bstat) {
            b->tls_bstat = calloc(nb * 4, sizeof(double));
            if (!b->tls_bstat) return -1;
        }
        if (c->need_geom && c->ncfg) {
            b->tls_ncfg = calloc(nb, sizeof(int64_t));
            if (!b->tls_ncfg) return -1;
        }
    }
    return 0;
}

/* Descriptor of one plane-block cache slot in RAM (or single full-level pool) */
typedef struct {
    int blk_id;
    int p_begin, p_end;          /* plane range [p_begin, p_end) */
    mem_blk_t data_mem;          /* f32, f64, or int16 quantized buffer */
    mem_blk_t scale_mem;         /* float32 scales for bfp16 */
    size_t *plane_off_elems;     /* per-plane element offset inside data_mem */
    size_t *plane_scale_off;     /* per-plane scale offset inside scale_mem */
} plane_blk_t;

/* Checked sequential file I/O keeps disk pools outside the resident RAM budget. */
static int create_scratch_file(const char *dir, size_t bytes)
{
    char name[4096];
    if (snprintf(name, sizeof name, "%s/beam_stage_XXXXXX", dir) >= (int)sizeof name) return -1;
    int fd = mkstemp(name);
    if (fd < 0) return -1;
    unlink(name);
    if (posix_fallocate(fd, 0, (off_t)bytes) != 0) { close(fd); return -1; }
    return fd;
}

static int io_all(int fd, void *buf, size_t bytes, off_t offset, int writing)
{
    unsigned char *p = buf;
    while (bytes) {
        const size_t chunk = bytes < (size_t)(64 << 20) ? bytes : (size_t)(64 << 20);
        ssize_t done = writing ? pwrite(fd, p, chunk, offset) : pread(fd, p, chunk, offset);
        if (done < 0 && errno == EINTR) continue;
        if (done <= 0) return -1;
        bytes -= (size_t)done; p += done; offset += done;
    }
    return 0;
}

static void setup_block_offsets(plane_blk_t *pb, int bid, int B, int np1,
                                const int32_t *nr, int64_t M2p, int64_t ntile, int fmt)
{
    pb->blk_id = bid; pb->p_begin = bid * B;
    pb->p_end = (bid + 1) * B < np1 ? (bid + 1) * B : np1;
    size_t el = 0, sc = 0;
    for (int p = pb->p_begin; p < pb->p_end; ++p) {
        pb->plane_off_elems[p - pb->p_begin] = el;
        el += (size_t)nr[p] * (size_t)(2 * M2p);
        if (fmt == POOL_BFP16) {
            pb->plane_scale_off[p - pb->p_begin] = sc;
            sc += (size_t)nr[p] * (size_t)ntile;
        }
    }
}

static int transfer_block(int fd, int writing, plane_blk_t *pb, const int64_t *pr_off,
                          int64_t M2p, int64_t ntile, size_t el_sz, int fmt, size_t data_bytes)
{
    size_t rings = (size_t)(pr_off[pb->p_end] - pr_off[pb->p_begin]);
    size_t off = (size_t)pr_off[pb->p_begin];
    if (io_all(fd, pb->data_mem.ptr, rings * (size_t)(2 * M2p) * el_sz,
               (off_t)(off * (size_t)(2 * M2p) * el_sz), writing)) return -1;
    if (fmt == POOL_BFP16 && io_all(fd, pb->scale_mem.ptr, rings * (size_t)ntile * sizeof(float),
               (off_t)(data_bytes + off * (size_t)ntile * sizeof(float)), writing)) return -1;
    /* Sequential staging pages are reclaimable; RAM slots remain the only hot data. */
    if (writing) posix_fadvise(fd, (off_t)(off * (size_t)(2 * M2p) * el_sz),
                               (off_t)(rings * (size_t)(2 * M2p) * el_sz), POSIX_FADV_DONTNEED);
    return 0;
}

/* Transform all active rings for planes [p_begin, p_end) into `pb` in parallel */
static int populate_plane_block(const run_ctx_t *c, int M, int fmt,
                                const int32_t *plane_slot, const int32_t *nr_plane,
                                const int32_t *plane_rings, const int64_t *pr_off,
                                fftwf_plan pf32, fftw_plan pf64, plane_blk_t *pb,
                                double *fft_time_acc, int64_t *nfft_acc)
{
    const int64_t M2 = (int64_t)M * M, M2p = pad_tw(M2), ntile = M2p / BLM_TW;
    (void)plane_slot;

    /* Count total work items (p, rl) in [p_begin, p_end) */
    const int64_t base_item = pr_off[pb->p_begin];
    const int64_t end_item = pr_off[pb->p_end];
    const int64_t nitems = end_item - base_item;
    if (nitems <= 0) return 0;

    /* Build inverse lookup item -> plane p via binary search on pr_off */
    const double t0 = omp_get_wtime();
    int err = 0;

    if (fmt == POOL_F32 || fmt == POOL_BFP16) {
#pragma omp parallel num_threads(c->nthreads)
        {
            cplx32 *buf = fftwf_malloc(sizeof(cplx32) * (size_t)M2);
            if (!buf) {
#pragma omp atomic write
                err = 1;
            }
#pragma omp barrier
            if (!err) {
#pragma omp for schedule(dynamic, 4)
                for (int64_t it = base_item; it < end_item; ++it) {
                    /* Binary search plane p in [p_begin, p_end) */
                    int lo = pb->p_begin, hi = pb->p_end;
                    while (hi - lo > 1) {
                        int mid = (lo + hi) >> 1;
                        if (it >= pr_off[mid]) lo = mid;
                        else hi = mid;
                    }
                    const int p = lo;
                    const int rl = (int)(it - pr_off[p]);
                    const int r = plane_rings[it];
                    const int nr_p = nr_plane[p];

                    memset(buf, 0, sizeof(cplx32) * (size_t)M2);
                    if (c->mode_theory) {
                        /* Pack real f + i*g into one complex32 FFT! Since f(-u,p)=f(u,p)
                         * and g(-u,p)=g(u,p) are real & even, Re(FFT) = Df and Im(FFT) = Dg! */
                        const double *fp = (const double *)c->coef + (int64_t)p * c->nmode;
                        const double *gp = c->coef_g + (int64_t)p * c->nmode;
                        for (int64_t j = c->rstart[r]; j < c->rstart[r + 1]; ++j) {
                            int ix = c->ux[j] % M; if (ix < 0) ix += M;
                            int iy = c->uy[j] % M; if (iy < 0) iy += M;
                            buf[(int64_t)ix * M + iy] += (float)fp[j] + I * (float)gp[j];
                        }
                    } else if (c->coef_is_f32) {
                        const cplx32 *cp = (const cplx32 *)c->coef + (int64_t)p * c->nmode;
                        for (int64_t j = c->rstart[r]; j < c->rstart[r + 1]; ++j) {
                            int ix = c->ux[j] % M; if (ix < 0) ix += M;
                            int iy = c->uy[j] % M; if (iy < 0) iy += M;
                            buf[(int64_t)ix * M + iy] += cp[j];
                        }
                    } else {
                        const cplx64 *cp = (const cplx64 *)c->coef + (int64_t)p * c->nmode;
                        for (int64_t j = c->rstart[r]; j < c->rstart[r + 1]; ++j) {
                            int ix = c->ux[j] % M; if (ix < 0) ix += M;
                            int iy = c->uy[j] % M; if (iy < 0) iy += M;
                            buf[(int64_t)ix * M + iy] += (float)creal(cp[j]) + I * (float)cimag(cp[j]);
                        }
                    }
                    fftwf_execute_dft(pf32, (fftwf_complex *)buf, (fftwf_complex *)buf);
                    if (fmt == POOL_F32) {
                        float *pbase = (float *)pb->data_mem.ptr + pb->plane_off_elems[p - pb->p_begin];
                        pack_ring_f32((const float *)buf, M2, ntile, nr_p, rl, pbase);
                    } else {
                        int16_t *qbase = (int16_t *)pb->data_mem.ptr + pb->plane_off_elems[p - pb->p_begin];
                        float *sbase = (float *)pb->scale_mem.ptr + pb->plane_scale_off[p - pb->p_begin];
                        pack_ring_bfp16((const float *)buf, M2, ntile, nr_p, rl, qbase, sbase);
                    }
                }
            }
            if (buf) fftwf_free(buf);
        }
    } else {
#pragma omp parallel num_threads(c->nthreads)
        {
            cplx64 *buf = fftw_malloc(sizeof(cplx64) * (size_t)M2);
            if (!buf) {
#pragma omp atomic write
                err = 1;
            }
#pragma omp barrier
            if (!err) {
#pragma omp for schedule(dynamic, 4)
                for (int64_t it = base_item; it < end_item; ++it) {
                    int lo = pb->p_begin, hi = pb->p_end;
                    while (hi - lo > 1) {
                        int mid = (lo + hi) >> 1;
                        if (it >= pr_off[mid]) lo = mid;
                        else hi = mid;
                    }
                    const int p = lo;
                    const int rl = (int)(it - pr_off[p]);
                    const int r = plane_rings[it];
                    const int nr_p = nr_plane[p];

                    memset(buf, 0, sizeof(cplx64) * (size_t)M2);
                    if (c->mode_theory) {
                        const double *fp = (const double *)c->coef + (int64_t)p * c->nmode;
                        const double *gp = c->coef_g + (int64_t)p * c->nmode;
                        for (int64_t j = c->rstart[r]; j < c->rstart[r + 1]; ++j) {
                            int ix = c->ux[j] % M; if (ix < 0) ix += M;
                            int iy = c->uy[j] % M; if (iy < 0) iy += M;
                            buf[(int64_t)ix * M + iy] += fp[j] + I * gp[j];
                        }
                    } else if (c->coef_is_f32) {
                        const cplx32 *cp = (const cplx32 *)c->coef + (int64_t)p * c->nmode;
                        for (int64_t j = c->rstart[r]; j < c->rstart[r + 1]; ++j) {
                            int ix = c->ux[j] % M; if (ix < 0) ix += M;
                            int iy = c->uy[j] % M; if (iy < 0) iy += M;
                            buf[(int64_t)ix * M + iy] += (double)crealf(cp[j]) + I * (double)cimagf(cp[j]);
                        }
                    } else {
                        const cplx64 *cp = (const cplx64 *)c->coef + (int64_t)p * c->nmode;
                        for (int64_t j = c->rstart[r]; j < c->rstart[r + 1]; ++j) {
                            int ix = c->ux[j] % M; if (ix < 0) ix += M;
                            int iy = c->uy[j] % M; if (iy < 0) iy += M;
                            buf[(int64_t)ix * M + iy] += cp[j];
                        }
                    }
                    fftw_execute_dft(pf64, (fftw_complex *)buf, (fftw_complex *)buf);
                    double *pbase = (double *)pb->data_mem.ptr + pb->plane_off_elems[p - pb->p_begin];
                    pack_ring_f64((const double *)buf, M2, ntile, nr_p, rl, pbase);
                }
            }
            if (buf) fftw_free(buf);
        }
    }

    *fft_time_acc += omp_get_wtime() - t0;
    *nfft_acc += nitems;
    return err ? -2 : 0;
}

/* Process one plane triplet (p1, p2, p3) at level g on a single worker thread */
static void process_plane_triplet(
    run_ctx_t *c, thr_buf_t *b, int g, int fmt, int64_t M2, int64_t ntile,
    int p1, int p2, int p3,
    const plane_blk_t *blk1, const plane_blk_t *blk2, const plane_blk_t *blk3,
    const int32_t *plane_slot, const int32_t *nr_plane, const int32_t *rmax_plane)
{
    const int ap2 = abs(p2), ap3 = abs(p3);
    const int mr1 = rmax_plane[p1], mr2 = rmax_plane[ap2], mr3 = rmax_plane[ap3];
    if (mr1 < 0 || mr2 < 0 || mr3 < 0) return;

    const int64_t tr0 = c->levstart[g], tr1 = c->levstart[g + 1];
    const int nring = c->nring, nlm = c->cfg.nlm;
    const int has_data = (c->coef != NULL);
    const int need_geom = c->need_geom;
    const int need_thnum = (c->thnum != NULL && !c->mode_theory);

    const int32_t *ps1 = has_data ? (plane_slot + (int64_t)p1 * nring) : NULL;
    const int32_t *ps2 = has_data ? (plane_slot + (int64_t)ap2 * nring) : NULL;
    const int32_t *ps3 = has_data ? (plane_slot + (int64_t)ap3 * nring) : NULL;

    int64_t nact = 0, ngrp = 0;
    int lr1 = -1, lr2 = -1;
    double tc0 = omp_get_wtime();

    double y2_dummy[BLM_NLM_MAX];
    double geo_tmp[7];

    for (int64_t t = tr0; t < tr1; ++t) {
        const int r1 = c->tr[3 * t];
        /* Since tr is sorted ascending by r1 within level g, once r1 > mr1 ALL
         * remaining triplets in this level exceed k_max on plane p1 -> break! */
        if (r1 > mr1) break;
        const int r2 = c->tr[3 * t + 1];
        if (r2 > mr2) continue;
        const int r3 = c->tr[3 * t + 2];
        if (r3 > mr3) continue;

        if (c->has_origin &&
            ((r1 == 0 && p1 == 0) || (r2 == 0 && p2 == 0) || (r3 == 0 && p3 == 0)))
            continue;

        const int wgt = orbit_weight_fast(r1, r2, r3, p1, p2, p3);
        if (!wgt) continue;

        int64_t raw_bin;
        double *yre_dst = b->act_yre + nact * nlm;
        double *y2_dst = need_geom ? (b->act_y2 + nact * nlm) : y2_dummy;
        double *g_ptr = (need_geom || need_thnum) ? geo_tmp : NULL;

        if (!config_eval(&c->cfg, c->tq[3 * t], c->tq[3 * t + 1], c->tq[3 * t + 2],
                         p1, p2, p3, &raw_bin, yre_dst, y2_dst, g_ptr))
            continue;

        const int32_t abin = c->bin_map[raw_bin];
        if (abin < 0) continue;

        if (has_data) {
            const int i1 = ps1[r1], i2 = ps2[r2], i3 = ps3[r3];
            if (i1 < 0 || i2 < 0 || i3 < 0) {
                b->nerr++;
                continue;
            }
            b->as3[nact] = i3;
            if (r1 != lr1 || r2 != lr2) {
                b->gstart[ngrp] = nact;
                b->gs1[ngrp] = i1;
                b->gs2[ngrp] = i2;
                ++ngrp;
                lr1 = r1;
                lr2 = r2;
            }
        }

        b->act_abin[nact] = abin;
        b->act_wgt[nact] = (double)wgt;
        if (need_geom || need_thnum) {
            if (c->fbar) {
                const int np1 = c->pmax + 1;
                const int64_t j1 = (int64_t)r1 * np1 + p1;
                const int64_t j2 = (int64_t)r2 * np1 + ap2;
                const int64_t j3 = (int64_t)r3 * np1 + ap3;
                const double f1 = c->fbar[j1], f2 = c->fbar[j2], f3 = c->fbar[j3];
                const double g1 = c->gbar[j1], g2 = c->gbar[j2], g3 = c->gbar[j3];
                geo_tmp[3] = 2.0 * c->cfg.fnl * (f1 * f2 * g3 + f2 * f3 * g1 + f3 * f1 * g2);
            }
            double *ag = b->act_geo + nact * 5;
            ag[0] = c->tntri[t];
            ag[1] = geo_tmp[0];
            ag[2] = geo_tmp[1];
            ag[3] = geo_tmp[2];
            ag[4] = geo_tmp[3];
        }
        ++nact;
    }

    b->st[2] += omp_get_wtime() - tc0;
    if (nact == 0) return;

    if (has_data) {
        const double tk0 = omp_get_wtime();
        b->gstart[ngrp] = nact;
        int64_t nsgrp4 = 0;
        build_supergroups(ngrp, b->gstart, b->as3, (M2 >= 256), &nsgrp4,
                          b->sgrp4, b->sh_r3, b->sh_out, b->rem_st, b->rem_r3, b->rem_out);
        memset(b->S, 0, sizeof(double) * (size_t)nact);

        const int sg2 = (p2 < 0) ? -1 : 1;
        const int sg3 = (p3 < 0) ? -1 : 1;
        const int nr1 = nr_plane[p1], nr2 = nr_plane[ap2], nr3 = nr_plane[ap3];
        const size_t off1 = blk1->plane_off_elems[p1 - blk1->p_begin];
        const size_t off2 = blk2->plane_off_elems[ap2 - blk2->p_begin];
        const size_t off3 = blk3->plane_off_elems[ap3 - blk3->p_begin];

        if (fmt == POOL_F32) {
            const float *b1 = (const float *)blk1->data_mem.ptr + off1;
            const float *b2 = (const float *)blk2->data_mem.ptr + off2;
            const float *b3 = (const float *)blk3->data_mem.ptr + off3;
            kernel_tilemajor_f32(b1, nr1, b2, nr2, b3, nr3, 0, ntile,
                                 1, sg2, sg3, (p3 == 0), (p1 == 0 && p2 == 0 && p3 == 0),
                                 c->mode_theory, ngrp, b->gs1, b->gs2, nsgrp4, b->sgrp4,
                                 b->sh_r3, b->sh_out, b->rem_st, b->rem_r3, b->rem_out, b->S);
        } else if (fmt == POOL_BFP16) {
            const int16_t *q1 = (const int16_t *)blk1->data_mem.ptr + off1;
            const int16_t *q2 = (const int16_t *)blk2->data_mem.ptr + off2;
            const int16_t *q3 = (const int16_t *)blk3->data_mem.ptr + off3;
            const float *s1 = (const float *)blk1->scale_mem.ptr + blk1->plane_scale_off[p1 - blk1->p_begin];
            const float *s2 = (const float *)blk2->scale_mem.ptr + blk2->plane_scale_off[ap2 - blk2->p_begin];
            const float *s3 = (const float *)blk3->scale_mem.ptr + blk3->plane_scale_off[ap3 - blk3->p_begin];
            kernel_tilemajor_bfp16(q1, s1, nr1, q2, s2, nr2, q3, s3, nr3, 0, ntile,
                                   1, sg2, sg3, ngrp, b->gs1, b->gs2, nsgrp4, b->sgrp4,
                                   b->sh_r3, b->sh_out, b->rem_st, b->rem_r3, b->rem_out, b->S);
        } else {
            const double *b1 = (const double *)blk1->data_mem.ptr + off1;
            const double *b2 = (const double *)blk2->data_mem.ptr + off2;
            const double *b3 = (const double *)blk3->data_mem.ptr + off3;
            kernel_tilemajor_f64(b1, nr1, b2, nr2, b3, nr3, 0, ntile,
                                 1, sg2, sg3, c->mode_theory, ngrp, b->gs1, b->gs2, nsgrp4, b->sgrp4,
                                 b->sh_r3, b->sh_out, b->rem_st, b->rem_r3, b->rem_out, b->S);
        }
        b->st[1] += omp_get_wtime() - tk0;
    }

    b->st[4] += (double)nact;
    b->st[5] += (double)nact * (double)M2;

    /* Accumulate directly into thread-local active bins (ZERO global mutex!) */
    const double invM2 = has_data ? ((c->mode_theory ? 2.0 * c->cfg.fnl : 1.0) / (double)M2) : 0.0;
    const double tc2 = omp_get_wtime();

    if (c->use_tls_bins) {
        for (int64_t i = 0; i < nact; ++i) {
            const int32_t ab = b->act_abin[i];
            const double w = b->act_wgt[i];
            const double * restrict yr = b->act_yre + i * nlm;
            if (has_data) {
                const double ws = w * b->S[i] * invM2;
                double * restrict dst = (c->mode_theory ? b->tls_thnum : b->tls_num) + (int64_t)ab * nlm;
#pragma omp simd
                for (int j = 0; j < nlm; ++j) dst[j] += yr[j] * ws;
            }
            if (need_thnum) {
                const double *ag = b->act_geo + i * 5;
                const double wf = w * ag[4] * ag[0];
                double * restrict th = b->tls_thnum + (int64_t)ab * nlm;
#pragma omp simd
                for (int j = 0; j < nlm; ++j) th[j] += yr[j] * wf;
            }
            if (need_geom) {
                const double *ag = b->act_geo + i * 5;
                const double wn = w * ag[0];
                const double * restrict y2 = b->act_y2 + i * nlm;
                double * restrict de = b->tls_den + (int64_t)ab * nlm;
#pragma omp simd
                for (int j = 0; j < nlm; ++j) de[j] += y2[j] * wn;
                double * restrict bs = b->tls_bstat + (int64_t)ab * 4;
                bs[0] += wn;
                bs[1] += wn * ag[1];
                bs[2] += wn * ag[2];
                bs[3] += wn * ag[3];
                b->tls_ncfg[ab] += 1;
            }
        }
    } else {
        /* Fallback striped-lock path for gigantic bin tables (>512 MB across threads) */
        for (int64_t i = 0; i < nact; ++i) {
            const int32_t ab = b->act_abin[i];
            const double w = b->act_wgt[i];
            const double * restrict yr = b->act_yre + i * nlm;
#ifdef _OPENMP
            omp_set_lock(&c->bin_locks[ab & 63]);
#endif
            if (has_data) {
                const double ws = w * b->S[i] * invM2;
                double * restrict dst = (c->mode_theory ? c->thnum : c->num) + (int64_t)ab * nlm;
                for (int j = 0; j < nlm; ++j) dst[j] += yr[j] * ws;
            }
            if (need_thnum) {
                const double *ag = b->act_geo + i * 5;
                const double wf = w * ag[4] * ag[0];
                double * restrict th = c->thnum + (int64_t)ab * nlm;
                for (int j = 0; j < nlm; ++j) th[j] += yr[j] * wf;
            }
            if (need_geom) {
                const double *ag = b->act_geo + i * 5;
                const double wn = w * ag[0];
                const double * restrict y2 = b->act_y2 + i * nlm;
                double * restrict de = c->den + (int64_t)ab * nlm;
                for (int j = 0; j < nlm; ++j) de[j] += y2[j] * wn;
                double * restrict bs = c->bstat + (int64_t)ab * 4;
                bs[0] += wn;
                bs[1] += wn * ag[1];
                bs[2] += wn * ag[2];
                bs[3] += wn * ag[3];
                c->ncfg[ab] += 1;
            }
#ifdef _OPENMP
            omp_unset_lock(&c->bin_locks[ab & 63]);
#endif
        }
    }
    b->st[2] += omp_get_wtime() - tc2;
}

/* Helper structs for 3-Block Plane-Window scheduling (Tier 3) */
typedef struct {
    int b0, b1, b2;
    int32_t pt_idx;
} pt_key_t;

typedef struct {
    int b0, b1, b2; /* canonical sorted block IDs b0 <= b1 <= b2 */
    int64_t pt_start, pt_end;
} win_trip_t;

static int cmp_pt_key(const void *a, const void *b)
{
    const pt_key_t *x = (const pt_key_t *)a, *y = (const pt_key_t *)b;
    if (x->b0 != y->b0) return x->b0 - y->b0;
    if (x->b1 != y->b1) return x->b1 - y->b1;
    return x->b2 - y->b2;
}

/* ip = { nring, has_origin, pmax, nmode, ntrip, nlevel, nk, nmu, nt, lmax,
 *        do_model, ntab, req_fmt, allow_bfp16, nthreads, fftw_measure,
 *        mode_theory, need_geom, coef_is_f32, nptrip, nactive_bins }
 * dp = { ratio, kf, fnl, beta, amp, ns, ram_budget_bytes }
 * stats (>= 16 + 5*nlevel doubles):
 *   [0] fft wall s  [1] kernel thread-sum s  [2] config+bin thread-sum s
 *   [3] #ring FFTs  [4] #configs  [5] #pixel-triplets  [6] wall s  [7] #errors
 *   [8] peak_pool_bytes
 *   per level g at 16+5g: wall_s, fmt_used (0=f32,1=bfp16,2=f64), nblk, n_ffts, pool_bytes */
int blm_run(const int64_t *ip, const double *dp, const int64_t *rstart,
            const int32_t *ux, const int32_t *uy, const double *rlo2,
            const void *coef, const void *coef_g,
            const int32_t *tr, const double *tq, const double *tntri,
            const int32_t *levM, const int64_t *levstart,
            const int32_t *tp1, const int32_t *tp2, const int32_t *tp3,
            const int32_t *bin_map,
            const double *ke, const double *mue, const double *te,
            const double *lnk, const double *lnp,
            const double *fbar, const double *gbar,
            const char *scratch_dir,
            double *num, double *den, double *thnum, double *bstat, int64_t *ncfg,
            double *stats, blm_progress_fn progress)
{
    run_ctx_t c;
    memset(&c, 0, sizeof c);
    ylm_ensure_init();

    c.nring = (int)ip[0];
    c.has_origin = (int)ip[1];
    c.pmax = (int)ip[2];
    c.nmode = ip[3];
    c.nlevel = (int)ip[5];
    c.cfg.nk = (int)ip[6];
    c.cfg.nmu = (int)ip[7];
    c.cfg.nt = (int)ip[8];
    c.cfg.lmax = (int)ip[9];
    if (c.cfg.lmax < 0 || c.cfg.lmax > BLM_LMAX || (c.cfg.lmax & 1)) return -1;
    c.cfg.nlm = (c.cfg.lmax / 2 + 1) * (c.cfg.lmax / 2 + 1);
    c.cfg.do_model = (int)ip[10];
    c.cfg.ntab = (int)ip[11];
    c.req_fmt = (int)ip[12];
    c.allow_bfp16 = (int)ip[13];
    c.nthreads = (int)ip[14];
    if (c.nthreads < 1) c.nthreads = omp_get_max_threads();
    c.fftw_flag = ip[15] ? FFTW_MEASURE : FFTW_ESTIMATE;
    c.mode_theory = (int)ip[16];
    c.need_geom = (int)ip[17];
    c.coef_is_f32 = (int)ip[18];
    c.nptrip = ip[19];
    c.nactive_bins = ip[20];

    c.cfg.ratio = dp[0];
    c.cfg.kf = dp[1];
    c.cfg.fnl = dp[2];
    c.cfg.beta = dp[3];
    c.cfg.amp = dp[4];
    c.cfg.ns = dp[5];
    c.ram_budget = dp[6];
    c.cfg.ke = ke;
    c.cfg.mue = mue;
    c.cfg.te = te;
    c.cfg.lnk = lnk;
    c.cfg.lnp = lnp;
    c.cfg.mu_incl_lo = (fabs(mue[0] - 0.5) < 1e-12);
    c.cfg.mu_incl_hi = (fabs(mue[c.cfg.nmu] - 1.0) < 1e-12);
    c.cfg.t_incl_lo = (fabs(te[0] - 0.5) < 1e-12);
    c.cfg.t_incl_hi = (fabs(te[c.cfg.nt] - 1.0) < 1e-12);
    c.kmax2 = (ke[c.cfg.nk] / c.cfg.kf) * (ke[c.cfg.nk] / c.cfg.kf);

    c.rstart = rstart; c.ux = ux; c.uy = uy; c.rlo2 = rlo2;
    c.coef = coef; c.coef_g = (const double *)coef_g;
    c.tr = tr; c.tq = tq; c.tntri = tntri;
    c.levM = levM; c.levstart = levstart;
    c.tp1 = tp1; c.tp2 = tp2; c.tp3 = tp3;
    c.bin_map = bin_map;
    c.fbar = fbar; c.gbar = gbar;
    c.scratch_dir = scratch_dir;
    c.num = num; c.den = den; c.thnum = thnum; c.bstat = bstat; c.ncfg = ncfg;
    c.progress = progress;

    /* Decide TLS bin accumulators vs striped locks (cap TLS bin RAM at 640 MB) */
    size_t per_thr_bin_bytes = 0;
    if (c.num && !c.mode_theory) per_thr_bin_bytes += (size_t)c.nactive_bins * (size_t)c.cfg.nlm * sizeof(double);
    if (c.thnum) per_thr_bin_bytes += (size_t)c.nactive_bins * (size_t)c.cfg.nlm * sizeof(double);
    if (c.need_geom) {
        per_thr_bin_bytes += (size_t)c.nactive_bins * (size_t)c.cfg.nlm * sizeof(double);
        per_thr_bin_bytes += (size_t)c.nactive_bins * (4 * sizeof(double) + sizeof(int64_t));
    }
    const double tls_cap = fmin(8e9, 0.30 * c.ram_budget);
    c.use_tls_bins = ((double)per_thr_bin_bytes * (double)c.nthreads <= tls_cap) ? 1 : 0;
#ifdef _OPENMP
    if (!c.use_tls_bins) {
        for (int i = 0; i < 64; ++i) omp_init_lock(&c.bin_locks[i]);
    }
#endif

    const double tstart = omp_get_wtime();
    c.t_lastcb = tstart;

    int64_t max_nl = 1;
    for (int g = 0; g < c.nlevel; ++g) {
        int64_t nl = levstart[g + 1] - levstart[g];
        if (nl > max_nl) max_nl = nl;
        c.work_total += (double)c.nptrip * (coef ? (double)levM[g] * levM[g] : 1.0) * (double)(nl + 1);
    }
    if (c.work_total <= 0.0) c.work_total = 1.0;

    /* Allocate persistent per-thread buffers ONCE across all grid levels! */
    thr_buf_t *tbufs = calloc((size_t)c.nthreads, sizeof(thr_buf_t));
    if (!tbufs) return -2;
    for (int th = 0; th < c.nthreads; ++th) {
        if (thr_buf_alloc(&c, &tbufs[th], max_nl) != 0) {
            for (int k = 0; k <= th; ++k) thr_buf_free(&tbufs[k]);
            free(tbufs);
            return -2;
        }
    }

    const int np1 = c.pmax + 1;
    int32_t *plane_slot = malloc(sizeof(int32_t) * (size_t)(np1 * c.nring));
    int32_t *nr_plane = malloc(sizeof(int32_t) * (size_t)np1);
    int32_t *rmax_plane = malloc(sizeof(int32_t) * (size_t)np1);
    int64_t *pr_off = malloc(sizeof(int64_t) * (size_t)(np1 + 1));
    unsigned char *used_r = malloc((size_t)c.nring);
    if (!plane_slot || !nr_plane || !rmax_plane || !pr_off || !used_r) {
        for (int th = 0; th < c.nthreads; ++th) thr_buf_free(&tbufs[th]);
        free(tbufs); free(plane_slot); free(nr_plane); free(rmax_plane); free(pr_off); free(used_r);
        return -2;
    }

    /* Global per-plane maximum useful ring index based on k_max */
    for (int p = 0; p < np1; ++p) {
        const double z2 = (p * c.cfg.ratio) * (p * c.cfg.ratio);
        int mr = -1;
        for (int r = 0; r < c.nring; ++r) {
            if (c.rlo2[r] * (1.0 - 1e-12) + z2 < c.kmax2) mr = r;
        }
        rmax_plane[p] = mr;
    }

    double peak_pool_bytes = 0.0;

    /* Main loop over reduced grid levels g = 0 .. nlevel - 1 */
    for (int g = 0; g < c.nlevel && !c.abort; ++g) {
        const double tl0 = omp_get_wtime();
        const int M = levM[g];
        const int64_t M2 = (int64_t)M * M, M2p = pad_tw(M2), ntile = M2p / BLM_TW;
        const int64_t tr0 = levstart[g], tr1 = levstart[g + 1];
        const double unit_work = (coef ? (double)M2 : 1.0) * (double)(tr1 - tr0 + 1);

        if (!coef) {
            /* Theory-only fast path (ring / representative / estimate_work): no FFTs! */
#pragma omp parallel num_threads(c.nthreads)
            {
                const int th = omp_get_thread_num();
                thr_buf_t *tb = &tbufs[th];
#pragma omp for schedule(dynamic, 32)
                for (int64_t pt = 0; pt < c.nptrip; ++pt) {
                    if (c.abort) continue;
                    process_plane_triplet(&c, tb, g, POOL_F32, M2, ntile,
                                          c.tp1[pt], c.tp2[pt], c.tp3[pt],
                                          NULL, NULL, NULL, NULL, NULL, rmax_plane);
                    if ((pt & 127) == 0 && c.progress) {
#pragma omp critical(blm_prog)
                        {
                            c.work_done += unit_work * 128.0;
                            double now = omp_get_wtime();
                            if (now - c.t_lastcb > 0.5) {
                                c.t_lastcb = now;
                                double f = c.work_done / c.work_total;
                                if (f > 1.0) f = 1.0;
                                if (c.progress(f)) c.abort = 1;
                            }
                        }
                    }
                }
            }
            if (stats) {
                stats[16 + 5 * g + 0] = omp_get_wtime() - tl0;
                stats[16 + 5 * g + 1] = 0;
                stats[16 + 5 * g + 2] = 1;
                stats[16 + 5 * g + 3] = 0;
                stats[16 + 5 * g + 4] = 0;
            }
            continue;
        }

        /* Mark rings used at level g and build active (p, r) slot map */
        memset(used_r, 0, (size_t)c.nring);
        for (int64_t t = tr0; t < tr1; ++t) {
            used_r[tr[3 * t]] = 1;
            used_r[tr[3 * t + 1]] = 1;
            used_r[tr[3 * t + 2]] = 1;
        }
        pr_off[0] = 0;
        for (int p = 0; p < np1; ++p) {
            const double z2 = (p * c.cfg.ratio) * (p * c.cfg.ratio);
            int cnt_p = 0;
            for (int r = 0; r < c.nring; ++r) {
                if (used_r[r] && (c.rlo2[r] * (1.0 - 1e-12) + z2 < c.kmax2)) {
                    plane_slot[(int64_t)p * c.nring + r] = cnt_p++;
                } else {
                    plane_slot[(int64_t)p * c.nring + r] = -1;
                }
            }
            nr_plane[p] = cnt_p;
            pr_off[p + 1] = pr_off[p] + cnt_p;
        }
        const int64_t tot_pr = pr_off[np1];
        int32_t *plane_rings = malloc(sizeof(int32_t) * (size_t)(tot_pr > 0 ? tot_pr : 1));
        if (!plane_rings) { c.abort = 2; break; }
        for (int p = 0; p < np1; ++p) {
            for (int r = 0; r < c.nring; ++r) {
                int sl = plane_slot[(int64_t)p * c.nring + r];
                if (sl >= 0) plane_rings[pr_off[p] + sl] = r;
            }
        }

        /* Select pool format (Tier 1 f32/f64 vs Tier 2 bfp16) & block count (Tier 3) */
        int fmt = c.req_fmt;
        if (c.mode_theory && fmt == POOL_BFP16) fmt = POOL_F32; /* exact theory stays float32/64 */
        const double slot_b_f32 = (double)M2p * 8.0;
        const double slot_b_bfp = (double)M2p * 4.0 + (double)ntile * 4.0;
        const double slot_b_f64 = (double)M2p * 16.0;

        double slot_bytes = (fmt == POOL_F64) ? slot_b_f64 : ((fmt == POOL_BFP16) ? slot_b_bfp : slot_b_f32);
        double full_bytes = (double)tot_pr * slot_bytes;
        const double tls_total = c.use_tls_bins ? ((double)per_thr_bin_bytes * (double)c.nthreads) : 0.0;
        const double eff_budget = c.ram_budget - tls_total;

        if (full_bytes > eff_budget && fmt == POOL_F32 && c.allow_bfp16 && !c.mode_theory) {
            if ((double)tot_pr * slot_b_bfp <= eff_budget) {
                fmt = POOL_BFP16;
                slot_bytes = slot_b_bfp;
                full_bytes = (double)tot_pr * slot_bytes;
            }
        }

        /* Create FFTW plan for this grid level */
        fftwf_plan pf32 = NULL;
        fftw_plan pf64 = NULL;
        if (fmt == POOL_F32 || fmt == POOL_BFP16) {
            cplx32 *sc = fftwf_malloc(sizeof(cplx32) * (size_t)M2);
            if (sc) {
                pf32 = fftwf_plan_dft_2d(M, M, (fftwf_complex *)sc, (fftwf_complex *)sc,
                                         FFTW_BACKWARD, c.fftw_flag);
                fftwf_free(sc);
            }
            if (!pf32) { free(plane_rings); c.abort = 3; break; }
        } else {
            cplx64 *sc = fftw_malloc(sizeof(cplx64) * (size_t)M2);
            if (sc) {
                pf64 = fftw_plan_dft_2d(M, M, (fftw_complex *)sc, (fftw_complex *)sc,
                                        FFTW_BACKWARD, c.fftw_flag);
                fftw_free(sc);
            }
            if (!pf64) { free(plane_rings); c.abort = 3; break; }
        }

        double lvl_fft_s = 0.0;
        int64_t lvl_nffts = 0;
        double lvl_pool_bytes = 0.0;
        int nblk_used = 1;

        if (full_bytes <= eff_budget) {
            /* --- TIER 1 / TIER 2: Single Shared Pool Covering All Planes 0..pmax --- */
            plane_blk_t blk;
            memset(&blk, 0, sizeof blk);
            blk.blk_id = 0;
            blk.p_begin = 0;
            blk.p_end = np1;
            blk.plane_off_elems = malloc(sizeof(size_t) * (size_t)np1);
            blk.plane_scale_off = (fmt == POOL_BFP16) ? malloc(sizeof(size_t) * (size_t)np1) : NULL;
            if (!blk.plane_off_elems || (fmt == POOL_BFP16 && !blk.plane_scale_off)) {
                free(blk.plane_off_elems); free(blk.plane_scale_off);
                free(plane_rings);
                if (pf32) fftwf_destroy_plan(pf32);
                if (pf64) fftw_destroy_plan(pf64);
                c.abort = 2; break;
            }
            size_t cur_el = 0, cur_sc = 0;
            for (int p = 0; p < np1; ++p) {
                blk.plane_off_elems[p] = cur_el;
                cur_el += (size_t)nr_plane[p] * (size_t)(2 * M2p);
                if (fmt == POOL_BFP16) {
                    blk.plane_scale_off[p] = cur_sc;
                    cur_sc += (size_t)nr_plane[p] * (size_t)ntile;
                }
            }
            const size_t el_sz = (fmt == POOL_F64) ? sizeof(double) : ((fmt == POOL_BFP16) ? sizeof(int16_t) : sizeof(float));
            const size_t data_bytes = cur_el * el_sz;
            const size_t sc_bytes = cur_sc * sizeof(float);
            lvl_pool_bytes = (double)(data_bytes + sc_bytes);
            if (lvl_pool_bytes > peak_pool_bytes) peak_pool_bytes = lvl_pool_bytes;

            int rc_m = mem_blk_alloc(&blk.data_mem, data_bytes, NULL);
            if (rc_m == 0 && fmt == POOL_BFP16)
                rc_m = mem_blk_alloc(&blk.scale_mem, sc_bytes, NULL);

            if (rc_m != 0) {
                mem_blk_free(&blk.data_mem);
                mem_blk_free(&blk.scale_mem);
                free(blk.plane_off_elems);
                free(blk.plane_scale_off);
                free(plane_rings);
                if (pf32) fftwf_destroy_plan(pf32);
                if (pf64) fftw_destroy_plan(pf64);
                c.abort = 2;
                break;
            }

            if (populate_plane_block(&c, M, fmt, plane_slot, nr_plane, plane_rings, pr_off,
                                     pf32, pf64, &blk, &lvl_fft_s, &lvl_nffts) != 0) {
                c.abort = 2;
            } else {
#pragma omp parallel num_threads(c.nthreads)
                {
                    const int th = omp_get_thread_num();
                    thr_buf_t *tb = &tbufs[th];
                    const int64_t ch = (c.nptrip > 2048) ? 8 : 1;
#pragma omp for schedule(dynamic, ch)
                    for (int64_t pt = 0; pt < c.nptrip; ++pt) {
                        if (c.abort) continue;
                        process_plane_triplet(&c, tb, g, fmt, M2, ntile,
                                              c.tp1[pt], c.tp2[pt], c.tp3[pt],
                                              &blk, &blk, &blk,
                                              plane_slot, nr_plane, rmax_plane);
                        if ((pt & 63) == 0 && c.progress) {
#pragma omp critical(blm_prog)
                            {
                                c.work_done += unit_work * 64.0;
                                double now = omp_get_wtime();
                                if (now - c.t_lastcb > 0.5) {
                                    c.t_lastcb = now;
                                    double f = c.work_done / c.work_total;
                                    if (f > 1.0) f = 1.0;
                                    if (c.progress(f)) c.abort = 1;
                                }
                            }
                        }
                    }
                }
            }
            mem_blk_free(&blk.data_mem);
            mem_blk_free(&blk.scale_mem);
            free(blk.plane_off_elems);
            free(blk.plane_scale_off);
        } else {
            /* --- TIER 3: 3-Block Plane-Window RAM Cache (Zero Disk I/O, Arbitrary N!) --- */
            int max_nr_p = 1;
            for (int p = 0; p < np1; ++p) if (nr_plane[p] > max_nr_p) max_nr_p = nr_plane[p];
            const double max_plane_b = (double)max_nr_p * slot_bytes;
            int B = (int)floor(eff_budget / (3.0 * max_plane_b));
            if (B < 1) {
                free(plane_rings);
                if (pf32) fftwf_destroy_plan(pf32);
                if (pf64) fftw_destroy_plan(pf64);
                c.abort = 2;
                break;
            }
            if (B >= np1) B = np1;
            const int nblk = (np1 + B - 1) / B;
            nblk_used = nblk;

            /* Group all plane triplets by sorted canonical block triple (b0 <= b1 <= b2) */
            pt_key_t *keys = malloc(sizeof(pt_key_t) * (size_t)c.nptrip);
            int32_t *pt_order = malloc(sizeof(int32_t) * (size_t)c.nptrip);
            if (!keys || !pt_order) {
                free(keys); free(pt_order); free(plane_rings);
                if (pf32) fftwf_destroy_plan(pf32);
                if (pf64) fftw_destroy_plan(pf64);
                c.abort = 2;
                break;
            }
            for (int64_t pt = 0; pt < c.nptrip; ++pt) {
                int x = c.tp1[pt] / B, y = abs(c.tp2[pt]) / B, z = abs(c.tp3[pt]) / B;
                int t;
                if (y < x) { t = x; x = y; y = t; }
                if (z < y) { t = y; y = z; z = t; }
                if (y < x) { t = x; x = y; y = t; }
                keys[pt].b0 = x; keys[pt].b1 = y; keys[pt].b2 = z;
                keys[pt].pt_idx = (int32_t)pt;
            }
            qsort(keys, (size_t)c.nptrip, sizeof(pt_key_t), cmp_pt_key);
            int64_t nwin = 0;
            win_trip_t *wins = malloc(sizeof(win_trip_t) * (size_t)(c.nptrip + 1));
            if (!wins) {
                free(keys); free(pt_order); free(plane_rings);
                if (pf32) fftwf_destroy_plan(pf32);
                if (pf64) fftw_destroy_plan(pf64);
                c.abort = 2; break;
            }
            for (int64_t i = 0; i < c.nptrip; ++i) {
                pt_order[i] = keys[i].pt_idx;
                if (i == 0 || keys[i].b0 != keys[i - 1].b0 ||
                    keys[i].b1 != keys[i - 1].b1 || keys[i].b2 != keys[i - 1].b2) {
                    if (nwin > 0) wins[nwin - 1].pt_end = i;
                    wins[nwin].b0 = keys[i].b0;
                    wins[nwin].b1 = keys[i].b1;
                    wins[nwin].b2 = keys[i].b2;
                    wins[nwin].pt_start = i;
                    ++nwin;
                }
            }
            if (nwin > 0) wins[nwin - 1].pt_end = c.nptrip;
            free(keys);

            /* Greedy Gray-like ordering of `wins` to maximize cache hits across 3 slots */
            unsigned char *wvis = calloc((size_t)(nwin > 0 ? nwin : 1), 1);
            int *wseq = malloc(sizeof(int) * (size_t)(nwin > 0 ? nwin : 1));
            if (!wvis || !wseq) {
                free(wvis); free(wseq); free(wins); free(pt_order); free(plane_rings);
                if (pf32) fftwf_destroy_plan(pf32);
                if (pf64) fftw_destroy_plan(pf64);
                c.abort = 2; break;
            }
            int64_t first_pending = 0;
            int cur_tags[3] = {-1, -1, -1};
            for (int64_t step = 0; step < nwin; ++step) {
                int best = -1, best_miss = 99;
                while (first_pending < nwin && wvis[first_pending]) ++first_pending;
                /* Bound scheduling to O(windows * 512); ordering changes no sums. */
                int candidates = 0;
                for (int64_t w = first_pending; w < nwin && candidates < 512; ++w) {
                    if (wvis[w]) continue;
                    ++candidates;
                    int req[3] = {wins[w].b0, wins[w].b1, wins[w].b2};
                    int uniq[3], nu = 0;
                    for (int k = 0; k < 3; ++k) {
                        int dup = 0;
                        for (int u = 0; u < nu; ++u) if (uniq[u] == req[k]) dup = 1;
                        if (!dup) uniq[nu++] = req[k];
                    }
                    int miss = 0;
                    for (int u = 0; u < nu; ++u) {
                        if (uniq[u] != cur_tags[0] && uniq[u] != cur_tags[1] && uniq[u] != cur_tags[2])
                            ++miss;
                    }
                    if (miss < best_miss) {
                        best_miss = miss;
                        best = (int)w;
                        if (miss == 0) break;
                    }
                }
                if (best < 0) break; /* all windows visited */
                wvis[best] = 1;
                wseq[step] = best;
                /* Simulate LRU update on cur_tags */
                int req[3] = {wins[best].b0, wins[best].b1, wins[best].b2};
                for (int k = 0; k < 3; ++k) {
                    int b_id = req[k];
                    if (cur_tags[0] == b_id || cur_tags[1] == b_id || cur_tags[2] == b_id) continue;
                    for (int s = 0; s < 3; ++s) {
                        if (cur_tags[s] != req[0] && cur_tags[s] != req[1] && cur_tags[s] != req[2]) {
                            cur_tags[s] = b_id;
                            break;
                        }
                    }
                }
            }
            free(wvis);

            /* Allocate 3 fixed plane-block cache slots */
            const size_t el_sz = (fmt == POOL_F64) ? sizeof(double) : ((fmt == POOL_BFP16) ? sizeof(int16_t) : sizeof(float));
            const size_t max_blk_elems = (size_t)B * (size_t)max_nr_p * (size_t)(2 * M2p);
            const size_t max_blk_scales = (size_t)B * (size_t)max_nr_p * (size_t)ntile;
            plane_blk_t slots[3];
            memset(slots, 0, sizeof slots);
            int alloc_ok = 1;
            for (int s = 0; s < 3; ++s) {
                slots[s].blk_id = -1;
                slots[s].plane_off_elems = malloc(sizeof(size_t) * (size_t)B);
                slots[s].plane_scale_off = (fmt == POOL_BFP16) ? malloc(sizeof(size_t) * (size_t)B) : NULL;
                if (!slots[s].plane_off_elems || (fmt == POOL_BFP16 && !slots[s].plane_scale_off) || mem_blk_alloc(&slots[s].data_mem, max_blk_elems * el_sz, NULL) != 0)
                    alloc_ok = 0;
                if (alloc_ok && fmt == POOL_BFP16 && mem_blk_alloc(&slots[s].scale_mem, max_blk_scales * sizeof(float), NULL) != 0)
                    alloc_ok = 0;
            }
            lvl_pool_bytes = 3.0 * (double)(max_blk_elems * el_sz + (fmt == POOL_BFP16 ? max_blk_scales * sizeof(float) : 0));
            if (lvl_pool_bytes > peak_pool_bytes) peak_pool_bytes = lvl_pool_bytes;

            int disk_fd = -1;
            const size_t disk_data_bytes = (size_t)tot_pr * (size_t)(2 * M2p) * el_sz;
            const size_t disk_scale_bytes = fmt == POOL_BFP16 ? (size_t)tot_pr * (size_t)ntile * sizeof(float) : 0;
            const int use_disk = c.scratch_dir && c.scratch_dir[0];
            if (alloc_ok && use_disk) {
                disk_fd = create_scratch_file(c.scratch_dir, disk_data_bytes + disk_scale_bytes);
                if (disk_fd < 0) alloc_ok = 0;
                if (stats && stats[9] < (double)(disk_data_bytes + disk_scale_bytes))
                    stats[9] = (double)(disk_data_bytes + disk_scale_bytes);
                /* Stage each transform ONCE; reuse a RAM slot for bounded writes. */
                for (int bid = 0; bid < nblk && alloc_ok; ++bid) {
                    plane_blk_t *pb = &slots[0];
                    setup_block_offsets(pb, bid, B, np1, nr_plane, M2p, ntile, fmt);
                    if (populate_plane_block(&c, M, fmt, plane_slot, nr_plane, plane_rings, pr_off,
                                             pf32, pf64, pb, &lvl_fft_s, &lvl_nffts) != 0 ||
                        transfer_block(disk_fd, 1, pb, pr_off, M2p, ntile, el_sz, fmt, disk_data_bytes) != 0)
                        alloc_ok = 0;
                }
                slots[0].blk_id = -1;
                if (!alloc_ok) c.abort = 4;
            }
            if (!alloc_ok) {
                if (!c.abort) c.abort = 2;
            } else {
                for (int64_t step = 0; step < nwin && !c.abort; ++step) {
                    const win_trip_t *w = &wins[wseq[step]];
                    const int req[3] = {w->b0, w->b1, w->b2};
                    for (int k = 0; k < 3; ++k) {
                        const int bid = req[k];
                        if (slots[0].blk_id == bid || slots[1].blk_id == bid || slots[2].blk_id == bid)
                            continue;
                        /* Evict a slot not needed by `w` */
                        int ev = 0;
                        for (int s = 0; s < 3; ++s) {
                            if (slots[s].blk_id != req[0] && slots[s].blk_id != req[1] && slots[s].blk_id != req[2]) {
                                ev = s;
                                break;
                            }
                        }
                        setup_block_offsets(&slots[ev], bid, B, np1, nr_plane, M2p, ntile, fmt);
                        const int rc_load = use_disk
                            ? transfer_block(disk_fd, 0, &slots[ev], pr_off, M2p, ntile, el_sz, fmt, disk_data_bytes)
                            : populate_plane_block(&c, M, fmt, plane_slot, nr_plane, plane_rings, pr_off,
                                                   pf32, pf64, &slots[ev], &lvl_fft_s, &lvl_nffts);
                        if (rc_load != 0) {
                            c.abort = use_disk ? 4 : 2;
                            break;
                        }
                    }
                    if (c.abort) break;

#pragma omp parallel num_threads(c.nthreads)
                    {
                        const int th = omp_get_thread_num();
                        thr_buf_t *tb = &tbufs[th];
#pragma omp for schedule(dynamic, 4)
                        for (int64_t idx = w->pt_start; idx < w->pt_end; ++idx) {
                            const int32_t pt = pt_order[idx];
                            const int p1 = c.tp1[pt], p2 = c.tp2[pt], p3 = c.tp3[pt];
                            const int id1 = p1 / B, id2 = abs(p2) / B, id3 = abs(p3) / B;
                            const plane_blk_t *s1 = (slots[0].blk_id == id1) ? &slots[0] : ((slots[1].blk_id == id1) ? &slots[1] : &slots[2]);
                            const plane_blk_t *s2 = (slots[0].blk_id == id2) ? &slots[0] : ((slots[1].blk_id == id2) ? &slots[1] : &slots[2]);
                            const plane_blk_t *s3 = (slots[0].blk_id == id3) ? &slots[0] : ((slots[1].blk_id == id3) ? &slots[1] : &slots[2]);
                            process_plane_triplet(&c, tb, g, fmt, M2, ntile, p1, p2, p3,
                                                  s1, s2, s3, plane_slot, nr_plane, rmax_plane);
                        }
                    }
                    c.work_done += unit_work * (double)(w->pt_end - w->pt_start);
                    double now = omp_get_wtime();
                    if (c.progress && now - c.t_lastcb > 0.5) {
                        c.t_lastcb = now;
                        if (c.progress(fmin(1.0, c.work_done / c.work_total))) c.abort = 1;
                    }
                }
            }

            if (disk_fd >= 0) close(disk_fd);
            for (int s = 0; s < 3; ++s) {
                mem_blk_free(&slots[s].data_mem);
                mem_blk_free(&slots[s].scale_mem);
                free(slots[s].plane_off_elems);
                free(slots[s].plane_scale_off);
            }
            free(wseq);
            free(wins);
            free(pt_order);
        }

        if (pf32) fftwf_destroy_plan(pf32);
        if (pf64) fftw_destroy_plan(pf64);
        free(plane_rings);

        c.st[0] += lvl_fft_s;
        c.st[3] += (double)lvl_nffts;
        if (stats) {
            stats[16 + 5 * g + 0] = omp_get_wtime() - tl0;
            stats[16 + 5 * g + 1] = (double)fmt;
            stats[16 + 5 * g + 2] = (double)nblk_used;
            stats[16 + 5 * g + 3] = (double)lvl_nffts;
            stats[16 + 5 * g + 4] = lvl_pool_bytes;
        }
    }

    /* Parallel lock-free final reduction of thread-local bin accumulators! */
    if (!c.abort && c.use_tls_bins) {
        const int64_t nb = c.nactive_bins;
        const int nlm = c.cfg.nlm;
#pragma omp parallel for schedule(static) num_threads(c.nthreads)
        for (int64_t ab = 0; ab < nb; ++ab) {
            for (int th = 0; th < c.nthreads; ++th) {
                const thr_buf_t *tb = &tbufs[th];
                if (c.num && tb->tls_num) {
                    const double *src = tb->tls_num + ab * nlm;
                    double *dst = c.num + ab * nlm;
                    for (int j = 0; j < nlm; ++j) dst[j] += src[j];
                }
                if (c.thnum && tb->tls_thnum) {
                    const double *src = tb->tls_thnum + ab * nlm;
                    double *dst = c.thnum + ab * nlm;
                    for (int j = 0; j < nlm; ++j) dst[j] += src[j];
                }
                if (c.need_geom && c.den && tb->tls_den) {
                    const double *src = tb->tls_den + ab * nlm;
                    double *dst = c.den + ab * nlm;
                    for (int j = 0; j < nlm; ++j) dst[j] += src[j];
                }
                if (c.need_geom && c.bstat && tb->tls_bstat) {
                    const double *src = tb->tls_bstat + ab * 4;
                    double *dst = c.bstat + ab * 4;
                    dst[0] += src[0]; dst[1] += src[1]; dst[2] += src[2]; dst[3] += src[3];
                }
                if (c.need_geom && c.ncfg && tb->tls_ncfg) {
                    c.ncfg[ab] += tb->tls_ncfg[ab];
                }
            }
        }
    }

    /* Completion is serial and follows the final bin reduction. */
    if (!c.abort && c.progress && c.progress(1.0)) c.abort = 1;

    for (int th = 0; th < c.nthreads; ++th) {
        c.st[1] += tbufs[th].st[1];
        c.st[2] += tbufs[th].st[2];
        c.st[4] += tbufs[th].st[4];
        c.st[5] += tbufs[th].st[5];
        c.nerr += tbufs[th].nerr;
        thr_buf_free(&tbufs[th]);
    }
    free(tbufs);
    free(plane_slot); free(nr_plane); free(rmax_plane); free(pr_off); free(used_r);

#ifdef _OPENMP
    if (!c.use_tls_bins) {
        for (int i = 0; i < 64; ++i) omp_destroy_lock(&c.bin_locks[i]);
    }
#endif

    if (stats) {
        for (int i = 0; i < 6; ++i) stats[i] = c.st[i];
        stats[6] = omp_get_wtime() - tstart;
        stats[7] = (double)c.nerr;
        stats[8] = peak_pool_bytes;
    }
    if (c.abort == 2) return -2;
    if (c.abort == 3) return -3;
    if (c.abort == 4) return -5; /* scratch allocation / read / write failure */
    if (c.abort == 1) return 1;
    return c.nerr ? -4 : 0;
}
