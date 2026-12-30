// Constrained Monte Carlo for Zeitlin's matrix model of 2D flow on the sphere.
// Same algorithm and conventions as python/zeitlin.py and python/cmc.py.  C++17; matrix products go to BLAS
// when compiled with USE_BLAS, and otherwise to the built-in kernels below, which are faster at these sizes on one core.
// Faster version of zeitlin_mc.cpp / zeitlin_band.cpp: same method, equations, tolerances, options and output files.
//
//   zeitlin_fast --N 32 --init W0.bin --traj 5000 --eps 0.05 --steps 8 --seed 1 --every 1 --out run
//   options: --E value (default: energy of W0)   --energy-only   --no-gram   --no-reverse-check
//            --band lo,hi,g: scale the velocity made by degrees lo..hi by g (g = 0 switches it off).  Flow and sampler
//                           then use the energy with those degrees weighted by g, so eigenvalues, that energy and L are conserved
//            --dump k: with --flow, append W to <out>_dump.bin every k steps
//            --cdump k: in sampler runs, append W to <out>_dump.bin every k trajectories (the only change from zeitlin_fast.cpp)
//            --burn n: n trajectories that tune eps toward 80% acceptance; eps is then frozen for the main run
//            --accelerated: predict multipliers and check the full reverse path before accepting
//            --audit-reversibility: with --accelerated, reverse even proposals rejected by Metropolis
//            --until n: stop at absolute move n (including --burn), save <out>.state
//            --resume state: supply the corresponding _final.bin as --init and the original --E
//            --pause-file path: with --until, checkpoint after a move if path exists
//   zeitlin_fast --N 32 --init W0.bin --flow 1000 --dt 0.05 --record 5 --out run      (fluid motion to t = 1000)
//   zeitlin_fast --N 32 --init W0.bin --check p.bin --eps 0.03 --steps 5 --out chk      (deterministic steps, for tests)
//
// Matrices on disk: raw complex128, row major.  Output: <out>.csv and <out>_final.bin.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<double>;

struct Mat {  // N x N complex, split storage so that the inner loops vectorize
    int n = 0;
    Vec re, im;
    Mat() {}
    explicit Mat(int n) : n(n), re(size_t(n) * n, 0.0), im(size_t(n) * n, 0.0) {}
};

static double dot(const Mat& a, const Mat& b) {  // Re tr(a^dagger b)
    double s = 0;
    const size_t m = a.re.size();
    for (size_t i = 0; i < m; ++i) s += a.re[i] * b.re[i] + a.im[i] * b.im[i];
    return s;
}
static void axpy(double t, const Mat& a, Mat& b) {
    const size_t m = a.re.size();
    for (size_t i = 0; i < m; ++i) { b.re[i] += t * a.re[i]; b.im[i] += t * a.im[i]; }
}

// ---- matrix multiplication ----
// C (m x n) += sign * A (m x k) * op(B),  op(B) = B or B^dagger.  upper: only the upper triangle of C is needed.
#ifdef USE_BLAS
#ifndef BLAS_DGEMM
#define BLAS_DGEMM cblas_dgemm
#endif
extern "C" void BLAS_DGEMM(int order, int transa, int transb, int m, int n, int k, double alpha, const double* a, int lda, const double* b, int ldb, double beta, double* c, int ldc);

static void gemm(int m, int n, int k, double sign, const double* ar, const double* ai, int lda, const double* br, const double* bi, int ldb,
                 bool dagger, double* cr, double* ci, int ldc, bool upper = false) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    if (upper && m > 32) {  // block rows, each from its diagonal block to the right
        for (int i = 0; i < m; i += 32) {
            const size_t c = size_t(i) * ldc + i, o = dagger ? size_t(i) * ldb : size_t(i);
            gemm(std::min(32, m - i), n - i, k, sign, ar + size_t(i) * lda, ai + size_t(i) * lda, lda, br + o, bi + o, ldb, dagger, cr + c, ci + c, ldc);
        }
        return;
    }
    const int row = 101, no = 111, tb = dagger ? 112 : 111;  // CBLAS constants
    const double si = dagger ? -sign : sign;                 // sign of Im op(B)
    BLAS_DGEMM(row, no, tb, m, n, k, sign, ar, lda, br, ldb, 1.0, cr, ldc);
    BLAS_DGEMM(row, no, tb, m, n, k, -si, ai, lda, bi, ldb, 1.0, cr, ldc);
    BLAS_DGEMM(row, no, tb, m, n, k, si, ar, lda, bi, ldb, 1.0, ci, ldc);
    BLAS_DGEMM(row, no, tb, m, n, k, sign, ai, lda, br, ldb, 1.0, ci, ldc);
}
#else
// Packed complex micro-kernels (GCC/Clang vector extensions): MR rows by NV vectors of VL doubles, sized to the register file.
#if defined(__AVX512F__)
enum { VL = 8, NV = 1, MR = 12 };
#elif defined(__aarch64__)
enum { VL = 2, NV = 2, MR = 4 };
#else
enum { VL = 4, NV = 1, MR = 6 };
#endif
enum { NR = VL * NV };
typedef double vd __attribute__((vector_size(VL * 8)));
typedef double vdu __attribute__((vector_size(VL * 8), aligned(8)));

// C (M x NR) += (ar + i ai) (M x k, row stride lda) * packed B (k x NR; each row holds NR real parts, then NR imaginary parts)
template <int M>
static void kernel(int k, const double* __restrict ar, const double* __restrict ai, int lda, const double* __restrict pb, bool neg,
                   double* __restrict cr, double* __restrict ci, int ldc, int cols) {
    vd r[M][NV], q[M][NV];
    for (int u = 0; u < M; ++u) for (int v = 0; v < NV; ++v) r[u][v] = q[u][v] = vd{};
    for (int t = 0; t < k; ++t, pb += 2 * NR) {
        const vd* b = reinterpret_cast<const vd*>(pb);
#pragma GCC unroll 12
        for (int u = 0; u < M; ++u) {
            const double x = ar[size_t(u) * lda + t], y = ai[size_t(u) * lda + t];
#pragma GCC unroll 2
            for (int v = 0; v < NV; ++v) { r[u][v] += x * b[v]; q[u][v] += x * b[NV + v]; }
#pragma GCC unroll 2
            for (int v = 0; v < NV; ++v) { r[u][v] -= y * b[NV + v]; q[u][v] += y * b[v]; }
        }
    }
    for (int u = 0; u < M; ++u) {
        double *c = cr + size_t(u) * ldc, *d = ci + size_t(u) * ldc;
        if (cols == NR) {
            for (int v = 0; v < NV; ++v) {
                vdu &x = *reinterpret_cast<vdu*>(c + v * VL), &y = *reinterpret_cast<vdu*>(d + v * VL);
                if (neg) { x -= r[u][v]; y -= q[u][v]; } else { x += r[u][v]; y += q[u][v]; }
            }
        } else {
            const double f = neg ? -1 : 1;
            for (int w = 0; w < cols; ++w) { c[w] += f * r[u][w / VL][w % VL]; d[w] += f * q[u][w / VL][w % VL]; }
        }
    }
}
template <int M>
static void kernel_edge(int m, int k, const double* ar, const double* ai, int lda, const double* pb, bool neg, double* cr, double* ci, int ldc, int cols) {
    if (m == M) kernel<M>(k, ar, ai, lda, pb, neg, cr, ci, ldc, cols);
    else if constexpr (M > 1) kernel_edge<M - 1>(m, k, ar, ai, lda, pb, neg, cr, ci, ldc, cols);
}
static void gemm(int m, int n, int k, double sign, const double* ar, const double* ai, int lda, const double* br, const double* bi, int ldb,
                 bool dagger, double* cr, double* ci, int ldc, bool upper = false) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    static thread_local std::vector<vd> buf;
    if (buf.size() < size_t(2) * NV * k) buf.resize(size_t(2) * NV * k);
    double* pb = reinterpret_cast<double*>(buf.data());
    for (int j = 0; j < n; j += NR) {
        const int cols = std::min<int>(NR, n - j);
        double* p = pb;
        if (cols < NR) std::fill(pb, pb + size_t(2) * NR * k, 0.0);
        if (dagger && cols == NR) for (int t = 0; t < k; ++t, p += 2 * NR) { for (int u = 0; u < NR; ++u) p[u] = br[size_t(j + u) * ldb + t]; for (int u = 0; u < NR; ++u) p[NR + u] = -bi[size_t(j + u) * ldb + t]; }
        else if (dagger) for (int t = 0; t < k; ++t, p += 2 * NR) for (int u = 0; u < cols; ++u) { p[u] = br[size_t(j + u) * ldb + t]; p[NR + u] = -bi[size_t(j + u) * ldb + t]; }
        else if (cols == NR) for (int t = 0; t < k; ++t, p += 2 * NR) { std::memcpy(p, br + size_t(t) * ldb + j, NR * 8); std::memcpy(p + NR, bi + size_t(t) * ldb + j, NR * 8); }
        else for (int t = 0; t < k; ++t, p += 2 * NR) for (int u = 0; u < cols; ++u) { p[u] = br[size_t(t) * ldb + j + u]; p[NR + u] = bi[size_t(t) * ldb + j + u]; }
        const int mm = upper ? std::min(m, j + cols) : m;  // rows below the diagonal are not needed
        int i = 0;
        for (; i < mm; ) {
            int h = mm - i;                                // rows left: whole blocks, the last two evened out
            h = h >= 2 * MR || h == MR ? int(MR) : h > MR ? (h + 1) / 2 : h;
            const size_t a = size_t(i) * lda, c = size_t(i) * ldc + j;
            if (h == MR) kernel<MR>(k, ar + a, ai + a, lda, pb, sign < 0, cr + c, ci + c, ldc, cols);
            else kernel_edge<MR - 1>(h, k, ar + a, ai + a, lda, pb, sign < 0, cr + c, ci + c, ldc, cols);
            i += h;
        }
    }
}
#endif
// c = a b, or c = a b^dagger
static void mul(const Mat& a, const Mat& b, Mat& c, bool dagger = false, bool upper = false) {
    std::fill(c.re.begin(), c.re.end(), 0.0);
    std::fill(c.im.begin(), c.im.end(), 0.0);
    gemm(a.n, a.n, a.n, 1.0, a.re.data(), a.im.data(), a.n, b.re.data(), b.im.data(), a.n, dagger, c.re.data(), c.im.data(), a.n, upper);
}
// inverse in place of a matrix whose Hermitian part is positive definite: no pivoting; recursive, so the work is in gemm
static void inverse(int n, double* a, double* b, int ld, int depth = 0) {
    if (n <= 8) {
        for (int k = 0; k < n; ++k) {
            double* __restrict kr = a + size_t(k) * ld;
            double* __restrict ki = b + size_t(k) * ld;
            const double x = kr[k], y = ki[k], d = x * x + y * y, pr = x / d, pi = -y / d;
            kr[k] = 1.0; ki[k] = 0.0;
            for (int j = 0; j < n; ++j) { const double u = kr[j], v = ki[j]; kr[j] = u * pr - v * pi; ki[j] = u * pi + v * pr; }
            for (int i = 0; i < n; ++i) {
                if (i == k) continue;
                double* __restrict r = a + size_t(i) * ld;
                double* __restrict s = b + size_t(i) * ld;
                const double u = r[k], v = s[k];
                r[k] = 0.0; s[k] = 0.0;
                for (int j = 0; j < n; ++j) { r[j] -= u * kr[j] - v * ki[j]; s[j] -= u * ki[j] + v * kr[j]; }
            }
        }
        return;
    }
    const int p = (n / 2 + 3) / 4 * 4, q = n - p;
    double *a12 = a + p, *b12 = b + p, *a21 = a + size_t(p) * ld, *b21 = b + size_t(p) * ld, *a22 = a21 + p, *b22 = b21 + p;
    inverse(p, a, b, ld, depth + 1);
    static thread_local Vec scratch[32];  // one per level of the recursion
    Vec& t = scratch[depth];
    t.assign(size_t(p) * q * 4, 0.0);
    double *tr = &t[0], *ti = tr + size_t(p) * q, *ur = ti + size_t(p) * q, *ui = ur + size_t(p) * q;
    gemm(p, q, p, 1, a, b, ld, a12, b12, ld, false, tr, ti, q);        // T = A11^-1 A12
    gemm(q, p, p, 1, a21, b21, ld, a, b, ld, false, ur, ui, p);        // U = A21 A11^-1
    gemm(q, q, p, -1, a21, b21, ld, tr, ti, q, false, a22, b22, ld);   // Schur complement
    inverse(q, a22, b22, ld, depth + 1);
    for (int i = 0; i < p; ++i) for (int j = 0; j < q; ++j) a12[size_t(i) * ld + j] = b12[size_t(i) * ld + j] = 0;
    for (int i = 0; i < q; ++i) for (int j = 0; j < p; ++j) a21[size_t(i) * ld + j] = b21[size_t(i) * ld + j] = 0;
    gemm(p, q, q, -1, tr, ti, q, a22, b22, ld, false, a12, b12, ld);
    gemm(q, p, q, -1, a22, b22, ld, ur, ui, p, false, a21, b21, ld);
    gemm(p, p, q, -1, tr, ti, q, a21, b21, ld, false, a, b, ld);
}
static void mirror(Mat& a) {  // make a Hermitian from its upper triangle
    const int n = a.n;
    for (int i = 0; i < n; ++i) {
        a.im[size_t(i) * n + i] = 0;
        for (int j = i + 1; j < n; ++j) { a.re[size_t(j) * n + i] = a.re[size_t(i) * n + j]; a.im[size_t(j) * n + i] = -a.im[size_t(i) * n + j]; }
    }
}
// g = i (A - A^dagger) / N
static void i_antiherm(const Mat& A, Mat& g) {
    const int n = A.n;
    const double f = 1.0 / n;
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) {
            const double r = A.re[size_t(i) * n + j] - A.re[size_t(j) * n + i], s = A.im[size_t(i) * n + j] + A.im[size_t(j) * n + i];
            g.re[size_t(i) * n + j] = g.re[size_t(j) * n + i] = -f * s;
            g.im[size_t(i) * n + j] = f * r; g.im[size_t(j) * n + i] = -f * r;
        }
}
// Q = 2 (I - i eps q / 2)^{-1} - I.  The matrix has Hermitian part I, so elimination needs no pivoting.
static void cayley(const Mat& q, double eps, Mat& Q) {
    const int n = q.n;
    const double h = 0.5 * eps;
    for (size_t t = 0; t < q.re.size(); ++t) { Q.re[t] = h * q.im[t]; Q.im[t] = -h * q.re[t]; }
    for (int i = 0; i < n; ++i) Q.re[size_t(i) * n + i] += 1.0;
    inverse(n, Q.re.data(), Q.im.data(), n);
    for (auto& v : Q.re) v *= 2.0;
    for (auto& v : Q.im) v *= 2.0;
    for (int i = 0; i < n; ++i) Q.re[size_t(i) * n + i] -= 1.0;
}

// Eigenvectors of a symmetric tridiagonal matrix (implicit QL); z is n x n, columns are vectors.
static void tridiag_eig(Vec& d, Vec e, Vec& z) {
    const int n = int(d.size());
    z.assign(size_t(n) * n, 0.0);
    for (int i = 0; i < n; ++i) z[size_t(i) * n + i] = 1.0;
    e.resize(n, 0.0);
    for (int l = 0; l < n; ++l) {
        for (int iter = 0;; ++iter) {
            int m = l;
            for (; m < n - 1; ++m) { const double s = std::fabs(d[m]) + std::fabs(d[m + 1]); if (std::fabs(e[m]) <= 1e-16 * s) break; }
            if (m == l) break;
            if (iter > 200) throw std::runtime_error("tridiagonal eigen-solver did not converge");
            double g = (d[l + 1] - d[l]) / (2 * e[l]), r = std::hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
            double s = 1, c = 1, p = 0;
            int i = m - 1;
            for (; i >= l; --i) {
                double f = s * e[i], b = c * e[i];
                e[i + 1] = r = std::hypot(f, g);
                if (r == 0) { d[i + 1] -= p; e[m] = 0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                r = (d[i] - g) * s + 2 * c * b;
                d[i + 1] = g + (p = s * r);
                g = c * r - b;
                for (int k = 0; k < n; ++k) {
                    double &u = z[size_t(k) * n + i + 1], &v = z[size_t(k) * n + i];
                    f = u; u = s * v + c * f; v = c * v - s * f;
                }
            }
            if (r == 0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0;
        }
    }
}

struct Model {
    int N;
    double hbar, cc;
    Vec mz, ladder;                    // X_3 eigenvalues; ladder[k] = <k|X_+|k+1>
    std::vector<Vec> dia, off, piv;    // -Laplacian on diagonal m, and its LDL^T pivots
    Vec fwd, inv;                      // row i, column m: off[m][i-1] / piv[m][i-1] and 1 / piv[m][i]
    std::vector<Vec> vec;              // eigenvectors, vec[m][i*(N-m) + (l-m)]
    // coherent-state grid
    struct Grid { int nlat, nlon; Vec amp, wlat, cosmp, sinmp; };
    Grid g24, g48;
    // Fixed physical smoothing: degree l is damped by exp(-l(l+1)/64) or exp(-l(l+1)/32) whatever N is.
    // The coherent-state average damps it by b_l(N), so W is first multiplied by the ratio, degree by degree.
    Vec ratio64, ratio32;
    std::vector<Vec> green;            // with --band: dense inverse Laplacian on each diagonal, degree l weighted by g[l]

    explicit Model(int N) : N(N) {
        const double j = 0.5 * (N - 1);
        cc = j * (j + 1);
        hbar = 2 / std::sqrt(double(N) * N - 1);
        for (int k = 0; k < N; ++k) mz.push_back(j - k);
        for (int k = 0; k + 1 < N; ++k) ladder.push_back(std::sqrt(cc - mz[k + 1] * (mz[k + 1] + 1)));
        for (int m = 0; m < N; ++m) {
            const int n = N - m;
            Vec d(n), e(n > 1 ? n - 1 : 0), p(n);
            for (int i = 0; i < n; ++i) d[i] = 2 * cc - 2 * mz[i] * mz[i + m];
            for (int i = 0; i + 1 < n; ++i) e[i] = -ladder[i] * ladder[i + m];
            p[0] = d[0];
            for (int i = 1; i < n; ++i) p[i] = d[i] - e[i - 1] * e[i - 1] / p[i - 1];
            Vec w = d, z;
            tridiag_eig(w, e, z);
            Vec v(size_t(n) * n);
            for (int c = 0; c < n; ++c) {
                const int l = int(std::lround(0.5 * (std::sqrt(1 + 4 * std::max(0.0, w[c])) - 1)));
                if (l < m || l >= N || std::fabs(w[c] - l * (l + 1.0)) > 1e-6 * N * N) throw std::runtime_error("unexpected Laplacian eigenvalue");
                for (int i = 0; i < n; ++i) v[size_t(i) * n + (l - m)] = z[size_t(i) * n + c];
            }
            dia.push_back(d); off.push_back(e); piv.push_back(p); vec.push_back(v);
        }
        fwd.assign(size_t(N + 1) * N, 0.0); inv.assign(size_t(N) * N, 0.0);
        for (int m = 0; m < N; ++m) for (int i = 0; i < N - m; ++i) {
            inv[size_t(i) * N + m] = m == 0 && i == N - 1 ? 0.0 : 1 / piv[m][i];  // m = 0: the last entry is pinned to zero
            if (i) fwd[size_t(i) * N + m] = off[m][i - 1] / piv[m][i - 1];
        }
        grid(g24, 24, 48); grid(g48, 48, 96);
        for (int l = 0; l < N; ++l) {
            const double b = 0.5 * (std::lgamma(N) + std::lgamma(N + 1.0) - std::lgamma(double(N - l)) - std::lgamma(N + l + 1.0));
            ratio64.push_back(std::exp(-l * (l + 1.0) / 64 - b)); ratio32.push_back(std::exp(-l * (l + 1.0) / 32 - b));
        }
    }
    void grid(Grid& G, int nlat, int nlon) const {
        G.nlat = nlat; G.nlon = nlon;
        Vec &amp = G.amp, &wlat = G.wlat, &cosmp = G.cosmp, &sinmp = G.sinmp;
        amp.resize(size_t(nlat) * N); wlat.resize(nlat);
        for (int a = 0; a < nlat; ++a) {  // Gauss-Legendre nodes by Newton's method
            double x = std::cos(M_PI * (a + 0.75) / (nlat + 0.5)), dp = 1;
            for (int it = 0; it < 100; ++it) {
                double p0 = 1, p1 = x;
                for (int k = 2; k <= nlat; ++k) { const double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
                dp = nlat * (x * p1 - p0) / (x * x - 1);
                const double dx = p1 / dp; x -= dx;
                if (std::fabs(dx) < 1e-15) break;
            }
            wlat[a] = 1 / ((1 - x * x) * dp * dp) / nlon;
            const double th = std::acos(x);
            for (int k = 0; k < N; ++k)
                amp[size_t(a) * N + k] = std::exp(0.5 * (std::lgamma(N) - std::lgamma(k + 1.0) - std::lgamma(double(N - k))) + (N - 1 - k) * std::log(std::cos(th / 2)) + k * std::log(std::sin(th / 2)));
        }
        cosmp.resize(size_t(nlon) * N); sinmp.resize(size_t(nlon) * N);
        for (int f = 0; f < nlon; ++f)
            for (int m = 0; m < N; ++m) { const double t = 2 * M_PI * f * m / nlon; cosmp[size_t(f) * N + m] = std::cos(t); sinmp[size_t(f) * N + m] = std::sin(t); }
    }
    void weight_velocity(const Vec& g) {
        green.clear();
        for (int m = 0; m < N; ++m) {
            const int n = N - m;
            Vec G(size_t(n) * n, 0.0);
            for (int c = 0; c < n; ++c) {
                const int l = m + c;
                if (l == 0) continue;
                const double f = g[l] / (l * (l + 1.0));
                for (int i = 0; i < n; ++i) { const double a = f * vec[m][size_t(i) * n + c]; for (int j = 0; j < n; ++j) G[size_t(i) * n + j] += a * vec[m][size_t(j) * n + c]; }
            }
            green.push_back(G);
        }
    }
    void stream_weighted(const Mat& W, Mat& P) const {
        Vec x(N), y(N), u(N), v(N);
        for (int m = 0; m < N; ++m) {
            const int n = N - m;
            for (int i = 0; i < n; ++i) { x[i] = W.re[size_t(i) * N + i + m]; y[i] = m ? W.im[size_t(i) * N + i + m] : 0; u[i] = v[i] = 0; }
            for (int j = 0; j < n; ++j) { const double *g = &green[m][size_t(j) * n], a = x[j], b = y[j]; for (int i = 0; i < n; ++i) { u[i] += g[i] * a; v[i] += g[i] * b; } }
            for (int i = 0; i < n; ++i) {
                P.re[size_t(i) * N + i + m] = P.re[size_t(i + m) * N + i] = u[i];
                P.im[size_t(i) * N + i + m] = v[i]; P.im[size_t(i + m) * N + i] = -v[i];
            }
        }
    }
    // P = (-Laplacian)^{-1} W, by tridiagonal solves on each diagonal: O(N^2)
    void stream(const Mat& W, Mat& P) const {
        if (!green.empty()) { stream_weighted(W, P); return; }
        // Entry i of diagonal m sits at column i + m of row i, so one sweep over the rows runs all N solves side by side.
        double tr = 0;
        for (int i = 0; i < N; ++i) tr += W.re[size_t(i) * N + i];
        tr /= N;
        for (int i = 0; i < N; ++i) {
            const double *w = &W.re[size_t(i) * N + i], *v = &W.im[size_t(i) * N + i], *f = &fwd[size_t(i) * N];
            double *__restrict p = &P.re[size_t(i) * N + i], *__restrict q = &P.im[size_t(i) * N + i];
            if (i == 0) for (int m = 0; m < N; ++m) { p[m] = w[m]; q[m] = v[m]; }
            else { const double *a = p - N - 1, *b = q - N - 1; for (int m = 0; m < N - i; ++m) { p[m] = w[m] - f[m] * a[m]; q[m] = v[m] - f[m] * b[m]; } }
            p[0] -= tr; q[0] = 0;
        }
        for (int i = N - 1; i >= 0; --i) {
            double *__restrict p = &P.re[size_t(i) * N + i], *__restrict q = &P.im[size_t(i) * N + i];
            const double* d = &inv[size_t(i) * N];
            for (int m = 0; m < N - i; ++m) { p[m] *= d[m]; q[m] *= d[m]; }
            if (i + 1 < N) { const double *f = &fwd[size_t(i + 1) * N], *a = p + N + 1, *b = q + N + 1; for (int m = 0; m < N - i - 1; ++m) { p[m] -= f[m] * a[m]; q[m] -= f[m] * b[m]; } }
        }
        double s = 0;
        for (int i = 0; i < N; ++i) s += P.re[size_t(i) * N + i];
        for (int i = 0; i < N; ++i) P.re[size_t(i) * N + i] -= s / N;
        mirror(P);
    }
    double energy(const Mat& W, const Mat& P) const { return dot(W, P) / (2 * N); }
    void momentum(const Mat& W, double* L) const {
        double a = 0, b = 0, c = 0;
        for (int k = 0; k < N; ++k) c += mz[k] * W.re[size_t(k) * N + k];
        for (int k = 0; k + 1 < N; ++k) { a += ladder[k] * W.re[size_t(k) * N + k + 1]; b -= ladder[k] * W.im[size_t(k) * N + k + 1]; }
        L[0] = hbar * a / N; L[1] = hbar * b / N; L[2] = hbar * c / N;
    }
    // A = W x_i  (x_i is tridiagonal)
    void times_x(const Mat& W, int i, Mat& A) const {
        for (int a = 0; a < N; ++a) {
            const double *r = &W.re[size_t(a) * N], *s = &W.im[size_t(a) * N];
            double *p = &A.re[size_t(a) * N], *q = &A.im[size_t(a) * N];
            for (int b = 0; b < N; ++b) {
                if (i == 2) { p[b] = hbar * mz[b] * r[b]; q[b] = hbar * mz[b] * s[b]; continue; }
                const double u = b > 0 ? 0.5 * hbar * ladder[b - 1] : 0, v = b + 1 < N ? 0.5 * hbar * ladder[b] : 0;
                const double r0 = b > 0 ? r[b - 1] : 0, s0 = b > 0 ? s[b - 1] : 0, r1 = b + 1 < N ? r[b + 1] : 0, s1 = b + 1 < N ? s[b + 1] : 0;
                if (i == 0) { p[b] = u * r0 + v * r1; q[b] = u * s0 + v * s1; }
                else { p[b] = u * s0 - v * s1; q[b] = -u * r0 + v * r1; }  // (x_2)_{k,k+1} = -i/2, (x_2)_{k+1,k} = +i/2 times ladder
            }
        }
    }
    // energy by degree l
    Vec spectrum(const Mat& W) const {
        Vec e(N, 0.0);
        for (int m = 0; m < N; ++m) {
            const int n = N - m;
            for (int c = 0; c < n; ++c) {
                const int l = m + c;
                if (l == 0) continue;
                double a = 0, b = 0;
                for (int i = 0; i < n; ++i) { const double v = vec[m][size_t(i) * n + c]; a += v * W.re[size_t(i) * N + i + m]; b += v * W.im[size_t(i) * N + i + m]; }
                e[l] += (m ? 2 : 1) * (a * a + b * b) / (l * (l + 1.0)) / (2 * N);
            }
        }
        return e;
    }
    // multiply degree l by f[l]
    void filter(const Mat& W, const Vec& f, Mat& out) const {
        for (int m = 0; m < N; ++m) {
            const int n = N - m;
            Vec a(n, 0.0), b(n, 0.0), x(n, 0.0), y(n, 0.0);
            for (int i = 0; i < n; ++i) {
                const double u = W.re[size_t(i) * N + i + m], v = W.im[size_t(i) * N + i + m], *r = &vec[m][size_t(i) * n];
                for (int c = 0; c < n; ++c) { a[c] += r[c] * u; b[c] += r[c] * v; }
            }
            for (int c = 0; c < n; ++c) { a[c] *= f[m + c]; b[c] *= f[m + c]; }
            for (int i = 0; i < n; ++i) {
                const double* r = &vec[m][size_t(i) * n];
                for (int c = 0; c < n; ++c) { x[i] += r[c] * a[c]; y[i] += r[c] * b[c]; }
                out.re[size_t(i) * N + i + m] = x[i]; out.im[size_t(i) * N + i + m] = y[i];  // upper triangle is enough here
            }
        }
    }
    // kurtosis and max/rms of the coherent-state average of W on a grid
    void field_stats(const Mat& W, const Grid& G, double& kurt, double& peak) const {
        Vec a(N), b(N);
        double v2 = 0, v4 = 0, mx = 0;
        for (int t = 0; t < G.nlat; ++t) {
            const double* r = &G.amp[size_t(t) * N];
            for (int m = 0; m < N; ++m) {
                double x = 0, y = 0;
                for (int i = 0; i + m < N; ++i) { const double f = r[i] * r[i + m]; x += f * W.re[size_t(i) * N + i + m]; y += f * W.im[size_t(i) * N + i + m]; }
                a[m] = m ? 2 * x : x; b[m] = m ? 2 * y : 0;
            }
            for (int f = 0; f < G.nlon; ++f) {
                double s = 0;
                for (int m = 0; m < N; ++m) s += a[m] * G.cosmp[size_t(f) * N + m] - b[m] * G.sinmp[size_t(f) * N + m];
                v2 += G.wlat[t] * s * s; v4 += G.wlat[t] * s * s * s * s; mx = std::max(mx, std::fabs(s));
            }
        }
        kurt = v4 / (v2 * v2); peak = mx / std::sqrt(v2);
    }
    // o[0] share of energy in l = 2;  o[1], o[2] kurtosis and max/rms with N-dependent coherent-state smoothing;
    // o[3], o[4] kurtosis with fixed smoothing exp(-l(l+1)/64) and exp(-l(l+1)/32)
    void observables(const Mat& W, double* o) const {
        const Vec e = spectrum(W);
        double tot = 0, skip; for (double v : e) tot += v;
        o[0] = e[2] / tot;
        field_stats(W, g24, o[1], o[2]);
        Mat F(N);
        filter(W, ratio64, F); field_stats(F, g48, o[3], skip);
        filter(W, ratio32, F); field_stats(F, g48, o[4], skip);
    }
};

static bool invert(Vec& a, int k, double* logdet = nullptr) {  // small symmetric positive or general matrix
    Vec b(size_t(k) * k, 0.0);
    double ld = 0;
    for (int i = 0; i < k; ++i) b[i * k + i] = 1;
    for (int c = 0; c < k; ++c) {
        int p = c;
        for (int i = c + 1; i < k; ++i) if (std::fabs(a[i * k + c]) > std::fabs(a[p * k + c])) p = i;
        if (!(std::fabs(a[p * k + c]) > 0)) return false;
        if (p != c) for (int j = 0; j < k; ++j) { std::swap(a[p * k + j], a[c * k + j]); std::swap(b[p * k + j], b[c * k + j]); }
        const double d = a[c * k + c];
        ld += std::log(std::fabs(d));
        for (int j = 0; j < k; ++j) { a[c * k + j] /= d; b[c * k + j] /= d; }
        for (int i = 0; i < k; ++i) if (i != c) { const double f = a[i * k + c]; for (int j = 0; j < k; ++j) { a[i * k + j] -= f * a[c * k + j]; b[i * k + j] -= f * b[c * k + j]; } }
    }
    a = b;
    if (logdet) *logdet = ld;
    return true;
}

struct State {
    Mat W;
    std::vector<Mat> g;
    Vec G, Ginv;
    double logdet = 0;
};

struct Sampler {
    const Model& z;
    int K;
    double E, L0[3] = {0, 0, 0}, tol = 1e-13, rev_tol = 1e-8;
    bool gram = true, check = true;
    bool accelerated = false, audit = false;
    long reverse_steps = 0, screened = 0;
    double max_return_W = 0, max_return_p = 0;

    // A predictor belongs to exactly one direction of one trajectory.
    struct Predictor {
        double lambda[4]{}, inverse[16]{};
        bool ready = false;
    };
    struct Point { Mat W, p; };
    std::vector<Point> path;
    double prob = 0;              // for dual averaging during warmup, zero on a failed solve or reversal
    long traj = 0, accept = 0, fail_solve = 0, fail_reverse = 0, steps = 0, newton = 0;
    Mat q, Q, T, P;
    Sampler(const Model& z, double E, bool use_L) : z(z), K(use_L ? 4 : 1), E(E), q(z.N), Q(z.N), T(z.N), P(z.N) {}

    void residual(const Mat& W, double* r) {
        z.stream(W, P);
        r[0] = z.energy(W, P) - E;
        if (K > 1) { double L[3]; z.momentum(W, L); for (int i = 0; i < 3; ++i) r[1 + i] = L[i] - L0[i]; }
    }
    void gradients(State& s) {  // needs P = stream(s.W)
        s.g.resize(K, Mat(z.N));
        for (int a = 0; a < K; ++a) {
            if (a == 0) mul(s.W, P, T); else z.times_x(s.W, a - 1, T);
            i_antiherm(T, s.g[a]);
        }
        s.G.assign(size_t(K) * K, 0.0);
        for (int a = 0; a < K; ++a) for (int b = a; b < K; ++b) s.G[a * K + b] = s.G[b * K + a] = dot(s.g[a], s.g[b]);
        s.Ginv = s.G;
        if (!invert(s.Ginv, K, &s.logdet)) throw std::runtime_error("singular Gram matrix");
    }
    void tangent(Mat& p, const State& s, double* mu = nullptr) const {
        double v[4], w[4];
        for (int a = 0; a < K; ++a) v[a] = dot(s.g[a], p);
        for (int a = 0; a < K; ++a) { w[a] = 0; for (int b = 0; b < K; ++b) w[a] += s.Ginv[a * K + b] * v[b]; }
        for (int a = 0; a < K; ++a) {
            if (mu) mu[a] = w[a];
            axpy(-w[a], s.g[a], p);
        }
    }
    void rotate(const Mat& W, const Mat& gen, double eps, Mat& out) {
        cayley(gen, eps, Q);
        mul(Q, W, T);
        mul(T, Q, out, true, true);
        mirror(out);
    }
    // one RATTLE step; false if the constraint equations were not solved
    bool step(const State& s, const Mat& p, double eps, State& t, Mat& pt,
              Predictor* pred = nullptr) {
        double lam[4] = {0, 0, 0, 0}, r[4], ro[4], dl[4];
        double B[16];
        if (pred && pred->ready) {
            std::copy_n(pred->lambda, K, lam);
            std::copy_n(pred->inverse, K * K, B);
        } else {
            for (int i = 0; i < K * K; ++i) B[i] = -s.Ginv[i] / eps;
        }
        if (t.W.n != z.N) t.W = Mat(z.N);
        for (int it = 0; it < 60; ++it) {
            q = p;
            for (int a = 0; a < K; ++a) axpy(-lam[a], s.g[a], q);
            rotate(s.W, q, eps, t.W);
            residual(t.W, r);
            ++newton;
            double m = 0;
            for (int a = 0; a < K; ++a) { if (!std::isfinite(r[a])) return false; m = std::max(m, std::fabs(r[a])); }
            if (m < tol) {
                gradients(t);
                pt = q;
                double mu[4];
                tangent(pt, t, pred ? mu : nullptr);
                if (pred) {
                    // Extrapolate from the incoming and outgoing normal impulses.
                    for (int a = 0; a < K; ++a) pred->lambda[a] = 2 * mu[a] - lam[a];
                    std::copy_n(B, K * K, pred->inverse);
                    pred->ready = true;
                }
                return true;
            }
            if (it) {  // Broyden update of the inverse Jacobian
                double y[4], u[4], d = 0;
                for (int a = 0; a < K; ++a) { y[a] = 0; for (int b = 0; b < K; ++b) y[a] += B[a * K + b] * (r[b] - ro[b]); }
                // In predictor mode measure changes in the physical normal impulse,
                // whose squared norm is dl^T G dl, instead of the multiplier units.
                double v[4]{};
                if (pred) {
                    for (int a = 0; a < K; ++a)
                        for (int b = 0; b < K; ++b) v[a] += s.G[a * K + b] * dl[b];
                } else std::copy_n(dl, K, v);
                for (int b = 0; b < K; ++b) {
                    u[b] = 0;
                    for (int a = 0; a < K; ++a) u[b] += v[a] * B[a * K + b];
                    d += v[b] * y[b];
                }
                if (d == 0 || !std::isfinite(d)) return false;
                for (int a = 0; a < K; ++a) for (int b = 0; b < K; ++b) B[a * K + b] += (dl[a] - y[a]) * u[b] / d;
            }
            for (int a = 0; a < K; ++a) { dl[a] = 0; for (int b = 0; b < K; ++b) dl[a] -= B[a * K + b] * r[b]; }
            for (int a = 0; a < K; ++a) { lam[a] += dl[a]; ro[a] = r[a]; }
        }
        return false;
    }
    void prepare(State& s) { z.stream(s.W, P); gradients(s); }
    // move along the orbit onto the constraint surface
    void settle(State& s) {
        for (int it = 0; it < 60; ++it) {
            double r[4], m = 0;
            residual(s.W, r);
            for (int a = 0; a < K; ++a) m = std::max(m, std::fabs(r[a]));
            gradients(s);
            if (m < tol) return;
            Mat d(z.N), out(z.N);
            for (int a = 0; a < K; ++a) { double l = 0; for (int b = 0; b < K; ++b) l -= s.Ginv[a * K + b] * r[b]; axpy(l, s.g[a], d); }
            rotate(s.W, d, 1.0, out);
            s.W = out;
        }
        throw std::runtime_error("could not reach the constraint surface");
    }
    // Validate the entire trajectory map. Reusing forward multipliers in the
    // reverse solve could steer it to a root it would never find on its own.
    bool retrace(const State& end, Mat& p, double eps, State& tmp, Mat& pt) {
        Predictor reverse;
        State a = end;
        for (auto& v : p.re) v = -v;
        for (auto& v : p.im) v = -v;
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            ++reverse_steps;
            if (!step(a, p, eps, tmp, pt, &reverse)) return false;
            double ew = 0, ep = 0;
            for (size_t i = 0; i < p.re.size(); ++i) {
                const double wr = std::fabs(tmp.W.re[i] - it->W.re[i]);
                const double wi = std::fabs(tmp.W.im[i] - it->W.im[i]);
                const double pr = std::fabs(pt.re[i] + it->p.re[i]);
                const double pi = std::fabs(pt.im[i] + it->p.im[i]);
                if (!(wr < rev_tol && wi < rev_tol && pr < rev_tol && pi < rev_tol))
                    return false;
                ew = std::max(ew, std::max(wr, wi));
                ep = std::max(ep, std::max(pr, pi));
            }
            max_return_W = std::max(max_return_W, ew);
            max_return_p = std::max(max_return_p, ep);
            std::swap(a, tmp);
            std::swap(p, pt);
        }
        return true;
    }
    template <class Rng>
    void trajectory(State& s, Rng& rng, double eps, int n, bool tuning = false) {
        ++traj; prob = 0;
        const int N = z.N;
        std::normal_distribution<double> nd;
        Mat p(N), pt(N), back_p(N);
        for (int i = 0; i < N; ++i) {
            p.re[size_t(i) * N + i] = nd(rng);
            for (int j = i + 1; j < N; ++j) {
                const double a = nd(rng) * M_SQRT1_2, b = nd(rng) * M_SQRT1_2;
                p.re[size_t(i) * N + j] = p.re[size_t(j) * N + i] = a;
                p.im[size_t(i) * N + j] = b; p.im[size_t(j) * N + i] = -b;
            }
        }
        tangent(p, s);
        const double h0 = 0.5 * dot(p, p) + (gram ? 0.5 * s.logdet : 0);
        State a = s, b, c;
        Predictor forward;
        if (accelerated) path.resize(n);
        for (int k = 0; k < n; ++k) {
            ++steps;
            if (accelerated) {
                path[k].W = a.W;
                path[k].p = p;
            }
            if (!step(a, p, eps, b, pt, accelerated ? &forward : nullptr)) {
                ++fail_solve;
                return;
            }
            if (check && !accelerated) {
                ++reverse_steps;
                Mat m = pt;
                for (auto& v : m.re) v = -v;
                for (auto& v : m.im) v = -v;
                bool ok = step(b, m, eps, c, back_p);
                if (ok) { double e = 0; for (size_t i = 0; i < a.W.re.size(); ++i) e = std::max(e, std::max(std::fabs(c.W.re[i] - a.W.re[i]), std::fabs(c.W.im[i] - a.W.im[i]))); ok = e < rev_tol; }
                if (!ok) { ++fail_reverse; return; }
            }
            std::swap(a, b); std::swap(p, pt);
        }
        const double h1 = 0.5 * dot(p, p) + (gram ? 0.5 * a.logdet : 0);
        const bool take = std::log(std::uniform_real_distribution<double>()(rng)) < h0 - h1;
        // During adaptation the acceptance probability needs the reverse
        // check even after a failed Metropolis draw. Once frozen, a failed
        // draw is a rejection regardless of the result of that check.
        if (accelerated) {
            if (!tuning && !audit && !take) { ++screened; return; }
            if (!retrace(a, p, eps, b, pt)) { ++fail_reverse; return; }
        }
        if (!std::isfinite(h1)) return;
        prob = std::min(1.0, std::exp(h0 - h1));
        if (take) { ++accept; std::swap(s, a); }
    }
};

// Fluid motion: isospectral midpoint rule of Modin and Viviani, written as a Cayley rotation.
// With a = dt/(2 hbar): find P = stream(X), X = R W R^dagger, R = (I + i a P)^{-1}; then W1 = Q W Q^dagger, Q = 2R - I.
// The fixed point starts from P extrapolated in time through its last 12 values, and takes about two rounds.  The equations
// and the tolerance are those of zeitlin_mc.cpp, whose 3-point guess takes five.
struct Flow {
    const Model& z;
    double dt;
    Mat W, Q, T, W1, X, P, Pn;
    std::vector<Mat> h;                // the last stream matrices, newest first
    enum { K = 12 };                   // more points guess better but amplify rounding; 12 needs the fewest rounds at N = 32 to 96
    int have = 0;
    long rounds = 0, steps = 0;
    Flow(const Model& z, const Mat& W0, double dt) : z(z), dt(dt), W(W0), Q(z.N), T(z.N), W1(z.N), X(z.N), P(z.N), Pn(z.N), h(K, Mat(z.N)) {}
    void step() {
        const int N = z.N;
        const size_t M = W.re.size();
        if (have == 0) z.stream(W, P);
        else {  // the polynomial through the last k stream matrices, continued by one step
            const int k = std::min(have, int(K));
            double c = 1;
            std::fill(P.re.begin(), P.re.end(), 0.0); std::fill(P.im.begin(), P.im.end(), 0.0);
            for (int j = 1; j <= k; ++j) { c *= double(k - j + 1) / j; axpy(j % 2 ? c : -c, h[j - 1], P); }
        }
        ++steps;
        for (int it = 0;; ++it) {
            ++rounds;
            cayley(P, -dt / z.hbar, Q);
            mul(Q, W, T);
            mul(T, Q, W1, true, true);
            for (int I = 0; I < N; I += 8)      // upper triangle, in 8 x 8 tiles because T is read across its rows
                for (int J = I; J < N; J += 8)
                    for (int i = I; i < std::min(I + 8, N); ++i)
                        for (int j = std::max(i, J); j < std::min(J + 8, N); ++j) {
                            const size_t u = size_t(i) * N + j, v = size_t(j) * N + i;
                            X.re[u] = 0.25 * (W.re[u] + W1.re[u] + T.re[u] + T.re[v]); X.im[u] = 0.25 * (W.im[u] + W1.im[u] + T.im[u] - T.im[v]);
                        }
            z.stream(X, Pn);  // reads the upper triangle only
            double d = 0;
            for (size_t i = 0; i < M; ++i) d = std::max(d, std::max(std::fabs(Pn.re[i] - P.re[i]), std::fabs(Pn.im[i] - P.im[i])));
            std::swap(P, Pn);
            if (d < 1e-12) break;
            if (it > 100 || !std::isfinite(d)) throw std::runtime_error("flow step did not converge; reduce --dt");
        }
        std::rotate(h.begin(), h.end() - 1, h.end()); h[0] = P;
        ++have;
        mirror(W1);
        std::swap(W, W1);
    }
};

static Mat load(const std::string& f, int N) {
    std::ifstream in(f, std::ios::binary);
    Vec v(size_t(N) * N * 2);
    if (!in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(double)))) throw std::runtime_error("cannot read " + f);
    Mat m(N);
    for (size_t i = 0; i < m.re.size(); ++i) { m.re[i] = v[2 * i]; m.im[i] = v[2 * i + 1]; }
    return m;
}
static void save(const std::string& f, const Mat& m) {
    Vec v(m.re.size() * 2);
    for (size_t i = 0; i < m.re.size(); ++i) { v[2 * i] = m.re[i]; v[2 * i + 1] = m.im[i]; }
    std::ofstream o(f, std::ios::binary);
    o.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(double)));
    if (!o) throw std::runtime_error("cannot write " + f);
}

static void append(const std::string& f, const Mat& m) {
    std::vector<float> v(m.re.size() * 2);
    for (size_t i = 0; i < m.re.size(); ++i) { v[2 * i] = float(m.re[i]); v[2 * i + 1] = float(m.im[i]); }
    std::ofstream o(f, std::ios::binary | std::ios::app);
    o.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
}

// A normal distribution lives for just one trajectory. Only the engine
// crosses a checkpoint. Stream formats differ between libc++ and libstdc++,
// so retain the number of raw draws for a portable fallback on migration.
struct ChainRng : std::mt19937_64 {
    using std::mt19937_64::mt19937_64;
    unsigned long long draws = 0;
    result_type operator()() { ++draws; return std::mt19937_64::operator()(); }
#if defined(_LIBCPP_VERSION)
    static constexpr int format = 1;
#elif defined(__GLIBCXX__)
    static constexpr int format = 2;
#else
    static constexpr int format = 0;
#endif
};

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--checkpoint-version") {
        puts("1");
        return 0;
    }
    std::map<std::string, std::string> o;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument " + k);
        k = k.substr(2);
        if (k == "energy-only" || k == "no-gram" || k == "no-reverse-check" ||
            k == "accelerated" || k == "audit-reversibility") o[k] = "1";
        else if (i + 1 < argc) o[k] = argv[++i];
        else throw std::runtime_error("missing value for --" + k);
    }
    for (const char* k : {"N", "init", "out"}) if (!o.count(k)) throw std::runtime_error(std::string("--") + k + " is required");
    auto num = [&](const char* k, double d) { return o.count(k) ? std::stod(o[k]) : d; };
    const int N = std::stoi(o["N"]), steps = int(num("steps", 8)), every = int(num("every", 1));
    const double eps = num("eps", 0.05);
    const long ntraj = long(num("traj", 1000));
    Model z(N);
    if (o.count("band")) {
        int lo, hi; double g;
        if (std::sscanf(o["band"].c_str(), "%d,%d,%lf", &lo, &hi, &g) != 3) throw std::runtime_error("--band needs lo,hi,g");
        Vec w(N, 1.0);
        for (int l = std::max(lo, 0); l <= hi && l < N; ++l) w[l] = g;
        z.weight_velocity(w);
    }
    State s;
    s.W = load(o["init"], N);
    Mat P(N);
    z.stream(s.W, P);
    Sampler mc(z, num("E", z.energy(s.W, P)), !o.count("energy-only"));
    mc.gram = !o.count("no-gram");
    mc.check = !o.count("no-reverse-check");
    mc.accelerated = o.count("accelerated");
    mc.audit = o.count("audit-reversibility");
    if (mc.audit && !mc.accelerated)
        throw std::runtime_error("--audit-reversibility requires --accelerated");
    if (mc.accelerated && (!mc.check || steps <= 0 || o.count("flow")))
        throw std::runtime_error("--accelerated requires HMC, positive steps and reverse checks");
    double en0 = dot(s.W, s.W);
    if (o.count("check")) {
        mc.prepare(s);
        Mat p = load(o["check"], N), q(N);
        mc.tangent(p, s);
        State t;
        Sampler::Predictor pred;
        for (int k = 0; k < steps; ++k) {
            if (!mc.step(s, p, eps, t, q, mc.accelerated ? &pred : nullptr))
                throw std::runtime_error("step failed");
            std::swap(s, t);
            std::swap(p, q);
        }
        save(o["out"] + "_W.bin", s.W); save(o["out"] + "_p.bin", p);
        double ob[5]; z.observables(s.W, ob);
        printf("%.15g %.15g %.15g %.15g %.15g %.15g\n", ob[0], ob[1], ob[2], ob[3], ob[4], s.logdet);
        return 0;
    }
    if (o.count("flow")) {
        const double T = num("flow", 0), dt = num("dt", 0.05), E0 = z.energy(s.W, P);
        const long n = std::lround(T / dt), rec = std::max(1L, std::lround(num("record", 5) / dt));
        double L0[3], L[3]; z.momentum(s.W, L0);
        Flow f(z, s.W, dt);
        FILE* c = std::fopen((o["out"] + ".csv").c_str(), "w");
        if (!c) throw std::runtime_error("cannot write " + o["out"] + ".csv");
        fprintf(c, "time,share_l2,kurtosis,max_over_rms,kurt_fixed64,kurt_fixed32,energy_error,momentum_error,enstrophy_drift\n");
        const auto t0 = std::chrono::steady_clock::now();
        const long dump = long(num("dump", 0));
        for (long k = 0; k <= n; ++k) {
            if (k % rec == 0) {
                double ob[5]; z.observables(f.W, ob); z.stream(f.W, P); z.momentum(f.W, L);
                double d = 0; for (int a = 0; a < 3; ++a) d = std::max(d, std::fabs(L[a] - L0[a]));
                fprintf(c, "%.6g,%.10g,%.10g,%.10g,%.10g,%.10g,%.3g,%.3g,%.3g\n", k * dt, ob[0], ob[1], ob[2], ob[3], ob[4], z.energy(f.W, P) / E0 - 1, d, dot(f.W, f.W) / en0 - 1);
            }
            if (dump && k % dump == 0) append(o["out"] + "_dump.bin", f.W);
            if (k < n) f.step();
        }
        std::fclose(c);
        save(o["out"] + "_final.bin", f.W);
        printf("N=%d flow to t=%g dt=%g rounds_per_step=%.2f seconds=%.2f\n", N, n * dt, dt, double(f.rounds) / f.steps, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return 0;
    }
    const long burn = long(num("burn", 0));
    long until = long(num("until", burn + ntraj));
    auto pausing = [&]() {
        return o.count("pause-file") && o.count("until") &&
               std::ifstream(o.at("pause-file")).good();
    };
    const auto seed = static_cast<unsigned long long>(num("seed", 1));
    ChainRng rng(seed);
    std::uniform_real_distribution<double> jitter(0.8, 1.2);
    double step = eps, H = 0, avg = 0;
    long offset = 0;
    if (o.count("until") || o.count("resume")) {
        if (!o.count("target") || !o.count("E") || !o.count("until") ||
            until <= 0 || until > burn + ntraj)
            throw std::runtime_error("check --until, --target and --E for checkpoints");
    }
    if (o.count("resume")) {
        std::ifstream in(o["resume"]);
        int format, size, length;
        unsigned long long original;
        long warmup;
        double energy, initial, target;
        if (!(in >> offset >> step >> H >> avg >> en0 >> rng.draws >> format
                 >> size >> original >> warmup >> length >> energy >> initial >> target)
            || size != N || original != seed || warmup != burn || length != steps
            || energy != mc.E || initial != eps || target != num("target", 0)
            || offset <= 0 || offset >= until || !(step > 0))
            throw std::runtime_error("invalid or incompatible checkpoint");
        if (format && format == ChainRng::format) {
            if (!(in >> static_cast<std::mt19937_64&>(rng)))
                throw std::runtime_error("invalid random engine");
        } else rng.discard(rng.draws);
        mc.prepare(s);
    } else mc.settle(s);
    if (o.count("target")) {
        // Dual averaging (Hoffman and Gelman 2014, algorithm 5, with their constants 0.05, 10 and 0.75): every trajectory's acceptance probability
        // moves the step towards the target; the weighted average of the steps tried is then frozen for the whole run.
        const double target = num("target", 0.8), mu = std::log(10 * eps);
        for (long n = offset + 1; n <= std::min(burn, until); ++n) {
            mc.trajectory(s, rng, step * jitter(rng), steps, true);
            H += (target - mc.prob - H) / (n + 10.0);
            const double x = mu - std::sqrt(double(n)) / 0.05 * H, w = std::pow(double(n), -0.75);
            avg += w * (x - avg); step = std::exp(x);
            if (n == burn) step = std::exp(avg);
            if (pausing()) until = n;
        }
    } else for (long n = 0, burn = long(num("burn", 0)), acc = 0; n < burn; ++n) {  // finite adaptation, then frozen
        mc.trajectory(s, rng, step * jitter(rng), steps, true);
        if (n % 10 == 9) { const double a = (mc.accept - acc) / 10.0; acc = mc.accept; step *= a > 0.85 ? 1.15 : a < 0.35 ? 0.5 : a < 0.75 ? 0.87 : 1.0; }
    }
    mc.traj = mc.accept = mc.fail_solve = mc.fail_reverse = mc.steps = mc.newton = 0;
    mc.reverse_steps = mc.screened = 0;
    mc.max_return_W = mc.max_return_p = 0;
    FILE* f = std::fopen((o["out"] + ".csv").c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + o["out"] + ".csv");
    fprintf(f, "traj,share_l2,kurtosis,max_over_rms,kurt_fixed64,kurt_fixed32,constraint_error,enstrophy_drift,logdet_gram\n");
    const auto t0 = std::chrono::steady_clock::now();
    for (long n = std::max(0L, offset - burn) + 1; n <= until - burn; ++n) {
        mc.trajectory(s, rng, step * jitter(rng), steps);
        if (n % every == 0) {
            double ob[5], r[4], m = 0;
            z.observables(s.W, ob); mc.residual(s.W, r);
            for (int a = 0; a < mc.K; ++a) m = std::max(m, std::fabs(r[a]));
            fprintf(f, "%ld,%.10g,%.10g,%.10g,%.10g,%.10g,%.3g,%.3g,%.10g\n", n, ob[0], ob[1], ob[2], ob[3], ob[4], m, dot(s.W, s.W) / en0 - 1, s.logdet);
            if (o.count("cdump") && n % int(num("cdump", 1)) == 0) append(o["out"] + "_dump.bin", s.W);
        }
        if (pausing()) until = burn + n;
    }
    std::fclose(f);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    save(o["out"] + "_final.bin", s.W);
    if (o.count("until")) {
        std::ofstream out(o["out"] + ".state");
        out << std::setprecision(17) << until << ' ' << step << ' ' << H << ' '
            << avg << ' ' << en0 << ' ' << rng.draws << ' ' << ChainRng::format
            << ' ' << N << ' ' << seed << ' ' << burn << ' ' << steps << ' '
            << mc.E << ' ' << eps << ' ' << num("target", 0) << '\n'
            << static_cast<const std::mt19937_64&>(rng) << '\n';
        out.close();
        if (!out) throw std::runtime_error("checkpoint write failed");
        if (!mc.traj) {
            printf("adapted=%ld eps=%.17g\n", until, step);
            return 0;
        }
        printf("accepted=%ld ", mc.accept);
    }
    if (mc.accelerated)
        printf("screened=%ld reverse_steps=%ld max_return_W=%.3g max_return_p=%.3g ",
               mc.screened, mc.reverse_steps, mc.max_return_W, mc.max_return_p);
    const long calls = mc.accelerated ? mc.steps + mc.reverse_steps : mc.steps * (mc.check ? 2 : 1);
    printf("N=%d eps=%.4g traj=%ld accept=%.3f solve_fail=%ld reverse_fail=%ld solves_per_step=%.2f seconds=%.2f\n",
           N, step, mc.traj, double(mc.accept) / mc.traj, mc.fail_solve, mc.fail_reverse, double(mc.newton) / calls, sec);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
