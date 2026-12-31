#include "export.h"
#include <cuda_runtime.h>
#include <cmath>
#include <map>
#include <mutex>

namespace {
using Z = double2;
constexpr int Threads = 256, MaxRank = 48, History = 10;
constexpr int CholStride = MaxRank + 1; // 49: odd stride eliminates 32-way bank conflicts on column reads of G
constexpr int Stride = 64;  // triangular factor and 16 transformed right sides
constexpr int StepTile = 64;
constexpr int Free = MaxRank * 32;
constexpr int Scratch = 256 * Stride + (5 + 2 * History) * Free + MaxRank * 16;
#define EACH(i,n) for (int i = threadIdx.x; i < (n); i += Threads)

__device__ __forceinline__ Z operator+(Z a, Z b) { return {a.x+b.x, a.y+b.y}; }
__device__ __forceinline__ Z operator-(Z a, Z b) { return {a.x-b.x, a.y-b.y}; }
__device__ __forceinline__ Z operator*(Z a, double s) { return {a.x*s, a.y*s}; }
__device__ __forceinline__ Z operator*(Z a, Z b) { return {fma(a.x,b.x,-a.y*b.y), fma(a.x,b.y,a.y*b.x)}; }
__device__ __forceinline__ Z conjZ(Z a) { return {a.x, -a.y}; }
__device__ __forceinline__ double dot(Z a, Z b) { return fma(a.x,b.x,a.y*b.y); }
__device__ __forceinline__ double sq(Z a) { return fma(a.x,a.x,a.y*a.y); }
// Exact 4-DFMA complex fused multiply-add/sub variants (eliminates separate DMUL+DADD -> 1.5x FP64 issue throughput on sm_120).
__device__ __forceinline__ Z fmaZ(Z a, Z b, Z c) {
    return {fma(a.x,b.x,fma(-a.y,b.y,c.x)), fma(a.x,b.y,fma(a.y,b.x,c.y))};
}
__device__ __forceinline__ Z fnmaZ(Z a, Z b, Z c) { // c - a * b
    return {fma(-a.x,b.x,fma(a.y,b.y,c.x)), fma(-a.x,b.y,fma(-a.y,b.x,c.y))};
}
__device__ __forceinline__ Z fmaConjLeftZ(Z a, Z b, Z c) { // c + conj(a) * b
    return {fma(a.x,b.x,fma(a.y,b.y,c.x)), fma(a.x,b.y,fma(-a.y,b.x,c.y))};
}
__device__ __forceinline__ Z fmaConjRightZ(Z a, Z b, Z c) { // c + a * conj(b)
    return {fma(a.x,b.x,fma(a.y,b.y,c.x)), fma(-a.x,b.y,fma(a.y,b.x,c.y))};
}
__device__ __forceinline__ Z fnmaConjLeftZ(Z a, Z b, Z c) { // c - conj(a) * b
    return {fma(-a.x,b.x,fma(-a.y,b.y,c.x)), fma(-a.x,b.y,fma(a.y,b.x,c.y))};
}
__device__ __forceinline__ Z fnmaConjRightZ(Z a, Z b, Z c) { // c - a * conj(b)
    return {fma(-a.x,b.x,fma(-a.y,b.y,c.x)), fma(a.x,b.y,fma(-a.y,b.x,c.y))};
}
__device__ __forceinline__ Z mulConjRightZ(Z a, Z b) { // a * conj(b)
    return {fma(a.x,b.x,a.y*b.y), fma(-a.x,b.y,a.y*b.x)};
}

__device__ __forceinline__ double warpSum(double v) {
    #pragma unroll
    for (int d=16; d; d/=2) v += __shfl_xor_sync(0xffffffffu,v,d);
    return v;
}

// 1 block/SM saturates FP64 pipes on sm_120; full 91 KB Shared holds all 16 residual slices
// E[16][256] (bank-conflict-free) unioned with Cholesky Gram/RHS or QR R/pivot.
struct Shared {
    Z factors[Free];                     // 24,576 B: unit A, B
    union {
        Z e[16 * 256];                   // 65,536 B: E[c, a, b] = e[(c<<8)|(a<<4)|b]
        struct {
            Z G[MaxRank * CholStride];   // 37,632 B: lower triangle = L, strict upper triangle = U (L^-1 transpose)
            Z Y[MaxRank * 16];           // 12,288 B: RHS D^H T
            Z sol[2][16];                //    512 B: double-buffered substitution broadcast
            double invDiag[MaxRank];     //    384 B: cached 1 / L_kk for substitution & L^-1 norm
        } chol;
        struct {
            Z R[MaxRank * Stride];       // 49,152 B: QR upper-triangular R + transformed RHS
            Z pivot[256];                //  4,096 B: active Householder reflector
        } qr;
    } u;
    double scale[2 * MaxRank];           //    768 B
    double rho[History], alpha[History]; //    160 B
    double part[2][Threads / 32];        //    128 B
    double beta, inv;
    int cholOk;
};

__device__ __forceinline__ double sum(Shared& s, double v) {
    v = warpSum(v);
    if ((threadIdx.x & 31) == 0) s.part[0][threadIdx.x >> 5] = v;
    __syncthreads();
    double result = 0;
    #pragma unroll
    for (int j=0; j<Threads/32; j++) result += s.part[0][j];
    __syncthreads();
    return result;
}

__device__ __forceinline__ void sum2(Shared& s, double& a, double& b) {
    a = warpSum(a);
    b = warpSum(b);
    if ((threadIdx.x & 31) == 0) {
        int w = threadIdx.x >> 5;
        s.part[0][w] = a;
        s.part[1][w] = b;
    }
    __syncthreads();
    double ra = 0, rb = 0;
    #pragma unroll
    for (int j=0; j<Threads/32; j++) {
        ra += s.part[0][j];
        rb += s.part[1][j];
    }
    __syncthreads();
    a = ra;
    b = rb;
}

__device__ __forceinline__ void replaySum3(double& a, double& b, double& c) {
    __shared__ double part[3][Threads/32];
    a = warpSum(a); b = warpSum(b); c = warpSum(c);
    if ((threadIdx.x & 31) == 0) {
        int w = threadIdx.x >> 5;
        part[0][w] = a; part[1][w] = b; part[2][w] = c;
    }
    __syncthreads();
    double ra = 0, rb = 0, rc = 0;
    #pragma unroll
    for (int j=0; j<Threads/32; j++) {
        ra += part[0][j]; rb += part[1][j]; rc += part[2][j];
    }
    __syncthreads();
    a = ra; b = rb; c = rc;
}

// The free vectors run in half warps. Use the active half-warp mask so odd ranks
// never wait on an exited sibling half-warp in the same 32-thread warp.
__device__ __forceinline__ double legSum(double v) {
    unsigned mask = 0xffffu << (threadIdx.x & 16);
    #pragma unroll
    for (int d=8; d; d/=2) v += __shfl_xor_sync(mask,v,d,16);
    return v;
}

__device__ __forceinline__ double inner(Shared& s, const Z* __restrict__ a, const Z* __restrict__ b, int n) {
    double v = 0;
    EACH(i,n) { Z ai = a[i], bi = b[i]; v = fma(ai.x, bi.x, fma(ai.y, bi.y, v)); }
    return sum(s, v);
}

// Map linear lower-triangular index p in [0, m*(m+1)/2) to (row, col) with 0 <= col <= row < m.
// Uses FP32 sqrtf (64x faster than FP64 sqrt on sm_120) with exact integer adjustment.
__device__ __forceinline__ void triCoords(int p, int& row, int& col) {
    int r = int(floorf(0.5f * (sqrtf(float(8 * p + 1)) - 1.0f)));
    while ((r + 1) * (r + 2) <= 2 * p) r++;
    while (r * (r + 1) > 2 * p) r--;
    row = r;
    col = p - ((r * (r + 1)) >> 1);
}

// Compute residual tensor E = D W - T into s.u.e[16*256] in a single pass across all 16 c-slices
// (computing ab = A_a * B_b once per product and using 4-DFMA fmaZ). Returns thread's partial ||E||_F^2 sum.
__device__ __forceinline__ double buildResidualE(Shared& s, const Z* __restrict__ w, int r) {
    const int a = threadIdx.x >> 4, b = threadIdx.x & 15;
    const Z* f = s.factors;
    Z* e = s.u.e;
    Z v[16] = {};
    for (int t = 0; t < r; t++) {
        Z ab = f[32*t + a] * f[32*t + 16 + b];
        const Z* wt = w + 16*t;
        #pragma unroll
        for (int c = 0; c < 16; c++) v[c] = fmaZ(ab, wt[c], v[c]);
    }
    double sse = 0.0;
    const bool abMatch = (a & 3) == (b >> 2);
    const int targetC = ((b & 3) << 2) | (a >> 2);
    #pragma unroll
    for (int c = 0; c < 16; c++) {
        if (abMatch && c == targetC) v[c].x -= 1.0;
        e[(c << 8) | (a << 4) | b] = v[c];
        sse = fma(v[c].x, v[c].x, fma(v[c].y, v[c].y, sse));
    }
    return sse;
}

// Exact Householder QR fallback for ill-conditioned or nearly rank-deficient design matrices
// (triggered automatically whenever Cholesky detects a small pivot or high condition bound).
__device__ __noinline__ double projectQR(Shared& s, Z* __restrict__ matrix, int r, double ridge) {
    const int id = threadIdx.x, lane = id & 31, warp = id >> 5;
    const Z* f = s.factors;
    Z* R = s.u.qr.R;
    Z* pivot = s.u.qr.pivot;
    int a = id >> 4, b = id & 15;
    for (int j=0; j<r; j++) matrix[256*j+id] = f[32*j+a]*f[32*j+16+b];
    for (int c=0; c<16; c++)
        matrix[256*(r+c)+id] = {double((a&3) == (b>>2) && (b&3) == (c>>2) && (c&3) == (a>>2)),0};
    __syncthreads();

    const double sqrtRidge = sqrt(ridge);
    for (int k=0; k<r; k++) {
        if (warp == 0) {
            double norm = 0;
            #pragma unroll
            for (int i=0; i<8; i++) {
                Z z = matrix[k*256+32*i+lane];
                pivot[32*i+lane] = z;
                norm += sq(z);
            }
            double d = sqrt(warpSum(norm)+ridge);
            if (lane == 0) {
                R[k*Stride+k] = {d,0};
                s.beta = 1.0/(d*(sqrtRidge+d));
                s.inv = 1.0/d;
            }
        }
        __syncthreads();
        Z u[8];
        #pragma unroll
        for (int i=0; i<8; i++) u[i] = pivot[32*i+lane];
        for (int j=k+1+warp; j<r+16; j+=Threads/32) {
            Z v[8], z = {};
            #pragma unroll
            for (int i=0; i<8; i++) {
                v[i] = matrix[j*256+32*i+lane];
                z = fmaConjLeftZ(u[i], v[i], z);
            }
            z = {warpSum(z.x),warpSum(z.y)};
            if (!lane) R[k*Stride+j] = z*s.inv;
            Z multiplier = z*s.beta;
            #pragma unroll
            for (int i=0; i<8; i++) matrix[j*256+32*i+lane] = fnmaZ(u[i], multiplier, v[i]);
        }
        __syncthreads();
    }
    double loss = 0;
    for (int c=0; c<16; c++) loss += sq(matrix[(r+c)*256+id]);
    return 0.5*sum(s, loss);
}

// Fast exact Tikhonov projection via Kronecker-Gram Cholesky:
// (D^H D)_{i,j} = (A^H A)_{i,j} * (B^H B)_{i,j} + ridge * delta_{i,j} (8.5x fewer FP64 FLOPs than QR).
// Computes the exact condition bound kappa_2(G) <= r*(1+ridge)*||L^-1||_F^2 in parallel; whenever
// well-conditioned, solves W in SMEM and builds E = D W - T directly into s.u.e[16*256] (so solve()
// and gradient Pass 1 are skipped on accepted steps!). Automatically falls back to exact Householder QR otherwise.
__device__ double project(Shared& s, Z* __restrict__ matrix, const Z* __restrict__ x, Z* __restrict__ w,
                          int r, double ridge, bool& solvedWithE) {
    const int id = threadIdx.x;
    Z* f = s.factors;
    EACH(i, 32*r) {
        Z z = x[i];
        double scale = rsqrt(legSum(sq(z)));
        f[i] = z*scale;
        if ((i & 15) == 0) s.scale[i >> 4] = scale;
    }
    if (id == 0) s.cholOk = 1;
    __syncthreads();

    // 1. Build lower triangle of Hermitian G = (A^H A) o (B^H B) + ridge*I and RHS Y = D^H T in SMEM.
    Z* G = s.u.chol.G;
    Z* Y = s.u.chol.Y;
    const int totalPairs = (r * (r + 1)) >> 1;
    EACH(p, totalPairs) {
        int i, j;
        triCoords(p, i, j);
        Z ga = {}, gb = {};
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            ga = fmaConjLeftZ(f[32*i + k], f[32*j + k], ga);
            gb = fmaConjLeftZ(f[32*i + 16 + k], f[32*j + 16 + k], gb);
        }
        Z gij = ga * gb;
        if (i == j) gij = {gij.x + ridge, 0.0};
        G[i * CholStride + j] = gij;
    }
    EACH(idx, r * 16) {
        int t = idx >> 4, c = idx & 15;
        int aBase = (c & 3) << 2, bOff = c >> 2;
        Z acc = {};
        #pragma unroll
        for (int j = 0; j < 4; j++)
            acc = fmaZ(f[32*t + aBase + j], f[32*t + 16 + (j << 2) + bOff], acc);
        Y[idx] = conjZ(acc);
    }
    __syncthreads();

    // 2. Hermitian Cholesky G = L L^H in SMEM (early pivot guard avoids NaN/Inf; exact ||L^-1||_F check below).
    for (int k = 0; k < r; k++) {
        if (id == 0) {
            double diag = G[k * CholStride + k].x;
            if (diag >= 1.0e-12 && isfinite(diag)) {
                double lkk = sqrt(diag);
                double invL = 1.0 / lkk;
                G[k * CholStride + k] = {lkk, 0.0};
                s.inv = invL;
                s.u.chol.invDiag[k] = invL;
            } else {
                s.cholOk = 0;
            }
        }
        __syncthreads();
        if (!s.cholOk) break;
        const double invL = s.inv;
        for (int i = k + 1 + id; i < r; i += Threads)
            G[i * CholStride + k] = G[i * CholStride + k] * invL;
        __syncthreads();
        const int rem = r - 1 - k;
        const int remPairs = (rem * (rem + 1)) >> 1;
        EACH(p, remPairs) {
            int dr, dc;
            triCoords(p, dr, dc);
            int i = k + 1 + dr, j = k + 1 + dc;
            G[i * CholStride + j] = fnmaConjRightZ(G[i * CholStride + k], G[j * CholStride + k], G[i * CholStride + j]);
        }
        __syncthreads();
    }

    if (!s.cholOk) {
        solvedWithE = false;
        return projectQR(s, matrix, r, ridge);
    }

    // 3. Register-resident forward substitution L Z = Y and back substitution L^H W = Z.
    const int ti = id >> 4, tc = id & 15;
    Z rhs[3];
    #pragma unroll
    for (int m = 0; m < 3; m++) {
        int row = ti + 16 * m;
        rhs[m] = row < r ? Y[row * 16 + tc] : Z{0.0, 0.0};
    }
    for (int k = 0; k < r; k++) {
        int buf = k & 1;
        if (ti == (k & 15)) {
            int slot = k >> 4;
            Z rv = slot == 0 ? rhs[0] : (slot == 1 ? rhs[1] : rhs[2]);
            Z z = rv * s.u.chol.invDiag[k];
            if (slot == 0) rhs[0] = z; else if (slot == 1) rhs[1] = z; else rhs[2] = z;
            s.u.chol.sol[buf][tc] = z;
        }
        __syncthreads();
        Z z = s.u.chol.sol[buf][tc];
        #pragma unroll
        for (int m = 0; m < 3; m++) {
            int row = ti + 16 * m;
            if (row > k && row < r) rhs[m] = fnmaZ(G[row * CholStride + k], z, rhs[m]);
        }
    }
    __syncthreads();
    double wnorm = 0.0;
    for (int k = r - 1; k >= 0; k--) {
        int buf = k & 1;
        if (ti == (k & 15)) {
            int slot = k >> 4;
            Z rv = slot == 0 ? rhs[0] : (slot == 1 ? rhs[1] : rhs[2]);
            Z z = rv * s.u.chol.invDiag[k];
            w[k * 16 + tc] = z;
            wnorm = fma(z.x, z.x, fma(z.y, z.y, wnorm));
            s.u.chol.sol[buf][tc] = z;
        }
        __syncthreads();
        Z z = s.u.chol.sol[buf][tc];
        #pragma unroll
        for (int m = 0; m < 3; m++) {
            int row = ti + 16 * m;
            if (row < k) rhs[m] = fnmaConjLeftZ(G[k * CholStride + row], z, rhs[m]);
        }
    }
    __syncthreads();

    // 3b. Full-block parallel triangular inversion to compute exact ||L^-1||_F^2 (kappa_2(G) <= r*(1+ridge)*||L^-1||_F^2).
    // Pre-scale strict lower L_tilde[i,k] = -L[i,k] / L[k,k], then run outer-product forward elimination across all
    // 256 threads storing unscaled U[i,j] = L[i,i]*(L^-1)[i,j] transposed in the disjoint strict upper triangle G[j,i].
    const int strictPairs = (r * (r - 1)) >> 1;
    EACH(p, strictPairs) {
        int dr, k;
        triCoords(p, dr, k);
        int i = dr + 1;
        G[i * CholStride + k] = G[i * CholStride + k] * (-s.u.chol.invDiag[k]);
    }
    __syncthreads();
    for (int k = 0; k < r - 1; k++) {
        const int rem = r - 1 - k;
        const int cols = k + 1;
        const int total = rem * cols;
        const float invRem = 1.0f / float(rem);
        EACH(idx, total) {
            int j = int(float(idx) * invRem);
            if ((j + 1) * rem <= idx) j++;
            int i = k + 1 + (idx - j * rem);
            Z lik = G[i * CholStride + k];
            if (j == k) {
                G[k * CholStride + i] = lik;
            } else {
                G[j * CholStride + i] = fmaZ(lik, G[j * CholStride + k], G[j * CholStride + i]);
            }
        }
        __syncthreads();
    }
    double invNormSq = 0.0;
    if (id < r) {
        double d = s.u.chol.invDiag[id];
        invNormSq = d * d;
    }
    EACH(p, strictPairs) {
        int dr, j;
        triCoords(p, dr, j);
        int i = dr + 1;
        Z xij = G[j * CholStride + i] * s.u.chol.invDiag[i];
        invNormSq = fma(xij.x, xij.x, fma(xij.y, xij.y, invNormSq));
    }
    sum2(s, invNormSq, wnorm);
    // Guarantee normal-equations forward error <= O(eps * kappa_2(G) * (1 + ||W||_F)) ~ 1e-8 vs Householder QR.
    const double condG = double(r) * (1.0 + ridge) * invNormSq;
    if (!(isfinite(condG) && isfinite(wnorm) && condG <= 1.0e7 && condG * sqrt(wnorm + 1.0) <= 1.0e8)) {
        solvedWithE = false;
        return projectQR(s, matrix, r, ridge);
    }

    // 4. Compute exact residual E = D W - T directly in SMEM s.u.e[16*256] (reused by gradient!).
    double sse = sum(s, buildResidualE(s, w, r));
    solvedWithE = true;
    return 0.5 * (sse + ridge * wnorm);
}

// QR back substitution (only invoked when project() fell back to Householder QR).
__device__ void solveQR(Shared& s, Z* __restrict__ w, int r) {
    Z* R = s.u.qr.R;
    int i = threadIdx.x >> 4, c = threadIdx.x & 15;
    for (int k=r-1; k>=0; k--) {
        Z z = R[k*Stride+r+c]*(1.0/R[k*Stride+k].x);
        if (!i) w[k*16+c] = z;
        for (int j=i; j<k; j+=16)
            R[j*Stride+r+c] = R[j*Stride+r+c] - R[j*Stride+k]*z;
        __syncthreads();
    }
}

// W is stationary for the augmented problem. Differentiate the unaugmented residual at
// fixed W using all 16 slices of E[c,a,b] in SMEM (already populated when haveE is true!)
// and the diagonal half-warp contraction trick (computing sum_c E[c,a,b] conj(W[t,c]) once for dA and dB).
__device__ void gradient(Shared& s, const Z* __restrict__ w, Z* __restrict__ g, int r, bool haveE) {
    if (!haveE) {
        buildResidualE(s, w, r);
        __syncthreads();
    }
    const int tid = threadIdx.x;
    const int laneA = tid & 15;
    const unsigned mask = 0xffffu << (tid & 16);
    const Z* f = s.factors;
    const Z* e = s.u.e;

    for (int idx = tid; idx < 16 * r; idx += Threads) {
        int t = idx >> 4;
        Z fa = f[32*t + laneA];
        Z du = {}, dv = {};
        const Z* wt = w + 16*t;
        for (int j = 0; j < 16; j++) {
            int b = (laneA + j) & 15;
            int off = (laneA << 4) | b;
            Z m = {};
            #pragma unroll
            for (int c = 0; c < 16; c++)
                m = fmaConjRightZ(e[(c << 8) | off], wt[c], m);
            du = fmaConjRightZ(m, f[32*t + 16 + b], du);
            Z cb = mulConjRightZ(m, fa);
            int srcLane = (laneA + 16 - j) & 15;
            dv.x += __shfl_sync(mask, cb.x, srcLane, 16);
            dv.y += __shfl_sync(mask, cb.y, srcLane, 16);
        }
        Z fb = f[32*t + 16 + laneA];
        double radA = legSum(dot(fa, du));
        double radB = legSum(dot(fb, dv));
        g[32*t + laneA]      = {fma(-fa.x, radA, du.x) * s.scale[2*t],     fma(-fa.y, radA, du.y) * s.scale[2*t]};
        g[32*t + 16 + laneA] = {fma(-fb.x, radB, dv.x) * s.scale[2*t + 1], fma(-fb.y, radB, dv.y) * s.scale[2*t + 1]};
    }
    __syncthreads();
}

__device__ void save(const Shared& s, const Z* __restrict__ w, Z* __restrict__ out, int r) {
    EACH(i,48*r) {
        int t = i/48, j = i%48;
        out[i] = j<32 ? s.factors[32*t+j] : w[16*t+j-32];
    }
    __syncthreads();
}

__global__ void optimize(const double* __restrict__ re, const double* __restrict__ im,
                         Z* __restrict__ out, Z* __restrict__ scratch,
                         double* __restrict__ objectives, int r, int steps, double ridge, const double* __restrict__ ridges) {
    if (ridges) ridge = ridges[blockIdx.x];
    extern __shared__ Z storage[];
    Shared& s = *reinterpret_cast<Shared*>(storage);
    int n = 32*r, base = blockIdx.x*48*r;
    out += base;
    Z* matrix = scratch + size_t(blockIdx.x)*Scratch;
    Z* x = matrix + 256*Stride;
    Z* g = x+n; Z* p = g+n; Z* trial = p+n; Z* h = trial+n;
    Z* S = h+n; Z* Y = S+History*n; Z* w = Y+History*n;
    EACH(i,n) {
        int j = base + 48*(i/32)+i%32;
        Z z = {re[j],im[j]};
        x[i] = z*rsqrt(legSum(sq(z)));
    }
    __syncthreads();
    bool haveE = false;
    double value = project(s,matrix,x,w,r,ridge,haveE);
    if (!haveE) solveQR(s,w,r);
    save(s,w,out,r);
    if (steps) gradient(s,w,g,r,haveE);

    // The largest solved product provides the initial curvature scale.
    // Subsequent iterations use the L-BFGS secant pairs in real coordinates.
    if (threadIdx.x<r) {
        int t = threadIdx.x;
        double v = 0;
        #pragma unroll
        for (int j=0; j<16; j++) v += sq(w[16*t+j]);
        s.u.e[t].x = v;
    }
    __syncthreads();
    double peak = 0;
    for (int t=0; t<r; t++) peak = fmax(peak,s.u.e[t].x);
    __syncthreads();
    double gamma = 1.0/fmax(1.0,2*peak);
    int used = 0, next = 0, budget = steps + steps/2 + 20;
    for (int step=0; step<steps && value>1e-26; step++) {
        EACH(i,n) p[i] = g[i];
        for (int l=1; l<=used; l++) {
            int j = (next+History-l)%History;
            double a = s.rho[j]*inner(s,S+j*n,p,n);
            if (!threadIdx.x) s.alpha[j] = a;
            EACH(i,n) p[i] = p[i]-Y[j*n+i]*a;
        }
        EACH(i,n) p[i] = p[i]*gamma;
        for (int l=used; l>0; l--) {
            int j = (next+History-l)%History;
            double b = s.rho[j]*inner(s,Y+j*n,p,n);
            EACH(i,n) p[i] = p[i]+S[j*n+i]*(s.alpha[j]-b);
        }
        double slope = 0, pnorm = 0;
        EACH(i,n) {
            Z pi = p[i];
            slope += dot(g[i], pi);
            pnorm += sq(pi);
        }
        sum2(s, slope, pnorm);
        if (!(slope>0) || !isfinite(slope)) break;
        double scale = fmin(1.0, rsqrt(pnorm));
        bool accepted = false;
        for (int line=0; line<24 && budget>0; line++, scale*=0.5) {
            budget--;
            EACH(i,n) trial[i] = x[i]-p[i]*scale;
            bool trialHaveE = false;
            double cost = project(s,matrix,trial,w,r,ridge,trialHaveE);
            if (!(cost < value && cost <= value-1.e-4*scale*slope)) continue;
            if (!trialHaveE) solveQR(s,w,r);
            save(s,w,out,r);
            gradient(s,w,h,r,trialHaveE);
            double sy = 0, yy = 0;
            EACH(i,n) {
                Z y = h[i]-g[i];
                sy += dot(trial[i]-x[i],y);
                yy += sq(y);
            }
            sum2(s, sy, yy);
            if (sy>1.e-30 && yy>0 && isfinite(sy/yy)) {
                EACH(i,n) {
                    S[next*n+i] = trial[i]-x[i];
                    Y[next*n+i] = h[i]-g[i];
                }
                if (!threadIdx.x) s.rho[next] = 1.0/sy;
                gamma = sy/yy;
                next = (next+1)%History;
                used = min(History,used+1);
            }
            EACH(i,n) { x[i] = trial[i]; g[i] = h[i]; }
            __syncthreads();
            value = cost;
            accepted = true;
            break;
        }
        if (!accepted) break;
    }
    if (!threadIdx.x) objectives[blockIdx.x] = 2*value;
}

// Independent of the QR residual and gradient. Reassociate the products and
// reverse term order. Compare the regularized objective using all leg norms,
// including for the input, whose individual scales are arbitrary.
__global__ void replay(double* __restrict__ re, double* __restrict__ im, const Z* __restrict__ out,
                       const double* __restrict__ objectives,
                       int r, double ridge, int* __restrict__ status, Z* __restrict__ metrics,
                       const double* __restrict__ ridges) {
    if (ridges) ridge = ridges[blockIdx.x];
    __shared__ Z x[MaxRank*48];
    int base = blockIdx.x*48*r;
    re += base; im += base; out += base;
    double costs[2];
    Z scores[2];
    for (int pass=0; pass<2; pass++) {
        EACH(i,48*r) x[i] = pass ? out[i] : Z{re[i],im[i]};
        __syncthreads();
        int b = threadIdx.x >> 4, c = threadIdx.x & 15;
        double loss = 0;
        for (int i=0; i<16; i+=8) {
            Z v[8] = {};
            for (int t=48*(r-1); t>=0; t-=48) {
                Z bc = x[t+16+b]*x[t+32+c];
                #pragma unroll
                for (int j=0; j<8; j++) v[j] = fmaZ(x[t+i+j], bc, v[j]);
            }
            #pragma unroll
            for (int j=0; j<8; j++) {
                int a = i + j;
                v[j].x -= double((a&3)==(b>>2) && (b&3)==(c>>2) && (c&3)==(a>>2));
                loss = fma(v[j].x, v[j].x, fma(v[j].y, v[j].y, loss));
            }
        }
        double penalty = 0, norm = 0;
        EACH(t,r) {
            double u=0, v=0, w=0;
            #pragma unroll
            for (int j=0; j<16; j++) {
                u += sq(x[t*48+j]);
                v += sq(x[t*48+16+j]);
                w += sq(x[t*48+32+j]);
            }
            double product = u*v*w;
            penalty += ridge*product;
            norm += sqrt(product);
        }
        replaySum3(loss, norm, penalty);
        scores[pass].x = loss;
        scores[pass].y = norm/8;
        costs[pass] = loss + penalty;
    }
    double objective = objectives[blockIdx.x];
    if (!isfinite(costs[0]) || !isfinite(costs[1]) || !isfinite(objective) ||
        fabs(sqrt(costs[1])-sqrt(objective)) > 1.e-8*fmax(1.0,sqrt(costs[1]))) {
        if (!threadIdx.x) atomicExch(status,1);
        return;
    }
    // Store the unpenalized SSE and combined norm ratio of the factors that
    // actually leave this tile, including when the input wins the comparison.
    bool accept = costs[1] <= costs[0];
    if (metrics && !threadIdx.x) metrics[blockIdx.x] = scores[accept ? 1 : 0];
    if (accept) {
        EACH(i,48*r) { re[i] = x[i].x; im[i] = x[i].y; }
    }
}

// Calls use a private stream. CUDA releases the cached per-device allocations
// at context teardown. Serialize the host API to reuse the workspace safely.
struct Workspace {
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    Z* buffer = nullptr;
    size_t capacity = 0;
    int tile = 188;
};
}

#define CHECK(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) return int(rc); } while (0)
static int run(double* re, double* im, int rank, int count, int steps, double ridge,
               float* ms, double* metrics, const double* ridges) {
    if (!re || !im || re==im || !ms || rank<1 || rank>MaxRank || count<1 || steps<0 ||
        !(ridge>0 && std::isfinite(ridge))) return int(cudaErrorInvalidValue);
    static std::mutex lock;
    static std::map<int,Workspace> devices;
    std::lock_guard<std::mutex> guard(lock);
    int device;
    CHECK(cudaGetDevice(&device));
    auto& ws = devices[device];
    if (!ws.stream) {
        int smCount = 188;
        if (cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && smCount > 0)
            ws.tile = smCount;
        CHECK(cudaFuncSetAttribute(optimize,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Shared)));
        CHECK(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    }
    if (!ws.begin) CHECK(cudaEventCreate(&ws.begin));
    if (!ws.end) CHECK(cudaEventCreate(&ws.end));
    int lanes = count<ws.tile ? count : ws.tile;
    size_t size = size_t(rank)*48*count;
    size_t tail = (size_t(lanes)+count)*sizeof(double) + sizeof(int);
    size_t need = 2*size + size_t(lanes)*Scratch + count + (tail+sizeof(Z)-1)/sizeof(Z);
    if (need>ws.capacity) {
        if (ws.buffer) CHECK(cudaFree(ws.buffer));
        ws.buffer = nullptr;
        ws.capacity = 0;
        CHECK(cudaMalloc(&ws.buffer,need*sizeof(Z)));
        ws.capacity = need;
    }
    Z* out = ws.buffer;
    double* a = reinterpret_cast<double*>(out+size);
    double* b = a+size;
    Z* scratch = out+2*size;
    Z* scores = scratch+size_t(lanes)*Scratch;
    double* costs = reinterpret_cast<double*>(scores+count);
    double* penalties = costs+lanes;
    int* status = reinterpret_cast<int*>(penalties+count);
    cudaStream_t stream = ws.stream;
    // Complete any queued host transfer before returning through an error
    // path and releasing the caller's pinned arrays.
    struct Pending {
        cudaStream_t stream;
        ~Pending() { if (stream) cudaStreamSynchronize(stream); }
    } pending{stream};
    CHECK(cudaMemcpyAsync(a,re,size*sizeof(double),cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemcpyAsync(b,im,size*sizeof(double),cudaMemcpyHostToDevice,stream));
    if (ridges) CHECK(cudaMemcpyAsync(penalties,ridges,count*sizeof(double),cudaMemcpyHostToDevice,stream));
    CHECK(cudaMemsetAsync(status,0,sizeof(int),stream));
    CHECK(cudaEventRecord(ws.begin,stream));
    for (int start=0; start<count; start+=lanes) {
        int batch = (count-start)<lanes ? count-start : lanes;
        size_t off = size_t(start)*rank*48;
        const double* lambda = ridges ? penalties+start : nullptr;
        // Restart L-BFGS from replayed factors between bounded launches so
        // a large step budget cannot turn into a single long display kernel.
        int remaining = steps;
        do {
            int iterations = remaining < StepTile ? remaining : StepTile;
            optimize<<<batch,Threads,sizeof(Shared),stream>>>(a+off,b+off,out+off,scratch,costs,rank,iterations,ridge,lambda);
            CHECK(cudaGetLastError());
            Z* report = metrics && iterations==remaining ? scores+start : nullptr;
            replay<<<batch,Threads,0,stream>>>(a+off,b+off,out+off,costs,rank,ridge,status,report,lambda);
            CHECK(cudaGetLastError());
            remaining -= iterations;
        } while (remaining>0);
    }
    CHECK(cudaEventRecord(ws.end,stream));
    int failed = 0;
    CHECK(cudaMemcpyAsync(&failed,status,sizeof(int),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaEventElapsedTime(ms,ws.begin,ws.end));
    if (failed) return -1;
    if (metrics) CHECK(cudaMemcpyAsync(metrics,scores,count*sizeof(Z),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaMemcpyAsync(re,a,size*sizeof(double),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaMemcpyAsync(im,b,size*sizeof(double),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    pending.stream = nullptr;
    return 0;
}

extern "C" EXPORT int complex_varpro(double* re, double* im, int rank, int count,
                                                    int steps, double ridge, float* ms) {
    return run(re,im,rank,count,steps,ridge,ms,nullptr,nullptr);
}

extern "C" EXPORT int complex_varpro_stats(double* re, double* im, int rank, int count,
                                                         int steps, double ridge, float* ms, double* metrics,
                                                         const double* ridges) {
    if (!metrics) return int(cudaErrorInvalidValue);
    if (ridges) for (int i=0; i<count; i++)
        if (!(ridges[i]>0 && std::isfinite(ridges[i]))) return int(cudaErrorInvalidValue);
    return run(re,im,rank,count,steps,ridge,ms,metrics,ridges);
}
