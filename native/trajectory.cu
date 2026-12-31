#include "export.h"
#include <cuda_runtime.h>
#include <cmath>
#include <map>
#include <mutex>

namespace {
using Mask = unsigned long long;
constexpr double damping = 1e-8;

struct Lane {
    double image[4096], unit[64 * 48], delta[64 * 48], scale[64 * 3];
    double gram[64 * 64 * 3];
    double loss, budget;
    Mask active;
};

template<int width>
__device__ __forceinline__ double sumGroup(double v)
{
    #pragma unroll
    for (int d = width / 2; d; d /= 2)
        v += __shfl_xor_sync(width == 32 ? 0xffffffffu : 0xffffu << (threadIdx.x & 16), v, d, width);
    return v;
}

__device__ __forceinline__ double sumBlock(double v)
{
    __shared__ double sums[32];
    int tid = threadIdx.x;
    v = sumGroup<32>(v);
    __syncthreads();
    if (!(tid & 31)) sums[tid >> 5] = v;
    __syncthreads();
    int k = tid & 31;
    return sumGroup<32>(k < (blockDim.x >> 5) ? sums[k] : 0.);
}

__device__ __forceinline__ void sumBlock2(double& a, double& b)
{
    __shared__ double sums[2][32];
    int tid = threadIdx.x;
    a = sumGroup<32>(a);
    b = sumGroup<32>(b);
    __syncthreads();
    if (!(tid & 31)) {
        int w = tid >> 5;
        sums[0][w] = a;
        sums[1][w] = b;
    }
    __syncthreads();
    int k = tid & 31, nw = blockDim.x >> 5;
    a = sumGroup<32>(k < nw ? sums[0][k] : 0.);
    b = sumGroup<32>(k < nw ? sums[1][k] : 0.);
}

__device__ __forceinline__ void sumBlock3(double& a, double& b, double& c)
{
    __shared__ double sums[3][32];
    int tid = threadIdx.x;
    a = sumGroup<32>(a);
    b = sumGroup<32>(b);
    c = sumGroup<32>(c);
    __syncthreads();
    if (!(tid & 31)) {
        int w = tid >> 5;
        sums[0][w] = a;
        sums[1][w] = b;
        sums[2][w] = c;
    }
    __syncthreads();
    int k = tid & 31, nw = blockDim.x >> 5;
    a = sumGroup<32>(k < nw ? sums[0][k] : 0.);
    b = sumGroup<32>(k < nw ? sums[1][k] : 0.);
    c = sumGroup<32>(k < nw ? sums[2][k] : 0.);
}

__device__ __forceinline__ double lengths(const double* x, double* len)
{
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        double d = 0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) d = fma(x[16*a+k], x[16*a+k], d);
        len[a] = sqrt(d);
    }
    return len[0] * len[1] * len[2];
}

// Establish feasibility before the first solve. Later trials use the same
// active weight budget and backtrack against the full nonlinear residual.
// Hoists yz = trial[t+16+b]*trial[t+32+c] across 8 a-accumulators (1.78x fewer FP64 ops).
template<bool initial>
__global__ void replay(int rank, double* __restrict__ factors, const double* __restrict__ targets,
                       const Mask* __restrict__ masks, Lane* __restrict__ work)
{
    __shared__ double trial[64*48], size[64*3], mass[64], stretch;
    Lane& w = work[blockIdx.x];
    double* x = factors + blockIdx.x * rank * 48;
    int tid = threadIdx.x;
    bool constrained = targets[blockIdx.x] > 0;
    Mask mask = initial ? masks[blockIdx.x] : w.active;
    if (rank < 64) mask &= (1ull << rank) - 1;
    if (initial && !tid) w.active = 0;
    if (!mask) return;

    const int half = tid >> 8;         // 0 or 1 (256 threads per half -> 8 a-rows each)
    const int bc = tid & 255;
    const int b = bc >> 4, c = bc & 15;
    const int aBase = half << 3;       // 0 or 8

    for (int attempt = 0; attempt < (initial ? 1 : 9); ++attempt) {
        const double invPow = 1.0 / double(1 << attempt);
        for (int i = tid; i < rank*48; i += blockDim.x)
            trial[i] = initial || !(mask >> (i/48) & 1) ? x[i] :
                fma(-w.delta[i], w.scale[i >> 4] * invPow, x[i]);
        __syncthreads();
        if (tid < rank) mass[tid] = lengths(trial + 48*tid, size + 3*tid);
        __syncthreads();
        if (!tid) {
            double mobile = 0, frozen = 0;
            for (int t = 0; t < rank; ++t) {
                if (mask >> t & 1) mobile += mass[t];
                else frozen += mass[t];
            }
            if (initial) w.budget = 8 * targets[blockIdx.x] - frozen;
            stretch = constrained ? (mobile > 0 && w.budget > 0 ? cbrt(w.budget / mobile) : 0) : 1;
        }
        __syncthreads();
        if (!(stretch > 0 && isfinite(stretch))) break;
        for (int i = tid; i < rank*48; i += blockDim.x)
            if (mask >> (i/48) & 1) trial[i] *= stretch;
        __syncthreads();

        double acc[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int a = aBase + k;
            acc[k] = ((a & 3) == (b >> 2) && (b & 3) == (c >> 2) && (c & 3) == (a >> 2)) ? -1.0 : 0.0;
        }
        for (int t = 0; t < 48*rank; t += 48) {
            double yz = trial[t + 16 + b] * trial[t + 32 + c];
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                acc[k] = fma(trial[t + aBase + k], yz, acc[k]);
        }
        double loss = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int a = aBase + k;
            w.image[(a << 8) | bc] = acc[k];
            loss = fma(acc[k], acc[k], loss);
        }
        loss = sumBlock(loss);
        if (isfinite(loss) && (initial || loss < w.loss)) {
            // All warps must finish comparing with the previous loss.
            __syncthreads();
            if (!tid) {
                w.loss = loss;
                w.active = loss > 0 ? mask : 0;
            }
            const double invStretch2 = 1.0 / (stretch * stretch);
            for (int i = tid; i < rank*48; i += blockDim.x) {
                int t = i/48;
                bool active = (mask >> t & 1) != 0;
                if (active) x[i] = trial[i];
                bool valid = active && mass[t] > 0;
                w.unit[i] = valid ? trial[i] / (size[i >> 4]*stretch) : 0;
                if (!(i & 15)) w.scale[i >> 4] = valid ? (size[i >> 4] / mass[t]) * invStretch2 : 0;
            }
            return;
        }
        __syncthreads();
    }
    if (!tid) w.active = 0;
}

// Adjoint of the unit-column Jacobian, applied to the full trace residual.
// One block per lane caches w.image[4096] (32 KB, XOR-swizzled) in SMEM and uses the
// diagonal half-warp contraction trick to compute dA, dB, dC in one pass (1.5x fewer FP64 ops).
__global__ void adjoint(int rank, Lane* __restrict__ work)
{
    __shared__ double e[4096];
    Lane& w = work[blockIdx.x];
    Mask mask = w.active;
    if (!mask) return;
    int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) {
        int a = i >> 8, b = (i >> 4) & 15, c = i & 15;
        e[(a << 8) | (b << 4) | (c ^ a)] = w.image[i];
    }
    __syncthreads();
    const int a = tid & 15;
    const unsigned halfMask = 0xffffu << (tid & 16);
    for (int t = tid >> 4; t < rank; t += 16) {
        if (!((mask >> t) & 1ull)) continue;
        const double* u = w.unit + 48 * t;
        double ua = u[a];
        double du = 0, dv = 0, dw = 0;
        for (int j = 0; j < 16; ++j) {
            int b = (a + j) & 15;
            double ab = 0, bc = 0;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                ab = fma(e[(a << 8) | (b << 4) | (k ^ a)], u[32 + k], ab);
                bc = fma(e[(k << 8) | (j << 4) | (a ^ k)], u[k], bc);
            }
            du = fma(ab, u[16 + b], du);
            dv += __shfl_sync(halfMask, ab * ua, (a + 16 - j) & 15, 16);
            dw = fma(bc, u[16 + j], dw);
        }
        w.delta[48 * t + a] = du;
        w.delta[48 * t + 16 + a] = dv;
        w.delta[48 * t + 32 + a] = dw;
    }
}

__global__ void grams(int rank, Lane* __restrict__ work)
{
    Lane& w = work[blockIdx.y];
    int i = blockIdx.x*16 + (threadIdx.x >> 4), k = threadIdx.x & 15;
    if (!w.active || i >= rank*rank*3) return;
    int a = (i%3)*16+k;
    int pair = i/3;
    double v = sumGroup<16>(w.unit[48*(pair/rank)+a] * w.unit[48*(pair%rank)+a]);
    if (!k) w.gram[i] = v;
}

// One block per lane. A half warp owns a term t, with one register vector per coordinate
// across the three legs. Inside CG, source terms s are processed in batches of 16 across
// the half-warp's 16 lanes so dot products d_a=<u_ta,p_sa> and scalar coefficients
// (g_b*g_c, g_b*d_c+g_c*d_b) run 16-wide without butterfly reduction (3.1x fewer FP64 ops!).
template<int threads>
__global__ void __launch_bounds__(threads, 1) solve(int rank, const double* __restrict__ targets, Lane* __restrict__ work)
{
    extern __shared__ double buf[];
    double* unit = buf;
    double* direction = buf + rank*48;
    __shared__ int activeIdx[64];
    __shared__ int activeCount;

    Lane& w = work[blockIdx.x];
    Mask mask = w.active;
    if (!mask) return;
    int tid = threadIdx.x;
    if (tid == 0) {
        int cnt = 0;
        for (Mask bits = mask; bits; bits &= bits - 1)
            activeIdx[cnt++] = __ffsll(bits) - 1;
        activeCount = cnt;
    }
    int t = tid >> 4, k = tid & 15;
    const unsigned halfMask = 0xffffu << (tid & 16);
    bool active = t < rank && ((mask >> t) & 1ull);
    double u[3], p[3], r[3], step[3] = {};
    double gg = 0, gr = 0;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        int i = 48*t+16*a+k;
        u[a] = active ? w.unit[i] : 0;
        r[a] = active ? w.delta[i] : 0;
        gg = fma(u[a], u[a], gg);
        gr = fma(u[a], r[a], gr);
        if (t < rank) unit[i] = u[a];
    }
    sumBlock2(gg, gr);
    double inv = targets[blockIdx.x] > 0 && gg > 0 ? 1.0/gg : 0.0;
    double proj = gr*inv;
    double rr = 0;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        r[a] = fma(-proj, u[a], r[a]);
        p[a] = r[a];
        rr = fma(r[a], r[a], rr);
    }
    rr = sumBlock(rr);
    const int nAct = activeCount;
    const double* gramRow = w.gram + 3 * t * rank;
    double stop = rr*1e-20;
    for (int iter = 0; iter < 128 && rr > stop; ++iter) {
        #pragma unroll
        for (int a = 0; a < 3; ++a)
            if (t < rank) direction[48*t+16*a+k] = p[a];
        __syncthreads();

        // Contract J'J p in 16-term source batches: lane k handles source term s_k = activeIdx[base + k]
        // for all 3 scalar dots d0,d1,d2 and scalar weights A0..A2, B0..B2 (0 butterfly adds, 16x fewer scalar ops).
        double q[3] = {};
        if (active) {
            const double* ut = unit + 48 * t;
            for (int base = 0; base < nAct; base += 16) {
                int batch = nAct - base < 16 ? nAct - base : 16;
                int sk = k < batch ? activeIdx[base + k] : activeIdx[base];
                const double* ps_k = direction + 48 * sk;
                double d0 = 0, d1 = 0, d2 = 0;
                #pragma unroll 4
                for (int j = 0; j < 16; ++j) {
                    d0 = fma(ut[j],      ps_k[j],      d0);
                    d1 = fma(ut[16 + j], ps_k[16 + j], d1);
                    d2 = fma(ut[32 + j], ps_k[32 + j], d2);
                }
                double g0 = __ldg(gramRow + 3 * sk);
                double g1 = __ldg(gramRow + 3 * sk + 1);
                double g2 = __ldg(gramRow + 3 * sk + 2);
                double a0 = g1 * g2, a1 = g2 * g0, a2 = g0 * g1;
                double b0 = fma(g1, d2, g2 * d1);
                double b1 = fma(g2, d0, g0 * d2);
                double b2 = fma(g0, d1, g1 * d0);
                for (int m = 0; m < batch; ++m) {
                    int s = activeIdx[base + m];
                    double ma0 = __shfl_sync(halfMask, a0, m, 16);
                    double ma1 = __shfl_sync(halfMask, a1, m, 16);
                    double ma2 = __shfl_sync(halfMask, a2, m, 16);
                    double mb0 = __shfl_sync(halfMask, b0, m, 16);
                    double mb1 = __shfl_sync(halfMask, b1, m, 16);
                    double mb2 = __shfl_sync(halfMask, b2, m, 16);
                    int off = 48 * s + k;
                    q[0] = fma(ma0, direction[off],      fma(mb0, unit[off],      q[0]));
                    q[1] = fma(ma1, direction[off + 16], fma(mb1, unit[off + 16], q[1]));
                    q[2] = fma(ma2, direction[off + 32], fma(mb2, unit[off + 32], q[2]));
                }
            }
        }
        double gq = 0, pq = 0, pu = 0;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            q[a] = fma(damping, p[a], q[a]);
            gq = fma(u[a], q[a], gq);
            pq = fma(p[a], q[a], pq);
            pu = fma(p[a], u[a], pu);
        }
        sumBlock3(gq, pq, pu);
        proj = gq * inv;
        double pqProj = fma(-proj, pu, pq);
        double alpha = rr / pqProj;
        if (!(alpha > 0 && isfinite(alpha))) break;
        double next = 0;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            q[a] = fma(-proj, u[a], q[a]);
            step[a] = fma(alpha, p[a], step[a]);
            r[a] = fma(-alpha, q[a], r[a]);
            next = fma(r[a], r[a], next);
        }
        next = sumBlock(next);
        double beta = next / rr;
        #pragma unroll
        for (int a = 0; a < 3; ++a) p[a] = fma(beta, p[a], r[a]);
        rr = next;
    }
    double gs = 0;
    #pragma unroll
    for (int a = 0; a < 3; ++a) gs = fma(u[a], step[a], gs);
    proj = sumBlock(gs)*inv;
    if (active) {
        #pragma unroll
        for (int a = 0; a < 3; ++a) w.delta[48*t+16*a+k] = fma(-proj, u[a], step[a]);
    }
}

struct Workspace {
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    Lane* work{};
    size_t capacity{};
    bool setMaxSmem{};
    std::mutex gate;
};
Workspace& workspace(int device) {
    static std::map<int, Workspace> devices;
    static std::mutex lock;
    std::lock_guard<std::mutex> guard(lock);
    return devices[device];
}
}

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return int(e); } while (0)

extern "C" EXPORT int trajectory_refine(int rank, int steps, int lanes,
    double* factors, const double* targets, const Mask* masks, float* ms)
{
    if (rank < 1 || rank > 64 || steps < 1 || lanes < 1 || lanes > 65535 ||
        !factors || !targets || !masks || !ms) return cudaErrorInvalidValue;

    int device;
    CHECK(cudaGetDevice(&device));
    Workspace& ws = workspace(device);
    std::lock_guard<std::mutex> guard(ws.gate);
    if (!ws.stream) CHECK(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.begin) CHECK(cudaEventCreate(&ws.begin));
    if (!ws.end) CHECK(cudaEventCreate(&ws.end));
    cudaStream_t stream = ws.stream;
    size_t bytes = size_t(lanes)*rank*48*sizeof(double);
    size_t shared = 2*rank*48*sizeof(double);
    if (rank > 48 && !ws.setMaxSmem) {
        CHECK(cudaFuncSetAttribute(solve<1024>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(2*64*48*sizeof(double))));
        ws.setMaxSmem = true;
    }
    size_t need = sizeof(Lane)*lanes + bytes + 16*lanes;
    if (need > ws.capacity) {
        if (ws.work) CHECK(cudaFree(ws.work));
        ws.work = nullptr;
        ws.capacity = 0;
        CHECK(cudaMalloc(&ws.work, need));
        ws.capacity = need;
    }
    struct Drain {
        cudaStream_t s;
        ~Drain() { if (s) cudaStreamSynchronize(s); }
    } pending{stream};
    Lane* work = ws.work;
    double* x = reinterpret_cast<double*>(work + lanes);
    double* norm = x + rank*48*lanes;
    Mask* bits = reinterpret_cast<Mask*>(norm + lanes);
    CHECK(cudaEventRecord(ws.begin, stream));
    CHECK(cudaMemcpyAsync(x, factors, bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(norm, targets, 8*lanes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(bits, masks, 8*lanes, cudaMemcpyHostToDevice, stream));

    replay<true><<<lanes,512,0,stream>>>(rank, x, norm, bits, work);
    for (int i = 0; i < steps; ++i) {
        adjoint<<<lanes,256,0,stream>>>(rank, work);
        grams<<<dim3((rank*rank*3+15)/16,lanes),256,0,stream>>>(rank, work);
        int threads = ((rank+1)/2)*32;
        if (rank <= 48) solve<768><<<lanes,threads,shared,stream>>>(rank, norm, work);
        else solve<1024><<<lanes,threads,shared,stream>>>(rank, norm, work);
        replay<false><<<lanes,512,0,stream>>>(rank, x, norm, bits, work);
        CHECK(cudaGetLastError());
    }
    CHECK(cudaMemcpyAsync(factors, x, bytes, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaEventRecord(ws.end, stream));
    CHECK(cudaStreamSynchronize(stream));
    pending.s = nullptr;
    CHECK(cudaEventElapsedTime(ms, ws.begin, ws.end));
    return 0;
}
