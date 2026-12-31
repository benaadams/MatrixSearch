#include "export.h"
namespace {
constexpr int groupPrime = 1000003;
// Fast division-free reduction mod 1000003 for signed 64-bit |x| <= 2*10^12 using Barrett reciprocal.
__device__ __forceinline__ int modGroupPrime(long long x) {
    // floor(2^64 / 1000003) = 18446688733643ULL; exact for |x| < 10^15 with 1 correction step.
    unsigned long long ax = x < 0 ? (unsigned long long)(-x) : (unsigned long long)x;
    unsigned long long q = __umul64hi(ax, 18446688733643ULL);
    unsigned long long r = ax - q * (unsigned long long)groupPrime;
    if (r >= (unsigned long long)groupPrime) r -= (unsigned long long)groupPrime;
    return x < 0 ? -(int)r : (int)r;
}
// Each input plane is an integer 16 x 16 projection of one unfolding.
// Independent columns after projection certify a lower bound before projection.
__global__ void groupFilter(const int* __restrict__ planes, const int* __restrict__ slots, int rank, int k, int* __restrict__ output) {
    __shared__ int m[256], pivot;
    int tid = threadIdx.x, row = tid >> 4, col = tid & 15;
    const int* subset = slots + blockIdx.x*k;
    for (int mode = 0; mode < 3; ++mode) {
        const int* p = planes + mode*(rank+1)*256 + tid;
        int a = p[rank*256];
        for (int t = 0; t < k; ++t) a += p[subset[t]*256];
        m[tid] = modGroupPrime(a);
        __syncthreads();
        for (int j = 0; j <= k; ++j) {
            if (tid < 32) {
                unsigned nz = __ballot_sync(0xffffffffu, tid < 16 && m[16*tid+j] != 0);
                if (!tid) pivot = nz ? (__ffs(nz) - 1) : 16;
            }
            __syncthreads();
            int q = pivot;
            if (q == 16) break;
            if (j == k) {
                if (!tid) output[blockIdx.x] = mode+1;
                return;
            }
            // Also eliminate the pivot row itself. No modular division needed.
            int w = m[row*16+j], u = m[q*16+j], b = m[q*16+col];
            __syncthreads();
            if (col > j && col <= k)
                m[tid] = modGroupPrime((long long)u*m[tid] - (long long)w*b);
            __syncthreads();
        }
        __syncthreads();
    }
    if (!tid) output[blockIdx.x] = 0;
}

template<int Width>
__device__ float groupSum(float x) {
    for (int delta = Width/2; delta; delta >>= 1) x += __shfl_down_sync(0xffffffff,x,delta,Width);
    return x;
}

// One independent block per start. Store only the local tensor and k products.
// Coordinates outside the active fibers have already been removed by the host.
template<int Width>
__global__ void fitGroup(float* starts, const float* target, float* loss, int k,
                         int x, int y, int zdim, int sweeps) {
    constexpr int block = Width*Width;
    // The eight-coordinate case uses two warps, with eight threads per dot product.
    const int nx=Width==8?8:x, ny=Width==8?8:y, nz=Width==8?8:zdim;
    __shared__ float r[Width*Width*Width], v[32*48], sum[block];
    int tid = threadIdx.x, size = nx*ny*nz;
    float* f = starts + blockIdx.x*k*48;
    for (int i = tid; i < k*48; i += block) v[i] = f[i];
    __syncthreads();
    for (int n = tid; n < size; n += block) {
        int i = n/(ny*nz), j = (n/nz)%ny, l = n%nz;
        float a = target[n];
        for (int t = 0; t < k*48; t += 48) a -= v[t+i]*v[t+16+j]*v[t+32+l];
        r[n] = a;
    }
    __syncthreads();
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        for (int z = 0; z < k; ++z) {
            int t = ((sweep&1) ? k-1-z : z)*48;
            float* g = v+t;
            for (int n = tid; n < size; n += block)
                r[n] += g[n/(ny*nz)]*g[16+(n/nz)%ny]*g[32+n%nz];
            __syncthreads();
            for (int h = 0; h < 3; ++h) {
                int leg = (h+blockIdx.x)%3;
                int b = leg == 0 ? ny : leg == 1 ? nz : nx;
                int c = leg == 0 ? nz : leg == 1 ? nx : ny;
                int length = leg == 0 ? nx : leg == 1 ? ny : nz;
                int i = tid/Width;
                float dot = 0, norm = 0;
                if (i < length) {
                    for (int p = tid%Width; p < b*c; p += Width) {
                        int j = p/c, l = p%c;
                        float w = g[((leg+1)%3)*16+j]*g[((leg+2)%3)*16+l];
                        int n = leg == 0 ? (i*ny+j)*nz+l : leg == 1 ? (l*ny+i)*nz+j : (j*ny+l)*nz+i;
                        dot += w*r[n]; norm += w*w;
                    }
                }
                dot = groupSum<Width>(dot); norm = groupSum<Width>(norm);
                if (tid%Width == 0 && i < length && norm > 1.e-10f)
                    g[leg*16+i] = dot/(norm+1.e-8f);
                __syncthreads();
            }
            for (int n = tid; n < size; n += block)
                r[n] -= g[n/(ny*nz)]*g[16+(n/nz)%ny]*g[32+n%nz];
            __syncthreads();
        }
    }
    float a = 0;
    for (int n = tid; n < size; n += block) a += r[n]*r[n];
    for (int i = tid; i < k*48; i += block) f[i] = v[i];
    sum[tid] = a;
    for (int off = block/2; off; off >>= 1) {
        __syncthreads();
        if (tid < off) sum[tid] += sum[tid+off];
    }
    if (!tid) loss[blockIdx.x] = sum[0];
}
}

extern "C" EXPORT int rank_groups(const int* planes, const int* slots, int rank, int k,
                                                 int count, int* result, float* ms) {
    if (!planes || !slots || !result || !ms || rank < 12 || rank > 48 || k < 1 || k > 15 ||
        count < 1 || count > 65536) return -1;
    for (int i = 0; i < count*k; ++i) if ((unsigned)slots[i] >= (unsigned)rank) return -2;
    struct GroupsWs {
        Buffer<int> m, g, o;
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr, stop = nullptr;
    };
    static std::mutex gate;
    static std::map<int, GroupsWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    GroupsWs& ws = workspaces[device];
    if (!ws.stream) CHECK_CUDA(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.start) CHECK_CUDA(cudaEventCreate(&ws.start));
    if (!ws.stop) CHECK_CUDA(cudaEventCreate(&ws.stop));
    int len = 768*(rank+1);
    CHECK_CUDA(ws.m.allocate(len)); CHECK_CUDA(ws.g.allocate(count*k)); CHECK_CUDA(ws.o.allocate(count));
    cudaStream_t stream = ws.stream;
    RankDrain drain{stream};
    CHECK_CUDA(cudaEventRecord(ws.start, stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.m.data,planes,len*sizeof(int),cudaMemcpyHostToDevice,stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.g.data,slots,count*k*sizeof(int),cudaMemcpyHostToDevice,stream));
    groupFilter<<<count,256,0,stream>>>(ws.m.data,ws.g.data,rank,k,ws.o.data);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(result,ws.o.data,count*sizeof(int),cudaMemcpyDeviceToHost,stream));
    CHECK_CUDA(cudaEventRecord(ws.stop, stream)); CHECK_CUDA(cudaStreamSynchronize(stream));
    drain.s = nullptr;
    CHECK_CUDA(cudaEventElapsedTime(ms,ws.start,ws.stop));
    return 0;
}

extern "C" EXPORT int rank_group_fit(float* starts, const float* target, float* loss, int k,
        int x, int y, int z, int count, int sweeps, float* ms) {
    if (!starts || !target || !loss || !ms || k < 1 || k > 32 || x < 1 || x > 16 || y < 1 || y > 16 ||
        z < 1 || z > 16 || count < 1 || count > 4096 || sweeps < 1 || sweeps > 96) return -1;
    struct FitWs {
        Buffer<float> a,b,c;
        cudaStream_t stream = nullptr;
        cudaEvent_t begin = nullptr, end = nullptr;
    };
    static std::mutex gate;
    static std::map<int, FitWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    FitWs& ws = workspaces[device];
    if (!ws.stream) CHECK_CUDA(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.begin) CHECK_CUDA(cudaEventCreate(&ws.begin));
    if (!ws.end) CHECK_CUDA(cudaEventCreate(&ws.end));
    int len = count*k*48;
    CHECK_CUDA(ws.a.allocate(len)); CHECK_CUDA(ws.b.allocate(x*y*z)); CHECK_CUDA(ws.c.allocate(count));
    cudaStream_t stream = ws.stream;
    RankDrain drain{stream};
    CHECK_CUDA(cudaEventRecord(ws.begin, stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.a.data,starts,len*sizeof(float),cudaMemcpyHostToDevice,stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.b.data,target,x*y*z*sizeof(float),cudaMemcpyHostToDevice,stream));
    if (x==8 && y==8 && z==8)
        fitGroup<8><<<count,64,0,stream>>>(ws.a.data,ws.b.data,ws.c.data,k,x,y,z,sweeps);
    else
        fitGroup<16><<<count,256,0,stream>>>(ws.a.data,ws.b.data,ws.c.data,k,x,y,z,sweeps);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(starts,ws.a.data,len*sizeof(float),cudaMemcpyDeviceToHost,stream));
    CHECK_CUDA(cudaMemcpyAsync(loss,ws.c.data,count*sizeof(float),cudaMemcpyDeviceToHost,stream));
    CHECK_CUDA(cudaEventRecord(ws.end, stream)); CHECK_CUDA(cudaStreamSynchronize(stream));
    drain.s = nullptr;
    CHECK_CUDA(cudaEventElapsedTime(ms,ws.begin,ws.end));
    return 0;
}
