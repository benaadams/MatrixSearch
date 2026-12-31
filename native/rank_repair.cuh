#include "export.h"
namespace {
__device__ int contribution(const int* p, int i, int j, int k) {
    return p[i]*p[16+j]*p[32+k];
}

// Each block evaluates a replacement of one or two whole products.
__global__ void evaluateRepairs(const int* factors, const int* residual, const int* proposals, long long* costs) {
    const int* p = proposals + blockIdx.x*98;
    const int* a = factors + p[0]*48;
    const int* b = factors + p[1]*48;
    int misses = 0, extra = 0, lane = threadIdx.x;
    long long squared = 0;
    for (int n = lane; n < 4096; n += threads) {
        int i = n >> 8, j = (n >> 4) & 15, k = n & 15;
        int r = residual[n] + contribution(a,i,j,k) - contribution(p+2,i,j,k);
        if (a != b) r += contribution(b,i,j,k) - contribution(p+50,i,j,k);
        bool target = i%4 == j/4 && j%4 == k/4 && k%4 == i/4;
        misses += r != 0 && target;
        extra += r != 0 && !target;
        squared += (long long)r*r;
    }
    misses = warpReduceAdd(misses);
    extra = warpReduceAdd(extra);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) squared += __shfl_xor_sync(0xffffffffu, squared, d);
    __shared__ int m[8], e[8];
    __shared__ long long s[8];
    if ((lane & 31) == 0) { m[lane >> 5] = misses; e[lane >> 5] = extra; s[lane >> 5] = squared; }
    __syncthreads();
    if (!lane) {
        long long tm = 0, te = 0, ts = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) { tm += m[w]; te += e[w]; ts += s[w]; }
        costs[blockIdx.x*3] = tm;
        costs[blockIdx.x*3+1] = te;
        costs[blockIdx.x*3+2] = ts;
    }
}
}

extern "C" EXPORT int rank_repair(const int* f, int rank, const int* residual,
    const int* moves, int count, long long* costs, float* ms) {
    if (!f || !residual || !moves || !costs || !ms || rank < 1 || rank > maxRank ||
        count < 1 || count > 4096) return -1;
    for (int p = 0; p < count; ++p)
        for (int i = 0; i < 2; ++i)
            if ((unsigned)moves[98*p+i] >= (unsigned)rank) return -2;
    struct RepairWs {
        Buffer<int> factors, errors, proposals;
        Buffer<long long> scores;
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr, stop = nullptr;
    };
    static std::mutex gate;
    static std::map<int, RepairWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    RepairWs& ws = workspaces[device];
    if (!ws.stream) CHECK_CUDA(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.start) CHECK_CUDA(cudaEventCreate(&ws.start));
    if (!ws.stop) CHECK_CUDA(cudaEventCreate(&ws.stop));
    CHECK_CUDA(ws.factors.allocate(rank*48));
    CHECK_CUDA(ws.errors.allocate(4096));
    CHECK_CUDA(ws.proposals.allocate(count*98));
    CHECK_CUDA(ws.scores.allocate(count*3));
    cudaStream_t stream = ws.stream;
    RankDrain drain{stream};
    CHECK_CUDA(cudaEventRecord(ws.start, stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.factors.data,f,rank*48*sizeof(int),cudaMemcpyHostToDevice,stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.errors.data,residual,4096*sizeof(int),cudaMemcpyHostToDevice,stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.proposals.data,moves,count*98*sizeof(int),cudaMemcpyHostToDevice,stream));
    evaluateRepairs<<<count,threads,0,stream>>>(ws.factors.data,ws.errors.data,ws.proposals.data,ws.scores.data);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(costs,ws.scores.data,count*3*sizeof(long long),cudaMemcpyDeviceToHost,stream));
    CHECK_CUDA(cudaEventRecord(ws.stop, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    drain.s = nullptr;
    CHECK_CUDA(cudaEventElapsedTime(ms,ws.start,ws.stop));
    return 0;
}
