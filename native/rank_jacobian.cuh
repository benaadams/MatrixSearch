#include "export.h"
// Batched matrix-free damped Gauss-Newton steps. Rows of the batch are
// independent. Successive kernels on the same stream synchronize CG phases.
namespace {
constexpr int cgWidth = 49 * 48;

__global__ void jacobianImage(const double* unit, const double* direction, double* image, int n) {
    __shared__ double u[cgWidth], d[cgWidth];
    int job = blockIdx.y;
    for (int i = threadIdx.x; i < n; i += threads) {
        u[i] = unit[job*n+i];
        d[i] = direction[job*n+i];
    }
    __syncthreads();
    int index = blockIdx.x*threads + threadIdx.x;
    int a = index >> 8, b = 16 + ((index >> 4) & 15), c = 32 + (index & 15);
    double sum = 0;
    for (int t = 0; t < n; t += 48)
        sum += (d[t+a]*u[t+b] + u[t+a]*d[t+b])*u[t+c] + u[t+a]*u[t+b]*d[t+c];
    image[job*4096 + index] = sum;
}

__global__ void jacobianTranspose(const double* unit, const double* image, double* normal, int n) {
    __shared__ double values[4096];
    int job = blockIdx.y;
    for (int i = threadIdx.x; i < 4096; i += threads) values[i] = image[job*4096+i];
    __syncthreads();
    int i = blockIdx.x*threads + threadIdx.x;
    if (i >= n) return;
    int leg = (i % 48) / 16, b = (leg+1)%3, c = (leg+2)%3;
    const double* term = unit + job*n + (i/48)*48;
    int base = (i & 15) << (8 - 4*leg);
    double sum = 0;
    for (int j = 0; j < 16; j++) {
        int row = base | (j << (8 - 4*b));
        double dot = 0;
        for (int k = 0; k < 16; k++)
            dot += term[16*c+k]*values[row | (k << (8 - 4*c))];
        sum += dot * term[16*b+j];
    }
    normal[job*n+i] = sum;
}


// Compute J^T J d by contracting pairs of products over the two other legs.
// One block handles 16 consecutive coordinates of one output factor.
template<int Groups>
__global__ void pairNormal(const double* __restrict__ units, const double* __restrict__ directions,
                           double* __restrict__ normal, int n) {
    __shared__ double rows[16*Groups];
    const int lane=threadIdx.x&15, group=threadIdx.x/16;
    const int a=blockIdx.x%3, b=(a+1)%3, c=(a+2)%3;
    int row=blockIdx.y*n+(blockIdx.x/3)*48+lane;
    double x=units[row+16*b], y=units[row+16*c];
    double sum=0;
    for(int j=group*48;j<n;j+=Groups*48) {
        int k=blockIdx.y*n+j+lane;
        double b0=x*units[k+16*b], c0=y*units[k+16*c];
        double b1=x*directions[k+16*b], c1=y*directions[k+16*c];
        double u=units[k+16*a], v=directions[k+16*a];
        unsigned mask=(group&1)?0xffff0000u:0x0000ffffu;
        #pragma unroll
        for(int s=8;s>0;s>>=1) {
            b0+=__shfl_xor_sync(mask,b0,s,16);
            c0+=__shfl_xor_sync(mask,c0,s,16);
            b1+=__shfl_xor_sync(mask,b1,s,16);
            c1+=__shfl_xor_sync(mask,c1,s,16);
        }
        sum+=b0*c0*v+(b0*c1+b1*c0)*u;
    }
    rows[threadIdx.x]=sum;
    __syncthreads();
    if(group==0){
        double v=0;
        #pragma unroll
        for(int h=0;h<Groups;h++) v+=rows[16*h+lane];
        normal[row+16*a]=v;
    }
}
__device__ __forceinline__ double cgSum(double value, double* warpCache) {
    int lane = threadIdx.x;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) value += __shfl_xor_sync(0xffffffffu, value, d);
    if ((lane & 31) == 0) warpCache[lane >> 5] = value;
    __syncthreads();
    double total = 0.0;
    if (lane < 32) {
        double v = lane < (threads >> 5) ? warpCache[lane] : 0.0;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (lane == 0) warpCache[0] = v;
    }
    __syncthreads();
    total = warpCache[0];
    __syncthreads();
    return total;
}

// A negative regularizer encodes projection onto the norm-budget tangent.
__global__ void cgUpdate(const double* unit, const double* normal, const double* image, const double* rules,
                         double* residual, double* dir, double* step, double* lengths, int n, bool initial, bool pair) {
    __shared__ double cache[threads];
    int job = blockIdx.x, lane = threadIdx.x, begin = job*n;
    double rule = rules[job];
    double projection = 0;
    if (rule < 0) {
        for (int i = begin+lane; i < begin+n; i += threads) projection += unit[i]*normal[i];
        projection = cgSum(projection, cache) / (n/16);
    }
    double squared = 0;
    if (initial) {
        for (int i = begin+lane; i < begin+n; i += threads) {
            step[i] = 0;
            dir[i] = residual[i] = normal[i] - projection*unit[i];
            squared += dir[i]*dir[i];
        }
    } else {
        double previous = lengths[job], denom = 0;
        for (int i = begin+lane; i < begin+n; i += threads) denom += dir[i]*dir[i];
        denom *= fabs(rule);
        // d^T (J^T J d) equals the squared norm of J d in exact arithmetic.
        if (pair) {
            for (int i=begin+lane;i<begin+n;i+=threads) denom+=dir[i]*normal[i];
        } else {
            for (int i = job*4096+lane; i < (job+1)*4096; i += threads) denom += image[i]*image[i];
        }
        denom = cgSum(denom, cache);
        double alpha = (previous > 1e-25 && denom > 0) ? previous/denom : 0;
        for (int i = begin+lane; i < begin+n; i += threads) {
            step[i] += alpha*dir[i];
            residual[i] -= alpha*(normal[i] - projection*unit[i] + fabs(rule)*dir[i]);
            squared += residual[i]*residual[i];
        }
        squared = cgSum(squared, cache);
        double beta = alpha == 0 ? 0 : squared/previous;
        for (int i = begin+lane; i < begin+n; i += threads)
            dir[i] = alpha == 0 ? 0 : residual[i] + beta*dir[i];
        if (lane == 0) lengths[job] = alpha == 0 ? 0 : squared;
        return;
    }
    squared = cgSum(squared, cache);
    if (lane == 0) lengths[job] = squared;
}
}

extern "C" EXPORT int rank_jacobian(const double* unit, const double* image, const double* rules,
    double* steps, int rank, int count, int iterations, float* milliseconds) {
    if (!unit || !image || !rules || !steps || !milliseconds || rank < 1 || rank > 49 ||
        count < 1 || count > 64 || iterations < 1 || iterations > 128) return -1;
    int n = rank*48, size = count*n;
    struct JacWs {
        Buffer<double> buffer;
        cudaStream_t stream = nullptr;
        cudaEvent_t begin = nullptr, finish = nullptr;
    };
    static std::mutex gate;
    static std::map<int, JacWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    JacWs& ws = workspaces[device];
    if (!ws.stream) CHECK_CUDA(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.begin) CHECK_CUDA(cudaEventCreate(&ws.begin));
    if (!ws.finish) CHECK_CUDA(cudaEventCreate(&ws.finish));
    CHECK_CUDA(ws.buffer.allocate((size_t)size*5+(size_t)count*(4096+2)));
    cudaStream_t stream = ws.stream;
    RankDrain drain{stream};
    double *u=ws.buffer.data, *d=u+size, *r=d+size, *s=r+size, *v=s+size, *y=v+size, *q=y+4096*count, *norm=q+count;
    CHECK_CUDA(cudaMemcpyAsync(u, unit, size*sizeof(double), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(y, image, count*4096*sizeof(double), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(q, rules, count*sizeof(double), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaEventRecord(ws.begin, stream));
    // For small batches a contraction over pairs avoids materializing the
    // 4096-entry directional derivative. Larger batches amortize the two
    // original kernels better. The initial right-hand side is always J^T y.
    const bool pair = count <= 8;
    for (int i = 0; i <= iterations; i++) {
        if (i && pair) {
            dim3 grid(rank*3,count);
            if (count <= 4) pairNormal<24><<<grid,384,0,stream>>>(u,d,v,n);
            else pairNormal<8><<<grid,128,0,stream>>>(u,d,v,n);
        } else {
            if (i) jacobianImage<<<dim3(4096/threads,count),threads,0,stream>>>(u,d,y,n);
            jacobianTranspose<<<dim3((n+threads-1)/threads,count),threads,0,stream>>>(u,y,v,n);
        }
        cgUpdate<<<count,threads,0,stream>>>(u,v,y,q,r,d,s,norm,n,i==0,pair);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaEventRecord(ws.finish, stream));
    CHECK_CUDA(cudaMemcpyAsync(steps,s,size*sizeof(double),cudaMemcpyDeviceToHost,stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    drain.s = nullptr;
    CHECK_CUDA(cudaEventElapsedTime(milliseconds,ws.begin,ws.finish));
    return 0;
}
