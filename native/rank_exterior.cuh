#include "export.h"
namespace {
// With X,Y,Z three contractions of the same mode, one product contributes
// a 3x3 skew matrix tensored with a rank-one matrix. Its rank is at most two.
__global__ void exteriorTest(const int* __restrict__ slices, const int* __restrict__ slots, int rank, int k, int* __restrict__ result) {
    __shared__ int matrix[48*48], row[48], column[48];
    __shared__ unsigned nzMask[2];
    int tid = threadIdx.x;
    const int* group = slots+blockIdx.x*k;
    for (int axis=0;axis<3;axis++) {
        for(int n=tid;n<48*48;n+=256) {
            int i=n/48, j=n%48, a=i>>4, b=j>>4, value=0;
            if(a!=b) {
                int l=3-a-b;
                const int* p=slices+axis*(rank+1)*768+l*256+(i&15)*16+(j&15);
                value=p[rank*768];
                for(int t=0;t<k;t++) value+=p[group[t]*768];
                if((a+1)%3!=b) value=-value;
            }
            matrix[n]=modGroupPrime(value);
        }
        __syncthreads();
        int found=0;
        for(int c=0;c<48 && found+48-c>2*k;c++) {
            if(tid<64) {
                unsigned nz=__ballot_sync(0xffffffffu, tid<48 && matrix[48*tid+c]!=0);
                if((tid&31)==0) nzMask[tid>>5]=nz;
            }
            __syncthreads();
            int r=nzMask[0]?(__ffs(nzMask[0])-1):(nzMask[1]?(32+__ffs(nzMask[1])-1):48);
            if(r<48 && ++found>2*k) {
                if(!tid) result[blockIdx.x]=axis+1;
                return;
            }
            if(r<48 && tid<48) {
                row[tid]=matrix[48*r+tid]; column[tid]=matrix[48*tid+c];
            }
            __syncthreads();
            if(r<48) {
                int rc=row[c];
                int cols=47-c;
                for(int idx=tid;idx<48*cols;idx+=256) {
                    int i=idx/cols, j=c+1+idx%cols, n=48*i+j;
                    matrix[n]=modGroupPrime((long long)rc*matrix[n]-(long long)column[i]*row[j]);
                }
            }
            __syncthreads();
        }
    }
    if(!tid) result[blockIdx.x]=0;
}
}

extern "C" EXPORT int rank_exterior(const int* slices,const int* slots,int rank,int k,
                                                   int count,int* result,float* ms) {
    if(!slices || !slots || !result || !ms || rank<1 || rank>48 || k<1 || k>23 || count<1 || count>32768) return -1;
    for(int i=0;i<count*k;i++) if((unsigned)slots[i]>=(unsigned)rank) return -2;
    struct ExtWs {
        Buffer<int> a,b,c;
        cudaStream_t stream=nullptr;
        cudaEvent_t begin=nullptr,end=nullptr;
    };
    static std::mutex gate;
    static std::map<int,ExtWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    ExtWs& ws=workspaces[device];
    if(!ws.stream) CHECK_CUDA(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.begin) CHECK_CUDA(cudaEventCreate(&ws.begin));
    if(!ws.end) CHECK_CUDA(cudaEventCreate(&ws.end));
    int len=(rank+1)*2304;
    CHECK_CUDA(ws.a.allocate(len)); CHECK_CUDA(ws.b.allocate(count*k)); CHECK_CUDA(ws.c.allocate(count));
    cudaStream_t stream=ws.stream;
    RankDrain drain{stream};
    CHECK_CUDA(cudaEventRecord(ws.begin,stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.a.data,slices,len*sizeof(int),cudaMemcpyHostToDevice,stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.b.data,slots,count*k*sizeof(int),cudaMemcpyHostToDevice,stream));
    exteriorTest<<<count,256,0,stream>>>(ws.a.data,ws.b.data,rank,k,ws.c.data);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(result,ws.c.data,count*sizeof(int),cudaMemcpyDeviceToHost,stream));
    CHECK_CUDA(cudaEventRecord(ws.end,stream)); CHECK_CUDA(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    CHECK_CUDA(cudaEventElapsedTime(ms,ws.begin,ws.end));
    return 0;
}
