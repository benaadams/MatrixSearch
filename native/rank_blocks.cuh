#include "export.h"
namespace {
// Each half enumerates one or two complete triples of coefficient changes.
// Return both modular signatures and exact deltas for a deterministic host join.
__device__ int changedTerm(const int* f, int n, int hit, int code, int jump) {
    int d[5]={0,1,-1,jump,-jump};
    int i=n>>8, j=n/16%16, k=n%16;
    return (f[i]+(i==(hit>>8)?d[code%5]:0))*
           (f[16+j]+(j==(hit/16%16)?d[code/5%5]:0))*
           (f[32+k]+(k==hit%16?d[code/25]:0));
}
__global__ void blockHalves(const int* f,const int* r,int products,int d,int jump,int a,int b,int* out) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=31250)return;
    int side=row/15625,code=row%15625;
    int* dst=out+3*row;
    dst[0]=-1;
    if(side && products==3 && code>=125)return;
    int x=0,y=0;
    for(int t=2*side;t<2*side+2 && t<products;t++,code/=125) {
        const int* p=f+t*48;
        int choice=code%125;
        int delta[5]={0,1,-1,jump,-jump};
        for(int l=0;l<3;l++) {
            int j=16*l+((a>>(8-4*l))&15);
            int v=p[j]+delta[choice%5];
            if(abs(v)>(l==2?64*d:d))return;
            if(!v) {
                bool any=false;
                for(int i=16*l;i<16*(l+1);i++)any|=i!=j && p[i]!=0;
                if(!any)return;
            }
            choice/=5;
        }
        x+=changedTerm(p,a,a,code%125,jump)-changedTerm(p,a,a,0,jump);
        y+=changedTerm(p,b,a,code%125,jump)-changedTerm(p,b,a,0,jump);
    }
    if(side){x=r[a]-x;y=r[b]-y;}
    // A residue modulo 385 simultaneously checks 5, 7 and 11.
    dst[0]=(x%385+385)%385+385*((y%385+385)%385);
    dst[1]=x;dst[2]=y;
}
__global__ void blockScores(const int* f,const int* r,int products,int jump,int hit,const int* ids,long long* costs){
    int lane=threadIdx.x,miss=0,extra=0;
    long long sq=0;
    for(int n=lane;n<4096;n+=256){
        int v=r[n];
        if((n>>8)==(hit>>8)||(n/16%16)==(hit/16%16)||n%16==hit%16) {
            for(int t=0;t<products;t++){
                int pair=ids[2*blockIdx.x+t/2], code=t%2?pair/125:pair%125;
                const int* p=f+t*48;
                v+=changedTerm(p,n,hit,0,jump)-changedTerm(p,n,hit,code,jump);
            }
        }
        int i=n>>8,j=n/16%16,k=n%16;
        bool target=i%4==j/4 && j%4==k/4 && k%4==i/4;
        miss+=v!=0 && target; extra+=v!=0 && !target;
        sq+=(long long)v*v;
    }
    miss=warpReduceAdd(miss);
    extra=warpReduceAdd(extra);
    #pragma unroll
    for(int d=16;d>0;d>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,d);
    __shared__ long long sum[3][8];
    if((lane&31)==0){sum[0][lane>>5]=miss;sum[1][lane>>5]=extra;sum[2][lane>>5]=sq;}
    __syncthreads();
    if(!lane){
        long long s0=0,s1=0,s2=0;
        #pragma unroll
        for(int w=0;w<8;w++){s0+=sum[0][w];s1+=sum[1][w];s2+=sum[2][w];}
        costs[3*blockIdx.x]=s0;costs[3*blockIdx.x+1]=s1;costs[3*blockIdx.x+2]=s2;
    }
}
}

extern "C" EXPORT int rank_blocks(const int* f,const int* r,int products,int d,int jump,
        int a,int b,int* halves,const int* ids,int count,long long* scores,float* ms) {
    if(!f||!r||!ms||products<3||products>4||d<1||d>16||jump<2||jump>16||
        (unsigned)a>=4096||(unsigned)b>=4096||count<0||count>2048||
        (count?(!ids||!scores):!halves))return -1;
    for(int i=0;i<2*count;i++)if((unsigned)ids[i]>=15625)return -2;
    struct BlocksWs {
        Buffer<int> g,e,batch;
        Buffer<long long> out;
        cudaStream_t stream=nullptr;
        cudaEvent_t begin=nullptr,end=nullptr;
    };
    static std::mutex gate;
    static std::map<int,BlocksWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    BlocksWs& ws=workspaces[device];
    if(!ws.stream)CHECK_CUDA(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.begin)CHECK_CUDA(cudaEventCreate(&ws.begin));
    if(!ws.end)CHECK_CUDA(cudaEventCreate(&ws.end));
    CHECK_CUDA(ws.g.allocate(products*48));CHECK_CUDA(ws.e.allocate(4096));
    CHECK_CUDA(ws.batch.allocate(count?2*count:3*31250));
    if(count){CHECK_CUDA(ws.out.allocate(3*count));}
    cudaStream_t stream=ws.stream;
    RankDrain drain{stream};
    CHECK_CUDA(cudaEventRecord(ws.begin,stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.g.data,f,products*48*sizeof(int),cudaMemcpyHostToDevice,stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.e.data,r,4096*sizeof(int),cudaMemcpyHostToDevice,stream));
    if(count){
        CHECK_CUDA(cudaMemcpyAsync(ws.batch.data,ids,2*count*sizeof(int),cudaMemcpyHostToDevice,stream));
        blockScores<<<count,256,0,stream>>>(ws.g.data,ws.e.data,products,jump,a,ws.batch.data,ws.out.data);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(scores,ws.out.data,3*count*sizeof(long long),cudaMemcpyDeviceToHost,stream));
    }else{
        blockHalves<<<(31250+255)/256,256,0,stream>>>(ws.g.data,ws.e.data,products,d,jump,a,b,ws.batch.data);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(halves,ws.batch.data,3*31250*sizeof(int),cudaMemcpyDeviceToHost,stream));
    }
    CHECK_CUDA(cudaEventRecord(ws.end,stream));CHECK_CUDA(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    CHECK_CUDA(cudaEventElapsedTime(ms,ws.begin,ws.end));
    return 0;
}
