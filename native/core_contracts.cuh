#include "export.h"
// Rank screen over F3. One 16-bit word encodes the ones and twos in a row.
// Evaluate every projective contraction against all 3^m visible adjustments.
namespace {
__device__ __forceinline__ unsigned rowNeg(unsigned a){return (a>>8)|((a&255)<<8);}
__device__ __forceinline__ unsigned rowAdd(unsigned a,unsigned b){
    unsigned x=a&255,y=a>>8,u=b&255,v=b>>8,f=~(x|y),g=~(u|v);
    return (x&g)|(u&f)|(y&v)|(((y&g)|(v&f)|(x&u))<<8);
}
__global__ void visibleSums(const unsigned short* input,unsigned short* sums,int m,int count){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    int q=id;unsigned v[8]={};
    for(int i=0;i<m;i++,q/=3){
        int c=q%3;
        #pragma unroll
        for(int j=0;j<8;j++){
            unsigned x=input[8*i+j];
            if(c)v[j]=rowAdd(v[j],c==1?x:rowNeg(x));
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++)sums[count*j+id]=v[j];
}
__global__ void contractRanks(const unsigned short* input,const unsigned short* sums,int* best,int count,int limit){
    int d=blockIdx.y, id=threadIdx.x+blockIdx.x*blockDim.x;
    int value=0x7fffffff;
    if(id<count){
        unsigned basis[4]={},cols[4]={};
        int rank=0;
        #pragma unroll
        for(int i=0;i<8;i++){
            unsigned r=rowAdd(input[d*8+i],sums[count*i+id]);
            #pragma unroll
            for(int k=0;k<4;k++){
                unsigned c=cols[k];
                if(r&c)r=rowAdd(r,rowNeg(basis[k]));
                else if((r>>8)&c)r=rowAdd(r,basis[k]);
            }
            if(r){
                if(++rank>limit)break;
                unsigned mask=(r|(r>>8))&255;
                unsigned pick=mask&-mask;
                #pragma unroll
                for(int k=0;k<4;k++)if(k==rank-1){
                    basis[k]=(r&pick)?r:rowNeg(r);cols[k]=pick;
                }
            }
        }
        value=(rank<<16)|id;
    }
    for(int k=16;k;k>>=1)value=min(value,__shfl_down_sync(0xffffffff,value,k));
    if((threadIdx.x&31)==0 && value<((limit+1)<<16))atomicMin(best+d,value);
}
}
extern "C" EXPORT int core_contracts(const unsigned short* input,int m,int n,int limit,int* output){
    if(!input||!output||m<6||m>9||n<1||n>364||limit<1||limit>4)return -1;
    int count=1;for(int i=0;i<m;i++)count*=3;
    struct ContractsWs {
        Allocation<unsigned short> a,sums;
        Allocation<int> best;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,ContractsWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    GPU(cudaGetDevice(&device));
    ContractsWs& ws=workspaces[device];
    if(!ws.stream)GPU(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    GPU(ws.a.ensure((size_t)(m+n)*8));
    GPU(ws.sums.ensure((size_t)count*8));
    GPU(ws.best.ensure(n));
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    GPU(cudaMemcpyAsync(ws.a.data,input,(size_t)(m+n)*16,cudaMemcpyHostToDevice,stream));
    GPU(cudaMemsetAsync(ws.best.data,0x7f,(size_t)n*4,stream));
    visibleSums<<<(count+127)/128,128,0,stream>>>(ws.a.data,ws.sums.data,m,count);
    GPU(cudaGetLastError());
    contractRanks<<<dim3((count+127)/128,n),128,0,stream>>>(ws.a.data+m*8,ws.sums.data,ws.best.data,count,limit);
    GPU(cudaGetLastError());
    GPU(cudaMemcpyAsync(output,ws.best.data,(size_t)n*4,cudaMemcpyDeviceToHost,stream));
    GPU(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    return 0;
}
