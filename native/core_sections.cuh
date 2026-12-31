#include "export.h"
#include <cuda_runtime.h>
#include <stdint.h>
namespace section {
using Word=unsigned;
struct Plane{
    Word p,n;
    __device__ __forceinline__ Plane plus(Plane y)const{
        Word z=~(p|n),w=~(y.p|y.n);
        return {(p&w)|(y.p&z)|(n&y.n),(n&w)|(y.n&z)|(p&y.p)};
    }
    __device__ __forceinline__ Plane scale(Word f,Word g)const{
        return {(p&f)|(n&g),(n&f)|(p&g)};
    }
};
// Ternary vectors use ordinary base-3 codes. Restrict to a leading digit
// 1 at the highest nonzero coordinate via a precomputed projective atlas.
__global__ void atlas(const Plane* matrix,Plane* buf){
    int id=threadIdx.x;
    int j=id%12;
    int g=blockIdx.x%4;
    int k=blockIdx.x/4;
    int t=id/12;
    if(t>=27)return;
    Plane v{0,0};
    #pragma unroll
    for(int i=0;i<3;i++){
        Plane a=matrix[k*144+12*(g*3+i)+j];
        v=v.plus(a.scale(-(t%3==1),-(t%3==2)));t/=3;
    }
    buf[blockIdx.x*324+id]=v;
}
__global__ void lines(const Plane* atlas,const Word* codes,Word* output,int size,int stride){
    int k=blockIdx.y;
    __shared__ Plane table[1296];
    #pragma unroll
    for(int i=threadIdx.x;i<1296;i+=256)table[i]=atlas[k*1296+i];
    __syncthreads();
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=size)return;
    Word code=codes[i],q=code;
    int a=q%27*12;q/=27;
    int b=324+q%27*12;q/=27;
    int c=648+q%27*12;
    int d=972+q/27*12;
    Plane v[12];
    #pragma unroll
    for(int j=0;j<12;j++)
        v[j]=table[a+j].plus(table[b+j]).plus(table[c+j].plus(table[d+j]));
    #pragma unroll
    for(int h=0;h<12;h++){
        Word p=v[h].p,n=v[h].n,t=p|n;
        if(t==0){
            Word* dst=output+k*stride;
            Word pos=atomicAdd(dst,1u);
            if(pos<stride-1)dst[1+pos]=code;
            return;
        }
        Word bit=t&-t;
        Plane u=p&bit?Plane{n,p}:Plane{p,n};
        #pragma unroll
        for(int j=h+1;j<12;j++){
            Word f=-((v[j].p&bit)!=0),g=-((v[j].n&bit)!=0);
            v[j]=v[j].plus(u.scale(f,g));
        }
    }
}
}
extern "C" EXPORT int section_scan(const unsigned* q,const unsigned* codes,int size,int batches,unsigned* dst,int stride){
    if(!q||!codes||!dst||size<1||size>265720||batches<1||batches>128||stride<2||stride>265721)return -1;
    struct SecWs {
        Allocation<unsigned> buf;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,SecWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    cudaError_t rc=cudaGetDevice(&device);
    if(rc!=cudaSuccess)return (int)rc;
    SecWs& ws=workspaces[device];
    if(!ws.stream){rc=cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking);if(rc!=cudaSuccess)return (int)rc;}
    size_t a=288*(size_t)batches,b=2592*(size_t)batches,c=(size_t)size,e=(size_t)stride*batches;
    rc=ws.buf.ensure(a+b+c+e);if(rc!=cudaSuccess)return (int)rc;
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    unsigned* base=ws.buf.data;
    unsigned* atlas=base+a;unsigned* list=atlas+b;unsigned* out=list+c;
    rc=cudaMemcpyAsync(base,q,4*a,cudaMemcpyHostToDevice,stream);
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(list,codes,4*c,cudaMemcpyHostToDevice,stream);
    if(rc==cudaSuccess)rc=cudaMemsetAsync(out,0,4*e,stream);
    if(rc==cudaSuccess){
        section::atlas<<<batches*4,352,0,stream>>>((section::Plane*)base,(section::Plane*)atlas);
        rc=cudaGetLastError();
    }
    if(rc==cudaSuccess){
        section::lines<<<dim3((size+255)/256,batches),256,0,stream>>>((section::Plane*)atlas,list,out,size,stride);
        rc=cudaGetLastError();
    }
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(dst,out,4*e,cudaMemcpyDeviceToHost,stream);
    if(rc==cudaSuccess){rc=cudaStreamSynchronize(stream);if(rc==cudaSuccess)drain.s=nullptr;}
    return (int)rc;
}

