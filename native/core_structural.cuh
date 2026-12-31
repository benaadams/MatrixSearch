#include "export.h"
// Each half of a word is a mask of coordinates equal to 1 or 2 over F3.
namespace {
template<int N> __device__ unsigned neg3(unsigned x){
    return (x>>N)|((x&((1u<<N)-1))<<N);
}
template<int N> __device__ unsigned add3(unsigned x,unsigned y){
    unsigned a=x|neg3<N>(x),b=y|neg3<N>(y);
    return (x&~b)|(y&~a)|neg3<N>(x&y);
}

// Find every linear combination of eight slices having matrix rank one.
// The host selects a basis of the resulting matrices and solves for the
// missing factor. Return one bit per projective direction without truncation.
__global__ void pencilLines(const int* input,const int* points,unsigned* result){
    __shared__ int rows[64];
    int t=threadIdx.x,id=blockIdx.x*blockDim.x+t;
    if(t<64)rows[t]=input[blockIdx.y*64+t];
    __syncthreads();
    int v=id<3280?points[id]:0;
    unsigned first=0;
    bool ok=true;
    for(int i=0;i<8;i++){
        unsigned x=0;
        for(int b=(v&255)|(v>>8);b;b&=b-1){
            int j=__ffs(b)-1;
            unsigned r=rows[j*8+i];
            x=add3<8>(x,v&(1<<j)?r:neg3<8>(r));
        }
        if(x && first && x!=first && x!=neg3<8>(first)){ok=false;break;}
        if(x)first=x;
    }
    unsigned hits=__ballot_sync(0xffffffff,ok&&first);
    if(!(t&31))result[blockIdx.y*104+id/32]=hits;
}

// Given an RREF basis of a 47- or 48-dimensional subspace of 16x16
// matrices, solve membership of u*v^T for unrestricted v. The pivot
// coordinates of u*v^T determine all other entries. Each thread solves
// one 16-variable system and emits a basis for its kernel.
__global__ void wideLines(const unsigned* data,const unsigned* directions,unsigned* out,int n){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n)return;
    unsigned u=directions[id],basis[16]={},used=0;
    int d=data[0];
    const unsigned* keys=data+1;
    const unsigned* cells=keys+48;
    for(int j=0;j<256;j++){
        unsigned row=(u>>(j/16)&0x10001u)<<(j%16);
        for(int i=0;i<d;i++){
            int a=cells[j*48+i];
            if(!a)continue;
            int k=keys[i];
            unsigned x=((u>>(k/16))&0x10001u)<<(k%16);
            row=add3<16>(row,a==1?neg3<16>(x):x);
        }
        while(row){
            int k=__ffs(row|(row>>16))-1;
            bool one=row&(1u<<k);
            if(!(used&(1u<<k))){
                basis[k]=one?row:neg3<16>(row);
                used|=1u<<k;
                if(used==65535)return;
                break;
            }
            row=add3<16>(row,one?neg3<16>(basis[k]):basis[k]);
        }
    }
    for(int j=0;j<16;j++)if(!(used&(1u<<j))){
        unsigned w=1u<<j;
        for(int i=15;i>=0;i--)if(basis[i]){
            int z=__popc(basis[i]&w)+2*__popc(neg3<16>(basis[i])&w);
            int a=(3-z%3)%3;
            if(a)w|=1u<<(i+(a-1)*16);
        }
        out[id*16+j]=w;
    }
}
}
extern "C" EXPORT int core_pencil(const int* input,const int* points,unsigned* output,int n){
    if(!input||!points||!output||n<1||n>4096)return -1;
    struct PencilWs {
        Allocation<int> a,b;
        Allocation<unsigned> c;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,PencilWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    GPU(cudaGetDevice(&device));
    PencilWs& ws=workspaces[device];
    if(!ws.stream)GPU(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    GPU(ws.a.ensure((size_t)n*64));GPU(ws.b.ensure(3280));GPU(ws.c.ensure((size_t)n*104));
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    GPU(cudaMemcpyAsync(ws.a.data,input,(size_t)n*64*4,cudaMemcpyHostToDevice,stream));
    GPU(cudaMemcpyAsync(ws.b.data,points,3280*4,cudaMemcpyHostToDevice,stream));
    pencilLines<<<dim3(26,n),128,0,stream>>>(ws.a.data,ws.b.data,ws.c.data);
    GPU(cudaGetLastError());
    GPU(cudaMemcpyAsync(output,ws.c.data,(size_t)n*104*4,cudaMemcpyDeviceToHost,stream));
    GPU(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    return 0;
}
extern "C" EXPORT int core_wide(const unsigned* input,const unsigned* directions,unsigned* output,int n){
    if(!input||!directions||!output||n<1||n>4096||input[0]>48)return -1;
    struct WideWs {
        Allocation<unsigned> a,b,c;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,WideWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    GPU(cudaGetDevice(&device));
    WideWs& ws=workspaces[device];
    if(!ws.stream)GPU(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    constexpr int elems=49+256*48;
    GPU(ws.a.ensure(elems));GPU(ws.b.ensure(n));GPU(ws.c.ensure((size_t)n*16));
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    GPU(cudaMemcpyAsync(ws.a.data,input,elems*4,cudaMemcpyHostToDevice,stream));
    GPU(cudaMemcpyAsync(ws.b.data,directions,(size_t)n*4,cudaMemcpyHostToDevice,stream));
    GPU(cudaMemsetAsync(ws.c.data,0,(size_t)n*16*4,stream));
    wideLines<<<(n+127)/128,128,0,stream>>>(ws.a.data,ws.b.data,ws.c.data,n);
    GPU(cudaGetLastError());
    GPU(cudaMemcpyAsync(output,ws.c.data,(size_t)n*16*4,cudaMemcpyDeviceToHost,stream));
    GPU(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    return 0;
}
