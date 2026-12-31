#include "export.h"
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <cstring>

// One warp per output coordinate of a leg. The signed input sums to
// zero modulo two. Every move preserves this invariant.
namespace {
__device__ __forceinline__ int warpReduceAdd(int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, v);
#else
    #pragma unroll
    for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
#endif
}
struct ScaledDrain { cudaStream_t s; ~ScaledDrain() { if (s) cudaStreamSynchronize(s); } };
// A warp affects at most 256 equations. Base 512 makes the three
// failure counts lexicographic even when their differences have opposite signs.
template<bool Precision>
__device__ __forceinline__ int costT(int x,int mask,int twoQ) {
    int v=x&mask;
    if constexpr(Precision) return ((v&3)!=0)*262144+((v&7)!=0)*512+(v!=0);
    else return v ? 16+min(v,twoQ-v) : 0;
}

// In a deleted row the other legs can have an even common factor.
// A unit change is then legal. Equal pairs of binary outer products
// also admit simultaneous unit changes on both active legs.
__device__ __forceinline__ unsigned parity(const signed char* x,int j,int l) {
    return __ballot_sync(0xffffffffu,x[j+(l&15)]&1);
}

template<bool population>
__global__ void repair(signed char* __restrict__ batch,int* __restrict__ scores,int rank,int q,int sweeps,int offset,
                       const signed char* __restrict__ seeds,const int* __restrict__ plan,int cuts,unsigned seed,unsigned long long* __restrict__ merit) {
    __shared__ signed char f[64*48];
    __shared__ unsigned char e[4096];
    __shared__ int total;
    [[maybe_unused]] __shared__ int fail4,fail8;
    int n=rank*48,t=threadIdx.x,i=t>>5,l=t&31,twoQ=2*q,mask=twoQ-1;
    auto x=batch+blockIdx.x*n;
    // This inverse of the gather boundaries also handles partial groups.
    bool precision=population && blockIdx.x<cuts && (((6*blockIdx.x+5)/cuts)&1);
    if(!t){total=0;if constexpr(population){fail4=fail8=0;}}
    auto input=population?seeds+plan[blockIdx.x]*n:x;
    for(int j=t;j<n;j+=512) f[j]=input[j];
    if constexpr(population){
        if(blockIdx.x<cuts){
            __syncthreads();
            // Keep some children unchanged. Others perturb a small set of
            // even digits before recomputing the entire residual.
            if(!t){
                unsigned state=(seed^((blockIdx.x+1)*2654435769u))|1u;
                for(int k=blockIdx.x%8;k>0;k--){
                    state^=state<<13; state^=state>>17; state^=state<<5;
                    int j=state%n;
                    f[j]=((f[j]+((state>>16)&1?q:2)+q)&mask)-q;
                }
            }
        }
    }
    __syncthreads();
    // Vectorize initial residual across 8 a-entries per thread, hoisting bc = f[j+16+b]*f[j+32+c].
    {
        int half=t>>8,bc=t&255,b=bc>>4,c=bc&15,aBase=half<<3;
        int acc[8];
        #pragma unroll
        for(int k=0;k<8;k++){
            int a=aBase+k;
            acc[k]=((a&3)==(b>>2) && (b&3)==(c>>2) && (c&3)==(a>>2))?q:0;
        }
        for(int j=0;j<n;j+=48){
            int fbc=int(f[j+16+b])*int(f[j+32+c]);
            if(fbc){
                #pragma unroll
                for(int k=0;k<8;k++) acc[k]-=int(f[j+aBase+k])*fbc;
            }
        }
        #pragma unroll
        for(int k=0;k<8;k++) e[((aBase+k)<<8)|bc]=static_cast<unsigned char>(acc[k]&mask);
    }
    __syncthreads();
    const int lLo=l&15,lHi=l>>4;
    // Each coordinate has disjoint residual support. Compare the two
    // signed steps and the top bit of the current residue ring.
    for(int pass=0;pass<sweeps;pass++)
    for(int p=0;p<rank;p++)
    for(int ax=0;ax<3;ax++){
        int termIdx=(p+offset+blockIdx.x+pass)%rank;
        int term=48*termIdx,axis=(ax+pass+blockIdx.x)%3;
        int u=term+16*axis+i,v=term+16*((axis+1)%3),w=term+16*((axis+2)%3);
        // A paired step tests the combined residual change, so it can
        // cross a barrier where neither single step decreases the cost.
        bool pair=population && blockIdx.x<cuts && ax==(p+pass)%3;
        int gap=pair?1+int((seed+blockIdx.x*17u+p*13u+pass*7u)%(rank-1)):0;
        int shift=48*((termIdx+gap)%rank)-term;
        int step=2,high=q,sign=((blockIdx.x+p+pass)&1)?1:-1;
        if constexpr(population){
            if(blockIdx.x<cuts){
                unsigned v1=parity(f,v,l),w1=parity(f,w,l);
                if(pair){
                    unsigned v2=parity(f,v+shift,l),w2=parity(f,w+shift,l);
                    if((v1==v2 && w1==w2) || ((!v1 || !w1) && (!v2 || !w2))){
                        step=1;
                        high=q>>1;
                    }
                }else if(!v1 || !w1){
                    step=1;
                    // When the derivative is even, q*d vanishes. Shift
                    // the trial increment down to its highest useful digit.
                    int depth=(!v1)+(!w1);
                    if(!v1 && !__ballot_sync(0xffffffffu,f[v+lLo]&2))depth++;
                    if(!w1 && !__ballot_sync(0xffffffffu,f[w+lLo]&2))depth++;
                    high=max(1,q>>depth);
                }
            }
        }
        // j = l + 32*k has invariant j%16 == lLo and j/16 == lHi + 2*k, so fw is hoisted out of the loop,
        // h advances by a constant stride, and dj/rj are cached across vote -> update (zero reloads!).
        int hBase=axis==0?((i<<8)+l):(axis==1?((lLo<<8)+(i<<4)+lHi):((l<<4)+i));
        int hStep=axis==0?32:(axis==1?2:512);
        int fw1=int(f[w+lLo]);
        int fw2=pair?(sign*int(f[w+shift+lLo])):0;
        int a=0,b=0,c=0;
        int dj[8],rj[8];
        if(fw1 || fw2){
            if(precision){
                #pragma unroll
                for(int k=0;k<8;k++){
                    int idxV=lHi+2*k;
                    int d=fw1*int(f[v+idxV]);
                    if(pair)d+=fw2*int(f[v+shift+idxV]);
                    dj[k]=d;
                    if(d){
                        int r=int(e[hBase+k*hStep]);
                        rj[k]=r;
                        int z=costT<true>(r,mask,twoQ);
                        a+=z-costT<true>(r-step*d,mask,twoQ);
                        b+=z-costT<true>(r+step*d,mask,twoQ);
                        c+=z-costT<true>(r-high*d,mask,twoQ);
                    }
                }
            }else{
                #pragma unroll
                for(int k=0;k<8;k++){
                    int idxV=lHi+2*k;
                    int d=fw1*int(f[v+idxV]);
                    if(pair)d+=fw2*int(f[v+shift+idxV]);
                    dj[k]=d;
                    if(d){
                        int r=int(e[hBase+k*hStep]);
                        rj[k]=r;
                        int z=costT<false>(r,mask,twoQ);
                        a+=z-costT<false>(r-step*d,mask,twoQ);
                        b+=z-costT<false>(r+step*d,mask,twoQ);
                        c+=z-costT<false>(r-high*d,mask,twoQ);
                    }
                }
            }
        }
        a=warpReduceAdd(a);
        b=warpReduceAdd(b);
        c=warpReduceAdd(c);
        int delta=max(max(a,b),c)<=0?0:(c>max(a,b)?high:(a>b?step:-step));
        if(delta){
            if(!l)f[u]=((f[u]+delta+q)&mask)-q;
            if(pair && !l)f[u+shift]=((f[u+shift]+sign*delta+q)&mask)-q;
            if(fw1 || fw2){
                #pragma unroll
                for(int k=0;k<8;k++){
                    int d=dj[k];
                    if(d)e[hBase+k*hStep]=static_cast<unsigned char>((rj[k]-delta*d)&mask);
                }
            }
        }
        __syncthreads();
    }
    int bad=0;
    [[maybe_unused]] int lo=0,mid=0;
    for(int h=t;h<4096;h+=512){
        int v=e[h];
        bad+=v!=0;
        if constexpr(population){lo+=(v&3)!=0;mid+=(v&7)!=0;}
    }
    if constexpr(population){
        lo=warpReduceAdd(lo);
        mid=warpReduceAdd(mid);
        if(!l){
            if(lo)atomicAdd(&fail4,lo);
            if(mid)atomicAdd(&fail8,mid);
        }
        if(t<3*rank){
            int any=0;
            #pragma unroll
            for(int j=0;j<16;j++)any|=f[t*16+j];
            if(!any)bad+=8192;
        }
    }
    bad=warpReduceAdd(bad);
    if(!l && bad)atomicAdd(&total,bad);
    for(int j=t;j<n;j+=512)x[j]=f[j];
    __syncthreads();
    if(!t){
        int errors=total&8191;
        scores[blockIdx.x]=errors && total!=errors?4097:errors;
        // Thirteen bits per count accommodate all 4096 equations.
        if constexpr(population)merit[blockIdx.x]=(static_cast<unsigned long long>(fail4)<<26)
            |(static_cast<unsigned long long>(fail8)<<13)|errors;
    }
}
}

#define CHECK(x) do{auto rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
extern "C" EXPORT int scaled_repair(signed char* data,int* result,int r,int count,int q,int sweeps,int seed,float* ms){
    if(!data||!result||!ms||r<1||r>64||count<1||count>4096||(q!=2&&q!=4&&q!=8)||sweeps<0||sweeps>16||seed<0)
        return int(cudaErrorInvalidValue);
    struct RepairWs {
        signed char* buffer=nullptr;
        int *scores=nullptr,*hScores=nullptr;
        cudaStream_t stream=nullptr;
        cudaEvent_t start=nullptr,end=nullptr;
    };
    static std::mutex gate;
    static std::map<int,RepairWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK(cudaGetDevice(&device));
    RepairWs& ws=workspaces[device];
    if(!ws.stream)CHECK(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.buffer)CHECK(cudaMalloc(&ws.buffer,4096*64*48));
    if(!ws.scores)CHECK(cudaMalloc(&ws.scores,4096*sizeof(int)));
    if(!ws.hScores)CHECK(cudaMallocHost(&ws.hScores,4096*sizeof(int)));
    if(!ws.start)CHECK(cudaEventCreate(&ws.start));
    if(!ws.end)CHECK(cudaEventCreate(&ws.end));
    ScaledDrain drain{ws.stream};
    size_t bytes=size_t(count)*r*48;
    CHECK(cudaMemcpyAsync(ws.buffer,data,bytes,cudaMemcpyHostToDevice,ws.stream));
    CHECK(cudaEventRecord(ws.start,ws.stream));
    repair<false><<<count,512,0,ws.stream>>>(ws.buffer,ws.scores,r,q,sweeps,seed%r,nullptr,nullptr,0,0,nullptr);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(ws.end,ws.stream));
    CHECK(cudaMemcpyAsync(data,ws.buffer,bytes,cudaMemcpyDeviceToHost,ws.stream));
    CHECK(cudaMemcpyAsync(ws.hScores,ws.scores,count*sizeof(int),cudaMemcpyDeviceToHost,ws.stream));
    CHECK(cudaStreamSynchronize(ws.stream));
    drain.s=nullptr;
    CHECK(cudaEventElapsedTime(ms,ws.start,ws.end));
    std::memcpy(result,ws.hScores,count*sizeof(int));
    return 0;
}


// Six deletion strata alternate objectives. Two ordinary winners and
// one survivor at each achieved depth are joined by a reserved
// coupled-template winner. The public
// score remains the exact failure count. A zero triggers full readback.
namespace {
constexpr int winnerCount=12;
struct Winner { int index,score; signed char x[64*48]; };

__global__ void gather(const signed char* __restrict__ batch,const int* __restrict__ scores,
                       const unsigned long long* __restrict__ merit,Winner* __restrict__ out,
                       const int* __restrict__ plan,int coupled,int n,int cuts,int count){
    int i=blockIdx.x,t=threadIdx.x;
    int from=i<6?i*cuts/6:cuts+(i-6)*(count-cuts)/2;
    int to=i<6?(i+1)*cuts/6:cuts+(i-5)*(count-cuts)/2;
    if(i>=8){from=0;to=cuts;}
    __shared__ unsigned long long warpMin[4];
    unsigned long long key=~0ull;
    for(int j=from+t;j<to;j+=128){
        int sc=scores[j];
        if(sc==4097)continue;
        unsigned long long quality=merit[j];
        if(i==11){
            if(plan[j]!=coupled)continue;
            quality=sc;
        }else if(i>=8){
            int depth=(quality>>26)?2:(quality>>13)?4:quality?8:16;
            if(depth!=(2<<(i-8)))continue;
        }else if(i>=6 || !(i&1))quality=sc;
        key=min(key,(quality<<12)|static_cast<unsigned>(j));
    }
    #pragma unroll
    for(int s=16;s;s/=2) key=min(key,__shfl_xor_sync(0xffffffffu,key,s));
    if(!(t&31)) warpMin[t>>5]=key;
    __syncthreads();
    unsigned long long best=min(min(warpMin[0],warpMin[1]),min(warpMin[2],warpMin[3]));
    if(best==~0ull){
        if(!t)out[i].score=4097;
        return;
    }
    int index=int(best&4095);
    if(!t){out[i].index=index;out[i].score=scores[index];}
    for(int j=t;j<n;j+=128)out[i].x[j]=batch[index*n+j];
}
}

extern "C" EXPORT int scaled_population_coupled(signed char* data,int* plan,int* result,
    int rank,int count,int templates,int cuts,int q,int sweeps,int seed,float* ms,int coupled){
    if(coupled < -1 || coupled>=templates || !data||!plan||!result||!ms||rank<2||rank>64||count<1||count>4096||templates<1||templates>count||
       cuts<0||cuts>count||(q!=2&&q!=4&&q!=8)||sweeps<0||sweeps>16||seed<0)return int(cudaErrorInvalidValue);
    for(int i=0;i<count;i++)if(plan[i]<0||plan[i]>=templates)return int(cudaErrorInvalidValue);
    struct PopWs {
        signed char *buffer=nullptr,*input=nullptr;
        int *scores=nullptr,*indices=nullptr;
        unsigned long long* merit=nullptr;
        Winner *selected=nullptr,*host=nullptr;
        cudaEvent_t start=nullptr,end=nullptr;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,PopWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK(cudaGetDevice(&device));
    PopWs& ws=workspaces[device];
    if(!ws.stream)CHECK(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.buffer)CHECK(cudaMalloc(&ws.buffer,4096*64*48));
    if(!ws.input)CHECK(cudaMalloc(&ws.input,4096*64*48));
    if(!ws.indices)CHECK(cudaMalloc(&ws.indices,4096*sizeof(int)));
    if(!ws.scores)CHECK(cudaMalloc(&ws.scores,4096*sizeof(int)));
    if(!ws.merit)CHECK(cudaMalloc(&ws.merit,4096*sizeof(unsigned long long)));
    if(!ws.selected)CHECK(cudaMalloc(&ws.selected,winnerCount*sizeof(Winner)));
    if(!ws.host)CHECK(cudaMallocHost(&ws.host,winnerCount*sizeof(Winner)));
    if(!ws.start)CHECK(cudaEventCreate(&ws.start));
    if(!ws.end)CHECK(cudaEventCreate(&ws.end));
    ScaledDrain drain{ws.stream};
    int n=rank*48;
    CHECK(cudaMemcpyAsync(ws.input,data,templates*n,cudaMemcpyHostToDevice,ws.stream));
    CHECK(cudaMemcpyAsync(ws.indices,plan,count*sizeof(int),cudaMemcpyHostToDevice,ws.stream));
    CHECK(cudaEventRecord(ws.start,ws.stream));
    repair<true><<<count,512,0,ws.stream>>>(ws.buffer,ws.scores,rank,q,sweeps,seed%rank,ws.input,ws.indices,cuts,seed,ws.merit);
    CHECK(cudaGetLastError());
    gather<<<winnerCount,128,0,ws.stream>>>(ws.buffer,ws.scores,ws.merit,ws.selected,ws.indices,coupled,n,cuts,count);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(ws.end,ws.stream));
    CHECK(cudaMemcpyAsync(ws.host,ws.selected,winnerCount*sizeof(Winner),cudaMemcpyDeviceToHost,ws.stream));
    CHECK(cudaStreamSynchronize(ws.stream));
    drain.s=nullptr;
    CHECK(cudaEventElapsedTime(ms,ws.start,ws.end));
    for(int j=0;j<count;j++)result[j]=4097;
    for(int i=0;i<winnerCount;i++){
        if(ws.host[i].score==4097)continue;
        if(!ws.host[i].score){
            CHECK(cudaMemcpy(data,ws.buffer,count*n,cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(result,ws.scores,count*sizeof(int),cudaMemcpyDeviceToHost));
            return 0;
        }
        result[ws.host[i].index]=ws.host[i].score;
        std::memcpy(data+ws.host[i].index*n,ws.host[i].x,n);
    }
    return 0;
}

extern "C" EXPORT int scaled_population(signed char* data,int* plan,int* result,
    int rank,int count,int templates,int cuts,int q,int sweeps,int seed,float* ms){
    return scaled_population_coupled(data,plan,result,rank,count,templates,cuts,q,sweeps,seed,ms,-1);
}
