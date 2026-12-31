#include "export.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>

namespace {
#include "core_exclusions.cuh"
// Persistent grow-only buffer for static workspaces (intentionally omits cudaFree
// in destructor to avoid CUDA calls under Windows DLL_PROCESS_DETACH).
template<class T> struct Allocation {
    T* data=nullptr;
    size_t cap=0;
    cudaError_t ensure(size_t n){
        if(n<=cap && data)return cudaSuccess;
        if(data){cudaFree(data);data=nullptr;cap=0;}
        cudaError_t rc=cudaMalloc(&data,n*sizeof(T));
        if(rc==cudaSuccess)cap=n;
        return rc;
    }
};
struct CoreDrain {
    cudaStream_t s;
    ~CoreDrain(){ if(s) cudaStreamSynchronize(s); }
};

template<class T> __device__ T sum8(T x){
    for(int d=4;d;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d,8);
    return x;
}

// Generate one length-eight vector per thread. Each lane has a distinct
// counter, so generation does not depend on block scheduling.
__device__ unsigned randomBits(unsigned& state){
    unsigned v=(state+=0x9e3779b9u);
    v=(v^(v>>16))*0x7feb352du;
    v=(v^(v>>15))*0x846ca68bu;
    return v^(v>>16);
}

__global__ void seedCore(float* out,const float* parents,int p,int count,unsigned seed,
                         int rotation,int warm,int guided){
    int legs=p?45:21;
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=count*legs)return;
    int lane=index/legs,leg=index%legs;
    unsigned state=seed^((unsigned)index*0x85ebca6bu);
    out+=8*index;
    if(!p){
        for(int i=0;i<8;i++)out[i]=float(randomBits(state)>>8)*(1.f/8388608.f)-1.f;
        return;
    }
    // Negative rotations encode a coordinated restart with 0..3 fixed terms.
    if(rotation<0){
        int fixedTerms=-1-rotation;
        int slot=(lane/4)%7;
        int base=384+360*slot+8*leg;
        bool any=false;
        for(int i=0;i<8;i++){
            unsigned bits=randomBits(state);
            int noise=lane%4==1?(lane<28?0:2+lane%9):lane%4==2?24:57;
            bool replace=leg/3>=fixedTerms && (lane%4==0 || bits%100<noise);
            int value=replace?int(randomBits(state)%p):int(parents[base+i]);
            out[i]=value;
            any|=value!=0;
        }
        if(!any)out[randomBits(state)%8]=1;
        return;
    }
    int skip=(lane+rotation)%16;
    int pos=8*leg+(leg/3>=skip?24:0);
    if(warm && lane%4==1){
        pos=384+8*leg;
        if(guided && lane%8==1)pos+=360*(1+(lane/8)%6);
    }
    bool any=false;
    for(int i=0;i<8;i++){
        unsigned bits=randomBits(state);
        bool fresh=lane%4==3 || ((rotation>=16 || lane>=16) && bits%100<2+lane%9);
        int value=fresh?int(randomBits(state)%p):int(parents[pos+i]);
        any|=value!=0;
        out[i]=value;
    }
    if(!any)out[randomBits(state)%8]=1;
}

// One block per decomposition. The slice chart has seven free products.
// Its other eight products determine the diagonal analytically. A modular
// batch uses all 512 entries, with a histogram of votes for each coefficient.
template<int P,bool Masked=false,bool Guard=false> __global__ void solve(const float* target,float* starts,float* scores,int count,int sweeps,int frozen=0,const signed char* locks=nullptr){
    constexpr int k=P?15:7;
    __shared__ float residual[512], f[k*24], cost[64];
    [[maybe_unused]] __shared__ int keep[8];
    [[maybe_unused]] __shared__ unsigned long long hist[8];
    int tid=threadIdx.x,i=tid/8,j=tid%8;
    float* lane=starts+blockIdx.x*k*24;
    for(int a=tid;a<k*24;a+=64)f[a]=lane[a];
    __syncthreads();
    for(int z=0;z<8;z++){
        int cell=z*64+tid;
        float value=target[cell];
        for(int t=0;t<k*24;t+=24)value-=f[t+z]*f[t+8+i]*f[t+16+j];
        residual[cell]=value;
    }
    __syncthreads();
    for(int pass=0;pass<sweeps;pass++)for(int term=Masked?0:frozen;term<k;term++){
        float* g=f+24*((pass&1)?k-1-term+(Masked?0:frozen):term);
        for(int z=0;z<8;z++)residual[z*64+tid]+=g[z]*g[8+i]*g[16+j];
        __syncthreads();
        for(int h=0;h<3;h++){
            int leg=(h+blockIdx.x)%3;
            if constexpr(Masked)if(leg!=0 && g<f+24*frozen)continue;
            float* v=g+8*leg;
            [[maybe_unused]] float dot=0,norm=0;
            [[maybe_unused]] unsigned long long votes=0;
            for(int l=0;l<8;l++){
                int x=leg==0?i:leg==1?l:j;
                int y=leg==0?j:leg==1?i:l;
                int z=leg==0?l:leg==1?j:i;
                float w=g[((leg+1)%3)*8+j]*g[((leg+2)%3)*8+l];
                float r=residual[x*64+y*8+z];
                if constexpr(P==0){
                    if(y!=z){ dot+=r*w; norm+=w*w; }
                }else{
                    int a=(int)w%P;
                    if(a){
                        int inv=P==3?a:(a==2?3:a==3?2:a);
                        int pick=(((int)r%P+P)*inv)%P;
                        // During initial sweeps emphasize the defining two slices.
                        int weight=1;
                        if constexpr(Masked)if(leg!=0 && pass<sweeps/3 && x<2 && (blockIdx.x&1))weight=5;
                        votes+=(unsigned long long)weight<<(8*pick);
                    }
                }
            }
            if constexpr(P==0){
                dot=sum8(dot);norm=sum8(norm);
                if(!j && norm>1.e-10f)v[i]=dot/(norm+1.e-8f);
            }else{
                votes=sum8(votes);
                if(!j){
                    int pick=(int)v[i],best=(votes>>(8*pick))&255;
                    int shift=(pass+blockIdx.x+term+i)%P;
                    for(int a=0;a<P;a++){
                        int b=(a+shift)%P,score=(votes>>(8*b))&255;
                        if(score>best || (a==0 && score==best && (pass&3)==1)){
                            pick=b; best=score;
                        }
                    }
                    if constexpr(Masked){
                        int fixed=locks[v-f+i];
                        if(fixed>=0)pick=fixed;
                    }
                    keep[i]=pick;
                    if constexpr(Guard) hist[i]=votes;
                }
                __syncthreads();
                if(!tid){
                    int any=0;
                    for(int a=0;a<8;a++)any|=keep[a];
                    if(!any){
                        int start=(pass+term+blockIdx.x)%8;
                        if constexpr(Masked){
                            for(int j=0;j<8;j++){
                                int k=(start+j)%8;
                                if(locks[v-f+k]<0){keep[k]=1;break;}
                            }
                        }else keep[start]=1;
                    }
                    if constexpr(Guard){
                        int code=0;
                        for(int i=7;i>=0;i--)code=3*code+keep[i];
                        unsigned moves=coreMoves[6561*leg+code];
                        if(moves>>16){
                            int fallback=moves>>16;
                            for(int i=0;i<8;i++,fallback/=3)keep[i]=fallback%3;
                        }else if(moves){
                            int best=-1000,pos=0,choice=0;
                            while(moves){
                                int index=__ffs(moves)-1, i=index>>1, c=index&1;
                                moves&=moves-1;
                                c+=c>=keep[i];
                                int gain=int((hist[i]>>(8*c))&255)-int((hist[i]>>(8*keep[i]))&255);
                                if(gain>best){best=gain;pos=i;choice=c;}
                            }
                            keep[pos]=choice;
                        }
                    }
                    for(int a=0;a<8;a++)v[a]=keep[a];
                }
            }
            __syncthreads();
        }
        for(int z=0;z<8;z++)residual[z*64+tid]-=g[z]*g[8+i]*g[16+j];
        __syncthreads();
    }
    float loss=0;
    for(int z=0;z<8;z++){
        float e=residual[z*64+tid];
        if constexpr(P==0){if(i!=j)loss+=e*e;}
        else loss+=(int)e%P!=0;
    }
    cost[tid]=loss;
    for(int a=tid;a<k*24;a+=64)lane[a]=f[a];
    __syncthreads();
    if(!tid){
        float total=0;
        for(int a=0;a<64;a++)total+=cost[a];
        scores[blockIdx.x]=total;
    }
}
}

#define GPU(x) do{auto e=(x);if(e!=cudaSuccess)return (int)e;}while(0)
extern "C" EXPORT int core_fit_seeded(float* starts,const float* target,float* scores,int p,int count,
        int sweeps,float* ms,const float* parents,unsigned seed,int rotation,int warm,int guided){
    if(!starts||!target||!scores||!ms||(p!=0&&p!=3&&p!=5)||count<1||count>8192||sweeps<1||sweeps>128)return -1;
    int bytes=count*24*(p?15:7)*sizeof(float);
    if(seed && p && !parents)return -2;
    if(rotation < -4)return -3;
    int frozen=rotation<0?-rotation-1:0;
    struct FitWs {
        Allocation<float> x,y,z,packed;
        cudaStream_t stream=nullptr;
        cudaEvent_t begin=nullptr,end=nullptr;
    };
    static std::mutex gate;
    static std::map<int,FitWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    GPU(cudaGetDevice(&device));
    FitWs& ws=workspaces[device];
    if(!ws.stream)GPU(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.begin)GPU(cudaEventCreate(&ws.begin));
    if(!ws.end)GPU(cudaEventCreate(&ws.end));
    GPU(ws.x.ensure(size_t(count)*24*(p?15:7)));GPU(ws.y.ensure(512));GPU(ws.z.ensure(count));
    if(seed && p)GPU(ws.packed.ensure(2904));
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    GPU(cudaEventRecord(ws.begin,stream));
    if(seed){
        if(p)GPU(cudaMemcpyAsync(ws.packed.data,parents,2904*sizeof(float),cudaMemcpyHostToDevice,stream));
        seedCore<<<(count*(p?45:21)+127)/128,128,0,stream>>>(ws.x.data,ws.packed.data,p,count,seed,rotation,warm,guided&1);
        GPU(cudaGetLastError());
    }else GPU(cudaMemcpyAsync(ws.x.data,starts,bytes,cudaMemcpyHostToDevice,stream));
    GPU(cudaMemcpyAsync(ws.y.data,target,512*sizeof(float),cudaMemcpyHostToDevice,stream));
    if(!p)solve<0><<<count,64,0,stream>>>(ws.y.data,ws.x.data,ws.z.data,count,sweeps);
    if(p==3&&(guided&2))solve<3,false,true><<<count,64,0,stream>>>(ws.y.data,ws.x.data,ws.z.data,count,sweeps,frozen);
    else if(p==3)solve<3><<<count,64,0,stream>>>(ws.y.data,ws.x.data,ws.z.data,count,sweeps,frozen);
    if(p==5)solve<5><<<count,64,0,stream>>>(ws.y.data,ws.x.data,ws.z.data,count,sweeps,frozen);
    GPU(cudaGetLastError());
    GPU(cudaMemcpyAsync(starts,ws.x.data,bytes,cudaMemcpyDeviceToHost,stream));
    GPU(cudaMemcpyAsync(scores,ws.z.data,count*sizeof(float),cudaMemcpyDeviceToHost,stream));
    GPU(cudaEventRecord(ws.end,stream));GPU(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    GPU(cudaEventElapsedTime(ms,ws.begin,ws.end));
    return 0;
}

// Values -1,0,1,2 mean free or fixed in the transformed pencil coordinates.
__global__ void seedDeficient(float* out,const signed char* locks,const float* parent,
                              unsigned seed,int count,int guided){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*45)return;
    int leg=8*(i%45),lane=i/45;
    unsigned state=seed^(i*0x85ebca6bu);
    int first=-1,any=0;
    for(int j=0;j<8;j++){
        int x=locks[leg+j];
        if(x<0){
            if(first<0)first=j;
            unsigned r=randomBits(state);
            bool inherit=parent && (lane==0 || (lane<guided && r%100>=2+lane%31));
            x=inherit?(int)parent[leg+j]:int(randomBits(state)%3);
        }
        out[i*8+j]=(float)x;any|=x;
    }
    if(!any && first>=0)out[i*8+first]=1;
}

extern "C" EXPORT int core_deficient_v2(float* starts,const float* target,float* scores,
        int count,int sweeps,const signed char* locks,const float* parent,unsigned seed,int guided,int visible){
    if(visible<0||visible>9||guided<0||guided>count||!starts||!target||!scores||!locks||count<1||count>8192||sweeps<1||sweeps>128)return -1;
    struct DefWs {
        Allocation<float> x,y,z,prior;
        Allocation<signed char> mask;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,DefWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    GPU(cudaGetDevice(&device));
    DefWs& ws=workspaces[device];
    if(!ws.stream)GPU(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    size_t bytes=(size_t)count*360*sizeof(float);
    GPU(ws.x.ensure((size_t)count*360));GPU(ws.y.ensure(512));
    GPU(ws.z.ensure(count));GPU(ws.mask.ensure(360));
    if(parent)GPU(ws.prior.ensure(360));
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    GPU(cudaMemcpyAsync(ws.mask.data,locks,360,cudaMemcpyHostToDevice,stream));
    GPU(cudaMemcpyAsync(ws.y.data,target,512*sizeof(float),cudaMemcpyHostToDevice,stream));
    if(parent)GPU(cudaMemcpyAsync(ws.prior.data,parent,360*sizeof(float),cudaMemcpyHostToDevice,stream));
    seedDeficient<<<(count*45+127)/128,128,0,stream>>>(ws.x.data,ws.mask.data,parent?ws.prior.data:nullptr,seed,count,guided);
    GPU(cudaGetLastError());
    solve<3,true><<<count,64,0,stream>>>(ws.y.data,ws.x.data,ws.z.data,count,sweeps,visible,ws.mask.data);
    GPU(cudaGetLastError());
    GPU(cudaMemcpyAsync(scores,ws.z.data,count*sizeof(float),cudaMemcpyDeviceToHost,stream));
    GPU(cudaStreamSynchronize(stream));
    // Keep every exact hit plus the best three per arm. The other host
    // rows are intentionally unwritten and flagged with an impossible loss.
    if(count<=32){
        GPU(cudaMemcpyAsync(starts,ws.x.data,bytes,cudaMemcpyDeviceToHost,stream));
        GPU(cudaStreamSynchronize(stream));
    }else{
        for(int side=0;side<2;side++){
            int begin=side?guided:0,end=side?count:guided;
            int best[3]={-1,-1,-1};
            for(int i=begin;i<end;i++){
                int pos=i;
                for(int j=0;j<3 && pos!=-1;j++){
                    if(best[j]<0 || scores[pos]<scores[best[j]]){
                        int old=best[j];best[j]=pos;pos=old;
                    }
                }
            }
            for(int i=begin;i<end;i++){
                if(scores[i]==0 || i==best[0] || i==best[1] || i==best[2]){
                    GPU(cudaMemcpyAsync(starts+i*360,ws.x.data+i*360,360*sizeof(float),cudaMemcpyDeviceToHost,stream));
                }else scores[i]=513;
            }
        }
        GPU(cudaStreamSynchronize(stream));
    }
    drain.s=nullptr;
    return 0;
}

// One thread per projective left factor. If R is the RREF of a matrix
// space, membership of v*w^T requires X[j]=sum_i X[pivot_i]*R[i,j].
// For fixed v these homogeneous equations have only eight unknowns.
// A basis for each nullspace suffices to span all its rank-one matrices.
namespace {
template<int P> __global__ void spaceLines(const int* __restrict__ input,int* __restrict__ output,int directions,int capacity){
    __shared__ int r[1041],freeCols[64];
    int chart=blockIdx.y;
    for(int i=threadIdx.x;i<1041;i+=blockDim.x)r[i]=input[1041*chart+i];
    __syncthreads();
    int d=r[1040];
    if(!threadIdx.x){
        int n=0;
        for(int j=0;j<64;j++){
            bool pivot=false;
            for(int i=0;i<d;i++)pivot|=r[65*i+64]==j;
            if(!pivot)freeCols[n++]=j;
        }
    }
    __syncthreads();
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=directions)return;
    output+=chart*(1+2*capacity);
    int code=id,limit=1;
    while(code>=limit){code-=limit;limit*=P;}
    code+=limit;
    // Pack v[8] and each row of g[8][8] into 32-bit integers (4 bits/entry) -> 0 B stack frame!
    unsigned vPack=0;
    for(int i=0,t=code;i<8;i++,t/=P)vPack|=(unsigned)(t%P)<<(4*i);
    unsigned g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0;
    auto getG=[&](int i)->unsigned{return i==0?g0:i==1?g1:i==2?g2:i==3?g3:i==4?g4:i==5?g5:i==6?g6:g7;};
    auto setG=[&](int i,unsigned val){if(i==0)g0=val;else if(i==1)g1=val;else if(i==2)g2=val;else if(i==3)g3=val;else if(i==4)g4=val;else if(i==5)g5=val;else if(i==6)g6=val;else g7=val;};
    unsigned mask=0;
    for(int h=0;h<64-d;h++){
        int j=freeCols[h];
        int r0=0,r1=0,r2=0,r3=0,r4=0,r5=0,r6=0,r7=0;
        auto addR=[&](int idx,int delta){
            if(idx==0)r0+=delta;else if(idx==1)r1+=delta;else if(idx==2)r2+=delta;else if(idx==3)r3+=delta;
            else if(idx==4)r4+=delta;else if(idx==5)r5+=delta;else if(idx==6)r6+=delta;else r7+=delta;
        };
        addR(j&7,int((vPack>>(4*(j>>3)))&7u));
        for(int i=0;i<d;i++){
            int b=r[65*i+64];
            addR(b&7,-int((vPack>>(4*(b>>3)))&7u)*r[65*i+j]);
        }
        auto getR=[&](int i)->int{return i==0?r0:i==1?r1:i==2?r2:i==3?r3:i==4?r4:i==5?r5:i==6?r6:r7;};
        #pragma unroll
        for(int i=0;i<8;i++){
            int a=(getR(i)%P+P)%P;
            if(!a)continue;
            if(mask&(1u<<i)){
                unsigned gi=getG(i);
                if(i<1)r1-=a*int((gi>>4)&7u);  if(i<2)r2-=a*int((gi>>8)&7u);  if(i<3)r3-=a*int((gi>>12)&7u);
                if(i<4)r4-=a*int((gi>>16)&7u); if(i<5)r5-=a*int((gi>>20)&7u); if(i<6)r6-=a*int((gi>>24)&7u);
                if(i<7)r7-=a*int((gi>>28)&7u);
            }else{
                int inv=P==3?a:(a==2?3:a==3?2:a);
                unsigned packed=0;
                if(i<1)packed|=(unsigned)(((r1%P+P)*inv)%P)<<4;
                if(i<2)packed|=(unsigned)(((r2%P+P)*inv)%P)<<8;
                if(i<3)packed|=(unsigned)(((r3%P+P)*inv)%P)<<12;
                if(i<4)packed|=(unsigned)(((r4%P+P)*inv)%P)<<16;
                if(i<5)packed|=(unsigned)(((r5%P+P)*inv)%P)<<20;
                if(i<6)packed|=(unsigned)(((r6%P+P)*inv)%P)<<24;
                if(i<7)packed|=(unsigned)(((r7%P+P)*inv)%P)<<28;
                setG(i,packed);
                mask|=1u<<i;
                if(mask==255)return;
                break;
            }
        }
    }
    for(int j=0;j<8;j++)if(!(mask&(1u<<j))){
        int value=0;
        unsigned wPack=0;
        #pragma unroll
        for(int i=7;i>=0;i--){
            int z=(i==j);
            if(mask&(1u<<i)){
                unsigned gi=getG(i);
                for(int k=i+1;k<8;k++)z-=int((gi>>(4*k))&7u)*int((wPack>>(4*k))&7u);
            }
            int wi=(z%P+P)%P;
            wPack|=(unsigned)wi<<(4*i);
            value=P*value+wi;
        }
        int at=atomicAdd(output,1);
        if(at<capacity){output[1+2*at]=code;output[2+2*at]=value;}
    }
}
}
extern "C" EXPORT int core_space_lines(const int* input,int* output,int p,int count,int capacity){
    if(!input||!output||(p!=3&&p!=5)||count<1||count>128||capacity<16||capacity>8192)return -1;
    int n=p==3?3280:97656;
    int bytes=count*(1+2*capacity)*sizeof(int);
    struct SpaceWs {
        Allocation<int> a,b;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,SpaceWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    GPU(cudaGetDevice(&device));
    SpaceWs& ws=workspaces[device];
    if(!ws.stream)GPU(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    GPU(ws.a.ensure(count*1041));GPU(ws.b.ensure(count*(1+2*capacity)));
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    GPU(cudaMemcpyAsync(ws.a.data,input,count*1041*sizeof(int),cudaMemcpyHostToDevice,stream));
    GPU(cudaMemsetAsync(ws.b.data,0,bytes,stream));
    dim3 blocks((n+127)/128,count);
    if(p==3)spaceLines<3><<<blocks,128,0,stream>>>(ws.a.data,ws.b.data,n,capacity);
    else spaceLines<5><<<blocks,128,0,stream>>>(ws.a.data,ws.b.data,n,capacity);
    GPU(cudaGetLastError());
    GPU(cudaMemcpyAsync(output,ws.b.data,bytes,cudaMemcpyDeviceToHost,stream));
    GPU(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    return 0;
}

#include "core_structural.cuh"
#include "core_contracts.cuh"
#include "core_debt.cuh"
#include "core_coupled.cuh"
#include "core_sections.cuh"
