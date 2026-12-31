#include "export.h"
#include <cuda_runtime.h>
#include <stdint.h>

namespace couple {
using Word = unsigned;
static constexpr unsigned ALL=0xffffffffu;
__device__ __forceinline__ Word neg(Word x){return __funnelshift_l(x,x,16);}
__device__ __forceinline__ Word add(Word x, Word y){
    Word both=x&y;
    return (x&~(y|neg(y)))|(y&~(x|neg(x)))|neg(both);
}
__device__ __forceinline__ Word times(Word x, Word y, int i){
    return (x&-((y>>i)&1u))|(neg(x)&-((y>>(16+i))&1u));
}
// Each lane holds eight consecutive planes. The upper half warp handles columns 8 to 15.
struct Plane {
    Word v[8];
    __device__ __forceinline__ void update(Word a,Word b,Word c,int lane){
        Word row=times(c,a,lane&15);
        Word nRow=neg(row);
        int off=(lane>>4)*8;
        unsigned bAny=(b|(b>>16))&0xffffu;
        unsigned bFold=(bAny|(bAny>>8))&0xffu;
        unsigned bPos=(b>>off)&0xffu, bNeg=(b>>(16+off))&0xffu;
        #pragma unroll
        for(int j=0;j<8;j++){
            // Warp-uniform skip when neither lane half has a nonzero entry in b at j or j+8.
            if(bFold&(1u<<j)){
                Word term=(row&-((bPos>>j)&1u))|(nRow&-((bNeg>>j)&1u));
                v[j]=add(v[j],term);
            }
        }
    }
    __device__ __forceinline__ Word vote(Word a,Word b,Word c,int lane,int size,int rule,int tie,int* fee=nullptr,Word forbidden=0,bool exclude=false,int* price=nullptr){
        int pos=0,negatives=0,off=(lane>>4)*8;
        Word nc=neg(c);
        unsigned bAny=(b|(b>>16))&0xffffu;
        unsigned bFold=(bAny|(bAny>>8))&0xffu;
        unsigned bPos=(b>>off)&0xffu, bNeg=(b>>(16+off))&0xffu;
        #pragma unroll
        for(int j=0;j<8;j++){
            if(bFold&(1u<<j)){
                Word pm=-((bPos>>j)&1u), nm=-((bNeg>>j)&1u);
                Word y=(c&pm)|(nc&nm);
                Word ny=(nc&pm)|(c&nm);
                pos+=__popc(y&v[j]);negatives+=__popc(ny&v[j]);
            }
        }
        pos+=__shfl_xor_sync(ALL,pos,16);
        negatives+=__shfl_xor_sync(ALL,negatives,16);
        int zero=__popc(b)*__popc(c)-pos-negatives;
        int i=lane&15;
        int previous=((a>>i)&1u)|(((a>>(16+i))&1u)<<1);
        int best=max(zero,max(pos,negatives));
        int old=previous==0?zero:previous==1?pos:negatives;
        int nonzero=pos>negatives?1:negatives>pos?2:1+((i+tie)&1);
        int pick=best==old?previous:zero==best?0:nonzero;
        if(i>=size)pick=0;
        unsigned raw=__ballot_sync(ALL,pick==(1+(lane>>4)));
        if(fee){
            int rise=zero-max(pos,negatives);
            int lo=__reduce_min_sync(ALL,i<8?rise:1000);
            int hi=__reduce_min_sync(ALL,i>=8?rise:1000);
            *fee=max(0,lo)+max(0,hi);
        }
        bool left=rule&&!(raw&0x00ff00ffu);
        bool right=rule&&!(raw&0xff00ff00u);
        if(!raw||left||right){
            int priority=(max(pos,negatives)-zero+256)*16+((i+tie)&15);
            int idx=__reduce_max_sync(ALL,i<size?priority:-1);
            if(rule){
                int lo=__reduce_max_sync(ALL,i<8?priority:-1);
                int hi=__reduce_max_sync(ALL,i>=8?priority:-1);
                if((left&&priority==lo)||(right&&priority==hi))pick=nonzero;
            }else if(priority==idx)pick=nonzero;
            raw=__ballot_sync(ALL,pick==(1+(lane>>4)));
        }
        if(price){
            *price=0;
            if(forbidden&&(raw==forbidden||raw==neg(forbidden))){
                unsigned bit=0x10001u<<i;
                bool canDrop=(raw&~bit)!=0;
                int current=(raw>>i)&1u?1:((raw>>(16+i))&1u)?2:0;
                int alternative=current==0?nonzero:current==1?(zero>=negatives?0:2):(zero>=pos?0:1);
                int rating=alternative==0?zero:alternative==1?pos:negatives;
                int penalty=best-rating;
                int code=i<size&&canDrop?penalty*16+((i+tie)&15):100000;
                int cheapest=__reduce_min_sync(ALL,code);
                *price=cheapest/16;
                if(exclude){
                    if(code==cheapest)current=alternative;
                    raw=__ballot_sync(ALL,current==(1+(lane>>4)));
                }
            }
        }
        return raw;
    }
    __device__ __forceinline__ int errors(){
        int v0=0;
        #pragma unroll
        for(int j=0;j<8;j++)v0+=__popc(v[j]);
        return __reduce_add_sync(ALL,v0);
    }
};
// Factor masks have +1 in bits 0..15 and -1 in bits 16..31.
// Simple == true handles rounds <= sweeps (no adapt/divers/triple/lock), dropping regs ~96 -> ~56!
template<bool Simple>
__global__ void solve(Word* __restrict__ starts,const Word* __restrict__ target,int* __restrict__ report,int count,int rank,int sweeps,int rounds,int tie){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(id>=count)return;
    int lane=threadIdx.x&31;
    Word* p=starts+id*rank*3;
    Word x=lane<rank?p[lane*3]:0,y=lane<rank?p[lane*3+1]:0,z=lane<rank?p[lane*3+2]:0;
    Plane u,v,w;
    #pragma unroll
    for(int i=0;i<8;i++){
        u.v[i]=__ldg(target+i*32+lane);
        v.v[i]=__ldg(target+256+i*32+lane);
        w.v[i]=__ldg(target+512+i*32+lane);
    }
    for(int i=0;i<rank;i++){
        Word a=__shfl_sync(ALL,x,i),b=__shfl_sync(ALL,y,i),c=__shfl_sync(ALL,z,i);
        u.update(neg(a),b,c,lane);v.update(neg(b),c,a,lane);w.update(neg(c),a,b,lane);
    }
    [[maybe_unused]] bool five=false,lock=false,triple=false,divers=false,adapt=false;
    [[maybe_unused]] int frozen=11,freeCount=0,span=0,warm=0;
    [[maybe_unused]] int penalty=0,change=0;
    [[maybe_unused]] Word ob=0,oc=0;
    if constexpr(!Simple){
        five=rounds>18*sweeps;
        if(five)rounds-=11*sweeps;
        frozen=five?14:11;
        freeCount=rounds>7*sweeps?(rounds-1)/sweeps-7:0;
        lock=rounds>7*sweeps;
        if(lock)rounds=(rounds-1)%sweeps+1+(five?5:4)*sweeps;
        span=sweeps&&rounds>3*sweeps?8+3*((rounds-1)/sweeps-3):0;
        triple=span>0;
        if(triple)rounds=(rounds-1)%sweeps+1+2*sweeps;
        divers=rounds>2*sweeps;
        if(divers)rounds-=sweeps;
        adapt=rounds>sweeps;
        warm=adapt?2*sweeps-rounds:0;
        penalty=lane<rank?0:10000;change=penalty;
        ob=divers&&lane<24?target[768+lane*3+1]:0;
        oc=divers&&lane<24?target[768+lane*3+2]:0;
    }
    int initial=u.errors(),cost=initial;
    for(int pass=0;pass<sweeps&&cost!=0;pass++){
        Word enforce=15;
        [[maybe_unused]] Word different=0;
        if constexpr(!Simple){
            if(adapt&&pass>=warm){
                enforce=0;
                for(int m=0;m<4;m++){
                    int q=((enforce>>lane)&1)||(triple&&lane<span)?1000000:penalty*32+((lane+tie+id+pass)&31);
                    int mv=__reduce_min_sync(ALL,q);
                    enforce|=__ballot_sync(ALL,q==mv);
                }
            }
            if(triple&&pass>=warm)different=(1u<<span)-1;
            else if(divers&&pass>=warm){
                for(int m=0;m<8;m++){
                    int q=((enforce|different)>>lane)&1?1000000:change*32+((lane+tie+id+pass)&31);
                    int mv=__reduce_min_sync(ALL,q);
                    different|=__ballot_sync(ALL,q==mv);
                }
            }
        }
        for(int j=0;j<rank;j++){
            int k=(pass&1)?rank-j-1:j;
            Word a=__shfl_sync(ALL,x,k),b=__shfl_sync(ALL,y,k),c=__shfl_sync(ALL,z,k);
            u.update(a,b,c,lane);v.update(b,c,a,lane);w.update(c,a,b,lane);
            int t=tie+k+pass+id;
            if constexpr(Simple){
                bool must=(pass<rounds)&&((enforce>>k)&1u);
                a=u.vote(a,b,c,lane,16,must,t);
                b=v.vote(b,c,a,lane,12,0,t+1);
                c=w.vote(c,a,b,lane,12,0,t+2);
            }else{
                int fee=0;
                bool must=(adapt?pass>=warm:pass<rounds)&&((enforce>>k)&1u);
                a=u.vote(a,b,c,lane,16,must,t,adapt?&fee:nullptr);
                if(lane==k)penalty=fee;
                if(!lock||k>=frozen||(pass>=warm&&((k+tie+id)%frozen)<freeCount))b=v.vote(b,c,a,lane,12,0,t+1);
                Word blocked=0;
                if(divers)blocked=__reduce_or_sync(ALL,(b==ob||neg(b)==ob)?oc:0u);
                int price=0;
                if(!lock||k>=frozen||(pass>=warm&&((k+tie+id)%frozen)<freeCount))c=w.vote(c,a,b,lane,12,0,t+2,nullptr,blocked,(different>>k)&1,divers?&price:nullptr);
                if(lane==k)change=price;
            }
            u.update(neg(a),b,c,lane);v.update(neg(b),c,a,lane);w.update(neg(c),a,b,lane);
            if(lane==k){x=a;y=b;z=c;}
        }
        cost=u.errors();
    }
    int dv=v.errors(),dw=w.errors();
    unsigned share=__ballot_sync(ALL,(x&0xff00ffu)&&(x&0xff00ff00u));
    if(lane<rank){p[lane*3]=x;p[lane*3+1]=y;p[lane*3+2]=z;}
    if(!lane){report[3*id]=initial;report[3*id+1]=cost==dv&&cost==dw?cost:-1;report[3*id+2]=__popc(share);}
}
}
extern "C" EXPORT int coupled_fit(unsigned* seeds,const unsigned* target,int* scores,int count,int rank,int passes,int force,int tie){
    if(!seeds||!target||!scores||count<=0||count>65536||rank<1||rank>32||passes<0||passes>100||force<0||force>32*passes||(force>3*passes&&rank!=23)||tie<0||tie>1000000)return -1;
    struct CoupledWs {
        Allocation<unsigned> buf;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,CoupledWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    cudaError_t rc=cudaGetDevice(&device);
    if(rc!=cudaSuccess)return (int)rc;
    CoupledWs& ws=workspaces[device];
    if(!ws.stream){rc=cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking);if(rc!=cudaSuccess)return (int)rc;}
    size_t nSeeds=(size_t)3*rank*count, nTarget=(force>2*passes?840:768), nRep=(size_t)count*3;
    rc=ws.buf.ensure(nSeeds+nTarget+nRep);
    if(rc!=cudaSuccess)return (int)rc;
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    unsigned* goal=ws.buf.data+nSeeds;
    int* report=reinterpret_cast<int*>(goal+nTarget);
    rc=cudaMemcpyAsync(ws.buf.data,seeds,nSeeds*sizeof(unsigned),cudaMemcpyHostToDevice,stream);
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(goal,target,nTarget*sizeof(unsigned),cudaMemcpyHostToDevice,stream);
    if(rc==cudaSuccess){
        if(force<=passes) couple::solve<true><<<(count+3)/4,128,0,stream>>>(ws.buf.data,goal,report,count,rank,passes,force,tie);
        else couple::solve<false><<<(count+3)/4,128,0,stream>>>(ws.buf.data,goal,report,count,rank,passes,force,tie);
        rc=cudaGetLastError();
    }
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(scores,report,nRep*sizeof(int),cudaMemcpyDeviceToHost,stream);
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(seeds,ws.buf.data,nSeeds*sizeof(unsigned),cudaMemcpyDeviceToHost,stream);
    if(rc==cudaSuccess){rc=cudaStreamSynchronize(stream);if(rc==cudaSuccess)drain.s=nullptr;}
    return (int)rc;
}

namespace couple {
struct Column {
    Word v[16];
    __device__ __forceinline__ int pivot()const{
        int t=0;
        #pragma unroll
        for(int i=15;i>=0;i--)if(v[i])t=i*32+__ffs(v[i]);
        return t;
    }
    __device__ __forceinline__ int factor(int pos)const{
        Word w=0;
        #pragma unroll
        for(int j=0;j<16;j++)if(j==(pos>>5))w=v[j];
        Word b=1u<<(pos&31);
        return w&b?-1:neg(w)&b?1:0;
    }
};
// Eliminate paired columns and then count the remaining independent
// target slices. Splitting phase 0 and phase 1 frees x's registers early (0 spills).
template<int dim,bool quotient>
__global__ void rankCheck(const Word* __restrict__ data,const Word* __restrict__ target,int* __restrict__ report,int count,int rank,int slot){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(id>=count)return;
    int lane=threadIdx.x&31;
    const Word* p=data+id*rank*3;
    Word y=lane<rank?p[lane*3+(dim+1)%3]:0;
    Word z=lane<rank?p[lane*3+(dim+2)%3]:0;
    Column x,t;
    #pragma unroll
    for(int j=0;j<16;j++)x.v[j]=times(z,y,j);
    if constexpr(quotient){
        Word a=lane<24?target[768+lane*3+(dim+1)%3]:0;
        Word b=lane<24?target[768+lane*3+(dim+2)%3]:0;
        #pragma unroll
        for(int j=0;j<16;j++)t.v[j]=times(b,a,j);
    }else{
        #pragma unroll
        for(int j=0;j<16;j++)t.v[j]=lane<16?target[256*dim+(j&7)*32+(j>>3)*16+lane]:0;
    }
    int rx=0,rt=0;
    // Phase 0: eliminate x and reduce t against x's pivots.
    for(int k=0;k<32;k++){
        int first=x.pivot();
        Word active=__ballot_sync(ALL,first!=0);
        if(!active)break;
        int src=__ffs(active)-1;
        int pivot=__shfl_sync(ALL,first,src)-1;
        int f=x.factor(pivot),g=t.factor(pivot);
        #pragma unroll
        for(int j=0;j<16;j++){
            Word v=__shfl_sync(ALL,x.v[j],src);
            x.v[j]=add(x.v[j],f==1?v:f==-1?neg(v):0);
            t.v[j]=add(t.v[j],g==1?v:g==-1?neg(v):0);
        }
        rx++;
    }
    // Phase 1: x is now dead -> eliminate remaining t pivots cleanly.
    for(int k=0;k<32;k++){
        int first=t.pivot();
        Word active=__ballot_sync(ALL,first!=0);
        if(!active)break;
        int src=__ffs(active)-1;
        int pivot=__shfl_sync(ALL,first,src)-1;
        int g=t.factor(pivot);
        #pragma unroll
        for(int j=0;j<16;j++){
            Word v=__shfl_sync(ALL,t.v[j],src);
            t.v[j]=add(t.v[j],g==1?v:g==-1?neg(v):0);
        }
        rt++;
    }
    if(!lane)report[slot*count+id]=quotient?rx+rt-24:rt+32*rx;
}
}
extern "C" EXPORT int coupled_stats(unsigned* seeds,const unsigned* target,int* scores,int count,int rank){
    if(!seeds||!target||!scores||count<=0||count>65536||rank<1||rank>32)return -1;
    struct StatsWs {
        Allocation<unsigned> buf;
        cudaStream_t stream=nullptr;
    };
    static std::mutex gate;
    static std::map<int,StatsWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    cudaError_t rc=cudaGetDevice(&device);
    if(rc!=cudaSuccess)return (int)rc;
    StatsWs& ws=workspaces[device];
    if(!ws.stream){rc=cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking);if(rc!=cudaSuccess)return (int)rc;}
    size_t nSeeds=(size_t)3*rank*count, nTarget=840, nRep=(size_t)count*4;
    rc=ws.buf.ensure(nSeeds+nTarget+nRep);
    if(rc!=cudaSuccess)return (int)rc;
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    unsigned* goal=ws.buf.data+nSeeds;
    int* report=reinterpret_cast<int*>(goal+nTarget);
    rc=cudaMemcpyAsync(ws.buf.data,seeds,nSeeds*sizeof(unsigned),cudaMemcpyHostToDevice,stream);
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(goal,target,nTarget*sizeof(unsigned),cudaMemcpyHostToDevice,stream);
    if(rc==cudaSuccess){
        int groups=(count+3)/4;
        couple::rankCheck<0,false><<<groups,128,0,stream>>>(ws.buf.data,goal,report,count,rank,0);
        couple::rankCheck<1,false><<<groups,128,0,stream>>>(ws.buf.data,goal,report,count,rank,1);
        couple::rankCheck<2,false><<<groups,128,0,stream>>>(ws.buf.data,goal,report,count,rank,2);
        couple::rankCheck<0,true><<<groups,128,0,stream>>>(ws.buf.data,goal,report,count,rank,3);
        rc=cudaGetLastError();
    }
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(scores,report,nRep*sizeof(int),cudaMemcpyDeviceToHost,stream);
    if(rc==cudaSuccess){rc=cudaStreamSynchronize(stream);if(rc==cudaSuccess)drain.s=nullptr;}
    return (int)rc;
}
