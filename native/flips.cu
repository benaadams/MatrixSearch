#include "export.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <map>
#include <mutex>

#define API extern "C" EXPORT
using Word=unsigned long long;
struct Triple {Word a,b,c;};

__device__ __forceinline__ int warpReduceAdd(int v){
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu,v);
#else
    #pragma unroll
    for(int off=16;off;off>>=1)v+=__shfl_xor_sync(0xffffffffu,v,off);
    return v;
#endif
}

__device__ __forceinline__ unsigned nextRandom(unsigned& state){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
__device__ __forceinline__ Word nibbleNzMask(Word v){
    return (v|(v>>1)|(v>>2)|(v>>3))&0x1111111111111111ULL;
}
template<bool Packed> __device__ __forceinline__ int nonzero(Word value){
    if constexpr(Packed)return __popc((unsigned)value);
    else return __popcll(nibbleNzMask(value));
}
template<bool Packed> __device__ __forceinline__ Word negate(Word value){
    if constexpr(Packed)return ((value&65535ULL)<<16)|((value>>16)&65535ULL);
    else{
        Word nz=nibbleNzMask(value);
        return ((~value)&(nz*15ULL))+nz;
    }
}
template<bool Packed> __device__ __forceinline__ bool negative(Word value){
    if constexpr(Packed){
        unsigned mask=(unsigned)((value&65535ULL)|(value>>16));
        return mask&&(((value>>16)>>(__ffs(mask)-1))&1);
    }else{
        if(!value)return false;
        int nib=(__ffsll(value)-1)&~3;
        return ((value>>(nib+3))&1ULL)!=0;
    }
}
template<bool Packed> __device__ __forceinline__ Word sum(Word left,Word right,int sign,int bound,bool& allowed){
    if(sign<0)right=negate<Packed>(right);
    if constexpr(Packed){
        unsigned positiveLeft=left&65535u,negativeLeft=(left>>16)&65535u,positiveRight=right&65535u,negativeRight=(right>>16)&65535u;
        allowed=((positiveLeft&positiveRight)|(negativeLeft&negativeRight))==0;
        return ((positiveLeft&~negativeRight)|(positiveRight&~negativeLeft))|((Word)((negativeLeft&~positiveRight)|(negativeRight&~positiveLeft))<<16);
    }else{
        // O(1) 16-nibble SWAR signed 4-bit addition with exact overflow and [-bound, +bound] check.
        constexpr Word loMask=0x7777777777777777ULL,hiMask=0x8888888888888888ULL,ones=0x1111111111111111ULL;
        Word res=((left&loMask)+(right&loMask))^((left^right)&hiMask);
        Word ovf=(~(left^right)&(left^res))&hiMask;
        Word biased=res^hiMask;
        Word loBad=~(biased|((biased&loMask)+Word(bound)*ones))&hiMask;
        Word hiBad=0;
        if(bound<7){
            Word invB=~biased;
            hiBad=~(invB|((invB&loMask)+Word(bound+1)*ones))&hiMask;
        }
        allowed=(ovf|loBad|hiBad)==0ULL;
        return res;
    }
}
template<bool Packed> __device__ __forceinline__ Word component(Word value,unsigned random){
    if constexpr(Packed){
        unsigned m=(unsigned)(value&65535ULL)|(unsigned)(value>>16);
        int pop=__popc(m);
        if(!pop)return 0;
        int chosen=int(random%unsigned(pop));
        while(chosen--)m&=m-1;
        int idx=__ffs(m)-1;
        return value&((1ULL<<idx)|(1ULL<<(16+idx)));
    }else{
        Word nz=nibbleNzMask(value);
        int pop=__popcll(nz);
        if(!pop)return 0;
        int chosen=int(random%unsigned(pop));
        while(chosen--)nz&=nz-1;
        int bit=__ffsll(nz)-1;
        return value&(15ULL<<bit);
    }
}
__device__ __forceinline__ Triple rotate(Triple value,int pivot){return pivot==0?value:(pivot==1?Triple{value.b,value.c,value.a}:Triple{value.c,value.a,value.b});}
__device__ __forceinline__ Triple unrotate(Triple value,int pivot){return pivot==0?value:(pivot==1?Triple{value.c,value.a,value.b}:Triple{value.b,value.c,value.a});}

template<bool Packed> __global__ void __launch_bounds__(128) walks(const Triple* __restrict__ initial,Triple* __restrict__ winners,unsigned long long* __restrict__ statistics,int rank,int dimension,int steps,unsigned seed,int bound,bool plus){
    unsigned lane=threadIdx.x&31,walk=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    unsigned state=seed^((walk+1)*747796405U)^((lane+1)*2891336453U);if(!state)state=1;
    if constexpr(Packed){
        struct T32 { unsigned a, b, c; };
        auto neg32 = [](unsigned v) -> unsigned { return __funnelshift_l(v, v, 16); };
        auto isNeg32 = [](unsigned v) -> bool {
            unsigned mask = (v & 65535u) | (v >> 16);
            return mask && (((v >> 16) >> (__ffs(mask) - 1)) & 1u);
        };
        auto sum32 = [&](unsigned l, unsigned r, int sign, bool& allowed) -> unsigned {
            if (sign < 0) r = neg32(r);
            unsigned pl = l & 65535u, nl = l >> 16, pr = r & 65535u, nr = r >> 16;
            allowed = ((pl & pr) | (nl & nr)) == 0u;
            return ((pl & ~nr) | (pr & ~nl)) | (((nl & ~pr) | (nr & ~pl)) << 16);
        };
        auto rot32 = [](T32 v, int p) -> T32 { return p == 0 ? v : (p == 1 ? T32{v.b, v.c, v.a} : T32{v.c, v.a, v.b}); };
        auto unrot32 = [](T32 v, int p) -> T32 { return p == 0 ? v : (p == 1 ? T32{v.c, v.a, v.b} : T32{v.b, v.c, v.a}); };
        Triple i0 = initial[lane], i1 = initial[lane + 32];
        T32 first = {(unsigned)i0.a, (unsigned)i0.b, (unsigned)i0.c};
        T32 second = {(unsigned)i1.a, (unsigned)i1.b, (unsigned)i1.c};
        int rankF = (first.a && first.b && first.c);
        int addF = __popc(first.a) + __popc(first.b) + __popc(first.c);
        int rankS = (second.a && second.b && second.c);
        int addS = __popc(second.a) + __popc(second.b) + __popc(second.c);
        int bestScore = 100000000, accepted = 0;
        for (int step = 0; step <= steps; step++) {
            int totalRank = warpReduceAdd(rankF + rankS);
            int totalAdd = warpReduceAdd(addF + addS);
            int score = totalRank * 100000 + totalAdd;
            if (score < bestScore) {
                bestScore = score;
                winners[walk * 64 + lane] = {first.a, first.b, first.c};
                winners[walk * 64 + lane + 32] = {second.a, second.b, second.c};
            }
            if (step == steps) break;
            unsigned random = nextRandom(state), shared = __shfl_sync(0xffffffffu, random, 0);
            if (plus && ((step & 127) == 127) && totalRank < rank + 2) {
                unsigned emptyFirst = __ballot_sync(0xffffffffu, !rankF), emptySecond = __ballot_sync(0xffffffffu, !rankS);
                bool sourceSecond = (shared & 1) != 0;
                T32 sourceValue = sourceSecond ? second : first;
                unsigned active = __ballot_sync(0xffffffffu, sourceSecond ? rankS : rankF);
                unsigned sh32 = shared & 31u;
                unsigned rotated = sh32 ? ((active >> sh32) | (active << (32u - sh32))) : active;
                int source = (__ffs(rotated) - 1 + int(sh32)) & 31;
                int destination = emptyFirst ? __ffs(emptyFirst) - 1 : __ffs(emptySecond) - 1;
                bool destinationSecond = !emptyFirst;
                T32 donor = {__shfl_sync(0xffffffffu, sourceValue.a, source), __shfl_sync(0xffffffffu, sourceValue.b, source), __shfl_sync(0xffffffffu, sourceValue.c, source)};
                if (active && (emptyFirst || emptySecond)) {
                    unsigned part = (unsigned)component<true>(donor.a, shared >> 5);
                    bool allowed;
                    unsigned rest = sum32(donor.a, part, -1, allowed);
                    if (rest && part) {
                        if ((int)lane == source) {
                            if (sourceSecond) { second.a = rest; rankS = (second.a && second.b && second.c); addS = __popc(second.a) + __popc(second.b) + __popc(second.c); }
                            else { first.a = rest; rankF = (first.a && first.b && first.c); addF = __popc(first.a) + __popc(first.b) + __popc(first.c); }
                        }
                        if ((int)lane == destination) {
                            T32 created = {part, donor.b, donor.c};
                            int rC = (created.a && created.b && created.c);
                            int aC = __popc(created.a) + __popc(created.b) + __popc(created.c);
                            if (destinationSecond) { second = created; rankS = rC; addS = aC; }
                            else { first = created; rankF = rC; addF = aC; }
                        }
                    }
                }
            }
            bool selectedSecond = (random & 1) != 0;
            int pivot = int((shared >> 1) % 3u);
            T32 value = rot32(selectedSecond ? second : first, pivot);
            if (isNeg32(value.a)) { value.a = neg32(value.a); value.b = neg32(value.b); }
            bool active = value.a && value.b && value.c;
            unsigned mask = __ballot_sync(0xffffffffu, active), matches = 0;
            if (active) matches = __match_any_sync(mask, value.a);
            int leader = __ffs(matches) - 1, partner = leader >= 0 ? __ffs(matches & ~(1U << leader)) - 1 : -1;
            bool modified = false;
            if (__any_sync(0xffffffffu, partner >= 0)) {
                int safeLeader = leader < 0 ? 0 : leader, safePartner = partner < 0 ? 0 : partner;
                unsigned leaderB = __shfl_sync(0xffffffffu, value.b, safeLeader), leaderC = __shfl_sync(0xffffffffu, value.c, safeLeader);
                unsigned partnerB = __shfl_sync(0xffffffffu, value.b, safePartner), partnerC = __shfl_sync(0xffffffffu, value.c, safePartner);
                bool validB, validC; int sign = (shared & 16) ? 1 : -1;
                unsigned changedB = sum32(leaderB, partnerB, sign, validB), changedC = sum32(partnerC, leaderC, -sign, validC);
                if (partner >= 0 && validB && validC) {
                    if ((int)lane == leader) { value.b = changedB; accepted++; modified = true; }
                    if ((int)lane == partner) { value.c = changedC; modified = true; }
                }
            }
            bool newActive = value.a && value.b && value.c;
            if (!newActive) {
                if (value.a | value.b | value.c) modified = true;
                value = {0u, 0u, 0u};
            }
            value = unrot32(value, pivot);
            if (selectedSecond) {
                second = value;
                if (modified) { rankS = newActive; addS = newActive ? (__popc(value.a) + __popc(value.b) + __popc(value.c)) : 0; }
            } else {
                first = value;
                if (modified) { rankF = newActive; addF = newActive ? (__popc(value.a) + __popc(value.b) + __popc(value.c)) : 0; }
            }
        }
        accepted = warpReduceAdd(accepted);
        if (lane == 0) { statistics[walk * 2] = accepted; statistics[walk * 2 + 1] = bestScore; }
        return;
    }
    Triple first=initial[lane],second=initial[lane+32];
    int rankF=(first.a&&first.b&&first.c);
    int addF=nonzero<false>(first.a)+nonzero<false>(first.b)+nonzero<false>(first.c);
    int rankS=(second.a&&second.b&&second.c);
    int addS=nonzero<false>(second.a)+nonzero<false>(second.b)+nonzero<false>(second.c);
    int bestScore=100000000,accepted=0;
    for(int step=0;step<=steps;step++){
        int totalRank=warpReduceAdd(rankF+rankS);
        int totalAdd=warpReduceAdd(addF+addS);
        int score=totalRank*100000+totalAdd;
        if(score<bestScore){bestScore=score;winners[walk*64+lane]=first;winners[walk*64+lane+32]=second;}
        if(step==steps)break;
        unsigned random=nextRandom(state),shared=__shfl_sync(0xffffffffu,random,0);
        if(plus&&((step&127)==127)&&totalRank<rank+2){
            unsigned emptyFirst=__ballot_sync(0xffffffffu,!rankF),emptySecond=__ballot_sync(0xffffffffu,!rankS);
            bool sourceSecond=(shared&1)!=0;
            Triple sourceValue=sourceSecond?second:first;
            unsigned active=__ballot_sync(0xffffffffu,sourceSecond?rankS:rankF);
            unsigned sh32=shared&31u;
            unsigned rotated=sh32?((active>>sh32)|(active<<(32u-sh32))):active;
            int source=(__ffs(rotated)-1+int(sh32))&31;
            int destination=emptyFirst?__ffs(emptyFirst)-1:__ffs(emptySecond)-1;
            bool destinationSecond=!emptyFirst;
            Triple donor={__shfl_sync(0xffffffffu,sourceValue.a,source),__shfl_sync(0xffffffffu,sourceValue.b,source),__shfl_sync(0xffffffffu,sourceValue.c,source)};
            if(active&&(emptyFirst||emptySecond)){
                Word part=component<false>(donor.a,shared>>5);bool allowed;Word rest=sum<false>(donor.a,part,-1,bound,allowed);
                if(rest&&part){
                    if((int)lane==source){
                        if(sourceSecond){second.a=rest;rankS=(second.a&&second.b&&second.c);addS=nonzero<false>(second.a)+nonzero<false>(second.b)+nonzero<false>(second.c);}
                        else{first.a=rest;rankF=(first.a&&first.b&&first.c);addF=nonzero<false>(first.a)+nonzero<false>(first.b)+nonzero<false>(first.c);}
                    }
                    if((int)lane==destination){
                        Triple created={part,donor.b,donor.c};
                        int rC=(created.a&&created.b&&created.c);
                        int aC=nonzero<false>(created.a)+nonzero<false>(created.b)+nonzero<false>(created.c);
                        if(destinationSecond){second=created;rankS=rC;addS=aC;}
                        else{first=created;rankF=rC;addF=aC;}
                    }
                }
            }
        }
        bool selectedSecond=(random&1)!=0;
        int pivot=int((shared>>1)%3u);
        Triple value=rotate(selectedSecond?second:first,pivot);
        if(negative<false>(value.a)){value.a=negate<false>(value.a);value.b=negate<false>(value.b);}
        bool active=value.a&&value.b&&value.c;
        unsigned mask=__ballot_sync(0xffffffffu,active),matches=0;
        if(active)matches=__match_any_sync(mask,value.a);
        int leader=__ffs(matches)-1,partner=leader>=0?__ffs(matches&~(1U<<leader))-1:-1;
        bool modified=false;
        if(__any_sync(0xffffffffu,partner>=0)){
            int safeLeader=leader<0?0:leader,safePartner=partner<0?0:partner;
            Word leaderB=__shfl_sync(0xffffffffu,value.b,safeLeader),leaderC=__shfl_sync(0xffffffffu,value.c,safeLeader),partnerB=__shfl_sync(0xffffffffu,value.b,safePartner),partnerC=__shfl_sync(0xffffffffu,value.c,safePartner);
            bool validB,validC;int sign=(shared&16)?1:-1;
            Word changedB=sum<false>(leaderB,partnerB,sign,bound,validB),changedC=sum<false>(partnerC,leaderC,-sign,bound,validC);
            if(partner>=0&&validB&&validC){
                if((int)lane==leader){value.b=changedB;accepted++;modified=true;}
                if((int)lane==partner){value.c=changedC;modified=true;}
            }
        }
        bool newActive=value.a&&value.b&&value.c;
        if(!newActive){
            if(value.a|value.b|value.c)modified=true;
            value={0,0,0};
        }
        value=unrotate(value,pivot);
        if(selectedSecond){
            second=value;
            if(modified){rankS=newActive;addS=newActive?(nonzero<false>(value.a)+nonzero<false>(value.b)+nonzero<false>(value.c)):0;}
        }else{
            first=value;
            if(modified){rankF=newActive;addF=newActive?(nonzero<false>(value.a)+nonzero<false>(value.b)+nonzero<false>(value.c)):0;}
        }
    }
    accepted=warpReduceAdd(accepted);
    if(lane==0){statistics[walk*2]=accepted;statistics[walk*2+1]=bestScore;}
}

struct FlipWorkspace {
    Triple *deviceInitial=nullptr,*deviceWinners=nullptr,*deviceSelected=nullptr,*hostSelected=nullptr;
    unsigned long long *deviceStatistics=nullptr,*deviceSummary=nullptr,*hostSummary=nullptr;
    int *deviceIndices=nullptr,*hostIndices=nullptr;
    int capacity=0;
    cudaStream_t stream=nullptr;
    cudaEvent_t start=nullptr,stop=nullptr;
};
struct FlipDrain { cudaStream_t s; ~FlipDrain(){ if(s) cudaStreamSynchronize(s); } };
static std::mutex flipGate;
static std::map<int,FlipWorkspace> flipWorkspaces;

API int flip_batch(const Triple* initial,Triple* winners,unsigned long long* statistics,int rank,int dimension,int steps,int count,unsigned seed,int bound,int packed,int plus,float* milliseconds){
    if(!initial||!winners||!statistics||!milliseconds||count<4||count%4||count>65536||steps<1||steps>8192||rank>62||dimension>16||bound<0||bound>7)return -1;
    std::lock_guard<std::mutex> lock(flipGate);
    #define FLIP_CHECK(call) do{cudaError_t error=(call);if(error!=cudaSuccess)return (int)error;}while(0)
    int device;
    FLIP_CHECK(cudaGetDevice(&device));
    FlipWorkspace& ws=flipWorkspaces[device];
    if(!ws.stream)FLIP_CHECK(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.deviceInitial)FLIP_CHECK(cudaMalloc(&ws.deviceInitial,64*sizeof(Triple)));
    if(!ws.start)FLIP_CHECK(cudaEventCreate(&ws.start));
    if(!ws.stop)FLIP_CHECK(cudaEventCreate(&ws.stop));
    if(ws.capacity<count){
        if(ws.deviceWinners){cudaFree(ws.deviceWinners);ws.deviceWinners=nullptr;}
        if(ws.deviceStatistics){cudaFree(ws.deviceStatistics);ws.deviceStatistics=nullptr;}
        ws.capacity=0;
        FLIP_CHECK(cudaMalloc(&ws.deviceWinners,size_t(count)*64*sizeof(Triple)));
        FLIP_CHECK(cudaMalloc(&ws.deviceStatistics,size_t(count)*2*sizeof(unsigned long long)));
        ws.capacity=count;
    }
    FlipDrain drain{ws.stream};
    FLIP_CHECK(cudaMemcpyAsync(ws.deviceInitial,initial,64*sizeof(Triple),cudaMemcpyHostToDevice,ws.stream));
    FLIP_CHECK(cudaEventRecord(ws.start,ws.stream));
    if(packed)walks<true><<<count/4,128,0,ws.stream>>>(ws.deviceInitial,ws.deviceWinners,ws.deviceStatistics,rank,dimension,steps,seed,bound,plus!=0);
    else walks<false><<<count/4,128,0,ws.stream>>>(ws.deviceInitial,ws.deviceWinners,ws.deviceStatistics,rank,dimension,steps,seed,bound,plus!=0);
    FLIP_CHECK(cudaGetLastError());
    FLIP_CHECK(cudaEventRecord(ws.stop,ws.stream));
    FLIP_CHECK(cudaMemcpyAsync(winners,ws.deviceWinners,size_t(count)*64*sizeof(Triple),cudaMemcpyDeviceToHost,ws.stream));
    FLIP_CHECK(cudaMemcpyAsync(statistics,ws.deviceStatistics,size_t(count)*2*sizeof(unsigned long long),cudaMemcpyDeviceToHost,ws.stream));
    FLIP_CHECK(cudaStreamSynchronize(ws.stream));
    drain.s=nullptr;
    FLIP_CHECK(cudaEventElapsedTime(milliseconds,ws.start,ws.stop));
    #undef FLIP_CHECK
    return 0;
}

__global__ void selectWinners(const Triple* __restrict__ winners,const unsigned long long* __restrict__ statistics,Triple* __restrict__ selected,int* __restrict__ indices,unsigned long long* __restrict__ summary,int count,unsigned sample){
    __shared__ unsigned long long scores[1024],warpMoves[8];
    __shared__ int candidates[1024],chosen[5];
    unsigned long long bestScores[4]={~0ULL,~0ULL,~0ULL,~0ULL},accepted=0;
    int bestIndices[4]={count,count,count,count};
    for(int index=threadIdx.x;index<count;index+=blockDim.x){
        accepted+=statistics[index*2];
        unsigned long long score=statistics[index*2+1];int candidate=index;
        #pragma unroll
        for(int slot=0;slot<4;slot++)if(score<bestScores[slot]||(score==bestScores[slot]&&candidate<bestIndices[slot])){
            unsigned long long previousScore=bestScores[slot];int previousIndex=bestIndices[slot];
            bestScores[slot]=score;bestIndices[slot]=candidate;score=previousScore;candidate=previousIndex;
        }
    }
    #pragma unroll
    for(int slot=0;slot<4;slot++){scores[threadIdx.x*4+slot]=bestScores[slot];candidates[threadIdx.x*4+slot]=bestIndices[slot];}
    #pragma unroll
    for(int offset=16;offset;offset>>=1)accepted+=__shfl_xor_sync(0xffffffffu,accepted,offset);
    if(!(threadIdx.x&31))warpMoves[threadIdx.x>>5]=accepted;
    __syncthreads();
    if(threadIdx.x==0){
        unsigned long long totalMoves=0;
        #pragma unroll
        for(int w=0;w<8;w++)totalMoves+=warpMoves[w];
        unsigned long long finalScores[4]={~0ULL,~0ULL,~0ULL,~0ULL};int finalIndices[4]={count,count,count,count};
        for(int index=0;index<1024;index++){
            unsigned long long score=scores[index];int candidate=candidates[index];
            #pragma unroll
            for(int slot=0;slot<4;slot++)if(score<finalScores[slot]||(score==finalScores[slot]&&candidate<finalIndices[slot])){
                unsigned long long previousScore=finalScores[slot];int previousIndex=finalIndices[slot];
                finalScores[slot]=score;finalIndices[slot]=candidate;score=previousScore;candidate=previousIndex;
            }
        }
        for(int slot=0;slot<4;slot++)chosen[slot]=indices[slot]=finalIndices[slot];
        chosen[4]=indices[4]=sample%count;summary[0]=totalMoves;
    }
    __syncthreads();
    for(int index=threadIdx.x;index<320;index+=blockDim.x)selected[index]=winners[chosen[index/64]*64+index%64];
}

API int flip_device_info(int* multiprocessors,int* maximumThreads){
    cudaDeviceProp properties;cudaError_t status=cudaGetDeviceProperties(&properties,0);
    if(status==cudaSuccess){*multiprocessors=properties.multiProcessorCount;*maximumThreads=properties.maxThreadsPerMultiProcessor;}
    return status;
}

API int flip_batch_selected(const Triple* initial,Triple* winners,int* indices,unsigned long long* summary,int rank,int dimension,int steps,int count,unsigned seed,int bound,int packed,int plus,float* milliseconds){
    if(!initial||!winners||!indices||!summary||!milliseconds||count<4||count%4||count>65536||steps<1||steps>8192||rank<1||rank>62||dimension<1||dimension>16||bound<1||bound>3)return -1;
    std::lock_guard<std::mutex> lock(flipGate);
    #define FLIP_CHECK(call) do{cudaError_t error=(call);if(error!=cudaSuccess)return (int)error;}while(0)
    int device;
    FLIP_CHECK(cudaGetDevice(&device));
    FlipWorkspace& ws=flipWorkspaces[device];
    if(!ws.stream)FLIP_CHECK(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.deviceInitial)FLIP_CHECK(cudaMalloc(&ws.deviceInitial,64*sizeof(Triple)));
    if(!ws.deviceSelected)FLIP_CHECK(cudaMalloc(&ws.deviceSelected,320*sizeof(Triple)));
    if(!ws.deviceSummary)FLIP_CHECK(cudaMalloc(&ws.deviceSummary,sizeof(unsigned long long)));
    if(!ws.deviceIndices)FLIP_CHECK(cudaMalloc(&ws.deviceIndices,5*sizeof(int)));
    if(!ws.hostSelected)FLIP_CHECK(cudaMallocHost(&ws.hostSelected,320*sizeof(Triple)));
    if(!ws.hostIndices)FLIP_CHECK(cudaMallocHost(&ws.hostIndices,5*sizeof(int)));
    if(!ws.hostSummary)FLIP_CHECK(cudaMallocHost(&ws.hostSummary,sizeof(unsigned long long)));
    if(!ws.start)FLIP_CHECK(cudaEventCreate(&ws.start));
    if(!ws.stop)FLIP_CHECK(cudaEventCreate(&ws.stop));
    if(ws.capacity<count){
        if(ws.deviceWinners){cudaFree(ws.deviceWinners);ws.deviceWinners=nullptr;}
        if(ws.deviceStatistics){cudaFree(ws.deviceStatistics);ws.deviceStatistics=nullptr;}
        ws.capacity=0;
        FLIP_CHECK(cudaMalloc(&ws.deviceWinners,size_t(count)*64*sizeof(Triple)));
        FLIP_CHECK(cudaMalloc(&ws.deviceStatistics,size_t(count)*2*sizeof(unsigned long long)));
        ws.capacity=count;
    }
    FlipDrain drain{ws.stream};
    FLIP_CHECK(cudaMemcpyAsync(ws.deviceInitial,initial,64*sizeof(Triple),cudaMemcpyHostToDevice,ws.stream));FLIP_CHECK(cudaEventRecord(ws.start,ws.stream));
    if(packed)walks<true><<<count/4,128,0,ws.stream>>>(ws.deviceInitial,ws.deviceWinners,ws.deviceStatistics,rank,dimension,steps,seed,bound,plus!=0);
    else walks<false><<<count/4,128,0,ws.stream>>>(ws.deviceInitial,ws.deviceWinners,ws.deviceStatistics,rank,dimension,steps,seed,bound,plus!=0);
    FLIP_CHECK(cudaGetLastError());
    selectWinners<<<1,256,0,ws.stream>>>(ws.deviceWinners,ws.deviceStatistics,ws.deviceSelected,ws.deviceIndices,ws.deviceSummary,count,seed);
    FLIP_CHECK(cudaGetLastError());FLIP_CHECK(cudaEventRecord(ws.stop,ws.stream));
    FLIP_CHECK(cudaMemcpyAsync(ws.hostSelected,ws.deviceSelected,320*sizeof(Triple),cudaMemcpyDeviceToHost,ws.stream));
    FLIP_CHECK(cudaMemcpyAsync(ws.hostIndices,ws.deviceIndices,5*sizeof(int),cudaMemcpyDeviceToHost,ws.stream));
    FLIP_CHECK(cudaMemcpyAsync(ws.hostSummary,ws.deviceSummary,sizeof(unsigned long long),cudaMemcpyDeviceToHost,ws.stream));
    FLIP_CHECK(cudaStreamSynchronize(ws.stream));
    drain.s=nullptr;
    FLIP_CHECK(cudaEventElapsedTime(milliseconds,ws.start,ws.stop));
    std::memcpy(winners,ws.hostSelected,320*sizeof(Triple));
    std::memcpy(indices,ws.hostIndices,5*sizeof(int));
    *summary=*ws.hostSummary;
    #undef FLIP_CHECK
    return 0;
}
