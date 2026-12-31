#pragma once
#include "discovery_walk_math.cuh"
#include "discovery_walk_kr.cuh"

// Exact floor((2^32-1)/n) reciprocals for n in 1..64: replaces 30-cycle runtime `% n`
// divisions in walk's inner loop with 4 ALU instructions (bit-exact for all uint32 inputs).
struct DivFloor64 {
    unsigned v[65];
    __host__ __device__ constexpr DivFloor64() : v{} {
        for(int n=1;n<=64;++n) v[n]=0xffffffffu/unsigned(n);
    }
};
static __constant__ const DivFloor64 c_divFloor{};

__device__ __forceinline__ int fastModN(unsigned r,int n){
    unsigned un=unsigned(n);
    unsigned q=__umulhi(r,c_divFloor.v[n]);
    unsigned rem=r-q*un;
    return int(rem>=un?rem-un:rem);
}

__device__ unsigned next(unsigned &s){
    s^=s<<13;s^=s>>17;s^=s<<5;return s;
}
template<int P> __device__ int scalar(unsigned &rng){
    if constexpr(P>0)return 1+next(rng)%(P-1);
    else return next(rng)&1?1:-1;
}
__device__ uint64_t term(const Sum &s,int i){
    return s.key[0][i]|(uint64_t(s.key[1][i])<<16)|(uint64_t(s.key[2][i])<<32);
}

__device__ bool contains47(const Sum &s,uint64_t a,uint64_t b,int lane){
    bool one=false,two=lane>=15;
    for(int i=0;i<47;i++){
        uint64_t t=term(s,i);
        one|=a==t;two|=b==t;
    }
    return __all_sync(~0u,one && two);
}

// Repeated terms require a multiplicity check. All 48 reference sums have
// distinct terms, so they use the cheaper membership test.
__device__ bool sameCounts47(const Sum &s,const uint64_t *row,int lane){
    bool equal=true;
    for(int k=lane;k<47;k+=32){
        int balance=0;
        for(int i=0;i<47;i++)balance+=int(term(s,i)==row[k])-int(row[i]==row[k]);
        equal&=balance==0;
    }
    return __all_sync(~0u,equal);
}

// Return the exact catalogue row. A checksum match alone never suppresses a hit.
__device__ int known47(const Sum &s,const uint64_t *known,int rows,int lane){
    uint64_t x=term(s,lane),y=lane<15?term(s,lane+32):0;
    unsigned hash=__reduce_add_sync(~0u,unsigned(x)+unsigned(x>>32)+unsigned(y)+unsigned(y>>32));
    for(int base=0;base<rows;base+=32){
        int id=base+lane;
        unsigned mask=__ballot_sync(~0u,id<rows && unsigned(known[id*48])==hash);
        while(mask){
            int match=base+__ffs(mask)-1;
            auto row=known+48*match+1;
            uint64_t a=row[lane],b=lane<15?row[lane+32]:0;
            if(row[-1]>>32?sameCounts47(s,row,lane):contains47(s,a,b,lane))return match;
            mask&=mask-1;
        }
    }
    return -1;
}

struct WalkStats { int n,flips,plus,merges,rejected,minimum,known,hit,start; };
enum { Full, Start, Continue, Reinforce };

struct WalkCursor { unsigned rng; int changed,other; };
struct WalkPlan {
    int offset, descent;
    unsigned *returns;
    WalkCursor *cursor;
    Form *scratch;
    unsigned *metrics;
    int *events;
    Form *early;
    unsigned *trace;
    int *profile; // Opt-in counts of drops to 48 and delayed steps.
    unsigned char *wide;
    int wideShift,sevenBasis;
    int tag; // One plus the original walk ID during single-walk replay.
};

// Expand a saved binary term exactly, including the product ordering
// needed by later random choices and by replay.
__device__ __noinline__ void restoreTerm(Sum &s,int i,uint64_t word){
    #pragma unroll
    for(int a=0;a<3;a++){
        unsigned key=unsigned(word>>(16*a))&65535u;
        uint64_t lo=((((uint64_t(key&255u)*0x0101010101010101ULL)&0x8040201008040201ULL)+0x00406070787C7E7FULL)>>7)&0x0101010101010101ULL;
        uint64_t hi=((((uint64_t(key>>8)*0x0101010101010101ULL)&0x8040201008040201ULL)+0x00406070787C7E7FULL)>>7)&0x0101010101010101ULL;
        s.key[a][i]=key;s.f[a][i]={lo,hi};
    }
}

// One winner per bucket in each time window. Keep the capture separate
// from the live sum and the packed output used for terminal hits.
__device__ __noinline__ void take48(const Sum &s,int *events,Form *early,int lane,int id,int step){
    int slot=(id%16)+(step<32?0:16);
    int won=0;
    if(!lane)won=atomicCAS(events+2+slot,0,((step+1)<<16)|id)==0;
    if(__shfl_sync(~0u,won,0)){
        for(int h=lane;h<144;h+=32)early[slot*144+h]=s.f[h%3][h/3];
        __syncwarp();
    }
}

// On isolated odd-field starts, change the basis of one contracted
// index. The inverse column operation cancels the row operation exactly.
template<int P> __device__ __noinline__ unsigned basisMove(Sum &s,int lane,unsigned &rng){
    int axis=next(rng)%3,other=(axis+2)%3;
    int dst=next(rng)%4,src=(dst+1+next(rng)%3)%4,t=scalar<P>(rng);
    __syncwarp();
    for(int k=lane;k<48;k+=32){
        Form a=s.f[axis][k],b=s.f[other][k];
        for(int h=0;h<4;h++){
            int i=4*dst+h,j=h*4+src;
            ((signed char*)&a)[i]=(coord(a,i)+t*coord(a,4*src+h))%P;
            ((signed char*)&b)[j]=(coord(b,j)+(P-t)*coord(b,h*4+dst))%P;
        }
        put<P>(s,axis,k,a);put<P>(s,other,k,b);
    }
    __syncwarp();
    return 7u|(dst<<3)|(src<<9)|(axis<<15)|((t+1)<<17);
}

// After a complete negative scan a shear can only introduce a merge at
// one of its two modified terms. Rescan all pairs after a rank change.
__device__ bool reduction(const Sum &s,int n,int lane,int first,int second,int &i,int &j,int &axis){
    int l=lane+32<n?lane+32:lane;
    unsigned x=s.key[0][lane],y=s.key[1][lane],z=s.key[2][lane];
    unsigned u=s.key[0][l],v=s.key[1][l],w=s.key[2][l];
    bool hasLo=lane<n,hasHi=lane+32<n;
    if(first<0){
        int k=0;
        for(;k+4<=n;k+=4){
            uint4 k0=*(const uint4*)(s.key[0]+k),k1=*(const uint4*)(s.key[1]+k),k2=*(const uint4*)(s.key[2]+k);
            bool h0=(hasLo && lane!=k && (int(x==k0.x)+int(y==k1.x)+int(z==k2.x))>=2) || (hasHi && l!=k && (int(u==k0.x)+int(v==k1.x)+int(w==k2.x))>=2);
            bool h1=(hasLo && lane!=k+1 && (int(x==k0.y)+int(y==k1.y)+int(z==k2.y))>=2) || (hasHi && l!=k+1 && (int(u==k0.y)+int(v==k1.y)+int(w==k2.y))>=2);
            bool h2=(hasLo && lane!=k+2 && (int(x==k0.z)+int(y==k1.z)+int(z==k2.z))>=2) || (hasHi && l!=k+2 && (int(u==k0.z)+int(v==k1.z)+int(w==k2.z))>=2);
            bool h3=(hasLo && lane!=k+3 && (int(x==k0.w)+int(y==k1.w)+int(z==k2.w))>=2) || (hasHi && l!=k+3 && (int(u==k0.w)+int(v==k1.w)+int(w==k2.w))>=2);
            if(__any_sync(~0u,h0|h1|h2|h3)){
                unsigned mask;
                int c=3;
                if((mask=__ballot_sync(~0u,h0)))c=0;
                else if((mask=__ballot_sync(~0u,h1)))c=1;
                else if((mask=__ballot_sync(~0u,h2)))c=2;
                else mask=__ballot_sync(~0u,h3);
                int q=k+c;
                unsigned a=s.key[0][q],b=s.key[1][q],cc=s.key[2][q];
                bool left=hasLo && lane!=q && (int(x==a)+int(y==b)+int(z==cc))>=2;
                int winner=__ffs(mask)-1;
                i=__shfl_sync(~0u,left?lane:l,winner);j=q;
                axis=s.key[0][i]==a?0:1;
                return true;
            }
        }
        for(;k<n;k++){
            unsigned a=s.key[0][k],b=s.key[1][k],c=s.key[2][k];
            int lo=int(x==a)+int(y==b)+int(z==c);
            int hi=int(u==a)+int(v==b)+int(w==c);
            bool left=hasLo && lane!=k && lo>=2;
            unsigned mask=__ballot_sync(~0u,left || (hasHi && l!=k && hi>=2));
            if(mask){
                int winner=__ffs(mask)-1;
                i=__shfl_sync(~0u,left?lane:l,winner);j=k;
                axis=s.key[0][i]==a?0:1;
                return true;
            }
        }
        return false;
    }
    #pragma unroll
    for(int k=0;k<2;k++){
        int q=k?second:first;
        unsigned a=s.key[0][q],b=s.key[1][q],c=s.key[2][q];
        int lo=int(x==a)+int(y==b)+int(z==c);
        int hi=int(u==a)+int(v==b)+int(w==c);
        bool left=hasLo && lane!=q && lo>=2;
        unsigned mask=__ballot_sync(~0u,left || (hasHi && l!=q && hi>=2));
        if(mask){
            int winner=__ffs(mask)-1;
            i=__shfl_sync(~0u,left?lane:l,winner);j=q;
            axis=s.key[0][i]==a?0:1;
            return true;
        }
    }
    return false;
}


// The legs two terms share, as bits 0, 1, 2 for the three axes, or just whether they share one.
__device__ __forceinline__ int sharedLegs(unsigned x,unsigned y,unsigned z,unsigned k0,unsigned k1,unsigned k2){
    return int(x==k0)|int(y==k1)<<1|int(z==k2)<<2;
}
__device__ __forceinline__ bool shares(unsigned x,unsigned y,unsigned z,unsigned k0,unsigned k1,unsigned k2){
    return (x==k0)|(y==k1)|(z==k2);
}
// Under the delay policy a binary pair with two common legs drops one term and three
// common legs drop two. Always admit paths to 48 or lower, including cancellation.
template<bool Delay> __device__ __forceinline__ bool edgeOf(int bits,bool valid,bool hold,int n){
    if constexpr(Delay)if(hold && (bits&(bits-1)) && !(n==50 && bits==7))return false;
    return valid && bits;
}
// Every lane compares its own term i with the whole sum in rotation from start. The first
// position where any lane has an edge wins; with prefer, the first where a lane shares
// two legs wins over it. Four terms go through three vector loads and one vote whenever
// the rotation is aligned, which leaves one vote per position, and the shared legs, only
// when one of them hits. Terms paired by the walk are never partners of each other.
// Cold prefer=true variant kept out-of-line so walk<P>'s hot loop stays compact.
template<bool Delay,int Pairs> __device__ __noinline__ unsigned partnersPrefer(const Sum &s,int n,int i,int start,
        int axis,bool hold,int &j,int &a){
    unsigned x=s.key[0][i],y=s.key[1][i],z=s.key[2][i],mask=0;
    int q=start;
    for(int done=0;done<n;){
        if(!(q&3) && q+4<=n && done+4<=n){
            uint4 k0=*(const uint4*)(s.key[0]+q),k1=*(const uint4*)(s.key[1]+q),k2=*(const uint4*)(s.key[2]+q);
            bool e[4];
            #pragma unroll
            for(int c=0;c<4;c++){
                unsigned a0=c==0?k0.x:c==1?k0.y:c==2?k0.z:k0.w,a1=c==0?k1.x:c==1?k1.y:c==2?k1.z:k1.w,
                    a2=c==0?k2.x:c==1?k2.y:c==2?k2.z:k2.w;
                if constexpr(Delay)e[c]=edgeOf<Delay>(sharedLegs(x,y,z,a0,a1,a2),(i>>Pairs)!=((q+c)>>Pairs),hold,n);
                else e[c]=(i>>Pairs)!=((q+c)>>Pairs) && shares(x,y,z,a0,a1,a2);
            }
            if(__any_sync(~0u,e[0]|e[1]|e[2]|e[3])){
                #pragma unroll
                for(int c=0;c<4;c++){
                    unsigned active=__ballot_sync(~0u,e[c]);
                    if(!active)continue;
                    unsigned a0=c==0?k0.x:c==1?k0.y:c==2?k0.z:k0.w,a1=c==0?k1.x:c==1?k1.y:c==2?k1.z:k1.w,
                        a2=c==0?k2.x:c==1?k2.y:c==2?k2.z:k2.w;
                    int b=sharedLegs(x,y,z,a0,a1,a2);
                    unsigned best=__ballot_sync(~0u,e[c] && (b&(b-1)));
                    if(!mask || best){j=q+c;a=(b&(1<<axis))?axis:__ffs(b)-1;mask=best?best:active;}
                    if(best)return mask;
                }
            }
            q+=4;done+=4;if(q==n)q=0;
            continue;
        }
        int b=sharedLegs(x,y,z,s.key[0][q],s.key[1][q],s.key[2][q]);
        bool e=edgeOf<Delay>(b,(i>>Pairs)!=(q>>Pairs),hold,n);
        unsigned active=__ballot_sync(~0u,e);
        if(active){
            unsigned best=__ballot_sync(~0u,e && (b&(b-1)));
            if(!mask || best){j=q;a=(b&(1<<axis))?axis:__ffs(b)-1;mask=best?best:active;}
            if(best)break;
        }
        if(++q==n)q=0;
        done++;
    }
    return mask;
}
// Hot prefer=false variant: issues all 3 uint4 LDS.128 loads in parallel and exits immediately on first hit.
template<bool Delay,int Pairs> __device__ __forceinline__ unsigned partnersFast(const Sum &s,int n,int i,int start,
        int axis,bool hold,int &j,int &a){
    unsigned x=s.key[0][i],y=s.key[1][i],z=s.key[2][i];
    int q=start;
    for(int done=0;done<n;){
        if(!(q&3) && q+4<=n && done+4<=n){
            uint4 k0=*(const uint4*)(s.key[0]+q),k1=*(const uint4*)(s.key[1]+q),k2=*(const uint4*)(s.key[2]+q);
            bool e0,e1,e2,e3;
            if constexpr(Delay){
                e0=edgeOf<Delay>(sharedLegs(x,y,z,k0.x,k1.x,k2.x),(i>>Pairs)!=((q+0)>>Pairs),hold,n);
                e1=edgeOf<Delay>(sharedLegs(x,y,z,k0.y,k1.y,k2.y),(i>>Pairs)!=((q+1)>>Pairs),hold,n);
                e2=edgeOf<Delay>(sharedLegs(x,y,z,k0.z,k1.z,k2.z),(i>>Pairs)!=((q+2)>>Pairs),hold,n);
                e3=edgeOf<Delay>(sharedLegs(x,y,z,k0.w,k1.w,k2.w),(i>>Pairs)!=((q+3)>>Pairs),hold,n);
            }else{
                e0=(i>>Pairs)!=((q+0)>>Pairs) && shares(x,y,z,k0.x,k1.x,k2.x);
                e1=(i>>Pairs)!=((q+1)>>Pairs) && shares(x,y,z,k0.y,k1.y,k2.y);
                e2=(i>>Pairs)!=((q+2)>>Pairs) && shares(x,y,z,k0.z,k1.z,k2.z);
                e3=(i>>Pairs)!=((q+3)>>Pairs) && shares(x,y,z,k0.w,k1.w,k2.w);
            }
            if(__any_sync(~0u,e0|e1|e2|e3)){
                unsigned active;
                if((active=__ballot_sync(~0u,e0))){int b=sharedLegs(x,y,z,k0.x,k1.x,k2.x);j=q;a=(b&(1<<axis))?axis:__ffs(b)-1;return active;}
                if((active=__ballot_sync(~0u,e1))){int b=sharedLegs(x,y,z,k0.y,k1.y,k2.y);j=q+1;a=(b&(1<<axis))?axis:__ffs(b)-1;return active;}
                if((active=__ballot_sync(~0u,e2))){int b=sharedLegs(x,y,z,k0.z,k1.z,k2.z);j=q+2;a=(b&(1<<axis))?axis:__ffs(b)-1;return active;}
                active=__ballot_sync(~0u,e3);int b=sharedLegs(x,y,z,k0.w,k1.w,k2.w);j=q+3;a=(b&(1<<axis))?axis:__ffs(b)-1;return active;
            }
            q+=4;done+=4;if(q==n)q=0;
            continue;
        }
        int b=sharedLegs(x,y,z,s.key[0][q],s.key[1][q],s.key[2][q]);
        bool e=edgeOf<Delay>(b,(i>>Pairs)!=(q>>Pairs),hold,n);
        unsigned active=__ballot_sync(~0u,e);
        if(active){j=q;a=(b&(1<<axis))?axis:__ffs(b)-1;return active;}
        if(++q==n)q=0;
        done++;
    }
    return 0;
}
// A warp owns one walk. Preserve RNG and scan state on long walks.
// Rebuild the projective index cooperatively on each launch.
// Templating Paired eliminates dead change<P> and partners<Delay,1> from all planned walks.
template<int P,bool Band=false,bool Delay=false,bool Paired=false> __global__ void __launch_bounds__(128,6) walk(const Form *input,Form *output,WalkStats *stats,int rank,
    int limit,int steps,int pairs,int count,int seeds,unsigned random,int mode,
    const uint64_t *known,int rows,int *sample,int firstId,int baseStep,WalkPlan plan={}){
    __shared__ __align__(16) Sum sums[4];
    constexpr int Pairs=Paired?1:0,stride=Paired?2:1;
    int lane=threadIdx.x%32,id=firstId+blockIdx.x*4+threadIdx.x/32;
    if(id>=count)return;
    Sum &s=sums[threadIdx.x/32];
    // A newly classified binary return is in the refreshed catalogue.
    // Continue that exact walk unless its slot was chosen for reinforcement.
    if(plan.cursor && P!=2 && mode==Continue && stats[id].n<=47 && stats[id].hit){
        // Park completed lanes. Emit the endpoint only on first arrival.
        int r=stats[id].n;
        __syncwarp();
        if(!lane)stats[id]={r,0,0,0,0,r,0,2,r};
        return;
    }
    bool resume=baseStep>0 || (mode>=Continue && !(mode==Reinforce && id%4==0) &&
        (!stats[id].hit || (P==2 && (sample || plan.returns) && stats[id].n==47)));
    if(baseStep && stats[id].hit)return;
    int n=resume?stats[id].n:rank;
    const Form *seed=input+(id%seeds)*rank*3;
    const Form *src=resume?output+id*192:seed;
    for(int i=lane;i<n*3;i+=32)put<P>(s,i%3,i/3,src[i]);
    WalkStats st{n,0,0,0,0,n,0,0,n};
    int returned=-1;
    if(baseStep)st=stats[id];
    int logical=plan.tag?plan.tag-1:id;
    unsigned rng=random^(0x9e3779b9u*(logical+1));
    if(!rng)rng=1;
    __syncwarp();
    if(mode!=Full && n<=47){
        st.hit=1;
        if constexpr(P==2)if(n==47 && known47(s,known,rows,lane)>=0)st.hit=0;
        // A supplied odd-field rank-47 seed has already been harvested.
        if constexpr(P>2)if(plan.descent && n==47 && !resume)st.hit=0;
    }
    int changed=-1,other=-1;
    if(plan.cursor && resume){
        auto cursor=plan.cursor[id];
        rng=cursor.rng;changed=cursor.changed;other=cursor.other;
    }
    int windows=0,elapsed=0;
    int from49=0,fromHigher=0,delayed=0;
    [[maybe_unused]] int blocked=0,resident=0;
    for(int step=baseStep;step<steps && step-baseStep<1024 && !st.hit && n>=2*stride;step++){
        elapsed=step+1;
        int global=plan.offset+step;
        bool wideNow=plan.wide && ((global+logical)&((1<<plan.wideShift)-1))==0;
        [[maybe_unused]] bool probe=plan.scratch && (wideNow || ((global+logical)&511)==0) && n>=3;
        int before=n;
        [[maybe_unused]] uint64_t left=0,right=0;
        if constexpr(Band){
            resident+=n>=48 && n<=51;
            // A pair can delete at most two terms. A circuit can delete
            // more. Snapshot only when a return to 47 is possible.
            if(n<=49 || probe){
                left=term(s,lane);
                if(lane+32<n)right=term(s,lane+32);
                __syncwarp();
            }
        }
        int collapsed=0,freeAxis=0,weight=0;
        unsigned move=0;
        if constexpr(P>=2){
            if(probe){
                int pass=global>>(wideNow && plan.wideShift<9?plan.wideShift:9);
                if(!lane)atomicAdd(plan.metrics,1u);
                freeAxis=(logical+pass+int(global==0?random%3:0))%3;
                int start=(logical/3+pass*13)%n;
                if(wideNow){
                    int slot=id-firstId;
                    collapsed=circuit<P,true>(s,n,lane,freeAxis,start,false,
                        plan.wide+slot*wideBytes,weight);
                }else collapsed=circuit<P>(s,n,lane,freeAxis,start,pass&1,
                    reinterpret_cast<unsigned char*>(plan.scratch+id*192),weight);
                move=4u|(start<<3)|((pass&1)<<9)|(freeAxis<<15)|(collapsed<<23);
            }
        }
        // A quarter of the lanes take one exact basis move on an
        // early 48-product state. Others keep the ordinary flip path.
        bool rebase=false;
        if constexpr(P==3 || P==5 || P==7){
            rebase=plan.events && (P!=7 || plan.sevenBasis) && !collapsed && n==48 && (logical&3)==0 && (global&1023)==0;
            if(rebase){
                move=basisMove<P>(s,lane,rng);
                if(!lane)atomicAdd(plan.events,1);
                changed=-1;
            }
        }
        if(collapsed){
            n-=collapsed;st.merges+=collapsed;changed=-1;
        }else if(!rebase){
            int offset=fastModN(next(rng),n),axis=int(next(rng)%3u),start=fastModN(next(rng),n);
            int i=offset+lane,j=-1,a=-1;
            if(i>=n)i=(i<2*n)?(i-n):fastModN(unsigned(i),n);
            // Allow repeated excursions from 47 even late in a descent.
            bool descend=(plan.descent?plan.offset+step>=plan.descent:step>=steps/2) && n>47;
            // For the first 24 steps of each 32-step ascent cycle, let
            // aligned products interact before undoing a split. The last
            // eight steps and the entire final descent allow eager merges.
            [[maybe_unused]] bool hold=Delay && n>=50 && global<plan.descent && (global&31)<24;
            if constexpr(Delay){
                if(hold)delayed++;
                else if(n>=50)descend=true;
            }
            bool reopen=Band && (n==47 || changed==-3) && n<limit;
            if constexpr(Band)descend=!reopen && (n==51 || (n>=49 && (global&31)<8));
            bool split=reopen || (!descend && n+stride<=limit && (n==47?(next(rng)&1u):unsigned(fastModN(next(rng),11)))==0);
            // A bounded integer merge can overflow. Give a rejected pair a
            // chance to change before retrying the full scan.
            bool eager=plan.descent && descend && changed!=-2;
            bool reduce=eager && reduction(s,n,lane,changed,other,i,j,a);
            if(!split && !reduce){
                // Compare a rotating set of 32 terms against the whole sum.
                // Periodically prioritize a reduction during descent.
                bool prefer=descend && !plan.descent && step%16==0;
                unsigned mask=prefer?partnersPrefer<Delay,Pairs>(s,n,i,start,axis,hold,j,a):partnersFast<Delay,Pairs>(s,n,i,start,axis,hold,j,a);
                if(!mask){
                    // Occasionally reopen a disconnected state during descent.
                    if(n+stride>limit || (plan.descent && descend && (plan.offset+step)%8!=0))continue;
                    split=true;
                }else{
                    int winner=__ffs(mask)-1;
                    i=__shfl_sync(~0u,i,winner);
                    j=__shfl_sync(~0u,j,winner);
                    a=__shfl_sync(~0u,a,winner);
                }
            }
            if(split){
                i=offset;j=start;a=axis;
                if((i>>Pairs)==(j>>Pairs)){j+=stride;if(j>=n)j-=n;}
            }
            int t=scalar<P>(rng),q=split?scalar<P>(rng):1;
            __syncwarp();
            int drop=0;
            if constexpr(P>2 && !Paired){
                drop=changeWarp<P>(s,i,j,a,n,split,t,q,lane);
            }else if(lane<stride){
                drop=change<P>(s,i^lane,j^lane,a,n+lane,split,t,q);
            }
            drop=__shfl_sync(~0u,drop,0);
            if(drop<0){st.rejected++;changed=reduce?-2:-1;continue;}
            if(plan.trace)move=(split?2u:drop?3u:1u)|(i<<3)|(j<<9)|(a<<15)|
                ((t+1)<<17)|((q+1)<<20)|(drop<<23);
            changed=eager && !drop && !split?i:-1;
            other=j;
            if(split){n+=stride;st.plus+=stride;}
            else{
                st.flips+=stride;
                // Remove larger index first when both terms cancel.
                for(int h=0;h<drop;h++){
                    int hole=drop==1?j:(h?min(i,j):max(i,j));
                    n-=stride;st.merges+=stride;
                    __syncwarp();
                    if(lane<3*stride && (hole>>Pairs)!=(n>>Pairs)){
                        int l=lane%3,to=(hole&-stride)+lane/3,from=n+lane/3;
                        s.f[l][to]=s.f[l][from];s.key[l][to]=s.key[l][from];
                    }
                }
            }
        }
        __syncwarp();
        [[maybe_unused]] int match=-1;
        if constexpr(P==2)if(mode!=Full && n==47)match=known47(s,known,rows,lane);
        if constexpr(Band){
            if(match>=0 && before>47){
                // The proposal is an exact previously classified return.
                // Undo it before publishing any edge or reduction counters.
                restoreTerm(s,lane,left);
                if(lane+32<before)restoreTerm(s,lane+32,right);
                __syncwarp();
                st.merges-=before-n;
                if(!collapsed)st.flips--;
                n=before;changed=-3;blocked++;
                if(plan.trace && !lane)plan.trace[step]=move+2;
                continue;
            }
        }
        if(collapsed && !lane){
            atomicAdd(plan.metrics+1+freeAxis,1u);
            atomicAdd(plan.metrics+4,unsigned(collapsed));
            atomicMax(plan.metrics+5,unsigned(weight));
        }
        if(plan.trace && !lane)plan.trace[step]=move;
        // Count committed moves before sampling. A lane can revisit 48
        // many times, but a flip at 48 or a restart there is not a drop.
        if(plan.profile && n==48){
            from49+=before==49;
            fromHigher+=before>49;
        }
        if(plan.early && n==48 && (P!=2 || !plan.profile || before>48)){
            int bit=step<32?1:2;
            if(!(windows&bit)){
                take48(s,plan.events,plan.early,lane,id,step);
                windows|=bit;
            }
        }
        st.minimum=min(st.minimum,n);
        if(n<=47){
            if(mode==Full){
                st.hit=n<47 || rank>47;
                // The benchmark ABI has no catalogue. Compare binary
                // returns to the originating seed before leaving rank 47.
                if constexpr(P==2)if(n==47 && rank==47){
                    uint64_t x=0,y=0;
                    for(int l=0;l<3;l++){
                        x|=uint64_t(project<2>(seed[lane*3+l]))<<(l*16);
                        if(lane<15)y|=uint64_t(project<2>(seed[(lane+32)*3+l]))<<(l*16);
                    }
                    st.hit=!contains47(s,x,y,lane);
                }
            }else{
                if constexpr(P==2)if(n==47){
                    if(match>=0){
                        if(plan.returns){
                            if(!lane && returned!=match){
                                unsigned bit=1u<<(match%32);
                                unsigned old=atomicOr(plan.returns+match/32,bit);
                                if(plan.events && !(old&bit))plan.events[34+match]=((step+1)<<16)|id;
                            }
                            returned=match;
                        }else returned=max(returned,match);
                        st.known++;
                        continue;
                    }
                }
                st.hit=1;
            }
        }
    }
    for(int i=lane;i<n*3;i+=32)output[id*192+i]=s.f[i%3][i/3];
    if(plan.cursor && P!=2 && n<=47)st.hit=1;
    st.n=n;
    if(!lane){
        // The final catalogue row may be a selected graph representative
        // absent from the raw history. Report it whenever actually revisited.
        if(sample && returned>=0)atomicMax(sample,returned);
        if(plan.events && st.hit)plan.events[34+rows+id]=elapsed;
        if constexpr(Band){
            if(blocked)atomicAdd(plan.events,blocked);
            atomicAdd(plan.events+1,resident);
        }
        if(plan.profile){
            if(from49)atomicAdd(plan.profile,from49);
            if(fromHigher)atomicAdd(plan.profile+1,fromHigher);
            if(delayed)atomicAdd(plan.profile+2,delayed);
        }
        if(plan.cursor)plan.cursor[id]={rng,changed,other};
        stats[id]=st;
    }
}

// One warp per bucket selects a low-rank restart and a spread sample.
// Every unfiltered hit is emitted independently, at most once per walk.
__global__ void compact(const WalkStats *stats,int count,int *index){
    int lane=threadIdx.x%32,id=blockIdx.x*blockDim.x+threadIdx.x;
    int groups=min(16,(count+31)/32);
    if(id<groups*32){
        int best=INT_MAX;
        for(int k=id;k<count;k+=groups*32)
            if(stats[k].n>47)best=min(best,stats[k].n*65536+k);
        best=__reduce_min_sync(~0u,best);
        if(!lane)index[1+id/32]=best;
    }
    if(id<count && stats[id].hit==1)index[33+atomicAdd(index,1)]=id;
}
__global__ void gather(const Form *state,const WalkStats *stats,int count,Form *output,int *index){
    int slot=blockIdx.x;
    if(slot>=32+index[0])return;
    int id;
    if(slot<16)id=slot<min(16,(count+31)/32) && index[1+slot]!=INT_MAX?index[1+slot]%65536:-1;
    else if(slot<32)id=((slot-16)*count/16+(slot%4))%count;
    else id=index[1+slot];
    if(id>=0 && (slot>=32 || stats[id].n>47)){
        for(int h=threadIdx.x;h<3*stats[id].n;h+=blockDim.x)
            output[192*slot+h]=state[192*id+h];
    }else id=-1;
    __syncthreads();
    if(!threadIdx.x)index[1+slot]=id;
}

#include "discovery_walk_plan.cuh"
