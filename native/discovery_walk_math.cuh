#pragma once

// Retain the actual factors (including their scalar weights) for arithmetic.
// Index the graph by the first-nonzero-normalized field vector or the signed
// primitive integer vector. Confirm the ratio exactly before mutating a sum.
struct Form { uint64_t lo, hi; };
struct Sum { Form f[3][64]; unsigned key[3][64]; };
__device__ bool zero(Form x){return !(x.lo|x.hi);}
__device__ int coord(Form x,int k){return ((signed char*)&x)[k];}
__device__ int first(Form x){
    // The shift divides: the operand is never negative once the half is known nonzero,
    // and the all-zero form reads a zero byte either way.
    int k=x.lo?(__ffsll(x.lo)-1)>>3:8+((__ffsll(x.hi)-1)>>3);
    return coord(x,k);
}
__device__ int gcdPositive(int a,int b){
    a=abs(a);b=abs(b);
    while(b){int t=a%b;a=b;b=t;}
    return a;
}
// The residue in [0, P) of a value below P << 24 in magnitude. Adding a multiple of P
// first keeps the argument unsigned, so this is (x % P + P) % P at two instructions.
template<int P> __device__ __forceinline__ int residue(int x){
    static_assert(P>0 && P<16,"residue range");
    constexpr unsigned ceil=~0u/P+1;
    unsigned u=unsigned(x)+(unsigned(P)<<24);
    return int(u-P*__umulhi(u,ceil));
}
// Fast residue for guaranteed nonnegative u < (1u << 24) (2 instructions, no bias add).
template<int P> __device__ __forceinline__ int residuePos(unsigned u){
    static_assert(P>0 && P<16,"residue range");
    constexpr unsigned ceil=~0u/P+1;
    return int(u-P*__umulhi(u,ceil));
}
// Every inverse of a field below 16 packs into one nibble: 1 / r for r = 1 .. P-1.
template<int P> __host__ __device__ constexpr unsigned long long inverseNibbles(){
    static_assert(P>1 && P<=16,"inverse table");
    unsigned long long packed=0;
    for(int r=1;r<P;r++)for(int i=1;i<P;i++)if((i*r)%P==1)packed|=static_cast<unsigned long long>(i)<<(4*r);
    return packed;
}
template<int P> __device__ __forceinline__ int inverse(int a){
    if constexpr(P>0){
        constexpr unsigned long long packed=inverseNibbles<P>();
        // A negative or zero residue has no inverse in the truncated division below.
        int r=unsigned(a)<unsigned(P)?a:a%P;
        return r>0?int((packed>>(4*r))&15u):0;
    }else{
        #pragma unroll
        for(int i=1;i<P;i++)if((i*a)%P==1)return i;
        return 0;
    }
}
template<int P> __device__ __forceinline__ unsigned project(Form x){
    unsigned key=0;
    if constexpr(P==2){
        // Each byte of x is 0 or 1; gather bit 0 of all 8 bytes per half via one 64-bit multiply.
        unsigned lo=unsigned((x.lo*0x0102040810204080ULL)>>56);
        unsigned hi=unsigned((x.hi*0x0102040810204080ULL)>>56);
        return lo|(hi<<8);
    }else{
        int scale=first(x);
        if constexpr(P>0)scale=inverse<P>(scale);
        else{
            int g=abs(scale);
            if(!g)return 0;
            for(int h=0;g>1 && h<16;h++)g=gcdPositive(g,coord(x,h));
            scale=scale<0?-g:g;
        }
        if constexpr(P>0){
            // Reduced forms hold no negative coordinate, so v * scale % P is the residue.
            if(!((x.lo|x.hi)&0x8080808080808080u)){
                #pragma unroll
                for(int h=0;h<16;h++){
                    int v=int((h<8?x.lo:x.hi)>>(8*(h&7))&0xFFu);
                    key=key*16777619u+unsigned(residue<P>(v*scale));
                }
                return key;
            }
        }
        #pragma unroll
        for(int h=0;h<16;h++){
            int v=coord(x,h);
            if constexpr(P>0)v=v*scale%P;
            else v=abs(scale)==1?v*scale:v/scale;
            key=key*16777619u+unsigned(v);
        }
    }
    return key;
}
template<int P> __device__ void put(Sum &s,int a,int i,Form x){
    s.f[a][i]=x;s.key[a][i]=project<P>(x);
}

// x = d X, u = e X. In Z choose coprime d,e with d positive so the
// coefficients are invariant under the paired coordinate permutation.
template<int P> __device__ bool ratio(Form x,Form u,int &d,int &e){
    d=1;e=1;
    if constexpr(P==2)return true; // the index contains all 16 bits
    int a=first(x),b=first(u);
    if(!a || !b)return false;
    if constexpr(P>0)e=b*inverse<P>(a)%P;
    else{
        int g=gcdPositive(a,b);
        d=abs(a)/g;e=(a<0?-b:b)/g;
    }
    #pragma unroll
    for(int h=0;h<16;h++){
        int v=e*coord(x,h)-d*coord(u,h);
        if constexpr(P>0){if(residue<P>(v))return false;}
        else if(v)return false;
    }
    return true;
}
template<int P> __device__ Form combine(Form x,int d,Form y,int e,bool &ok){
    if constexpr(P==2)return {x.lo^y.lo,x.hi^y.hi};
    Form z{};
    #pragma unroll
    for(int h=0;h<16;h++){
        int v=d*coord(x,h)+e*coord(y,h);
        if constexpr(P>0)v=residue<P>(v);
        else if(abs(v)>(P==-1?1:127))ok=false;
        ((signed char*)&z)[h]=(signed char)v;
    }
    return z;
}
__device__ Form divideExact(Form x,int d){
    if(d==1)return x;
    Form z{};
    #pragma unroll
    for(int h=0;h<16;h++)((signed char*)&z)[h]=(signed char)(coord(x,h)/d);
    return z;
}

// Returns -1 on a rejected proposal or the number of terms to remove.
// A merge always consumes j, and consumes i too on exact cancellation.
// Keep out-of-line so the cold paired-walk path does not inflate walk<P> registers/stack.
template<int P> __device__ __noinline__ int change(Sum &s,int i,int j,int a,int n,bool split,int t,int q){
    int b=(a+1)%3,c=(a+2)%3;
    bool ok=true;
    Form x=s.f[a][i],y=s.f[b][i],z=s.f[c][i];
    Form u=s.f[a][j],v=s.f[b][j],w=s.f[c][j];
    if(split){
        // (x+t u)yz + u(v-q y)w + uy(q w-t z)
        Form dx=combine<P>(x,1,u,t,ok),dv=combine<P>(v,1,y,-q,ok),zw=combine<P>(w,q,z,-t,ok);
        if(!ok || zero(dx)||zero(dv)||zero(zw))return -1;
        put<P>(s,a,i,dx);put<P>(s,b,j,dv);
        s.f[a][n]=u;s.key[a][n]=s.key[a][j];
        s.f[b][n]=y;s.key[b][n]=s.key[b][i];
        put<P>(s,c,n,zw);
        return 0;
    }
    int d,e;
    if(!ratio<P>(x,u,d,e))return -1;
    #pragma unroll
    for(int leg=0;leg<2;leg++){
        int h=leg?c:b,k=leg?b:c,l,m;
        if(s.key[h][i]!=s.key[h][j] || !ratio<P>(s.f[h][i],s.f[h][j],l,m))continue;
        if constexpr(P==0){
            // Keep common content on the shared legs. For example, scale
            // products 2*3 and 3*2 only need z+w in the third byte vector.
            int g=gcdPositive(d,m),r=gcdPositive(l,e);
            d/=g;m/=g;l/=r;e/=r;
        }
        // d*l X Y z + e*m X Y w = X Y (d*l z + e*m w).
        Form merged=combine<P>(s.f[k][i],d*l,s.f[k][j],e*m,ok);
        if(!ok)return -1;
        if(zero(merged))return 2;
        if constexpr(P<=0){
            s.f[a][i]=divideExact(x,d);
            s.f[h][i]=divideExact(s.f[h][i],l);
            // Dividing by a common content preserves the projective keys.
        }
        put<P>(s,k,i,merged);
        return 1;
    }
    // d X (y+t e v) z + e X v (w-t d z)
    Form yy=combine<P>(y,1,v,t*e,ok),ww=combine<P>(w,1,z,-t*d,ok);
    if(!ok || zero(yy) || zero(ww))return -1;
    put<P>(s,b,i,yy);put<P>(s,c,j,ww);
    return 0;
}

// Load/store a single lane's coordinate directly from/to shared memory Form,
// avoiding holding 16-byte Form structs across all 32 lanes and eliminating gatherForm shuffles.
__device__ __forceinline__ int loadByte(const Form &f,int lane){
    return lane<16?int(reinterpret_cast<const signed char*>(&f)[lane]):0;
}
__device__ __forceinline__ void storeByte(Form &f,int lane,int value){
    if(lane<16)reinterpret_cast<signed char*>(&f)[lane]=static_cast<signed char>(value);
}
// The first coordinate of a form whose bytes lanes 0 to 15 hold, zero elsewhere.
__device__ __forceinline__ int firstOf(int byte){
    unsigned nz=__ballot_sync(~0u,byte!=0);
    return nz?__shfl_sync(~0u,byte,__ffs(nz)-1):0;
}
// No lane below 16 holds a nonzero byte: zero() for a distributed form.
__device__ __forceinline__ bool allZero(int byte,int lane){
    return !__any_sync(~0u,lane<16 && byte);
}
// ratio() with lanes 0 to 15 testing one byte each directly from SMEM bytes.
template<int P> __device__ __forceinline__ bool ratioWarpBytes(int x,int u,int &d,int &e,int lane){
    d=1;e=1;
    int a=firstOf(x),b=firstOf(u);
    if(!a || !b)return false;
    int invA=inverse<P>(a);
    e=unsigned(b)<unsigned(P)?residue<P>(b*invA):(b*invA%P);
    int v=lane<16?e*x-u:0;
    return !__any_sync(~0u,v && residue<P>(v));
}
// put() on a form whose bytes lanes 0..15 hold: write bytes directly to SMEM and
// compute the FNV-1a projective key in Horner order via a 4-step butterfly.
// value is already reduced in [0, P-1].
template<int P> __device__ __forceinline__ void putWarpBytes(Sum &s,int a,int i,int value,int lane){
    constexpr unsigned m=16777619u;
    int f0=firstOf(value);
    int scale=int((inverseNibbles<P>()>>(4*f0))&15u);
    unsigned k=lane<16?unsigned(residuePos<P>(unsigned(value*scale))):0u;
    k=k*m+__shfl_xor_sync(~0u,k,1);
    k=k*(m*m)+__shfl_xor_sync(~0u,k,2);
    k=k*(m*m*m*m)+__shfl_xor_sync(~0u,k,4);
    k=k*(m*m*m*m*m*m*m*m)+__shfl_xor_sync(~0u,k,8);
    storeByte(s.f[a][i],lane,value);
    if(!lane)s.key[a][i]=k;
    __syncwarp();
}
// Dual half-warp put(): lanes 0..15 hold val0 and lanes 16..31 hold val1, with
// nzAll = __ballot_sync(~0u, val != 0) already computed and both halves guaranteed nonzero.
template<int P> __device__ __forceinline__ void putWarpHalf2(Sum &s,int a0,int i0,int a1,int i1,int val,unsigned nzAll,int lane){
    constexpr unsigned m=16777619u;
    unsigned halfNz=lane<16?(nzAll&0xFFFFu):(nzAll>>16);
    int f0=__shfl_sync(~0u,val,(lane&16)+(__ffs(halfNz)-1));
    int scale=int((inverseNibbles<P>()>>(4*f0))&15u);
    unsigned k=unsigned(residuePos<P>(unsigned(val*scale)));
    k=k*m+__shfl_xor_sync(~0u,k,1);
    k=k*(m*m)+__shfl_xor_sync(~0u,k,2);
    k=k*(m*m*m*m)+__shfl_xor_sync(~0u,k,4);
    k=k*(m*m*m*m*m*m*m*m)+__shfl_xor_sync(~0u,k,8);
    signed char *dst=reinterpret_cast<signed char*>(lane<16?&s.f[a0][i0]:&s.f[a1][i1]);
    dst[lane&15]=static_cast<signed char>(val);
    if(lane==0)s.key[a0][i0]=k;
    if(lane==16)s.key[a1][i1]=k;
    __syncwarp();
}
// Dual half-warp byte load: lanes 0..15 load f0[lane], lanes 16..31 load f1[lane-16].
__device__ __forceinline__ int loadHalfByte(const Form &f0,const Form &f1,int lane){
    const signed char *src=reinterpret_cast<const signed char*>(lane<16?&f0:&f1);
    return int(src[lane&15]);
}
// Dual half-warp ratio(): lanes 0..15 hold x, lanes 16..31 hold u.
template<int P> __device__ __forceinline__ bool ratioWarpHalf(const Form &fx,const Form &fu,int &e,int lane){
    int xu=loadHalfByte(fx,fu,lane);
    unsigned nzAll=__ballot_sync(~0u,xu!=0);
    unsigned nzX=nzAll&0xFFFFu,nzU=nzAll>>16;
    if(!nzX || !nzU)return false;
    int a=__shfl_sync(~0u,xu,__ffs(nzX)-1);
    int b=__shfl_sync(~0u,xu,16+(__ffs(nzU)-1));
    int invA=inverse<P>(a);
    e=unsigned(b)<unsigned(P)?residuePos<P>(unsigned(b*invA)):(b*invA%P);
    int u=__shfl_xor_sync(~0u,xu,16);
    int v=lane<16?e*xu-u:0;
    return !__any_sync(~0u,v && residue<P>(v));
}
// change() decided by the whole warp: both 16-lane half-warps execute form loads,
// arithmetic, FNV-1a projective hashing, and SMEM stores in parallel.
template<int P> __device__ __forceinline__ int changeWarp(Sum &s,int i,int j,int a,int n,bool split,int t,int q,int lane){
    int b=(a+1)%3,c=(a+2)%3;
    if(split){
        // Half 0 (lanes 0..15): dx = x + t*u, copy u -> (a, n).
        // Half 1 (lanes 16..31): dv = v - q*y, copy y -> (b, n).
        int xv=loadHalfByte(s.f[a][i],s.f[b][j],lane);
        int uy=loadHalfByte(s.f[a][j],s.f[b][i],lane);
        int mul=lane<16?t:-q;
        int dxdv=residue<P>(xv+mul*uy);
        unsigned nz01=__ballot_sync(~0u,dxdv!=0);
        if(!(nz01&0xFFFFu) || !(nz01>>16))return -1;
        int z=loadByte(s.f[c][i],lane),w=loadByte(s.f[c][j],lane);
        int zw=lane<16?residue<P>(q*w-t*z):0;
        if(allZero(zw,lane))return -1;
        signed char *copyDst=reinterpret_cast<signed char*>(lane<16?&s.f[a][n]:&s.f[b][n]);
        copyDst[lane&15]=static_cast<signed char>(uy);
        if(!lane){s.key[a][n]=s.key[a][j];s.key[b][n]=s.key[b][i];}
        putWarpHalf2<P>(s,a,i,b,j,dxdv,nz01,lane);
        putWarpBytes<P>(s,c,n,zw,lane);
        return 0;
    }
    int e;
    if(!ratioWarpHalf<P>(s.f[a][i],s.f[a][j],e,lane))return -1;
    #pragma unroll
    for(int leg=0;leg<2;leg++){
        int h=leg?c:b,k=leg?b:c,m;
        if(s.key[h][i]!=s.key[h][j])continue;
        if(!ratioWarpHalf<P>(s.f[h][i],s.f[h][j],m,lane))continue;
        int fki=loadByte(s.f[k][i],lane),fkj=loadByte(s.f[k][j],lane);
        int em=residuePos<P>(unsigned(e*m));
        int merged=lane<16?residue<P>(fki+em*fkj):0;
        if(allZero(merged,lane))return 2;
        putWarpBytes<P>(s,k,i,merged,lane);
        return 1;
    }
    // Half 0 (lanes 0..15): yy = y + (t*e)*v -> (b, i).
    // Half 1 (lanes 16..31): ww = w + (P-t)*z -> (c, j).
    int te=residuePos<P>(unsigned(t*e));
    int mul=lane<16?te:(P-t);
    int yw=loadHalfByte(s.f[b][i],s.f[c][j],lane);
    int vz=loadHalfByte(s.f[b][j],s.f[c][i],lane);
    int val=residue<P>(yw+mul*vz);
    unsigned nzAll=__ballot_sync(~0u,val!=0);
    if(!(nzAll&0xFFFFu) || !(nzAll>>16))return -1;
    putWarpHalf2<P>(s,b,i,c,j,val,nzAll,lane);
    return 0;
}
