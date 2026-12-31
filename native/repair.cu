#include "export.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <map>
#include <mutex>

namespace {
__device__ __forceinline__ int warpReduceAdd(int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, v);
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
#endif
}
__device__ __forceinline__ int halfWarpReduceAdd(unsigned halfMask, int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(halfMask, v);
#else
    #pragma unroll
    for (int d = 8; d > 0; d >>= 1) v += __shfl_xor_sync(halfMask, v, d, 16);
    return v;
#endif
}
template<int P>
__device__ __forceinline__ int mulModSmall(int a, int b) {
    int p = a * b;
    if constexpr (P == 3) return p == 4 ? 1 : p;
    else if constexpr (P == 5) {
        // a, b in 0..4 => p in 0..16
        int q = (p * 52) >> 8;
        int r = p - q * 5;
        return r >= 5 ? r - 5 : r;
    } else return p % P;
}
template<int P>
__device__ __forceinline__ int addModSmall(int a, int b) {
    int s = a + b;
    return s >= P ? s - P : s;
}
template<int P>
__device__ __forceinline__ int subModSmall(int a, int b) {
    int d = a - b;
    return d < 0 ? d + P : d;
}

// Persistent grow-only buffer for static workspaces (intentionally omits cudaFree/
// cudaStreamDestroy in destructor to avoid CUDA calls under Windows DLL_PROCESS_DETACH).
struct PersistentBuf {
    unsigned char* data = nullptr;
    size_t cap = 0;
    cudaStream_t stream = nullptr;
    cudaError_t ensure(size_t bytes) {
        if (!stream) {
            cudaError_t rc = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (rc != cudaSuccess) return rc;
        }
        if (bytes <= cap && data) return cudaSuccess;
        if (data) { cudaFree(data); data = nullptr; cap = 0; }
        cudaError_t rc = cudaMalloc(&data, bytes);
        if (rc == cudaSuccess) cap = bytes;
        return rc;
    }
};
struct RepairDrain {
    cudaStream_t s;
    ~RepairDrain() { if (s) cudaStreamSynchronize(s); }
};
// On row i of any cyclic axis the target contains an identity at
// (4*(i%4)+x,4*y+i/4). The determinant after two rank-one changes is
// affine in each change separately. Four evaluations give all p^2 tests.
template<int P>
__device__ inline int cornerDet(const unsigned char *f,const unsigned char *r,
                               int axis,int b,int c,int i,int u,int v,bool both,int lane){
    int d=lane&1,e=both?((lane>>1)&1):0;
    int a[16];
    #pragma unroll
    for(int x=0;x<4;x++){
        int j=4*(i&3)+x;
        #pragma unroll
        for(int y=0;y<4;y++){
            int k=4*y+i/4;
            int id=(i<<(8-4*axis))+(j<<(8-4*b))+(k<<(8-4*c));
            a[x*4+y]=(P+(x==y)-r[id]+d*f[u+16*b+j]*f[u+16*c+k]+e*f[v+16*b+j]*f[v+16*c+k])%P;
        }
    }
    int z=(a[0]*a[5]-a[1]*a[4])*(a[10]*a[15]-a[11]*a[14])
         -(a[0]*a[6]-a[2]*a[4])*(a[9]*a[15]-a[11]*a[13])
         +(a[0]*a[7]-a[3]*a[4])*(a[9]*a[14]-a[10]*a[13])
         +(a[1]*a[6]-a[2]*a[5])*(a[8]*a[15]-a[11]*a[12])
         -(a[1]*a[7]-a[3]*a[5])*(a[8]*a[14]-a[10]*a[12])
         +(a[2]*a[7]-a[3]*a[6])*(a[8]*a[13]-a[9]*a[12]);
    return (z+P*1024)%P;
}

// One block per start. Half a warp cooperates on one coordinate, scoring
// all 256 equations affected by simultaneous changes to two products.
template<int P,int N=15,bool Guard=false> __global__ void repair(const unsigned char * __restrict__ source, unsigned char * __restrict__ starts,
                                      int * __restrict__ scores, int sweeps, unsigned seed,const unsigned char * __restrict__ locks=nullptr,const unsigned char * __restrict__ weights=nullptr,int bonus=0,bool matched=false) {
    __shared__ unsigned char f[(N*48)];
    __shared__ unsigned char residual[4096];
    __shared__ int finalCount[8];
    const int tid=threadIdx.x, i=tid>>4, j=tid&15, lane=blockIdx.x;
    const unsigned halfMask=(tid&16)?0xffff0000u:0x0000ffffu;
    const bool coupled=N==47||(lane&1)!=0;
    const bool variant=N==47&&(lane&1)!=0;
    starts+=lane*(N*48);
    for(int h=tid;h<(N*48);h+=256) f[h]=static_cast<unsigned char>(starts[h]%P);
    __syncthreads();
    for(int h=tid;h<4096;h+=256){
        int x=h>>8, y=(h>>4)&15, z=h&15;
        int r=source[h];
        #pragma unroll 4
        for(int t=0;t<(N*48);t+=48) r-=int(f[t+x])*int(f[t+16+y])*int(f[t+32+z]);
        residual[h]=(unsigned char)((r+P*1024)%P);
    }
    __syncthreads();
    unsigned state=seed+static_cast<unsigned>(lane/2)*2654435761U;
    for(int sweep=0;sweep<sweeps;sweep++){
        state=state*1664525U+1013904223U;
        int offset=state%N, stride=(state>>8)&3;
        stride=stride==0?1:stride==1?2:stride==2?4:7;
        const bool useWeights=variant && sweep<sweeps/2;
        for(int a=0;a<3;a++){
            int axis=(a+sweep+int(state%3))%3;
            int b=(axis+1)%3, c=(axis+2)%3;
            int base=(256>>(4*axis))*i+(256>>(4*b))*j, step=256>>(4*c);
            // Control and treatment each visit all slots exactly once.
            for(int pair=0;pair<(N+1)/2;pair++){
                int u=48*((offset+stride*2*pair)%N),v=48*((offset+stride*(2*pair+1))%N);
                bool both=coupled && pair<N/2;
                int first=f[u+16*b+j], second=both?f[v+16*b+j]:0;
                bool holdU=variant && __ldg(locks+u+16*axis+i)!=0;
                bool holdV=variant && both && __ldg(locks+v+16*axis+i)!=0;
                int votes[P*P]={};
                if((first|second)!=0){
                    const unsigned char* fu=f+u+16*c;
                    const unsigned char* fv=f+v+16*c;
                    if constexpr(P==3){
                        #pragma unroll 4
                        for(int k=0;k<16;k++){
                            int x=mulModSmall<3>(first,fu[k]), y=mulModSmall<3>(second,fv[k]);
                            if((x|y)==0)continue;
                            int idx=base+k*step;
                            int r=residual[idx];
                            int w=useWeights?int(__ldg(weights+idx)):1;
                            int dx2=x?(3-x):0;
                            int r0=r;
                            int r1=subModSmall<3>(r0,y);
                            int r2=subModSmall<3>(r1,y);
                            votes[0]+=(r0==0)?w:0; votes[1]+=(r1==0)?w:0; votes[2]+=(r2==0)?w:0;
                            votes[3]+=(r0==x)?w:0; votes[4]+=(r1==x)?w:0; votes[5]+=(r2==x)?w:0;
                            votes[6]+=(r0==dx2)?w:0; votes[7]+=(r1==dx2)?w:0; votes[8]+=(r2==dx2)?w:0;
                        }
                    }else{
                        #pragma unroll 1
                        for(int k=0;k<16;k++){
                            int x=mulModSmall<P>(first,fu[k]), y=mulModSmall<P>(second,fv[k]);
                            if((x|y)==0)continue;
                            int idx=base+k*step;
                            int r=residual[idx];
                            int w=useWeights?int(__ldg(weights+idx)):1;
                            int re[P];
                            re[0]=r;
                            #pragma unroll
                            for(int e=1;e<P;e++)re[e]=subModSmall<P>(re[e-1],y);
                            int dx=0;
                            #pragma unroll
                            for(int d=0;d<P;d++){
                                #pragma unroll
                                for(int e=0;e<P;e++) votes[d*P+e]+=(re[e]==dx)?w:0;
                                dx=addModSmall<P>(dx,x);
                            }
                        }
                    }
                }
                [[maybe_unused]] int t0=0,t1=0,t2=0,t3=0;
                if constexpr(Guard){
                    if(variant||matched){
                        __syncwarp();
                        int z=j<4?cornerDet<P>(f,residual,axis,b,c,i,u,v,both,j):0;
                        t0=__shfl_sync(0xffffffff,z,0,16);
                        t1=__shfl_sync(0xffffffff,z,1,16)-t0;
                        t2=__shfl_sync(0xffffffff,z,2,16)-t0;
                        t3=__shfl_sync(0xffffffff,z,3,16)-t0-t1-t2;
                        __syncwarp();
                    }
                }
                int win=-1,du=0,dv=0;
                #pragma unroll
                for(int n=0;n<P*P;n++){
                    int value=halfWarpReduceAdd(halfMask,votes[n]);
                    if constexpr(Guard){
                        int det=t0+t1*(n/P)+t2*(n%P)+t3*(n/P)*(n%P);
                        if(det%P!=0)value+=bonus;
                    }
                    if(value>win && (!holdU||n/P==0) && (!holdV||n%P==0)){win=value;du=n/P;dv=n%P;}
                }
                if(!both)dv=0;
                if(j==0){
                    if(du)f[u+16*axis+i]=addModSmall<P>(f[u+16*axis+i],du);
                    if(both && dv)f[v+16*axis+i]=addModSmall<P>(f[v+16*axis+i],dv);
                }
                int duf=mulModSmall<P>(du,first), dvs=mulModSmall<P>(dv,second);
                if((duf|dvs)!=0){
                    const unsigned char* fu=f+u+16*c;
                    const unsigned char* fv=f+v+16*c;
                    #pragma unroll 4
                    for(int k=0;k<16;k++){
                        int id=base+k*step;
                        int ch=mulModSmall<P>(duf,fu[k])+mulModSmall<P>(dvs,fv[k]);
                        int r=int(residual[id])-ch;
                        if(r<0)r+=P;
                        if(r<0)r+=P;
                        residual[id]=(unsigned char)r;
                    }
                }
                // The single-coordinate control visits the second product
                // after committing the first update to its own residual row.
                if(!coupled && pair<N/2){
                    int count[P]={};
                    int scale=f[v+16*b+j];
                    if(scale!=0){
                        const unsigned char* fv=f+v+16*c;
                        #pragma unroll 4
                        for(int k=0;k<16;k++){
                            int x=mulModSmall<P>(scale,fv[k]);
                            int r=residual[base+k*step];
                            int dx=0;
                            #pragma unroll
                            for(int d=0;d<P;d++){count[d]+=(dx==r);dx=addModSmall<P>(dx,x);}
                        }
                    }else{
                        #pragma unroll 4
                        for(int k=0;k<16;k++){
                            int z=(residual[base+k*step]==0);
                            #pragma unroll
                            for(int d=0;d<P;d++)count[d]+=z;
                        }
                    }
                    win=-1;dv=0;
                    #pragma unroll
                    for(int d=0;d<P;d++){
                        int value=halfWarpReduceAdd(halfMask,count[d]);
                        if(value>win){win=value;dv=d;}
                    }
                    if(j==0 && dv)f[v+16*axis+i]=addModSmall<P>(f[v+16*axis+i],dv);
                    int dvs2=mulModSmall<P>(dv,scale);
                    if(dvs2!=0){
                        const unsigned char* fv=f+v+16*c;
                        #pragma unroll 4
                        for(int k=0;k<16;k++){
                            int id=base+k*step;
                            int r=int(residual[id])-mulModSmall<P>(dvs2,fv[k]);
                            residual[id]=(unsigned char)(r<0?r+P:r);
                        }
                    }
                }
            }
            // Until the axis changes each thread exclusively owns its 16
            // entries. The other two legs stay read-only during this phase.
            __syncthreads();
        }
    }
    for(int h=tid;h<(N*48);h+=256)starts[h]=f[h];
    int n=0;
    for(int h=tid;h<4096;h+=256)n+=residual[h]!=0;
    if constexpr(Guard){
        // Encode the final count separately from Hamming loss, in both
        // arms. Each slice is owned by a different thread.
        if(tid<48){
            int axis=tid/16;
            if(cornerDet<P>(f,residual,axis,(axis+1)%3,(axis+2)%3,tid%16,0,0,false,0)==0)n+=4097;
        }
    }
    n=warpReduceAdd(n);
    if((tid&31)==0)finalCount[tid>>5]=n;
    __syncthreads();
    if(tid==0){
        int total=0;
        #pragma unroll
        for(int k=0;k<8;k++)total+=finalCount[k];
        scores[lane]=total;
    }
}
}

extern "C" EXPORT int rank_pair_repair(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed) {
    if(count<=0||count>4096||(count&1)||sweeps<=0||sweeps>32||(p!=3&&p!=5))return -1;
    static std::mutex gate;
    static std::map<int,PersistentBuf> bufs;
    std::lock_guard<std::mutex> lock(gate);
    #define CHECK(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    int device;
    CHECK(cudaGetDevice(&device));
    PersistentBuf &buf=bufs[device];
    size_t size=size_t(count)*720;
    CHECK(buf.ensure(4096+size+count*sizeof(int)));
    RepairDrain drain{buf.stream};
    unsigned char *f=buf.data+4096;
    int *cost=reinterpret_cast<int*>(f+size);
    CHECK(cudaMemcpyAsync(buf.data,source,4096,cudaMemcpyHostToDevice,buf.stream));
    CHECK(cudaMemcpyAsync(f,starts,size,cudaMemcpyHostToDevice,buf.stream));
    if(p==3)repair<3><<<count,256,0,buf.stream>>>(buf.data,f,cost,sweeps,seed);
    else repair<5><<<count,256,0,buf.stream>>>(buf.data,f,cost,sweeps,seed);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(starts,f,size,cudaMemcpyDeviceToHost,buf.stream));
    CHECK(cudaMemcpyAsync(scores,cost,count*sizeof(int),cudaMemcpyDeviceToHost,buf.stream));
    CHECK(cudaStreamSynchronize(buf.stream));
    drain.s=nullptr;
    #undef CHECK
    return 0;
}
// Each r supplies 21 alternating matrix products. Test the rank of
// their images on a projective q. Packed ternary vectors use 2 bytes.
namespace {
__device__ inline int add3v(int a,int b){
    int u=a&255,v=a>>8,x=b&255,y=b>>8;
    int mask=~(x|y),none=~(u|v);
    return (u&mask)|(x&none)|(v&y)|(((v&mask)|(y&none)|(u&x))<<8);
}
__device__ inline int neg3v(int a){return ((a&255)<<8)|(a>>8);}
__global__ void comm3rank(const int *data,const int *dirs,unsigned char *out,int n){
    int j=threadIdx.x+blockIdx.x*blockDim.x;
    if(j>=n)return;
    int q=dirs[j],qn=neg3v(q),piv[8]={},rank=0;
    const int *a=data+blockIdx.y*168;
    for(int pair=0;pair<21&&rank<8;pair++){
        int x=0;
        #pragma unroll
        for(int k=0;k<8;k++){
            int row=a[pair*8+k];
            int v=(9+__popc(row&q)-__popc(row&qn))%3;
            if(v)x|=1<<(k+(v-1)*8);
        }
        while(x){
            int b=__ffs((x&255)|(x>>8))-1;
            bool pos=(x>>b)&1;
            if(!piv[b]){piv[b]=pos?x:neg3v(x);rank++;break;}
            x=add3v(x,pos?neg3v(piv[b]):piv[b]);
        }
    }
    out[blockIdx.y*n+j]=rank;
}
}
extern "C" EXPORT int rank_comm3(int *data,int *dirs,unsigned char *out,int m,int n){
    if(m<=0||m>3280||n<=0||n>3280)return -1;
    static std::mutex gate;
    static std::map<int,PersistentBuf> bufs;
    std::lock_guard<std::mutex> lock(gate);
    #ifndef CHECK
    #define CHECK(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    #endif
    int device;
    CHECK(cudaGetDevice(&device));
    PersistentBuf &buf=bufs[device];
    int ds=m*168*sizeof(int),qs=n*sizeof(int);
    CHECK(buf.ensure((size_t)ds+qs+(size_t)m*n));
    RepairDrain drain{buf.stream};
    CHECK(cudaMemcpyAsync(buf.data,data,ds,cudaMemcpyHostToDevice,buf.stream));
    CHECK(cudaMemcpyAsync(buf.data+ds,dirs,qs,cudaMemcpyHostToDevice,buf.stream));
    comm3rank<<<dim3((n+127)/128,m),128,0,buf.stream>>>(reinterpret_cast<int*>(buf.data),reinterpret_cast<int*>(buf.data+ds),buf.data+ds+qs,n);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(out,buf.data+ds+qs,(size_t)m*n,cudaMemcpyDeviceToHost,buf.stream));
    CHECK(cudaStreamSynchronize(buf.stream));
    drain.s=nullptr;
    return 0;
}
// Three independent warp reductions on the residual of a full 47-product batch.
// The ranks fit in five bits each. No projection of the 256 columns is used.
template<int P>
__global__ void defectRanks47(const unsigned char *target,const unsigned char *data,int *out){
    __shared__ unsigned char mat[3][16][256];
    __shared__ int ranks[3];
    int lane=threadIdx.x&31,a=threadIdx.x>>5;
    const unsigned char *f=data+2256*blockIdx.x;
    for(int j=threadIdx.x;j<4096;j+=96){
        int x=j>>8,y=(j>>4)&15,z=j&15;
        int s=0;
        #pragma unroll 4
        for(int t=0;t<47;t++)
            s+=int(f[t*48+x])*f[t*48+16+y]*f[t*48+32+z];
        int r=(int(target[j])+P-s%P)%P;
        mat[0][x][16*y+z]=r;
        mat[1][y][16*z+x]=r;
        mat[2][z][16*x+y]=r;
    }
    __syncthreads();
    int rank=0;
    for(int i=0;i<16;i++){
        unsigned char *pivot=mat[a][i];
        int col=-1;
        #pragma unroll
        for(int t=0;t<256;t+=32){
            unsigned active=__ballot_sync(0xffffffff,pivot[t+lane]!=0);
            if(active){col=t+__ffs(active)-1;break;}
        }
        if(col<0)continue;
        rank++;
        int d=pivot[col];
        for(int h=i+1;h<16;h++){
            auto row=mat[a][h];
            int w=row[col];
            __syncwarp();
            if(w!=0){
                #pragma unroll
                for(int k=lane;k<256;k+=32)
                    row[k]=(d*int(row[k])+(P-w)*int(pivot[k]))%P;
            }
        }
        __syncwarp();
    }
    if(lane==0)ranks[a]=rank;
    __syncthreads();
    if(threadIdx.x==0)out[blockIdx.x]=ranks[0]+32*ranks[1]+1024*ranks[2];
}
static int runFree47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights,int bonus,bool matched=false,int *modes=nullptr){
    if(count<=0||count>4096||(count&1)||sweeps<=0||sweeps>32||(p!=3&&p!=5))return -1;
    static std::mutex gate;
    static std::map<int,PersistentBuf> bufs;
    std::lock_guard<std::mutex> lock(gate);
    #define TRY47(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    int device;
    TRY47(cudaGetDevice(&device));
    PersistentBuf &buf=bufs[device];
    size_t size=size_t(count)*2256;
    TRY47(buf.ensure(8192+2256+size+count*sizeof(int)));
    RepairDrain drain{buf.stream};
    unsigned char *w=buf.data+4096,*l=w+4096,*f=l+2256;
    int *cost=reinterpret_cast<int*>(f+size);
    TRY47(cudaMemcpyAsync(buf.data,source,4096,cudaMemcpyHostToDevice,buf.stream));
    TRY47(cudaMemcpyAsync(w,weights,4096,cudaMemcpyHostToDevice,buf.stream));
    TRY47(cudaMemcpyAsync(l,locks,2256,cudaMemcpyHostToDevice,buf.stream));
    TRY47(cudaMemcpyAsync(f,starts,size,cudaMemcpyHostToDevice,buf.stream));
    if(bonus>0){
        if(p==3)repair<3,47,true><<<count,256,0,buf.stream>>>(buf.data,f,cost,sweeps,seed,l,w,bonus,matched);
        else repair<5,47,true><<<count,256,0,buf.stream>>>(buf.data,f,cost,sweeps,seed,l,w,bonus,matched);
    }
    else if(p==3)repair<3,47><<<count,256,0,buf.stream>>>(buf.data,f,cost,sweeps,seed,l,w);
    else repair<5,47><<<count,256,0,buf.stream>>>(buf.data,f,cost,sweeps,seed,l,w);
    TRY47(cudaGetLastError());
    TRY47(cudaMemcpyAsync(starts,f,size,cudaMemcpyDeviceToHost,buf.stream));
    TRY47(cudaMemcpyAsync(scores,cost,count*sizeof(int),cudaMemcpyDeviceToHost,buf.stream));
    if(modes){
        if(p==3)defectRanks47<3><<<count,96,0,buf.stream>>>(buf.data,f,cost);
        else defectRanks47<5><<<count,96,0,buf.stream>>>(buf.data,f,cost);
        TRY47(cudaGetLastError());
        TRY47(cudaMemcpyAsync(modes,cost,count*sizeof(int),cudaMemcpyDeviceToHost,buf.stream));
    }
    TRY47(cudaStreamSynchronize(buf.stream));
    drain.s=nullptr;
    #undef TRY47
    return 0;
}
extern "C" EXPORT int rank_modes47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights,int bonus,int matched,int *modes){
    if(bonus<1||bonus>256||!modes)return -1;
    return runFree47(source,starts,scores,p,count,sweeps,seed,locks,weights,bonus,matched!=0,modes);
}
extern "C" EXPORT int rank_free47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights){
    return runFree47(source,starts,scores,p,count,sweeps,seed,locks,weights,0);
}
extern "C" EXPORT int rank_corner47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights,int bonus){
    if(bonus<1||bonus>256)return -1;
    return runFree47(source,starts,scores,p,count,sweeps,seed,locks,weights,bonus);
}
// Both sides protect the same determinant blocks. Locks still apply
// only on the perturbed treatment side.
extern "C" EXPORT int rank_matched47(unsigned char *source,unsigned char *starts,
    int *scores,int p,int count,int sweeps,unsigned seed,unsigned char *locks,unsigned char *weights,int bonus){
    if(bonus<1||bonus>256)return -1;
    return runFree47(source,starts,scores,p,count,sweeps,seed,locks,weights,bonus,true);
}
// Half a warp row-reduces one exact 16 x 16 matrix. The shift table
// encodes zero, one or two rank-one donors with independent coefficients.
namespace {
template<int P> __global__ void rankShifts(const unsigned char *data,const int *codes,int n,unsigned char *ranks){
    int row=threadIdx.x&15,slot=(threadIdx.x+blockIdx.x*blockDim.x)/16;
    if(slot>=n)return;
    unsigned mask=0xffffu<<((threadIdx.x&16)?16:0);
    int code=codes[slot];
    int x=code&63,y=(code>>6)&63,a=(code>>12)&7,b=(code>>15)&7;
    int v[16];
    #pragma unroll
    for(int k=0;k<16;k++){
        int i=16*row+k;
        v[k]=(data[i]+a*data[256*x+i]+b*data[256*y+i])%P;
    }
    bool used=false;
    int rank=0;
    #pragma unroll 1
    for(int j=0;j<16;j++){
        unsigned active=__ballot_sync(mask,!used && v[j]!=0);
        if((active&mask)==0)continue;
        int pick=(__ffs(active&mask)-1)&15;
        int pivot=__shfl_sync(mask,v[j],pick,16);
        int mult=v[j];
        used|=row==pick;
        // Multiplying by an invertible pivot avoids field division.
        #pragma unroll
        for(int k=0;k<16;k++){
            int w=__shfl_sync(mask,v[k],pick,16);
            if(!used&&k>j)v[k]=(pivot*v[k]+P*P-mult*w)%P;
        }
        rank++;
    }
    if(row==0)ranks[slot]=rank;
}
}
extern "C" EXPORT int rank_shifts(unsigned char *data,int *codes,int n,int prime,unsigned char *ranks){
    if(n<=0||n>65536||(prime!=3&&prime!=5&&prime!=7))return -1;
    static std::mutex gate;
    static std::map<int,PersistentBuf> bufs;
    std::lock_guard<std::mutex> lock(gate);
    #define TRYSHIFT(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    int device;
    TRYSHIFT(cudaGetDevice(&device));
    PersistentBuf &buf=bufs[device];
    TRYSHIFT(buf.ensure(48*256+(size_t)5*n));
    RepairDrain drain{buf.stream};
    int *c=reinterpret_cast<int*>(buf.data+48*256);
    unsigned char *o=buf.data+48*256+4*n;
    TRYSHIFT(cudaMemcpyAsync(buf.data,data,48*256,cudaMemcpyHostToDevice,buf.stream));
    TRYSHIFT(cudaMemcpyAsync(c,codes,(size_t)4*n,cudaMemcpyHostToDevice,buf.stream));
    if(prime==3)rankShifts<3><<<(n+7)/8,128,0,buf.stream>>>(buf.data,c,n,o);
    else if(prime==5)rankShifts<5><<<(n+7)/8,128,0,buf.stream>>>(buf.data,c,n,o);
    else rankShifts<7><<<(n+7)/8,128,0,buf.stream>>>(buf.data,c,n,o);
    TRYSHIFT(cudaGetLastError());
    TRYSHIFT(cudaMemcpyAsync(ranks,o,n,cudaMemcpyDeviceToHost,buf.stream));
    TRYSHIFT(cudaStreamSynchronize(buf.stream));
    drain.s=nullptr;
    #undef TRYSHIFT
    return 0;
}
// One block per ternary parent. Each thread tests a different deletion
// set. A 64-bit mask holds a full 8x8 row of a tensor flattening.
namespace {
struct Tri64 {unsigned long long a,b;};
__device__ inline Tri64 plus64(Tri64 x,Tri64 y){
    auto a=~(x.a|x.b),b=~(y.a|y.b);
    return {(x.a&b)|(y.a&a)|(x.b&y.b),(x.b&b)|(y.b&a)|(x.a&y.a)};
}
__device__ inline Tri64 scale64(Tri64 x,int d){
    return d==0?Tri64{0,0}:d==1?x:Tri64{x.b,x.a};
}
__global__ void tail3(const float *starts,const unsigned char *target,unsigned *result){
    __shared__ Tri64 outer[3][15],err[3][8];
    __shared__ unsigned best[2],flags[4];
    const int tid=threadIdx.x;
    const float *x=starts+blockIdx.x*360;
    if(tid<2)best[tid]=0xffffffffu;
    if(tid<4)flags[tid]=0;
    if(tid<45){
        int a=tid/15,t=tid%15;
        int b=t*24+8*((a+1)%3),c=t*24+8*((a+2)%3);
        Tri64 v={0,0};
        for(int k=0;k<64;k++){
            int z=int(x[b+k/8])*int(x[c+k%8])%3;
            v.a|=static_cast<unsigned long long>(z==1)<<k;
            v.b|=static_cast<unsigned long long>(z==2)<<k;
        }
        outer[a][t]=v;
    }
    __syncthreads();
    if(tid<24){
        int a=tid/8,i=tid%8;
        Tri64 v={0,0};
        for(int k=0;k<64;k++){
            int j=(i<<(6-3*a))+((k/8)<<(6-3*((a+1)%3)))+((k%8)<<(6-3*((a+2)%3)));
            v.a|=static_cast<unsigned long long>(target[j]==1)<<k;
            v.b|=static_cast<unsigned long long>(target[j]==2)<<k;
        }
        for(int t=0;t<15;t++)v=plus64(v,scale64(outer[a][t],(3-int(x[24*t+8*a+i]))%3));
        err[a][i]=v;
    }
    __syncthreads();
    if(tid<120){
        int u=tid,v=-1;
        if(tid>=15){v=tid-15;u=1;while(v>=u){v-=u;u++;}}
        int sum=0,largest=0;
        for(int a=0;a<3;a++){
            Tri64 rows[8];
            #pragma unroll
            for(int j=0;j<8;j++){
                Tri64 r=plus64(err[a][j],scale64(outer[a][u],int(x[24*u+8*a+j])));
                if(v>=0)r=plus64(r,scale64(outer[a][v],int(x[24*v+8*a+j])));
                rows[j]=r;
            }
            int rank=0;
            #pragma unroll
            for(int j=0;j<8;j++){
                Tri64 r=rows[j];
                auto nz=r.a|r.b;
                if(!nz)continue;
                rank++;
                auto bit=nz&(-nz);
                Tri64 pivot=scale64(r,(r.a&bit)?2:1);
                #pragma unroll
                for(int k=j+1;k<8;k++){
                    int d=(rows[k].a&bit)?1:(rows[k].b&bit)?2:0;
                    rows[k]=plus64(rows[k],scale64(pivot,d));
                }
            }
            sum+=rank;largest=max(rank,largest);
        }
        atomicMin(&best[tid>=15],unsigned(sum*256+tid));
        if(largest<=(tid<15?1:2))atomicOr(&flags[tid/32],1u<<(tid%32));
    }
    __syncthreads();
    if(tid<6)result[6*blockIdx.x+tid]=tid<2?best[tid]:flags[tid-2];
}
}
extern "C" EXPORT int rank_tail3(float *starts,unsigned char *target,int n,unsigned *result){
    if(n<=0||n>65536)return -1;
    static std::mutex gate;
    static std::map<int,PersistentBuf> bufs;
    std::lock_guard<std::mutex> lock(gate);
    #define TRYT(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    int device;
    TRYT(cudaGetDevice(&device));
    PersistentBuf &buf=bufs[device];
    size_t bytes=(size_t)n*360*sizeof(float);
    TRYT(buf.ensure(bytes+512+(size_t)24*n));
    RepairDrain drain{buf.stream};
    auto out=reinterpret_cast<unsigned*>(buf.data+bytes+512);
    TRYT(cudaMemcpyAsync(buf.data,starts,bytes,cudaMemcpyHostToDevice,buf.stream));
    TRYT(cudaMemcpyAsync(buf.data+bytes,target,512,cudaMemcpyHostToDevice,buf.stream));
    tail3<<<n,128,0,buf.stream>>>(reinterpret_cast<float*>(buf.data),buf.data+bytes,out);
    TRYT(cudaGetLastError());
    TRYT(cudaMemcpyAsync(result,out,(size_t)n*24,cudaMemcpyDeviceToHost,buf.stream));
    TRYT(cudaStreamSynchronize(buf.stream));
    drain.s=nullptr;
    #undef TRYT
    return 0;
}

// Meet in the middle over the two halves of a ternary 4x4 contraction.
// Entry i of a mask is one product. Opposite signs cancel on addition.
namespace {
struct Signed47 { unsigned long long pos,neg; };
__global__ void halfWords47(const unsigned char *f,Signed47 *table){
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    if(z>=6561)return;
    int half=blockIdx.y,off=16*(half/2)+8*(half%2);
    int d[8],q=z;
    #pragma unroll
    for(int j=0;j<8;j++){d[j]=q%3;q/=3;}
    unsigned long long pos=0,neg=0;
    for(int t=0;t<47;t++){
        int sum=0;
        #pragma unroll
        for(int j=0;j<8;j++)sum+=d[j]*f[t*48+off+j];
        if(sum%3==1)pos|=1ULL<<t;
        if(sum%3==2)neg|=1ULL<<t;
    }
    table[half*6561+z]={pos,neg};
}
__device__ int contractionRank47(int q){
    unsigned basis[4]={};int rank=0;
    for(int row=0;row<4;row++){
        int x=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            int v=q%3;q/=3;
            if(v)x|=1<<(j+8*(v-1));
        }
        while(x){
            int j=__ffs((x|(x>>8))&15)-1;
            bool plus=(x>>j)&1;
            if(!basis[j]){basis[j]=plus?x:neg3v(x);rank++;break;}
            x=add3v(x,plus?neg3v(basis[j]):basis[j]);
        }
    }
    return rank;
}
__global__ void scanWords47(const Signed47 *data,const int *unit,int *out){
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t>=21523360)return;
    int a=blockIdx.y;
    int x=t<3280?0:unit[(t-3280)/6561],y=t<3280?unit[t]:(t-3280)%6561;
    const Signed47 l=data[2*a*6561+x],r=data[(2*a+1)*6561+y];
    int support=__popcll((l.pos|l.neg|r.pos|r.neg)&~((l.pos&r.neg)|(l.neg&r.pos)));
    if(support>=16)return;
    int id=x+y*6561;
    int rank=contractionRank47(id),shortage=4*rank-support;
    if(shortage>0){
        atomicAdd(out+8*a+rank,1);
        atomicMax(out+8*a,(shortage<<26)|id);
    }
}
}
extern "C" EXPORT int rank_support47(unsigned char *terms,int *unit,int *out){
    static std::mutex gate;
    static std::map<int,PersistentBuf> bufs;
    std::lock_guard<std::mutex> lock(gate);
    #define SUPPORT(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    int device;
    SUPPORT(cudaGetDevice(&device));
    PersistentBuf &buf=bufs[device];
    const size_t bytes=6*6561*sizeof(Signed47);
    SUPPORT(buf.ensure(bytes+2256+(3280+24)*sizeof(int)));
    RepairDrain drain{buf.stream};
    auto table=reinterpret_cast<Signed47*>(buf.data);
    unsigned char *f=buf.data+bytes;
    int *directions=reinterpret_cast<int*>(f+2256);
    int *results=directions+3280;
    SUPPORT(cudaMemcpyAsync(f,terms,2256,cudaMemcpyHostToDevice,buf.stream));
    SUPPORT(cudaMemcpyAsync(directions,unit,3280*sizeof(int),cudaMemcpyHostToDevice,buf.stream));
    SUPPORT(cudaMemsetAsync(results,0,24*sizeof(int),buf.stream));
    halfWords47<<<dim3((6561+255)/256,6),256,0,buf.stream>>>(f,table);
    SUPPORT(cudaGetLastError());
    scanWords47<<<dim3((21523360+255)/256,3),256,0,buf.stream>>>(table,directions,results);
    SUPPORT(cudaGetLastError());
    SUPPORT(cudaMemcpyAsync(out,results,24*sizeof(int),cudaMemcpyDeviceToHost,buf.stream));
    SUPPORT(cudaStreamSynchronize(buf.stream));
    drain.s=nullptr;
    #undef SUPPORT
    return 0;
}

// Gather the weakest contractions of each mode, including those one
// product above the lower bound. IDs are projective base-three vectors.
namespace {
constexpr int watchCap=4096, watchBase=43046721;
__global__ void collect47(const Signed47 *data,const int *unit,int *out){
    int t=blockDim.x*blockIdx.x+threadIdx.x;
    if(t>=21523360)return;
    int a=blockIdx.y;
    int x=t<3280?0:unit[(t-3280)/6561],y=t<3280?unit[t]:(t-3280)%6561;
    const Signed47 l=data[2*a*6561+x],r=data[(2*a+1)*6561+y];
    int support=__popcll((l.pos|l.neg|r.pos|r.neg)&~((l.pos&r.neg)|(l.neg&r.pos)));
    if(support>17)return;
    int id=x+y*6561,gap=4*contractionRank47(id)-support;
    if(gap>=-1){
        int slot=atomicAdd(out+a,1);
        if(slot<watchCap)out[3+a*watchCap+slot]=(gap+1)*watchBase+id;
    }
}
// Score one signed change in each group of eight threads. Every step
// updates the full residual and all watched codewords exactly.
__global__ void watch47(const unsigned char *target,unsigned char *starts,const int *list,
                        int *out,unsigned seed,int strength,int steps){
    __shared__ unsigned char f[2256],e[4096],words[384][47],dir[384][16];
    __shared__ int gap[384],choices[32],pick;
    int tid=threadIdx.x,lane=blockIdx.x;
    starts+=lane*2256;
    for(int i=tid;i<2256;i+=256)f[i]=starts[i];
    __syncthreads();
    for(int i=tid;i<4096;i+=256){
        int z=target[i]+3*256;
        for(int t=0;t<2256;t+=48)z-=f[t+i/256]*f[t+16+(i/16)%16]*f[t+32+i%16];
        e[i]=z%3;
    }
    for(int s=tid;s<384;s+=256){
        int id=list[s],val=id;
        for(int i=0;i<16;i++){dir[s][i]=val%3;val/=3;}
        int deficit=4*contractionRank47(id);
        for(int t=0;t<47;t++){
            int z=0;
            for(int i=0;i<16;i++)z+=dir[s][i]*f[t*48+16*(s/128)+i];
            words[s][t]=z%3;
            deficit-=z%3!=0;
        }
        gap[s]=deficit;
    }
    __syncthreads();
    int factor=(lane&1)?(strength<0?1:strength):0;
    int scale=strength<0?-strength:1;
    unsigned state=seed+2654435761u*unsigned(lane/2);
    state=1664525u*state+1013904223u;
    int start=state%141;
    for(int step=0;step<steps;step++){
        int leg=(start+step*53)%141;
        int a=leg%3,b=(a+1)%3,c=(a+2)%3,t=leg/3,base=t*48;
        int h=tid/8,i=h/2,d=h%2+1,j=tid%8;
        int gain=0;
        for(int k=j;k<256;k+=8){
            int pos=(i<<(8-4*a))+((k/16)<<(8-4*b))+((k%16)<<(8-4*c));
            int change=f[base+16*b+k/16]*f[base+16*c+k%16]*d;
            gain+=int(e[pos]!=0)-int((e[pos]+9-change)%3!=0);
        }
        if(j==0){
            int old=cornerDet<3>(f,e,a,b,c,i,base,0,false,0);
            int add=cornerDet<3>(f,e,a,b,c,i,base,0,false,1);
            int now=(old+(add-old)*d)%3;
            gain+=128*(int(now!=0)-int(old!=0));
        }
        gain*=scale;
        if(factor)for(int s=128*a+j;s<128*(a+1);s+=8){
            int prev=words[s][t],next=(prev+d*dir[s][i])%3;
            int cur=gap[s],after=cur+int(prev!=0)-int(next!=0);
            gain+=factor*(max(0,cur)-max(0,after));
        }
        for(int l=4;l>0;l/=2)gain+=__shfl_xor_sync(0xffffffff,gain,l,8);
        state=1664525u*state+1013904223u;
        if(j==0)choices[h]=gain*1024+int((state+h*71u)%32)*32+h;
        __syncthreads();
        if(tid==0){
            int best=0;
            for(int k=0;k<32;k++)best=max(best,choices[k]);
            pick=best>=1024?best%32:-1;
        }
        __syncthreads();
        if(pick>=0){
            int row=pick/2,inc=1+pick%2;
            int pos=(row<<(8-4*a))+((tid/16)<<(8-4*b))+((tid%16)<<(8-4*c));
            int change=f[base+16*b+tid/16]*f[base+16*c+tid%16]*inc;
            e[pos]=(e[pos]+9-change)%3;
            if(tid==0)f[base+16*a+row]=(f[base+16*a+row]+inc)%3;
            if(tid<128){
                int s=a*128+tid,prev=words[s][t],next=(prev+inc*dir[s][row])%3;
                words[s][t]=next;
                gap[s]+=int(prev!=0)-int(next!=0);
            }
        }
        __syncthreads();
    }
    for(int i=tid;i<2256;i+=256)starts[i]=f[i];
    int bad=0,pen=0;
    if(tid<48){
        int axis=tid/16;
        if(cornerDet<3>(f,e,axis,(axis+1)%3,(axis+2)%3,tid%16,0,0,false,0)==0)bad+=4097;
    }
    for(int i=tid;i<4096;i+=256)bad+=e[i]!=0;
    for(int i=tid;i<384;i+=256)pen+=max(0,gap[i]);
    for(int l=16;l>0;l/=2){
        bad+=__shfl_xor_sync(0xffffffff,bad,l);
        pen+=__shfl_xor_sync(0xffffffff,pen,l);
    }
    if(tid%32==0){atomicAdd(out+2*lane,bad);atomicAdd(out+2*lane+1,pen);}
}
}
extern "C" EXPORT int rank_watch47(unsigned char *parent,int *unit,unsigned char *target,
    unsigned char *starts,int count,int *selected,int *scores,unsigned seed,int strength,int steps){
    if(count<2||count>4096||count%2||strength< -256||strength>256||steps<1||steps>1024)return -1;
    static std::mutex gate;
    static std::map<int,PersistentBuf> bufs;
    std::lock_guard<std::mutex> lock(gate);
    #define WATCH(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    int device;
    WATCH(cudaGetDevice(&device));
    PersistentBuf &buf=bufs[device];
    size_t tableBytes=6*6561*sizeof(Signed47);
    int bytes=4*(3+3*watchCap);
    size_t work=tableBytes+2256+4*3280+bytes;
    size_t lanes=4096+(size_t)2256*count+4*384+(size_t)8*count;
    WATCH(buf.ensure(work>lanes?work:lanes));
    RepairDrain drain{buf.stream};
    auto table=reinterpret_cast<Signed47*>(buf.data);
    auto terms=buf.data+tableBytes;
    auto codes=reinterpret_cast<int*>(terms+2256);
    auto raw=codes+3280;
    WATCH(cudaMemcpyAsync(terms,parent,2256,cudaMemcpyHostToDevice,buf.stream));
    WATCH(cudaMemcpyAsync(codes,unit,3280*4,cudaMemcpyHostToDevice,buf.stream));
    WATCH(cudaMemsetAsync(raw,0,12,buf.stream));
    halfWords47<<<dim3((6561+255)/256,6),256,0,buf.stream>>>(terms,table);
    WATCH(cudaGetLastError());
    collect47<<<dim3((21523360+255)/256,3),256,0,buf.stream>>>(table,codes,raw);
    WATCH(cudaGetLastError());
    int host[3+3*watchCap];
    WATCH(cudaMemcpyAsync(host,raw,bytes,cudaMemcpyDeviceToHost,buf.stream));
    WATCH(cudaStreamSynchronize(buf.stream));
    for(int a=0;a<3;a++){
        int *line=host+3+a*watchCap;
        int n=host[a]>watchCap?watchCap:host[a];
        std::sort(line,line+n);
        for(int i=0;i<128;i++)selected[a*128+i]=i<n?line[n-1-i]%watchBase:0;
    }
    auto f=buf.data+4096;
    auto list=reinterpret_cast<int*>(f+(size_t)count*2256);
    auto out=list+384;
    WATCH(cudaMemcpyAsync(buf.data,target,4096,cudaMemcpyHostToDevice,buf.stream));
    WATCH(cudaMemcpyAsync(f,starts,(size_t)count*2256,cudaMemcpyHostToDevice,buf.stream));
    WATCH(cudaMemcpyAsync(list,selected,384*4,cudaMemcpyHostToDevice,buf.stream));
    WATCH(cudaMemsetAsync(out,0,(size_t)8*count,buf.stream));
    watch47<<<count,256,0,buf.stream>>>(buf.data,f,list,out,seed,strength,steps);
    WATCH(cudaGetLastError());
    WATCH(cudaMemcpyAsync(starts,f,(size_t)count*2256,cudaMemcpyDeviceToHost,buf.stream));
    WATCH(cudaMemcpyAsync(scores,out,(size_t)count*8,cudaMemcpyDeviceToHost,buf.stream));
    WATCH(cudaStreamSynchronize(buf.stream));
    drain.s=nullptr;
    #undef WATCH
    return 0;
}





// If d independent slices admit r products, the slice space is spanned
// by matrices of rank <= r-d+1. Enumerate projective directions once.
namespace {
template<int P>
__device__ __forceinline__ int invSmallP(int a) {
    if constexpr (P == 3) return a;
    else if constexpr (P == 5) return a == 2 ? 3 : a == 3 ? 2 : a;
    else { // P == 7
        constexpr int tbl[7] = {0, 1, 4, 5, 2, 3, 6};
        return tbl[a];
    }
}
template<int P>
__global__ void sliceLines(const unsigned char* __restrict__ input,int* __restrict__ output){
    int task=blockIdx.y;
    auto data=input+1004*task;
    int d=data[0],rows=data[1],cols=data[2],cap=data[3];
    int* dst=output+257*task;
    __shared__ unsigned char cube[1000];
    for(int j=threadIdx.x;j<d*rows*cols;j+=blockDim.x)cube[j]=data[4+j];
    __syncthreads();
    int limit=0;
    for(int i=0;i<d;i++)limit=limit*P+1;
    // Pack up to 3 basis rows (10 cols x 3 bits = 30 bits each) into 3 uint32_t registers -> 0 B stack frame!
    for(int id=blockIdx.x*blockDim.x+threadIdx.x;id<limit;id+=blockDim.x*gridDim.x){
        int n=id,power=1;
        while(n>=power){n-=power;power*=P;}
        int code=power+n;
        unsigned basis0=0,basis1=0,basis2=0;
        int piv0=0,piv1=0,piv2=0,rank=0;
        for(int j=0;j<rows&&rank<=cap;j++){
            unsigned line=0;
            // Compute raw combination mod P per column (up to 10 cols, 3 bits each).
            int c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0,c8=0,c9=0;
            int z=code;
            for(int i=0;z;i++,z/=P){
                int v=z%P;
                if(v){
                    const unsigned char* row=cube+(i*rows+j)*cols;
                    if(cols>0)c0+=v*row[0]; if(cols>1)c1+=v*row[1]; if(cols>2)c2+=v*row[2]; if(cols>3)c3+=v*row[3]; if(cols>4)c4+=v*row[4];
                    if(cols>5)c5+=v*row[5]; if(cols>6)c6+=v*row[6]; if(cols>7)c7+=v*row[7]; if(cols>8)c8+=v*row[8]; if(cols>9)c9+=v*row[9];
                }
            }
            c0%=P; c1%=P; c2%=P; c3%=P; c4%=P; c5%=P; c6%=P; c7%=P; c8%=P; c9%=P;
            auto elim=[&](unsigned b,int pv){
                int w=(pv==0?c0:pv==1?c1:pv==2?c2:pv==3?c3:pv==4?c4:pv==5?c5:pv==6?c6:pv==7?c7:pv==8?c8:c9);
                if(!w)return;
                int f=P-w;
                c0=(c0+f*int((b>>0)&7u))%P;  c1=(c1+f*int((b>>3)&7u))%P;  c2=(c2+f*int((b>>6)&7u))%P;
                c3=(c3+f*int((b>>9)&7u))%P;  c4=(c4+f*int((b>>12)&7u))%P; c5=(c5+f*int((b>>15)&7u))%P;
                c6=(c6+f*int((b>>18)&7u))%P; c7=(c7+f*int((b>>21)&7u))%P; c8=(c8+f*int((b>>24)&7u))%P;
                c9=(c9+f*int((b>>27)&7u))%P;
            };
            if(rank>0)elim(basis0,piv0);
            if(rank>1)elim(basis1,piv1);
            if(rank>2)elim(basis2,piv2);
            int h=cols;
            if(0<cols&&c0)h=0; else if(1<cols&&c1)h=1; else if(2<cols&&c2)h=2; else if(3<cols&&c3)h=3; else if(4<cols&&c4)h=4;
            else if(5<cols&&c5)h=5; else if(6<cols&&c6)h=6; else if(7<cols&&c7)h=7; else if(8<cols&&c8)h=8; else if(9<cols&&c9)h=9;
            if(h==cols)continue;
            if(rank==cap){rank++;break;}
            int hv=(h==0?c0:h==1?c1:h==2?c2:h==3?c3:h==4?c4:h==5?c5:h==6?c6:h==7?c7:h==8?c8:c9);
            int inv=invSmallP<P>(hv);
            line=(unsigned)((c0*inv)%P)     | ((unsigned)((c1*inv)%P)<<3)  | ((unsigned)((c2*inv)%P)<<6)
               | ((unsigned)((c3*inv)%P)<<9) | ((unsigned)((c4*inv)%P)<<12) | ((unsigned)((c5*inv)%P)<<15)
               | ((unsigned)((c6*inv)%P)<<18)| ((unsigned)((c7*inv)%P)<<21) | ((unsigned)((c8*inv)%P)<<24)
               | ((unsigned)((c9*inv)%P)<<27);
            if(rank==0){basis0=line;piv0=h;}
            else if(rank==1){basis1=line;piv1=h;}
            else{basis2=line;piv2=h;}
            rank++;
        }
        if(rank<=cap){
            int idx=atomicAdd(dst,1);
            if(idx<256)dst[idx+1]=code;
        }
    }
}
}
extern "C" EXPORT int rank_slice_lines(unsigned char* input,int* output,int count,int p){
    if(!input||!output||count<1||count>128||(p!=3&&p!=5&&p!=7))return -1;
    int biggest=0;
    for(int i=0;i<count;i++){
        auto data=input+i*1004;
        for(int j=0;j<4;j++)if(data[j]<1||data[j]>(j==3?3:10))return -2;
        if(p==7&&data[0]>8)return -2;
        int n=0;
        for(int j=0;j<data[0];j++)n=n*p+1;
        if(n>biggest)biggest=n;
    }
    static std::mutex gate;
    static std::map<int,PersistentBuf> bufs;
    std::lock_guard<std::mutex> lock(gate);
    #define SLINE(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    int device;
    SLINE(cudaGetDevice(&device));
    PersistentBuf &buf=bufs[device];
    int bytes=count*1004,results=count*257*sizeof(int);
    SLINE(buf.ensure(bytes+results));
    RepairDrain drain{buf.stream};
    int* dst=reinterpret_cast<int*>(buf.data+bytes);
    SLINE(cudaMemcpyAsync(buf.data,input,bytes,cudaMemcpyHostToDevice,buf.stream));
    SLINE(cudaMemsetAsync(dst,0,results,buf.stream));
    dim3 grid(std::min(256,(biggest+127)/128),count);
    if(p==3)sliceLines<3><<<grid,128,0,buf.stream>>>(buf.data,dst);
    else if(p==5)sliceLines<5><<<grid,128,0,buf.stream>>>(buf.data,dst);
    else sliceLines<7><<<grid,128,0,buf.stream>>>(buf.data,dst);
    SLINE(cudaGetLastError());
    SLINE(cudaMemcpyAsync(output,dst,results,cudaMemcpyDeviceToHost,buf.stream));
    SLINE(cudaStreamSynchronize(buf.stream));
    drain.s=nullptr;
    #undef SLINE
    return 0;
}
