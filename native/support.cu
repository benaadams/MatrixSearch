#include "export.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <map>
#include <mutex>
using U=unsigned long long;
struct Word {U a,b;};
__device__ __forceinline__ Word plus3(Word x,Word y){
 U z=~(x.a|x.b),w=~(y.a|y.b);
 return {(x.b&y.b)|(x.a&w)|(y.a&z),(x.a&y.a)|(x.b&w)|(y.b&z)};
}
// One representative from each pair +/-Z. Balanced base 3 uses digit 1 for zero.
constexpr int D=21523360,N=6561;
__global__ void prepare(const Word* input,Word* table,int nr){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=N*2*nr)return;
 int j=id/N, a=id%N;
 Word v={0,0};
 for(int i=0;i<8;i++){
   int t=a%3;a/=3;Word w=input[16*(j/2)+8*(j%2)+i];
   if(t!=1)v=plus3(v,t==2?w:Word{w.b,w.a});
 }
 table[id]=v;
}
__global__ void initialize(unsigned char* ranks){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=D)return;
 int code=id+D+1,rank=0;
 int a[16];
 #pragma unroll
 for(int i=0;i<16;i++){a[i]=(code%3+2)%3;code/=3;}
 for(int j=0;j<4;j++){
    int s=rank;while(s<4&&a[s*4+j]==0)s++;
    if(s==4)continue;
    for(int k=j;k<4;k++){int q=a[rank*4+k];a[rank*4+k]=a[s*4+k];a[s*4+k]=q;}
    for(int i=rank+1;i<4;i++){
       int h=3-(a[rank*4+j]*a[i*4+j])%3;
       for(int l=j;l<4;l++)a[4*i+l]=(a[4*i+l]+h*a[4*rank+l])%3;
    }
    rank++;
 }
 ranks[id]=(unsigned char)rank;
}

// Record directions up to one above the support threshold. The search
// can reuse this list when editing either of the other two legs.
constexpr U mask=(1ull<<47)-1;
template<bool cache,bool shear=false>
__global__ void metrics(const Word* __restrict__ table,const unsigned char* __restrict__ ranks,int* __restrict__ results,Word* __restrict__ critical){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=D)return;
 int n=id+D+1,j=blockIdx.y;
 int q=n/N,r=n-q*N;
 const ulonglong2* t2=reinterpret_cast<const ulonglong2*>(table);
 ulonglong2 lx=__ldg(t2+(j*2*N+r)),ly=__ldg(t2+((j*2+1)*N+q));
 Word x={lx.x,lx.y},y={ly.x,ly.y};
 int w=__popcll((x.a^y.b)|(x.b^y.a)),d=4*int(__ldg(ranks+id))-w;
 // Warp-aggregate positive d counts/sums to cut global atomic traffic up to 32x.
 static_assert(D % 32 == 0, "D must be a multiple of 32 for full-warp ballot/shuffle");
 constexpr unsigned active=0xffffffffu;
 unsigned posMask=__ballot_sync(active,d>0);
 if(posMask){
    int sumD=d>0?d:0;
    #pragma unroll
    for(int off=16;off;off>>=1)sumD+=__shfl_xor_sync(active,sumD,off);
    int lead=__ffs(posMask)-1;
    if((threadIdx.x&31)==lead){
       atomicAdd(results+1506*j,__popc(posMask));
       atomicAdd(results+1506*j+1,sumD);
    }
 }
 if constexpr(cache){
    if(d>=-1){
       U bits=0;
       for(int i=0,a=n;i<16;i++,a/=3)bits|=(U)((a%3+2)%3)<<(2*i);
       int slot=atomicAdd((int*)(critical+16385*j),1);
       if(slot<16384){
          auto z=plus3(x,y);
          critical[16385*j+1+slot]={z.a|((bits&65535)<<47),z.b|((bits>>16)<<47)};
       }
    }
 }
 // A single edit can change a word's weight by at most one. At d=0
 // only a loss matters. Index [i,delta,t] enumerates 16*2*47 edits.
 if(d<0)return;
 Word v=plus3(x,y);
 // At equality a shear X_s <- X_s - alpha X_t violates support
 // exactly when X_s and alpha X_t agree and are nonzero here.
 // The host uses these masks only for legs already passing support.
 if constexpr(shear){
    if(d==0){
       U* blocked=reinterpret_cast<U*>(results+1506*gridDim.y)+94*j;
       U bits=(v.a|v.b)&mask;
       while(bits){
          int t=__ffsll(bits)-1;
          bits&=bits-1;
          bool neg=(v.b>>t)&1;
          atomicOr(blocked+2*t,neg?v.b:v.a);
          atomicOr(blocked+2*t+1,neg?v.a:v.b);
       }
    }
 }
 U va=v.a&mask,vb=v.b&mask,vz=(~(v.a|v.b))&mask;
 #pragma unroll 1
 for(int k=0;k<16;k++){
    int m=n%3;n/=3;
    if(m==1)continue;
    int* tally=results+1506*j+2+94*k;
    int offA=47*(m==2),offB=47*(m==0);
    for(U bits=va;bits;bits&=bits-1)atomicAdd(tally+offA+(__ffsll(bits)-1),1);
    for(U bits=vb;bits;bits&=bits-1)atomicAdd(tally+offB+(__ffsll(bits)-1),1);
    if(d){
       for(U bits=vz;bits;bits&=bits-1){
          int t=__ffsll(bits)-1;
          atomicAdd(tally+t,-1);atomicAdd(tally+t+47,-1);
       }
    }
 }
}
__device__ int Profile(Word* r,U active,int* scores,int sign){
 // Rank change after adding delta e_i e_t^T.
 Word trans[16];unsigned char cols[16];int rank=0;
 #pragma unroll
 for(int i=0;i<16;i++)trans[i]={1ull<<i,0};
 for(int i=0;i<16;i++){
   U nz=r[i].a|r[i].b;
   if(!nz)continue;
   int k=__ffsll(nz)-1;U bit=1ull<<k;
   Word x=r[i],y=trans[i];
   if(x.b&bit){x={x.b,x.a};y={y.b,y.a};}
   for(int j=0;j<16;j++)if(j!=i){
      auto v=r[j];
      if(v.a&bit){r[j]=plus3(v,{x.b,x.a});trans[j]=plus3(trans[j],{y.b,y.a});}
      else if(v.b&bit){r[j]=plus3(v,x);trans[j]=plus3(trans[j],y);}
   }
   r[i]=x;trans[i]=y;cols[i]=static_cast<unsigned char>(k);rank++;
 }
 U left=0,rows=0;
 for(int i=0;i<16;i++){
   U v=r[i].a|r[i].b;
   if(!v)left|=trans[i].a|trans[i].b;
   else if((v&(v-1))==0)rows|=v;
 }
 U rem=active&~rows;
 for(int j=0;j<16;j++)if(left>>j&1){
     for(U v=rem;v;v&=v-1){
        int t=__ffsll(v)-1;
        atomicAdd(scores+94*j+t,sign);atomicAdd(scores+94*j+47+t,sign);
     }
 }
 for(int i=0;i<16;i++)if((r[i].a|r[i].b)&rows&active){
    U v=(trans[i].a|trans[i].b)&~left;
    while(v){
       int j=__ffsll(v)-1;v&=v-1;
       atomicAdd(scores+94*j+47*int((trans[i].a>>j)&1)+int(cols[i]),-sign);
    }
 }
 return rank;
}
__global__ void inclusion(const Word* __restrict__ in,const Word* __restrict__ obs,int* __restrict__ out,int step){
 int id=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.y;
 obs+=k*16385;
 if(obs[0].a>16384){
    if(id==0)out[1506*k]=-1;
    return;
 }
 if(id>=obs[0].a)return;
 auto h=obs[1+id];U active=(h.a|h.b)&mask;
 unsigned code=unsigned((h.a>>47)&65535)|unsigned(h.b>>47)<<16;
 int* dst=out+1506*k;
 // Reuse a single 16-word local buffer for both r and q to halve stack frame size.
 Word r[16];
 for(int j=0;j<16;j++){
    auto v=in[16*k+j];v.a&=active;v.b&=active;r[j]=v;
 }
 int base=Profile(r,active,dst+2,-1);
 for(int j=0;j<16;j++){
    auto v=in[16*k+j];v.a&=active;v.b&=active;
    #pragma unroll
    for(int l=0;l<4;l++){
       int pos=step==1?4*l+(j>>2):4*(j&3)+l;
       int target=step==1?4*(j&3)+l:4*l+(j>>2);
       unsigned d=(code>>(2*pos))&3;
       if(d==1)v.a|=1ull<<(47+target);
       if(d==2)v.b|=1ull<<(47+target);
    }
    r[j]=v;
 }
 int aug=Profile(r,active,dst+2,1);
 if(aug>base){atomicAdd(dst,1);atomicAdd(dst+1,aug-base);}
}

#define CHECK(x) do{cudaError_t e=(x);if(e!=cudaSuccess)return int(e);}while(0)
static int scan_support(Word* source,int rows,int* res,int axis,int step,bool shear){
 // step=0 refreshes one leg. step=1 or 2 compares another leg
 // against the cached active products. A negative axis disables caching.
 struct SupportWorkspace {
   Word* cache=nullptr;
   int sizes[3]={0,0,0};
   unsigned char* ranks=nullptr;
   Word *input=nullptr,*table=nullptr;
   int* out=nullptr;
   cudaStream_t stream=nullptr;
 };
 struct SupportDrain { cudaStream_t s; ~SupportDrain(){ if(s) cudaStreamSynchronize(s); } };
 if(!source||!res||rows>128||rows<1)return -1;
 if(axis< -1||axis>2||step<0||step>2||(axis<0&&step)||(axis>=0&&rows>16))return -2;
 static std::mutex gate;
 static std::map<int,SupportWorkspace> workspaces;
 std::lock_guard<std::mutex> lock(gate);
 int device;
 CHECK(cudaGetDevice(&device));
 SupportWorkspace& ws=workspaces[device];
 if(step && ws.sizes[axis]!=rows)return -3;
 if(!ws.stream)CHECK(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
 if(axis>=0&&!ws.cache)CHECK(cudaMalloc(&ws.cache,3*16*16385*sizeof(Word)));
 if(!ws.input)CHECK(cudaMalloc(&ws.input,128*16*sizeof(Word)));
 if(!ws.table)CHECK(cudaMalloc(&ws.table,2*N*128*sizeof(Word)));
 if(!ws.out)CHECK(cudaMalloc(&ws.out,(1694*128)*sizeof(int)));
 Word* list=axis<0?nullptr:ws.cache+axis*16*16385;
 SupportDrain drain{ws.stream};
 if(!ws.ranks){
   unsigned char* built=nullptr;
   CHECK(cudaMalloc(&built,D));
   initialize<<<(D+255)/256,256,0,ws.stream>>>(built);
   cudaError_t rc=cudaGetLastError();
   if(rc==cudaSuccess)rc=cudaStreamSynchronize(ws.stream);
   if(rc!=cudaSuccess){cudaFree(built);return int(rc);}
   ws.ranks=built;
 }
 CHECK(cudaMemcpyAsync(ws.input,source,rows*16*sizeof(Word),cudaMemcpyHostToDevice,ws.stream));
 const int bytes=(shear?1694:1506)*rows*sizeof(int);
 CHECK(cudaMemsetAsync(ws.out,0,bytes,ws.stream));
 if(step){
    inclusion<<<dim3(256,rows),64,0,ws.stream>>>(ws.input,list,ws.out,step);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(res,ws.out,1506*rows*sizeof(int),cudaMemcpyDeviceToHost,ws.stream));
    CHECK(cudaStreamSynchronize(ws.stream));
    drain.s=nullptr;
    return 0;
 }
 prepare<<<(N*2*rows+255)/256,256,0,ws.stream>>>(ws.input,ws.table,rows);
 CHECK(cudaGetLastError());
 if(list){
    ws.sizes[axis]=0;
    CHECK(cudaMemset2DAsync(list,16385*sizeof(Word),0,sizeof(Word),rows,ws.stream));
    if(shear)metrics<true,true><<<dim3((D+255)/256,rows),256,0,ws.stream>>>(ws.table,ws.ranks,ws.out,list);
    else metrics<true><<<dim3((D+255)/256,rows),256,0,ws.stream>>>(ws.table,ws.ranks,ws.out,list);
 }else if(shear)metrics<false,true><<<dim3((D+255)/256,rows),256,0,ws.stream>>>(ws.table,ws.ranks,ws.out,nullptr);
 else metrics<false><<<dim3((D+255)/256,rows),256,0,ws.stream>>>(ws.table,ws.ranks,ws.out,nullptr);
 CHECK(cudaGetLastError());
 CHECK(cudaMemcpyAsync(res,ws.out,bytes,cudaMemcpyDeviceToHost,ws.stream));
 CHECK(cudaStreamSynchronize(ws.stream));
 drain.s=nullptr;
 if(list)ws.sizes[axis]=rows;
 return 0;
}

extern "C" EXPORT int rank_support_scan(Word* source,int rows,int* res,int axis,int step){
 return scan_support(source,rows,res,axis,step,false);
}
extern "C" EXPORT int rank_support_shear(Word* source,int rows,int* res,int axis){
 return scan_support(source,rows,res,axis,0,true);
}
extern "C" EXPORT int rank_support_gradient(Word* source,int rows,int* res){
 return rank_support_scan(source,rows,res,-1,0);
}
