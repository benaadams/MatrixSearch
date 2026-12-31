#include "export.h"
// Complete ternary single-leg minimization with a contraction penalty.
// Only for the fixed tensor, in the original coordinates, after a guarded solve.
namespace {
using Word64=unsigned long long;
constexpr int indexCount=19684, rankWords=3*4*52, choices=1689;
constexpr int supportSize=indexCount+2*rankWords+choices*(2+104);
struct Counts {
    Word64 a,b,c,d,e;
    __device__ void add(Word64 x){
        Word64 y=a&x;a^=x;
        x=b&y;b^=y;
        y=c&x;c^=x;
        x=d&y;d^=y;
        e|=x;
    }
    __device__ int debt() const {
        return __popcll(e)+__popcll(e&a)+2*__popcll(e&b)+4*__popcll(e&c)+8*__popcll(e&d);
    }
};
__global__ void refineSupport(float* values,const float* target,float* scores,int* info,
        const int* table,int n,int passes,int frozen,int alpha){
    int job=blockIdx.x,tid=threadIdx.x;
    if(job>=n)return;
    const Word64* ranks=reinterpret_cast<const Word64*>(table+indexCount);
    const int* codes=table+indexCount+2*rankWords;
    const Word64* orth=reinterpret_cast<const Word64*>(codes+2*choices);
    __shared__ int f[360],res[512],ids[45],hist[24],best[4],before,after,wrong;
    __shared__ Word64 hot[52];
    for(int i=tid;i<360;i+=128)f[i]=(int)values[job*360+i];
    if(!tid)before=after=wrong=0;
    __syncthreads();
    if(tid<45){
        int code=0;for(int j=7;j>=0;j--)code=code*3+f[8*tid+j];
        ids[tid]=table[6561*(tid%3)+code];
        if(ids[tid]<0)atomicExch(&wrong,-1);
    }
    for(int i=tid;i<512;i+=128){
        int v=(int)target[i];
        for(int k=0;k<360;k+=24)v-=f[k+i/64]*f[k+8+i/8%8]*f[k+16+i%8];
        res[i]=v;
    }
    __syncthreads();
    if(wrong<0){if(!tid)info[2*job]=-1;return;}
    for(int pass=0;pass<=passes;pass++){
        if((pass==0||pass==passes)&&tid<52){
            int total=0;
            for(int a=0;a<3;a++){
                auto r=ranks+208*a+tid;
                Counts sum{r[0],r[52],r[104],r[156],0};
                for(int i=a;i<45;i+=3)sum.add(orth[52*ids[i]+tid]);
                total+=sum.debt();
            }
            atomicAdd(pass==0?&before:&after,total);
        }
        __syncthreads();
        if(pass==passes)break;
        for(int t=frozen;t<15;t++){
            int term=(pass&1)?14+frozen-t:t;
            int* f0=f+term*24;
            for(int i=tid;i<512;i+=128)res[i]+=f0[i/64]*f0[8+i/8%8]*f0[16+i%8];
            __syncthreads();
            for(int z=0;z<3;z++){
                int a=(job+z)%3;
                int start=a==0?0:a==1?693:1188;
                int len=a==0?693:a==1?495:501;
                if(tid<52){
                    auto r=ranks+208*a+tid;
                    Counts sum{r[0],r[52],r[104],r[156],0};
                    for(int i=0;i<15;i++)if(i!=term)sum.add(orth[52*ids[3*i+a]+tid]);
                    hot[tid]=sum.e|(sum.d&sum.c&sum.b&sum.a);
                }
                if(tid<64){
                    int i=tid/8,j=tid%8;
                    unsigned tally=0;
                    for(int k=0;k<8;k++){
                        int cell=a==0?64*i+8*j+k:a==1?64*k+8*i+j:64*j+8*k+i;
                        int w=f0[8*((a+1)%3)+j]*f0[8*((a+2)%3)+k]%3;
                        if(w)tally+=1u<<(8*(((res[cell]%3+3)*w)%3));
                    }
                    tally=sum8(tally);
                    if(!j)for(int k=0;k<3;k++)hist[3*i+k]=(tally>>(8*k))&255;
                }
                __syncthreads();
                int local=0;
                int old=0;
                for(int k=7;k>=0;k--)old=old*3+f0[8*a+k];
                for(int h=tid;h<len;h+=128){
                    int at=start+h;
                    int cost=0;
                    if(alpha)for(int j=0;j<52;j++)cost+=__popcll(hot[j]&orth[at*52+j]);
                    int x=codes[2*at],p=0,q=0;
                    for(int j=0;j<8;j++){
                        int v=x%3;x/=3;p+=hist[j*3+v];q+=hist[j*3+(3-v)%3];
                    }
                    int neg=q>p,code=codes[2*at+neg];
                    int value=16*max(p,q)-alpha*cost;
                    int key=(value+16384)*4096+(code==old?2048:0)+(1023-h)*2+neg;
                    local=max(local,key);
                }
                for(int step=16;step;step>>=1)local=max(local,__shfl_xor_sync(0xffffffffu,local,step));
                if(!(tid&31))best[tid>>5]=local;
                __syncthreads();
                if(!tid){
                    int pick=max(max(best[0],best[1]),max(best[2],best[3]));
                    int at=start+1023-((pick>>1)&1023);
                    ids[3*term+a]=at;
                    int code=codes[2*at+(pick&1)];
                    for(int j=0;j<8;j++){f0[8*a+j]=code%3;code/=3;}
                }
                __syncthreads();
            }
            for(int i=tid;i<512;i+=128)res[i]-=f0[i/64]*f0[8+i/8%8]*f0[16+i%8];
            __syncthreads();
        }
    }
    int bad=0;
    for(int i=tid;i<512;i+=128)bad+=res[i]%3!=0;
    for(int i=tid;i<360;i+=128)values[job*360+i]=(float)f[i];
    atomicAdd(&wrong,bad);
    __syncthreads();
    if(!tid){info[2*job]=before;info[2*job+1]=after;scores[job]=(float)wrong;}
}
}
extern "C" EXPORT int core_refine_support(float* values,const float* target,float* scores,
        int* info,const int* table,int size,int count,int passes,int frozen,int alpha,float* ms){
    if(!values||!target||!scores||!info||!table||!ms||size!=supportSize||count<1||count>8192||
        passes<1||passes>8||frozen<0||frozen>3||alpha<0||alpha>4)return -1;
    struct DebtWs {
        Allocation<int> stats,data;
        Allocation<float> input,y,cost;
        cudaStream_t stream=nullptr;
        cudaEvent_t begin=nullptr,end=nullptr;
    };
    static std::mutex gate;
    static std::map<int,DebtWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    GPU(cudaGetDevice(&device));
    DebtWs& ws=workspaces[device];
    if(!ws.stream)GPU(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.begin)GPU(cudaEventCreate(&ws.begin));
    if(!ws.end)GPU(cudaEventCreate(&ws.end));
    GPU(ws.stats.ensure((size_t)2*count));
    GPU(ws.data.ensure(size));
    GPU(ws.input.ensure((size_t)360*count));
    GPU(ws.y.ensure(512));
    GPU(ws.cost.ensure(count));
    cudaStream_t stream=ws.stream;
    CoreDrain drain{stream};
    GPU(cudaEventRecord(ws.begin,stream));
    GPU(cudaMemcpyAsync(ws.data.data,table,(size_t)size*sizeof(int),cudaMemcpyHostToDevice,stream));
    GPU(cudaMemcpyAsync(ws.input.data,values,(size_t)360*count*sizeof(float),cudaMemcpyHostToDevice,stream));
    GPU(cudaMemcpyAsync(ws.y.data,target,512*sizeof(float),cudaMemcpyHostToDevice,stream));
    refineSupport<<<count,128,0,stream>>>(ws.input.data,ws.y.data,ws.cost.data,ws.stats.data,ws.data.data,count,passes,frozen,alpha);
    GPU(cudaGetLastError());
    GPU(cudaMemcpyAsync(info,ws.stats.data,(size_t)2*count*sizeof(int),cudaMemcpyDeviceToHost,stream));
    GPU(cudaMemcpyAsync(values,ws.input.data,(size_t)360*count*sizeof(float),cudaMemcpyDeviceToHost,stream));
    GPU(cudaMemcpyAsync(scores,ws.cost.data,(size_t)count*sizeof(float),cudaMemcpyDeviceToHost,stream));
    GPU(cudaEventRecord(ws.end,stream));GPU(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    GPU(cudaEventElapsedTime(ms,ws.begin,ws.end));
    return 0;
}
