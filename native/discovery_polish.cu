#include "export.h"
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <map>
#include <mutex>

namespace {
constexpr int H=12;
constexpr int CachedRank=48;
constexpr int VectorStride=3*48+3; // iterate, trial, direction and three squared leg norms
__host__ __device__ constexpr int workStride(int n,int dim,bool history,bool cached){
    int m=dim?dim:n;
    return (2+(history?2*H:0))*m+(dim?n:0)+(cached?0:VectorStride*(n/48));
}
__device__ __forceinline__ double sum(double v){
    __shared__ double s[8];
    int id=threadIdx.x;
    #pragma unroll
    for(int i=16;i;i/=2)v+=__shfl_xor_sync(0xffffffffu,v,i);
    if((id&31)==0)s[id>>5]=v;
    __syncthreads();
    double a=0;
    #pragma unroll
    for(int i=0;i<8;i++)a+=s[i];
    __syncthreads();
    return a;
}
__device__ __forceinline__ void sum2(double &a,double &b){
    __shared__ double s[2][8];
    int id=threadIdx.x;
    #pragma unroll
    for(int i=16;i;i/=2){
        a+=__shfl_xor_sync(0xffffffffu,a,i);
        b+=__shfl_xor_sync(0xffffffffu,b,i);
    }
    if((id&31)==0){int w=id>>5;s[0][w]=a;s[1][w]=b;}
    __syncthreads();
    double ra=0,rb=0;
    #pragma unroll
    for(int i=0;i<8;i++){ra+=s[0][i];rb+=s[1][i];}
    __syncthreads();
    a=ra;b=rb;
}
#define EACH(i,n) for(int i=threadIdx.x;i<(n);i+=256)
__device__ __forceinline__ double dot(const double *x,const double *y,int n){
    double v=0;
    EACH(i,n)v+=x[i]*y[i];
    return sum(v);
}
// XOR-swizzled 16x16x16 residual tensor (exact 32,768 B, zero bank conflicts along all 3 contraction legs).
__device__ __forceinline__ int eIdx(int a,int b,int c){ return (a<<8)|(b<<4)|(c^a); }
struct Loss {
    double sse,squares;
    __device__ double objective(double lambda) const {
        return 0.5*(sse+lambda*squares);
    }
};
// Direct residuals keep the loss meaningful when two products nearly cancel.
// Computing yz = y*z once per product across all 16 a-accumulators cuts FP64 ops by 1.88x and y,z loads by 4x.
__device__ Loss loss(const double *x,double *e,int n,bool needNorm,double *norm){
    double v=0;
    int b=threadIdx.x>>4,c=threadIdx.x&15;
    double w[16];
    #pragma unroll
    for(int a=0;a<16;a++)w[a]=-double((a&3)==(b>>2) && (b&3)==(c>>2) && (c&3)==(a>>2));
    for(int t=0;t<n;t+=48){
        double yz=x[t+16+b]*x[t+32+c];
        #pragma unroll
        for(int a=0;a<16;a++)w[a]=fma(x[t+a],yz,w[a]);
    }
    #pragma unroll
    for(int a=0;a<16;a++){
        e[eIdx(a,b,c)]=w[a];
        v=fma(w[a],w[a],v);
    }
    double sse=sum(v),squares=0;
    if(needNorm){
        EACH(i,n){
            double q=x[i]*x[i];
            // Each leg occupies exactly half a warp, including the last partial warp.
            unsigned mask=0xffffu<<(threadIdx.x&16);
            #pragma unroll
            for(int d=8;d;d/=2)q+=__shfl_down_sync(mask,q,d,16);
            if((i&15)==0)norm[i>>4]=q;
        }
        __syncthreads();
        EACH(t,n/48)squares+=norm[3*t]*norm[3*t+1]*norm[3*t+2];
        squares=sum(squares);
    }
    return {sse,squares};
}
__device__ void gradient(const double *x,const double *e,double *g,int n,double lambda,const double *norm){
    // One half-warp per product. Visit (a,b) by diagonals so the contraction
    // M[a,b] = sum_c E[a,b,c] w[c] serves both M v and M^T u. The lane
    // computing row a sends its column contribution to lane b.
    EACH(i,n/3){
        int t=(i>>4)*48,a=i&15;
        unsigned mask=0xffffu<<(threadIdx.x&16);
        double du=0,dv=0,dw=0;
        double xa=x[t+a];
        for(int j=0;j<16;j++){
            int b=(a+j)&15;
            double ab=0,bc=0;
            #pragma unroll
            for(int k=0;k<16;k++){
                ab=fma(e[eIdx(a,b,k)],x[t+32+k],ab);
                bc=fma(e[eIdx(k,j,a)],x[t+k],bc);
            }
            du=fma(ab,x[t+16+b],du);
            dv+=__shfl_sync(mask,ab*xa,(a+16-j)&15,16);
            dw=fma(bc,x[t+16+j],dw);
        }
        // Differentiate the half objective directly, including at a zero leg.
        if(lambda){
            double u=norm[t/16],v=norm[t/16+1],w=norm[t/16+2];
            du+=lambda*xa*v*w;
            dv+=lambda*x[t+16+a]*w*u;
            dw+=lambda*x[t+32+a]*u*v;
        }
        g[t+a]=du;
        g[t+16+a]=dv;
        g[t+32+a]=dw;
    }
    __syncthreads();
}

// The orthonormal columns Q span a catalog template. The CSR rows store
// Q^T followed by Q. Keep gradients, directions and history in the smaller
// coordinate space; expand only the final direction for the line search.
struct Projection {
    const int *offset,*index;
    const double *weight;
    int dim;
    __device__ void multiply(const double *input,double *output,int first,int rows) const {
        EACH(i,rows){
            double v=0;
            for(int t=offset[first+i];t<offset[first+i+1];t++)v+=weight[t]*input[index[t]];
            output[i]=v;
        }
        __syncthreads();
    }
};

// M = sum_t |u_t||v_t||w_t| is homogeneous of degree three. Retract
// before evaluating the SSE, leaving roundoff room for scalar CPU replay.
// Store one coefficient per leg of grad M = coefficient * leg. After a
// common rescaling these coefficients change by the same factor, which
// cancels in the tangent projection. Use the zero subgradient at zero.
__device__ double retract(double *x,int n,double limit,double *coefficient){
    EACH(i,n){
        double q=x[i]*x[i];
        unsigned mask=0xffffu<<(threadIdx.x&16);
        for(int d=8;d;d/=2)q+=__shfl_down_sync(mask,q,d,16);
        if(i%16==0)coefficient[i/16]=q;
    }
    __syncthreads();
    double mass=0;
    EACH(t,n/48){
        double *c=coefficient+3*t;
        double w=sqrt(c[0]*c[1]*c[2]);
        mass+=w;
        for(int j=0;j<3;j++)c[j]=c[j]>0?w/c[j]:0;
    }
    mass=sum(mass);
    if(mass>limit && isfinite(mass)){
        double scale=cbrt(limit/mass);
        EACH(i,n)x[i]*=scale;
        __syncthreads();
    }
    return mass;
}

// The update subtracts p. A negative normal component points outside.
// When the projected gradient binds, restrict the inverse-Hessian result
// to the same tangent space. Otherwise keep any inward component.
__device__ bool tangent(const double *x,const double *coefficient,double *p,int n,bool bind){
    double pn=0,nn=0;
    EACH(i,n){
        double normal=x[i]*coefficient[i>>4];
        pn=fma(p[i],normal,pn);
        nn=fma(normal,normal,nn);
    }
    sum2(pn,nn);
    if(!(nn>0) || (!bind && pn>=0))return false;
    double alpha=pn/nn;
    EACH(i,n)p[i]-=alpha*x[i]*coefficient[i>>4];
    return true;
}

template<bool bounded>
__global__ void optimize(double * __restrict__ data,double * __restrict__ work,double * __restrict__ report,
                         int n,int steps,int history,
                         Projection proj,double scale,bool matched,bool cached,const double * __restrict__ limits){
    __shared__ double e[4096],rho[H],alpha[H];
    extern __shared__ double vectors[];
    if constexpr(bounded){
        proj={};
        scale=0;
        matched=false;
    }
    int lane=blockIdx.x;
    int m=proj.dim?proj.dim:n;
    int stride=workStride(n,proj.dim,history!=0,cached);
    double *g=work+size_t(lane)*stride,*gz=g+m;
    double *S=gz+m,*Y=S+(history?H*m:0);
    double *raw=Y+(history?H*m:0);
    double *x=cached?vectors:raw+(proj.dim?n:0),*z=x+n,*p=z+n,*norm=p+n;
    data+=size_t(lane)*n;
    EACH(i,n)x[i]=data[i];
    __syncthreads();
    double gamma=1;
    int next=0,used=0,calls=1,accepted=0;
    [[maybe_unused]] double limit=0;
    [[maybe_unused]] bool active=false,bind=false;
    if constexpr(bounded){
        limit=limits[lane]*8*(1.-1.e-13);
        double mass=retract(x,n,limit,norm);
        active=mass>=limit*(1.-1.e-13);
    }
    Loss f=loss(x,e,n,scale!=0,norm);
    double initial=f.sse;
    // Match once per lane, before the first gradient. Every line search and
    // curvature pair in this call must refer to the same objective. At zero
    // product mass the penalty and its gradient vanish, so use plain SSE.
    const double lambda=matched?(f.squares>0?scale*initial/f.squares:0):scale;
    double objective=f.objective(lambda);
    gradient(x,e,proj.dim?raw:g,n,lambda,norm);
    if(proj.dim)proj.multiply(raw,g,0,m);
    if constexpr(bounded)if(active)bind=tangent(x,norm,g,n,false);
    double g0=dot(g,g,m);
    for(int k=0;k<steps && objective>1.e-24;k++){
        EACH(i,m)p[i]=g[i];
        for(int h=1;h<=used;h++){
            int j=(next+H-h)%H;
            double a=rho[j]*dot(S+j*m,p,m);
            if(threadIdx.x==0)alpha[j]=a;
            EACH(i,m)p[i]-=a*Y[j*m+i];
        }
        EACH(i,m)p[i]*=gamma;
        for(int h=used;h>=1;h--){
            int j=(next+H-h)%H;
            double beta=rho[j]*dot(Y+j*m,p,m);
            EACH(i,m)p[i]+=(alpha[j]-beta)*S[j*m+i];
        }
        if constexpr(bounded)if(active)tangent(x,norm,p,n,bind);
        double slope=dot(g,p,m);
        if constexpr(bounded){
            // A curvature pair may straddle an active-set change.
            if(!(slope>0) || !isfinite(slope)){
                EACH(i,m)p[i]=g[i];
                slope=dot(g,g,m);
                used=0;
                gamma=1;
            }
        }
        if(!(slope>0) || !isfinite(slope) || !isfinite(objective))break;
        if(proj.dim)proj.multiply(p,raw,m,n);
        const double *direction=proj.dim?raw:p;
        double a=used?1.:min(1.,1./sqrt(slope));
        Loss trial{};
        bool ok=false;
        for(int h=0;h<(bounded?24:60);h++){
            EACH(i,n)z[i]=x[i]-a*direction[i];
            __syncthreads();
            if constexpr(bounded){
                double mass=retract(z,n,limit,norm);
                if(!isfinite(mass)){a*=.5;continue;}
                active=mass>=limit*(1.-1.e-13);
            }
            trial=loss(z,e,n,lambda!=0,norm);calls++;
            // A rounded zero step cannot supply a new curvature pair. Avoid
            // repeating a long line search at the same active optimum.
            if constexpr(bounded)if(trial.sse==f.sse)break;
            if(trial.objective(lambda)<=objective-1.e-4*a*slope){ok=true;break;}
            a*=.5;
        }
        if(!ok)break;
        gradient(z,e,proj.dim?raw:gz,n,lambda,norm);
        if(proj.dim)proj.multiply(raw,gz,0,m);
        if constexpr(bounded)bind=active && tangent(z,norm,gz,n,false);
        double sy=0,yy=0;
        EACH(i,m){
            double s=proj.dim?-a*p[i]:z[i]-x[i];
            double y=gz[i]-g[i];sy=fma(s,y,sy);yy=fma(y,y,yy);
        }
        sum2(sy,yy);
        if(history && sy>1.e-24 && yy>0 && isfinite(sy) && isfinite(yy)){
            EACH(i,m){
                S[next*m+i]=proj.dim?-a*p[i]:z[i]-x[i];
                Y[next*m+i]=gz[i]-g[i];
            }
            if(threadIdx.x==0)rho[next]=1./sy;
            gamma=sy/yy;
            next=(next+1)%H;used=min(used+1,H);
        }
        EACH(i,n)x[i]=z[i];
        EACH(i,m)g[i]=gz[i];
        __syncthreads();
        f=trial;objective=f.objective(lambda);accepted++;
    }
    EACH(i,n)data[i]=x[i];
    if(threadIdx.x==0){
        report[5*lane]=initial;report[5*lane+1]=f.sse;report[5*lane+2]=g0;
        report[5*lane+3]=accepted;report[5*lane+4]=calls;
    }
}
// CUDA owns these allocations and events until context teardown. Calls are
// synchronous, so one workspace per device serves different host threads.
struct Buffer {
    double *ptr=nullptr;
    size_t capacity=0;
    cudaError_t reserve(size_t bytes){
        if(bytes<=capacity)return cudaSuccess;
        if(ptr){
            cudaError_t rc=cudaFree(ptr);
            if(rc!=cudaSuccess)return rc;
            ptr=nullptr;
            capacity=0;
        }
        cudaError_t rc=cudaMalloc(&ptr,bytes);
        if(rc==cudaSuccess)capacity=bytes;
        return rc;
    }
};
struct Workspace {
    Buffer batch,sparse,limits;
    cudaStream_t stream=nullptr;
    cudaEvent_t begin=nullptr,end=nullptr;
    bool configured=false;
    bool cacheVectors=false;
};
#define CHECK(x) do{auto err=(x);if(err!=cudaSuccess)return int(err);}while(0)
int run(double *data,double *stats,int r,int count,int steps,int history,float *ms,double scale,
        bool matched=false,int dim=0,int *offset=nullptr,int *index=nullptr,double *weight=nullptr,
        const double *limits=nullptr){
    if(!data||!stats||!ms||r<1||r>INT_MAX/workStride(48,48,true,false)||count<1||count>INT_MAX/5||
       steps<0||steps>(INT_MAX-1)/60||!std::isfinite(scale)||scale<0||dim<0||dim>48*r||
       (dim&&(!offset||!weight||!index)))return int(cudaErrorInvalidValue);
    int n=r*48;
    if(limits){
        for(int i=0;i<count;i++)
            if(!(limits[i]>0 && std::isfinite(8*limits[i])))return int(cudaErrorInvalidValue);
    }
    int rows=dim+n,nnz=0;
    if(dim){
        nnz=offset[rows];
        if(nnz<=0)return int(cudaErrorInvalidValue);
    }
    static std::mutex lock;
    static std::map<int,Workspace> devices;
    std::lock_guard<std::mutex> guard(lock);
    int device;
    CHECK(cudaGetDevice(&device));
    Workspace &ws=devices[device];
    if(!ws.configured){
        int limit;
        CHECK(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
        bool cacheVec=limit>=96*1024;
        if(cacheVec){
            CHECK(cudaFuncSetAttribute(optimize<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       CachedRank*VectorStride*sizeof(double)));
            CHECK(cudaFuncSetAttribute(optimize<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       CachedRank*VectorStride*sizeof(double)));
        }
        ws.cacheVectors=cacheVec;
        ws.configured=true;
    }
    if(!ws.stream)CHECK(cudaStreamCreateWithFlags(&ws.stream,cudaStreamNonBlocking));
    if(!ws.begin)CHECK(cudaEventCreate(&ws.begin));
    if(!ws.end)CHECK(cudaEventCreate(&ws.end));
    bool cached=ws.cacheVectors && r<=CachedRank;
    size_t shared=cached?VectorStride*r*sizeof(double):0;
    size_t elements=size_t(count)*n,sb=count*5*sizeof(double);
    size_t scratch=size_t(count)*workStride(n,dim,history!=0,cached);
    // Reserve all buffers before enqueuing async copies on ws.stream.
    if(limits)CHECK(ws.limits.reserve(size_t(count)*sizeof(double)));
    size_t a=0,b=0,c=0;
    if(dim){
        a=sizeof(double)*nnz;b=sizeof(int)*nnz;c=sizeof(int)*(rows+1);
        CHECK(ws.sparse.reserve(a+b+c));
    }
    CHECK(ws.batch.reserve((elements+scratch)*sizeof(double)+sb));
    cudaStream_t stream=ws.stream;
    struct PolishDrain { cudaStream_t s; ~PolishDrain(){ if(s) cudaStreamSynchronize(s); } } drain{stream};
    Projection projection{};
    if(limits)CHECK(cudaMemcpyAsync(ws.limits.ptr,limits,size_t(count)*sizeof(double),cudaMemcpyHostToDevice,stream));
    if(dim){
        double *w=ws.sparse.ptr;
        int *ix=(int*)(w+nnz);
        CHECK(cudaMemcpyAsync(w,weight,a,cudaMemcpyHostToDevice,stream));
        CHECK(cudaMemcpyAsync(ix,index,b,cudaMemcpyHostToDevice,stream));
        CHECK(cudaMemcpyAsync(ix+nnz,offset,c,cudaMemcpyHostToDevice,stream));
        projection={ix+nnz,ix,w,dim};
    }
    double *x=ws.batch.ptr,*work=x+elements,*report=work+scratch;
    CHECK(cudaMemcpyAsync(x,data,elements*sizeof(double),cudaMemcpyHostToDevice,stream));
    CHECK(cudaEventRecord(ws.begin,stream));
    if(limits)
        optimize<true><<<count,256,shared,stream>>>(x,work,report,n,steps,history,{},0,false,cached,ws.limits.ptr);
    else
        optimize<false><<<count,256,shared,stream>>>(x,work,report,n,steps,history,projection,scale,matched,cached,nullptr);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(ws.end,stream));
    CHECK(cudaMemcpyAsync(data,x,elements*sizeof(double),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaMemcpyAsync(stats,report,sb,cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    CHECK(cudaEventElapsedTime(ms,ws.begin,ws.end));
    return 0;
}
}
extern "C" EXPORT int polish_constrained(double *data,double *stats,int r,int count,
        int steps,int history,float *ms,const double *limits){
    if(!limits)return int(cudaErrorInvalidValue);
    return run(data,stats,r,count,steps,history,ms,0,false,0,nullptr,nullptr,nullptr,limits);
}
extern "C" EXPORT int polish_matched(double *data,double *stats,int r,int count,
        int steps,int history,float *ms,double fraction){
    return run(data,stats,r,count,steps,history,ms,fraction,true);
}
extern "C" EXPORT int polish_projected_matched(double *data,double *stats,int r,int count,
        int steps,int history,float *ms,int dim,int *offset,int *index,double *weight,double fraction){
    return run(data,stats,r,count,steps,history,ms,fraction,true,dim,offset,index,weight);
}
extern "C" EXPORT int polish_projected_regularized(double *data,double *stats,int r,int count,
        int steps,int history,float *ms,int dim,int *offset,int *index,double *weight,double lambda){
    return run(data,stats,r,count,steps,history,ms,lambda,false,dim,offset,index,weight);
}
extern "C" EXPORT int polish_projected(double *data,double *stats,int r,int count,int steps,int history,float *ms,
                int dim,int *offset,int *index,double *weight){
    return run(data,stats,r,count,steps,history,ms,0,false,dim,offset,index,weight);
}
extern "C" EXPORT int polish_regularized(double *data,double *stats,int r,int count,int steps,int history,float *ms,double lambda){
    return run(data,stats,r,count,steps,history,ms,lambda);
}
extern "C" EXPORT int polish(double *data,double *stats,int r,int count,int steps,int history,float *ms){
    return run(data,stats,r,count,steps,history,ms,0);
}
