#include "export.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <mutex>
#define API extern "C" EXPORT
struct Order {unsigned long long first,second;int length,padding;};
struct Bounds {double lower,upper;};
struct Power {double low[4],high[4];};

template<int Variant>
__global__ void orderKernel(const Order* __restrict__ orders,Bounds* __restrict__ bounds,const Power* __restrict__ powers,int count){
    int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=count)return;
    Order order=orders[index];unsigned long long first=order.first,second=order.second;
    int exact=order.length<96?order.length:96;
    for(int step=0;step<exact;step++){
        if(second>~0ULL-2ULL || first>0x2aaaaaaaaaaaaaaaULL || 6ULL*first>~0ULL-2ULL-second){bounds[index]={NAN,NAN};return;}
        unsigned long long parent=(6ULL*first+second+2ULL)>>2;first=second;second=parent;
    }
    if(order.length==exact){bounds[index]={__ull2double_rd(first+second-1),__ull2double_ru(first+second-1)};return;}
    if constexpr(Variant==0){
        double firstLow=__ull2double_rd(first),secondLow=__ull2double_rd(second),firstHigh=__ull2double_ru(first),secondHigh=__ull2double_ru(second);
        int step=exact;
        // Phase 1: ramp until firstLow, secondLow >= 2^53 (~25 steps).
        constexpr double two53=9007199254740992.0;
        for(;step<order.length && (firstLow<two53 || secondLow<two53);step++){
            double nextLow=__dmul_rd(__dadd_rd(__dadd_rd(__dmul_rd(6.0,firstLow),secondLow),-1.0),0.25);
            double nextHigh=__dmul_ru(__dadd_ru(__dadd_ru(__dmul_ru(6.0,firstHigh),secondHigh),2.0),0.25);
            firstLow=secondLow;secondLow=nextLow;firstHigh=secondHigh;secondHigh=nextHigh;
        }
        // Phase 2: 2^53 <= firstLow,secondLow <= firstHigh,secondHigh < 2^1019.
        // Guaranteed exact bit-identical directed rounding: (-1)*0.25 == u - 0x0020000000000001ULL,
        // (+2)*0.25 == u - 0x001fffffffffffffULL. Zero predicated FP64 fallbacks -> 2x fewer FP64 ops!
        for(;step<order.length && __double2hiint(firstHigh)<0x7fa00000 && __double2hiint(secondHigh)<0x7fa00000;step++){
            double sLow=__dadd_rd(__dmul_rd(6.0,firstLow),secondLow);
            double sHigh=__dadd_ru(__dmul_ru(6.0,firstHigh),secondHigh);
            double nextLow=__longlong_as_double(__double_as_longlong(sLow)-0x0020000000000001LL);
            double nextHigh=__longlong_as_double(__double_as_longlong(sHigh)-0x001fffffffffffffLL);
            firstLow=secondLow;secondLow=nextLow;firstHigh=secondHigh;secondHigh=nextHigh;
        }
        // Phase 3: overflow tail near DBL_MAX / +inf.
        for(;step<order.length;step++){
            double nextLow=__dmul_rd(__dadd_rd(__dadd_rd(__dmul_rd(6.0,firstLow),secondLow),-1.0),0.25);
            double nextHigh=__dmul_ru(__dadd_ru(__dadd_ru(__dmul_ru(6.0,firstHigh),secondHigh),2.0),0.25);
            firstLow=secondLow;secondLow=nextLow;firstHigh=secondHigh;secondHigh=nextHigh;
        }
        bounds[index]={__dadd_rd(__dadd_rd(firstLow,secondLow),-1.0),__dadd_ru(__dadd_ru(firstHigh,secondHigh),-1.0)};
    }else{
        const Power* pp=powers+(order.length-exact);
        double pl0=__ldg(&pp->low[0]),pl1=__ldg(&pp->low[1]),pl2=__ldg(&pp->low[2]),pl3=__ldg(&pp->low[3]);
        double ph0=__ldg(&pp->high[0]),ph1=__ldg(&pp->high[1]),ph2=__ldg(&pp->high[2]),ph3=__ldg(&pp->high[3]);
        double firstLow=__dadd_rd(__dmul_rd(3,__ull2double_rd(first)),-1),secondLow=__dadd_rd(__dmul_rd(3,__ull2double_rd(second)),-1);
        double firstHigh=__dadd_ru(__dmul_ru(3,__ull2double_ru(first)),2),secondHigh=__dadd_ru(__dmul_ru(3,__ull2double_ru(second)),2);
        double lower=__dadd_rd(__dmul_rd(__dadd_rd(pl0,pl2),firstLow),__dmul_rd(__dadd_rd(pl1,pl3),secondLow));
        double upper=__dadd_ru(__dmul_ru(__dadd_ru(ph0,ph2),firstHigh),__dmul_ru(__dadd_ru(ph1,ph3),secondHigh));
        bounds[index]={__ddiv_rd(__dadd_rd(lower,-1),3),__ddiv_ru(__dadd_ru(upper,-7),3)};
    }
}

API int orders_batch(const Order* orders,Bounds* bounds,int count,int variant,float* milliseconds){
    if(count<1||count>1100000)return -1;
    static std::mutex gate;
    std::lock_guard<std::mutex> lock(gate);
    static Power* devicePowers=nullptr;
    static Order *dIn=nullptr,*hIn=nullptr;
    static Bounds *dOut=nullptr,*hOut=nullptr;
    static int cap=0;
    static cudaStream_t stream=nullptr;
    static cudaEvent_t start=nullptr,stop=nullptr;
    #define ORD_CHECK(x) do{auto rc=(x);if(rc!=cudaSuccess)return int(rc);}while(0)
    if(!stream)ORD_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    if(!start)ORD_CHECK(cudaEventCreate(&start));
    if(!stop)ORD_CHECK(cudaEventCreate(&stop));
    if(!devicePowers){
        std::vector<Power> powers(1261);powers[0]={{1,0,0,1},{1,0,0,1}};
        for(int step=1;step<=1260;step++){
            Power previous=powers[step-1];Power& current=powers[step];
            current.low[0]=previous.low[2];current.low[1]=previous.low[3];current.high[0]=previous.high[2];current.high[1]=previous.high[3];
            for(int column=0;column<2;column++){
                current.low[column+2]=std::nextafter(std::nextafter(1.5*previous.low[column],-INFINITY)+std::nextafter(.25*previous.low[column+2],-INFINITY),-INFINITY);
                current.high[column+2]=std::nextafter(std::nextafter(1.5*previous.high[column],INFINITY)+std::nextafter(.25*previous.high[column+2],INFINITY),INFINITY);
            }
        }
        ORD_CHECK(cudaMalloc(&devicePowers,powers.size()*sizeof(Power)));
        ORD_CHECK(cudaMemcpyAsync(devicePowers,powers.data(),powers.size()*sizeof(Power),cudaMemcpyHostToDevice,stream));
    }
    if(cap<count){
        if(dIn)cudaFree(dIn);if(dOut)cudaFree(dOut);if(hIn)cudaFreeHost(hIn);if(hOut)cudaFreeHost(hOut);
        dIn=nullptr;dOut=nullptr;hIn=nullptr;hOut=nullptr;cap=0;
        ORD_CHECK(cudaMalloc(&dIn,size_t(count)*sizeof(Order)));
        ORD_CHECK(cudaMalloc(&dOut,size_t(count)*sizeof(Bounds)));
        ORD_CHECK(cudaMallocHost(&hIn,size_t(count)*sizeof(Order)));
        ORD_CHECK(cudaMallocHost(&hOut,size_t(count)*sizeof(Bounds)));
        cap=count;
    }
    std::memcpy(hIn,orders,size_t(count)*sizeof(Order));
    ORD_CHECK(cudaMemcpyAsync(dIn,hIn,size_t(count)*sizeof(Order),cudaMemcpyHostToDevice,stream));
    ORD_CHECK(cudaEventRecord(start,stream));
    if(variant==0)orderKernel<0><<<(count+255)/256,256,0,stream>>>(dIn,dOut,devicePowers,count);
    else orderKernel<1><<<(count+255)/256,256,0,stream>>>(dIn,dOut,devicePowers,count);
    ORD_CHECK(cudaGetLastError());
    ORD_CHECK(cudaEventRecord(stop,stream));
    ORD_CHECK(cudaMemcpyAsync(hOut,dOut,size_t(count)*sizeof(Bounds),cudaMemcpyDeviceToHost,stream));
    ORD_CHECK(cudaStreamSynchronize(stream));
    ORD_CHECK(cudaEventElapsedTime(milliseconds,start,stop));
    std::memcpy(bounds,hOut,size_t(count)*sizeof(Bounds));
    #undef ORD_CHECK
    return 0;
}
