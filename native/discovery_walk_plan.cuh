#include "export.h"
#pragma once

// Live state belongs to one synchronous sequence of segments on one host
// thread. Keep benchmark and defect launches independent of this sequence.
struct PlannedWalk {
    Form *data=nullptr;
    size_t capacity=0;
    int count=0,prime=0,nextOffset=0,ceiling=0;
    bool extended=false;
    int flags=0;
    cudaStream_t stream=nullptr;
    cudaEvent_t begin=nullptr,end=nullptr;
    ~PlannedWalk(){
        if(data)cudaFree(data);
        if(begin)cudaEventDestroy(begin);
        if(end)cudaEventDestroy(end);
        if(stream)cudaStreamDestroy(stream);
    }
};
static thread_local std::map<int,PlannedWalk> plannedWalks,replayWalks;

#define PLAN_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess)return int(e); } while(0)
// index[0] = endpoint count, then 32 sample slots, then endpoint IDs.
// The final ceil(rows/32) words at index[count+33] record every matched row.
static int launchPlan(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,const Form *input,Form *out,WalkStats *stats,float *ms,
        int *index,const uint64_t *known,int rows,int offset,int descent,unsigned *metrics,
        int flags=0,int logical=-1,int *events=nullptr,Form *early=nullptr,unsigned *trace=nullptr){
    if(rank<2 || rank>limit || limit>64 || steps<1 || steps>1024 || count<1 || count>65536 ||
       seeds<1 || seeds>64 || mode<Start || mode>Reinforce || (logical<0 && (offset==0)!=(mode==Start)) ||
       offset<0 || offset>65536 || descent<1 || descent>65536 || !input || !out || !stats || !ms || !index ||
       (p==2?(!known || rows<48 || rows>INT_MAX/48):rows!=0))return -1;
    if(!(flags&3) && p!=0 && p!=2 && p!=3 && p!=5 && p!=7 && p!=11 && p!=13)return -2;
    int device;
    PLAN_CHECK(cudaGetDevice(&device));
    auto &w=(logical<0?plannedWalks:replayWalks)[device];
    size_t capture=early?32*144:0;
    size_t eventWords=events?34+rows+count+((flags&4)?3:0):0;
    size_t traceWords=trace?steps:0;
    if(mode!=Start && (count!=w.count || w.prime!=p || offset!=w.nextOffset || w.ceiling!=limit || w.flags!=flags || w.extended!=(metrics!=nullptr)))return -4;
    int words=(rows+31)/32;
    size_t inForms=size_t(seeds)*rank*3;
    size_t indices=count+33+words;
    constexpr size_t record=sizeof(WalkStats)+sizeof(WalkCursor);
    static_assert(record%16==0);
    // Reserve room for catalogue growth without relocating the live states.
    size_t bytes=((size_t(count)*2+32)*192+64*64*3+capture)*sizeof(Form)+
        count*record+(indices+6+eventWords+traceWords)*sizeof(int)+size_t(rows)*48*sizeof(uint64_t);
    // A probe may occur in every warp during the segment. Reuse private
    // scratch only across serial kernel launches, including partial tails.
    int chunk=metrics && p>=3?4096:16384;
    size_t slots=metrics && p>=3 ? std::min(chunk,count) : 0;
    constexpr int shifts[]={12,7,6,8}; // legacy, 128, 64, 256
    size_t wideOffset=(bytes+15)&~size_t(15);
    bytes=wideOffset+slots*wideBytes;
    if(bytes>w.capacity){
        Form *next=nullptr;
        size_t capacity=bytes+(1<<20);
        PLAN_CHECK(cudaMalloc(&next,capacity));
        if(w.data){
            if(mode!=Start){
                auto rc=cudaMemcpy(next,w.data,count*(192*sizeof(Form)+record),cudaMemcpyDeviceToDevice);
                if(rc!=cudaSuccess){cudaFree(next);return int(rc);}
            }
            PLAN_CHECK(cudaFree(w.data));
        }
        w.data=next;w.capacity=capacity;
    }
    Form *state=w.data;
    auto meta=reinterpret_cast<WalkStats*>(state+count*192);
    auto cursor=reinterpret_cast<WalkCursor*>(meta+count);
    auto packed=reinterpret_cast<Form*>(cursor+count);
    Form *src=packed+(count+32)*192;
    Form *snapshots=src+inForms;
    auto table=reinterpret_cast<uint64_t*>(snapshots+capture);
    auto ids=reinterpret_cast<int*>(table+size_t(rows)*48);
    if(!w.stream)PLAN_CHECK(cudaStreamCreateWithFlags(&w.stream,cudaStreamNonBlocking));
    if(!w.begin)PLAN_CHECK(cudaEventCreate(&w.begin));
    if(!w.end)PLAN_CHECK(cudaEventCreate(&w.end));
    cudaStream_t stream=w.stream;
    struct PlanDrain { cudaStream_t s; ~PlanDrain(){ if(s) cudaStreamSynchronize(s); } } drain{stream};
    PLAN_CHECK(cudaMemcpyAsync(src,input,inForms*sizeof(Form),cudaMemcpyHostToDevice,stream));
    if(rows)PLAN_CHECK(cudaMemcpyAsync(table,known,size_t(rows)*48*sizeof(uint64_t),cudaMemcpyHostToDevice,stream));
    auto detail=ids+indices+6;
    PLAN_CHECK(cudaMemsetAsync(ids,0,(indices+6+eventWords+traceWords)*sizeof(int),stream));
    WalkPlan plan{offset,descent,rows?reinterpret_cast<unsigned*>(ids+count+33):nullptr,
        metrics?cursor:nullptr,metrics?packed:nullptr,metrics?reinterpret_cast<unsigned*>(ids+indices):nullptr,
        events?detail:nullptr,early?snapshots:nullptr,
        trace?reinterpret_cast<unsigned*>(detail+eventWords):nullptr,
        (flags&4)?detail+34+rows+count:nullptr,
        slots?reinterpret_cast<unsigned char*>(w.data)+wideOffset:nullptr,
        shifts[(flags>>3)&3],flags&32,logical+1};
    PLAN_CHECK(cudaEventRecord(w.begin,stream));
    for(int first=0;first<count;first+=chunk){
        int stop=first+chunk<count?first+chunk:count;
        #define PLANNED(P) case P: walk<P><<<(stop-first+3)/4,128,0,stream>>>(src,state,meta,rank,limit,steps,0,stop,seeds,random,mode,table,rows,nullptr,first,0,plan);break
        if(flags&1)walk<2,true><<<(stop-first+3)/4,128,0,stream>>>(src,state,meta,rank,limit,steps,0,stop,seeds,random,mode,table,rows,nullptr,first,0,plan);
        else if(flags&2)walk<2,false,true><<<(stop-first+3)/4,128,0,stream>>>(src,state,meta,rank,limit,steps,0,stop,seeds,random,mode,table,rows,nullptr,first,0,plan);
        else switch(p){PLANNED(0);PLANNED(2);PLANNED(3);PLANNED(5);PLANNED(7);PLANNED(11);PLANNED(13);default:return -2;}
        #undef PLANNED
        PLAN_CHECK(cudaGetLastError());
    }
    compact<<<(count+127)/128,128,0,stream>>>(meta,count,ids);
    gather<<<count+32,128,0,stream>>>(state,meta,count,packed,ids);
    PLAN_CHECK(cudaGetLastError());
    PLAN_CHECK(cudaEventRecord(w.end,stream));
    PLAN_CHECK(cudaMemcpyAsync(stats,meta,count*sizeof(WalkStats),cudaMemcpyDeviceToHost,stream));
    PLAN_CHECK(cudaMemcpyAsync(index,ids,indices*sizeof(int),cudaMemcpyDeviceToHost,stream));
    PLAN_CHECK(cudaStreamSynchronize(stream));
    PLAN_CHECK(cudaEventElapsedTime(ms,w.begin,w.end));
    if(index[0]<0 || index[0]>count)return -5;
    PLAN_CHECK(cudaMemcpyAsync(out,packed,size_t(index[0]+32)*192*sizeof(Form),cudaMemcpyDeviceToHost,stream));
    // A matched known return can end a partial replay at 47. Normal
    // compaction would omit it, so return the lane itself in slot zero.
    if(logical>=0){
        PLAN_CHECK(cudaMemcpyAsync(out,state,3*stats[0].n*sizeof(Form),cudaMemcpyDeviceToHost,stream));
        index[1]=0;
    }
    if(metrics)PLAN_CHECK(cudaMemcpyAsync(metrics,ids+indices,6*sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
    if(events)PLAN_CHECK(cudaMemcpyAsync(events,detail,eventWords*sizeof(int),cudaMemcpyDeviceToHost,stream));
    if(early)PLAN_CHECK(cudaMemcpyAsync(early,snapshots,capture*sizeof(Form),cudaMemcpyDeviceToHost,stream));
    if(trace)PLAN_CHECK(cudaMemcpyAsync(trace,detail+eventWords,traceWords*sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
    PLAN_CHECK(cudaStreamSynchronize(stream));
    drain.s=nullptr;
    w.flags=flags;
    w.extended=metrics!=nullptr;
    w.count=count;w.prime=p;w.nextOffset=offset+steps;w.ceiling=limit;
    return 0;
}
#undef PLAN_CHECK

extern "C" EXPORT int discover_walk_plan(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,const Form *input,Form *out,WalkStats *stats,float *ms,
        int *index,const uint64_t *known,int rows,int offset,int descent){
    return launchPlan(p,rank,limit,steps,mode,count,seeds,random,input,out,stats,ms,index,known,rows,offset,descent,nullptr);
}

// Six counters per launch: tests, circuits per free axis, terms dropped,
// maximum circuit size. Hit=2 denotes an already emitted terminal lane.
extern "C" EXPORT int discover_walk_circuits(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,const Form *input,Form *out,WalkStats *stats,float *ms,
        int *index,const uint64_t *known,int rows,int offset,int descent,unsigned *metrics){
    if(!metrics || steps<1 || steps>1024 || offset>65536-steps)return -1;
    return launchPlan(p,rank,limit,steps,mode,count,seeds,random,input,out,stats,ms,index,known,rows,offset,descent,metrics);
}

// events: blocked proposals (odd fields: basis moves), steps at 48..51, 32 snapshot positions,
// one first-return position per catalogue row, then terminal step per walk.
// The band argument is a bit mask. Bit 0 selects the original 51 band,
// bit 1 delays binary pair reductions and bit 2 opts into three extra
// event words: 49 -> 48, >49 -> 48, and steps under the delay policy.
// Bits 3-4 select the wide period (4096,128,64,256). Bit 5 enables F7 basis moves.
// Existing 0/1 calls retain identical buffer sizes and move semantics.
// Positions use (one-based local step << 16) | zero-based walk ID.
// Optional replay runs one original walk in isolated buffers. Each trace
// word encodes opcode, i, j, axis, t+1, q+1 and drop count (3/6/6/2/3/3/4 bits).
extern "C" EXPORT int discover_walk_capture(int p,int rank,int limit,int steps,int mode,
        int count,int seeds,unsigned random,const Form *input,Form *out,WalkStats *stats,float *ms,
        int *index,const uint64_t *known,int rows,int offset,int descent,unsigned *metrics,
        int band,int logical,int *events,Form *early,unsigned *trace){
    if(!metrics || !events || steps<1 || steps>1024 || offset>65536-steps ||
       (band&~63) || ((band&24) && p<3) || ((band&32) && p!=7) || ((band&3)==3) ||
       ((band&1) && (p!=2 || rank<47 || limit!=51)) ||
       ((band&2) && (p!=2 || rank<47 || limit<53 || limit>55)) ||
       logical< -1 || logical>65535 || (logical>=0 && (count!=1 || seeds!=1 || mode==Reinforce)) ||
       (trace && logical<0))return -1;
    return launchPlan(p,rank,limit,steps,mode,count,seeds,random,input,out,stats,ms,index,known,rows,
        offset,descent,metrics,band,logical,events,early,trace);
}
