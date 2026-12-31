#pragma once

// Each lane owns eight coordinates and either one or two coefficients.
// Narrow probes use their packed gather slot. Wide probes need 64 pivots.
constexpr int wideBytes=64*(256+64);

// The pick keeps the eight coordinates in registers: a loop with a data-dependent
// index would move the whole array to local memory.
#define PICK8(value,v,k) switch(k){ \
    case 0:value=v[0];break;case 1:value=v[1];break;case 2:value=v[2];break;case 3:value=v[3];break; \
    case 4:value=v[4];break;case 5:value=v[5];break;case 6:value=v[6];break;case 7:value=v[7];break;}

template<int P,bool Reduced> __device__ __forceinline__ int rem(int x){
    if constexpr(Reduced)return residuePos<P>(unsigned(x));
    else return residue<P>(x);
}
// Reduced: every coordinate of the sum lies in [0, P), so each remainder below has a
// nonnegative dividend and equals the two-instruction residue. Unreduced sums normalize
// into [0, P) via residue<P> so byte packing and inverses never see negative remainders.
template<int P,bool Wide,bool Reduced> __device__ __noinline__ int eliminate(Sum &s,int n,int lane,int freeAxis,
        int start,bool grouped,unsigned char *scratch,int &size){
    constexpr int width=Wide?64:10,row=Wide?320:288;
    static_assert(width*row<=(Wide?wideBytes:192*sizeof(Form)));
    int a=(freeAxis+1)%3,b=(freeAxis+2)%3;
    int slot=(start+lane)%n;
    if(!Wide && grouped){
        // Prefer terms sharing either leg with the anchor. Fill the
        // remaining slots in cyclic order without sampling duplicates.
        int position=lane;
        for(int pass=0;pass<2;pass++){
            for(int k=0;k<n;k+=32){
                int t=(start+k+lane)%n;
                bool related=s.key[a][t]==s.key[a][start] || s.key[b][t]==s.key[b][start];
                unsigned mask=__ballot_sync(~0u,k+lane<n && related==(pass==0));
                int size=__popc(mask);
                if(position>=0 && position<size){
                    for(int h=0;h<position;h++)mask&=mask-1;
                    slot=(start+k+__ffs(mask)-1)%n;
                }
                position-=size;
            }
        }
    }
    int pivot=-1,pivotHi=-1,used=0;
    // Keep the elimination loops rolled even with a 64-column bound.
    #pragma unroll 1
    for(int col=0;col<min(n,width);col++){
        int t=Wide?(start+col)%n:__shfl_sync(~0u,slot,col);
        Form x=s.f[a][t],y=s.f[b][t];
        int v[8],weight=lane==col,hi=Wide && lane+32==col;
        #pragma unroll
        for(int j=0;j<8;j++)v[j]=rem<P,Reduced>(coord(x,2*j+lane/16)*coord(y,lane%16));
        #pragma unroll 1
        for(int h=0;h<used;h++){
            int loc=__shfl_sync(~0u,h<32?pivot:pivotHi,h%32),value=0;
            PICK8(value,v,loc>>5)
            int factor=__shfl_sync(~0u,Reduced?residue<P>(value):value,loc%32);
            if(!factor)continue;
            int mult=P-factor;
            // Read all 8 bytes of lane's stored coordinates in a single 64-bit coalesced load (16-byte aligned base + 32-byte row stride).
            uint2 p=*reinterpret_cast<const uint2*>(scratch+h*row+lane*8);
            unsigned px=p.x,py=p.y;
            if constexpr(Reduced){
                // Unreduced sum stays <= 12 + 64 * 12 * 12 = 9,228 << (1 << 24), so defer reduction until after loop.
                v[0]+=mult*int(px&0xFFu);
                v[1]+=mult*int((px>>8)&0xFFu);
                v[2]+=mult*int((px>>16)&0xFFu);
                v[3]+=mult*int(px>>24);
                v[4]+=mult*int(py&0xFFu);
                v[5]+=mult*int((py>>8)&0xFFu);
                v[6]+=mult*int((py>>16)&0xFFu);
                v[7]+=mult*int(py>>24);
                const unsigned char *wPtr=scratch+h*row+256+lane;
                weight+=mult*int(wPtr[0]);
                if constexpr(Wide)hi+=mult*int(wPtr[32]);
            }else{
                v[0]=rem<P,false>(v[0]+mult*int(px&0xFFu));
                v[1]=rem<P,false>(v[1]+mult*int((px>>8)&0xFFu));
                v[2]=rem<P,false>(v[2]+mult*int((px>>16)&0xFFu));
                v[3]=rem<P,false>(v[3]+mult*int(px>>24));
                v[4]=rem<P,false>(v[4]+mult*int(py&0xFFu));
                v[5]=rem<P,false>(v[5]+mult*int((py>>8)&0xFFu));
                v[6]=rem<P,false>(v[6]+mult*int((py>>16)&0xFFu));
                v[7]=rem<P,false>(v[7]+mult*int(py>>24));
                const unsigned char *wPtr=scratch+h*row+256+lane;
                weight=rem<P,false>(weight+mult*int(wPtr[0]));
                if constexpr(Wide)hi=rem<P,false>(hi+mult*int(wPtr[32]));
            }
        }
        if constexpr(Reduced){
            #pragma unroll
            for(int j=0;j<8;j++)v[j]=residuePos<P>(unsigned(v[j]));
            weight=residuePos<P>(unsigned(weight));
            if constexpr(Wide)hi=residuePos<P>(unsigned(hi));
        }
        int nz=0;
        #pragma unroll
        for(int j=0;j<8;j++)if(v[j])nz|=1<<j;
        unsigned mask=__ballot_sync(~0u,nz!=0);
        if(!mask){
            // The previous basis columns are independent. A fundamental
            // circuit of size >=3 cannot be a sum of proportional pairs.
            int support=__popc(__ballot_sync(~0u,weight!=0));
            if constexpr(Wide)support+=__popc(__ballot_sync(~0u,hi!=0));
            if(support<3)continue;
            Form base=s.f[freeAxis][t];
            __syncwarp();
            int hole=-1,holeHi=-1;
            #pragma unroll
            for(int part=0;part<(Wide?2:1);part++){
                int w=part?hi:weight,index=part?(slot+32)%n:slot;
                if(!w)continue;
                bool ok=true;
                Form z=combine<P>(s.f[freeAxis][index],1,base,-w,ok);
                if(!zero(z))put<P>(s,freeAxis,index,z);
                else if(part)holeHi=index;
                else hole=index;
            }
            int removed=0;
            size=support;
            // Only actual nonzero weights can mark holes, even for n<64.
            while(true){
                int last=__reduce_max_sync(~0u,max(hole,holeHi));
                if(last<0)break;
                if(last==hole)hole=-1;
                if(last==holeHi)holeHi=-1;
                __syncwarp();
                --n;
                ++removed;
                if(lane<3 && last!=n){
                    s.f[lane][last]=s.f[lane][n];
                    s.key[lane][last]=s.key[lane][n];
                }
            }
            __syncwarp();
            return removed;
        }
        int lead=__ffs(mask)-1;
        int loc=__shfl_sync(~0u,(__ffs(nz)-1)*32+lane,lead),value=0;
        PICK8(value,v,loc>>5)
        int scale=inverse<P>(__shfl_sync(~0u,value,lead));
        if(lane==used)pivot=loc;
        if constexpr(Wide)if(lane+32==used)pivotHi=loc;
        unsigned char *destRow=scratch+(used++)*row;
        uint2 dOut;
        dOut.x=unsigned(rem<P,Reduced>(v[0]*scale))
            |(unsigned(rem<P,Reduced>(v[1]*scale))<<8)
            |(unsigned(rem<P,Reduced>(v[2]*scale))<<16)
            |(unsigned(rem<P,Reduced>(v[3]*scale))<<24);
        dOut.y=unsigned(rem<P,Reduced>(v[4]*scale))
            |(unsigned(rem<P,Reduced>(v[5]*scale))<<8)
            |(unsigned(rem<P,Reduced>(v[6]*scale))<<16)
            |(unsigned(rem<P,Reduced>(v[7]*scale))<<24);
        *reinterpret_cast<uint2*>(destRow+lane*8)=dOut;
        destRow[256+lane]=static_cast<unsigned char>(rem<P,Reduced>(weight*scale));
        if constexpr(Wide)destRow[288+lane]=static_cast<unsigned char>(rem<P,Reduced>(hi*scale));
        __syncwarp();
    }
    return 0;
}
#undef PICK8

template<int P,bool Wide=false> __device__ __noinline__ int circuit(Sum &s,int n,int lane,int freeAxis,
        int start,bool grouped,unsigned char *scratch,int &size){
    if constexpr(P>1){
        // Reduced forms keep every coordinate in [0, P).
        bool reduced=true;
        for(int t=lane;t<n;t+=32){
            Form x=s.f[0][t],y=s.f[1][t],z=s.f[2][t];
            reduced&=!((x.lo|x.hi|y.lo|y.hi|z.lo|z.hi)&0x8080808080808080u);
        }
        if(__all_sync(~0u,reduced))return eliminate<P,Wide,true>(s,n,lane,freeAxis,start,grouped,scratch,size);
    }
    return eliminate<P,Wide,false>(s,n,lane,freeAxis,start,grouped,scratch,size);
}
