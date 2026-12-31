#include "export.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <vector>
#include <chrono>
#include <cmath>
#include <algorithm>

#define API extern "C" EXPORT
#define CUDA_CHECK(call) do { cudaError_t status=(call); if(status!=cudaSuccess) return (int)status; } while(0)
#define BLAS_CHECK(call) do { cublasStatus_t status=(call); if(status!=CUBLAS_STATUS_SUCCESS) return 10000+(int)status; } while(0)

struct DeviceMemory {
    void* pointer=nullptr;
    ~DeviceMemory(){cudaFree(pointer);}
    int allocate(size_t bytes){return (int)cudaMalloc(&pointer,bytes);}
    float* floats(){return (float*)pointer;}
    double* doubles(){return (double*)pointer;}
};
struct BlasHandle { cublasHandle_t handle=nullptr; ~BlasHandle(){if(handle)cublasDestroy(handle);} };
struct EventPair { cudaEvent_t start=nullptr,stop=nullptr; ~EventPair(){if(start)cudaEventDestroy(start);if(stop)cudaEventDestroy(stop);} };

__global__ void pack(const float* left,const float* right,float* packedLeft,float* packedRight,const int* coefficients,int side,int block,int rank,int batches) {
    int small=(side+block-1)/block;
    size_t index=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t total=(size_t)batches*rank*small*small;
    if(index>=total)return;
    int column=index%small,row=(index/small)%small,term=(index/(small*small))%rank,batch=index/((size_t)small*small*rank);
    float sumLeft=0,sumRight=0;
    for(int blockRow=0;blockRow<block;blockRow++)for(int blockColumn=0;blockColumn<block;blockColumn++){
        int sourceRow=blockRow*small+row,sourceColumn=blockColumn*small+column;
        if(sourceRow<side&&sourceColumn<side){
            size_t source=(size_t)batch*side*side+sourceRow*side+sourceColumn;
            int offset=term*3*block*block+blockRow*block+blockColumn;
            sumLeft+=coefficients[offset]*left[source];
            sumRight+=coefficients[offset+block*block]*right[source];
        }
    }
    packedLeft[index]=sumLeft;packedRight[index]=sumRight;
}

__global__ void combine(const float* products,float* output,const int* coefficients,int side,int block,int rank,int batches){
    size_t index=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(size_t)batches*side*side)return;
    int small=(side+block-1)/block;
    int column=index%side,row=(index/side)%side,batch=index/((size_t)side*side);
    int blockRow=row/small,blockColumn=column/small;
    size_t entry=(row%small)*small+column%small;
    float value=0;
    for(int term=0;term<rank;term++)value+=coefficients[term*3*block*block+2*block*block+blockColumn*block+blockRow]*products[((size_t)batch*rank+term)*small*small+entry];
    output[index]=value;
}

__global__ void convertDouble(const float* source,double* destination,size_t count){size_t index=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(index<count)destination[index]=source[index];}

__global__ void packSeven(const float* left,const float* right,float* packedLeft,float* packedRight,const int* coefficients,int side,int batches){
    int small=(side+1)/2;size_t index=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(size_t)batches*small*small)return;
    int column=index%small,row=(index/small)%small,batch=index/((size_t)small*small);
    float leftValues[4],rightValues[4];
    #pragma unroll
    for(int blockIndex=0;blockIndex<4;blockIndex++){
        int sourceRow=(blockIndex/2)*small+row,sourceColumn=(blockIndex%2)*small+column;
        size_t source=(size_t)batch*side*side+sourceRow*side+sourceColumn;
        leftValues[blockIndex]=sourceRow<side&&sourceColumn<side?left[source]:0;
        rightValues[blockIndex]=sourceRow<side&&sourceColumn<side?right[source]:0;
    }
    #pragma unroll
    for(int term=0;term<7;term++){
        float sumLeft=0,sumRight=0;
        #pragma unroll
        for(int blockIndex=0;blockIndex<4;blockIndex++){
            sumLeft+=coefficients[term*12+blockIndex]*leftValues[blockIndex];
            sumRight+=coefficients[term*12+4+blockIndex]*rightValues[blockIndex];
        }
        size_t target=((size_t)batch*7+term)*small*small+row*small+column;
        packedLeft[target]=sumLeft;packedRight[target]=sumRight;
    }
}

__global__ void combineSeven(const float* products,float* output,const int* coefficients,int side,int batches){
    int small=(side+1)/2;size_t index=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(size_t)batches*small*small)return;
    int column=index%small,row=(index/small)%small,batch=index/((size_t)small*small);
    float values[7];
    #pragma unroll
    for(int term=0;term<7;term++)values[term]=products[((size_t)batch*7+term)*small*small+row*small+column];
    #pragma unroll
    for(int blockIndex=0;blockIndex<4;blockIndex++){
        int targetRow=(blockIndex/2)*small+row,targetColumn=(blockIndex%2)*small+column;
        float sum=0;
        #pragma unroll
        for(int term=0;term<7;term++)sum+=coefficients[term*12+8+(blockIndex%2)*2+blockIndex/2]*values[term];
        if(targetRow<side&&targetColumn<side)output[(size_t)batch*side*side+targetRow*side+targetColumn]=sum;
    }
}

template<int TILE>
__global__ void tiled(const float* __restrict__ left,const float* __restrict__ right,float* __restrict__ output,int side){
    __shared__ float tileLeft[TILE][TILE+1],tileRight[TILE][TILE+1];
    int row=blockIdx.y*TILE+threadIdx.y,column=blockIdx.x*TILE+threadIdx.x;
    float value=0;
    for(int inner=0;inner<side;inner+=TILE){
        tileLeft[threadIdx.y][threadIdx.x]=(row<side&&inner+threadIdx.x<side)?__ldg(left+row*side+inner+threadIdx.x):0;
        tileRight[threadIdx.y][threadIdx.x]=(column<side&&inner+threadIdx.y<side)?__ldg(right+(inner+threadIdx.y)*side+column):0;
        __syncthreads();
        #pragma unroll
        for(int index=0;index<TILE;index++)value=fmaf(tileLeft[threadIdx.y][index],tileRight[index][threadIdx.x],value);
        __syncthreads();
    }
    if(row<side&&column<side)output[row*side+column]=value;
}

__global__ void packFour(const float* __restrict__ left, const float* __restrict__ right, float* __restrict__ packedLeft, float* __restrict__ packedRight, const float* __restrict__ coefficients, int side, int rank) {
    int small = (side + 3) / 4;
    int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= small * small) return;
    int erow = entry / small, ecol = entry % small;
    float inputsLeft[16], inputsRight[16];
    #pragma unroll
    for (int block = 0; block < 16; block++) {
        int row = (block >> 2) * small + erow, column = (block & 3) * small + ecol;
        bool inside = row < side && column < side;
        inputsLeft[block] = inside ? __ldg(left + row * side + column) : 0.0f;
        inputsRight[block] = inside ? __ldg(right + row * side + column) : 0.0f;
    }
    for (int term = 0; term < rank; term++) {
        float sumLeft = 0.0f, sumRight = 0.0f;
        const float* coeff = coefficients + term * 48;
        #pragma unroll
        for (int block = 0; block < 16; block++) {
            sumLeft = fmaf(inputsLeft[block], __ldg(coeff + block), sumLeft);
            sumRight = fmaf(inputsRight[block], __ldg(coeff + 16 + block), sumRight);
        }
        packedLeft[term * small * small + entry] = sumLeft;
        packedRight[term * small * small + entry] = sumRight;
    }
}

__global__ void combineFour(const float* __restrict__ products, float* __restrict__ output, const float* __restrict__ coefficients, int side, int rank) {
    int small = (side + 3) / 4;
    int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= small * small) return;
    int erow = entry / small, ecol = entry % small;
    float sums[16] = {};
    for (int term = 0; term < rank; term++) {
        float value = __ldg(products + term * small * small + entry);
        const float* coeff = coefficients + term * 48 + 32;
        #pragma unroll
        for (int block = 0; block < 16; block++) sums[block] = fmaf(value, __ldg(coeff + block), sums[block]);
    }
    #pragma unroll
    for (int block = 0; block < 16; block++) {
        int row = (block & 3) * small + erow, column = (block >> 2) * small + ecol;
        if (row < side && column < side) output[row * side + column] = sums[block];
    }
}

API int multiply_benchmark(const float* hostLeft,const float* hostRight,float* hostOutput,int side,int mode,int block,int rank,const int* coefficients,int depth,int trials,double* residentMs,double* hostMs,double* errors,size_t* workspaceBytes){
    if(side<1||side>4096||trials<1||trials>100||depth<0||depth>2)return -1;
    size_t count=(size_t)side*side,bytes=count*sizeof(float);
    auto coldStart=std::chrono::steady_clock::now();
    DeviceMemory left,right,output,coefficientMemory,refLeft,refRight,refOutput;
    CUDA_CHECK((cudaError_t)left.allocate(bytes));CUDA_CHECK((cudaError_t)right.allocate(bytes));CUDA_CHECK((cudaError_t)output.allocate(bytes));
    BlasHandle blas;BLAS_CHECK(cublasCreate(&blas.handle));
    CUDA_CHECK(cudaMemcpy(left.pointer,hostLeft,bytes,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(right.pointer,hostRight,bytes,cudaMemcpyHostToDevice));
    double coldBase=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-coldStart).count();
    CUDA_CHECK((cudaError_t)refLeft.allocate(count*sizeof(double)));CUDA_CHECK((cudaError_t)refRight.allocate(count*sizeof(double)));CUDA_CHECK((cudaError_t)refOutput.allocate(count*sizeof(double)));
    convertDouble<<<(count+255)/256,256>>>(left.floats(),refLeft.doubles(),count);convertDouble<<<(count+255)/256,256>>>(right.floats(),refRight.doubles(),count);
    double oneDouble=1,zeroDouble=0;
    BLAS_CHECK(cublasDgemm(blas.handle,CUBLAS_OP_N,CUBLAS_OP_N,side,side,side,&oneDouble,refRight.doubles(),side,refLeft.doubles(),side,&zeroDouble,refOutput.doubles(),side));
    std::vector<double> reference(count);CUDA_CHECK(cudaMemcpy(reference.data(),refOutput.pointer,count*sizeof(double),cudaMemcpyDeviceToHost));
    auto workspaceStart=std::chrono::steady_clock::now();
    DeviceMemory packedLeft[2],packedRight[2],products[2];
    int sides[3]={side,0,0},batches[3]={1,0,0};
    *workspaceBytes=3*bytes;
    bool decomposed = mode == 2 || mode == 5 || mode == 6;
    if(decomposed){
        if(block<2||block>4||rank<1||rank>64||depth<1)return -2;
        CUDA_CHECK((cudaError_t)coefficientMemory.allocate(rank*3*block*block*sizeof(int)));
        if (mode == 6) {
            if (depth != 1 || block != 4) return -2;
            std::vector<float> weights(rank * 48);
            for (int index = 0; index < rank * 48; index++) weights[index] = coefficients[index] / 512.0f;
            CUDA_CHECK(cudaMemcpy(coefficientMemory.pointer,weights.data(),weights.size()*sizeof(float),cudaMemcpyHostToDevice));
        } else CUDA_CHECK(cudaMemcpy(coefficientMemory.pointer,coefficients,rank*3*block*block*sizeof(int),cudaMemcpyHostToDevice));
        for(int level=0;level<depth;level++){
            sides[level+1]=(sides[level]+block-1)/block;batches[level+1]=batches[level]*rank;
            size_t size=(size_t)batches[level+1]*sides[level+1]*sides[level+1]*sizeof(float);
            CUDA_CHECK((cudaError_t)packedLeft[level].allocate(size));CUDA_CHECK((cudaError_t)packedRight[level].allocate(size));CUDA_CHECK((cudaError_t)products[level].allocate(size));
            *workspaceBytes+=3*size;
        }
    }
    float one=1,zero=0;
    auto execute=[&]()->int{
        if(decomposed){
            for(int level=0;level<depth;level++){
                size_t total=(size_t)batches[level+1]*sides[level+1]*sides[level+1];
                if(mode==5&&block==2&&rank==7){total/=7;packSeven<<<(total+255)/256,256>>>(level==0?left.floats():packedLeft[level-1].floats(),level==0?right.floats():packedRight[level-1].floats(),packedLeft[level].floats(),packedRight[level].floats(),(int*)coefficientMemory.pointer,sides[level],batches[level]);}
                else if (mode == 6) packFour<<<(total/rank+255)/256,256>>>(left.floats(), right.floats(), packedLeft[level].floats(), packedRight[level].floats(), coefficientMemory.floats(), side, rank);
                else pack<<<(total+255)/256,256>>>(level==0?left.floats():packedLeft[level-1].floats(),level==0?right.floats():packedRight[level-1].floats(),packedLeft[level].floats(),packedRight[level].floats(),(int*)coefficientMemory.pointer,sides[level],block,rank,batches[level]);
            }
            int leaf=sides[depth];long long stride=(long long)leaf*leaf;
            BLAS_CHECK(cublasGemmStridedBatchedEx(blas.handle,CUBLAS_OP_N,CUBLAS_OP_N,leaf,leaf,leaf,&one,packedRight[depth-1].pointer,CUDA_R_32F,leaf,stride,packedLeft[depth-1].pointer,CUDA_R_32F,leaf,stride,&zero,products[depth-1].pointer,CUDA_R_32F,leaf,stride,batches[depth],CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
            for(int level=depth-1;level>=0;level--){
                size_t total=(size_t)batches[level]*sides[level]*sides[level];
                if(mode==5&&block==2&&rank==7){total=(size_t)batches[level]*sides[level+1]*sides[level+1];combineSeven<<<(total+255)/256,256>>>(products[level].floats(),level==0?output.floats():products[level-1].floats(),(int*)coefficientMemory.pointer,sides[level],batches[level]);}
                else if (mode == 6) combineFour<<<(sides[1]*sides[1]+255)/256,256>>>(products[level].floats(), output.floats(), coefficientMemory.floats(), side, rank);
                else combine<<<(total+255)/256,256>>>(products[level].floats(),level==0?output.floats():products[level-1].floats(),(int*)coefficientMemory.pointer,sides[level],block,rank,batches[level]);
            }
        }else if(mode==3){tiled<16><<<dim3((side+15)/16,(side+15)/16),dim3(16,16)>>>(left.floats(),right.floats(),output.floats(),side);
        }else if(mode==4){tiled<32><<<dim3((side+31)/32,(side+31)/32),dim3(32,32)>>>(left.floats(),right.floats(),output.floats(),side);
        }else{
            BLAS_CHECK(cublasGemmEx(blas.handle,CUBLAS_OP_N,CUBLAS_OP_N,side,side,side,&one,right.pointer,CUDA_R_32F,side,left.pointer,CUDA_R_32F,side,&zero,output.pointer,CUDA_R_32F,side,mode==1?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
        }
        return (int)cudaGetLastError();
    };
    int coldStatus=execute();if(coldStatus)return coldStatus;CUDA_CHECK(cudaMemcpy(hostOutput,output.pointer,bytes,cudaMemcpyDeviceToHost));
    errors[3]=coldBase+std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-workspaceStart).count();
    for(int warmup=0;warmup<3;warmup++){int status=execute();if(status)return status;}CUDA_CHECK(cudaDeviceSynchronize());
    EventPair events;CUDA_CHECK(cudaEventCreate(&events.start));CUDA_CHECK(cudaEventCreate(&events.stop));
    for(int trial=0;trial<trials;trial++){
        CUDA_CHECK(cudaEventRecord(events.start));int status=execute();if(status)return status;
        CUDA_CHECK(cudaEventRecord(events.stop));CUDA_CHECK(cudaEventSynchronize(events.stop));
        float elapsed;CUDA_CHECK(cudaEventElapsedTime(&elapsed,events.start,events.stop));residentMs[trial]=elapsed;
        auto start=std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(left.pointer,hostLeft,bytes,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(right.pointer,hostRight,bytes,cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemset(output.pointer,0,bytes));
        if(decomposed)for(int level=0;level<depth;level++)CUDA_CHECK(cudaMemset(products[level].pointer,0,(size_t)batches[level+1]*sides[level+1]*sides[level+1]*sizeof(float)));
        status=execute();if(status)return status;
        CUDA_CHECK(cudaMemcpy(hostOutput,output.pointer,bytes,cudaMemcpyDeviceToHost));
        hostMs[trial]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
    double squaredError=0,squaredReference=0,maxAbsolute=0,maxReference=0;
    for(size_t index=0;index<count;index++){
        double difference=(double)hostOutput[index]-reference[index];
        if(!std::isfinite(difference))return -3;
        squaredError+=difference*difference;squaredReference+=reference[index]*reference[index];
        maxAbsolute=std::max(maxAbsolute,std::abs(difference));maxReference=std::max(maxReference,std::abs(reference[index]));
    }
    errors[0]=maxAbsolute;errors[1]=sqrt(squaredError/std::max(squaredReference,1e-300));errors[2]=maxAbsolute/std::max(maxReference,1e-300);
    return 0;
}
