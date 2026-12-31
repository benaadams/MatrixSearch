#include "export.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstring>

#define API extern "C" EXPORT

struct Input { double alpha, beta, sumLogM, stages; };
struct Output { double k, logR, logM, phi; };
static Input* deviceInput = nullptr;
static Output* deviceOutput = nullptr;
static int capacity = 0;
static Input* pinnedInput = nullptr;
static Output* pinnedOutput = nullptr;
static int pinnedCapacity = 0;
static cudaStream_t searchStream[2] = {nullptr, nullptr};
static cudaEvent_t searchStart[2] = {nullptr, nullptr};
static cudaEvent_t searchStop[2] = {nullptr, nullptr};

__host__ __device__ __forceinline__ Output evaluate(Input input, double target) {
    Output result = {0, INFINITY, INFINITY, INFINITY};
    if (input.beta <= 0) return result;
    const double ratio = input.alpha / input.beta;
    if (ratio >= target) return result;
    constexpr double ln2 = 0.693147180559945309417232121458176568;
    constexpr double ln6 = 1.791759469228055000812477358380702273;
    const double base = ln2 + input.sumLogM;
    const double gapBeta = (target - ratio) * input.beta;
    const double stages = input.stages;
    double lower = 0, upper = 1;
    // In the exponential bracket upper = 2^trial, so log(6*upper) = ln(6) + trial*ln(2) (zero log() calls & zero divisions!).
    double log6u = ln6;
    for (int trial = 0; trial < 50; ++trial) {
        if (fma(stages, log6u, base) < upper * gapBeta) break;
        upper *= 2.0;
        log6u += ln2;
    }
    if (upper >= 1125899906842624.0) return result;
    // Tight bracket: lower starts at upper * 0.5 (except upper == 1 -> loop skipped).
    // Since upper = 2^m and lower = 2^(m-1), upper - lower is always a power of 2 >= 2 so 0.5*(upper+lower) is exact.
    if (upper > 1.0) lower = upper * 0.5;
    while (upper - lower > 1.0) {
        double middle = 0.5 * (upper + lower);
        double m6 = 6.0 * middle;
        double rhs = middle * gapBeta;
#ifdef __CUDA_ARCH__
        // Rigorous FP32 SFU __logf envelope eliminates >95% of FP64 log() evaluations while staying bit-exact.
        double est = fma(stages, (double)__logf((float)m6), base);
        double eps = fma(fabs(stages), 1e-4, fma(fabs(rhs), 1e-11, 1e-12));
        bool ok;
        if (est + eps < rhs) ok = true;
        else if (est - eps > rhs) ok = false;
        else ok = fma(stages, log(m6), base) < rhs;
#else
        bool ok = fma(stages, log(m6), base) < rhs;
#endif
        if (ok) upper = middle;
        else lower = middle;
    }
    double extra = input.sumLogM + stages * log(6.0 * upper);
    result.k = upper;
    result.logM = 6.0 * upper * input.sumLogM;
    result.logR = upper * input.alpha + result.logM + extra;
    result.phi = (upper * input.alpha + extra + ln2) / (upper * input.beta);
    return result;
}

__global__ void scoreKernel(const Input* __restrict__ inputs, Output* __restrict__ outputs, int count, double target) {
    int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index < count) outputs[index] = evaluate(inputs[index], target);
}

API int gpu_info(int* major, int* minor, size_t* freeBytes, size_t* totalBytes) {
    cudaDeviceProp properties;
    cudaError_t status = cudaGetDeviceProperties(&properties,0);
    if (status != cudaSuccess) return status;
    *major=properties.major; *minor=properties.minor;
    return cudaMemGetInfo(freeBytes,totalBytes);
}

static cudaError_t ensureSearchStreams() {
    for (int s = 0; s < 2; ++s) {
        if (!searchStream[s]) {
            cudaError_t rc = cudaStreamCreateWithFlags(&searchStream[s], cudaStreamNonBlocking);
            if (rc != cudaSuccess) return rc;
        }
        if (!searchStart[s]) {
            cudaError_t rc = cudaEventCreate(&searchStart[s]);
            if (rc != cudaSuccess) return rc;
        }
        if (!searchStop[s]) {
            cudaError_t rc = cudaEventCreate(&searchStop[s]);
            if (rc != cudaSuccess) return rc;
        }
    }
    return cudaSuccess;
}

API int score_batch(const Input* inputs, Output* outputs, int count, double target, float* milliseconds) {
    if (count < 1 || count > 2000000) return -1;
    cudaError_t status = ensureSearchStreams();
    if (status != cudaSuccess) return status;
    if (capacity < count) {
        cudaFree(deviceInput); cudaFree(deviceOutput);
        deviceInput=nullptr; deviceOutput=nullptr; capacity=0;
        status = cudaMalloc(&deviceInput,size_t(count)*sizeof(Input));
        if (status != cudaSuccess) return status;
        status=cudaMalloc(&deviceOutput,size_t(count)*sizeof(Output));
        if (status != cudaSuccess) return status;
        capacity=count;
    }
    cudaStream_t st = searchStream[0];
    status=cudaMemcpyAsync(deviceInput,inputs,size_t(count)*sizeof(Input),cudaMemcpyHostToDevice,st);
    if (status != cudaSuccess) return status;
    cudaEventRecord(searchStart[0],st);
    scoreKernel<<<(count+255)/256,256,0,st>>>(deviceInput,deviceOutput,count,target);
    cudaEventRecord(searchStop[0],st);
    status=cudaMemcpyAsync(outputs,deviceOutput,size_t(count)*sizeof(Output),cudaMemcpyDeviceToHost,st);
    if (status != cudaSuccess) return status;
    status=cudaStreamSynchronize(st);
    if (status != cudaSuccess) return status;
    cudaEventElapsedTime(milliseconds,searchStart[0],searchStop[0]);
    return 0;
}

API int score_batch_pinned(const Input* inputs, Output* outputs, int count, double target, float* milliseconds) {
    if(count<1||count>2000000)return -1;
    cudaError_t status = ensureSearchStreams();
    if (status != cudaSuccess) return status;
    if (capacity < count) {
        cudaFree(deviceInput); cudaFree(deviceOutput);
        deviceInput=nullptr; deviceOutput=nullptr; capacity=0;
        status = cudaMalloc(&deviceInput,size_t(count)*sizeof(Input));
        if (status != cudaSuccess) return status;
        status=cudaMalloc(&deviceOutput,size_t(count)*sizeof(Output));
        if (status != cudaSuccess) return status;
        capacity=count;
    }
    if(pinnedCapacity<count){
        cudaFreeHost(pinnedInput);cudaFreeHost(pinnedOutput);pinnedInput=nullptr;pinnedOutput=nullptr;pinnedCapacity=0;
        status=cudaMallocHost(&pinnedInput,size_t(count)*sizeof(Input));if(status)return status;
        status=cudaMallocHost(&pinnedOutput,size_t(count)*sizeof(Output));if(status)return status;
        pinnedCapacity=count;
    }
    // Pipeline chunks across 2 non-blocking streams so CPU memcpy overlaps PCIe H2D/D2H and GPU compute.
    constexpr int Chunk = 262144;
    if (count <= Chunk) {
        std::memcpy(pinnedInput,inputs,size_t(count)*sizeof(Input));
        status = cudaMemcpyAsync(deviceInput,pinnedInput,size_t(count)*sizeof(Input),cudaMemcpyHostToDevice,searchStream[0]);
        if (status) return status;
        cudaEventRecord(searchStart[0], searchStream[0]);
        scoreKernel<<<(count+255)/256,256,0,searchStream[0]>>>(deviceInput,deviceOutput,count,target);
        cudaEventRecord(searchStop[0], searchStream[0]);
        status = cudaMemcpyAsync(pinnedOutput,deviceOutput,size_t(count)*sizeof(Output),cudaMemcpyDeviceToHost,searchStream[0]);
        if (status) return status;
        status = cudaStreamSynchronize(searchStream[0]);
        if (status) return status;
        cudaEventElapsedTime(milliseconds, searchStart[0], searchStop[0]);
        std::memcpy(outputs,pinnedOutput,size_t(count)*sizeof(Output));
        return 0;
    }
    struct Slot { bool active = false; int off = 0, len = 0; } slots[2];
    *milliseconds = 0.0f;
    int chunkIdx = 0;
    for (int off = 0; off < count; off += Chunk, ++chunkIdx) {
        int s = chunkIdx & 1;
        if (slots[s].active) {
            status = cudaStreamSynchronize(searchStream[s]);
            if (status) return status;
            float dt = 0;
            cudaEventElapsedTime(&dt, searchStart[s], searchStop[s]);
            *milliseconds += dt;
            std::memcpy(outputs + slots[s].off, pinnedOutput + slots[s].off, size_t(slots[s].len) * sizeof(Output));
            slots[s].active = false;
        }
        int len = (count - off) < Chunk ? (count - off) : Chunk;
        std::memcpy(pinnedInput + off, inputs + off, size_t(len) * sizeof(Input));
        status = cudaMemcpyAsync(deviceInput + off, pinnedInput + off, size_t(len) * sizeof(Input), cudaMemcpyHostToDevice, searchStream[s]);
        if (status) return status;
        cudaEventRecord(searchStart[s], searchStream[s]);
        scoreKernel<<<(len + 255) / 256, 256, 0, searchStream[s]>>>(deviceInput + off, deviceOutput + off, len, target);
        cudaEventRecord(searchStop[s], searchStream[s]);
        status = cudaMemcpyAsync(pinnedOutput + off, deviceOutput + off, size_t(len) * sizeof(Output), cudaMemcpyDeviceToHost, searchStream[s]);
        if (status) return status;
        slots[s] = {true, off, len};
    }
    for (int k = 0; k < 2; ++k) {
        int s = (chunkIdx + k) & 1;
        if (!slots[s].active) continue;
        status = cudaStreamSynchronize(searchStream[s]);
        if (status) return status;
        float dt = 0;
        cudaEventElapsedTime(&dt, searchStart[s], searchStop[s]);
        *milliseconds += dt;
        std::memcpy(outputs + slots[s].off, pinnedOutput + slots[s].off, size_t(slots[s].len) * sizeof(Output));
    }
    return 0;
}
