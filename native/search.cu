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
#include <map>
#include <mutex>

#define API extern "C" EXPORT

struct Input { double alpha, beta, sumLogM, stages; };
struct Output { double k, logR, logM, phi; };

struct SearchWorkspace {
    Input* deviceInput = nullptr;
    Output* deviceOutput = nullptr;
    int capacity = 0;
    Input* pinnedInput = nullptr;
    Output* pinnedOutput = nullptr;
    int pinnedCapacity = 0;
    cudaStream_t stream[2] = {nullptr, nullptr};
    cudaEvent_t start[2] = {nullptr, nullptr};
    cudaEvent_t stop[2] = {nullptr, nullptr};
};

struct DualStreamDrain {
    cudaStream_t s0, s1;
    ~DualStreamDrain() {
        if (s0) cudaStreamSynchronize(s0);
        if (s1) cudaStreamSynchronize(s1);
    }
};

static std::mutex searchGate;
static std::map<int, SearchWorkspace> searchWorkspaces;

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
    const double scaleErr = (fabs(target) + fabs(ratio)) * input.beta * 1e-11;
    double lower = 0, upper = 1;
    // In the exponential bracket upper = 2^trial, so log(6*upper) = fma(trial, ln2, ln6) to <= 1.5 ULP;
    // verify near-boundary cases with the exact CPU predicate ratio + (base + stages*log(6*x))/(x*beta) < target.
    for (int trial = 0; trial < 50; ++trial) {
        double log6u = fma(double(trial), ln2, ln6);
        double est = fma(stages, log6u, base);
        double rhs = upper * gapBeta;
        double eps = fma(fabs(stages), 1e-11, fma(fabs(est), 1e-11, fma(upper, scaleErr, 1e-12)));
        bool ok;
        if (isfinite(est) && isfinite(rhs) && isfinite(eps) && est + eps < rhs) ok = true;
        else if (isfinite(est) && isfinite(rhs) && isfinite(eps) && est - eps > rhs) ok = false;
        else ok = (ratio + (base + stages * log(6.0 * upper)) / (upper * input.beta)) < target;
        if (ok) break;
        upper *= 2.0;
    }
    if (upper >= 1125899906842624.0) return result;
    // Since upper = 2^m passed and 2^(m-1) just failed the exact same predicate, lower = 2^(m-1) matches floor((0+upper)/2).
    if (upper > 1.0) lower = upper * 0.5;
    while (upper - lower > 1.0) {
        double middle = 0.5 * (upper + lower);
        double m6 = 6.0 * middle;
        double rhs = middle * gapBeta;
#ifdef __CUDA_ARCH__
        // Rigorous FP32 SFU __logf envelope eliminates >95% of FP64 log() evaluations while staying bit-exact with CPU Evaluate.
        double est = fma(stages, (double)__logf((float)m6), base);
        double eps = fma(fabs(stages), 1e-4, fma(fabs(est), 1e-11, fma(middle, scaleErr, 1e-12)));
        bool ok;
        if (isfinite(est) && isfinite(rhs) && isfinite(eps) && est + eps < rhs) ok = true;
        else if (isfinite(est) && isfinite(rhs) && isfinite(eps) && est - eps > rhs) ok = false;
        else ok = (ratio + (base + stages * log(m6)) / (middle * input.beta)) < target;
#else
        bool ok = (ratio + (base + stages * log(m6)) / (middle * input.beta)) < target;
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

static cudaError_t ensureSearchStreams(SearchWorkspace& ws) {
    for (int s = 0; s < 2; ++s) {
        if (!ws.stream[s]) {
            cudaError_t rc = cudaStreamCreateWithFlags(&ws.stream[s], cudaStreamNonBlocking);
            if (rc != cudaSuccess) return rc;
        }
        if (!ws.start[s]) {
            cudaError_t rc = cudaEventCreate(&ws.start[s]);
            if (rc != cudaSuccess) return rc;
        }
        if (!ws.stop[s]) {
            cudaError_t rc = cudaEventCreate(&ws.stop[s]);
            if (rc != cudaSuccess) return rc;
        }
    }
    return cudaSuccess;
}

static cudaError_t ensureSearchDevice(SearchWorkspace& ws, int count) {
    if (ws.capacity >= count) return cudaSuccess;
    if (ws.deviceInput) { cudaFree(ws.deviceInput); ws.deviceInput = nullptr; }
    if (ws.deviceOutput) { cudaFree(ws.deviceOutput); ws.deviceOutput = nullptr; }
    ws.capacity = 0;
    cudaError_t rc = cudaMalloc(&ws.deviceInput, size_t(count) * sizeof(Input));
    if (rc != cudaSuccess) return rc;
    rc = cudaMalloc(&ws.deviceOutput, size_t(count) * sizeof(Output));
    if (rc != cudaSuccess) { cudaFree(ws.deviceInput); ws.deviceInput = nullptr; return rc; }
    ws.capacity = count;
    return cudaSuccess;
}

static cudaError_t ensureSearchPinned(SearchWorkspace& ws, int count) {
    if (ws.pinnedCapacity >= count) return cudaSuccess;
    if (ws.pinnedInput) { cudaFreeHost(ws.pinnedInput); ws.pinnedInput = nullptr; }
    if (ws.pinnedOutput) { cudaFreeHost(ws.pinnedOutput); ws.pinnedOutput = nullptr; }
    ws.pinnedCapacity = 0;
    cudaError_t rc = cudaMallocHost(&ws.pinnedInput, size_t(count) * sizeof(Input));
    if (rc != cudaSuccess) return rc;
    rc = cudaMallocHost(&ws.pinnedOutput, size_t(count) * sizeof(Output));
    if (rc != cudaSuccess) { cudaFreeHost(ws.pinnedInput); ws.pinnedInput = nullptr; return rc; }
    ws.pinnedCapacity = count;
    return cudaSuccess;
}

API int score_batch(const Input* inputs, Output* outputs, int count, double target, float* milliseconds) {
    if (!inputs || !outputs || !milliseconds || count < 1 || count > 2000000) return -1;
    std::lock_guard<std::mutex> lock(searchGate);
    int device;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    SearchWorkspace& ws = searchWorkspaces[device];
    status = ensureSearchStreams(ws);
    if (status != cudaSuccess) return status;
    status = ensureSearchDevice(ws, count);
    if (status != cudaSuccess) return status;
    cudaStream_t st = ws.stream[0];
    DualStreamDrain drain{st, nullptr};
    status = cudaMemcpyAsync(ws.deviceInput, inputs, size_t(count) * sizeof(Input), cudaMemcpyHostToDevice, st);
    if (status != cudaSuccess) return status;
    status = cudaEventRecord(ws.start[0], st);
    if (status != cudaSuccess) return status;
    scoreKernel<<<(count + 255) / 256, 256, 0, st>>>(ws.deviceInput, ws.deviceOutput, count, target);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    status = cudaEventRecord(ws.stop[0], st);
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(outputs, ws.deviceOutput, size_t(count) * sizeof(Output), cudaMemcpyDeviceToHost, st);
    if (status != cudaSuccess) return status;
    status = cudaStreamSynchronize(st);
    if (status != cudaSuccess) return status;
    drain.s0 = nullptr;
    status = cudaEventElapsedTime(milliseconds, ws.start[0], ws.stop[0]);
    return status;
}

API int score_batch_pinned(const Input* inputs, Output* outputs, int count, double target, float* milliseconds) {
    if (!inputs || !outputs || !milliseconds || count < 1 || count > 2000000) return -1;
    std::lock_guard<std::mutex> lock(searchGate);
    int device;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    SearchWorkspace& ws = searchWorkspaces[device];
    status = ensureSearchStreams(ws);
    if (status != cudaSuccess) return status;
    status = ensureSearchDevice(ws, count);
    if (status != cudaSuccess) return status;
    status = ensureSearchPinned(ws, count);
    if (status != cudaSuccess) return status;

    // Pipeline chunks across 2 non-blocking streams so CPU memcpy overlaps PCIe H2D/D2H and GPU compute.
    constexpr int Chunk = 262144;
    DualStreamDrain drain{ws.stream[0], ws.stream[1]};
    if (count <= Chunk) {
        std::memcpy(ws.pinnedInput, inputs, size_t(count) * sizeof(Input));
        status = cudaMemcpyAsync(ws.deviceInput, ws.pinnedInput, size_t(count) * sizeof(Input), cudaMemcpyHostToDevice, ws.stream[0]);
        if (status != cudaSuccess) return status;
        status = cudaEventRecord(ws.start[0], ws.stream[0]);
        if (status != cudaSuccess) return status;
        scoreKernel<<<(count + 255) / 256, 256, 0, ws.stream[0]>>>(ws.deviceInput, ws.deviceOutput, count, target);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        status = cudaEventRecord(ws.stop[0], ws.stream[0]);
        if (status != cudaSuccess) return status;
        status = cudaMemcpyAsync(ws.pinnedOutput, ws.deviceOutput, size_t(count) * sizeof(Output), cudaMemcpyDeviceToHost, ws.stream[0]);
        if (status != cudaSuccess) return status;
        status = cudaStreamSynchronize(ws.stream[0]);
        if (status != cudaSuccess) return status;
        drain.s0 = drain.s1 = nullptr;
        status = cudaEventElapsedTime(milliseconds, ws.start[0], ws.stop[0]);
        if (status != cudaSuccess) return status;
        std::memcpy(outputs, ws.pinnedOutput, size_t(count) * sizeof(Output));
        return 0;
    }
    struct Slot { bool active = false; int off = 0, len = 0; } slots[2];
    *milliseconds = 0.0f;
    int chunkIdx = 0;
    for (int off = 0; off < count; off += Chunk, ++chunkIdx) {
        int s = chunkIdx & 1;
        if (slots[s].active) {
            status = cudaStreamSynchronize(ws.stream[s]);
            if (status != cudaSuccess) return status;
            float dt = 0;
            status = cudaEventElapsedTime(&dt, ws.start[s], ws.stop[s]);
            if (status != cudaSuccess) return status;
            *milliseconds += dt;
            std::memcpy(outputs + slots[s].off, ws.pinnedOutput + slots[s].off, size_t(slots[s].len) * sizeof(Output));
            slots[s].active = false;
        }
        int len = (count - off) < Chunk ? (count - off) : Chunk;
        std::memcpy(ws.pinnedInput + off, inputs + off, size_t(len) * sizeof(Input));
        status = cudaMemcpyAsync(ws.deviceInput + off, ws.pinnedInput + off, size_t(len) * sizeof(Input), cudaMemcpyHostToDevice, ws.stream[s]);
        if (status != cudaSuccess) return status;
        status = cudaEventRecord(ws.start[s], ws.stream[s]);
        if (status != cudaSuccess) return status;
        scoreKernel<<<(len + 255) / 256, 256, 0, ws.stream[s]>>>(ws.deviceInput + off, ws.deviceOutput + off, len, target);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        status = cudaEventRecord(ws.stop[s], ws.stream[s]);
        if (status != cudaSuccess) return status;
        status = cudaMemcpyAsync(ws.pinnedOutput + off, ws.deviceOutput + off, size_t(len) * sizeof(Output), cudaMemcpyDeviceToHost, ws.stream[s]);
        if (status != cudaSuccess) return status;
        slots[s] = {true, off, len};
    }
    for (int k = 0; k < 2; ++k) {
        int s = (chunkIdx + k) & 1;
        if (!slots[s].active) continue;
        status = cudaStreamSynchronize(ws.stream[s]);
        if (status != cudaSuccess) return status;
        float dt = 0;
        status = cudaEventElapsedTime(&dt, ws.start[s], ws.stop[s]);
        if (status != cudaSuccess) return status;
        *milliseconds += dt;
        std::memcpy(outputs + slots[s].off, ws.pinnedOutput + slots[s].off, size_t(slots[s].len) * sizeof(Output));
    }
    drain.s0 = drain.s1 = nullptr;
    return 0;
}
