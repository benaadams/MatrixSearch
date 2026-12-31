#include "export.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>

namespace {
using Mask = std::uint64_t;
using Word = std::uint32_t;
constexpr int Tile = 1 << 17;
constexpr int Slots = 2;
constexpr int Threads = 256;
constexpr int Groups = 6;
static_assert(Tile % 32 == 0 && Threads % 32 == 0);

// The axis-independent kernel receives the two remaining 16-bit legs.
struct Pairs { Word term[48]; };
struct Matrix { uint4 lo, hi; };
static_assert(sizeof(Matrix) == 32);

__device__ __forceinline__ Word rows(Word left, Word right) {
    return ((0u - (left & 1u)) & right) |
           ((0u - ((left >> 1) & 1u)) & (right << 16));
}

// One block builds eight rows of all subset sums for eight products.
// Both halves of a lookup share one 32-byte memory sector.
__global__ void prepare(Pairs pairs, Matrix* table, Word* invalid) {
    int group = blockIdx.x / 2, half = blockIdx.x % 2;
    Word bits = threadIdx.x;
    uint4 v = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        Word term = pairs.term[8 * group + j];
        Word left = term >> (half * 8);
        Word right = (term >> 16) & (0u - ((bits >> j) & 1u));
        v.x ^= rows(left, right);
        v.y ^= rows(left >> 2, right);
        v.z ^= rows(left >> 4, right);
        v.w ^= rows(left >> 6, right);
    }
    Matrix& entry = table[group * 256 + bits];
    if (half) entry.hi = v;
    else entry.lo = v;
    if (!blockIdx.x && bits < Slots) invalid[bits] = 0;
}

// Set the high bit of each nonzero halfword, without cross-halfword carry.
__device__ __forceinline__ Word nonzero(Word x) {
    return ((x & 0x7fff7fffu) + 0x7fff7fffu) | x;
}

__device__ __forceinline__ bool rankOne(const Matrix* __restrict__ table, Mask mask) {
    Word x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0, x5 = 0, x6 = 0, x7 = 0;
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const Matrix* e = table + g * 256 + ((mask >> (8 * g)) & 255);
        uint4 lo = __ldg(&e->lo), hi = __ldg(&e->hi);
        x0 ^= lo.x; x1 ^= lo.y; x2 ^= lo.z; x3 ^= lo.w;
        x4 ^= hi.x; x5 ^= hi.y; x6 ^= hi.z; x7 ^= hi.w;
    }
    // Over F2 all nonzero rows must equal their bitwise union. Exclude
    // the zero matrix even when the support itself is nonempty.
    Word pattern = x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7;
    pattern |= (pattern >> 16) | (pattern << 16);
    Word bad = (nonzero(x0) & nonzero(x0 ^ pattern))
             | (nonzero(x1) & nonzero(x1 ^ pattern))
             | (nonzero(x2) & nonzero(x2 ^ pattern))
             | (nonzero(x3) & nonzero(x3 ^ pattern))
             | (nonzero(x4) & nonzero(x4 ^ pattern))
             | (nonzero(x5) & nonzero(x5 ^ pattern))
             | (nonzero(x6) & nonzero(x6 ^ pattern))
             | (nonzero(x7) & nonzero(x7 ^ pattern));
    return pattern != 0 && !(bad & 0x80008000u);
}

__global__ void search(const Matrix* __restrict__ table, const Mask* __restrict__ masks,
                       int count, Word* __restrict__ flags, Word* __restrict__ invalid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Mask mask = i < count ? __ldg(masks + i) : 0;
    if (__any_sync(0xffffffffu, (mask >> 48) != 0) && !(i & 31)) atomicExch(invalid, 1u);
    Word hits = __ballot_sync(0xffffffffu, rankOne(table, mask));
    if (!(i & 31) && i < count) flags[i >> 5] = hits;
}

constexpr int RootBatch = 64;
constexpr Word W = 0xffffffffu;
struct AxisRows {
    Mask left[16], right[16], mixed[8];
    Word value[48];
};
struct Enumeration {
    Mask roots[RootBatch * 48];
    AxisRows axes[RootBatch * 3];
    Word counts[RootBatch * 3];
    Mask hits[RootBatch * 3 * 256];
};

// Store columns as bitsets of products. Mixing rows avoids large nullspaces
// when the first few coordinates of a root happen to be very sparse.
__global__ void encode(Enumeration* batch) {
    int id = blockIdx.x, axis = id % 3, i = threadIdx.x;
    const Mask* root = batch->roots + 48 * (id / 3);
    AxisRows& a = batch->axes[id];
    int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
    if (i < 48) a.value[i] = Word(root[i] >> c) & 65535;
    if (i >= 32) return;
    Mask column = 0;
    for (int t = 0; t < 48; ++t)
        column |= ((root[t] >> ((i < 16 ? b : c) + (i % 16))) & 1) << t;
    if (i < 16) a.left[i] = column;
    else a.right[i - 16] = column;
    __syncwarp();
    if (i < 8) {
        constexpr Word mix[] = {0xa691,0x378e,0xf153,0x7cc4,0x256f,0x89fa,0xd4b1,0x4b3d};
        Mask row = 0;
        for (Word x = mix[i]; x; x &= x - 1) row ^= a.left[__ffs(x) - 1];
        a.mixed[i] = row;
    }
}

__device__ __forceinline__ Mask broadcast(Mask x, int source) {
    return __shfl_sync(W, x, source);
}

// One warp handles one possible left-factor pattern on the mixed rows.
// AxisRows is 512 B per axis (100% L1-resident), so read-only __ldg avoids a block barrier.
template<int Bits>
__global__ void __launch_bounds__(128) enumerate(Enumeration* __restrict__ batch, unsigned capacity) {
    constexpr int Rows = Bits / 2;
    int id = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const AxisRows& a = batch->axes[id];
    int pattern = (blockIdx.x * blockDim.x + tid) >> 5;
    Mask ref = pattern ? __ldg(a.mixed + __ffs(pattern) - 1) : 0;
    Mask right = __ldg(a.right + (lane & 15));
    Mask row[Rows], pivot[Rows] = {};
    #pragma unroll
    for (int j = 0; j < Rows; ++j) {
        int i = 2 * j + (lane >> 4);
        row[j] = (__ldg(a.mixed + i) ^ (((pattern >> i) & 1) ? ref : 0)) & right;
    }
    // Gauss-Jordan reduction. Each equation stays in its original lane.
    // Once pivoted it still participates in clearing later pivot columns.
    Mask free = (Mask(1) << 48) - 1;
    for (int step = 0; step < 48; ++step) {
        Mask choice = 0;
        #pragma unroll
        for (int j = 0; j < Rows; ++j)
            if (!pivot[j] && row[j]) choice = row[j];
        Word any = __ballot_sync(W, choice != 0);
        if (!any) break;
        int source = __ffs(any) - 1;
        Mask equation = broadcast(choice, source);
        Mask bit = equation & -equation;
        free ^= bit;
        bool take = source == lane;
        #pragma unroll
        for (int j = Rows - 1; j >= 0; --j) {
            if (take && !pivot[j] && row[j]) {
                pivot[j] = bit;
                take = false;
            } else if (row[j] & bit) row[j] ^= equation;
        }
    }
    if (!free) return;
    // Fail the whole axis on either bound, never publish a partial set.
    if (__popcll(free) > 7) {
        if (!lane) atomicMax(batch->counts + id, capacity + 1);
        return;
    }
    Mask selected = lane < 16 ? __ldg(a.left + lane) : ref;
    for (Mask x = free; x; x = (x - 1) & free) {
        Mask parts = 0;
        #pragma unroll
        for (int j = 0; j < Rows; ++j)
            if (__popcll(row[j] & x) & 1) parts |= pivot[j];
        Mask mask = x | __reduce_or_sync(W, Word(parts)) |
                    (Mask(__reduce_or_sync(W, Word(parts >> 32))) << 32);
        if (!(mask & (mask - 1))) continue;
        // Verify every original row. The zero pattern also covers rank-one
        // images whose left factor lies in the projection kernel.
        Word value = 0;
        for (Mask m = mask & selected; m; m &= m - 1) value ^= __ldg(a.value + __ffsll(m) - 1);
        Word common = __reduce_or_sync(W, lane < 16 ? value : 0u);
        bool ok = lane < 16 ? (!value || value == common) : (!pattern || value != 0);
        if (__all_sync(W, ok) && common && !lane) {
            Word k = atomicAdd(batch->counts + id, 1u);
            if (k < capacity) batch->hits[id * capacity + k] = mask;
        }
    }
}

// Keep the device workspace bounded regardless of input size. CUDA releases
// these resources at context teardown. Double-buffered streams overlap CPU
// staging memcpy with PCIe DMA and search kernel execution.
struct Workspace {
    cudaStream_t stream = nullptr, stream2 = nullptr;
    cudaEvent_t begin[Slots]{}, end[Slots]{}, ready = nullptr;
    Matrix* buffer = nullptr;
    Mask* staging = nullptr;
    Enumeration* batch = nullptr;
    Mask* hRoots = nullptr;
    Word* hCounts = nullptr;
    Mask* hMasks = nullptr;
    std::mutex gate;
};
Workspace& workspace(int device) {
    static std::map<int, Workspace> devices;
    static std::mutex gate;
    std::lock_guard<std::mutex> lock(gate);
    return devices[device];
}
}

#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) return int(rc); } while (0)

extern "C" EXPORT int circuit_enumerate(const Mask* roots, int count, int bits,
        int capacity, Word* counts, Mask* masks, float* ms) {
    if (!roots || !counts || !masks || !ms || count < 1 || count > RootBatch ||
        capacity < 1 || capacity > 256 || (bits != 6 && bits != 8)) return int(cudaErrorInvalidValue);
    int device;
    CHECK(cudaGetDevice(&device));
    Workspace& ws = workspace(device);
    std::lock_guard<std::mutex> lock(ws.gate);
    if (!ws.stream) CHECK(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.begin[0]) CHECK(cudaEventCreate(&ws.begin[0]));
    if (!ws.end[0]) CHECK(cudaEventCreate(&ws.end[0]));
    if (!ws.batch) CHECK(cudaMalloc(&ws.batch, sizeof(Enumeration)));
    if (!ws.hRoots) CHECK(cudaMallocHost(&ws.hRoots, RootBatch * 48 * sizeof(Mask)));
    if (!ws.hCounts) CHECK(cudaMallocHost(&ws.hCounts, RootBatch * 3 * sizeof(Word)));
    if (!ws.hMasks) CHECK(cudaMallocHost(&ws.hMasks, RootBatch * 3 * 256 * sizeof(Mask)));
    cudaStream_t stream = ws.stream;
    struct Drain {
        cudaStream_t stream;
        ~Drain() { if (stream) cudaStreamSynchronize(stream); }
    } pending{stream};
    Enumeration* batch = ws.batch;
    size_t rootBytes = 48 * count * sizeof(Mask);
    size_t countBytes = 3 * count * sizeof(Word), maskBytes = 3 * count * capacity * sizeof(Mask);
    std::memcpy(ws.hRoots, roots, rootBytes);
    CHECK(cudaMemcpyAsync(batch->roots, ws.hRoots, rootBytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaEventRecord(ws.begin[0], stream));
    CHECK(cudaMemsetAsync(batch->counts, 0, countBytes, stream));
    CHECK(cudaMemsetAsync(batch->hits, 0, maskBytes, stream));
    encode<<<3 * count, 64, 0, stream>>>(batch);
    CHECK(cudaGetLastError());
    dim3 grid((1 << bits) / 4, 3 * count);
    if (bits == 6) enumerate<6><<<grid, 128, 0, stream>>>(batch, capacity);
    else enumerate<8><<<grid, 128, 0, stream>>>(batch, capacity);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(ws.end[0], stream));
    CHECK(cudaMemcpyAsync(ws.hCounts, batch->counts, countBytes, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaMemcpyAsync(ws.hMasks, batch->hits, maskBytes, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    pending.stream = nullptr;
    std::memcpy(counts, ws.hCounts, countBytes);
    std::memcpy(masks, ws.hMasks, maskBytes);
    CHECK(cudaEventElapsedTime(ms, ws.begin[0], ws.end[0]));
    return 0;
}

// flags has ceil(count/32) output words. The trailing validity word stays
// in the native workspace. Event time covers table construction and search.
// Builds the lookup table once, then pipelines Tile chunks across 2 streams/slots.
extern "C" EXPORT int circuit_search(const Mask* terms, int axis, const Mask* masks,
                                                    int count, Word* flags, float* ms) {
    if (!terms || unsigned(axis) >= 3 || !masks || count <= 0 || !flags || !ms)
        return int(cudaErrorInvalidValue);
    Pairs pairs;
    int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
    for (int i = 0; i < 48; ++i)
        pairs.term[i] = (Word(terms[i] >> b) & 65535u) | (Word(terms[i] >> c) << 16);

    int device;
    CHECK(cudaGetDevice(&device));
    Workspace& ws = workspace(device);
    std::lock_guard<std::mutex> lock(ws.gate);
    if (!ws.stream) CHECK(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.stream2) CHECK(cudaStreamCreateWithFlags(&ws.stream2, cudaStreamNonBlocking));
    for (int s = 0; s < Slots; ++s) {
        if (!ws.begin[s]) CHECK(cudaEventCreate(&ws.begin[s]));
        if (!ws.end[s]) CHECK(cudaEventCreate(&ws.end[s]));
    }
    if (!ws.ready) CHECK(cudaEventCreateWithFlags(&ws.ready, cudaEventDisableTiming));
    constexpr int Entries = Groups * 256;
    constexpr size_t SlotMaskWords = Tile;
    constexpr size_t SlotOutWords = Tile / 32 + 1;
    constexpr size_t SlotBytes = SlotMaskWords * sizeof(Mask) + SlotOutWords * sizeof(Word);
    // Align each slot to 16 bytes.
    constexpr size_t SlotBytesAligned = (SlotBytes + 15) & ~size_t(15);
    if (!ws.buffer) CHECK(cudaMalloc(&ws.buffer, Entries * sizeof(Matrix) + Slots * SlotBytesAligned + Slots * sizeof(Word)));
    if (!ws.staging) CHECK(cudaMallocHost(&ws.staging, Slots * SlotBytesAligned));
    Matrix* table = ws.buffer;
    char* devBase = reinterpret_cast<char*>(table + Entries);
    Word* devInvalid = reinterpret_cast<Word*>(devBase + Slots * SlotBytesAligned);
    char* hostBase = reinterpret_cast<char*>(ws.staging);

    cudaStream_t streams[Slots] = { ws.stream, ws.stream2 };
    struct Pending {
        cudaStream_t s0, s1;
        ~Pending() {
            if (s0) cudaStreamSynchronize(s0);
            if (s1) cudaStreamSynchronize(s1);
        }
    } pending{ws.stream, ws.stream2};

    // Build table and clear shared invalid flag once on stream 0.
    CHECK(cudaEventRecord(ws.begin[0], streams[0]));
    prepare<<<2 * Groups, 256, 0, streams[0]>>>(pairs, table, devInvalid);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(ws.end[0], streams[0]));
    CHECK(cudaEventRecord(ws.ready, streams[0]));
    CHECK(cudaStreamWaitEvent(streams[1], ws.ready, 0));

    struct SlotState {
        bool active = false;
        int words = 0;
        Word* dstFlags = nullptr;
        Word* hostOut = nullptr;
    } state[Slots];

    *ms = 0;
    bool prepTimed = false;
    int chunkIdx = 0;
    const Mask* curMasks = masks;
    Word* curFlags = flags;
    int remaining = count;
    int failed = 0;

    while (remaining > 0) {
        int s = chunkIdx & 1;
        if (state[s].active) {
            CHECK(cudaStreamSynchronize(streams[s]));
            float elapsed = 0;
            CHECK(cudaEventElapsedTime(&elapsed, ws.begin[s], ws.end[s]));
            *ms += elapsed;
            if (state[s].hostOut[state[s].words]) failed = 1;
            std::memcpy(state[s].dstFlags, state[s].hostOut, state[s].words * sizeof(Word));
            state[s].active = false;
            if (failed) return -1;
        }
        int n = remaining < Tile ? remaining : Tile;
        int words = (n + 31) / 32;
        Mask* dIn = reinterpret_cast<Mask*>(devBase + s * SlotBytesAligned);
        Word* dOut = reinterpret_cast<Word*>(dIn + SlotMaskWords);
        Mask* hIn = reinterpret_cast<Mask*>(hostBase + s * SlotBytesAligned);
        Word* hOut = reinterpret_cast<Word*>(hIn + SlotMaskWords);

        std::memcpy(hIn, curMasks, n * sizeof(Mask));
        CHECK(cudaMemcpyAsync(dIn, hIn, n * sizeof(Mask), cudaMemcpyHostToDevice, streams[s]));
        if (!prepTimed && s == 0) {
            CHECK(cudaEventSynchronize(ws.end[0]));
            float prepMs = 0;
            CHECK(cudaEventElapsedTime(&prepMs, ws.begin[0], ws.end[0]));
            *ms += prepMs;
            prepTimed = true;
        }
        CHECK(cudaEventRecord(ws.begin[s], streams[s]));
        search<<<(n + Threads - 1) / Threads, Threads, 0, streams[s]>>>(table, dIn, n, dOut, devInvalid + s);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(ws.end[s], streams[s]));
        CHECK(cudaMemcpyAsync(hOut, dOut, words * sizeof(Word), cudaMemcpyDeviceToHost, streams[s]));
        CHECK(cudaMemcpyAsync(hOut + words, devInvalid + s, sizeof(Word), cudaMemcpyDeviceToHost, streams[s]));

        state[s] = { true, words, curFlags, hOut };
        remaining -= n;
        curMasks += n;
        curFlags += words;
        chunkIdx++;
    }
    for (int k = 0; k < Slots; ++k) {
        int s = (chunkIdx + k) & 1;
        if (!state[s].active) continue;
        CHECK(cudaStreamSynchronize(streams[s]));
        float elapsed = 0;
        CHECK(cudaEventElapsedTime(&elapsed, ws.begin[s], ws.end[s]));
        *ms += elapsed;
        if (state[s].hostOut[state[s].words]) failed = 1;
        std::memcpy(state[s].dstFlags, state[s].hostOut, state[s].words * sizeof(Word));
        state[s].active = false;
    }
    pending.s0 = nullptr;
    pending.s1 = nullptr;
    if (failed) return -1;
    return 0;
}
