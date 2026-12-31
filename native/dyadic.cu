#include "export.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <map>
#include <mutex>

#define API extern "C" EXPORT
#define CUDA_RETURN(call) do { cudaError_t error = (call); if (error != cudaSuccess) return (int)error; } while (0)

struct DyadicOperation {
    int kind, first, second, leg, other, reserved;
    long long numerator, denominator;
    int auxiliary[48];
};
static_assert(sizeof(DyadicOperation) == 232);

struct WalkState {
    long long score, bestScore, steps, bestStep, accepted[6], rankReductions, restarts;
    int slots, bestTerms, peakSlots, guided, slack, restartPeriod;
    int bridge, pending, previousFirst, previousSecond, previousLeg, previousRatio;
    unsigned long long* visited;
    unsigned long long skipped;
    unsigned random;
};

struct RuleScratch {
    DyadicOperation operation;
    int before[96], after[96];
    int invalid, oldSlots, beforeCount, afterCount;
};

template<class Value> struct DeviceBuffer {
    Value* pointer = nullptr;
    size_t capacity = 0;
    ~DeviceBuffer() { cudaFree(pointer); }
    cudaError_t resize(size_t count) {
        if (capacity >= count) return cudaSuccess;
        cudaError_t status = cudaFree(pointer);
        pointer = nullptr; capacity = 0;
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&pointer, count * sizeof(Value));
        if (status == cudaSuccess) capacity = count;
        return status;
    }
};

// Persistent grow-only buffer for static workspaces (intentionally omits cudaFree
// in destructor to avoid CUDA calls under Windows DLL_PROCESS_DETACH).
template<class Value> struct PersistentDeviceBuffer {
    Value* pointer = nullptr;
    size_t capacity = 0;
    cudaError_t resize(size_t count) {
        if (capacity >= count && pointer) return cudaSuccess;
        if (pointer) { cudaFree(pointer); pointer = nullptr; capacity = 0; }
        cudaError_t status = cudaMalloc(&pointer, count * sizeof(Value));
        if (status == cudaSuccess) capacity = count;
        return status;
    }
};

__device__ unsigned advance(unsigned& state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}

__device__ bool zeroTerm(const int* term) {
    for (int leg = 0; leg < 3; leg++) {
        bool nonzero = false;
        for (int coordinate = 0; coordinate < 16; coordinate++) nonzero |= term[leg * 16 + coordinate] != 0;
        if (!nonzero) return true;
    }
    return false;
}

__device__ long long termScore(const int* term) {
    if (zeroTerm(term)) return 0;
    long long result = 1000000;
    for (int index = 0; index < 48; index++) result += term[index] != 0;
    return result;
}

__host__ __device__ constexpr unsigned long long zeroLegHash() {
    unsigned long long h = 1469598103934665603ULL;
    for (int i = 0; i < 16; ++i) h *= 1099511628211ULL;
    return h;
}
constexpr unsigned long long ZeroLegHash = zeroLegHash();

__device__ __forceinline__ unsigned long long appendHash(unsigned long long hash, int value) {
    return (hash ^ (unsigned)value) * 1099511628211ULL;
}

__device__ __forceinline__ unsigned long long factorHash(const int* factor) {
    unsigned long long result = 1469598103934665603ULL;
    #pragma unroll
    for (int coordinate = 0; coordinate < 16; coordinate++) result = appendHash(result, factor[coordinate]);
    return result;
}

__device__ __forceinline__ unsigned warpReduceMax(unsigned val) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, val);
#else
    unsigned m = val;
    #pragma unroll
    for (int off = 16; off; off >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, off));
    return m;
#endif
}

__device__ __forceinline__ unsigned blockMax64(unsigned val) {
    __shared__ unsigned wmax[2];
    unsigned m = warpReduceMax(val);
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = m;
    __syncthreads();
    return max(wmax[0], wmax[1]);
}

__device__ void updateHashes(const int* terms, unsigned long long* hashes, int slot) {
    if (threadIdx.x < 3) hashes[slot * 3 + threadIdx.x] = factorHash(terms + slot * 48 + threadIdx.x * 16);
}

__device__ __forceinline__ long long termScoreFromMasks(unsigned m01, unsigned m2) {
    unsigned nz0 = m01 & 0xffffu, nz1 = m01 >> 16, nz2 = m2 & 0xffffu;
    if (!nz0 || !nz1 || !nz2) return 0;
    return 1000000LL + __popc(m01) + __popc(nz2);
}

__device__ bool applyRule(int* terms, unsigned long long* hashes, WalkState& state, int capacity, int magnitude, int denominator, RuleScratch& scratch, unsigned long long* cachedF0 = nullptr, unsigned long long* cachedF1 = nullptr, unsigned long long* cachedF2 = nullptr) {
    __shared__ unsigned scoreMasks[8]; // [0..3]: before term0/1 (w0,w1); [4..7]: after term0/1 (w0,w1)
    DyadicOperation& operation = scratch.operation;
    if (threadIdx.x == 0) {
        scratch.invalid = 0; scratch.oldSlots = state.slots;
        int kind = operation.kind;
        scratch.beforeCount = kind == 5 ? 0 : (kind == 1 || kind == 3 ? 2 : 1);
        scratch.afterCount = kind == 4 ? 0 : (kind == 0 || kind == 3 ? 2 : 1);
        if (kind < 0 || kind > 5 || operation.leg < 0 || operation.leg > 2) scratch.invalid = 1;
        if (scratch.beforeCount && (operation.first < 0 || operation.first >= state.slots)) scratch.invalid = 1;
        if (scratch.beforeCount == 2 && (operation.second < 0 || operation.second >= state.slots || operation.first == operation.second)) scratch.invalid = 1;
        if (state.slots - scratch.beforeCount + scratch.afterCount > capacity) scratch.invalid = 1;
        if ((kind == 2 || kind == 3) && (!operation.denominator || operation.denominator > INT_MAX || operation.denominator < -INT_MAX || operation.numerator > INT_MAX || operation.numerator < -INT_MAX)) scratch.invalid = 1;
        if (kind == 2 && (!operation.numerator || operation.other < 0 || operation.other > 2 || operation.other == operation.leg)) scratch.invalid = 1;
    }
    __syncthreads();
    if (scratch.invalid) return false;
    int bc = scratch.beforeCount, ac = scratch.afterCount;
    for (int index = threadIdx.x; index < bc * 48; index += blockDim.x) {
        int slot = index < 48 ? operation.first : operation.second;
        scratch.before[index] = terms[slot * 48 + index % 48];
    }
    __syncthreads();
    if (threadIdx.x == 0 && operation.kind == 4 && !zeroTerm(scratch.before)) atomicOr(&scratch.invalid, 1);
    if (threadIdx.x == 0 && operation.kind == 5 && !zeroTerm(operation.auxiliary)) atomicOr(&scratch.invalid, 1);
    long long qMask = (long long)((512 / denominator) - 1);
    long long limLL = magnitude * 512LL;
    for (int index = threadIdx.x; index < ac * 48; index += blockDim.x) {
        int coordinate = index & 15, rem = index >= 48 ? index - 48 : index, leg = rem >> 4, output = index >= 48;
        long long value = 0;
        if (operation.kind == 0) {
            value = scratch.before[rem];
            if (leg == operation.leg) value = output == 0 ? operation.auxiliary[coordinate] : value - operation.auxiliary[coordinate];
        } else if (operation.kind == 1) {
            value = scratch.before[index];
            if (leg == operation.leg) value += scratch.before[index + 48];
            else if (scratch.before[index] != scratch.before[index + 48]) atomicOr(&scratch.invalid, 1);
        } else if (operation.kind == 2) {
            value = scratch.before[index];
            long long numerator = 1, divisor = 1;
            if (leg == operation.leg) { numerator = operation.numerator; divisor = operation.denominator; }
            if (leg == operation.other) { numerator = operation.denominator; divisor = operation.numerator; }
            value *= numerator;
            if (value % divisor) atomicOr(&scratch.invalid, 1);
            value /= divisor;
        } else if (operation.kind == 3) {
            value = scratch.before[index];
            if (leg == operation.leg && scratch.before[rem] != scratch.before[rem + 48]) atomicOr(&scratch.invalid, 1);
            if (output == 0 && leg == (operation.leg + 1) % 3) {
                long long product = (long long)scratch.before[index + 48] * operation.numerator;
                if (operation.denominator == 2) {
                    if (product & 1LL) atomicOr(&scratch.invalid, 1);
                    value += product >> 1;
                } else {
                    if (product % operation.denominator) atomicOr(&scratch.invalid, 1);
                    value += product / operation.denominator;
                }
            }
            if (output == 1 && leg == (operation.leg + 2) % 3) {
                long long product = (long long)scratch.before[index - 48] * operation.numerator;
                if (operation.denominator == 2) {
                    if (product & 1LL) atomicOr(&scratch.invalid, 1);
                    value -= product >> 1;
                } else {
                    if (product % operation.denominator) atomicOr(&scratch.invalid, 1);
                    value -= product / operation.denominator;
                }
            }
        } else if (operation.kind == 5) value = operation.auxiliary[index];
        if (value < -limLL || value > limLL || (value & qMask)) atomicOr(&scratch.invalid, 1);
        scratch.after[index] = value >= INT_MIN && value <= INT_MAX ? (int)value : 0;
    }
    __syncthreads();
    if (scratch.invalid) return false;
    // Compute before/after termScore masks in parallel via warp ballots (avoids 384-element serial scan on thread 0).
    int lane = threadIdx.x, wId = lane >> 5, wLane = lane & 31;
    if (bc >= 1) { unsigned m = __ballot_sync(0xffffffffu, lane < 48 && scratch.before[lane] != 0); if (!wLane) scoreMasks[wId] = m; }
    if (bc == 2) { unsigned m = __ballot_sync(0xffffffffu, lane < 48 && scratch.before[48 + lane] != 0); if (!wLane) scoreMasks[2 + wId] = m; }
    if (ac >= 1) { unsigned m = __ballot_sync(0xffffffffu, lane < 48 && scratch.after[lane] != 0); if (!wLane) scoreMasks[4 + wId] = m; }
    if (ac == 2) { unsigned m = __ballot_sync(0xffffffffu, lane < 48 && scratch.after[48 + lane] != 0); if (!wLane) scoreMasks[6 + wId] = m; }
    // Write terms and hash directly from SMEM scratch.after in parallel (no global re-read or intermediate barrier!).
    int slot0 = operation.kind == 5 ? scratch.oldSlots : operation.first;
    int slot1 = operation.kind == 0 ? scratch.oldSlots : operation.second;
    for (int index = lane; index < ac * 48; index += blockDim.x) {
        int slot = index < 48 ? slot0 : slot1;
        terms[slot * 48 + (index < 48 ? index : index - 48)] = scratch.after[index];
    }
    if (lane < ac * 3) {
        int outIdx = lane >= 3 ? 1 : 0;
        int ax = outIdx ? (lane - 3) : lane;
        int slot = outIdx ? slot1 : slot0;
        unsigned long long h = factorHash(scratch.after + outIdx * 48 + ax * 16);
        hashes[slot * 3 + ax] = h;
        if (cachedF0) {
            if (ax == 0) cachedF0[slot] = h;
            else if (ax == 1) cachedF1[slot] = h;
            else cachedF2[slot] = h;
        }
    }
    __syncthreads();
    if (operation.kind == 1 || operation.kind == 4) {
        int removed = operation.kind == 1 ? operation.second : operation.first;
        int last = scratch.oldSlots - 1;
        if (removed != last) {
            for (int index = lane; index < 48; index += blockDim.x) terms[removed * 48 + index] = terms[last * 48 + index];
            if (lane < 3) {
                unsigned long long h = hashes[last * 3 + lane];
                hashes[removed * 3 + lane] = h;
                if (cachedF0) {
                    if (lane == 0) cachedF0[removed] = h;
                    else if (lane == 1) cachedF1[removed] = h;
                    else cachedF2[removed] = h;
                }
            }
        }
    }
    if (lane == 0) {
        long long previousRank = state.score / 1000000;
        if (bc >= 1) state.score -= termScoreFromMasks(scoreMasks[0], scoreMasks[1]);
        if (bc == 2) state.score -= termScoreFromMasks(scoreMasks[2], scoreMasks[3]);
        if (ac >= 1) state.score += termScoreFromMasks(scoreMasks[4], scoreMasks[5]);
        if (ac == 2) state.score += termScoreFromMasks(scoreMasks[6], scoreMasks[7]);
        state.rankReductions += state.score / 1000000 < previousRank;
        state.slots += ac - bc;
        state.peakSlots = max(state.peakSlots, state.slots);
        state.accepted[operation.kind]++;
    }
    __syncthreads();
    return true;
}

constexpr int historySize = 1024;

__global__ void initialize(const int* initial, int initialTerms, int* terms, unsigned long long* hashes, int* best, WalkState* states, int capacity, unsigned seed, unsigned walkOffset, int policy, unsigned long long* history = nullptr) {
    int walk = blockIdx.x;
    int* current = terms + (size_t)walk * capacity * 48;
    unsigned long long* currentHashes = hashes + (size_t)walk * capacity * 3;
    if (policy == 4)
        for (int index = threadIdx.x; index < historySize; index += blockDim.x) history[walk * historySize + index] = 0;
    for (int index = threadIdx.x; index < initialTerms * 48; index += blockDim.x) current[index] = initial[index];
    __syncthreads();
    for (int index = threadIdx.x; index < initialTerms * 3; index += blockDim.x) currentHashes[index] = factorHash(current + (index / 3) * 48 + (index % 3) * 16);
    if (threadIdx.x == 0) {
        WalkState state = {};
        state.slots = state.peakSlots = initialTerms;
        unsigned identity = walk + walkOffset;
        state.bridge = policy >= 3;
        if (policy == 4) state.visited = history + walk * historySize;
        state.guided = state.bridge || policy == 1 || (policy == 2 && identity % 32 != 31);
        int tier = (identity / 8) % 4;
        state.slack = tier == 0 ? 0 : 1 << (tier - 1);
        state.restartPeriod = 2048 << (identity % 3);
        if (state.bridge) {
            state.slack = 1 << min(tier, 2);
            state.restartPeriod = 64 << (identity % 4);
        }
        state.random = seed ^ ((walk + walkOffset + 1) * 747796405U);
        if (!state.random) state.random = 1;
        for (int index = 0; index < initialTerms; index++) {
            state.score += termScore(current + index * 48);
            if (!zeroTerm(current + index * 48)) {
                if (best) for (int coordinate = 0; coordinate < 48; coordinate++) best[((size_t)walk * initialTerms + state.bestTerms) * 48 + coordinate] = current[index * 48 + coordinate];
                state.bestTerms++;
            }
        }
        state.bestScore = state.score; states[walk] = state;
    }
}

__device__ void propose(const int* terms, const unsigned long long* hashes, WalkState& state, int magnitude, int denominator, DyadicOperation& operation) {
    operation = {};
    operation.kind = -1;
    if (!state.slots) return;
    unsigned& random = state.random;
    int first = advance(random) % state.slots, leg = advance(random) % 3, kind = advance(random) % 6;
    bool broad = advance(random) % 100 == 0;
    operation.first = first; operation.leg = leg; operation.denominator = 1;
    const int* source = terms + first * 48;
    if (zeroTerm(source)) { operation.kind = 4; return; }
    int quantum = 512 / denominator, limit = magnitude * denominator;
    if (kind == 0) {
        operation.kind = 0;
        if (broad) {
            for (int coordinate = 0; coordinate < 16; coordinate++) operation.auxiliary[coordinate] = ((int)(advance(random) % (2 * limit + 1)) - limit) * quantum;
        } else {
            bool half = advance(random) % 2 == 0;
            for (int coordinate = 0; coordinate < 16; coordinate++) half &= source[leg * 16 + coordinate] % (2 * quantum) == 0;
            if (half) for (int coordinate = 0; coordinate < 16; coordinate++) operation.auxiliary[coordinate] = source[leg * 16 + coordinate] / 2;
            else {
                int coordinate = advance(random) % 16;
                operation.auxiliary[coordinate] = advance(random) % 2 ? ((int)(advance(random) % 17) - 8) * 64 : source[leg * 16 + coordinate];
            }
        }
        return;
    }
    if (kind == 1) {
        operation.kind = 2; operation.other = (leg + 1 + advance(random) % 2) % 3;
        operation.numerator = broad ? 1 + advance(random) % 512 : 1 << (advance(random) % 4);
        operation.denominator = broad ? 1 + advance(random) % 512 : 1 << (advance(random) % 4);
        if (advance(random) % 2) operation.numerator = -operation.numerator;
        return;
    }
    if (kind == 5) {
        if (!broad) return;
        operation.kind = 5;
        for (int coordinate = 0; coordinate < 48; coordinate++) operation.auxiliary[coordinate] = coordinate / 16 == leg ? 0 : ((int)(advance(random) % (2 * limit + 1)) - limit) * quantum;
        return;
    }
    int start = advance(random) % state.slots, partner = -1;
    for (int offset = 0; offset < state.slots; offset++) {
        int candidate = (start + offset) % state.slots;
        if (candidate == first) continue;
        bool equal = true;
        for (int factor = 0; factor < 3; factor++)
            if ((kind == 2 && factor != leg) || (kind != 2 && factor == leg)) equal &= hashes[first * 3 + factor] == hashes[candidate * 3 + factor];
        if (equal) { partner = candidate; break; }
    }
    if (partner < 0) return;
    operation.second = partner;
    operation.kind = kind == 2 ? 1 : 3;
    if (operation.kind == 3) {
        operation.numerator = 1 << (advance(random) % 4);
        if (advance(random) % 2) operation.numerator = -operation.numerator;
        operation.denominator = 1 << (advance(random) % 4);
    }
}

__device__ void proposeGuided(const int* terms, const unsigned long long* hashes, WalkState& state, int magnitude, int denominator, DyadicOperation& operation) {
    operation = {};
    operation.kind = -1;
    if (!state.slots) return;
    unsigned& random = state.random;
    int first = advance(random) % state.slots, leg = advance(random) % 3;
    operation.first = first; operation.leg = leg; operation.denominator = 1;
    if (state.steps % 4 == 0) {
        for (int offset = 0; offset < state.slots; offset++) {
            int candidate = (first + offset) % state.slots;
            if (zeroTerm(terms + candidate * 48)) { operation.kind = 4; operation.first = candidate; return; }
        }
    }
    const int* source = terms + first * 48;
    if (zeroTerm(source)) { operation.kind = 4; return; }
    int choice = advance(random) % 100;
    bool canGrow = state.slots < state.bestTerms + state.slack;
    if (choice < 8 && canGrow) {
        operation.kind = 0;
        int split = advance(random) % 4;
        if (split == 0) {
            int partner = advance(random) % state.slots;
            for (int coordinate = 0; coordinate < 16; coordinate++) operation.auxiliary[coordinate] = terms[partner * 48 + leg * 16 + coordinate];
        } else if (split == 1) {
            for (int coordinate = 0; coordinate < 16; coordinate++) {
                int value = source[leg * 16 + coordinate];
                if (value % 2) { operation.kind = -1; return; }
                operation.auxiliary[coordinate] = value / 2;
            }
        } else {
            int start = advance(random) % 16;
            for (int offset = 0; offset < 16; offset++) {
                int coordinate = (start + offset) % 16;
                if (source[leg * 16 + coordinate]) { operation.auxiliary[coordinate] = source[leg * 16 + coordinate]; break; }
            }
        }
        return;
    }
    if (choice >= 8 && choice < 20) {
        operation.kind = 2; operation.other = (leg + 1 + advance(random) % 2) % 3;
        if (advance(random) % 4 != 0) {
            for (int coordinate = 0; coordinate < 16; coordinate++) if (source[leg * 16 + coordinate]) {
                operation.numerator = 512; operation.denominator = source[leg * 16 + coordinate];
                if (operation.numerator == operation.denominator) operation.kind = -1;
                return;
            }
        }
        operation.numerator = 1 << (advance(random) % 4);
        if (advance(random) % 2) operation.numerator = -operation.numerator;
        operation.denominator = 1 << (advance(random) % 4);
        return;
    }
    if (choice == 99 && canGrow && advance(random) % 100 == 0) {
        int quantum = 512 / denominator, limit = magnitude * denominator;
        operation.kind = 5;
        for (int coordinate = 0; coordinate < 48; coordinate++) operation.auxiliary[coordinate] = coordinate / 16 == leg ? 0 : ((int)(advance(random) % (2 * limit + 1)) - limit) * quantum;
        return;
    }
    int start = advance(random) % state.slots, partner = -1;
    for (int offset = 0; offset < state.slots; offset++) {
        int candidate = (start + offset) % state.slots;
        if (candidate == first) continue;
        bool same[3];
        int shared = 0;
        for (int factor = 0; factor < 3; factor++) { same[factor] = hashes[first * 3 + factor] == hashes[candidate * 3 + factor]; shared += same[factor]; }
        if (shared >= 2) {
            operation.kind = 1; operation.second = candidate;
            for (int factor = 0; factor < 3; factor++) if (!same[factor]) operation.leg = factor;
            return;
        }
        if (partner < 0 && same[leg]) partner = candidate;
        if (partner >= 0 && choice >= 50) break;
    }
    if (partner < 0) return;
    operation.kind = 3; operation.second = partner;
    if (advance(random) % 4 != 0) {
        bool input = advance(random) % 2 == 0;
        int factor = (leg + (input ? 1 : 2)) % 3;
        int coordinateStart = advance(random) % 16;
        for (int offset = 0; offset < 16; offset++) {
            int coordinate = (coordinateStart + offset) % 16;
            int left = source[factor * 16 + coordinate], right = terms[partner * 48 + factor * 16 + coordinate];
            if (left && right) { operation.numerator = input ? -left : right; operation.denominator = input ? right : left; return; }
        }
    }
    operation.numerator = 1 << (advance(random) % 4);
    if (advance(random) % 2) operation.numerator = -operation.numerator;
    operation.denominator = 1 << (advance(random) % 4);
}

__device__ unsigned bridgeNoise(unsigned seed, unsigned index) {
    unsigned value = seed ^ (index * 0x9e3779b9U);
    value ^= value >> 16;
    value *= 0x7feb352dU;
    return value ^ (value >> 15);
}

__device__ int bridgeRatio(int lane) {
    return (lane < 4 ? 2 : lane < 8 ? 1 : 4) * (lane & 2 ? -1 : 1);
}

__device__ __forceinline__ unsigned long long termKey3(unsigned long long a, unsigned long long b, unsigned long long c) {
    unsigned long long key = a * 0x9e3779b97f4a7c15ULL;
    key = (key ^ b) * 0x9e3779b97f4a7c15ULL;
    key = (key ^ c) * 0x9e3779b97f4a7c15ULL;
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebULL;
    return key ^ (key >> 31);
}

__device__ bool seen(WalkState& state, unsigned long long key) {
    if (!key || state.visited[key % historySize] != key) return false;
    atomicAdd(&state.skipped, 1ULL);
    return true;
}

__device__ void proposeBridge(const int* terms, const unsigned long long* f0Arr, const unsigned long long* f1Arr, const unsigned long long* f2Arr, WalkState& state, int capacity, int magnitude, int denominator, DyadicOperation& operation) {
    __shared__ unsigned long long subtotals[2], currentKey;
    __shared__ unsigned seed;
    __shared__ int legBuf[64];
    int lane = threadIdx.x, count = state.slots;
    if (!lane) {
        operation = {};
        operation.kind = -1;
        operation.denominator = 1;
        seed = advance(state.random);
    }
    __syncthreads();
    if (count < 2) return;
    if (state.visited) {
        unsigned long long subtotal = lane < count ? termKey3(f0Arr[lane], f1Arr[lane], f2Arr[lane]) : 0;
        for (int offset = 16; offset; offset >>= 1) subtotal += __shfl_down_sync(0xffffffffU, subtotal, offset);
        if (lane % 32 == 0) subtotals[lane / 32] = subtotal;
        __syncthreads();
        if (!lane) {
            currentKey = subtotals[0] + subtotals[1];
            state.visited[currentKey % historySize] = currentKey;
        }
        __syncthreads();
    }
    if (state.pending) {
        if (!lane) {
            operation.kind = 3;
            operation.first = state.previousFirst;
            operation.second = state.previousSecond;
            operation.leg = state.previousLeg;
        }
    } else {
        unsigned best = 0;
        if (lane < count) {
            unsigned long long f0 = f0Arr[lane], f1 = f1Arr[lane], f2 = f2Arr[lane];
            if ((f0 == ZeroLegHash || f1 == ZeroLegHash || f2 == ZeroLegHash) && zeroTerm(terms + lane * 48))
                best = (4U << 28) | lane;
            // Balanced triangle fold: every lane 0..count-1 checks <= count/2 pairs (2x fewer iterations in warp 1!).
            int half = count >> 1;
            int even = (count & 1) == 0;
            int pFirst = state.previousFirst, pSecond = state.previousSecond, pRatio = state.previousRatio;
            unsigned sVal = seed;
            for (int step = 1; step <= half; ++step) {
                if (even && step == half && lane >= half) break;
                int other = lane + step;
                if (other >= count) other -= count;
                int mask = (f0 == f0Arr[other]) |
                    ((f1 == f1Arr[other]) << 1) |
                    ((f2 == f2Arr[other]) << 2);
                if (!mask) continue;
                int hi = lane > other ? lane : other;
                int lo = lane > other ? other : lane;
                bool repeated = pRatio && ((hi == pFirst && lo == pSecond) || (hi == pSecond && lo == pFirst));
                unsigned priority = __popc(mask) >= 2 ? 3 : repeated ? 1 : 2;
                unsigned pair = hi | (lo << 6) | (mask << 12);
                best = max(best, (priority << 28) | ((bridgeNoise(sVal, pair) & 8191) << 15) | pair);
            }
        }
        unsigned winnerChoice = blockMax64(best);
        if (!lane) {
            int priority = winnerChoice >> 28, mask = (winnerChoice >> 12) & 7;
            operation.first = winnerChoice & 63;
            operation.second = (winnerChoice >> 6) & 63;
            if (priority == 4) operation.kind = 4;
            else if (priority == 3) {
                operation.kind = 1;
                operation.leg = mask == 7 ? seed % 3 : __ffs(7 ^ mask) - 1;
            } else if (count < min(64, min(capacity, state.bestTerms + state.slack)) &&
                       (!priority || seed % (priority == 1 ? 4 : 32) == 0)) {
                operation.kind = 0;
                operation.first = (seed >> 8) % count;
                operation.leg = (seed >> 16) % 3;
            } else if (priority) {
                operation.kind = 3;
                operation.leg = __ffs(mask) - 1;
            }
        }
    }
    __syncthreads();
    int first = operation.first, leg = operation.leg;
    int limit = magnitude * 512, quantum = 512 / denominator;
    const unsigned long long* legArr = leg == 0 ? f0Arr : (leg == 1 ? f1Arr : f2Arr);
    if (operation.kind == 0) {
        unsigned cand = 0;
        if (lane < count && lane != first && legArr[lane] != legArr[first]) {
            int score = 32;
            bool valid = true;
            unsigned long long rest = 1469598103934665603ULL;
            for (int index = leg * 16; index < leg * 16 + 16; index++) {
                int source = terms[first * 48 + index], part = terms[lane * 48 + index];
                rest = appendHash(rest, source - part);
                valid &= abs(source - part) <= limit;
                score += (source == part && part != 0) * 2 - (source == 0 && part != 0);
            }
            if (state.visited && valid) {
                unsigned long long a = f0Arr[first], b = f1Arr[first], c = f2Arr[first];
                unsigned long long repl1 = legArr[lane];
                unsigned long long origK = termKey3(a, b, c);
                unsigned long long k1 = leg == 0 ? termKey3(repl1, b, c) : (leg == 1 ? termKey3(a, repl1, c) : termKey3(a, b, repl1));
                unsigned long long k2 = leg == 0 ? termKey3(rest, b, c) : (leg == 1 ? termKey3(a, rest, c) : termKey3(a, b, rest));
                valid = !seen(state, currentKey - origK + k1 + k2);
            }
            unsigned noise = bridgeNoise(seed, lane);
            if (valid) cand = ((score + (noise & 7)) << 16) | (noise & 0xffc0U) | lane;
        }
        unsigned winnerChoice = blockMax64(cand);
        if (!winnerChoice) { if (!lane) operation.kind = -1; return; }
        if (!lane) operation.second = winnerChoice & 63;
        if (lane < 16) operation.auxiliary[lane] = terms[(winnerChoice & 63) * 48 + leg * 16 + lane];
    } else if (operation.kind == 3) {
        int second = operation.second;
        int inputLeg = (leg + 1) % 3, outputLeg = (leg + 2) % 3;
        // Collaboratively preload all 4 needed 16-int legs into SMEM (64 threads x 1 int each).
        {
            int which = lane >> 4, coord = lane & 15;
            int srcSlot = (which & 2) ? second : first;
            int srcLeg = (which & 1) ? outputLeg : inputLeg;
            legBuf[lane] = terms[srcSlot * 48 + srcLeg * 16 + coord];
        }
        __syncthreads();
        int left = lane & 1 ? second : first, right = lane & 1 ? first : second;
        int q2Mask = 2 * quantum - 1;
        unsigned cand = 0;
        if (lane < 12) {
            int ratio = bridgeRatio(lane);
            bool inverse = state.previousRatio == -ratio && left == state.previousFirst &&
                           right == state.previousSecond && leg == state.previousLeg;
            int score = 40;
            bool valid = true;
            unsigned long long inputHash = 1469598103934665603ULL, outputHash = inputHash;
            int inputBits = 0, outputBits = 0;
            const int* leftIn = legBuf + ((lane & 1) ? 32 : 0);
            const int* leftOut = legBuf + ((lane & 1) ? 48 : 16);
            const int* rightIn = legBuf + ((lane & 1) ? 0 : 32);
            const int* rightOut = legBuf + ((lane & 1) ? 16 : 48);
            #pragma unroll
            for (int coordinate = 0; coordinate < 16; coordinate++) {
                int beforeInput = leftIn[coordinate], beforeOutput = rightOut[coordinate];
                int afterInput = 2 * beforeInput + ratio * rightIn[coordinate];
                int afterOutput = 2 * beforeOutput - ratio * leftOut[coordinate];
                valid &= abs(afterInput) <= 2 * limit && abs(afterOutput) <= 2 * limit &&
                         !(afterInput & q2Mask) && !(afterOutput & q2Mask);
                score += (beforeInput != 0) + (beforeOutput != 0) - (afterInput != 0) - (afterOutput != 0);
                inputBits |= afterInput;
                outputBits |= afterOutput;
                inputHash = appendHash(inputHash, afterInput >> 1);
                outputHash = appendHash(outputHash, afterOutput >> 1);
            }
            if (state.visited && valid) {
                unsigned long long la = f0Arr[left], lb = f1Arr[left], lc = f2Arr[left];
                unsigned long long ra = f0Arr[right], rb = f1Arr[right], rc = f2Arr[right];
                unsigned long long lK = termKey3(la, lb, lc), rK = termKey3(ra, rb, rc);
                unsigned long long lNew = inputLeg == 0 ? termKey3(inputHash, lb, lc) : (inputLeg == 1 ? termKey3(la, inputHash, lc) : termKey3(la, lb, inputHash));
                unsigned long long rNew = outputLeg == 0 ? termKey3(outputHash, rb, rc) : (outputLeg == 1 ? termKey3(ra, outputHash, rc) : termKey3(ra, rb, outputHash));
                valid = !seen(state, currentKey - lK - rK + lNew + rNew);
            }
            const unsigned long long* inArr = inputLeg == 0 ? f0Arr : (inputLeg == 1 ? f1Arr : f2Arr);
            const unsigned long long* outArr = outputLeg == 0 ? f0Arr : (outputLeg == 1 ? f1Arr : f2Arr);
            bool merge = inputHash == inArr[right] || outputHash == outArr[left];
            bool newMatch = false;
            unsigned long long fLeftLeg = legArr[left];
            unsigned long long fLeftOut = outArr[left];
            unsigned long long fRightIn = inArr[right];
            for (int slot = 0; slot < count; slot++) {
                if (slot == left || slot == right) continue;
                bool shared = legArr[slot] == fLeftLeg;
                bool matchInput = inputHash == inArr[slot];
                bool matchOutput = outputHash == outArr[slot];
                merge |= matchInput && (shared || outArr[slot] == fLeftOut);
                merge |= matchOutput && (shared || inArr[slot] == fRightIn);
                newMatch |= matchInput || matchOutput;
            }
            if (!inputBits || !outputBits) score += 512;
            else if (merge && !inverse) score += 256;
            else if (!inverse) score += 128 + (newMatch ? 6 : 0);
            unsigned noise = bridgeNoise(seed, lane);
            if (valid) cand = ((score + (noise & 7)) << 16) | (noise & 0xfff0U) | lane;
        }
        // All 12 candidates live in warp 0 (lanes 0..11), so warp-0 reduce needs zero SMEM atomics or barriers.
        if (lane < 32) {
            unsigned winnerChoice = warpReduceMax(cand);
            if (!lane) {
                if (!winnerChoice) { operation.kind = -1; return; }
                int winner = winnerChoice & 15;
                operation.first = winner & 1 ? second : first;
                operation.second = winner & 1 ? first : second;
                operation.numerator = bridgeRatio(winner);
                operation.denominator = 2;
            }
        }
    }
}

template<bool Bridge>
__global__ void walkKernel(int* terms, unsigned long long* hashes, int* best, WalkState* states, int initialTerms, int capacity, int magnitude, int denominator, int steps, bool clearStats, DyadicOperation* trace, int* traceAccepted) {
    __shared__ RuleScratch scratch;
    __shared__ int save, active, position;
    __shared__ unsigned long long sf0[Bridge ? 64 : 1], sf1[Bridge ? 64 : 1], sf2[Bridge ? 64 : 1];
    int walk = blockIdx.x;
    int* current = terms + (size_t)walk * capacity * 48;
    unsigned long long* currentHashes = hashes + (size_t)walk * capacity * 3;
    WalkState& state = states[walk];
    if (clearStats && threadIdx.x < 6) state.accepted[threadIdx.x] = 0;
    if (clearStats && threadIdx.x == 0) { state.rankReductions = 0; state.restarts = 0; state.skipped = 0; }
    if constexpr (Bridge) {
        if (threadIdx.x < state.slots) {
            sf0[threadIdx.x] = currentHashes[threadIdx.x * 3];
            sf1[threadIdx.x] = currentHashes[threadIdx.x * 3 + 1];
            sf2[threadIdx.x] = currentHashes[threadIdx.x * 3 + 2];
        }
    }
    __syncthreads();
    for (int step = 0; step < steps; step++) {
        if (state.guided && state.steps > 0 && state.steps % state.restartPeriod == 0 && state.steps - state.bestStep >= state.restartPeriod) {
            int restored = state.bestTerms;
            for (int index = threadIdx.x; index < restored * 48; index += blockDim.x) current[index] = best[(size_t)walk * initialTerms * 48 + index];
            __syncthreads();
            for (int index = threadIdx.x; index < restored * 3; index += blockDim.x) {
                unsigned long long h = factorHash(current + (index / 3) * 48 + (index % 3) * 16);
                currentHashes[index] = h;
                if constexpr (Bridge) {
                    int s = index / 3, ax = index % 3;
                    if (ax == 0) sf0[s] = h; else if (ax == 1) sf1[s] = h; else sf2[s] = h;
                }
            }
            if (threadIdx.x == 0) {
                state.slots = restored; state.score = state.bestScore; state.steps++; state.restarts++;
                state.pending = state.previousRatio = 0;
                if (trace) { DyadicOperation marker = {}; marker.kind = 6; trace[step] = marker; }
                if (traceAccepted) traceAccepted[step] = 2;
            }
            __syncthreads();
            continue;
        }
        if constexpr (Bridge) {
            proposeBridge(current, sf0, sf1, sf2, state, capacity, magnitude, denominator, scratch.operation);
            __syncthreads();
            if (!threadIdx.x && trace) trace[step] = scratch.operation;
        } else {
            if (threadIdx.x == 0) {
                if (state.guided) proposeGuided(current, currentHashes, state, magnitude, denominator, scratch.operation);
                else propose(current, currentHashes, state, magnitude, denominator, scratch.operation);
                if (trace) trace[step] = scratch.operation;
            }
            __syncthreads();
        }
        bool accepted = Bridge
            ? applyRule(current, currentHashes, state, capacity, magnitude, denominator, scratch, sf0, sf1, sf2)
            : applyRule(current, currentHashes, state, capacity, magnitude, denominator, scratch);
        if (threadIdx.x == 0) {
            state.steps++; save = state.score < state.bestScore;
            if constexpr (Bridge) {
                const DyadicOperation& move = scratch.operation;
                state.pending = accepted && move.kind == 0;
                state.previousFirst = move.first;
                state.previousSecond = move.second;
                state.previousLeg = move.leg;
                state.previousRatio = accepted && move.kind == 3 ? (int)move.numerator : 0;
            }
            if (traceAccepted) traceAccepted[step] = accepted ? 1 : 0;
            if (save) { state.bestScore = state.score; state.bestStep = state.steps; position = 0; }
        }
        __syncthreads();
        if (save) {
            for (int slot = 0; slot < state.slots; slot++) {
                if (threadIdx.x == 0) {
                    if constexpr (Bridge)
                        active = !((sf0[slot] == ZeroLegHash || sf1[slot] == ZeroLegHash || sf2[slot] == ZeroLegHash) && zeroTerm(current + slot * 48));
                    else
                        active = !zeroTerm(current + slot * 48);
                }
                __syncthreads();
                if (active) {
                    for (int coordinate = threadIdx.x; coordinate < 48; coordinate += blockDim.x) best[((size_t)walk * initialTerms + position) * 48 + coordinate] = current[slot * 48 + coordinate];
                    __syncthreads();
                    if (threadIdx.x == 0) position++;
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) state.bestTerms = position;
        }
        __syncthreads();
    }
}

__global__ void replayKernel(int* terms, unsigned long long* hashes, WalkState* state, const DyadicOperation* operations, const int* expectedBefore, const int* expectedAfter, int* statuses, int begin, int end, int capacity, int magnitude, int denominator) {
    __shared__ RuleScratch scratch;
    for (int index = begin; index < end; index++) {
        if (threadIdx.x == 0) scratch.operation = operations[index];
        __syncthreads();
        bool accepted = applyRule(terms, hashes, *state, capacity, magnitude, denominator, scratch);
        if (threadIdx.x == 0) statuses[index] = accepted ? 1 : 0;
        __syncthreads();
        if (accepted && expectedBefore && expectedAfter) {
            for (int coordinate = threadIdx.x; coordinate < scratch.beforeCount * 48; coordinate += blockDim.x)
                if (scratch.before[coordinate] != expectedBefore[(size_t)index * 96 + coordinate]) atomicExch(statuses + index, -2);
            for (int coordinate = threadIdx.x; coordinate < scratch.afterCount * 48; coordinate += blockDim.x)
                if (scratch.after[coordinate] != expectedAfter[(size_t)index * 96 + coordinate]) atomicExch(statuses + index, -3);
        }
        __syncthreads();
    }
}

__global__ void selectKernel(const int* best, const int* terms, const WalkState* states, int walks, int initialTerms, int capacity, unsigned sample, int audit, int* selected, int* metadata, long long* summary) {
    __shared__ int chosen[5];
    if (threadIdx.x == 0) {
        long long scores[4] = {LLONG_MAX, LLONG_MAX, LLONG_MAX, LLONG_MAX};
        for (int slot = 0; slot < 4; slot++) chosen[slot] = -1;
        for (int index = 0; index < 16; index++) summary[index] = 0;
        for (int walk = 0; walk < walks; walk++) {
            for (int kind = 0; kind < 6; kind++) summary[kind] += states[walk].accepted[kind];
            summary[6] = max(summary[6], (long long)states[walk].peakSlots);
            summary[7] += states[walk].slots;
            summary[8] += states[walk].score / 1000000;
            summary[9] += states[walk].score / 1000000 <= states[walk].bestTerms;
            summary[10] += states[walk].slots == capacity;
            if (states[walk].guided) summary[11] = max(summary[11], (long long)states[walk].peakSlots);
            summary[12] += !states[walk].guided;
            summary[13] += states[walk].rankReductions;
            summary[14] += states[walk].restarts;
            summary[15] += states[walk].skipped;
            long long score = states[walk].bestScore; int candidate = walk;
            for (int slot = 0; slot < 4; slot++) if (score < scores[slot]) {
                long long previous = scores[slot]; int previousIndex = chosen[slot];
                scores[slot] = score; chosen[slot] = candidate; score = previous; candidate = previousIndex;
            }
        }
        chosen[4] = sample % walks;
        for (int slot = 0; slot < 5; slot++) {
            int walk = chosen[slot];
            metadata[slot * 4] = walk;
            metadata[slot * 4 + 1] = walk < 0 ? 0 : (slot == 4 ? (audit ? states[walk].slots : 0) : states[walk].bestTerms);
            long long step = walk < 0 ? 0 : (slot == 4 ? states[walk].steps : states[walk].bestStep);
            metadata[slot * 4 + 2] = (int)(step & 0xffffffffLL); metadata[slot * 4 + 3] = (int)(step >> 32);
        }
    }
    __syncthreads();
    for (int slot = 0; slot < 5; slot++) {
        int count = metadata[slot * 4 + 1], walk = chosen[slot];
        const int* source = slot == 4 ? terms + (size_t)walk * capacity * 48 : best + (size_t)max(walk, 0) * initialTerms * 48;
        for (int index = threadIdx.x; index < count * 48; index += blockDim.x) selected[(size_t)slot * capacity * 48 + index] = source[index];
    }
}

static bool validBounds(int initialTerms, int capacity, int magnitude, int denominator) {
    return initialTerms > 0 && initialTerms <= capacity && capacity <= 8192 && magnitude >= 1 && magnitude <= 64 && denominator >= 1 && denominator <= 512 && !(denominator & (denominator - 1));
}

static bool validInitial(const int* initial, int count, int magnitude, int denominator) {
    if (!initial) return false;
    for (int index = 0; index < count * 48; index++) if (initial[index] < -magnitude * 512 || initial[index] > magnitude * 512 || initial[index] % (512 / denominator)) return false;
    return true;
}

API int dyadic_replay(const int* initial, int initialTerms, int capacity, int magnitude, int denominator, const DyadicOperation* operations, int count, const int* expectedBefore, const int* expectedAfter, int* finalTerms, int* finalCount, int* statuses, int* peakSlots) {
    if (!validBounds(initialTerms, capacity, magnitude, denominator) || !validInitial(initial, initialTerms, magnitude, denominator) || count < 0 || count > 200000 || !finalTerms || !finalCount || !peakSlots || (count && (!operations || !statuses))) return -1;
    DeviceBuffer<int> source, current, before, after, codes;
    DeviceBuffer<unsigned long long> hashes; DeviceBuffer<WalkState> state; DeviceBuffer<DyadicOperation> moves;
    CUDA_RETURN(source.resize(initialTerms * 48)); CUDA_RETURN(current.resize((size_t)capacity * 48)); CUDA_RETURN(hashes.resize((size_t)capacity * 3)); CUDA_RETURN(state.resize(1));
    CUDA_RETURN(cudaMemcpy(source.pointer, initial, initialTerms * 48 * sizeof(int), cudaMemcpyHostToDevice));
    initialize<<<1, 64>>>(source.pointer, initialTerms, current.pointer, hashes.pointer, nullptr, state.pointer, capacity, 1, 0, 0);
    CUDA_RETURN(cudaGetLastError());
    if (count) {
        CUDA_RETURN(moves.resize(count)); CUDA_RETURN(codes.resize(count));
        CUDA_RETURN(cudaMemcpy(moves.pointer, operations, count * sizeof(DyadicOperation), cudaMemcpyHostToDevice));
        if (expectedBefore && expectedAfter) {
            CUDA_RETURN(before.resize((size_t)count * 96)); CUDA_RETURN(after.resize((size_t)count * 96));
            CUDA_RETURN(cudaMemcpy(before.pointer, expectedBefore, (size_t)count * 96 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_RETURN(cudaMemcpy(after.pointer, expectedAfter, (size_t)count * 96 * sizeof(int), cudaMemcpyHostToDevice));
        }
        for (int begin = 0; begin < count; begin += 256) {
            replayKernel<<<1, 64>>>(current.pointer, hashes.pointer, state.pointer, moves.pointer, before.pointer, after.pointer, codes.pointer, begin, (begin + 256 < count ? begin + 256 : count), capacity, magnitude, denominator);
            CUDA_RETURN(cudaGetLastError());
        }
        CUDA_RETURN(cudaMemcpy(statuses, codes.pointer, count * sizeof(int), cudaMemcpyDeviceToHost));
    }
    WalkState result;
    CUDA_RETURN(cudaMemcpy(&result, state.pointer, sizeof(result), cudaMemcpyDeviceToHost));
    *finalCount = result.slots; *peakSlots = result.peakSlots;
    CUDA_RETURN(cudaMemcpy(finalTerms, current.pointer, result.slots * 48 * sizeof(int), cudaMemcpyDeviceToHost));
    return 0;
}

API int dyadic_trace(const int* initial, int initialTerms, int capacity, int magnitude, int denominator, int steps, unsigned seed, unsigned walkOffset, int policy, DyadicOperation* operations, int* statuses, int* finalTerms, int* finalCount) {
    if (!validBounds(initialTerms, capacity, magnitude, denominator) || !validInitial(initial, initialTerms, magnitude, denominator) || policy < 0 || policy > 4 || (policy >= 3 && initialTerms > 64) || steps < 1 || steps > 8192 || !operations || !statuses || !finalTerms || !finalCount) return -1;
    DeviceBuffer<int> source, current, best, codes; DeviceBuffer<unsigned long long> hashes; DeviceBuffer<WalkState> state; DeviceBuffer<DyadicOperation> trace;
    DeviceBuffer<unsigned long long> history;
    if (policy == 4) CUDA_RETURN(history.resize(historySize));
    CUDA_RETURN(source.resize(initialTerms * 48)); CUDA_RETURN(current.resize((size_t)capacity * 48)); CUDA_RETURN(best.resize(initialTerms * 48)); CUDA_RETURN(hashes.resize((size_t)capacity * 3)); CUDA_RETURN(state.resize(1)); CUDA_RETURN(trace.resize(steps)); CUDA_RETURN(codes.resize(steps));
    CUDA_RETURN(cudaMemcpy(source.pointer, initial, initialTerms * 48 * sizeof(int), cudaMemcpyHostToDevice));
    initialize<<<1, 64>>>(source.pointer, initialTerms, current.pointer, hashes.pointer, best.pointer, state.pointer, capacity, seed, walkOffset, policy, history.pointer); CUDA_RETURN(cudaGetLastError());
    for (int begin = 0; begin < steps; begin += 64) {
        if (policy >= 3) walkKernel<true><<<1, 64>>>(current.pointer, hashes.pointer, best.pointer, state.pointer, initialTerms, capacity, magnitude, denominator, min(64, steps - begin), begin == 0, trace.pointer + begin, codes.pointer + begin);
        else walkKernel<false><<<1, 64>>>(current.pointer, hashes.pointer, best.pointer, state.pointer, initialTerms, capacity, magnitude, denominator, min(64, steps - begin), begin == 0, trace.pointer + begin, codes.pointer + begin);
        CUDA_RETURN(cudaGetLastError());
    }
    WalkState result; CUDA_RETURN(cudaMemcpy(&result, state.pointer, sizeof(result), cudaMemcpyDeviceToHost)); *finalCount = result.slots;
    CUDA_RETURN(cudaMemcpy(finalTerms, current.pointer, result.slots * 48 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_RETURN(cudaMemcpy(operations, trace.pointer, steps * sizeof(DyadicOperation), cudaMemcpyDeviceToHost)); CUDA_RETURN(cudaMemcpy(statuses, codes.pointer, steps * sizeof(int), cudaMemcpyDeviceToHost));
    return 0;
}

API int dyadic_batch_v3(const int* initial, int initialTerms, int walks, int capacity, int magnitude, int denominator, int steps, unsigned seed, unsigned walkOffset, int policy, int reset, int audit, unsigned sample, int* selected, int* metadata, long long* summary, float* milliseconds) {
    if (!validBounds(initialTerms, capacity, magnitude, denominator) || !validInitial(initial, initialTerms, magnitude, denominator) || policy < 0 || policy > 4 || (policy >= 3 && initialTerms > 64) || walks < 1 || walks > 8192 || steps < 1 || steps > 8192 || !selected || !metadata || !summary || !milliseconds) return -1;
    struct DyadicWorkspace {
        PersistentDeviceBuffer<int> source, current, best, output, selection;
        PersistentDeviceBuffer<unsigned long long> hashes, history;
        PersistentDeviceBuffer<WalkState> states;
        PersistentDeviceBuffer<long long> totals;
        int previousWalks = 0, previousCapacity = 0, previousInitial = 0, previousMagnitude = 0, previousDenominator = 0, previousPolicy = 0;
        unsigned previousOffset = 0;
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr, stop = nullptr;
    };
    struct DyadicDrain { cudaStream_t s; ~DyadicDrain() { if (s) cudaStreamSynchronize(s); } };
    static std::mutex gate;
    static std::map<int, DyadicWorkspace> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CUDA_RETURN(cudaGetDevice(&device));
    DyadicWorkspace& ws = workspaces[device];
    if (!reset && (walks != ws.previousWalks || capacity != ws.previousCapacity || initialTerms != ws.previousInitial || magnitude != ws.previousMagnitude || denominator != ws.previousDenominator || policy != ws.previousPolicy || walkOffset != ws.previousOffset)) return -2;
    if (policy == 4) CUDA_RETURN(ws.history.resize((size_t)walks * historySize));
    CUDA_RETURN(ws.source.resize(initialTerms * 48)); CUDA_RETURN(ws.current.resize((size_t)walks * capacity * 48)); CUDA_RETURN(ws.best.resize((size_t)walks * initialTerms * 48));
    CUDA_RETURN(ws.hashes.resize((size_t)walks * capacity * 3)); CUDA_RETURN(ws.states.resize(walks)); CUDA_RETURN(ws.output.resize((size_t)5 * capacity * 48)); CUDA_RETURN(ws.selection.resize(20)); CUDA_RETURN(ws.totals.resize(16));
    if (!ws.stream) CUDA_RETURN(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.start) CUDA_RETURN(cudaEventCreate(&ws.start));
    if (!ws.stop) CUDA_RETURN(cudaEventCreate(&ws.stop));
    DyadicDrain drain{ws.stream};
    CUDA_RETURN(cudaEventRecord(ws.start, ws.stream));
    if (reset) {
        CUDA_RETURN(cudaMemcpyAsync(ws.source.pointer, initial, initialTerms * 48 * sizeof(int), cudaMemcpyHostToDevice, ws.stream));
        initialize<<<walks, 64, 0, ws.stream>>>(ws.source.pointer, initialTerms, ws.current.pointer, ws.hashes.pointer, ws.best.pointer, ws.states.pointer, capacity, seed, walkOffset, policy, policy == 4 ? ws.history.pointer : nullptr); CUDA_RETURN(cudaGetLastError());
    }
    for (int begin = 0; begin < steps; begin += 256) {
        if (policy >= 3) walkKernel<true><<<walks, 64, 0, ws.stream>>>(ws.current.pointer, ws.hashes.pointer, ws.best.pointer, ws.states.pointer, initialTerms, capacity, magnitude, denominator, min(256, steps - begin), begin == 0, nullptr, nullptr);
        else walkKernel<false><<<walks, 64, 0, ws.stream>>>(ws.current.pointer, ws.hashes.pointer, ws.best.pointer, ws.states.pointer, initialTerms, capacity, magnitude, denominator, min(256, steps - begin), begin == 0, nullptr, nullptr);
        CUDA_RETURN(cudaGetLastError());
    }
    selectKernel<<<1, 128, 0, ws.stream>>>(ws.best.pointer, ws.current.pointer, ws.states.pointer, walks, initialTerms, capacity, sample, audit, ws.output.pointer, ws.selection.pointer, ws.totals.pointer); CUDA_RETURN(cudaGetLastError());
    CUDA_RETURN(cudaEventRecord(ws.stop, ws.stream));
    CUDA_RETURN(cudaMemcpyAsync(metadata, ws.selection.pointer, 20 * sizeof(int), cudaMemcpyDeviceToHost, ws.stream));
    CUDA_RETURN(cudaMemcpyAsync(summary, ws.totals.pointer, 16 * sizeof(long long), cudaMemcpyDeviceToHost, ws.stream));
    CUDA_RETURN(cudaStreamSynchronize(ws.stream));
    CUDA_RETURN(cudaEventElapsedTime(milliseconds, ws.start, ws.stop));
    for (int slot = 0; slot < 5; slot++) if (metadata[slot * 4 + 1]) CUDA_RETURN(cudaMemcpyAsync(selected + (size_t)slot * capacity * 48, ws.output.pointer + (size_t)slot * capacity * 48, metadata[slot * 4 + 1] * 48 * sizeof(int), cudaMemcpyDeviceToHost, ws.stream));
    CUDA_RETURN(cudaStreamSynchronize(ws.stream));
    drain.s = nullptr;
    ws.previousWalks = walks; ws.previousCapacity = capacity; ws.previousInitial = initialTerms; ws.previousMagnitude = magnitude; ws.previousDenominator = denominator; ws.previousPolicy = policy; ws.previousOffset = walkOffset;
    return 0;
}
