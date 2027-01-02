#include "export.h"
// Independent restarts of finite-field linear mode subproblems. One warp owns one
// restart fibre and synchronizes inside the warp only. Persistent thread-local device
// and pinned host buffers avoid per-call WDDM cudaMalloc/cudaFree stalls and fuse
// multi-system batches into minimal kernel launches.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <map>

namespace {
using byte = unsigned char;

__device__ __forceinline__ unsigned draw(unsigned &x){
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return x;
}

// Compile-time multiplicative inverse nibbles: nibble r holds r^-1 mod P for 1 <= r < P.
template<int P> __host__ __device__ constexpr uint64_t invNibbles(){
    uint64_t packed = 0;
    for(int r = 1; r < P; r++)
        for(int i = 1; i < P; i++)
            if((i * r) % P == 1) packed |= uint64_t(i) << (4 * r);
    return packed;
}

template<int P> __device__ __forceinline__ int invMod(int x){
    return int((invNibbles<P>() >> (x << 2)) & 15u);
}

// Compile-time nibble table: entry s stores nibble h = (s * h) % P for 0 <= h < P.
template<int P> __host__ __device__ constexpr uint64_t packMulRow(int s){
    uint64_t row = 0;
    for(int h = 0; h < P; h++) row |= uint64_t((s * h) % P) << (4 * h);
    return row;
}

static __constant__ const uint64_t c_mul7[7] = {
    packMulRow<7>(0), packMulRow<7>(1), packMulRow<7>(2), packMulRow<7>(3),
    packMulRow<7>(4), packMulRow<7>(5), packMulRow<7>(6)
};
static __constant__ const uint64_t c_mul11[11] = {
    packMulRow<11>(0), packMulRow<11>(1), packMulRow<11>(2), packMulRow<11>(3),
    packMulRow<11>(4), packMulRow<11>(5), packMulRow<11>(6), packMulRow<11>(7),
    packMulRow<11>(8), packMulRow<11>(9), packMulRow<11>(10)
};
static __constant__ const uint64_t c_mul13[13] = {
    packMulRow<13>(0), packMulRow<13>(1), packMulRow<13>(2), packMulRow<13>(3),
    packMulRow<13>(4), packMulRow<13>(5), packMulRow<13>(6), packMulRow<13>(7),
    packMulRow<13>(8), packMulRow<13>(9), packMulRow<13>(10), packMulRow<13>(11),
    packMulRow<13>(12)
};

template<int P> __device__ __forceinline__ uint64_t mulRow(int s){
    if constexpr (P == 7) return c_mul7[s];
    else if constexpr (P == 11) return c_mul11[s];
    else return c_mul13[s];
}

// Exact x % P for 0 <= x < 600,000,000 (all P in {7, 11, 13}) in two ALU instructions.
template<int P> __device__ __forceinline__ int modSmall(int x){
    constexpr unsigned ceilM = (~0u / unsigned(P)) + 1u;
    unsigned u = unsigned(x);
    return int(u - unsigned(P) * __umulhi(u, ceilM));
}

template<int P> __device__ __forceinline__ byte addMod(int a, int b){
    int s = a + b;
    return byte(s >= P ? s - P : s);
}

template<int P> __device__ __forceinline__ byte subMod(int a, int b){
    int d = a - b;
    return byte(d < 0 ? d + P : d);
}

// Shared scratch per warp.
// - No-minor warps allocate only hist[16] + error[rows] + point[cols].
// - Minor warps also allocate row[47] (uint16), pivot[47] (byte), and a[47*52].
//   MinorStride=52 is coprime to 32 banks for conflict-free column access.
constexpr int MinorWidth = 47, MinorStride = 52, MinorBytes = MinorWidth * MinorStride;
constexpr int SharedMinorStride = 68, SharedMinorBytes = MinorWidth * SharedMinorStride; // 47 * 68 = 3196
constexpr int SharedRowMapCap = 512;
constexpr int HistBytes = 16 * int(sizeof(int)); // 64 bytes
constexpr int RowOff = HistBytes;
constexpr int PivotOff = RowOff + ((MinorWidth * int(sizeof(uint16_t)) + 15) & ~15); // 160
constexpr int MinorMatOff = PivotOff + ((MinorWidth + 15) & ~15);                   // 208
constexpr int MinorHeaderBytes = (MinorMatOff + MinorBytes + 15) & ~15;             // 2656

// Shared-minor block header: row[47] (uint16), pivot[47] (byte), pivRow/pivScale (int[2]),
// rowMap[512] (byte), and shared [A | RHS_0..15] matrix (47 * 68 = 3196 bytes).
constexpr int SharedPivotOff = (MinorWidth * int(sizeof(uint16_t)) + 15) & ~15;               // 96
constexpr int SharedMetaOff = SharedPivotOff + ((MinorWidth + 15) & ~15);                     // 144
constexpr int SharedRowMapOff = SharedMetaOff + 16;                                           // 160
constexpr int SharedMatOff = SharedRowMapOff + SharedRowMapCap;                               // 672
constexpr int SharedBlockHeaderBytes = (SharedMatOff + SharedMinorBytes + 15) & ~15;          // 3872

template<bool DoMinor> __host__ __device__ constexpr int WarpBytes(int rows, int cols){
    if constexpr (DoMinor) return (MinorHeaderBytes + rows + cols + 15) & ~15;
    else return (HistBytes + rows + cols + 15) & ~15;
}

// Odd restarts solve a randomized minor before voting. All 16 fibres
// share its row order and active columns. Wider orbit systems cycle through
// blocks of 47 variables. Dependent columns stay at zero. A minor can be
// inconsistent, so always score the resulting point on ALL equations.
template<int P>
__device__ void minorSolve(const int * __restrict__ offset, const int * __restrict__ terms,
                           byte *error, byte *point, byte *a,
                           uint16_t *row, byte *pivot, int rows, int cols,
                           unsigned seed, bool prioritizeResidual){
    int lane = threadIdx.x & 31, n = min(rows, MinorWidth), k = min(cols, MinorWidth);
    int start = int(draw(seed) % unsigned(cols));
    int filled = 0;
    if(prioritizeResidual && rows >= 1024){
        unsigned cSeed = draw(seed);
        int nChunks = (rows + 31) >> 5;
        int cStart = int(cSeed % unsigned(nChunks));
        int cStep = int(((cSeed >> 8) & 63u) << 1) | 1;
        int lShift = int((cSeed >> 16) & 31u);
        int limit32 = min(n, 32);
        for(int c = 0; c < nChunks && filled < limit32; c++){
            int chunk = (cStart + c * cStep) % nChunks;
            int r = (chunk << 5) + lane;
            unsigned mask = __ballot_sync(0xffffffffu, r < rows && error[r] != 0);
            if(!mask) continue;
            if(!lane){
                for(int b = 0; b < 32 && filled < limit32; b++){
                    int bit = (lShift + b) & 31;
                    if(mask & (1u << bit)) row[filled++] = uint16_t((chunk << 5) + bit);
                }
            }
            filled = __shfl_sync(0xffffffffu, filled, 0);
        }
        __syncwarp();
        for(int i = lane; i < filled; i += 32) error[row[i]] |= 0x80u;
        __syncwarp();
        if(!lane && filled > 0 && filled < n && k > 0){
            int guardLimit = min(n, filled + 24);
            for(int tries = 0; tries < 48 && filled < guardLimit; tries++){
                int col = (start + int(draw(seed) % unsigned(k))) % cols;
                int base = __ldg(offset + col), end = __ldg(offset + col + 1);
                if(end <= base) continue;
                int cand = __ldg(terms + base + int(draw(seed) % unsigned(end - base))) >> 8;
                if(!(error[cand] & 0x80u)){
                    row[filled++] = uint16_t(cand);
                    error[cand] |= 0x80u;
                }
            }
        }
        filled = __shfl_sync(0xffffffffu, filled, 0);
    }
    if(!lane){
        for(int i = filled; i < n; i++){
            int last = rows - n + i, pick = int(draw(seed) % unsigned(last + 1));
            if(error[pick] & 0x80u) pick = last;
            if(filled > 0 && (error[pick] & 0x80u)){
                for(int scan = 0; scan < rows; scan++){
                    int alt = (pick + scan) % rows;
                    if(!(error[alt] & 0x80u)){ pick = alt; break; }
                }
            }
            row[i] = uint16_t(pick);
            error[pick] |= 0x80u;
        }
    }
    // Zero the minor matrix in 32-bit words (13 uint32s per row = 52 bytes, 16-byte aligned base).
    uint32_t *a32 = reinterpret_cast<uint32_t*>(a);
    int totalWords = n * (MinorStride >> 2);
    for(int w = lane; w < totalWords; w += 32) a32[w] = 0u;
    __syncwarp();

    const bool uniqueRows = !prioritizeResidual || rows < 1024 || (((rows + 31) >> 5) & (((rows + 31) >> 5) - 1)) == 0;
    for(int i = lane; i < n; i += 32){
        int rr = row[i];
        byte ev = error[rr] & 0x0Fu;
        a[i * MinorStride + k] = ev;
        if(uniqueRows) error[rr] = byte(ev | 0x80u | ((i & 7) << 4));
    }
    __syncwarp();

    // Coalesced warp-per-column gather: all 32 lanes stream consecutive CSC entries
    // and scatter matching rows into the minor using the O(1) error[] tag.
    for(int j = 0; j < k; j++){
        int col = start + j;
        if(col >= cols) col -= cols;
        int base = __ldg(offset + col), end = __ldg(offset + col + 1);
        for(int t = base + lane; t < end; t += 32){
            int h = __ldg(terms + t);
            int rr = h >> 8;
            byte tag = error[rr];
            if(tag & 0x80u){
                byte coeff = byte((h >> 4) & 15);
                if(uniqueRows){
                    int bucket = (tag >> 4) & 7;
                    for(int i = bucket; i < n; i += 8){
                        if(row[i] == rr){ a[i * MinorStride + j] = coeff; break; }
                    }
                }else{
                    for(int i = 0; i < n; i++){
                        if(row[i] == rr) a[i * MinorStride + j] = coeff;
                    }
                }
            }
        }
    }
    __syncwarp();
    for(int i = lane; i < n; i += 32) error[row[i]] &= 0x0Fu;
    __syncwarp();

    int r = 0;
    for(int j = 0; j < k && r < n; j++){
        unsigned low = __ballot_sync(0xffffffffu, lane >= r && lane < n && a[lane * MinorStride + j]);
        unsigned high = n > 32 ? __ballot_sync(0xffffffffu, lane + 32 >= r && lane + 32 < n && a[(lane + 32) * MinorStride + j]) : 0u;
        int h = low ? __ffs(low) - 1 : high ? __ffs(high) + 31 : n;
        if(h < n){
            int scale = __shfl_sync(0xffffffffu, lane == 0 ? invMod<P>(a[h * MinorStride + j]) : 0, 0);
            __syncwarp();
            uint64_t sRow = mulRow<P>(scale);
            // Scale pivot row and simultaneously build a 48-bit mask of nonzero columns > j.
            int c0 = j + lane;
            byte s0 = 0;
            if(c0 <= k){
                int v = a[h * MinorStride + c0];
                a[h * MinorStride + c0] = a[r * MinorStride + c0];
                s0 = byte((sRow >> (v << 2)) & 15u);
                a[r * MinorStride + c0] = s0;
            }
            unsigned nzLo = __ballot_sync(0xffffffffu, c0 > j && c0 <= k && s0 != 0);
            int c1 = c0 + 32;
            byte s1 = 0;
            if(c1 <= k){
                int v = a[h * MinorStride + c1];
                a[h * MinorStride + c1] = a[r * MinorStride + c1];
                s1 = byte((sRow >> (v << 2)) & 15u);
                a[r * MinorStride + c1] = s1;
            }
            unsigned nzHi = __ballot_sync(0xffffffffu, c1 <= k && s1 != 0);
            uint64_t nzRel = uint64_t(nzLo) | (uint64_t(nzHi) << 32);
            __syncwarp();

            if(!lane) pivot[r] = byte(j);
            const byte *ar = a + r * MinorStride;
            int e0 = (lane < n && lane != r) ? int(a[lane * MinorStride + j]) : 0;
            int i1 = lane + 32;
            int e1 = (i1 < n && i1 != r) ? int(a[i1 * MinorStride + j]) : 0;
            unsigned m0 = __ballot_sync(0xffffffffu, e0 != 0);
            unsigned m1 = __ballot_sync(0xffffffffu, e1 != 0);
            if(m0 | m1){
                byte *a0 = a + lane * MinorStride;
                byte *a1 = a + i1 * MinorStride;
                if(e0) a0[j] = 0;
                if(e1) a1[j] = 0;
                if(nzRel){
                    uint64_t mr0 = e0 ? mulRow<P>(P - e0) : 0ULL;
                    if(m1){
                        uint64_t mr1 = e1 ? mulRow<P>(P - e1) : 0ULL;
                        for(uint64_t bm = nzRel; bm; bm &= bm - 1ULL){
                            int c = j + (__ffsll(bm) - 1);
                            int shift = int(ar[c]) << 2;
                            if(e0){
                                int sum = int(a0[c]) + int((mr0 >> shift) & 15u);
                                a0[c] = byte(sum >= P ? sum - P : sum);
                            }
                            if(e1){
                                int sum = int(a1[c]) + int((mr1 >> shift) & 15u);
                                a1[c] = byte(sum >= P ? sum - P : sum);
                            }
                        }
                    }else{
                        for(uint64_t bm = nzRel; bm; bm &= bm - 1ULL){
                            int c = j + (__ffsll(bm) - 1);
                            int shift = int(ar[c]) << 2;
                            if(e0){
                                int sum = int(a0[c]) + int((mr0 >> shift) & 15u);
                                a0[c] = byte(sum >= P ? sum - P : sum);
                            }
                        }
                    }
                }
            }
            __syncwarp();
            r++;
        }
    }
    for(int i = lane; i < r; i += 32){
        int col = start + int(pivot[i]);
        if(col >= cols) col -= cols;
        point[col] = a[i * MinorStride + k];
    }
    __syncwarp();
    for(int i = 0; i < r; i++){
        int col = start + int(pivot[i]);
        if(col >= cols) col -= cols;
        int step = point[col];
        if(step){
            uint64_t stepRow = mulRow<P>(step);
            int cBase = __ldg(offset + col), cEnd = __ldg(offset + col + 1);
            for(int t = cBase + lane; t < cEnd; t += 32){
                int h = __ldg(terms + t);
                int rRow = h >> 8;
                int sub = int((stepRow >> (((h >> 4) & 15) << 2)) & 15u);
                error[rRow] = subMod<P>(error[rRow], sub);
            }
            __syncwarp();
        }
    }
}

struct alignas(16) SystemDesc {
    const int *offset;
    const int *terms;
    const byte *rhs;
    int *scores;
    byte *delta;
    int rows;
    int cols;
    int sides;
    int passes;
    unsigned seed;
    int warpEnd; // exclusive prefix sum of warps in this fused launch
    int16_t stationaryScore[16]; // even Prime group only, -1 if a column can improve
};

__host__ __device__ inline bool primeMode(int rows, int cols, int sides){
    return rows == 256 && sides == 16 && cols >= 40 && cols <= 47;
}

// One block per Prime fibre, with one thread counting votes per column.
// A step must beat zero strictly. If no column does, any order or subset
// of unperturbed votes leaves the initial point and residual unchanged.
template<int P>
__global__ void classify_prime_fibres(SystemDesc *descs){
    SystemDesc &d = descs[blockIdx.x];
    if(!primeMode(d.rows, d.cols, d.sides)) return;
    const int side = blockIdx.y, j = threadIdx.x;
    __shared__ byte rhs[256];
    __shared__ int votes[P][49];
    rhs[j] = d.rhs[side * 256 + j];
    int errors = __syncthreads_count(rhs[j] != 0);
    bool improves = false;
    if(j < d.cols && errors){
        int from = d.offset[j], to = d.offset[j + 1];
        // Validation ensures that rows within each column are distinct.
        if(to - from < 2 * errors){
            for(int v = 0; v < P; v++) votes[v][j] = 0;
            int best = 0;
            for(int i = from; i < to; i++){
                int h = d.terms[i];
                int v = modSmall<P>(int(rhs[h >> 8]) * (h & 15));
                int count = ++votes[v][j];
                if(v) best = max(best, count);
            }
            improves = best > votes[0][j];
        }
    }
    int moving = __syncthreads_or(improves);
    if(!j) d.stationaryScore[side] = int16_t(moving ? -1 : errors);
}

template<int P>
__device__ __forceinline__ void votePasses(
        const int * __restrict__ offset, const int * __restrict__ terms,
        byte *error, byte *point, int *hist,
        int rows, int cols, int passes, int start, int reverse, int freeze,
        unsigned &order, unsigned &rng, bool canPerturbFirst, int lane){
    for(int pass = 0; pass < passes; pass++){
        for(int k = 0; k < cols; k++){
            int j = start + (reverse ? (cols - k) : k);
            if(j >= cols) j -= cols;
            if(int(draw(order) & 7u) < freeze) continue;
            int from = __ldg(offset + j), to = __ldg(offset + j + 1);
            bool perturb = canPerturbFirst && pass == 0 && k == 0;
            int len = to - from;
            if(len == 0 && !perturb) continue;

            if(len <= 32){
                int idx = from + lane;
                bool act = idx < to;
                int h = act ? __ldg(terms + idx) : 0;
                int rRow = h >> 8;
                int e = act ? int(error[rRow]) : 0;
                unsigned nzMask = __ballot_sync(0xffffffffu, act && e != 0);
                int step = 0;
                if(nzMask){
                    int c0 = len - __popc(nzMask);
                    int nzPacked = 0;
                    if(act && e != 0){
                        int v = modSmall<P>(e * (h & 15));
                        unsigned same = __match_any_sync(nzMask, v);
                        nzPacked = (__popc(same) << 5) + (31 - v);
                    }
                    int bestNz = __reduce_max_sync(0xffffffffu, nzPacked);
                    int zeroPacked = (c0 << 5) + 31;
                    int packed = zeroPacked >= bestNz ? zeroPacked : bestNz;
                    step = 31 - (packed & 31);
                }
                if(perturb && !lane) step = 1 + int(draw(rng) % unsigned(P - 1));
                step = __shfl_sync(0xffffffffu, step, 0);
                if(step){
                    if(!lane) point[j] = addMod<P>(point[j], step);
                    uint64_t stepRow = mulRow<P>(step);
                    if(act){
                        int sub = int((stepRow >> (((h >> 4) & 15) << 2)) & 15u);
                        error[rRow] = subMod<P>(e, sub);
                    }
                }
            }else if(len <= 64){
                int idx0 = from + lane;
                int h0 = __ldg(terms + idx0);
                int e0 = int(error[h0 >> 8]);
                unsigned nz0 = __ballot_sync(0xffffffffu, e0 != 0);

                int idx1 = idx0 + 32;
                bool act1 = idx1 < to;
                int h1 = act1 ? __ldg(terms + idx1) : 0;
                int e1 = act1 ? int(error[h1 >> 8]) : 0;
                unsigned nz1 = __ballot_sync(0xffffffffu, act1 && e1 != 0);

                int step = 0;
                if(nz0 | nz1){
                    int c0 = len - __popc(nz0) - __popc(nz1);
                    if(!nz1){
                        int nzPacked = 0;
                        if(e0 != 0){
                            int v = modSmall<P>(e0 * (h0 & 15));
                            unsigned same = __match_any_sync(nz0, v);
                            nzPacked = (__popc(same) << 5) + (31 - v);
                        }
                        int bestNz = __reduce_max_sync(0xffffffffu, nzPacked);
                        int zeroPacked = (c0 << 5) + 31;
                        int packed = zeroPacked >= bestNz ? zeroPacked : bestNz;
                        step = 31 - (packed & 31);
                    }else if(!nz0){
                        int nzPacked = 0;
                        if(act1 && e1 != 0){
                            int v = modSmall<P>(e1 * (h1 & 15));
                            unsigned same = __match_any_sync(nz1, v);
                            nzPacked = (__popc(same) << 5) + (31 - v);
                        }
                        int bestNz = __reduce_max_sync(0xffffffffu, nzPacked);
                        int zeroPacked = (c0 << 5) + 31;
                        int packed = zeroPacked >= bestNz ? zeroPacked : bestNz;
                        step = 31 - (packed & 31);
                    }else{
                        if(e0 != 0){
                            int v = modSmall<P>(e0 * (h0 & 15));
                            unsigned same = __match_any_sync(nz0, v);
                            if(lane == __ffs(same) - 1) hist[v] = __popc(same);
                        }
                        __syncwarp();
                        if(act1 && e1 != 0){
                            int v = modSmall<P>(e1 * (h1 & 15));
                            unsigned same = __match_any_sync(nz1, v);
                            if(lane == __ffs(same) - 1) hist[v] += __popc(same);
                        }
                        __syncwarp();
                        int cnt = lane == 0 ? c0 : (lane < P ? hist[lane] : 0);
                        int packed = __reduce_max_sync(0xffffffffu, lane < P ? ((cnt << 5) + (31 - lane)) : 0);
                        step = 31 - (packed & 31);
                        if(lane < P) hist[lane] = 0;
                    }
                }
                if(perturb && !lane) step = 1 + int(draw(rng) % unsigned(P - 1));
                step = __shfl_sync(0xffffffffu, step, 0);
                if(step){
                    if(!lane) point[j] = addMod<P>(point[j], step);
                    uint64_t stepRow = mulRow<P>(step);
                    int sub0 = int((stepRow >> (((h0 >> 4) & 15) << 2)) & 15u);
                    error[h0 >> 8] = subMod<P>(e0, sub0);
                    if(act1){
                        int sub1 = int((stepRow >> (((h1 >> 4) & 15) << 2)) & 15u);
                        error[h1 >> 8] = subMod<P>(e1, sub1);
                    }
                }
            }else{
                int c0 = 0;
                bool hadNz = false;
                for(int base = from; base < to; base += 32){
                    int idx = base + lane;
                    bool act = idx < to;
                    int h = act ? __ldg(terms + idx) : 0;
                    int e = act ? int(error[h >> 8]) : 0;
                    unsigned nzMask = __ballot_sync(0xffffffffu, act && e != 0);
                    int chunkLen = to - base;
                    if(chunkLen > 32) chunkLen = 32;
                    c0 += chunkLen - __popc(nzMask);
                    if(nzMask){
                        hadNz = true;
                        if(act && e != 0){
                            int v = modSmall<P>(e * (h & 15));
                            unsigned same = __match_any_sync(nzMask, v);
                            if(lane == __ffs(same) - 1) hist[v] += __popc(same);
                        }
                        __syncwarp();
                    }
                }
                int step = 0;
                if(hadNz){
                    int cnt = lane == 0 ? c0 : (lane < P ? hist[lane] : 0);
                    int packed = __reduce_max_sync(0xffffffffu, lane < P ? ((cnt << 5) + (31 - lane)) : 0);
                    step = 31 - (packed & 31);
                    if(lane < P) hist[lane] = 0;
                }
                if(perturb && !lane) step = 1 + int(draw(rng) % unsigned(P - 1));
                step = __shfl_sync(0xffffffffu, step, 0);
                if(step){
                    if(!lane) point[j] = addMod<P>(point[j], step);
                    uint64_t stepRow = mulRow<P>(step);
                    for(int i = from + lane; i < to; i += 32){
                        int h = __ldg(terms + i);
                        int rRow = h >> 8;
                        int sub = int((stepRow >> (((h >> 4) & 15) << 2)) & 15u);
                        error[rRow] = subMod<P>(error[rRow], sub);
                    }
                }
            }
            __syncwarp();
        }
        reverse ^= 1;
    }
}

template<int P, bool DoMinor, int LaunchThreads, int MinBlocks>
__global__ void __launch_bounds__(LaunchThreads, MinBlocks) votes_fused(
        const SystemDesc * __restrict__ descs, int sysCount, int totalWarps, int warpStrideBytes){
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gw = blockIdx.x * (blockDim.x >> 5) + warp;
    if(gw >= totalWarps) return;

    int lo = 0, hi = sysCount - 1;
    while(lo < hi){
        int mid = (lo + hi) >> 1;
        if(gw < descs[mid].warpEnd) hi = mid;
        else lo = mid + 1;
    }
    const int sysIdx = lo;
    const SystemDesc * __restrict__ dp = descs + sysIdx;
    const int prevEnd = sysIdx > 0 ? descs[sysIdx - 1].warpEnd : 0;
    const int localW = gw - prevEnd;
    const int sides = dp->sides;
    const int halfTrial = localW / sides;
    const int sideIdx = localW - halfTrial * sides;
    const int trial = halfTrial * 2 + (DoMinor ? 1 : 0);
    const int id = trial * sides + sideIdx;

    const int * __restrict__ offset = dp->offset;
    const int * __restrict__ terms = dp->terms;
    const int rows = dp->rows, cols = dp->cols, passes = dp->passes;
    const unsigned seed = dp->seed;

    extern __shared__ __align__(16) unsigned char shared[];
    unsigned char *scratch = shared + warp * warpStrideBytes;
    int *hist = reinterpret_cast<int*>(scratch);
    byte *error = scratch + (DoMinor ? MinorHeaderBytes : HistBytes);
    byte *point = error + rows;

    unsigned rng = seed ^ (0x9e3779b9u * unsigned(1 + id));
    draw(rng);
    unsigned order = seed ^ (0x85ebca6bu * unsigned(1 + trial));
    int start = int(draw(order) % unsigned(cols));
    int reverse = int(draw(order) & 1u);
    int freeze = trial & 7;

    const bool canPerturbFirst = !DoMinor && (trial % 3) == 2;
    if constexpr (!DoMinor){
        if(primeMode(rows, cols, sides)){
            int score = dp->stationaryScore[sideIdx];
            // Only the first column of pass zero can perturb. Peek at its
            // freeze draw without advancing the actual trial's random stream.
            unsigned peek = order;
            if(score >= 0 && (!canPerturbFirst || int(draw(peek) & 7u) < freeze)){
                byte *dst = dp->delta + size_t(id) * size_t(cols);
                for(int j = lane; j < cols; j += 32) dst[j] = 0;
                if(!lane) dp->scores[id] = score;
                return;
            }
        }
    }

    const byte * __restrict__ rhsSrc = dp->rhs + sideIdx * rows;
    if((rows & 15) == 0 && (reinterpret_cast<uintptr_t>(rhsSrc) & 15u) == 0){
        const uint4 * __restrict__ r16 = reinterpret_cast<const uint4*>(rhsSrc);
        uint4 *e16 = reinterpret_cast<uint4*>(error);
        int n16 = rows >> 4;
        for(int j = lane; j < n16; j += 32) e16[j] = __ldg(r16 + j);
    }else{
        for(int j = lane; j < rows; j += 32) error[j] = __ldg(rhsSrc + j);
    }
    for(int j = lane; j < cols; j += 32) point[j] = 0;
    if(lane < P) hist[lane] = 0;
    __syncwarp();

    if constexpr (DoMinor){
        uint16_t *row = reinterpret_cast<uint16_t*>(scratch + RowOff);
        byte *pivot = scratch + PivotOff;
        byte *a = scratch + MinorMatOff;
        bool prioritizeResidual = sides == 1 && rows >= 1024 && (trial & 6) != 0;
        minorSolve<P>(offset, terms, error, point, a, row, pivot, rows, cols, order, prioritizeResidual);
    }

    if(sides == 1 && cols >= 192 && (id & 7) == 4){
        for(int t = 0; t < 4; t++){
            int j = (start + t * 16) % cols;
            int step = 1 + int(draw(order) % unsigned(P - 1));
            if(!lane) point[j] = addMod<P>(point[j], step);
            uint64_t stepRow = mulRow<P>(step);
            int cBase = __ldg(offset + j), cEnd = __ldg(offset + j + 1);
            for(int i = cBase + lane; i < cEnd; i += 32){
                int h = __ldg(terms + i);
                int rRow = h >> 8;
                int sub = int((stepRow >> (((h >> 4) & 15) << 2)) & 15u);
                error[rRow] = subMod<P>(error[rRow], sub);
            }
            __syncwarp();
        }
    }

    votePasses<P>(offset, terms, error, point, hist, rows, cols, passes, start, reverse, freeze, order, rng, canPerturbFirst, lane);

    byte *dstDelta = dp->delta + size_t(id) * size_t(cols);
    for(int j = lane; j < cols; j += 32) dstDelta[j] = point[j];
    int failed = 0;
    if((rows & 15) == 0){
        const uint4 *e16 = reinterpret_cast<const uint4*>(error);
        int n16 = rows >> 4;
        for(int j = lane; j < n16; j += 32){
            uint4 v = e16[j];
            failed += __popc((v.x + 0x7f7f7f7fu) & 0x80808080u)
                    + __popc((v.y + 0x7f7f7f7fu) & 0x80808080u)
                    + __popc((v.z + 0x7f7f7f7fu) & 0x80808080u)
                    + __popc((v.w + 0x7f7f7f7fu) & 0x80808080u);
        }
    }else{
        for(int j = lane; j < rows; j += 32) failed += error[j] != 0;
    }
    failed = __reduce_add_sync(0xffffffffu, failed);
    if(!lane) dp->scores[id] = failed;
}

// Multi-RHS shared minor solver for untied multi-fibre mode systems (sides in 2..16, rows <= 512).
// One block owns one odd trial across all `sides` fibres (1 warp per side). All `sides` fibres
// share the exact same sampled rows, matrix A, and Gauss-Jordan elimination; solving [A | RHS_0..sides-1]
// once cuts minorSolve work and global loads by `sides`x (16x) and SMEM by ~5x.
template<int P>
__global__ void __launch_bounds__(512, 2) votes_fused_shared_minor(
        const SystemDesc * __restrict__ descs, int sysCount, int totalBlocks, int warpStrideBytes){
    const int blk = blockIdx.x;
    if(blk >= totalBlocks) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    int lo = 0, hi = sysCount - 1;
    while(lo < hi){
        int mid = (lo + hi) >> 1;
        if(blk < descs[mid].warpEnd) hi = mid;
        else lo = mid + 1;
    }
    const int sysIdx = lo;
    const SystemDesc * __restrict__ dp = descs + sysIdx;
    const int prevEnd = sysIdx > 0 ? descs[sysIdx - 1].warpEnd : 0;
    const int halfTrial = blk - prevEnd;
    const int sides = dp->sides;
    const int trial = halfTrial * 2 + 1;
    const bool activeWarp = warp < sides;
    const int sideIdx = warp;
    const int id = trial * sides + sideIdx;

    const int * __restrict__ offset = dp->offset;
    const int * __restrict__ terms = dp->terms;
    const int rows = dp->rows, cols = dp->cols, passes = dp->passes;
    const unsigned seed = dp->seed;

    extern __shared__ __align__(16) unsigned char shared[];
    uint16_t *row = reinterpret_cast<uint16_t*>(shared);
    byte *pivot = shared + SharedPivotOff;
    int *sharedMeta = reinterpret_cast<int*>(shared + SharedMetaOff); // [0]=pivRow, [1]=pivScale
    byte *rowMap = shared + SharedRowMapOff;
    byte *a = shared + SharedMatOff;

    unsigned char *warpScratch = shared + SharedBlockHeaderBytes + warp * warpStrideBytes;
    int *hist = reinterpret_cast<int*>(warpScratch);
    byte *error = warpScratch + HistBytes;
    byte *point = error + rows;

    unsigned rng = seed ^ (0x9e3779b9u * unsigned(1 + id));
    draw(rng);
    unsigned order = seed ^ (0x85ebca6bu * unsigned(1 + trial));
    int start = int(draw(order) % unsigned(cols));
    int reverse = int(draw(order) & 1u);
    int freeze = trial & 7;

    if(activeWarp){
        const byte * __restrict__ rhsSrc = dp->rhs + sideIdx * rows;
        if((rows & 15) == 0 && (reinterpret_cast<uintptr_t>(rhsSrc) & 15u) == 0){
            const uint4 * __restrict__ r16 = reinterpret_cast<const uint4*>(rhsSrc);
            uint4 *e16 = reinterpret_cast<uint4*>(error);
            int n16 = rows >> 4;
            for(int j = lane; j < n16; j += 32) e16[j] = __ldg(r16 + j);
        }else{
            for(int j = lane; j < rows; j += 32) error[j] = __ldg(rhsSrc + j);
        }
        for(int j = lane; j < cols; j += 32) point[j] = 0;
        if(lane < P) hist[lane] = 0;
    }

    const int n = min(rows, MinorWidth), k = min(cols, MinorWidth);
    for(int i = tid; i < rows; i += blockDim.x) rowMap[i] = 0xFFu;
    uint32_t *a32 = reinterpret_cast<uint32_t*>(a);
    int aWords = n * (SharedMinorStride >> 2);
    for(int w = tid; w < aWords; w += blockDim.x) a32[w] = 0u;
    __syncthreads();

    unsigned mSeed = order;
    int mStart = int(draw(mSeed) % unsigned(cols));
    if(tid == 0){
        for(int i = 0; i < n; i++){
            int last = rows - n + i, pick = int(draw(mSeed) % unsigned(last + 1));
            if(rowMap[pick] != 0xFFu) pick = last;
            row[i] = uint16_t(pick);
            rowMap[pick] = byte(i);
        }
    }
    __syncthreads();

    if(activeWarp){
        for(int i = lane; i < n; i += 32)
            a[i * SharedMinorStride + k + sideIdx] = error[row[i]];
        for(int j = warp; j < k; j += sides){
            int col = mStart + j;
            if(col >= cols) col -= cols;
            int base = __ldg(offset + col), end = __ldg(offset + col + 1);
            for(int t = base + lane; t < end; t += 32){
                int h = __ldg(terms + t);
                byte mi = rowMap[h >> 8];
                if(mi != 0xFFu) a[int(mi) * SharedMinorStride + j] = byte((h >> 4) & 15);
            }
        }
    }
    __syncthreads();

    const int totalCols = k + sides;
    int r = 0;
    for(int j = 0; j < k && r < n; j++){
        if(warp == 0){
            unsigned low = __ballot_sync(0xffffffffu, lane >= r && lane < n && a[lane * SharedMinorStride + j]);
            unsigned high = n > 32 ? __ballot_sync(0xffffffffu, lane + 32 >= r && lane + 32 < n && a[(lane + 32) * SharedMinorStride + j]) : 0u;
            int h = low ? __ffs(low) - 1 : high ? __ffs(high) + 31 : n;
            if(lane == 0){
                sharedMeta[0] = h;
                if(h < n){
                    sharedMeta[1] = invMod<P>(a[h * SharedMinorStride + j]);
                    pivot[r] = byte(j);
                }
            }
        }
        __syncthreads();
        int h = sharedMeta[0];
        if(h < n){
            uint64_t sRow = mulRow<P>(sharedMeta[1]);
            int c = j + tid;
            if(c < totalCols){
                int v = a[h * SharedMinorStride + c];
                a[h * SharedMinorStride + c] = a[r * SharedMinorStride + c];
                a[r * SharedMinorStride + c] = byte((sRow >> (v << 2)) & 15u);
            }
            __syncthreads();

            if(activeWarp){
                const byte *ar = a + r * SharedMinorStride;
                for(int i = warp; i < n; i += sides){
                    if(i == r) continue;
                    byte *ai = a + i * SharedMinorStride;
                    int entry = __shfl_sync(0xffffffffu, lane == 0 ? int(ai[j]) : 0, 0);
                    if(!entry) continue;
                    uint64_t mRow = mulRow<P>(P - entry);
                    for(int cc = j + lane; cc < totalCols; cc += 32){
                        int add = int((mRow >> (ar[cc] << 2)) & 15u);
                        int sum = int(ai[cc]) + add;
                        ai[cc] = byte(sum >= P ? sum - P : sum);
                    }
                }
            }
            r++;
        }
        // Always synchronize before the next column so warp 0 cannot overwrite
        // sharedMeta[0] while another warp is still reading it on an empty pivot column.
        __syncthreads();
    }

    if(!activeWarp) return;

    for(int i = lane; i < r; i += 32){
        int col = mStart + int(pivot[i]);
        if(col >= cols) col -= cols;
        point[col] = a[i * SharedMinorStride + k + sideIdx];
    }
    __syncwarp();
    for(int i = 0; i < r; i++){
        int col = mStart + int(pivot[i]);
        if(col >= cols) col -= cols;
        int step = point[col];
        if(step){
            uint64_t stepRow = mulRow<P>(step);
            int cBase = __ldg(offset + col), cEnd = __ldg(offset + col + 1);
            for(int t = cBase + lane; t < cEnd; t += 32){
                int h = __ldg(terms + t);
                int rRow = h >> 8;
                int sub = int((stepRow >> (((h >> 4) & 15) << 2)) & 15u);
                error[rRow] = subMod<P>(error[rRow], sub);
            }
            __syncwarp();
        }
    }

    votePasses<P>(offset, terms, error, point, hist, rows, cols, passes, start, reverse, freeze, order, rng, false, lane);

    byte *dstDelta = dp->delta + size_t(id) * size_t(cols);
    for(int j = lane; j < cols; j += 32) dstDelta[j] = point[j];
    int failed = 0;
    if((rows & 15) == 0){
        const uint4 *e16 = reinterpret_cast<const uint4*>(error);
        int n16 = rows >> 4;
        for(int j = lane; j < n16; j += 32){
            uint4 v = e16[j];
            failed += __popc((v.x + 0x7f7f7f7fu) & 0x80808080u)
                    + __popc((v.y + 0x7f7f7f7fu) & 0x80808080u)
                    + __popc((v.z + 0x7f7f7f7fu) & 0x80808080u)
                    + __popc((v.w + 0x7f7f7f7fu) & 0x80808080u);
        }
    }else{
        for(int j = lane; j < rows; j += 32) failed += error[j] != 0;
    }
    failed = __reduce_add_sync(0xffffffffu, failed);
    if(!lane) dp->scores[id] = failed;
}

struct alignas(16) SideMeta {
    int side;
    int sides;
    int rows;
    int cols;
    int trials;
    int keep;
    int rawScoreOff;
    int topScoreOff;
    size_t rawDeltaOff;
    size_t topDeltaOff;
};

__device__ __forceinline__ uint64_t warpHashBytes(const byte * __restrict__ ptr, int cols, int lane){
    uint64_t lh = 0x9e3779b97f4a7c15ULL ^ (uint64_t(lane) * 0xbf58476d1ce4e5b9ULL);
    if((cols & 3) == 0 && (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0){
        const uint32_t * __restrict__ p32 = reinterpret_cast<const uint32_t*>(ptr);
        int words = cols >> 2;
        for(int w = lane; w < words; w += 32){
            uint64_t v = uint64_t(__ldg(p32 + w)) + 0x9e3779b97f4a7c15ULL * uint64_t(w + 1);
            lh ^= v;
            lh *= 0xbf58476d1ce4e5b9ULL;
            lh ^= lh >> 27;
        }
    }else{
        for(int c = lane; c < cols; c += 32){
            uint64_t v = uint64_t(__ldg(ptr + c)) + 0x9e3779b97f4a7c15ULL * uint64_t(c + 1);
            lh ^= v;
            lh *= 0xbf58476d1ce4e5b9ULL;
            lh ^= lh >> 27;
        }
    }
    lh *= 0x94d049bb133111ebULL;
    lh ^= lh >> 31;
    #pragma unroll
    for(int off = 16; off > 0; off >>= 1)
        lh ^= __shfl_xor_sync(0xffffffffu, lh, off);
    return lh;
}

__device__ __forceinline__ bool warpEqualBytes(const byte * __restrict__ a, const byte * __restrict__ b, int cols, int lane){
    bool eq = true;
    if((cols & 3) == 0 && ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3u) == 0){
        const uint32_t * __restrict__ a32 = reinterpret_cast<const uint32_t*>(a);
        const uint32_t * __restrict__ b32 = reinterpret_cast<const uint32_t*>(b);
        int words = cols >> 2;
        for(int w = lane; w < words; w += 32){
            if(__ldg(a32 + w) != __ldg(b32 + w)){ eq = false; break; }
        }
    }else{
        for(int c = lane; c < cols; c += 32){
            if(__ldg(a + c) != __ldg(b + c)){ eq = false; break; }
        }
    }
    return __all_sync(0xffffffffu, eq);
}

// Select up to `keep` byte-distinct delta proposals per (system, side) in ascending
// (score, trial) order. Template on block size (256 for many sides, 512 for small side counts).
template<int BlockThreads, int MinBlocks>
__global__ void __launch_bounds__(BlockThreads, MinBlocks) compact_top_distinct_batch(
        const SideMeta * __restrict__ meta, const int * __restrict__ rawScores,
        const byte * __restrict__ rawDelta, int * __restrict__ topScores,
        byte * __restrict__ topDelta, int * __restrict__ topCounts){
    constexpr int NumWarps = BlockThreads >> 5;
    const SideMeta m = meta[blockIdx.x];
    const int tid = threadIdx.x;
    const int warpId = tid >> 5, lane = tid & 31;
    const int side = m.side, sides = m.sides, rows = m.rows, cols = m.cols;
    const int trials = m.trials, keep = m.keep;
    const int * __restrict__ scores = rawScores + m.rawScoreOff;
    const byte * __restrict__ deltas = rawDelta + m.rawDeltaOff;

    __shared__ int hist[4097];
    __shared__ uint32_t nonEmpty[129];
    __shared__ uint16_t cachedScore[2048];
    __shared__ uint64_t keptHash[256];
    __shared__ int keptTr[256];
    __shared__ int keptScore[256];
    __shared__ int candTr[BlockThreads];
    __shared__ uint64_t candHash[BlockThreads];
    __shared__ byte candKeep[BlockThreads];
    __shared__ int warpCounts[NumWarps];
    __shared__ int chunkTotal;
    __shared__ int totalKept;

    const int words = (rows + 32) >> 5;
    for(int r = tid; r <= rows; r += BlockThreads) hist[r] = 0;
    if(tid < words) nonEmpty[tid] = 0u;
    if(tid == 0) totalKept = 0;
    __syncthreads();

    const bool useCache = trials <= 2048;
    for(int tr = tid; tr < trials; tr += BlockThreads){
        int sc = __ldg(scores + tr * sides + side);
        if(useCache) cachedScore[tr] = uint16_t(sc);
        atomicAdd(&hist[sc], 1);
    }
    __syncthreads();

    for(int w = tid; w < words; w += BlockThreads){
        int baseSc = w << 5;
        uint32_t bits = 0u;
        int lim = min(32, rows + 1 - baseSc);
        for(int b = 0; b < lim; b++)
            if(hist[baseSc + b] != 0) bits |= (1u << b);
        nonEmpty[w] = bits;
    }
    __syncthreads();

    for(int w = 0; w < words && totalKept < keep; w++){
        uint32_t bits = nonEmpty[w];
        while(bits && totalKept < keep){
            int b = __ffs(bits) - 1;
            bits &= bits - 1u;
            int sc = (w << 5) + b;
            int bucketTotal = hist[sc];
            int seen = 0;

            for(int base = 0; base < trials && seen < bucketTotal && totalKept < keep; base += BlockThreads){
                int tr = base + tid;
                bool rawMatch = tr < trials && (useCache ? int(cachedScore[tr]) : __ldg(scores + tr * sides + side)) == sc;
                unsigned wMask = __ballot_sync(0xffffffffu, rawMatch);
                if(lane == 0) warpCounts[warpId] = __popc(wMask);
                __syncthreads();

                int wOff = 0, totalInChunk = 0;
                #pragma unroll
                for(int k = 0; k < NumWarps; k++){
                    int c = warpCounts[k];
                    if(k < warpId) wOff += c;
                    totalInChunk += c;
                }
                if(totalInChunk == 0){
                    // Synchronize before starting the next chunk so fast warps cannot
                    // overwrite warpCounts while slower warps are still reading it.
                    __syncthreads();
                    continue;
                }
                seen += totalInChunk;

                if(rawMatch){
                    int pos = wOff + __popc(wMask & ((1u << lane) - 1u));
                    candTr[pos] = tr;
                }
                if(tid == 0) chunkTotal = totalInChunk;
                __syncthreads();

                int nCand = chunkTotal;
                for(int cIdx = warpId; cIdx < nCand; cIdx += NumWarps){
                    int ctr = candTr[cIdx];
                    const byte *ptr = deltas + size_t(ctr * sides + side) * size_t(cols);
                    uint64_t h = warpHashBytes(ptr, cols, lane);
                    if(lane == 0) candHash[cIdx] = h;
                }
                __syncthreads();

                int curKept = totalKept;
                for(int cIdx = warpId; cIdx < nCand; cIdx += NumWarps){
                    int ctr = candTr[cIdx];
                    uint64_t h = candHash[cIdx];
                    const byte *myPtr = deltas + size_t(ctr * sides + side) * size_t(cols);
                    bool dup = false;

                    for(int qBase = 0; qBase < curKept && !dup; qBase += 32){
                        int q = qBase + lane;
                        unsigned qMask = __ballot_sync(0xffffffffu, q < curKept && keptHash[q] == h);
                        while(qMask){
                            int ql = __ffs(qMask) - 1;
                            qMask &= qMask - 1u;
                            int ktr = keptTr[qBase + ql];
                            const byte *other = deltas + size_t(ktr * sides + side) * size_t(cols);
                            if(warpEqualBytes(myPtr, other, cols, lane)){ dup = true; break; }
                        }
                    }

                    for(int pBase = 0; pBase < cIdx && !dup; pBase += 32){
                        int p = pBase + lane;
                        unsigned pMask = __ballot_sync(0xffffffffu, p < cIdx && candHash[p] == h);
                        while(pMask){
                            int pl = __ffs(pMask) - 1;
                            pMask &= pMask - 1u;
                            int ptr = candTr[pBase + pl];
                            const byte *other = deltas + size_t(ptr * sides + side) * size_t(cols);
                            if(warpEqualBytes(myPtr, other, cols, lane)){ dup = true; break; }
                        }
                    }

                    if(lane == 0) candKeep[cIdx] = dup ? 0 : 1;
                }
                __syncthreads();

                if(tid == 0){
                    int k = totalKept;
                    for(int cIdx = 0; cIdx < nCand && k < keep; cIdx++){
                        if(candKeep[cIdx]){
                            keptTr[k] = candTr[cIdx];
                            keptScore[k] = sc;
                            keptHash[k] = candHash[cIdx];
                            k++;
                        }
                    }
                    totalKept = k;
                }
                __syncthreads();
            }
        }
    }

    int kept = totalKept;
    if(tid == 0) topCounts[blockIdx.x] = kept;
    int *dstScores = topScores + m.topScoreOff;
    for(int q = tid; q < keep; q += BlockThreads)
        dstScores[q] = q < kept ? keptScore[q] : rows + 1;
    byte *dstDelta = topDelta + m.topDeltaOff;
    for(int q = warpId; q < kept; q += NumWarps){
        int srcId = keptTr[q] * sides + side;
        const byte *src = deltas + size_t(srcId) * size_t(cols);
        byte *dst = dstDelta + size_t(q) * size_t(cols);
        if((cols & 3) == 0 && ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3u) == 0){
            const uint32_t *s32 = reinterpret_cast<const uint32_t*>(src);
            uint32_t *d32 = reinterpret_cast<uint32_t*>(dst);
            int wCount = cols >> 2;
            for(int c = lane; c < wCount; c += 32) d32[c] = __ldg(s32 + c);
        }else{
            for(int c = lane; c < cols; c += 32) dst[c] = __ldg(src + c);
        }
    }
}

#define TRY(x) do{auto rc=(x); if(rc!=cudaSuccess)return int(rc);}while(0)

// Grow-only thread-local buffers. Avoid calling CUDA teardown APIs during
// Windows DLL_PROCESS_DETACH when the driver may already be unloading.
struct PersistentWorkspace {
    byte *d_mem = nullptr;
    size_t d_cap = 0;
    byte *h_pin = nullptr;
    size_t h_cap = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t auxStream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr, uploadDone = nullptr, auxDone = nullptr;

    int ensure(size_t devBytes, size_t hostBytes, bool needEvents){
        if(!stream) TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if(!auxStream) TRY(cudaStreamCreateWithFlags(&auxStream, cudaStreamNonBlocking));
        if(!uploadDone) TRY(cudaEventCreateWithFlags(&uploadDone, cudaEventDisableTiming));
        if(!auxDone) TRY(cudaEventCreateWithFlags(&auxDone, cudaEventDisableTiming));
        if(devBytes > d_cap){
            size_t next = devBytes < (16ULL << 20) ? (16ULL << 20) : devBytes + (devBytes >> 2);
            if(d_mem){ cudaFree(d_mem); d_mem = nullptr; d_cap = 0; }
            TRY(cudaMalloc(&d_mem, next));
            d_cap = next;
        }
        if(hostBytes > h_cap){
            size_t next = hostBytes < (16ULL << 20) ? (16ULL << 20) : hostBytes + (hostBytes >> 2);
            if(h_pin){ cudaFreeHost(h_pin); h_pin = nullptr; h_cap = 0; }
            TRY(cudaMallocHost(&h_pin, next));
            h_cap = next;
        }
        if(needEvents){
            if(!start) TRY(cudaEventCreate(&start));
            if(!stop) TRY(cudaEventCreate(&stop));
        }
        return 0;
    }
};

struct StreamDrain {
    cudaStream_t s0, s1;
    ~StreamDrain(){
        if(s0) cudaStreamSynchronize(s0);
        if(s1) cudaStreamSynchronize(s1);
    }
};

thread_local std::map<int, PersistentWorkspace> tlsWorkspaces;

int validate_batch(
        int count, const int *primes, const int *rowsArr, const int *colsArr,
        const int *sidesArr, const int *trialsArr, const int *passesArr, const int *keepArr,
        const unsigned *seeds, const int *allOffsets, const int *allTerms, const byte *allRhs,
        size_t &totalOffInts, size_t &totalTermInts, size_t &totalRhsBytes,
        size_t &totalScoreInts, size_t &totalDeltaBytes,
        size_t &totalSides, size_t &topScoreInts, size_t &topDeltaBytes){
    if(count < 1 || count > 64 || !primes || !rowsArr || !colsArr || !sidesArr ||
       !trialsArr || !passesArr || !seeds || !allOffsets || !allTerms || !allRhs) return -1;
    static constexpr byte inv7[16]  = {255, 1, 4, 5, 2, 3, 6, 255, 255, 255, 255, 255, 255, 255, 255, 255};
    static constexpr byte inv11[16] = {255, 1, 6, 4, 3, 9, 2, 8, 7, 5, 10, 255, 255, 255, 255, 255};
    static constexpr byte inv13[16] = {255, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12, 255, 255, 255};

    totalOffInts = 0; totalTermInts = 0; totalRhsBytes = 0;
    totalScoreInts = 0; totalDeltaBytes = 0;
    totalSides = 0; topScoreInts = 0; topDeltaBytes = 0;
    for(int s = 0; s < count; s++){
        int prime = primes[s], rows = rowsArr[s], cols = colsArr[s], sides = sidesArr[s];
        int trials = trialsArr[s], passes = passesArr[s];
        if(rows < 1 || rows > 4096 || cols < 1 || cols > 384 || sides < 1 || sides > 16 ||
           trials < 1 || trials > 131072 || passes < 1 || passes > 16 ||
           (prime != 7 && prime != 11 && prime != 13)) return -1;
        if(keepArr && (keepArr[s] < 1 || keepArr[s] > 256)) return -1;
        const byte *invTbl = prime == 7 ? inv7 : (prime == 11 ? inv11 : inv13);
        const int *offset = allOffsets + totalOffInts;
        const int *terms = allTerms + totalTermInts;
        const byte *rhs = allRhs + totalRhsBytes;
        if(offset[0] != 0) return -1;
        for(int i = 0; i < cols; i++){
            int a = offset[i], b = offset[i + 1];
            if(b < a || b - a > rows) return -1;
            int last = -1;
            for(int k = a; k < b; k++){
                int h = terms[k];
                int row = h >> 8;
                if(row <= last || row >= rows || invTbl[h & 15] != ((h >> 4) & 15)) return -1;
                last = row;
            }
        }
        size_t rhsLen = size_t(rows) * size_t(sides);
        for(size_t i = 0; i < rhsLen; i++) if(rhs[i] >= prime) return -1;
        totalOffInts += size_t(cols) + 1;
        totalTermInts += size_t(offset[cols]);
        totalRhsBytes += rhsLen;
        size_t blocks = size_t(trials) * size_t(sides);
        totalScoreInts += blocks;
        totalDeltaBytes += blocks * size_t(cols);
        totalSides += size_t(sides);
        if(keepArr){
            size_t kSlots = size_t(sides) * size_t(keepArr[s]);
            topScoreInts += kSlots;
            topDeltaBytes += kSlots * size_t(cols);
        }
    }
    return 0;
}

// One even descriptor and at most one odd descriptor per system. The
// single-RHS and shared-RHS minor groups are mutually exclusive.
constexpr size_t descriptorBytes(int count){ return size_t(count) * 2 * sizeof(SystemDesc); }

struct FusedPlan {
    bool hasPrimeMode[3] = {};
    int groupCount[3][3] = {};
    int groupOff[3][3] = {};
    int groupWork[3][3] = {};     // totalWarps for g=0,1; totalBlocks (odd trials) for g=2
    int groupMaxRows[3][3] = {};
    int groupMaxCols[3][3] = {};
    int groupMaxSides[3][3] = {};
    int descCount = 0;
};

int primeIndex(int p){ return p == 7 ? 0 : (p == 11 ? 1 : 2); }

FusedPlan build_fused_plan(
        int count, const int *primes, const int *rowsArr, const int *colsArr,
        const int *sidesArr, const int *trialsArr, const int *passesArr, const unsigned *seeds,
        const int *allOffsets, const int *d_offBase, const int *d_termBase, const byte *d_rhsBase,
        int *d_scoreBase, byte *d_deltaBase, SystemDesc *h_descs){
    FusedPlan plan;
    SystemDesc sysTmp[64] = {};
    int sysPIdx[64], sysWork[64][3] = {};
    size_t offCur = 0, termCur = 0, rhsCur = 0, scoreCur = 0, deltaCur = 0;
    for(int s = 0; s < count; s++){
        int pIdx = primeIndex(primes[s]);
        int rows = rowsArr[s], cols = colsArr[s], sides = sidesArr[s], trials = trialsArr[s];
        int nnz = allOffsets[offCur + cols];
        size_t blocks = size_t(trials) * size_t(sides);
        sysPIdx[s] = pIdx;
        int evenW = ((trials + 1) >> 1) * sides;
        int oddTrials = trials >> 1;
        bool useSharedMinor = sides > 1 && rows <= SharedRowMapCap;
        sysWork[s][0] = evenW;
        sysWork[s][1] = useSharedMinor ? 0 : oddTrials * sides;
        sysWork[s][2] = useSharedMinor ? oddTrials : 0;

        SystemDesc &sd = sysTmp[s];
        sd.offset = d_offBase + offCur;
        sd.terms = d_termBase + termCur;
        sd.rhs = d_rhsBase + rhsCur;
        sd.scores = d_scoreBase + scoreCur;
        sd.delta = d_deltaBase + deltaCur;
        sd.rows = rows;
        sd.cols = cols;
        sd.sides = sides;
        sd.passes = passesArr[s];
        sd.seed = seeds[s];
        sd.warpEnd = 0;
        for(int side = 0; side < 16; side++) sd.stationaryScore[side] = -1;
        if(primeMode(rows, cols, sides)) plan.hasPrimeMode[pIdx] = true;
        for(int g = 0; g < 3; g++){
            if(sysWork[s][g] > 0){
                plan.groupCount[pIdx][g]++;
                if(rows > plan.groupMaxRows[pIdx][g]) plan.groupMaxRows[pIdx][g] = rows;
                if(cols > plan.groupMaxCols[pIdx][g]) plan.groupMaxCols[pIdx][g] = cols;
                if(sides > plan.groupMaxSides[pIdx][g]) plan.groupMaxSides[pIdx][g] = sides;
            }
        }
        offCur += size_t(cols) + 1;
        termCur += size_t(nnz);
        rhsCur += size_t(rows) * size_t(sides);
        scoreCur += blocks;
        deltaCur += blocks * size_t(cols);
    }

    int cur = 0;
    for(int pIdx = 0; pIdx < 3; pIdx++){
        for(int g = 0; g < 3; g++){
            plan.groupOff[pIdx][g] = cur;
            int prefix = 0;
            for(int s = 0; s < count; s++){
                if(sysPIdx[s] != pIdx) continue;
                int w = sysWork[s][g];
                if(w <= 0) continue;
                prefix += w;
                SystemDesc sd = sysTmp[s];
                sd.warpEnd = prefix;
                h_descs[cur++] = sd;
            }
            plan.groupWork[pIdx][g] = prefix;
        }
    }
    plan.descCount = cur;
    return plan;
}

template<int P, int Group>
int launch_fused_group(SystemDesc *d_descs, int sysCount, int totalWork,
                       int maxRows, int maxCols, int maxSides, cudaStream_t stream, bool hasPrimeMode = false){
    if constexpr (Group == 0){
        if(hasPrimeMode){
            classify_prime_fibres<P><<<dim3(sysCount, 16), 256, 0, stream>>>(d_descs);
            TRY(cudaGetLastError());
        }
        int wBytes = WarpBytes<false>(maxRows, maxCols);
        if(wBytes <= 1024 && totalWork >= 4){
            int warps = 4;
            int grid = (totalWork + warps - 1) / warps;
            votes_fused<P, false, 128, 8><<<grid, 128, size_t(warps) * size_t(wBytes), stream>>>(
                d_descs, sysCount, totalWork, wBytes);
            return int(cudaGetLastError());
        }
        int warps = totalWork > 1 ? 2 : 1;
        int grid = (totalWork + warps - 1) / warps;
        votes_fused<P, false, 64, 12><<<grid, 32 * warps, size_t(warps) * size_t(wBytes), stream>>>(
            d_descs, sysCount, totalWork, wBytes);
        return int(cudaGetLastError());
    }else if constexpr (Group == 1){
        int wBytes = WarpBytes<true>(maxRows, maxCols);
        int warps = totalWork > 1 ? 2 : 1;
        int grid = (totalWork + warps - 1) / warps;
        votes_fused<P, true, 64, 16><<<grid, 32 * warps, size_t(warps) * size_t(wBytes), stream>>>(
            d_descs, sysCount, totalWork, wBytes);
        return int(cudaGetLastError());
    }else{
        int wBytes = WarpBytes<false>(maxRows, maxCols);
        int threads = maxSides * 32;
        size_t smem = size_t(SharedBlockHeaderBytes) + size_t(maxSides) * size_t(wBytes);
        votes_fused_shared_minor<P><<<totalWork, threads, smem, stream>>>(
            d_descs, sysCount, totalWork, wBytes);
        return int(cudaGetLastError());
    }
}

int launch_fused_plan(const FusedPlan &plan, SystemDesc *d_descs,
                      cudaStream_t mainStream, cudaStream_t auxStream,
                      cudaEvent_t uploadDone, cudaEvent_t auxDone){
    static constexpr int primeVals[3] = {7, 11, 13};
    bool usedAux = false;
    bool hasBoth = false;
    for(int pIdx = 0; pIdx < 3; pIdx++){
        bool hasNoMinor = plan.groupWork[pIdx][0] > 0;
        bool hasMinor = plan.groupWork[pIdx][1] > 0 || plan.groupWork[pIdx][2] > 0;
        if(hasNoMinor && hasMinor) hasBoth = true;
    }
    if(hasBoth){
        TRY(cudaEventRecord(uploadDone, mainStream));
        TRY(cudaStreamWaitEvent(auxStream, uploadDone, 0));
    }
    for(int pIdx = 0; pIdx < 3; pIdx++){
        int p = primeVals[pIdx];
        static constexpr int order[3] = {2, 1, 0};
        for(int idx = 0; idx < 3; idx++){
            int g = order[idx];
            int totalWork = plan.groupWork[pIdx][g];
            if(totalWork <= 0) continue;
            cudaStream_t targetStream = (g == 0 && hasBoth) ? auxStream : mainStream;
            if(targetStream == auxStream) usedAux = true;
            SystemDesc *gDescs = d_descs + plan.groupOff[pIdx][g];
            int sc = plan.groupCount[pIdx][g];
            int mr = plan.groupMaxRows[pIdx][g], mc = plan.groupMaxCols[pIdx][g], ms = plan.groupMaxSides[pIdx][g];
            int rc = 0;
            if(g == 0){
                bool classify = plan.hasPrimeMode[pIdx];
                if(p == 7) rc = launch_fused_group<7, 0>(gDescs, sc, totalWork, mr, mc, ms, targetStream, classify);
                else if(p == 11) rc = launch_fused_group<11, 0>(gDescs, sc, totalWork, mr, mc, ms, targetStream, classify);
                else rc = launch_fused_group<13, 0>(gDescs, sc, totalWork, mr, mc, ms, targetStream, classify);
            }else if(g == 1){
                if(p == 7) rc = launch_fused_group<7, 1>(gDescs, sc, totalWork, mr, mc, ms, targetStream);
                else if(p == 11) rc = launch_fused_group<11, 1>(gDescs, sc, totalWork, mr, mc, ms, targetStream);
                else rc = launch_fused_group<13, 1>(gDescs, sc, totalWork, mr, mc, ms, targetStream);
            }else{
                if(p == 7) rc = launch_fused_group<7, 2>(gDescs, sc, totalWork, mr, mc, ms, targetStream);
                else if(p == 11) rc = launch_fused_group<11, 2>(gDescs, sc, totalWork, mr, mc, ms, targetStream);
                else rc = launch_fused_group<13, 2>(gDescs, sc, totalWork, mr, mc, ms, targetStream);
            }
            if(rc != 0) return rc;
        }
    }
    if(usedAux){
        TRY(cudaEventRecord(auxDone, auxStream));
        TRY(cudaStreamWaitEvent(mainStream, auxDone, 0));
    }
    return 0;
}
}

extern "C" EXPORT int field_modes_batch(
        int count, const int *primes, const int *rowsArr, const int *colsArr,
        const int *sidesArr, const int *trialsArr, const int *passesArr, const unsigned *seeds,
        const int *allOffsets, const int *allTerms, const byte *allRhs,
        byte *allDelta, int *allScores, float *ms){
    if(!allDelta || !allScores) return -1;
    size_t totalOffInts, totalTermInts, totalRhsBytes, totalScoreInts, totalDeltaBytes;
    size_t totalSides, topScoreInts, topDeltaBytes;
    if(validate_batch(count, primes, rowsArr, colsArr, sidesArr, trialsArr, passesArr, nullptr,
            seeds, allOffsets, allTerms, allRhs, totalOffInts, totalTermInts, totalRhsBytes,
            totalScoreInts, totalDeltaBytes, totalSides, topScoreInts, topDeltaBytes) != 0)
        return -1;

    size_t descBytes = descriptorBytes(count);
    size_t offBytes = totalOffInts * sizeof(int);
    size_t termBytes = totalTermInts * sizeof(int);
    size_t rhsOff = (descBytes + offBytes + termBytes + 15ULL) & ~15ULL;
    size_t uploadBytes = rhsOff + totalRhsBytes;
    size_t alignedUpload = (uploadBytes + 15ULL) & ~15ULL;
    size_t scoreBytes = totalScoreInts * sizeof(int);
    size_t downloadBytes = scoreBytes + totalDeltaBytes;
    size_t totalDevBytes = alignedUpload + downloadBytes;
    size_t stageBytes = uploadBytes > downloadBytes ? uploadBytes : downloadBytes;

    int device;
    TRY(cudaGetDevice(&device));
    PersistentWorkspace &ws = tlsWorkspaces[device];
    int rc = ws.ensure(totalDevBytes, stageBytes, ms != nullptr);
    if(rc != 0) return rc;

    auto d_descs = reinterpret_cast<SystemDesc*>(ws.d_mem);
    auto d_offBase = reinterpret_cast<const int*>(ws.d_mem + descBytes);
    auto d_termBase = reinterpret_cast<const int*>(ws.d_mem + descBytes + offBytes);
    auto d_rhsBase = ws.d_mem + rhsOff;
    auto d_scoreBase = reinterpret_cast<int*>(ws.d_mem + alignedUpload);
    auto d_deltaBase = ws.d_mem + alignedUpload + scoreBytes;

    auto h_descs = reinterpret_cast<SystemDesc*>(ws.h_pin);
    FusedPlan plan = build_fused_plan(count, primes, rowsArr, colsArr, sidesArr, trialsArr, passesArr, seeds,
        allOffsets, d_offBase, d_termBase, d_rhsBase, d_scoreBase, d_deltaBase, h_descs);

    std::memcpy(ws.h_pin + descBytes, allOffsets, offBytes);
    if(termBytes) std::memcpy(ws.h_pin + descBytes + offBytes, allTerms, termBytes);
    std::memcpy(ws.h_pin + rhsOff, allRhs, totalRhsBytes);

    cudaStream_t stream = ws.stream;
    StreamDrain drain{stream, ws.auxStream};
    TRY(cudaMemcpyAsync(ws.d_mem, ws.h_pin, uploadBytes, cudaMemcpyHostToDevice, stream));

    if(ms) TRY(cudaEventRecord(ws.start, stream));

    rc = launch_fused_plan(plan, d_descs, stream, ws.auxStream, ws.uploadDone, ws.auxDone);
    if(rc != 0) return rc;

    if(ms) TRY(cudaEventRecord(ws.stop, stream));
    TRY(cudaMemcpyAsync(ws.h_pin, ws.d_mem + alignedUpload, downloadBytes, cudaMemcpyDeviceToHost, stream));
    TRY(cudaStreamSynchronize(stream));
    drain.s0 = drain.s1 = nullptr;
    if(ms) TRY(cudaEventElapsedTime(ms, ws.start, ws.stop));

    std::memcpy(allScores, ws.h_pin, scoreBytes);
    std::memcpy(allDelta, ws.h_pin + scoreBytes, totalDeltaBytes);
    return 0;
}

extern "C" EXPORT int field_modes_top(
        int count, const int *primes, const int *rowsArr, const int *colsArr,
        const int *sidesArr, const int *trialsArr, const int *passesArr,
        const int *keepArr, const unsigned *seeds,
        const int *allOffsets, const int *allTerms, const byte *allRhs,
        byte *outDelta, int *outScores, int *outCounts, float *ms){
    if(!keepArr || !outDelta || !outScores || !outCounts) return -1;
    size_t totalOffInts, totalTermInts, totalRhsBytes, totalScoreInts, totalDeltaBytes;
    size_t totalSides, topScoreInts, topDeltaBytes;
    if(validate_batch(count, primes, rowsArr, colsArr, sidesArr, trialsArr, passesArr, keepArr,
            seeds, allOffsets, allTerms, allRhs, totalOffInts, totalTermInts, totalRhsBytes,
            totalScoreInts, totalDeltaBytes, totalSides, topScoreInts, topDeltaBytes) != 0)
        return -1;

    size_t descBytes = descriptorBytes(count);
    size_t metaBytes = totalSides * sizeof(SideMeta);
    size_t offBytes = totalOffInts * sizeof(int);
    size_t termBytes = totalTermInts * sizeof(int);
    size_t rhsOff = (descBytes + metaBytes + offBytes + termBytes + 15ULL) & ~15ULL;
    size_t uploadBytes = rhsOff + totalRhsBytes;
    size_t alignedUpload = (uploadBytes + 15ULL) & ~15ULL;

    size_t rawScoreBytes = totalScoreInts * sizeof(int);
    size_t rawEnd = (alignedUpload + rawScoreBytes + totalDeltaBytes + 15ULL) & ~15ULL;

    size_t topCountBytes = totalSides * sizeof(int);
    size_t topScoreBytes = topScoreInts * sizeof(int);
    size_t downloadBytes = topCountBytes + topScoreBytes + topDeltaBytes;
    size_t totalDevBytes = rawEnd + downloadBytes;
    size_t stageBytes = uploadBytes > downloadBytes ? uploadBytes : downloadBytes;

    int device;
    TRY(cudaGetDevice(&device));
    PersistentWorkspace &ws = tlsWorkspaces[device];
    int rc = ws.ensure(totalDevBytes, stageBytes, ms != nullptr);
    if(rc != 0) return rc;

    auto d_descs = reinterpret_cast<SystemDesc*>(ws.d_mem);
    auto d_meta = reinterpret_cast<const SideMeta*>(ws.d_mem + descBytes);
    auto d_offBase = reinterpret_cast<const int*>(ws.d_mem + descBytes + metaBytes);
    auto d_termBase = reinterpret_cast<const int*>(ws.d_mem + descBytes + metaBytes + offBytes);
    auto d_rhsBase = ws.d_mem + rhsOff;
    auto d_rawScores = reinterpret_cast<int*>(ws.d_mem + alignedUpload);
    auto d_rawDelta = ws.d_mem + alignedUpload + rawScoreBytes;

    auto d_topCounts = reinterpret_cast<int*>(ws.d_mem + rawEnd);
    auto d_topScores = reinterpret_cast<int*>(ws.d_mem + rawEnd + topCountBytes);
    auto d_topDelta = ws.d_mem + rawEnd + topCountBytes + topScoreBytes;

    auto h_descs = reinterpret_cast<SystemDesc*>(ws.h_pin);
    FusedPlan plan = build_fused_plan(count, primes, rowsArr, colsArr, sidesArr, trialsArr, passesArr, seeds,
        allOffsets, d_offBase, d_termBase, d_rhsBase, d_rawScores, d_rawDelta, h_descs);

    auto *h_meta = reinterpret_cast<SideMeta*>(ws.h_pin + descBytes);
    size_t rawScoreCur = 0, rawDeltaCur = 0, topScoreCur = 0, topDeltaCur = 0, sideIdx = 0;
    for(int s = 0; s < count; s++){
        int rows = rowsArr[s], cols = colsArr[s], sides = sidesArr[s], trials = trialsArr[s], keep = keepArr[s];
        for(int side = 0; side < sides; side++){
            SideMeta &m = h_meta[sideIdx++];
            m.side = side;
            m.sides = sides;
            m.rows = rows;
            m.cols = cols;
            m.trials = trials;
            m.keep = keep;
            m.rawScoreOff = int(rawScoreCur);
            m.topScoreOff = int(topScoreCur);
            m.rawDeltaOff = rawDeltaCur;
            m.topDeltaOff = topDeltaCur;
            topScoreCur += size_t(keep);
            topDeltaCur += size_t(keep) * size_t(cols);
        }
        size_t blocks = size_t(trials) * size_t(sides);
        rawScoreCur += blocks;
        rawDeltaCur += blocks * size_t(cols);
    }

    std::memcpy(ws.h_pin + descBytes + metaBytes, allOffsets, offBytes);
    if(termBytes) std::memcpy(ws.h_pin + descBytes + metaBytes + offBytes, allTerms, termBytes);
    std::memcpy(ws.h_pin + rhsOff, allRhs, totalRhsBytes);

    cudaStream_t stream = ws.stream;
    StreamDrain drain{stream, ws.auxStream};
    TRY(cudaMemcpyAsync(ws.d_mem, ws.h_pin, uploadBytes, cudaMemcpyHostToDevice, stream));

    if(ms) TRY(cudaEventRecord(ws.start, stream));

    rc = launch_fused_plan(plan, d_descs, stream, ws.auxStream, ws.uploadDone, ws.auxDone);
    if(rc != 0) return rc;

    if(totalSides <= 32){
        compact_top_distinct_batch<512, 1><<<unsigned(totalSides), 512, 0, stream>>>(
            d_meta, d_rawScores, d_rawDelta, d_topScores, d_topDelta, d_topCounts);
    }else{
        compact_top_distinct_batch<256, 2><<<unsigned(totalSides), 256, 0, stream>>>(
            d_meta, d_rawScores, d_rawDelta, d_topScores, d_topDelta, d_topCounts);
    }
    TRY(cudaGetLastError());

    if(ms) TRY(cudaEventRecord(ws.stop, stream));
    TRY(cudaMemcpyAsync(ws.h_pin, ws.d_mem + rawEnd, downloadBytes, cudaMemcpyDeviceToHost, stream));
    TRY(cudaStreamSynchronize(stream));
    drain.s0 = drain.s1 = nullptr;
    if(ms) TRY(cudaEventElapsedTime(ms, ws.start, ws.stop));

    std::memcpy(outCounts, ws.h_pin, topCountBytes);
    std::memcpy(outScores, ws.h_pin + topCountBytes, topScoreBytes);
    std::memcpy(outDelta, ws.h_pin + topCountBytes + topScoreBytes, topDeltaBytes);
    return 0;
}

extern "C" EXPORT int field_modes_timed(int prime, int rows, int cols, int sides, int trials,
        int passes, unsigned seed, const int *offset, const int *terms, const byte *rhs,
        byte *delta, int *scores, float *ms){
    return field_modes_batch(1, &prime, &rows, &cols, &sides, &trials, &passes, &seed,
        offset, terms, rhs, delta, scores, ms);
}

// Preserve the original entry point for the standalone Python controls.
extern "C" EXPORT int field_modes(int prime, int rows, int cols, int sides, int trials,
        int passes, unsigned seed, const int *offset, const int *terms, const byte *rhs,
        byte *delta, int *scores){
    return field_modes_timed(prime, rows, cols, sides, trials, passes, seed,
        offset, terms, rhs, delta, scores, nullptr);
}
