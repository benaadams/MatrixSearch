#include "export.h"
#include <cuda_runtime.h>
#include <cmath>
#include <map>
#include <mutex>

#define CHECK_CUDA(call) do { cudaError_t status = (call); if (status != cudaSuccess) return (int)status; } while (0)

namespace {
constexpr int threads = 256;
constexpr int optThreads = 128;
constexpr int optGroups = optThreads / 16; // 8 half-warp groups
constexpr int maxRank = 50;
constexpr int stride = maxRank + 17;

// Persistent grow-only buffer for static workspaces (intentionally omits cudaFree
// in destructor to avoid CUDA calls under Windows DLL_PROCESS_DETACH).
template<typename Element> struct Buffer {
    Element* data = nullptr;
    size_t cap = 0;
    cudaError_t allocate(size_t count) {
        if (count <= cap && data) return cudaSuccess;
        if (data) { cudaFree(data); data = nullptr; cap = 0; }
        cudaError_t rc = cudaMalloc(&data, count * sizeof(Element));
        if (rc == cudaSuccess) cap = count;
        return rc;
    }
};

struct RankDrain {
    cudaStream_t s;
    ~RankDrain() { if (s) cudaStreamSynchronize(s); }
};

__device__ __forceinline__ int warpReduceAdd(int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, v);
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
#endif
}

__device__ int factorSign(int mask, int leg, int coordinate) {
    int rowBit = 4 * leg + coordinate / 4;
    int columnBit = 4 * ((leg + 1) % 3) + coordinate % 4;
    return (((mask >> rowBit) ^ (mask >> columnBit)) & 1) ? -1 : 1;
}

__device__ void project(double terms[][48], int rank, int mask, int leg) {
    int group = mask >> 12 ? 4 : 2;
    for (int index = threadIdx.x; index < ((rank + group - 1) / group) * 16; index += threads) {
        int row = index / 16 * group, coordinate = leg * 16 + index % 16;
        int first = factorSign(mask, leg, index % 16);
        int second = factorSign(mask >> 12, leg, index % 16);
        if (group == 4 && row + 3 < rank) {
            double value = .25 * (terms[row][coordinate] + first * terms[row + 1][coordinate]
                + second * terms[row + 2][coordinate] + first * second * terms[row + 3][coordinate]);
            terms[row][coordinate] = value;
            terms[row + 1][coordinate] = first * value;
            terms[row + 2][coordinate] = second * value;
            terms[row + 3][coordinate] = first * second * value;
        } else {
            if (row + 1 < rank) {
                double value = second < 0 ? 0 : .5 * (terms[row][coordinate] + first * terms[row + 1][coordinate]);
                terms[row][coordinate] = value;
                terms[row + 1][coordinate] = first * value;
            }
            if ((rank - row) % 2 && (first < 0 || second < 0)) terms[rank - 1][coordinate] = 0;
        }
    }
    __syncthreads();
}

__device__ double fraction(double value, int limit = 16) {
    double best = nearbyint(value);
    for (int denominator = 2; denominator <= limit; denominator++) {
        double candidate = nearbyint(value * denominator) / denominator;
        if (fabs(candidate - value) < fabs(best - value)) best = candidate;
    }
    return best;
}

__global__ void gradient(double* population, const int* masks, const int* policies, int rank) {
    if (!(policies[blockIdx.x] & 1)) return;
    __shared__ double terms[maxRank][48];
    __shared__ double gram[maxRank][maxRank];
    int lane = threadIdx.x;
    double* current = population + blockIdx.x * rank * 48;
    for (int index = lane; index < rank * 48; index += threads) terms[index / 48][index % 48] = current[index];
    __syncthreads();
    for (int leg = 0; leg < 3; leg++) {
        int next = (leg + 1) % 3 * 16, last = (leg + 2) % 3 * 16;
        for (int index = lane; index < rank * rank; index += threads) {
            int row = index / rank, column = index % rank;
            double first = 0, second = 0;
            for (int inner = 0; inner < 16; inner++) {
                first += terms[row][next + inner] * terms[column][next + inner];
                second += terms[row][last + inner] * terms[column][last + inner];
            }
            gram[row][column] = first * second;
        }
        __syncthreads();
        for (int index = lane; index < rank * 16; index += threads) {
            int row = index / 16, coordinate = index % 16;
            double derivative = 0;
            for (int column = 0; column < rank; column++)
                derivative += gram[row][column] * terms[column][leg * 16 + coordinate];
            for (int inner = 0; inner < 4; inner++)
                derivative -= terms[row][next + 4 * (coordinate % 4) + inner] * terms[row][last + 4 * inner + coordinate / 4];
            current[row * 48 + leg * 16 + coordinate] = terms[row][leg * 16 + coordinate]
                - .25 * derivative / (rank * gram[row][row] + 1e-10);
        }
        __syncthreads();
    }
    int mask = masks[blockIdx.x];
    if (mask) {
        for (int index = lane; index < rank * 48; index += threads) terms[index / 48][index % 48] = current[index];
        __syncthreads();
        for (int leg = 0; leg < 3; leg++) project(terms, rank, mask, leg);
        for (int index = lane; index < rank * 48; index += threads) current[index] = terms[index / 48][index % 48];
    }
}

__device__ void balanceProduct(double* term) {
    double peaks[3] = {};
    for (int leg = 0; leg < 3; leg++)
        for (int i = 0; i < 16; i++)
            peaks[leg] = fmax(peaks[leg], fabs(term[16 * leg + i]));
    double balanced = cbrt(peaks[0] * peaks[1] * peaks[2]);
    if (balanced > 0)
        for (int leg = 0; leg < 3; leg++)
            for (int i = 0; i < 16; i++)
                term[16 * leg + i] *= balanced / peaks[leg];
}

template<bool Plain>
__global__ void optimize(double* __restrict__ population, const int* __restrict__ masks, const int* __restrict__ policies, int rank, int start, int end, int sweeps, double penalty, const int* __restrict__ orbit) {
    // 47,208 B static SMEM (< 48 KB): fits 2 full blocks/SM on sm_120 (100 KB SMEM/SM)!
    // Strict lower triangle system[c][r] (r < c) + prevDiag[r] caches prevGram (0 extra SMEM!).
    __shared__ double terms[maxRank][48];
    __shared__ double system[maxRank][stride];
    __shared__ double invDiag[maxRank];
    __shared__ double prevDiag[maxRank];
    [[maybe_unused]] __shared__ double norms[Plain ? 1 : maxRank];
    [[maybe_unused]] __shared__ double pressure;
    const int lane = threadIdx.x;
    const int g = lane >> 4, t = lane & 15;
    double* current = population + blockIdx.x * rank * 48;
    for (int index = lane; index < rank * 48; index += optThreads) terms[index / 48][index % 48] = current[index];
    __syncthreads();
    [[maybe_unused]] int mask = Plain ? 0 : masks[blockIdx.x];
    [[maybe_unused]] int policy = Plain ? 0 : policies[blockIdx.x];
    [[maybe_unused]] bool staged = !Plain && (policy & 4096) && !(policy & 2048) && (policy & 4);
    if constexpr (!Plain) {
        if (staged && start == 0) {
            if (lane < rank) balanceProduct(terms[lane]);
            __syncthreads();
        }
    }
    bool prevValid = false;
    for (int sweep = start; sweep < end; sweep++) {
        if constexpr (!Plain) {
            // Experimental batches use equal Euclidean leg norms in all four arms.
            if (orbit) {
                if (lane < rank) {
                    double* f = terms[lane];
                    double q[3] = {};
                    #pragma unroll
                    for (int j = 0; j < 48; ++j) q[j/16] = fma(f[j], f[j], q[j/16]);
                    double m = cbrt(q[0]*q[1]*q[2]);
                    if (m > 0 && isfinite(m)) {
                        double s0 = sqrt(m / q[0]), s1 = sqrt(m / q[1]), s2 = sqrt(m / q[2]);
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) { f[j] *= s0; f[16+j] *= s1; f[32+j] *= s2; }
                    }
                }
                prevValid = false;
                __syncthreads();
            }
            // Reweight the three least-squares solves using the product norms at sweep entry.
            if (policy & 32) {
                if (lane < rank) {
                    double squared = 1;
                    #pragma unroll
                    for (int leg = 0; leg < 3; leg++) {
                        double part = 0;
                        #pragma unroll
                        for (int i = 0; i < 16; i++) {
                            double value = terms[lane][16 * leg + i];
                            part = fma(value, value, part);
                        }
                        squared *= part;
                    }
                    norms[lane] = sqrt(squared);
                }
                __syncthreads();
                if (lane == 0) {
                    double total = 0;
                    for (int term = 0; term < rank; term++) total += norms[term];
                    double budget = 8. * (64 << ((policy >> 6) & 3));
                    if (policy & 2048) budget = .5 * (policy >> 12);
                    if (policy & 256) {
                        double tr = fmin(1., (sweep + 1.) / (.75 * sweeps));
                        budget *= 2. - tr * tr * (3. - 2. * tr);
                    }
                    double threshold = (policy & 1024) ? .999 : .96;
                    pressure = .025 * fmin(1., fmax(0., total / budget - threshold));
                }
                __syncthreads();
            }
        }
        double damping = sweep < sweeps / 2 ? .001 : sweep < sweeps * 7 / 8 ? .0001 : .000001;
        if (sweep == 0) damping = 1e-8;
        for (int leg = 0; leg < 3; leg++) {
            int next = (leg + 1) % 3 * 16, last = (leg + 2) % 3 * 16;
            // Snake-balanced zero-division Gram pass: stores G(next) in strict lower triangle system[col][row] + prevDiag[row].
            auto gramRow = [&](int row, bool initPrev) {
                const double* rl = terms[row] + (initPrev ? next : last);
                for (int col = row + t; col < rank; col += 16) {
                    const double* cl = terms[col] + (initPrev ? next : last);
                    double dot = 0;
                    #pragma unroll
                    for (int k = 0; k < 16; k++) dot = fma(rl[k], cl[k], dot);
                    if (initPrev) {
                        if (row == col) prevDiag[row] = dot;
                        else system[col][row] = dot;
                    } else {
                        double first = (row == col) ? prevDiag[row] : system[col][row];
                        system[row][col] = first * dot;
                        if (row == col) prevDiag[row] = dot;
                        else system[col][row] = dot;
                    }
                }
            };
            if (!prevValid) {
                for (int base = 0; base < rank; base += 2 * optGroups) {
                    int r0 = base + g;
                    if (r0 < rank) gramRow(r0, true);
                    int r1 = base + 2 * optGroups - 1 - g;
                    if (r1 < rank) gramRow(r1, true);
                }
                prevValid = true;
            }
            for (int base = 0; base < rank; base += 2 * optGroups) {
                int r0 = base + g;
                if (r0 < rank) gramRow(r0, false);
                int r1 = base + 2 * optGroups - 1 - g;
                if (r1 < rank) gramRow(r1, false);
            }
            for (int row = g; row < rank; row += optGroups) {
                const double* rn = terms[row] + next + 4 * (t & 3);
                const double* rl = terms[row] + last + (t >> 2);
                system[row][rank + t] = fma(rn[0], rl[0], fma(rn[1], rl[4], fma(rn[2], rl[8], rn[3] * rl[12])));
            }
            __syncthreads();
            if (lane < rank) {
                double diagonal = system[lane][lane];
                double weight = fma(damping, diagonal, 1e-10);
                double regularizer = penalty;
                double extra = 0.0;
                if constexpr (!Plain) {
                    regularizer += (policy & 8) ? 1e-6 : 0.;
                    if (policy & 32) regularizer += pressure / fmax(1., norms[lane]);
                    else if ((policy & 16) && !(policy & 1024) && sweep < sweeps / 2) regularizer += 5e-7;
                    if (policy & 2) {
                        double squared = 0;
                        #pragma unroll
                        for (int index = 0; index < 16; index++) {
                            double value = terms[lane][leg * 16 + index];
                            squared = fma(value, value, squared);
                        }
                        regularizer += fmin(.01, 1e-8 * fmax(0., fma(diagonal, squared, -256.)));
                    }
                    if (orbit && (policy & 16384) && 4*sweep < 3*sweeps) {
                        double tr = fmod(8.*sweep/(3.*sweeps), 1.);
                        extra = tr < .2 ? .001 + .045*tr : .0125*(1.-tr);
                    }
                }
                double newDiag = fma(regularizer, diagonal, diagonal + extra + weight);
                system[lane][lane] = newDiag;
                if (lane == 0) invDiag[0] = rsqrt(newDiag);
                #pragma unroll
                for (int index = 0; index < 16; index++)
                    system[lane][rank + index] = fma(weight, terms[lane][leg * 16 + index], system[lane][rank + index]);
            }
            __syncthreads();
            if constexpr (!Plain) {
                if ((policy & 4) && sweep >= sweeps / (staged ? 4 : 2) && (sweep % 8 == 7 || sweep + 1 == sweeps)) {
                    double progress = staged ? fmax(0., (4. * (sweep + 1) - sweeps) / (3. * sweeps))
                        : (2. * (sweep + 1) - sweeps) / sweeps;
                    int limit = staged ? 16 >> min(3, int(progress * 4.)) : 16;
                    double attraction = (staged ? .05 : .01) * progress * progress;
                    for (int row = g; row < rank; row += optGroups) {
                        double currentValue = terms[row][leg * 16 + t];
                        double target = staged && (policy & 8192) ? nearbyint(currentValue * limit) / limit : fraction(currentValue, limit);
                        system[row][rank + t] = fma(attraction * system[row][row], target, system[row][rank + t]);
                    }
                    __syncthreads();
                    if (lane < rank) {
                        double nd = system[lane][lane] * (1.0 + attraction);
                        system[lane][lane] = nd;
                        if (lane == 0) invDiag[0] = rsqrt(nd);
                    }
                    __syncthreads();
                }
            }
            // Zero-division snake-balanced forward Cholesky (row scale packed contiguously from lane 0).
            for (int pivot = 0; pivot < rank; pivot++) {
                double invP = invDiag[pivot];
                int scol = pivot + 1 + lane;
                if (scol < rank + 16) system[pivot][scol] *= invP;
                __syncthreads();
                int rem = rank - 1 - pivot;
                if (rem > 0) {
                    for (int base = 0; base < rem; base += 2 * optGroups) {
                        int dr0 = base + g;
                        if (dr0 < rem) {
                            int row = pivot + 1 + dr0;
                            double a = -system[pivot][row];
                            for (int col = row + t; col < rank + 16; col += 16)
                                system[row][col] = fma(a, system[pivot][col], system[row][col]);
                        }
                        int dr1 = base + 2 * optGroups - 1 - g;
                        if (dr1 < rem) {
                            int row = pivot + 1 + dr1;
                            double a = -system[pivot][row];
                            for (int col = row + t; col < rank + 16; col += 16)
                                system[row][col] = fma(a, system[pivot][col], system[row][col]);
                        }
                    }
                    if (lane == 0) invDiag[pivot + 1] = rsqrt(system[pivot + 1][pivot + 1]);
                } else if (lane < 16) {
                    // At pivot == rank - 1, immediately finalize x[rank - 1] before back-sub (zero extra barrier!).
                    double s = system[pivot][rank + lane] * invP;
                    system[pivot][rank + lane] = s;
                    terms[pivot][leg * 16 + lane] = s;
                }
                __syncthreads();
            }
            // Zero-redundant-DMUL back-substitution: row == pivot - 1 immediately scales & commits x[pivot - 1].
            for (int pivot = rank - 1; pivot >= 1; pivot--) {
                if (g < pivot) {
                    double solved = system[pivot][rank + t];
                    for (int row = pivot - 1 - g; row >= 0; row -= optGroups) {
                        double v = fma(-system[row][pivot], solved, system[row][rank + t]);
                        if (row == pivot - 1) {
                            v *= invDiag[pivot - 1];
                            terms[pivot - 1][leg * 16 + t] = v;
                        }
                        system[row][rank + t] = v;
                    }
                }
                __syncthreads();
            }
            if constexpr (!Plain) {
                if ((policy & 16) && ((policy & 1024) || sweep >= sweeps / 2)) {
                    if (lane < rank) {
                        double left = 0, right = 0;
                        #pragma unroll
                        for (int index = 0; index < 16; index++) {
                            left = fmax(left, fabs(terms[lane][next + index]));
                            right = fmax(right, fabs(terms[lane][last + index]));
                        }
                        if (left * right > 0) {
                            double limit = 63.999999 / (left * right);
                            #pragma unroll
                            for (int index = 0; index < 16; index++) {
                                double& value = terms[lane][16 * leg + index];
                                value = fmax(-limit, fmin(value, limit));
                            }
                        }
                    }
                    __syncthreads();
                }
                if (mask) {
                    // project() expects `threads` stride; handle cleanly with optThreads here.
                    int grp = mask >> 12 ? 4 : 2;
                    for (int index = lane; index < ((rank + grp - 1) / grp) * 16; index += optThreads) {
                        int row = (index >> 4) * grp, cIdx = index & 15, coordinate = leg * 16 + cIdx;
                        int first = factorSign(mask, leg, cIdx);
                        int second = factorSign(mask >> 12, leg, cIdx);
                        if (grp == 4 && row + 3 < rank) {
                            double value = .25 * (terms[row][coordinate] + first * terms[row + 1][coordinate]
                                + second * terms[row + 2][coordinate] + first * second * terms[row + 3][coordinate]);
                            terms[row][coordinate] = value;
                            terms[row + 1][coordinate] = first * value;
                            terms[row + 2][coordinate] = second * value;
                            terms[row + 3][coordinate] = first * second * value;
                        } else {
                            if (row + 1 < rank) {
                                double value = second < 0 ? 0 : .5 * (terms[row][coordinate] + first * terms[row + 1][coordinate]);
                                terms[row][coordinate] = value;
                                terms[row + 1][coordinate] = first * value;
                            }
                            if ((rank - row) % 2 && (first < 0 || second < 0)) terms[rank - 1][coordinate] = 0;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (!Plain) {
            bool releasing = orbit && (policy & 65536) && !(policy & 2048);
            double tRelease = fmin(1., (sweep + 1.) / (.75 * sweeps));
            double freePart = releasing ? tRelease*tRelease*(3.-2.*tRelease) : 0.;
            if (orbit && (policy & 32768) && freePart < 1.) {
                for (int i = lane; i < 48*rank; i += optThreads) {
                    int code = orbit[i], j = abs(code)-1;
                    if (j < i) continue;
                    double& a = terms[i/48][i%48];
                    double& b = terms[j/48][j%48];
                    double mean = .5*(a + (code < 0 ? -b : b));
                    double x = a, y = b;
                    a = mean + freePart*(x-mean);
                    if (j != i) {
                        double target = code < 0 ? -mean : mean;
                        b = target + freePart*(y-target);
                    }
                }
                prevValid = false;
                __syncthreads();
            }
            if ((policy & 512) && freePart < 1.) {
                if (lane < rank) balanceProduct(terms[lane]);
                __syncthreads();
                int full = rank - rank % 3;
                for (int i = lane; i < full * 16; i += optThreads) {
                    int term = (i / 48) * 3, leg = (i / 16) % 3, k = i % 16;
                    double& a = terms[term][16 * leg + k];
                    double& b = terms[term + 1][16 * ((leg + 2) % 3) + k];
                    double& c = terms[term + 2][16 * ((leg + 1) % 3) + k];
                    double mean = (a + b + c) / 3.;
                    a = mean + freePart*(a-mean);
                    b = mean + freePart*(b-mean);
                    c = mean + freePart*(c-mean);
                }
                if (lane < (rank - full) * 16) {
                    int term = full + lane / 16, k = lane % 16;
                    double mean = (terms[term][k] + terms[term][16+k] + terms[term][32+k]) / 3.;
                    for (int leg=0; leg<3; leg++) {
                        double& x = terms[term][16*leg+k];
                        x = mean + freePart*(x-mean);
                    }
                }
                prevValid = false;
                __syncthreads();
            }
        }
    }
    if constexpr (!Plain) {
        if ((policy & 16) && end == sweeps) {
            if (lane < rank) balanceProduct(terms[lane]);
            __syncthreads();
        }
    }
    for (int index = lane; index < rank * 48; index += optThreads) current[index] = terms[index / 48][index % 48];
}

__global__ void score(const double* __restrict__ population, int rank, int sweep, double* __restrict__ best, double* __restrict__ losses, int* __restrict__ steps, double* __restrict__ endpoint = nullptr) {
    __shared__ double terms[maxRank][48];
    __shared__ double warpSums[8];
    __shared__ int save;
    int lane = threadIdx.x;
    int offset = blockIdx.x * rank * 48;
    for (int index = lane; index < rank * 48; index += threads) terms[index / 48][index % 48] = population[offset + index];
    __syncthreads();
    // Each of the 256 threads owns one (right, output) pair and all 16 `left` fibers in registers (0 B stack!):
    // hoists `vw = terms[t][16+right] * terms[t][32+output]` across all 16 left fibers (~1.88x fewer FP64 ops!).
    int right = lane >> 4, output = lane & 15;
    int leftHit = ((right & 3) == (output >> 2)) ? (((output & 3) << 2) | (right >> 2)) : -1;
    double err[16];
    #pragma unroll
    for (int left = 0; left < 16; left++) err[left] = (left == leftHit) ? -1.0 : 0.0;
    for (int term = 0; term < rank; term++) {
        double vw = terms[term][16 + right] * terms[term][32 + output];
        const double* u = terms[term];
        #pragma unroll
        for (int left = 0; left < 16; left++)
            err[left] = fma(u[left], vw, err[left]);
    }
    double loss = 0.0;
    #pragma unroll
    for (int left = 0; left < 16; left++)
        loss = fma(err[left], err[left], loss);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) loss += __shfl_xor_sync(0xffffffffu, loss, d);
    if ((lane & 31) == 0) warpSums[lane >> 5] = loss;
    __syncthreads();
    if (!lane) {
        double total = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; w++) total += warpSums[w];
        if (endpoint) endpoint[blockIdx.x] = total;
        save = sweep == 0 || total < losses[blockIdx.x];
        if (save) {
            losses[blockIdx.x] = total;
            steps[blockIdx.x] = sweep;
        }
    }
    __syncthreads();
    if (save)
        for (int index = lane; index < rank * 48; index += threads) best[offset + index] = terms[index / 48][index % 48];
}
}

#include "rank_jacobian.cuh"
#include "rank_repair.cuh"
#include "rank_groups.cuh"
#include "rank_exterior.cuh"
#include "rank_blocks.cuh"

extern "C" EXPORT int rank_orbit(double* factors, const int* masks, const int* policies, int rank, int count,
    int sweeps, int cycles, double penalty, double* losses, int* steps, float* milliseconds, double* endpoint, double* endpointLoss, const int* orbit) {
    if (!factors || !masks || !policies || !milliseconds || !losses || !steps || rank < 34 || rank > maxRank ||
        count < 1 || count > 8192 || sweeps < 0 || sweeps > 4096 || !(penalty >= 0 && penalty <= 1)) return -1;
    if (cycles < 1 || cycles > 32 || sweeps * cycles > 8192 || (endpoint == nullptr) != (endpointLoss == nullptr)
        || (endpoint && sweeps == 0)) return -1;
    if (orbit) {
        for (int i = 0; i < rank*48; ++i) {
            int c = orbit[i];
            if (!c || c < -rank*48 || c > rank*48 ||
                orbit[abs(c)-1] != (c < 0 ? -1 : 1)*(i+1)) return -2;
        }
    }
    struct OrbitWs {
        Buffer<double> population, best, scores, last;
        Buffer<int> symmetry, selected, rules, action;
        cudaStream_t stream = nullptr;
        cudaEvent_t begin = nullptr, finish = nullptr;
    };
    static std::mutex gate;
    static std::map<int, OrbitWs> workspaces;
    std::lock_guard<std::mutex> lock(gate);
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    OrbitWs& ws = workspaces[device];
    if (!ws.stream) CHECK_CUDA(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking));
    if (!ws.begin) CHECK_CUDA(cudaEventCreate(&ws.begin));
    if (!ws.finish) CHECK_CUDA(cudaEventCreate(&ws.finish));
    size_t size = (size_t)count * rank * 48;
    // Allocate all buffers before enqueuing async copies on ws.stream.
    if (orbit) CHECK_CUDA(ws.action.allocate(rank*48));
    CHECK_CUDA(ws.population.allocate(size));
    CHECK_CUDA(ws.best.allocate(size));
    CHECK_CUDA(ws.scores.allocate(count));
    if (endpoint) CHECK_CUDA(ws.last.allocate(count));
    CHECK_CUDA(ws.symmetry.allocate(count));
    CHECK_CUDA(ws.selected.allocate(count));
    CHECK_CUDA(ws.rules.allocate(count));
    cudaStream_t stream = ws.stream;
    RankDrain drain{stream};
    if (orbit)
        CHECK_CUDA(cudaMemcpyAsync(ws.action.data, orbit, rank*48*sizeof(int), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.rules.data, policies, count * sizeof(int), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.population.data, factors, size * sizeof(double), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(ws.symmetry.data, masks, count * sizeof(int), cudaMemcpyHostToDevice, stream));
    bool anyGrad = false, anyMask = false, anyPolicy = false;
    for (int i = 0; i < count; i++) {
        if (policies[i] & 1) anyGrad = true;
        if (policies[i] != 0) anyPolicy = true;
        if (masks[i] != 0) anyMask = true;
    }
    const bool isPlain = !orbit && !anyMask && !anyPolicy;
    CHECK_CUDA(cudaEventRecord(ws.begin, stream));
    score<<<count, threads, 0, stream>>>(ws.population.data, rank, 0, ws.best.data, ws.scores.data, ws.selected.data);
    CHECK_CUDA(cudaGetLastError());
    if (sweeps == 0) {
        if (anyGrad) {
            gradient<<<count, threads, 0, stream>>>(ws.population.data, ws.symmetry.data, ws.rules.data, rank);
            CHECK_CUDA(cudaGetLastError());
        }
        score<<<count, threads, 0, stream>>>(ws.population.data, rank, 1, ws.best.data, ws.scores.data, ws.selected.data);
        CHECK_CUDA(cudaGetLastError());
    }
    // Without per-8-sweep gradient steps, fuse up to 32 sweeps per launch so prevGram stays hot in SMEM across sweeps!
    const int chunk = anyGrad ? 8 : 32;
    for (int cycle = 0; cycle < cycles; cycle++)
    for (int start = 0; start < sweeps; start += chunk) {
        int end = min(start + chunk, sweeps);
        if (anyGrad) {
            gradient<<<count, threads, 0, stream>>>(ws.population.data, ws.symmetry.data, ws.rules.data, rank);
            CHECK_CUDA(cudaGetLastError());
        }
        if (isPlain)
            optimize<true><<<count, optThreads, 0, stream>>>(ws.population.data, ws.symmetry.data, ws.rules.data, rank, start, end, sweeps, penalty, nullptr);
        else
            optimize<false><<<count, optThreads, 0, stream>>>(ws.population.data, ws.symmetry.data, ws.rules.data, rank, start, end, sweeps, penalty, orbit ? ws.action.data : nullptr);
        CHECK_CUDA(cudaGetLastError());
        if (end % 32 == 0 || end == sweeps) {
            score<<<count, threads, 0, stream>>>(ws.population.data, rank, cycle * sweeps + end, ws.best.data, ws.scores.data, ws.selected.data,
                (endpoint && cycle + 1 == cycles && end == sweeps) ? ws.last.data : nullptr);
            CHECK_CUDA(cudaGetLastError());
        }
    }
    CHECK_CUDA(cudaEventRecord(ws.finish, stream));
    CHECK_CUDA(cudaMemcpyAsync(factors, ws.best.data, size * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(losses, ws.scores.data, count * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(steps, ws.selected.data, count * sizeof(int), cudaMemcpyDeviceToHost, stream));
    if (endpoint) {
        CHECK_CUDA(cudaMemcpyAsync(endpoint, ws.population.data, size * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(endpointLoss, ws.last.data, count * sizeof(double), cudaMemcpyDeviceToHost, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    drain.s = nullptr;
    CHECK_CUDA(cudaEventElapsedTime(milliseconds, ws.begin, ws.finish));
    return 0;
}

extern "C" EXPORT int rank_refine(double* factors, const int* masks, const int* policies, int rank, int count,
    int sweeps, int cycles, double penalty, double* losses, int* steps, float* milliseconds, double* endpoint, double* endpointLoss) {
    return rank_orbit(factors, masks, policies, rank, count, sweeps, cycles, penalty, losses, steps,
        milliseconds, endpoint, endpointLoss, nullptr);
}
