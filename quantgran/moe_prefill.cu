// Top-8 prompt execution. Each assignment has a unique (token, slot) row.
// Launch 128 threads. counts has E expert counts, a tile count and an error flag.
// slots has E rows of N assignments each, jobs has E + ceil(N/32) entries.
extern "C" __global__ void route_prompt(const word* ids, const word* desc,
    int* counts, int* slots, int4* jobs, int assignments) {
    int slot = blockIdx.x * 128 + threadIdx.x;
    if (slot >= assignments) return;
    word expert = ids[slot];
    int experts = (int)desc[0];
    if (expert >= desc[0]) {
        atomicExch(counts + experts + 1, 1);
        return;
    }
    int rank = atomicAdd(counts + expert, 1);
    int index = (int)expert * assignments + rank;
    slots[index] = slot;
    if (!(rank & 31)) {
        int tile = atomicAdd(counts + experts, 1);
        jobs[tile] = make_int4((int)expert, rank, index, 0);
    }
}

// Each lane in a four-lane group loads eight consecutive K values. The
// activation and weight operands use the same permutation of the reduction axis.
__device__ __forceinline__ uint4 prompt_weight(const word* p, int offset, float nf4) {
    if (p[2] == 3) return ((const uint4*)p[0])[offset];
    float scale = ((const float*)p[1])[offset >> 3];
    uint4 result;
    f16* values = (f16*)&result;
    if (p[2] == 2) {
        uint2 bytes = ((const uint2*)p[0])[offset];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            values[i] = pack(scale * float(((const signed char*)&bytes)[i]));
    } else {
        u32 codes = ((const u32*)p[0])[offset];
        float level = p[2] == 0 ? nf4 : float(int(threadIdx.x & 15) - 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            // High nibble is the first input within each byte.
            int code = (codes >> (4 * (i ^ 1))) & 15;
            values[i] = pack(scale * __shfl_sync(0xffffffffu, level, code));
        }
    }
    return result;
}

// PTX m16n8k8. Each lane holds two pairs of output features for two tokens.
// https://docs.nvidia.com/cuda/parallel-thread-execution/#matrix-fragments-for-mma-m16n8k8
__device__ __forceinline__ void prompt_mma(float* acc, u32 a, u32 b, u32 w) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a), "r"(b), "r"(w));
}

template<bool Gate, int K, int N, int Tiles>
__device__ __forceinline__ void prompt_tile(const uint4* input, f16* output,
    const word* projections, const int* slots, int size, int start, float nf4) {
    int lane = threadIdx.x & 31, group = lane >> 2, col = lane & 3;
    int feature = start + (threadIdx.x >> 5) * 8;
    int rows[Tiles * 2];
    #pragma unroll
    for (int r = 0; r < Tiles * 2; ++r) {
        int pos = 8 * r + group;
        int slot = pos < size ? slots[pos] : 0;
        rows[r] = (Gate ? slot / 8 : slot) * (K / 8);
    }
    float acc[Tiles][4] = {}, up[Tiles][4] = {};
    #pragma unroll 1
    for (int k = col; k < K / 8; k += 4) {
        int offset = (feature + group) * (K / 8) + k;
        uint4 w = prompt_weight(projections, offset, nf4);
        uint4 u;
        if (Gate) u = prompt_weight(projections + 3, offset, nf4);
        #pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            uint4 a = input[rows[t*2] + k];
            uint4 b = input[rows[t*2+1] + k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                prompt_mma(acc[t], ((u32*)&a)[j], ((u32*)&b)[j], ((u32*)&w)[j]);
                if (Gate) prompt_mma(up[t], ((u32*)&a)[j], ((u32*)&b)[j], ((u32*)&u)[j]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int pos = t*16 + group + (j/2)*8;
            if (pos < size) {
                float v = unpack(pack(acc[t][j]));
                if (Gate) v = unpack(pack(v / (1.f + __expf(-v)))) * unpack(pack(up[t][j]));
                output[slots[pos] * N + feature + 2*col + (j&1)] = pack(v);
            }
        }
    }
}

template<bool Gate, int Mid>
__device__ __forceinline__ void prompt_projection(const uint4* input, f16* output,
    const word* desc, const float* table, const int* counts, const int* slots, const int4* jobs) {
    constexpr int N = Gate ? Mid : 2048;
    constexpr int K = Gate ? 2048 : Mid;
    int job = blockIdx.x / (N / 32);
    if (job >= counts[desc[0]] || counts[desc[0]+1]) return;
    int4 item = jobs[job];
    int size = counts[item.x] - item.y;
    const word* p = desc + 2 + 9*item.x + (Gate ? 0 : 6);
    int start = blockIdx.x % (N / 32) * 32;
    float nf4 = table[threadIdx.x & 15];
    if (size <= 16)
        prompt_tile<Gate,K,N,1>(input, output, p, slots+item.z, size, start, nf4);
    else
        prompt_tile<Gate,K,N,2>(input, output, p, slots+item.z, size, start, nf4);
}

extern "C" __global__ void prompt_gate_up(const uint4* x, f16* hidden,
    const word* desc, const float* table, const int* counts, const int* slots, const int4* jobs) {
    if (desc[1] == 512) prompt_projection<true,512>(x,hidden,desc,table,counts,slots,jobs);
    else prompt_projection<true,768>(x,hidden,desc,table,counts,slots,jobs);
}

extern "C" __global__ void prompt_down(const uint4* hidden, f16* partial,
    const word* desc, const float* table, const int* counts, const int* slots, const int4* jobs) {
    if (desc[1] == 512) prompt_projection<false,512>(hidden,partial,desc,table,counts,slots,jobs);
    else prompt_projection<false,768>(hidden,partial,desc,table,counts,slots,jobs);
}

extern "C" __global__ void prompt_combine(const f16* partial, const float* weights,
    f16* output, const word* desc, const int* counts) {
    int index = blockIdx.x * 128 + threadIdx.x, token = index / 2048;
    if (counts[desc[0]+1]) {
        output[index] = pack(__int_as_float(0x7fc00000));
        return;
    }
    float v = 0.f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot)
        v = fmaf(unpack(partial[(token*8+slot)*2048 + index%2048]), weights[token*8+slot], v);
    output[index] = pack(v);
}
