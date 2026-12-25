// Qwen2.5-1.5B, one FP16 vector, bitsandbytes NF4, 64 weights per FP32 scale.
// No toolkit headers required. Launch with 128 threads.
using u32 = unsigned int;
using f16 = unsigned short;

__device__ __forceinline__ float unpack(f16 h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ f16 pack(float x) {
    f16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float reduce(float a) {
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        a += __shfl_down_sync(0xffffffffu, a, delta);
    return a;
}

// A warp holds two copies of the 16-level NF4 table in its registers.
// Each lane reads four consecutive weight bytes and eight input halves.
__device__ __forceinline__ float dot8(uint4 x, u32 w, float level) {
    const u32 pairs[4] = {x.x, x.y, x.z, x.w};
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        u32 byte = w >> (8*j);
        float even = __shfl_sync(0xffffffffu, level, (byte >> 4) & 15);
        float odd  = __shfl_sync(0xffffffffu, level, byte & 15);
        sum = fmaf(unpack((f16)pairs[j]), even, sum);
        sum = fmaf(unpack((f16)(pairs[j] >> 16)), odd, sum);
    }
    return sum;
}

// Grid 2240 x 128. One warp computes one output for both projections.
extern "C" __global__ void gate_up(
    const uint4* __restrict__ input, f16* __restrict__ output,
    const float* __restrict__ table,
    const u32* __restrict__ gw, const float* __restrict__ gs,
    const u32* __restrict__ uw, const float* __restrict__ us) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const float level = table[lane & 15];
    float gate = 0.f, up = 0.f;
    #pragma unroll 2
    for (int k = lane; k < 1536 / 8; k += 32) {
        int index = row * (1536 / 8) + k;
        uint4 x = input[k];
        u32 g = gw[index], u = uw[index];
        gate = fmaf(dot8(x, g, level), gs[index >> 3], gate);
        up = fmaf(dot8(x, u, level), us[index >> 3], up);
    }
    gate = reduce(gate);
    up = reduce(up);
    if (!lane) {
        gate = unpack(pack(gate));
        float act = unpack(pack(gate / (1.f + __expf(-gate))));
        output[row] = pack(act * unpack(pack(up)));
    }
}

// Grid 1536 x 128. Four warps cooperate on each long down-projection row.
extern "C" __global__ void down(
    const uint4* __restrict__ input, f16* __restrict__ output,
    const float* __restrict__ table,
    const u32* __restrict__ w, const float* __restrict__ s) {
    const int tid = threadIdx.x;
    const float level = table[tid & 15];
    float sum = 0.f;
    for (int k = tid; k < 8960 / 8; k += 128) {
        int index = blockIdx.x * (8960 / 8) + k;
        sum = fmaf(dot8(input[k], w[index], level), s[index >> 3], sum);
    }
    __shared__ float partial[4];
    sum = reduce(sum);
    if (!(tid & 31)) partial[tid >> 5] = sum;
    __syncthreads();
    if (!tid)
        output[blockIdx.x] = pack((partial[0] + partial[1]) + (partial[2] + partial[3]));
}

// One warp per 1536-wide attention row. The packed Q/K/V matrices stay
// separate, so the model needs no duplicate weights or offline repacking.
__device__ __forceinline__ float attention_row(
    const uint4* input, const u32* w, const float* s, int row, float level) {
    const int lane = threadIdx.x & 31;
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int k = lane + 32 * i;
        int index = row * 192 + k;
        sum = fmaf(dot8(input[k], w[index], level), s[index >> 3], sum);
    }
    return reduce(sum);
}

// Grid 512 x 128. Output is contiguous [Q(1536), K(256), V(256)].
extern "C" __global__ void qkv(
    const uint4* input, f16* output, const float* table,
    const u32* qw, const float* qs, const f16* qb,
    const u32* kw, const float* ks, const f16* kb,
    const u32* vw, const float* vs, const f16* vb) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = r < 1536 ? r : (r < 1792 ? r - 1536 : r - 1792);
    const u32* w = r < 1536 ? qw : (r < 1792 ? kw : vw);
    const float* s = r < 1536 ? qs : (r < 1792 ? ks : vs);
    const f16* b = r < 1536 ? qb : (r < 1792 ? kb : vb);
    float y = attention_row(input, w, s, row, table[threadIdx.x & 15]);
    if (!(threadIdx.x & 31)) output[r] = pack(y + unpack(b[row]));
}

// Grid 384 x 128. The attention output projection has no bias.
extern "C" __global__ void attn_out(
    const uint4* input, f16* output, const float* table, const u32* w, const float* s) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    float y = attention_row(input, w, s, row, table[threadIdx.x & 15]);
    if (!(threadIdx.x & 31)) output[row] = pack(y);
}
