// One token, eight GPU-selected experts. Each descriptor has three projections
// (gate, up, down), each encoded as (weight pointer, scale pointer, format).
// The descriptor header holds the number of experts and the intermediate width.
// All launches use 128 threads. Common FP16 and NF4 primitives come from qwen_nf4.cu.
using word = unsigned long long;

template<int Width>
__device__ __forceinline__ float expert_dot(
    const uint4* x, const word* projection, int row, float nf4) {
    int lane = threadIdx.x & 31;
    int fmt = (int)projection[2];
    float sum = 0.f;
    const float* scales = (const float*)projection[1];
    const u32* data = (const u32*)projection[0];
    const float level = fmt == 0 ? nf4 : float((lane & 15) - 8);
    #pragma unroll 2
    for (int k = lane; k < Width / 8; k += 32) {
        const int i = row * (Width / 8) + k;
        uint4 v = x[k];
        if (fmt <= 1) {
            sum = fmaf(dot8(v, data[i], level), scales[i >> 3], sum);
        } else {
            const f16* h = (const f16*)&v;
            float partial = 0.f;
            if (fmt == 2) {
                const signed char* codes = (const signed char*)data + i * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    partial = fmaf(unpack(h[j]), float(codes[j]), partial);
                sum = fmaf(partial, scales[i >> 3], sum);
            } else {
                const f16* w = (const f16*)data + i * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    sum = fmaf(unpack(h[j]), unpack(w[j]), sum);
            }
        }
    }
    return reduce(sum);
}

extern "C" __global__ void moe_gate_up(const uint4* x, f16* hidden,
    const word* desc, const word* ids, const float* table) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int mid = (int)desc[1], slot = r / mid, row = r % mid;
    word expert = ids[slot];
    if (expert >= desc[0]) {
        if (!(threadIdx.x & 31)) hidden[r] = pack(__int_as_float(0x7fc00000));
        return;
    }
    const word* p = desc + 2 + 9 * expert;
    float level = table[threadIdx.x & 15];
    float gate = expert_dot<2048>(x, p, row, level);
    float up = expert_dot<2048>(x, p + 3, row, level);
    if (!(threadIdx.x & 31)) {
        gate = unpack(pack(gate));
        float act = unpack(pack(gate / (1.f + __expf(-gate))));
        hidden[r] = pack(act * unpack(pack(up)));
    }
}

extern "C" __global__ void moe_down(const uint4* hidden, f16* out,
    const word* desc, const word* ids, const float* table) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int slot = r >> 11, row = r & 2047;
    word expert = ids[slot];
    if (expert >= desc[0]) {
        if (!(threadIdx.x & 31)) out[r] = pack(__int_as_float(0x7fc00000));
        return;
    }
    const word* p = desc + 2 + 9 * expert + 6;
    float level = table[threadIdx.x & 15];
    float value = desc[1] == 512
        ? expert_dot<512>(hidden + slot * 64, p, row, level)
        : expert_dot<768>(hidden + slot * 96, p, row, level);
    if (!(threadIdx.x & 31)) out[r] = pack(value);
}

extern "C" __global__ void moe_combine(const f16* expert_outputs, const float* weights, f16* out) {
    int row = blockIdx.x * 128 + threadIdx.x;
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        total = fmaf(unpack(expert_outputs[i * 2048 + row]), weights[i], total);
    out[row] = pack(total);
}
