// Qwen3-14B only. Compiled together with qwen_nf4.cu, 128 threads per CTA.
extern "C" __global__ void gate_up14(const uint4* x, f16* y, const float* t,
    const u32* g, const float* gs, const u32* u, const float* us) {
    gate_pair<5120>(x, y, t, g, gs, u, us);
}

extern "C" __global__ void down14(const uint4* x, f16* y, const float* t,
    const u32* w, const float* s) {
    down_row<17408>(x, y, t, w, s);
}

// Full attention, bias-free, 40 query heads and 8 key/value heads of width 128.
extern "C" __global__ void qkv14(const uint4* x, f16* y, const float* table,
    const u32* q, const float* qs, const u32* k, const float* ks,
    const u32* v, const float* vs) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int i = r < 5120 ? r : (r < 6144 ? r - 5120 : r - 6144);
    const u32* w = r < 5120 ? q : (r < 6144 ? k : v);
    const float* s = r < 5120 ? qs : (r < 6144 ? ks : vs);
    float result = attention_row<5120>(x, w, s, i, table[threadIdx.x & 15]);
    if (!(threadIdx.x & 31)) y[r] = pack(result);
}

extern "C" __global__ void out14(const uint4* x, f16* y, const float* table,
    const u32* w, const float* s) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    float result = attention_row<5120>(x, w, s, r, table[threadIdx.x & 15]);
    if (!(threadIdx.x & 31)) y[r] = pack(result);
}

// Qwen3 rounds the normalized value to FP16 before applying the weight.
// Unlike Qwen3.5, these weights do not have an implicit +1 offset.
template<int Width>
__device__ __forceinline__ void rms_row14(const f16* x, const f16* w, f16* out) {
    int t = threadIdx.x, base = Width * blockIdx.x;
    __shared__ float parts[4];
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < Width; j += 128) {
        float v = unpack(x[base + t + j]);
        sum = fmaf(v, v, sum);
    }
    sum = reduce(sum);
    if (!(t & 31)) parts[t >> 5] = sum;
    __syncthreads();
    float total = (parts[0]+parts[1]) + (parts[2]+parts[3]);
    float scale = rsqrtf(total / Width + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < Width; j += 128) {
        int i = base + t + j;
        float norm = unpack(pack(unpack(x[i]) * scale));
        out[i] = pack(norm * unpack(w[t + j]));
    }
}

extern "C" __global__ void rms14(const f16* x, const f16* w, f16* out) {
    rms_row14<5120>(x, w, out);
}

extern "C" __global__ void head_rms14(const f16* x, const f16* w, f16* out) {
    rms_row14<128>(x, w, out);
}
