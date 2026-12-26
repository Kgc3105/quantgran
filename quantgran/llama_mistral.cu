// 4096-wide Llama and Mistral decoders with 32 query heads and 8 KV heads.
// Compiled after the common NF4 device functions. Each block has 128 threads.
extern "C" __global__ void gate_up4096(const uint4* x, f16* y, const float* t,
    const u32* g, const float* gs, const u32* u, const float* us) {
    gate_pair<4096>(x, y, t, g, gs, u, us);
}

extern "C" __global__ void down4096(const uint4* x, f16* y, const float* t,
    const u32* w, const float* s) {
    down_row<14336>(x, y, t, w, s);
}

extern "C" __global__ void qkv4096(const uint4* x, f16* y, const float* table,
    const u32* q, const float* qs, const u32* k, const float* ks,
    const u32* v, const float* vs) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int i = r < 4096 ? r : (r < 5120 ? r - 4096 : r - 5120);
    const u32* w = r < 4096 ? q : (r < 5120 ? k : v);
    const float* s = r < 4096 ? qs : (r < 5120 ? ks : vs);
    float result = attention_row<4096>(x, w, s, i, table[threadIdx.x & 15]);
    if (!(threadIdx.x & 31)) y[r] = pack(result);
}

extern "C" __global__ void out4096(const uint4* x, f16* y, const float* table,
    const u32* w, const float* s) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    float result = attention_row<4096>(x, w, s, r, table[threadIdx.x & 15]);
    if (!(threadIdx.x & 31)) y[r] = pack(result);
}
