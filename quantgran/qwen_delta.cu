// Compiled with qwen_nf4.cu for its half conversion and warp reduction helpers.
// Fixed Qwen3.5-4B layout: 16 Q/K heads, 32 V heads, head width 128.
// All blocks have 128 threads. Only one token mutates each cache at a time.
__device__ __forceinline__ float block_sum(float x) {
    __shared__ float part[4];
    float sum = reduce(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sum;
    __syncthreads();
    return (part[0]+part[1]) + (part[2]+part[3]);
}

__device__ __forceinline__ float silu35(float x) {
    return x / (1.f + expf(-x));
}

// Advance the causal depthwise convolution, activate, normalize Q/K and
// compute the two scalar gates. Each CTA owns one head of Q, K or V.
extern "C" __global__ void prepare35(
    const f16* proj, f16* history, const f16* weight, const float* log_a,
    const float* bias, float* out) {
    const int head = blockIdx.x, t = threadIdx.x;
    const int i = 128 * head + t;
    f16* h = history + 4*i;
    const f16* w = weight + 4*i;
    float v = 0.f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        h[j] = h[j+1];
        v = fmaf(unpack(h[j]), unpack(w[j]), v);
    }
    h[3] = proj[i];
    v = fmaf(unpack(h[3]), unpack(w[3]), v);
    v = unpack(pack(silu35(unpack(pack(v)))));
    if (head < 32) {
        v *= rsqrtf(block_sum(v*v) + 1.e-6f);
        if (head < 16) v *= 0.08838834764831845f;
    } else if (t == 0) {
        int k = head-32;
        float b = unpack(proj[12288+k]), a = unpack(proj[12320+k]) + bias[k];
        float softplus = fmaxf(a,0.f) + log1pf(expf(-fabsf(a)));
        out[8192+k] = unpack(pack(1.f / (1.f + expf(-b))));
        out[8224+k] = expf(-expf(log_a[k]) * softplus);
    }
    out[i] = v;
}

// One CTA owns 8 value columns. Each of its 16 groups holds 8 rows in
// registers, so the FP32 state is read and written only once per token.
extern "C" __global__ void recurrent35(const float* x, float* state, f16* out) {
    __shared__ float partial[128];
    int t = threadIdx.x, head = blockIdx.x / 16;
    int col = (blockIdx.x % 16)*8 + t%8, row = t/8;
    int base = head*16384 + row*128 + col;
    int q = (head/2)*128 + row;
    float s[8], k[8], pred = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[i] = state[base + 2048*i] * x[8224+head];
        k[i] = x[2048 + q + i*16];
        pred = fmaf(s[i], k[i], pred);
    }
    partial[t] = pred;
    __syncthreads();
    if (t < 8) {
        float mem = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) mem += partial[t + 8*i];
        partial[t] = (x[4096 + head*128 + col] - mem) * x[8192+head];
    }
    __syncthreads();
    float delta = partial[t%8], value = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float next = fmaf(k[i], delta, s[i]);
        state[base + 2048*i] = next;
        value = fmaf(x[q + 16*i], next, value);
    }
    __syncthreads();
    partial[t] = value;
    __syncthreads();
    if (t < 8) {
        float result = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) result += partial[t + i*8];
        out[head*128 + col] = pack(result);
    }
}

extern "C" __global__ void gated35(f16* x, const f16* proj, const f16* weight) {
    int t = threadIdx.x, i = 128 * blockIdx.x + t;
    float v = unpack(x[i]);
    float norm = v * rsqrtf(block_sum(v*v) / 128.f + 1.e-6f);
    float scaled = unpack(pack(unpack(pack(norm)) * unpack(weight[t])));
    x[i] = pack(scaled * silu35(unpack(proj[8192+i])));
}

// A separate block per token also handles multi-token prefill.
extern "C" __global__ void rms35(const f16* x, const f16* weight, f16* y) {
    int t = threadIdx.x, base = 2560 * blockIdx.x + t;
    float sum = 0.f, a[20];
    #pragma unroll
    for (int j=0; j<20; ++j) {
        a[j] = unpack(x[base + 128*j]);
        sum = fmaf(a[j], a[j], sum);
    }
    float inv = rsqrtf(block_sum(sum) / 2560.f + 1.e-6f);
    #pragma unroll
    for (int j=0; j<20; ++j)
        y[base + 128*j] = pack((a[j] * inv) * (1.f + unpack(weight[t+128*j])));
}
