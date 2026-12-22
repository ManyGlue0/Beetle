// Rotary positions on the last values of each head.
#include "blocks.cuh"

constexpr int kThreads = 256;
constexpr float kPi = 3.14159265358979323846f;

// Port of ds4's rope_tail_kernel: one thread per rotation pair. Unlike the
// CPU reference's iterated multiply, theta comes from powf directly — the two
// paths differ only in rounding, which the test bounds against a double
// referee.
extern "C" __global__ void ds_rope_tail(float *__restrict__ x, uint32_t n_tok,
                            uint32_t n_head, uint32_t head_dim, uint32_t n_rot,
                            uint32_t pos0, uint32_t n_ctx_orig, int inverse,
                            float freq_base, float freq_scale,
                            float ext_factor, float attn_factor,
                            float beta_fast, float beta_slow) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t pairs = n_tok * n_head * (n_rot / 2);
    if (gid >= pairs) return;
    const uint32_t pair = gid % (n_rot / 2);
    const uint32_t tmp = gid / (n_rot / 2);
    const uint32_t h = tmp % n_head;
    const uint32_t t = tmp / n_head;
    const uint32_t n_nope = head_dim - n_rot;
    const uint32_t i = pair * 2;

    float corr0 = 0.0f, corr1 = 0.0f;
    if (ext_factor != 0.0f) {
        const float denom = 2.0f * logf(freq_base);
        corr0 = floorf(float(n_rot) *
                       logf(float(n_ctx_orig) / (beta_fast * 2.0f * kPi)) /
                       denom);
        corr1 = ceilf(float(n_rot) *
                      logf(float(n_ctx_orig) / (beta_slow * 2.0f * kPi)) /
                      denom);
        corr0 = fmaxf(0.0f, corr0);
        corr1 = fminf(float(n_rot - 1), corr1);
    }

    const float theta_extrap =
        float(pos0 + t) * powf(freq_base, -float(i) / float(n_rot));
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        const float y = (float(int(i) / 2) - corr0) / fmaxf(0.001f, corr1 - corr0);
        const float ramp_mix =
            (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    const float c = cosf(theta) * mscale;
    float s = sinf(theta) * mscale;
    if (inverse) s = -s;

    float *tail = x + (size_t(t) * n_head + h) * head_dim + n_nope;
    const float x0 = tail[i];
    const float x1 = tail[i + 1];
    tail[i] = x0 * c - x1 * s;
    tail[i + 1] = x0 * s + x1 * c;
}
