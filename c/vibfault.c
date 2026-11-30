/*
 * Integer reference implementation; must match vibfault/fixedpoint.py and
 * vibfault/model.py bit for bit. Shared rules:
 *   rshift_round(x, s) = (x + (1 << (s-1))) >> s   (arithmetic shift)
 *   saturate on every store to a narrower type
 */
#include "vibfault.h"

/* Right shift of a negative signed value is implementation-defined in C99.
 * The Python model uses floor (arithmetic) shifts; refuse to build otherwise. */
typedef char vf_require_arithmetic_shift[((-1) >> 1) == -1 ? 1 : -1];

static int32_t rshift_round32(int32_t x, int s) { return (x + ((int32_t)1 << (s - 1))) >> s; }
static int64_t rshift_round64(int64_t x, int s) { return (x + ((int64_t)1 << (s - 1))) >> s; }

static int16_t sat16(int32_t x) { return (int16_t)(x > 32767 ? 32767 : (x < -32768 ? -32768 : x)); }

static int32_t clamp32(int32_t x, int32_t lo, int32_t hi) { return x < lo ? lo : (x > hi ? hi : x); }

static void fft_q15(int16_t *re, int16_t *im)
{
    unsigned i, j, size, step;

    /* bit-reversal permutation */
    for (i = 0; i < VF_N; i++) {
        unsigned r = 0, v = i, b;
        for (b = 0; b < VF_LOG2N; b++) { r = (r << 1) | (v & 1u); v >>= 1; }
        if (r > i) { int16_t t = re[i]; re[i] = re[r]; re[r] = t; t = im[i]; im[i] = im[r]; im[r] = t; }
    }

    for (size = 2, step = VF_N >> 1; size <= VF_N; size <<= 1, step >>= 1) {
        unsigned half = size >> 1;
        for (i = 0; i < VF_N; i += size) {
            for (j = 0; j < half; j++) {
                unsigned ia = i + j, ib = ia + half;
                int32_t c = vf_cos_q15[j * step], s = vf_sin_q15[j * step];
                int32_t b_r = re[ib], b_i = im[ib], a_r = re[ia], a_i = im[ia];
                /* t = b * (cos - i sin); |products| < 2^30 so the sums fit int32 */
                int32_t tr = rshift_round32(b_r * c + b_i * s, 15);
                int32_t ti = rshift_round32(b_i * c - b_r * s, 15);
                re[ia] = sat16(rshift_round32(a_r + tr, 1));
                im[ia] = sat16(rshift_round32(a_i + ti, 1));
                re[ib] = sat16(rshift_round32(a_r - tr, 1));
                im[ib] = sat16(rshift_round32(a_i - ti, 1));
            }
        }
    }
}

static int16_t log2_q8(uint64_t v)
{
    int e = 0;
    uint64_t t = v;
    uint32_t frac;
    if (v == 0) return 0;
    while (t > 1) { t >>= 1; e++; }
    frac = (uint32_t)(e >= 8 ? (v >> (e - 8)) : (v << (8 - e))) & 0xFFu;
    return (int16_t)((e << 8) + (int)frac);
}

void vf_features(const int16_t samples[VF_N], vf_workspace_t *ws, int16_t features[VF_NF])
{
    unsigned n, k;
    for (n = 0; n < VF_N; n++) {
        ws->re[n] = sat16(rshift_round32((int32_t)samples[n] * vf_hann_q15[n], 15));
        ws->im[n] = 0;
    }
    fft_q15(ws->re, ws->im);
    for (k = 0; k < VF_NF; k++) {
        uint64_t e = 0;
        for (n = (unsigned)vf_band_edges[k]; n < (unsigned)vf_band_edges[k + 1]; n++) {
            int32_t r = ws->re[n], i = ws->im[n];
            e += (uint32_t)(r * r) + (uint32_t)(i * i);   /* each square <= 2^30 */
        }
        features[k] = log2_q8(e);
    }
}

static void dense_relu(const int8_t *in, int n_in, const int8_t *w, const int32_t *b, int n_out,
                       int32_t mult, int shift, int8_t *out)
{
    int o, i;
    for (o = 0; o < n_out; o++) {
        int32_t acc = b[o];
        for (i = 0; i < n_in; i++) acc += (int32_t)w[o * n_in + i] * in[i];
        out[o] = (int8_t)clamp32((int32_t)rshift_round64((int64_t)acc * mult, shift), 0, 127);
    }
}

int vf_classify(const int16_t samples[VF_N], vf_workspace_t *ws, vf_result_t *out)
{
    int8_t h1[VF_H1], h2[VF_H2];
    int k, o, i, best = 0;

    vf_features(samples, ws, out->features);
    for (k = 0; k < VF_NF; k++) {
        int32_t d = (int32_t)out->features[k] - vf_in_off[k];
        out->input_q[k] = (int8_t)clamp32(rshift_round32(d * vf_in_mul[k], VF_IN_SHIFT), -128, 127);
    }
    dense_relu(out->input_q, VF_NF, vf_w0, vf_b0, VF_H1, VF_REQ1_MULT, VF_REQ1_SHIFT, h1);
    dense_relu(h1, VF_H1, vf_w1, vf_b1, VF_H2, VF_REQ2_MULT, VF_REQ2_SHIFT, h2);
    for (o = 0; o < VF_NC; o++) {
        int32_t acc = vf_b2[o];
        for (i = 0; i < VF_H2; i++) acc += (int32_t)vf_w2[o * VF_H2 + i] * h2[i];
        out->logits[o] = acc;
        if (acc > out->logits[best]) best = o;
    }
    out->cls = best;
    return best;
}
