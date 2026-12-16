// tcq_ref.c -- SPIKE (throwaway): CPU reference for TURBO3_TCQ / TURBO2_TCQ encode + decode.
// Mirrors ggml/src/ggml-cuda/turbo-tcq.cuh (Madreag/turbo3-cuda, origin spiritbuun) semantics:
//   norm -> normalize -> FWHT(signs1, butterfly, 1/sqrt(128)*signs2) -> Viterbi over bitshift trellis
//   -> backtrack -> recon-norm correction * alpha -> bitpack (LOW-bit prefix + 128 k-bit symbols).
// Decode: state_t = L-bit window at bit offset k*t; value = cb[state_t] * norm (rotated domain).
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "tcq_codebooks.h"
#include "ggml-turbo-wht-signs.h"

#define GS 128

typedef struct { int k, L; const float * cb; int nbytes; const char * name; } tcq_cfg;
static const tcq_cfg CFG3 = {3, 9, TCQ3_CODEBOOK, 49, "turbo3_tcq"};
static const tcq_cfg CFG2 = {2, 8, TCQ2_CODEBOOK, 33, "turbo2_tcq"};

// ---- fp16 (RNE) ----
static uint16_t fp32_to_fp16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0));
    if (exp >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return (uint16_t)(sign | h);
}
static float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1F, mant = h & 0x3FFu, x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else { exp = 127 - 15 + 1; while (!(mant & 0x400u)) { mant <<= 1; exp--; } mant &= 0x3FFu; x = sign | (exp << 23) | (mant << 13); }
    } else if (exp == 0x1F) x = sign | 0x7F800000u | (mant << 13);
    else x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float f; memcpy(&f, &x, 4); return f;
}

// ---- FWHT (same op order as ggml-turbo-quant.c turbo_cpu_fwht / CUDA k_set_rows_turbo3_tcq) ----
static void fwht128(float * x) {
    for (int i = 0; i < GS; i++) x[i] *= TURBO_WHT_SIGNS1[i];
    for (int h = 1; h < GS; h *= 2)
        for (int i = 0; i < GS; i += 2*h)
            for (int j = i; j < i + h; j++) { const float a = x[j], b = x[j+h]; x[j] = a + b; x[j+h] = a - b; }
    const float inv_sqrt = 0.08838834764831845f;
    for (int i = 0; i < GS; i++) x[i] *= inv_sqrt * TURBO_WHT_SIGNS2[i];
}
static void ifwht128(float * x) {
    for (int i = 0; i < GS; i++) x[i] *= TURBO_WHT_SIGNS2[i];
    for (int h = 1; h < GS; h *= 2)
        for (int i = 0; i < GS; i += 2*h)
            for (int j = i; j < i + h; j++) { const float a = x[j], b = x[j+h]; x[j] = a + b; x[j+h] = a - b; }
    const float inv_sqrt = 0.08838834764831845f;
    for (int i = 0; i < GS; i++) x[i] *= inv_sqrt * TURBO_WHT_SIGNS1[i];
}

// ---- Viterbi. mode 0: full backtrace (NS bytes/step, as CUDA). mode 1: reduced (NLOW bytes/step). ----
// Returns the initial state; fills out[t] = k-bit symbol emitted at step t. Tie-break: lowest index.
static int tcq_viterbi(const tcq_cfg * c, const float * x, uint8_t * out, int mode, float * path_cost) {
    const int NS = 1 << c->L, NOUT = 1 << c->k, LOW = c->L - c->k, LOWMASK = (1 << LOW) - 1, NLOW = LOWMASK + 1;
    float * cost  = (float *) malloc(NS * sizeof(float));
    float * cost2 = (float *) malloc(NS * sizeof(float));
    const size_t bt_stride = (mode == 0) ? (size_t) NS : (size_t) NLOW;
    uint8_t * bt = (uint8_t *) malloc((size_t) GS * bt_stride);
    for (int s = 0; s < NS; s++) cost[s] = 0.0f;
    for (int t = 0; t < GS; t++) {
        const float xt = x[t];
        if (mode == 0) {
            for (int s = 0; s < NS; s++) {
                const int base = (s & LOWMASK) << c->k;
                float best = 1e30f; int bp = 0;
                for (int p = 0; p < NOUT; p++) { const float v = cost[base | p]; if (v < best) { best = v; bp = p; } }
                const float d = xt - c->cb[s];
                cost2[s] = best + d * d;
                bt[(size_t) t * bt_stride + s] = (uint8_t) bp;
            }
        } else {
            float mins[256];
            for (int j = 0; j < NLOW; j++) {
                const int base = j << c->k;
                float best = 1e30f; int bp = 0;
                for (int p = 0; p < NOUT; p++) { const float v = cost[base | p]; if (v < best) { best = v; bp = p; } }
                mins[j] = best;
                bt[(size_t) t * bt_stride + j] = (uint8_t) bp;
            }
            for (int s = 0; s < NS; s++) { const float d = xt - c->cb[s]; cost2[s] = mins[s & LOWMASK] + d * d; }
        }
        float * tmp = cost; cost = cost2; cost2 = tmp;
    }
    int best_s = 0; float best = cost[0];
    for (int s = 1; s < NS; s++) if (cost[s] < best) { best = cost[s]; best_s = s; }
    if (path_cost) *path_cost = best;
    int state = best_s;
    for (int t = GS - 1; t >= 0; t--) {
        out[t] = (uint8_t) (state >> LOW);
        const int p = (mode == 0) ? bt[(size_t) t * bt_stride + state] : bt[(size_t) t * bt_stride + (state & LOWMASK)];
        state = ((state & LOWMASK) << c->k) | p;
    }
    free(cost); free(cost2); free(bt);
    return state;
}

static void tcq_pack(const tcq_cfg * c, int init_state, const uint8_t * out, uint8_t * qs) {
    const int LOW = c->L - c->k;
    memset(qs, 0, (size_t) c->nbytes);
    qs[0] = (uint8_t) ((init_state >> c->k) & ((1 << LOW) - 1));
    for (int t = 0; t < GS; t++) {
        const int bit_pos = LOW + t * c->k, byte_idx = bit_pos / 8, bit_off = bit_pos % 8;
        const int o = out[t] & ((1 << c->k) - 1);
        qs[byte_idx] |= (uint8_t) (o << bit_off);
        if (bit_off + c->k > 8) qs[byte_idx + 1] |= (uint8_t) (o >> (8 - bit_off));
    }
}
static inline int tcq_state_at(const tcq_cfg * c, const uint8_t * qs, int t) {
    const int bit_pos = t * c->k, byte_idx = bit_pos / 8, bit_off = bit_pos % 8;
    const uint16_t raw = (uint16_t) qs[byte_idx] | ((uint16_t) qs[byte_idx + 1] << 8);
    return (raw >> bit_off) & ((1 << c->L) - 1);
}

// Full group encode (mirrors k_set_rows_turbo{3,2}_tcq). alpha baked into norm.
static void tcq_encode_group(const tcq_cfg * c, const float * src, float alpha, int mode, uint8_t * qs, uint16_t * norm16) {
    float x[GS]; float ns = 0.0f;
    for (int i = 0; i < GS; i++) { x[i] = src[i]; ns += x[i] * x[i]; }
    const float gnorm = sqrtf(ns), inv = gnorm > 1e-10f ? 1.0f / gnorm : 0.0f;
    for (int i = 0; i < GS; i++) x[i] *= inv;
    fwht128(x);
    uint8_t out[GS];
    const int init = tcq_viterbi(c, x, out, mode, NULL);
    const int LOW = c->L - c->k; int st = init; float rs = 0.0f;
    for (int t = 0; t < GS; t++) { st = (st >> c->k) | (out[t] << LOW); const float v = c->cb[st]; rs += v * v; }
    const float rn = sqrtf(rs);
    float corrected = rn > 1e-10f ? gnorm / rn : gnorm;
    corrected *= alpha;
    tcq_pack(c, init, out, qs);
    *norm16 = fp32_to_fp16(corrected);
}
static void tcq_decode_group(const tcq_cfg * c, const uint8_t * qs, uint16_t norm16, float * y) {
    const float norm = fp16_to_fp32(norm16);
    for (int t = 0; t < GS; t++) y[t] = c->cb[tcq_state_at(c, qs, t)] * norm;
}

// ---- scalar baselines (fork's Lloyd-Max centroids for N(0,1/128)) with recon-norm correction ----
static const float C3[8] = {-0.190207f,-0.118786f,-0.066822f,-0.021663f,0.021663f,0.066822f,0.118786f,0.190207f};
static const float C2[4] = {-0.133462f,-0.039994f,0.039994f,0.133462f};
static int nearest(const float * cb, int n, float v) { int b = 0; float bd = 1e30f; for (int i = 0; i < n; i++) { const float d = (v - cb[i]) * (v - cb[i]); if (d < bd) { bd = d; b = i; } } return b; }
static void scalar_roundtrip(const float * cb, int n, const float * src, float * y) {
    float x[GS]; float ns = 0.0f;
    for (int i = 0; i < GS; i++) { x[i] = src[i]; ns += x[i] * x[i]; }
    const float gnorm = sqrtf(ns), inv = gnorm > 1e-10f ? 1.0f / gnorm : 0.0f;
    for (int i = 0; i < GS; i++) x[i] *= inv;
    fwht128(x);
    float rs = 0.0f; int idx[GS];
    for (int i = 0; i < GS; i++) { idx[i] = nearest(cb, n, x[i]); rs += cb[idx[i]] * cb[idx[i]]; }
    const float corrected = fp16_to_fp32(fp32_to_fp16(gnorm / sqrtf(rs)));
    for (int i = 0; i < GS; i++) y[i] = cb[idx[i]] * corrected;
}

static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static double urand(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return (double)(rng_s >> 11) * (1.0 / 9007199254740992.0); }
static float nrand(void) { double u1 = urand(), u2 = urand(); if (u1 < 1e-300) u1 = 1e-300; return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2)); }

static double rel_mse_after_inverse(const float * src, const float * y_rot) {
    float y[GS]; memcpy(y, y_rot, sizeof(y)); ifwht128(y);
    double num = 0, den = 0; for (int i = 0; i < GS; i++) { const double d = y[i] - src[i]; num += d * d; den += (double) src[i] * src[i]; }
    return num / den;
}

int main(int argc, char ** argv) {
    char * end = NULL;
    errno = 0;
    const long count = argc > 1 ? strtol(argv[1], &end, 10) : 2000;
    if (argc > 2 || errno || count <= 0 || count > INT_MAX || (end && *end)) {
        fprintf(stderr, "usage: %s [positive group count]\n", argv[0]);
        return 1;
    }
    const int N = (int) count;
    const tcq_cfg * cfgs[2] = {&CFG3, &CFG2};
    for (int ci = 0; ci < 2; ci++) {
        const tcq_cfg * c = cfgs[ci];
        int mismatches = 0, state_mismatch = 0; double mse_tcq = 0, mse_scalar = 0;
        for (int n = 0; n < N; n++) {
            float src[GS]; for (int i = 0; i < GS; i++) src[i] = nrand() * (0.5f + (float) urand());
            uint8_t q0[64], q1[64]; uint16_t n0, n1;
            tcq_encode_group(c, src, 1.0f, 0, q0, &n0);
            tcq_encode_group(c, src, 1.0f, 1, q1, &n1);
            if (memcmp(q0, q1, (size_t) c->nbytes) != 0 || n0 != n1) mismatches++;
            // decoded state sequence must equal the Viterbi state sequence
            { float x[GS]; float ns = 0; for (int i = 0; i < GS; i++) { x[i] = src[i]; ns += x[i]*x[i]; } const float inv = 1.0f / sqrtf(ns); for (int i = 0; i < GS; i++) x[i] *= inv; fwht128(x);
              uint8_t out[GS]; int st = tcq_viterbi(c, x, out, 1, NULL); const int LOW = c->L - c->k;
              for (int t = 0; t < GS; t++) { st = (st >> c->k) | (out[t] << LOW); if (tcq_state_at(c, q1, t) != st) { state_mismatch++; break; } } }
            float y[GS]; tcq_decode_group(c, q1, n1, y); mse_tcq += rel_mse_after_inverse(src, y);
            float ys[GS]; if (c->k == 3) scalar_roundtrip(C3, 8, src, ys); else scalar_roundtrip(C2, 4, src, ys); mse_scalar += rel_mse_after_inverse(src, ys);
        }
        printf("%s: N=%d  full-vs-reduced-backtrace bitstream mismatches=%d  decode/viterbi state mismatches=%d\n", c->name, N, mismatches, state_mismatch);
        if (mismatches || state_mismatch) return 1;
        printf("%s: rel-MSE  tcq=%.5f  scalar-LM=%.5f  ratio=%.3f (%.2f dB)\n", c->name, mse_tcq / N, mse_scalar / N, (mse_tcq / N) / (mse_scalar / N), 10.0 * log10((mse_scalar / N) / (mse_tcq / N)));
        // throughput (reduced mode)
        float src[GS]; for (int i = 0; i < GS; i++) src[i] = nrand();
        uint8_t q[64]; uint16_t nn; const int R = 4000; const clock_t t0 = clock();
        for (int r = 0; r < R; r++) { src[r % GS] += 1e-3f; tcq_encode_group(c, src, 1.0f, 1, q, &nn); }
        const double sec = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("%s: CPU encode (1 core, -O2): %.1f us/group, %.0f groups/s\n", c->name, 1e6 * sec / R, R / sec);
    }
    // dump test vectors for the GPU spike: 4096 groups of raw input + turbo3_tcq qs/norm
    const int NV = 4096;
    FILE * f = fopen("tcq_vectors.bin", "wb");
    if (!f) {
        perror("opening tcq_vectors.bin");
        return 1;
    }
    int n;
    for (n = 0; n < NV; n++) {
        float src[GS];
        for (int i = 0; i < GS; i++) src[i] = nrand() * (0.5f + (float) urand());
        uint8_t q[49];
        uint16_t nn;
        tcq_encode_group(&CFG3, src, 1.0f, 1, q, &nn);
        if (fwrite(src, sizeof(src), 1, f) != 1 || fwrite(q, sizeof(q), 1, f) != 1 ||
            fwrite(&nn, sizeof(nn), 1, f) != 1) break;
    }
    const int failed = ferror(f) || n != NV;
    if (fclose(f) != 0 || failed) {
        fprintf(stderr, "failed to write tcq_vectors.bin (%d/%d groups buffered)\n", n, NV);
        return 1;
    }
    printf("wrote tcq_vectors.bin (%d groups: 512B src + 49B qs + 2B norm each)\n", NV);
    return 0;
}
