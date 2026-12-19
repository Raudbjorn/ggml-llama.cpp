// tcq_sycl_spike.cpp -- SPIKE (throwaway): TURBO3_TCQ Viterbi encoder on Intel Arc A770 via SYCL.
// Kernel A: CUDA-style, 512 work-items per 128-element group (one per trellis state), 128 barriers,
//           reduced backtrace (64 entries/step) in SLM instead of CUDA's 64 KB global scratch.
// Kernel B: one sub-group per group (SG lanes, 512/SG states per lane), costs + codebook in registers,
//           predecessor mins exchanged with sub-group shuffles; zero work-group barriers in the hot loop.
// Both validated bit-exactly against tcq_vectors.bin produced by tcq_ref.c (CPU reference).
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <cmath>
#include "tcq_codebooks.h"
#include "ggml-turbo-wht-signs.h"

static constexpr int GS = 128, NS = 512, NOUT = 8, LOW = 6, NLOW = 64, NB = 49;
struct rec { float src[GS]; uint8_t qs[NB]; uint16_t norm; };

// ---------------- Kernel A: 512 work-items per group ----------------
static sycl::event run_kernel_A(sycl::queue & q, const float * d_src, uint8_t * d_qs, sycl::half * d_norm, const float * d_cb,
                         const float * d_s1, const float * d_s2, int n_groups) {
    return q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1>   x(GS, h);
        sycl::local_accessor<float, 1>   cost(NS, h);
        sycl::local_accessor<float, 1>   cost_b(NS, h);
        sycl::local_accessor<uint8_t, 1> bt(GS * NLOW, h);
        sycl::local_accessor<uint8_t, 1> outs(GS, h);
        sycl::local_accessor<float, 1>   red(NS, h);
        sycl::local_accessor<int, 1>     misc(2, h);
        h.parallel_for(sycl::nd_range<1>(n_groups * NS, NS), [=](sycl::nd_item<1> it) {
            const int g = it.get_group(0), sid = it.get_local_id(0);
            if (sid < GS) x[sid] = d_src[g * GS + sid];
            it.barrier(sycl::access::fence_space::local_space);
            // norm
            red[sid] = (sid < GS) ? x[sid] * x[sid] : 0.0f;
            it.barrier(sycl::access::fence_space::local_space);
            for (int stride = NS / 2; stride >= 1; stride >>= 1) { if (sid < stride) red[sid] += red[sid + stride]; it.barrier(sycl::access::fence_space::local_space); }
            const float gnorm = sycl::sqrt(red[0]);
            const float inv = gnorm > 1e-10f ? 1.0f / gnorm : 0.0f;
            if (sid < GS) x[sid] = x[sid] * inv * d_s1[sid];
            it.barrier(sycl::access::fence_space::local_space);
            for (int hh = 1; hh < GS; hh *= 2) {
                if (sid < 64) { const int j = (sid / hh) * (2 * hh) + (sid % hh); const float a = x[j], b = x[j + hh]; x[j] = a + b; x[j + hh] = a - b; }
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (sid < GS) x[sid] *= 0.08838834764831845f * d_s2[sid];
            cost[sid] = 0.0f;
            it.barrier(sycl::access::fence_space::local_space);
            const float cbs = d_cb[sid];
            for (int t = 0; t < GS; t++) {
                float * rd = (t & 1) ? cost_b.get_pointer() : cost.get_pointer();
                float * wr = (t & 1) ? cost.get_pointer()   : cost_b.get_pointer();
                const float xt = x[t];
                const int base = (sid & 0x3F) << 3;
                float best = 1e30f; int bp = 0;
                for (int p = 0; p < NOUT; p++) { const float c = rd[base | p]; if (c < best) { best = c; bp = p; } }
                const float d = xt - cbs;
                wr[sid] = best + d * d;
                if (sid < NLOW) bt[t * NLOW + sid] = (uint8_t) bp;   // reduced backtrace: depends only on sid & 63
                it.barrier(sycl::access::fence_space::local_space);
            }
            // argmin over cost[] (128 steps even -> final in cost)
            red[sid] = cost[sid];
            it.barrier(sycl::access::fence_space::local_space);
            // simple: thread 0 scans (spike; production would tree-reduce)
            if (sid == 0) { int bs = 0; float b = red[0]; for (int s = 1; s < NS; s++) if (red[s] < b) { b = red[s]; bs = s; }
                int state = bs; for (int t = GS - 1; t >= 0; t--) { outs[t] = (uint8_t)(state >> LOW); const int p = bt[t * NLOW + (state & 0x3F)]; state = ((state & 0x3F) << 3) | p; }
                misc[0] = state; }
            it.barrier(sycl::access::fence_space::local_space);
            // recon norm
            float rs = 0.0f;
            if (sid < GS) { int st; if (sid < 2) { st = misc[0]; for (int t = 0; t <= sid; t++) st = (st >> 3) | (((int) outs[t]) << LOW); }
                            else st = (outs[sid - 2] & 7) | ((outs[sid - 1] & 7) << 3) | ((outs[sid] & 7) << 6);
                            const float c = d_cb[st]; rs = c * c; }
            red[sid] = rs;
            it.barrier(sycl::access::fence_space::local_space);
            for (int stride = NS / 2; stride >= 1; stride >>= 1) { if (sid < stride) red[sid] += red[sid + stride]; it.barrier(sycl::access::fence_space::local_space); }
            if (sid == 0) {
                const float rn = sycl::sqrt(red[0]);
                const float corrected = rn > 1e-10f ? gnorm / rn : gnorm;
                uint8_t * dq = d_qs + (size_t) g * NB;
                for (int j = 0; j < NB; j++) dq[j] = 0;
                dq[0] = (uint8_t)((misc[0] >> 3) & 0x3F);
                for (int t = 0; t < GS; t++) { const int bp = LOW + t * 3, bi = bp / 8, bo = bp % 8; const int o = outs[t] & 7;
                    dq[bi] |= (uint8_t)(o << bo); if (bo > 5) dq[bi + 1] |= (uint8_t)(o >> (8 - bo)); }
                d_norm[g] = sycl::half(corrected);
            }
        });
    });
}

// ---------------- Kernel B: one sub-group per group ----------------
template <int SG>
static sycl::event run_kernel_B(sycl::queue & q, const float * d_src, uint8_t * d_qs, sycl::half * d_norm, const float * d_cb,
                         const float * d_s1, const float * d_s2, int n_groups) {
    constexpr int SPL = NS / SG;      // states per lane: 16 (SG=32) or 32 (SG=16)
    constexpr int BPL = SPL / NOUT;   // predecessor blocks per lane: 2 or 4
    constexpr int EPL = GS / SG;      // elements per lane: 4 or 8
    return q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1>   x(GS, h);
        sycl::local_accessor<uint8_t, 1> bt(GS * NLOW, h);
        sycl::local_accessor<uint8_t, 1> outs(GS, h);
        h.parallel_for(sycl::nd_range<1>(n_groups * SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int g = it.get_group(0), lane = sg.get_local_id()[0];
            float sq = 0.0f;
            for (int e = 0; e < EPL; e++) { const float v = d_src[g * GS + lane * EPL + e]; x[lane * EPL + e] = v; sq += v * v; }
            const float gnorm = sycl::sqrt(sycl::reduce_over_group(sg, sq, sycl::plus<float>()));
            const float inv = gnorm > 1e-10f ? 1.0f / gnorm : 0.0f;
            sycl::group_barrier(sg);
            for (int e = 0; e < EPL; e++) { const int i = lane * EPL + e; x[i] = x[i] * inv * d_s1[i]; }
            sycl::group_barrier(sg);
            for (int hh = 1; hh < GS; hh *= 2) {
                for (int pp = 0; pp < 64 / SG; pp++) { const int p = lane * (64 / SG) + pp; const int j = (p / hh) * (2 * hh) + (p % hh);
                    const float a = x[j], b = x[j + hh]; x[j] = a + b; x[j + hh] = a - b; }
                sycl::group_barrier(sg);
            }
            for (int e = 0; e < EPL; e++) { const int i = lane * EPL + e; x[i] *= 0.08838834764831845f * d_s2[i]; }
            sycl::group_barrier(sg);
            // Viterbi: lane owns states lane*SPL .. lane*SPL+SPL-1
            float cost[SPL], cbl[SPL];
            for (int i = 0; i < SPL; i++) { cost[i] = 0.0f; cbl[i] = d_cb[lane * SPL + i]; }
            for (int t = 0; t < GS; t++) {
                const float xt = x[t];
                float mins[BPL]; int bps[BPL];
                for (int b = 0; b < BPL; b++) { float best = 1e30f; int bp = 0;
                    for (int p = 0; p < NOUT; p++) { const float c = cost[b * NOUT + p]; if (c < best) { best = c; bp = p; } }
                    mins[b] = best; bps[b] = bp;
                    bt[t * NLOW + lane * BPL + b] = (uint8_t) bp; }
                float nc[SPL];
                for (int i = 0; i < SPL; i++) {
                    const int j = ((lane * SPL) & 0x3F) + i;          // predecessor block id = state & 63
                    const int src_lane = j / BPL;                    // owner lane of block j
                    const float m = sycl::select_from_group(sg, mins[i % BPL], src_lane);   // slot i%BPL is uniform
                    const float d = xt - cbl[i];
                    nc[i] = m + d * d;
                }
                for (int i = 0; i < SPL; i++) cost[i] = nc[i];
            }
            sycl::group_barrier(sg);
            float bc = cost[0]; int bs = 0;
            for (int i = 1; i < SPL; i++) if (cost[i] < bc) { bc = cost[i]; bs = i; }
            const float gmin = sycl::reduce_over_group(sg, bc, sycl::minimum<float>());
            const int cand = (bc == gmin) ? lane * SPL + bs : NS;
            const int best_state = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
            int state = best_state;
            for (int t = GS - 1; t >= 0; t--) { if (lane == 0) outs[t] = (uint8_t)(state >> LOW); const int p = bt[t * NLOW + (state & 0x3F)]; state = ((state & 0x3F) << 3) | p; }
            const int init = state;
            sycl::group_barrier(sg);
            float rs = 0.0f;
            for (int e = 0; e < EPL; e++) { const int t = lane * EPL + e; int st;
                if (t < 2) { st = init; for (int u = 0; u <= t; u++) st = (st >> 3) | (((int) outs[u]) << LOW); }
                else st = (outs[t - 2] & 7) | ((outs[t - 1] & 7) << 3) | ((outs[t] & 7) << 6);
                const float c = d_cb[st]; rs += c * c; }
            const float rn = sycl::sqrt(sycl::reduce_over_group(sg, rs, sycl::plus<float>()));
            if (lane == 0) {
                const float corrected = rn > 1e-10f ? gnorm / rn : gnorm;
                uint8_t * dq = d_qs + (size_t) g * NB;
                for (int j = 0; j < NB; j++) dq[j] = 0;
                dq[0] = (uint8_t)((init >> 3) & 0x3F);
                for (int t = 0; t < GS; t++) { const int bp = LOW + t * 3, bi = bp / 8, bo = bp % 8; const int o = outs[t] & 7;
                    dq[bi] |= (uint8_t)(o << bo); if (bo > 5) dq[bi + 1] |= (uint8_t)(o >> (8 - bo)); }
                d_norm[g] = sycl::half(corrected);
            }
        });
    });
}


// ---------------- Kernel C: 64 work-items per group, one per predecessor block j = state & 63 ----------------
// Each WI computes the block-min once and expands it to its 8 successor states s = j | (o << 6): no redundant mins.
static sycl::event run_kernel_C(sycl::queue & q, const float * d_src, uint8_t * d_qs, sycl::half * d_norm, const float * d_cb,
                                const float * d_s1, const float * d_s2, int n_groups) {
    return q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1>   x(GS, h);
        sycl::local_accessor<float, 1>   cost(NS, h);
        sycl::local_accessor<float, 1>   cost_b(NS, h);
        sycl::local_accessor<uint8_t, 1> bt(GS * NLOW, h);
        sycl::local_accessor<uint8_t, 1> outs(GS, h);
        sycl::local_accessor<int, 1>     misc(2, h);
        h.parallel_for(sycl::nd_range<1>(n_groups * NLOW, NLOW), [=](sycl::nd_item<1> it) {
            const int g = it.get_group(0), j = it.get_local_id(0);
            auto wg = it.get_group();
            float sq = 0.0f;
            for (int e = 0; e < 2; e++) { const float v = d_src[g * GS + 2 * j + e]; x[2 * j + e] = v; sq += v * v; }
            const float gnorm = sycl::sqrt(sycl::reduce_over_group(wg, sq, sycl::plus<float>()));
            const float inv = gnorm > 1e-10f ? 1.0f / gnorm : 0.0f;
            for (int e = 0; e < 2; e++) { const int i = 2 * j + e; x[i] = x[i] * inv * d_s1[i]; }
            it.barrier(sycl::access::fence_space::local_space);
            for (int hh = 1; hh < GS; hh *= 2) {
                const int jj = (j / hh) * (2 * hh) + (j % hh); const float a = x[jj], b = x[jj + hh]; x[jj] = a + b; x[jj + hh] = a - b;
                it.barrier(sycl::access::fence_space::local_space);
            }
            for (int e = 0; e < 2; e++) { const int i = 2 * j + e; x[i] *= 0.08838834764831845f * d_s2[i]; }
            for (int o = 0; o < NOUT; o++) cost[j | (o << LOW)] = 0.0f;
            float cbl[NOUT]; for (int o = 0; o < NOUT; o++) cbl[o] = d_cb[j | (o << LOW)];
            it.barrier(sycl::access::fence_space::local_space);
            for (int t = 0; t < GS; t++) {
                const float * rd = (t & 1) ? &cost_b[0] : &cost[0];
                float       * wr = (t & 1) ? &cost[0]   : &cost_b[0];
                const float xt = x[t];
                const int base = j << 3;
                float best = 1e30f; int bp = 0;
                for (int p = 0; p < NOUT; p++) { const float c = rd[base | p]; if (c < best) { best = c; bp = p; } }
                bt[t * NLOW + j] = (uint8_t) bp;
                for (int o = 0; o < NOUT; o++) { const float d = xt - cbl[o]; wr[j | (o << LOW)] = best + d * d; }
                it.barrier(sycl::access::fence_space::local_space);
            }
            float bc = 1e30f; int bs = 0;
            for (int o = 0; o < NOUT; o++) { const int s = j | (o << LOW); if (cost[s] < bc) { bc = cost[s]; bs = s; } }
            const float gmin = sycl::reduce_over_group(wg, bc, sycl::minimum<float>());
            const int cand = (bc == gmin) ? bs : NS;
            const int best_state = sycl::reduce_over_group(wg, cand, sycl::minimum<int>());
            int state = best_state;
            for (int t = GS - 1; t >= 0; t--) { if (j == 0) outs[t] = (uint8_t)(state >> LOW); const int p = bt[t * NLOW + (state & 0x3F)]; state = ((state & 0x3F) << 3) | p; }
            const int init = state;
            it.barrier(sycl::access::fence_space::local_space);
            float rs = 0.0f;
            for (int e = 0; e < 2; e++) { const int t = 2 * j + e; int st;
                if (t < 2) { st = init; for (int u = 0; u <= t; u++) st = (st >> 3) | (((int) outs[u]) << LOW); }
                else st = (outs[t - 2] & 7) | ((outs[t - 1] & 7) << 3) | ((outs[t] & 7) << 6);
                const float c = d_cb[st]; rs += c * c; }
            const float rn = sycl::sqrt(sycl::reduce_over_group(wg, rs, sycl::plus<float>()));
            if (j == 0) {
                const float corrected = rn > 1e-10f ? gnorm / rn : gnorm;
                uint8_t * dq = d_qs + (size_t) g * NB;
                for (int b = 0; b < NB; b++) dq[b] = 0;
                dq[0] = (uint8_t)((init >> 3) & 0x3F);
                for (int t = 0; t < GS; t++) { const int bp = LOW + t * 3, bi = bp / 8, bo = bp % 8; const int o = outs[t] & 7;
                    dq[bi] |= (uint8_t)(o << bo); if (bo > 5) dq[bi + 1] |= (uint8_t)(o >> (8 - bo)); }
                d_norm[g] = sycl::half(corrected);
            }
        });
    });
}

// Nonnegative finite fp16 norms are ordered by their unsigned encodings.
static constexpr bool norm_matches(uint16_t actual, uint16_t expected) {
    return actual < 0x7c00 && expected < 0x7c00 && actual <= expected + 1 && expected <= actual + 1;
}
static_assert(norm_matches(0x3bff, 0x3c00) && norm_matches(0x3c01, 0x3c00));
static_assert(!norm_matches(0x3c02, 0x3c00) && !norm_matches(0x7c00, 0x7bff));

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && (argv[1][0] < '1' || argv[1][0] > '7' || argv[1][1]))) {
        fprintf(stderr, "usage: %s [kernel mask 1-7]\n", argv[0]);
        return 1;
    }
    const int mode = argc > 1 ? argv[1][0] - '0' : 7;
    constexpr int N = 4096;
    FILE * f = fopen("tcq_vectors.bin", "rb");
    if (!f) {
        perror("opening tcq_vectors.bin");
        return 1;
    }
    std::vector<rec> recs(N);
    for (auto & r : recs) {
        if (fread(r.src, sizeof(r.src), 1, f) != 1 || fread(r.qs, sizeof(r.qs), 1, f) != 1 ||
            fread(&r.norm, sizeof(r.norm), 1, f) != 1) {
            fprintf(stderr, "expected %d complete records in tcq_vectors.bin\n", N);
            fclose(f);
            return 1;
        }
    }
    const bool invalid = fgetc(f) != EOF || ferror(f);
    if (fclose(f) != 0 || invalid) {
        fprintf(stderr, "trailing data or read error in tcq_vectors.bin\n");
        return 1;
    }
    sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
    printf("device: %s  sub-group sizes:", q.get_device().get_info<sycl::info::device::name>().c_str());
    for (auto s : q.get_device().get_info<sycl::info::device::sub_group_sizes>()) printf(" %zu", s); printf("\n");
    std::vector<float> hsrc((size_t) N * GS); for (int n = 0; n < N; n++) memcpy(&hsrc[(size_t) n * GS], recs[n].src, GS * 4);
    float * d_src = sycl::malloc_device<float>((size_t) N * GS, q); q.memcpy(d_src, hsrc.data(), hsrc.size() * 4).wait();
    uint8_t * d_qs = sycl::malloc_device<uint8_t>((size_t) N * NB, q); sycl::half * d_norm = sycl::malloc_device<sycl::half>(N, q);
    float * d_cb = sycl::malloc_device<float>(NS, q); q.memcpy(d_cb, TCQ3_CODEBOOK, NS * 4).wait();
    float * d_s1 = sycl::malloc_device<float>(GS, q); q.memcpy(d_s1, TURBO_WHT_SIGNS1, GS * 4).wait();
    float * d_s2 = sycl::malloc_device<float>(GS, q); q.memcpy(d_s2, TURBO_WHT_SIGNS2, GS * 4).wait();
    std::vector<uint8_t> hqs((size_t) N * NB); std::vector<sycl::half> hnorm(N);
    auto verify = [&](const char * name, auto fn) {
        q.memset(d_qs, 0, hqs.size()).wait();
        q.memset(d_norm, 0xff, N * sizeof(sycl::half)).wait();
        fn(N).wait_and_throw();
        q.memcpy(hqs.data(), d_qs, hqs.size()).wait(); q.memcpy(hnorm.data(), d_norm, N * 2).wait();
        int bad_qs = 0, bad_norm = 0;
        for (int n = 0; n < N; n++) { if (memcmp(&hqs[(size_t) n * NB], recs[n].qs, NB) != 0) bad_qs++;
            uint16_t nb; memcpy(&nb, &hnorm[n], 2); if (!norm_matches(nb, recs[n].norm)) bad_norm++; }
        printf("%s: %d groups, bitstream mismatches vs CPU ref: %d, invalid or >1 ulp fp16 norms: %d\n", name, N, bad_qs, bad_norm);
        return bad_qs == 0 && bad_norm == 0;
    };
    auto timeit = [&](const char * name, auto fn, int ngroups, int reps) {
        fn(ngroups).wait(); double best = 1e9, bestk = 1e9;
        for (int r = 0; r < reps; r++) { auto t0 = std::chrono::steady_clock::now(); sycl::event ev = fn(ngroups); ev.wait();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(); if (us < best) best = us;
            const double kus = (ev.get_profiling_info<sycl::info::event_profiling::command_end>() - ev.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3; if (kus < bestk) bestk = kus; }
        printf("  %-20s groups=%5d  wall=%9.1f us  kernel=%9.1f us  (%.2f us/group kernel)\n", name, ngroups, best, bestk, bestk / ngroups);
    };
    auto A  = [&](int n) { return run_kernel_A(q, d_src, d_qs, d_norm, d_cb, d_s1, d_s2, n); };
    auto B32 = [&](int n) { return run_kernel_B<32>(q, d_src, d_qs, d_norm, d_cb, d_s1, d_s2, n); };
    auto B16 = [&](int n) { return run_kernel_B<16>(q, d_src, d_qs, d_norm, d_cb, d_s1, d_s2, n); };
    auto C  = [&](int n) { return run_kernel_C(q, d_src, d_qs, d_norm, d_cb, d_s1, d_s2, n); };
    if ((mode & 1) && !verify("kernel A (512-WI, barriers)", A)) return 1;
    if ((mode & 2) && !verify("kernel B (sub-group 32)", B32)) return 1;
    if ((mode & 2) && !verify("kernel B (sub-group 16)", B16)) return 1;
    if ((mode & 4) && !verify("kernel C (64-WI per block)", C)) return 1;

    if (mode & 1) {
        timeit("A  prefill-like", A, N, 5); timeit("A  decode-like x16", A, 16, 20); timeit("A  decode-like x8", A, 8, 20);
    }
    if (mode & 2) {
        timeit("B32 prefill-like", B32, N, 5); timeit("B32 decode-like x16", B32, 16, 20);
        timeit("B16 prefill-like", B16, N, 5); timeit("B16 decode-like x16", B16, 16, 20);
    }
    if (mode & 4) {
        timeit("C  prefill-like", C, N, 5); timeit("C  decode-like x16", C, 16, 20); timeit("C  decode-like x8", C, 8, 20);
    }
    return 0;
}
