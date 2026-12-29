// SPDX-License-Identifier: MIT
//
// InnerQ host state machine and K^2 profile C API.
//
// Host reference implementation: ggml/src/ggml-innerq.c (always compiled into
// ggml-base so callers such as src/llama-context.cpp link without SYCL).
// Optional SYCL device kernel:   ggml/src/ggml-sycl/innerq.cpp.
//
// Policy contract summary:
//   - Off by default; LLAMA_ENABLE_INNERQ=1 toggles OPTIN for eligible
//     head_dim=128 turbo KV quant slots with a non-zero model_fp.
//   - On DISABLED or failure, callers fall back to static turbo (never f16).
//   - k_squared_scale() returns the per-(head_dim, quant) fallback constant
//     applied to V dequant output only (K is unchanged).
//   - compute_k_squared_profile[_sycl]() computes per-position K^2 scales
//     from a token activation probe.

#ifndef GGML_INNERQ_H
#define GGML_INNERQ_H

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Mirrors the P3.2 policy contract's "turbo-only" scope.
// q8_0 (a non-turbo quant) is NOT in this enum; the decide()
// function rejects non-turbo inputs and returns DISABLED.
typedef enum {
    GGML_INNERQ_QUANT_TURBO2_0 = 0,
    GGML_INNERQ_QUANT_TURBO3_0 = 1,
    GGML_INNERQ_QUANT_TURBO4_0 = 2,
} ggml_innerq_quant;

// Mirrors RALPH_TASKS.md section P3.2 sub-bullet 5 (default state).
// P3.2.2 implements only DISABLED + OPTIN. FROZEN requires a
// persistent freeze cache and lands in P3.2.3.
typedef enum {
    GGML_INNERQ_POLICY_DISABLED = 0,  // caller MUST fall back to static turbo
    GGML_INNERQ_POLICY_OPTIN   = 1,  // InnerQ path active; calibration sample
    GGML_INNERQ_POLICY_FROZEN  = 2,  // P3.2.3 only
} ggml_innerq_policy;

// P3.2.3.3: failure classification for the host-side recovery policy.
// "Init-only anomalies" are narrowly the degenerate-statistics failures
// that happen before the request has entered steady-state decode.
typedef enum {
    GGML_INNERQ_ABORT_NONE        = 0,
    GGML_INNERQ_ABORT_INIT_STATS  = 1,
    GGML_INNERQ_ABORT_NAN         = 2,
    GGML_INNERQ_ABORT_DEVICE_LOST = 3,
    GGML_INNERQ_ABORT_PPL_DRIFT   = 4,
} ggml_innerq_abort;

// Recovery outcome for the CURRENT request.
// STATIC_FALLBACK = serve via the static turbo baseline now.
// STATIC_FALLBACK_FREEZE = same current-request behavior, but freeze the
// last-known-good scales for recovered runs instead of re-probing blindly.
// RETRY_INIT = exactly one init-only retry is allowed.
typedef enum {
    GGML_INNERQ_RECOVERY_STATIC_FALLBACK        = 0,
    GGML_INNERQ_RECOVERY_RETRY_INIT             = 1,
    GGML_INNERQ_RECOVERY_STATIC_FALLBACK_FREEZE = 2,
} ggml_innerq_recovery;


// Calibration slot key. Equal keys MUST serialize (concurrent calibration
// of the same slot would race). P3.2.3 adds the host-side lock.
typedef struct {
    uint32_t model_fp;     // fingerprint of the GGUF header; hash for now
    int32_t  head_dim;     // always 128 for the P3.2 fleet (turbo invariant)
    int32_t  kv_quant;     // ggml_type, e.g. GGML_TYPE_TURBO3_0
    int32_t  innerq_quant; // ggml_innerq_quant
} ggml_innerq_state_key;

// Per the P3.2 policy contract, the ONLY spec for what decide() returns
// is the off-by-default rule. P3.2.2 implements that. The function is
// pure (no side effects) so it's safe to call from any context.
GGML_API ggml_innerq_policy ggml_innerq_state_decide(const ggml_innerq_state_key * key);

// Per-(head_dim, quant) K^2 scale factor. P3.2.2 returns a constant
// (no real per-tensor K^2 accumulation). The P3.2.3 implementation
// replaces this with a real device-side computation.
//
// Caller contract: multiply this by the dequantized V tensor only.
// K is unchanged (GQA 8:1 auto-asymmetric policy: K already q8_0).
//
// If key is null OR head_dim != 128 OR kv_quant is not in the turbo
// set, the function returns 1.0f (no K^2 adjustment). This is the
// conservative safe default: it does no harm, but it also doesn't
// correct for K^2 distortion. Real K^2 computation is the device
// kernel in P3.2.3.
GGML_API float ggml_innerq_state_k_squared_scale(const ggml_innerq_state_key * key);

// P3.2.3.3: host-side recovery policy.
//
// Inputs:
//   key           -- request slot key; non-eligible/null keys always fall back
//   reason        -- failure classification
//   retry_count   -- number of init-only retries already consumed
//   has_last_good -- whether a last-known-good frozen state exists
//
// Policy:
//   - INIT_STATS gets exactly one retry (retry_count == 0).
//   - NAN / DEVICE_LOST / PPL_DRIFT NEVER retry.
//   - Hard failures and exhausted init retries fall back to static turbo
//     for the current request.
//   - If has_last_good, hard failures freeze that state for recovered runs.
GGML_API ggml_innerq_recovery ggml_innerq_state_recover(
    const ggml_innerq_state_key * key,
    ggml_innerq_abort reason,
    int retry_count,
    int has_last_good);

// Per-position K^2 profile computation across a probe of token activations.
//
// Inputs:
//   probe      -- (n_probe * head_dim) row-major floats: probe[i * head_dim + d]
//                 is token i, head_dim position d. Caller owns the buffer.
//   n_probe    -- number of probe tokens; must be >= 1.
//   head_dim   -- supported values are 16, 32, 64, and 128.
//   out_scales -- caller-provided array of `head_dim` floats.
//
// Guard / fallback contract (shared by C reference and SYCL wrapper):
//   1. If out_scales is null or head_dim <= 0 or head_dim > 128, return
//      immediately without writing to out_scales.
//   2. Otherwise initialize out_scales[0..head_dim-1] = 1.0f before any
//      early return (in-range unsupported head_dim, null probe, n_probe < 1).
//   3. For valid inputs, out_scales[d] = 1 / sqrt(1 + sum_i probe[i*D+d]^2 / N).
//
// Pure function: no side effects or allocations.
GGML_API void ggml_innerq_compute_k_squared_profile(
    const float * probe, int n_probe, int head_dim, float * out_scales);

// SYCL device kernel for per-position K^2 profile computation. Same guard
// contract as the C reference; returns true only when the SYCL device kernel
// executed and host readback completed cleanly. Returns false on invalid or
// unsupported inputs, on missing SYCL device (logs a warning and falls back to
// the C reference), or on SYCL execution/readback failure (logs an error and
// refuses CPU fallback).
GGML_BACKEND_API bool ggml_innerq_compute_k_squared_profile_sycl(
    const float * probe, int n_probe, int head_dim, float * out_scales);

#ifdef __cplusplus
}
#endif

#endif // GGML_INNERQ_H
