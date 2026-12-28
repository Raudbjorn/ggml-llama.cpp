// Shared TurboQuant and TQ weight quantization centroid/midpoint/sign tables.
// Single source of truth for the C-family backends (CPU, SYCL). Plain C so it
// can be included from both C and C++ translation units.
// Keep in sync with any Vulkan shader copies (different storage qualifiers /
// shader syntax prevent sharing this header directly).
//
// Define GGML_TURBO_CENTROIDS_MACROS_ONLY before including to pull only the
// initializer macros (e.g. when padding a table to SIMD register width).

#ifndef GGML_TURBO_CENTROIDS_H
#define GGML_TURBO_CENTROIDS_H

// ---- 2-bit KV centroids and midpoints: Lloyd-Max for N(0, 1/128) ----
// {+/-0.453, +/-1.51} / sqrt(128)

#define GGML_TURBO_CENTROIDS_2BIT_INIT \
    -0.133462f, -0.039994f, 0.039994f, 0.133462f

#define GGML_TURBO_MID_2BIT_INIT \
    -0.086728f, 0.0f, 0.086728f

// ---- 3-bit KV centroids and midpoints: Lloyd-Max for N(0, 1/128) ----

#define GGML_TURBO_CENTROIDS_3BIT_INIT \
    -0.190207f, -0.118786f, -0.066822f, -0.021663f, \
     0.021663f,  0.066822f,  0.118786f,  0.190207f

#define GGML_TURBO_MID_3BIT_INIT \
    -0.154496f, -0.092804f, -0.044243f, 0.0f, \
     0.044243f,  0.092804f,  0.154496f

// ---- 4-bit KV centroids and midpoints: Lloyd-Max for N(0, 1/128) ----

#define GGML_TURBO_CENTROIDS_4BIT_INIT \
    -0.241529f, -0.182877f, -0.143016f, -0.111036f, \
    -0.083292f, -0.058050f, -0.034299f, -0.011349f, \
     0.011349f,  0.034299f,  0.058050f,  0.083292f, \
     0.111036f,  0.143016f,  0.182877f,  0.241529f

#define GGML_TURBO_MID_4BIT_INIT \
    -0.212203f, -0.162947f, -0.127026f, -0.097164f, \
    -0.070671f, -0.046174f, -0.022824f,  0.000000f, \
     0.022824f,  0.046174f,  0.070671f,  0.097164f, \
     0.127026f,  0.162947f,  0.212203f

// ---- TQ3_1S / TQ4_1S weight centroids: Lloyd-Max for N(0, 1) ----

#define GGML_TQ_CENTROIDS_3BIT_INIT \
    -1.996684f, -1.291398f, -0.740341f, -0.247508f, \
     0.230106f,  0.725222f,  1.277503f,  1.988943f

#define GGML_TQ_CENTROIDS_4BIT_INIT \
    -2.732590f, -2.069017f, -1.618046f, -1.256231f, \
    -0.942340f, -0.656759f, -0.388048f, -0.128395f, \
     0.128395f,  0.388048f,  0.656759f,  0.942340f, \
     1.256231f,  1.618046f,  2.069017f,  2.732590f

// ---- TQ WHT sign pattern (golden ratio hash, 32-element blocks) ----

#define GGML_TQ_SIGNS_INIT \
    +1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, \
    -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, \
    -1.0f, -1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f, \
    -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, -1.0f, -1.0f, +1.0f

#ifndef GGML_TURBO_CENTROIDS_MACROS_ONLY

static const float TURBO_CENTROIDS_2BIT[4]  = { GGML_TURBO_CENTROIDS_2BIT_INIT };
static const float TURBO_MID_2BIT[3]        = { GGML_TURBO_MID_2BIT_INIT };

static const float TURBO_CENTROIDS_3BIT[8]  = { GGML_TURBO_CENTROIDS_3BIT_INIT };
static const float TURBO_MID_3BIT[7]        = { GGML_TURBO_MID_3BIT_INIT };

static const float TURBO_CENTROIDS_4BIT[16] = { GGML_TURBO_CENTROIDS_4BIT_INIT };
static const float TURBO_MID_4BIT[15]       = { GGML_TURBO_MID_4BIT_INIT };

static const float TQ_CENTROIDS_3BIT[8]     = { GGML_TQ_CENTROIDS_3BIT_INIT };
static const float TQ_CENTROIDS_4BIT[16]    = { GGML_TQ_CENTROIDS_4BIT_INIT };
static const float TQ_SIGNS[32]             = { GGML_TQ_SIGNS_INIT };

#endif // GGML_TURBO_CENTROIDS_MACROS_ONLY

#endif // GGML_TURBO_CENTROIDS_H
