#pragma once

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"
#include "llama-turbo-innerq-runtime.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

// Auto-asymmetric turbo-K upgrade decision (see llama-kv-cache.cpp for the
// full rationale: high-GQA-ratio models amplify turbo K's quantization
// error, so symmetric turbo K+V gets K upgraded to q8_0). Exposed so callers
// that must validate or size against the type a layer will actually get -
// llama-context.cpp's flash-attn/block-size validation in
// llama_init_from_model(), for one - can resolve the same effective K type
// the llama_kv_cache constructor will use, instead of the raw requested
// type; the two must never diverge or the caller ends up validating (or
// sizing) for a type the cache doesn't use.
// Return type_k unchanged for non-turbo K, MLA, or DeepSeek4/4.1. Otherwise return
// Q8_0 for symmetric K/V on Qwen-family models or a max KV-bearing-layer GQA
// ratio >= 6, unless TURBO_AUTO_ASYMMETRIC starts with '0'. Layer-adaptive
// overrides are applied separately.
ggml_type llama_kv_cache_resolve_stream_type_k(
        const llama_model & model, const llama_hparams & hparams,
        ggml_type type_k, ggml_type type_v);

// MoE 4-bit V floor (B4): Mixture-of-Experts models (n_expert > 0) degrade
// severely under 2-bit/3-bit turbo V caches. Return type_v unchanged for MLA,
// DeepSeek4/4.1, non-MoE, non-turbo2/3 V, or when TURBO_MOE_V_FLOOR starts with '0'.
// Otherwise upgrade TURBO2_0/TURBO3_0 V to TURBO4_0.
// Ordering invariant: call llama_kv_cache_resolve_stream_type_k() with the
// requested type_v first, then resolve V, then compute layer-adaptive mode.
ggml_type llama_kv_cache_resolve_stream_type_v(
        const llama_model & model, const llama_hparams & hparams,
        ggml_type type_v);

// Pure helper for B4 MoE 4-bit V floor (env_val is raw TURBO_MOE_V_FLOOR or nullptr).
ggml_type llama_kv_cache_apply_moe_v_floor(
        uint32_t n_expert, ggml_type type_v, const char * env_val);

// Scans all KV-bearing layers (skipping recurrent/non-KV layers on hybrid SSM/GDN
// models) and returns the maximum n_head(il) / n_head_kv(il) ratio (>= 1).
uint32_t llama_kv_cache_max_gqa_ratio(const llama_hparams & hparams);

// Returns true when model layer il in [0, hparams.n_layer()) owns an attention
// KV cache. Excludes aliases, zero-KV-head layers, Nemotron-H FFN-only blocks
// and recurrent layers unless a parallel hybrid also runs attention there.
bool llama_kv_cache_layer_owns_kv(llm_arch arch, const llama_hparams & hparams, uint32_t il);

// Counts KV-bearing model layers in [0, hparams.n_layer()) using
// llama_kv_cache_layer_owns_kv(). Equals hparams.n_layer() on dense models.
uint32_t llama_kv_cache_kv_layer_count(llm_arch arch, const llama_hparams & hparams);

// Zero-based ordinal of layer il among KV-bearing model layers in
// [0, hparams.n_layer()), or UINT32_MAX when llama_kv_cache_layer_owns_kv()
// is false. Equals il on dense models.
uint32_t llama_kv_cache_kv_layer_ordinal(llm_arch arch, const llama_hparams & hparams, uint32_t il);

// Layer-adaptive per-layer KV precision override (TURBO_LAYER_ADAPTIVE env
// var - see llama-kv-cache.cpp for the mode legend). Exposed, like the
// resolver above, so a caller can predict whether a model will actually get
// non-uniform per-layer KV types before the llama_kv_cache constructor runs.
// Accept exact env values "1", "2", "5", "6", or "7"; other set values return 0
// (uniform). With the env unset, return 7 for turbo2 V with at least 8 layers,
// otherwise 0. Explicit modes are returned even for fewer than 8 layers.
int llama_kv_cache_turbo_layer_adaptive_mode(ggml_type type_v, uint32_t n_layer);

// Return K's type for zero-based layer il, using type_k after auto-asymmetric resolution.
// With turbo K and at least 8 layers, mode 1 uses Q8_0 for the first/last 4 layers
// and mode 2 for the last 8. Otherwise return type_k. type_v is unused.
ggml_type llama_kv_cache_turbo_layer_adaptive_type_k(
        int mode, ggml_type type_k, ggml_type type_v, uint32_t il, uint32_t n_layer);
// Return V's type for zero-based layer il; type_k is the resolved K type before
// per-layer overrides. Fewer than 8 layers keep type_v. Modes 1/2 use Q8_0 at the same
// boundaries as K when type_k is turbo. For turbo V, modes 5/6 use turbo4 at the
// first/last 2 or last 8 layers, respectively, and turbo2 elsewhere; mode 7 uses
// Q8_0 at the first/last 2 and turbo2 elsewhere. Otherwise return type_v.
ggml_type llama_kv_cache_turbo_layer_adaptive_type_v(
        int mode, ggml_type type_k, ggml_type type_v, uint32_t il, uint32_t n_layer);

//
// llama_kv_cache
//

// Selects the TURBO_LAYER_ADAPTIVE layer-precision mode for one KV cache
// construction. env_val is the raw TURBO_LAYER_ADAPTIVE value (nullptr when
// unset). Pure and process-state-free: a second cache in the same process
// must select from its own inputs, never inherit the first construction's.
int llama_kv_cache_adaptive_mode(const char * env_val, ggml_type type_v, uint32_t n_layer);

// Shared policy matrix for the non-uniform layer-adaptive modes.
bool llama_kv_cache_adaptive_mode_is_supported(int mode);
bool llama_kv_cache_adaptive_mode_changes_k(int mode);
bool llama_kv_cache_adaptive_mode_changes_v(int mode);
// True when the mode changes at least one layer for these resolved types: modes that
// change K need turbo K, V-only modes need turbo V, and all need at least 8 KV layers.
bool llama_kv_cache_adaptive_mode_engages(int mode, ggml_type type_k, ggml_type type_v, uint32_t n_layer);

// Decides whether to auto-upgrade turbo K to q8_0 to prevent quality
// degradation, given the two independent triggers (GQA ratio, Qwen-family
// architecture), the opt-out, and the symmetric-KV precondition. See the
// call site in the constructor for the measurements backing each trigger,
// and llm_arch_is_qwen() (llama-arch.h) for the family test.
bool llama_kv_cache_auto_asymmetric_turbo_k(
    bool disabled, uint32_t gqa_ratio, bool is_qwen_family, ggml_type type_k, ggml_type type_v);

// TurboQuant groups are 128-element WHT blocks; round a head dimension up to the next multiple of 128.
inline uint32_t llama_kv_cache_turbo_pad_head_dim(uint32_t head_dim) {
    return ((head_dim + 127u) / 128u) * 128u;
}

// True for TurboQuant KV types implemented on CPU only (cannot be written via GPU SET_ROWS).
inline bool llama_kv_cache_is_cpu_only_turbo(ggml_type type) {
    return type == GGML_TYPE_TURBO5_0 || type == GGML_TYPE_TURBO6_0;
}

// Per-head K/V widths a cache layer stores. A turbo side pads to the next multiple of 128
// (full WHT groups). On a GPU device a non-MLA layer with equal head dims and a GPU-supported
// turbo side pads both sides, so flash attention sees matching 128-aligned dims; on the CPU
// (or with CPU-only turbo5/turbo6) the plain side keeps its width, since CPU flash attention
// accepts DK != DV. MLA has no V.
struct llama_kv_cache_head_dims {
    uint32_t k;
    uint32_t v;
};
llama_kv_cache_head_dims llama_kv_cache_turbo_head_dims(
        ggml_type type_k, ggml_type type_v, uint32_t head_k, uint32_t head_v, bool is_mla, bool dev_is_gpu);

// Effective row width for a cache layer after optional per-head padding.
// Preserves n_embd_gqa verbatim when head_cache == head_orig (including transposed variable-V
// caches where n_embd_v_gqa_max() may not be divisible by this layer's head_v).
uint32_t llama_kv_cache_gqa_width_eff(uint32_t n_embd_gqa, uint32_t head_orig, uint32_t head_cache);

// Converts complete 4-block q8_0 groups between canonical block_q8_0 bytes
// and the fork-local quants-first KV layout used only in SYCL device memory.
void llama_kv_cache_q8_repack_groups(uint8_t * data, size_t size, bool to_quants_first);

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false,
        // keep the K/V of the filtered layers (all if filter_mmap is null) in a file in this dir, mapped to host memory
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~llama_kv_cache() = default;

    // the K/V of layer il are in the file-backed host buffer
    bool layer_in_file(int32_t il) const { return kv_file_layers.count(il) > 0; }

    // t (or the tensor it views) is in a --kv-offload-dir file, also in a no-alloc load
    static bool tensor_in_file(const ggml_tensor * t);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;
    // Preserves InnerQ calibration across chunk boundaries; see do_clear.
    void clear_data_only() override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;
    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;
    ggml_tensor * get_v_storage(int32_t il) const;
    bool get_v_transposed() const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // TurboQuant: get rotation matrices (stored as row-major C arrays)
    // turbo_rotation = R (forward rotation, for Q pre-rotate-queries)
    // turbo_rotation_inv = R^T = R^{-1} (inverse rotation, for V output un-rotation)
    ggml_tensor * get_turbo_rotation() const { return turbo_rotation; }
    ggml_tensor * get_turbo_rotation_inv() const { return turbo_rotation_inv; }

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization.
    // Raw accessor returns the owned tensor; the graph accessor is opt-in.
    ggml_tensor * get_turbo_innerq_scale_inv_raw() const { return turbo_innerq_scale_inv; }
    ggml_tensor * get_turbo_innerq_scale_inv() const;

    // Publish/consume mutable InnerQ runtime state for this cache.
    void turbo_innerq_publish_scale_inv(const float * scale_inv, size_t n, bool finalized);
    void turbo_innerq_publish_abort(int abort_reason, int retry_count, bool freeze_last_good);
    bool turbo_innerq_consume_runtime(llama_turbo_innerq_runtime_snapshot & out);
    // P3.2.2a2a3b discriminator: non-mutating snapshot read for
    // the consumer-side gate at apply(). Mirrors
    // llama_turbo_innerq_runtime_state::peek() without clearing
    // state.dirty; use this for diagnostics, not for the real
    // consume path.
    llama_turbo_innerq_runtime_snapshot turbo_innerq_peek_runtime() const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
    // data: zero ctxs_bufs; reset_innerq: drop in-flight InnerQ calibration.
    // reset_innerq=false keeps the published scale alive across chunk clears.
    void do_clear(bool data, bool reset_innerq);
    void restore_turbo_tensors(bool restore_rotation);
    const ggml_tensor * first_turbo_k() const;

    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;

        // per-head width in the cache (llama_kv_cache_turbo_head_dims); get_k/get_v/cpy_k/cpy_v
        // read it instead of re-deriving the padding rule
        uint32_t head_k_cache = 0;
        uint32_t head_v_cache = 0;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // K/V of the sparse attention layers in a file mapped to host memory (--kv-offload-dir)
    struct kv_file_map {
        void * addr = nullptr;
        size_t size = 0;
        int    fd   = -1;
        ~kv_file_map();
    };
    std::unique_ptr<kv_file_map> kv_file;
    std::set<int32_t>            kv_file_layers;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // TurboQuant rotation matrices (128x128, row-major stored)
    ggml_tensor * turbo_rotation = nullptr;      // R (forward rotation)
    ggml_tensor * turbo_rotation_inv = nullptr;   // R^T = R^{-1} (inverse rotation)

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization (128 floats)
    ggml_tensor * turbo_innerq_scale_inv = nullptr;

    llama_turbo_innerq_runtime_state turbo_innerq_runtime;

    // Per-context InnerQ opt-in flag. Set once at construction from the
    // canonical LLAMA_ENABLE_INNERQ env gate (llama_turbo_innerq_env_enabled,
    // matching ggml_innerq_state_decide's env-var half).
    // When false, get_turbo_innerq_scale_inv() returns nullptr so the
    // graph-build src[1] matches the off-by-default pre-P3.2.4a baseline.
    bool innerq_active = false;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // TurboQuant rotation accessors
    ggml_tensor * get_turbo_rotation() const;
    ggml_tensor * get_turbo_rotation_inv() const;

    // Override virtual methods from llama_memory_context_i
    ggml_tensor * get_turbo_rot_forward() const override;
    ggml_tensor * get_turbo_rot_inverse() const override;

    // TurboQuant InnerQ: per-channel scale_inv for Q/V equalization
    ggml_tensor * get_turbo_innerq_scale_inv() const override;

    void turbo_innerq_publish_scale_inv(const float * scale_inv, size_t n, bool finalized) override;

    void on_graph_compute_failure(ggml_status status, int abort_reason = 0) override;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
