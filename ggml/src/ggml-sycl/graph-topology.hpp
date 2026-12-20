#pragma once

#include "ggml-impl.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

// Host-side structural topology fingerprint for SYCL executable graph updates.
//
// Per sycl_ext_oneapi_graph, calling command_graph<executable>::update(source)
// when the source graph topology differs from the finalized executable graph is
// undefined behavior (not guaranteed to throw a catchable sycl::exception), and
// property::graph::updatable is incompatible with enable_native_recording.
//
// This captures all structural graph fields (node count, ops, types, shapes,
// strides, op_params, view edges, DAG src edges, and recorded SYCL node types
// and edge degrees) while omitting raw buffer data pointers so pointer-only
// rebinds remain eligible for in-place update when supported by the device.

struct ggml_sycl_graph_sycl_node_desc {
    int32_t node_type        = 0;
    size_t  num_predecessors = 0;
    size_t  num_successors   = 0;

    bool operator==(const ggml_sycl_graph_sycl_node_desc & other) const {
        return node_type == other.node_type &&
               num_predecessors == other.num_predecessors &&
               num_successors == other.num_successors;
    }

    bool operator!=(const ggml_sycl_graph_sycl_node_desc & other) const {
        return !(*this == other);
    }
};

struct ggml_sycl_graph_node_topology {
    ggml_op   op    = GGML_OP_NONE;
    ggml_type type  = GGML_TYPE_F32;
    int32_t   flags = 0;
    int64_t   ne[GGML_MAX_DIMS] = {};
    size_t    nb[GGML_MAX_DIMS] = {};
    int32_t   op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)] = {};

    // -1: no view_src, -2: external view_src, >=0: node index inside cgraph
    int32_t view_src_idx = -1;
    size_t  view_offs    = 0;

    int32_t   src_present[GGML_MAX_SRC]  = {};
    // -1: external leaf or absent, >=0: node index inside cgraph
    int32_t   src_node_idx[GGML_MAX_SRC] = {};
    ggml_type src_type[GGML_MAX_SRC]     = {};
    int64_t   src_ne[GGML_MAX_SRC][GGML_MAX_DIMS] = {};
    size_t    src_nb[GGML_MAX_SRC][GGML_MAX_DIMS] = {};

    bool operator==(const ggml_sycl_graph_node_topology & other) const {
        if (op != other.op || type != other.type || flags != other.flags ||
            view_src_idx != other.view_src_idx || view_offs != other.view_offs) {
            return false;
        }
        if (std::memcmp(ne, other.ne, sizeof(ne)) != 0 ||
            std::memcmp(nb, other.nb, sizeof(nb)) != 0 ||
            std::memcmp(op_params, other.op_params, sizeof(op_params)) != 0 ||
            std::memcmp(src_present, other.src_present, sizeof(src_present)) != 0 ||
            std::memcmp(src_node_idx, other.src_node_idx, sizeof(src_node_idx)) != 0 ||
            std::memcmp(src_type, other.src_type, sizeof(src_type)) != 0 ||
            std::memcmp(src_ne, other.src_ne, sizeof(src_ne)) != 0 ||
            std::memcmp(src_nb, other.src_nb, sizeof(src_nb)) != 0) {
            return false;
        }
        return true;
    }

    bool operator!=(const ggml_sycl_graph_node_topology & other) const {
        return !(*this == other);
    }
};

struct ggml_sycl_graph_topology {
    std::vector<ggml_sycl_graph_node_topology>  nodes;
    std::vector<ggml_sycl_graph_sycl_node_desc> sycl_nodes;
    bool                                        valid = false;

    bool operator==(const ggml_sycl_graph_topology & other) const {
        return valid && other.valid &&
               nodes == other.nodes &&
               sycl_nodes == other.sycl_nodes;
    }
};

inline ggml_sycl_graph_topology ggml_sycl_capture_graph_topology(
        const ggml_cgraph * cgraph,
        std::vector<ggml_sycl_graph_sycl_node_desc> sycl_nodes) {
    ggml_sycl_graph_topology topo;
    if (cgraph == nullptr || cgraph->n_nodes < 0) {
        return topo;
    }

    const int n = cgraph->n_nodes;
    std::unordered_map<const ggml_tensor *, int32_t> node_index;
    node_index.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        node_index[cgraph->nodes[i]] = static_cast<int32_t>(i);
    }

    topo.nodes.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        ggml_sycl_graph_node_topology & dst = topo.nodes[static_cast<size_t>(i)];
        dst.op    = node->op;
        dst.type  = node->type;
        dst.flags = node->flags;
        std::memcpy(dst.ne, node->ne, sizeof(dst.ne));
        std::memcpy(dst.nb, node->nb, sizeof(dst.nb));
        std::memcpy(dst.op_params, node->op_params, sizeof(dst.op_params));

        if (node->view_src != nullptr) {
            auto it = node_index.find(node->view_src);
            dst.view_src_idx = (it != node_index.end()) ? it->second : -2;
            dst.view_offs    = node->view_offs;
        } else {
            dst.view_src_idx = -1;
            dst.view_offs    = 0;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src != nullptr) {
                dst.src_present[j] = 1;
                auto it = node_index.find(src);
                dst.src_node_idx[j] = (it != node_index.end()) ? it->second : -1;
                dst.src_type[j]     = src->type;
                std::memcpy(dst.src_ne[j], src->ne, sizeof(dst.src_ne[j]));
                std::memcpy(dst.src_nb[j], src->nb, sizeof(dst.src_nb[j]));
            } else {
                dst.src_present[j]  = 0;
                dst.src_node_idx[j] = -1;
                dst.src_type[j]     = GGML_TYPE_F32;
            }
        }
    }

    topo.sycl_nodes = std::move(sycl_nodes);
    topo.valid      = true;
    return topo;
}

inline bool ggml_sycl_graph_can_finalize_updatable(
        bool graph_update_support,
        bool native_recording_enabled) {
    return graph_update_support && !native_recording_enabled;
}

inline bool ggml_sycl_graph_can_update(
        bool                             has_exec_graph,
        bool                             graph_update_support,
        bool                             native_recording_enabled,
        const ggml_sycl_graph_topology & prev_topology,
        const ggml_sycl_graph_topology & cur_topology) {
    if (!has_exec_graph || !ggml_sycl_graph_can_finalize_updatable(graph_update_support, native_recording_enabled)) {
        return false;
    }
    if (!prev_topology.valid || !cur_topology.valid || cur_topology.sycl_nodes.empty()) {
        return false;
    }
    return prev_topology == cur_topology;
}
