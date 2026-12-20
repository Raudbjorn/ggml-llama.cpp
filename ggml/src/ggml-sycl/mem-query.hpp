#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

// Exact telemetry requires every enumerated module to contribute a valid sample.
template <typename Query>
bool ggml_sycl_sum_memory_modules(size_t count, Query query, size_t & free_bytes, size_t & total_bytes) {
    free_bytes = total_bytes = 0;
    if (count == 0) {
        return false;
    }
    size_t sum_free = 0, sum_total = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t module_free = 0, module_total = 0;
        if (!query(i, module_free, module_total) || module_total == 0 || module_free > module_total ||
            module_free > std::numeric_limits<size_t>::max() - sum_free ||
            module_total > std::numeric_limits<size_t>::max() - sum_total) {
            return false;
        }
        sum_free += module_free;
        sum_total += module_total;
    }
    free_bytes = sum_free;
    total_bytes = sum_total;
    return true;
}

struct ggml_sycl_device_identity {
    bool                    has_uuid     = false;
    std::array<uint8_t, 16> uuid         = {};
    bool                    has_pci      = false;
    uint32_t                pci_domain   = 0;
    uint32_t                pci_bus      = 0;
    uint32_t                pci_device   = 0;
    uint32_t                pci_function = 0;
};

inline bool ggml_sycl_uuid_nonzero(const std::array<uint8_t, 16> & uuid) {
    for (uint8_t b : uuid) {
        if (b != 0) {
            return true;
        }
    }
    return false;
}

// Match a core Level Zero device against enumerated Sysman candidate identities.
// Prefers exact non-zero UUID match; falls back to PCI BDF match if no UUID matches.
// Returns the matching index, or count if no candidate matches.
template <typename QueryIdentity>
size_t ggml_sycl_match_sysman_device(
        const ggml_sycl_device_identity & target,
        size_t count,
        QueryIdentity query) {
    const bool target_uuid_ok = target.has_uuid && ggml_sycl_uuid_nonzero(target.uuid);
    size_t pci_match = count;
    for (size_t i = 0; i < count; ++i) {
        ggml_sycl_device_identity cand = {};
        if (!query(i, cand)) {
            continue;
        }
        if (target_uuid_ok && cand.has_uuid && ggml_sycl_uuid_nonzero(cand.uuid) && cand.uuid == target.uuid) {
            return i;
        }
        if (pci_match == count && target.has_pci && cand.has_pci &&
            cand.pci_domain == target.pci_domain &&
            cand.pci_bus == target.pci_bus &&
            cand.pci_device == target.pci_device &&
            cand.pci_function == target.pci_function) {
            pci_match = i;
        }
    }
    return pci_match;
}
