#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>
#endif

#include "base.hpp"
#include "mem.hpp"
#include "mem-query.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

const char * mem_api_int2str(int mem_api) {
    if (mem_api == MEMORY_API_TYPE_SYCL) {
        return "SYCL API";
    } else if (mem_api == MEMORY_API_TYPE_LEVEL_ZERO) {
        return "Level Zero API";
    } else {
        return "Unknown";
    }
}

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static ggml_sycl_device_identity query_core_device_identity(ze_device_handle_t ze_dev) {
    ggml_sycl_device_identity id = {};

    ze_device_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    if (zeDeviceGetProperties(ze_dev, &props) == ZE_RESULT_SUCCESS) {
        static_assert(sizeof(props.uuid.id) == 16, "unexpected Level Zero UUID size");
        std::memcpy(id.uuid.data(), props.uuid.id, id.uuid.size());
        id.has_uuid = ggml_sycl_uuid_nonzero(id.uuid);
    }

    ze_pci_ext_properties_t pci = {};
    pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
    if (zeDevicePciGetPropertiesExt(ze_dev, &pci) == ZE_RESULT_SUCCESS) {
        id.has_pci      = true;
        id.pci_domain   = pci.address.domain;
        id.pci_bus      = pci.address.bus;
        id.pci_device   = pci.address.device;
        id.pci_function = pci.address.function;
    }

    return id;
}

static bool query_sysman_device_identity(zes_device_handle_t zes_dev, ggml_sycl_device_identity & id) {
    id = {};

    zes_device_ext_properties_t ext = {};
    ext.stype = ZES_STRUCTURE_TYPE_DEVICE_EXT_PROPERTIES;
    zes_device_properties_t props = {};
    props.stype = ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    props.pNext = &ext;
    if (zesDeviceGetProperties(zes_dev, &props) == ZE_RESULT_SUCCESS) {
        static_assert(sizeof(ext.uuid.id) == 16, "unexpected Sysman ext UUID size");
        static_assert(sizeof(props.core.uuid.id) == 16, "unexpected Sysman core UUID size");
        std::memcpy(id.uuid.data(), ext.uuid.id, id.uuid.size());
        if (!ggml_sycl_uuid_nonzero(id.uuid)) {
            std::memcpy(id.uuid.data(), props.core.uuid.id, id.uuid.size());
        }
        id.has_uuid = ggml_sycl_uuid_nonzero(id.uuid);
    }

    zes_pci_properties_t pci = {};
    pci.stype = ZES_STRUCTURE_TYPE_PCI_PROPERTIES;
    if (zesDevicePciGetProperties(zes_dev, &pci) == ZE_RESULT_SUCCESS) {
        id.has_pci      = true;
        id.pci_domain   = pci.address.domain;
        id.pci_bus      = pci.address.bus;
        id.pci_device   = pci.address.device;
        id.pci_function = pci.address.function;
    }

    return id.has_uuid || id.has_pci;
}

// Under standalone zesInit(0) (required on xe KMD), Sysman maintains its own
// zes_device_handle_t instances separate from core ze_device_handle_t handles.
// Resolve the matching Sysman handle via UUID (with PCI BDF fallback); fall back
// to the core handle only when Sysman driver enumeration returns no devices
// (preserving legacy i915 + ZES_ENABLE_SYSMAN=1 compatibility).
static zes_device_handle_t resolve_sysman_device(ze_device_handle_t ze_dev) {
    uint32_t driver_count = 0;
    if (zesDriverGet(&driver_count, nullptr) != ZE_RESULT_SUCCESS || driver_count == 0) {
        return static_cast<zes_device_handle_t>(ze_dev);
    }

    std::vector<zes_driver_handle_t> drivers(driver_count);
    if (zesDriverGet(&driver_count, drivers.data()) != ZE_RESULT_SUCCESS || driver_count == 0) {
        return static_cast<zes_device_handle_t>(ze_dev);
    }
    if (driver_count < drivers.size()) {
        drivers.resize(driver_count);
    }

    std::vector<zes_device_handle_t> sysman_devs;
    for (zes_driver_handle_t drv : drivers) {
        uint32_t dev_count = 0;
        if (zesDeviceGet(drv, &dev_count, nullptr) != ZE_RESULT_SUCCESS || dev_count == 0) {
            continue;
        }
        std::vector<zes_device_handle_t> devs(dev_count);
        if (zesDeviceGet(drv, &dev_count, devs.data()) != ZE_RESULT_SUCCESS || dev_count == 0) {
            continue;
        }
        const size_t n = std::min<size_t>(dev_count, devs.size());
        sysman_devs.insert(sysman_devs.end(), devs.begin(), devs.begin() + n);
    }

    if (sysman_devs.empty()) {
        return static_cast<zes_device_handle_t>(ze_dev);
    }

    const ggml_sycl_device_identity target = query_core_device_identity(ze_dev);
    const size_t idx = ggml_sycl_match_sysman_device(
        target,
        sysman_devs.size(),
        [&](size_t i, ggml_sycl_device_identity & cand) {
            return query_sysman_device_identity(sysman_devs[i], cand);
        });
    if (idx < sysman_devs.size()) {
        GGML_SYCL_DEBUG("[SYCL] %s: matched Sysman device index %zu of %zu\n", __func__, idx, sysman_devs.size());
        return sysman_devs[idx];
    }

    GGML_SYCL_DEBUG("[SYCL] %s: no Sysman UUID/PCI match among %zu devices, using core handle fallback\n",
                    __func__, sysman_devs.size());
    return static_cast<zes_device_handle_t>(ze_dev);
}

/*
* Depend on to call zesInit(0) before any other Level Zero API calls, otherwise the Level Zero API calls may fail.
*/
static bool query_free_memory_by_ze(sycl::device dev, size_t & free_bytes, size_t & total_bytes) {
    GGML_SYCL_DEBUG("[SYCL] call %s: Querying free memory using Level Zero API.\n", __func__);

    free_bytes  = 0;
    total_bytes = 0;

    uint32_t module_count = 0;

#if defined(SYCL_EXT_ONEAPI_BACKEND_LEVEL_ZERO)
    constexpr sycl::backend kL0Backend = sycl::backend::ext_oneapi_level_zero;
#else
    constexpr sycl::backend kL0Backend = sycl::backend::level_zero;
#endif

    try {

        if (dev.get_platform().get_backend() != kL0Backend) {
            GGML_SYCL_DEBUG("Device backend is not Level Zero.\n");
            return false;
        }

        ze_device_handle_t ze_dev = sycl::get_native<kL0Backend>(dev);
        if (ze_dev == nullptr) {
            GGML_SYCL_DEBUG("Level Zero device handle is null.\n");
            return false;
        }

        zes_device_handle_t zes_dev = resolve_sysman_device(ze_dev);

        ze_result_t r = zesDeviceEnumMemoryModules(zes_dev, &module_count, nullptr);
        if (r != ZE_RESULT_SUCCESS || module_count == 0) {
            GGML_SYCL_DEBUG("Failed to enumerate Level Zero memory modules.\n");
            return false;
        }

        std::vector<zes_mem_handle_t> modules(module_count);
        r = zesDeviceEnumMemoryModules(zes_dev, &module_count, modules.data());
        if (r != ZE_RESULT_SUCCESS || module_count == 0) {
            GGML_SYCL_DEBUG("Failed to enumerate Level Zero memory modules.\n");
            return false;
        }

        if (module_count > modules.size()) {
            return false;
        }
        // Sysman lists the memory modules of all tiles of a multi-tile card (PVC) for each tile device.
        // Filter to only the modules of this leaf tile before summing.
        ze_device_properties_t dev_props = {};
        dev_props.stype                  = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        uint32_t sub_device_count        = 0;
        const bool is_leaf_device = zeDeviceGetProperties(ze_dev, &dev_props) == ZE_RESULT_SUCCESS &&
                                    zeDeviceGetSubDevices(ze_dev, &sub_device_count, nullptr) == ZE_RESULT_SUCCESS &&
                                    sub_device_count == 0;

        std::vector<zes_mem_handle_t> tile_modules;
        tile_modules.reserve(module_count);
        for (uint32_t i = 0; i < module_count; ++i) {
            if (is_leaf_device) {
                zes_mem_properties_t mem_props = {};
                mem_props.stype                = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
                if (zesMemoryGetProperties(modules[i], &mem_props) == ZE_RESULT_SUCCESS && mem_props.onSubdevice &&
                    mem_props.subdeviceId != dev_props.subdeviceId) {
                    continue;
                }
            }
            tile_modules.push_back(modules[i]);
        }
        if (tile_modules.empty()) {
            GGML_SYCL_DEBUG("Level Zero memory query matched zero tile memory modules.\n");
            return false;
        }
        return ggml_sycl_sum_memory_modules(tile_modules.size(),
            [&](size_t i, size_t & module_free, size_t & module_total) {
                zes_mem_state_t state = {};
                state.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
                if (zesMemoryGetState(tile_modules[i], &state) != ZE_RESULT_SUCCESS) {
                    return false;
                }
                module_free = state.free;
                module_total = state.size;
                return true;
            }, free_bytes, total_bytes);

    } catch (const sycl::exception & e) {
        GGML_SYCL_DEBUG("Level Zero memory query failed: %s\n", e.what());
        return false;
    }
}
#endif

static bool get_memory_size_by_sycl_api(sycl::device dev, size_t & free_bytes, size_t & total_bytes) {
    GGML_SYCL_DEBUG("[SYCL] call %s: Querying free memory using SYCL API.\n", __func__);
    total_bytes = dev.get_info<sycl::info::device::global_mem_size>();

#if (defined(__SYCL_COMPILER_VERSION) && __SYCL_COMPILER_VERSION >= 20221105)
    if (dev.has(sycl::aspect::ext_intel_free_memory)) {
        try {
            GGML_SYCL_DEBUG("Querying free memory using SYCL aspect::ext_intel_free_memory.\n");
            free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
            return true;
        } catch (const sycl::exception &) {
            GGML_SYCL_DEBUG(
                "Failed to query free memory using SYCL aspect::ext_intel_free_memory.\n");
            return false;
        }
    } else {
        GGML_SYCL_DEBUG(
            "Device does not support SYCL aspect::ext_intel_free_memory.\n");
    }
#else
    GGML_SYCL_DEBUG("SYCL Compiler version is older than 20221105.\n");
#endif
    return false;
}

ggml_backend_memory_status get_memory_size_status(sycl::device dev, size_t & free_bytes, size_t & total_bytes, MemoryAPIType api_type) {

    GGML_SYCL_DEBUG("[%s]GPU Name:          %s\n", __func__,
        dev.get_info<sycl::info::device::name>().c_str());
    GGML_SYCL_DEBUG("[%s]GPU Vendor:        %s\n", __func__,
        dev.get_info<sycl::info::device::vendor>().c_str());

    if (api_type == MEMORY_API_TYPE_LEVEL_ZERO) {
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_SYCL_DEBUG("[%s] Querying free memory using Level Zero API.\n", __func__);
        if (query_free_memory_by_ze(dev, free_bytes, total_bytes)) {
            return GGML_BACKEND_MEMORY_EXACT_LEVEL_ZERO;
        }
        //fallback to SYCL API if Level Zero API fails
        GGML_SYCL_DEBUG("[%s] Falling back to SYCL API for memory query.\n", __func__);
#endif
    }

    //MEMORY_API_TYPE_SYCL
    if(get_memory_size_by_sycl_api(dev, free_bytes, total_bytes)){
        return GGML_BACKEND_MEMORY_EXACT_SYCL;
    }

    //Todo, fallback to other methods to get free memory size, such as using OS-specific APIs (e.g., /proc/meminfo on Linux, GlobalMemoryStatusEx on Windows, etc.)
    GGML_SYCL_DEBUG(
        "[%s] Can't get free mem size by Level Zero and SYCL API. Using total memory as free memory.\n", __func__);
    free_bytes = total_bytes;

    return GGML_BACKEND_MEMORY_TOTAL_AS_FREE;
}

bool get_memory_size(sycl::device dev, size_t & free_bytes, size_t & total_bytes, MemoryAPIType api_type) {
    return get_memory_size_status(dev, free_bytes, total_bytes, api_type) != GGML_BACKEND_MEMORY_FAILURE;
}
