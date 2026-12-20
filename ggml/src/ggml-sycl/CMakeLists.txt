message(STATUS  "GGML_SYCL_TARGET=${GGML_SYCL_TARGET}")

if (NOT GGML_SYCL_TARGET MATCHES "^(INTEL)$")
    message(FATAL_ERROR "GGML_SYCL_TARGET: Invalid target, the supported options are [INTEL]")
endif()

# CMake build tree wants and can work with only one C++ compiler, but
# - ggml-sycl wants -fsycl capable compiler
# - ggml-hip wants hipcc
# thanks ggml backends talking only through C API, we can freely build one backend with it's own compiler
# so this branch does exactly that: we build this backend as externalproject, an existing pattern from hexagon backend
if (GGML_SYCL_SEPARATE_BUILD)
    if (CMAKE_GENERATOR MATCHES "^Visual Studio")
        # the nested project inherits the Visual Studio generator and its MSVC toolset, and
        # CMAKE_CXX_COMPILER does not select a toolset there; use Ninja (docs/backend/SYCL.md),
        # or the non-separate build, which already switches ggml-sycl to the Intel toolset
        message(FATAL_ERROR "GGML_SYCL_SEPARATE_BUILD does not support Visual Studio generators, use -G Ninja")
    endif()
    if (NOT GGML_BACKEND_DL)
        # only tested with shared libraries
        message(FATAL_ERROR "GGML_SYCL_SEPARATE_BUILD requires GGML_BACKEND_DL")
    endif()
    unset(GGML_SYCL_SEPARATE_BUILD_CXX_PATH CACHE)
    find_program(GGML_SYCL_SEPARATE_BUILD_CXX_PATH ${GGML_SYCL_SEPARATE_BUILD_CXX})
    if (NOT GGML_SYCL_SEPARATE_BUILD_CXX_PATH)
        message(FATAL_ERROR "GGML_SYCL_SEPARATE_BUILD_CXX: ${GGML_SYCL_SEPARATE_BUILD_CXX} not found")
    endif()

    # select the minimal possible build because we only need one backend
    set(sycl_args
        -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
        -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${GGML_SYCL_SEPARATE_BUILD_CXX_PATH}
        -DCMAKE_SKIP_BUILD_RPATH=ON
        -DBUILD_SHARED_LIBS=ON
        -DGGML_BACKEND_DL=ON
        -DGGML_CPU=OFF
        -DGGML_BUILD_TESTS=OFF
        -DGGML_BUILD_EXAMPLES=OFF
        -DGGML_CCACHE=OFF)
    # no compiler cache in front of the nested icpx build: an sccache launcher has replaced icpx with
    # the host c++ on this fork (AGENTS.md, build gotchas). Empty launchers alone are not enough,
    # because GGML_CCACHE then installs ccache or sccache as a global rule launcher, so it is OFF too.
    list(APPEND sycl_args -DCMAKE_C_COMPILER_LAUNCHER= -DCMAKE_CXX_COMPILER_LAUNCHER=)

    # append everything starting with GGML_SYCL to the flags
    get_cmake_property(cache_vars CACHE_VARIABLES)
    foreach (var ${cache_vars})
        if (var MATCHES "^GGML_SYCL" AND NOT var MATCHES "^GGML_SYCL_SEPARATE_BUILD")
            string(REPLACE ";" "|" sycl_arg_value "${${var}}")
            list(APPEND sycl_args "-D${var}=${sycl_arg_value}")
        endif()
    endforeach()

    # package discovery and install RPATH settings do not reach the nested configure on their own;
    # this fork's documented recipe supplies them as cache variables (packaging/arch/PKGBUILD).
    # list values are joined with | and split again by LIST_SEPARATOR below
    set(sycl_forward_vars MKL_DIR TBB_DIR IntelSYCL_DIR DNNL_DIR DNNL_GPU_VENDOR CMAKE_PREFIX_PATH
                          CMAKE_INSTALL_RPATH CMAKE_BUILD_WITH_INSTALL_RPATH CMAKE_MAKE_PROGRAM)
    get_property(sycl_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if (sycl_multi_config)
        # custom configurations (e.g. Profile) must exist in the nested project too
        list(APPEND sycl_forward_vars CMAKE_CONFIGURATION_TYPES)
    endif()
    foreach (var ${sycl_forward_vars})
        if (DEFINED ${var})
            string(REPLACE ";" "|" sycl_arg_value "${${var}}")
            list(APPEND sycl_args "-D${var}=${sycl_arg_value}")
        endif()
    endforeach()
    # the nested module is copied into place, never relinked by an install step, so it has to be
    # linked with the install RPATH itself
    if (DEFINED CMAKE_INSTALL_RPATH)
        list(APPEND sycl_args -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON)
    endif()
    # Selection stays in the outer cache so its metadata describes the nested build too.
    foreach(arg IN LISTS GGML_SYCL_SEPARATE_BUILD_ARGS)
        if (arg MATCHES "^-DGGML_SYCL_(XMX_GATHER|DEVICE_ARCH)(:|=|_)")
            message(FATAL_ERROR "Set GGML_SYCL_XMX_GATHER and GGML_SYCL_DEVICE_ARCH on the outer configure, not in GGML_SYCL_SEPARATE_BUILD_ARGS")
        endif()
    endforeach()
    list(APPEND sycl_args ${GGML_SYCL_SEPARATE_BUILD_ARGS})

    # multi-config generators put the module under a per-configuration directory and need
    # --config on the nested build; single-config generators leave both empty
    if (sycl_multi_config)
        set(sycl_cfg_arg --config $<CONFIG>)
        set(sycl_cfg_dir $<CONFIG>/)
    endif()
    set(sycl_lib ${CMAKE_SHARED_MODULE_PREFIX}ggml-sycl${CMAKE_SHARED_MODULE_SUFFIX})
    set(sycl_out ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${sycl_cfg_dir}${sycl_lib})
    # generator expressions in BYPRODUCTS need CMake 3.20; nothing consumes the module as a build
    # input, so older CMake with a multi-config generator only loses it from the clean target
    set(sycl_byproducts ${sycl_out})
    if (sycl_multi_config AND CMAKE_VERSION VERSION_LESS 3.20)
        set(sycl_byproducts "")
    endif()

    # ggml is not built standalone here, so use a wrapper project
    set(sycl_src ${CMAKE_CURRENT_BINARY_DIR}/nested-src)
    file(WRITE ${sycl_src}/CMakeLists.txt
        "cmake_minimum_required(VERSION ${CMAKE_VERSION})\n"
        "project(ggml-sycl-nested C CXX)\n"
        "add_subdirectory(\"${CMAKE_CURRENT_SOURCE_DIR}/../..\" ggml)\n")

    include(ExternalProject)
    ExternalProject_Add(ggml-sycl
        SOURCE_DIR ${sycl_src}
        BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/nested
        LIST_SEPARATOR |
        CMAKE_ARGS ${sycl_args}
        BUILD_COMMAND ${CMAKE_COMMAND} --build . ${sycl_cfg_arg} --target ggml-sycl
        BUILD_ALWAYS ON
        BUILD_BYPRODUCTS ${sycl_byproducts}
        INSTALL_COMMAND ${CMAKE_COMMAND} -E copy_if_different <BINARY_DIR>/bin/${sycl_cfg_dir}${sycl_lib} ${sycl_out})
    add_dependencies(ggml ggml-sycl)

    if (GGML_BACKEND_DIR)
        install(PROGRAMS ${sycl_out} DESTINATION ${GGML_BACKEND_DIR})
    else()
        install(PROGRAMS ${sycl_out} DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
    return()
endif()

# icpx links temporary objects that are deleted afterwards, so the linker depfile makes ggml-sycl always out of date
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)

check_cxx_compiler_flag("-fsycl" SUPPORTS_SYCL)

if (DEFINED ENV{ONEAPI_ROOT})
    message(STATUS "Using oneAPI Release SYCL compiler (icpx).")
elseif(SUPPORTS_SYCL)
    message(WARNING "Using open-source SYCL compiler (clang++). Didn't detect ENV {ONEAPI_ROOT}.
        If you expected the oneAPI Release compiler, please install oneAPI & source it, like:
        source /opt/intel/oneapi/setvars.sh")
else()
    message(FATAL_ERROR "C++ compiler lacks SYCL support.")
endif()
message(STATUS "SYCL found")
#todo: AOT

ggml_add_backend_library(ggml-sycl
                         ggml-sycl.cpp
                         ../../include/ggml-sycl.h
                        )

option(GGML_SYCL_BUILD_MMQ "Compile experimental MMQ kernels (disabled in default routing)" OFF)
option(GGML_SYCL_FA_ALL_QUANTS "Compile full mixed-K FlashAttention VEC matrix" OFF)
option(GGML_SYCL_TURBO_QUANT "Enable dispatch to TurboQuant KV cache FA kernels" ON)

file(GLOB   GGML_HEADERS_SYCL CONFIGURE_DEPENDS "*.hpp")
file(GLOB   GGML_SOURCES_SYCL CONFIGURE_DEPENDS "*.cpp")
list(REMOVE_ITEM GGML_SOURCES_SYCL "${CMAKE_CURRENT_SOURCE_DIR}/sycl-mutable-command-list-probe.cpp")
if (NOT GGML_SYCL_BUILD_MMQ)
    list(REMOVE_ITEM GGML_SOURCES_SYCL "${CMAKE_CURRENT_SOURCE_DIR}/mmq.cpp")
endif()
if (GGML_SYCL_XMX_GATHER_EFFECTIVE STREQUAL "OFF")
    list(REMOVE_ITEM GGML_SOURCES_SYCL "${CMAKE_CURRENT_SOURCE_DIR}/fused-gemm-esimd.cpp")
endif()
file(GLOB   SRCS CONFIGURE_DEPENDS "template-instances/fattn-tile*.cpp")
list(APPEND GGML_SOURCES_SYCL ${SRCS})
if (GGML_SYCL_FA_ALL_QUANTS)
    file(GLOB   SRCS CONFIGURE_DEPENDS "template-instances/fattn-vec*.cpp")
    list(APPEND GGML_SOURCES_SYCL ${SRCS})
else()
    list(APPEND GGML_SOURCES_SYCL
        "${CMAKE_CURRENT_SOURCE_DIR}/template-instances/fattn-vec-instance-f16-f16.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/template-instances/fattn-vec-instance-q4_0-q4_0.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/template-instances/fattn-vec-instance-q8_0-q8_0.cpp")
    if (GGML_SYCL_TURBO_QUANT)
        file(GLOB TURBO_VEC_SRCS CONFIGURE_DEPENDS
            "template-instances/fattn-vec-instance-tq*.cpp"
            "template-instances/fattn-vec-instance-turbo*.cpp"
            "template-instances/fattn-vec-instance-f16-turbo*.cpp"
            "template-instances/fattn-vec-instance-q8_0-turbo*.cpp")
        list(APPEND GGML_SOURCES_SYCL ${TURBO_VEC_SRCS})
    endif()
endif()

target_sources(ggml-sycl PRIVATE ${GGML_HEADERS_SYCL} ${GGML_SOURCES_SYCL})
if (GGML_SYCL_BUILD_MMQ)
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_BUILD_MMQ)
endif()
if (GGML_SYCL_FA_ALL_QUANTS)
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_FA_ALL_QUANTS)
endif()

# LLAMA_BUILD_TESTS covers this fork's canonical build (a llama.cpp superproject
# build, where GGML_BUILD_TESTS is off by default per docs/); GGML_BUILD_TESTS
# covers a ggml-standalone test build, where LLAMA_BUILD_TESTS doesn't apply.
if (LLAMA_BUILD_TESTS OR GGML_BUILD_TESTS)
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_TESTING)
endif()

if (WIN32)
    # To generate a Visual Studio solution, using Intel C++ Compiler for ggml-sycl is mandatory
    if( ${CMAKE_GENERATOR} MATCHES "Visual Studio" AND NOT (${CMAKE_GENERATOR_TOOLSET} MATCHES "Intel C"))
        set_target_properties(ggml-sycl PROPERTIES VS_PLATFORM_TOOLSET "Intel C++ Compiler 2025")
        set(CMAKE_CXX_COMPILER "icx")
        set(CMAKE_CXX_COMPILER_ID "IntelLLVM")
    endif()
    # Level Zero SDK path for Windows (only when GGML_SYCL_SUPPORT_LEVEL_ZERO_API is enabled)
    if(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
        if(DEFINED ENV{LEVEL_ZERO_V1_SDK_PATH})
            set(LEVEL_ZERO_V1_SDK_PATH $ENV{LEVEL_ZERO_V1_SDK_PATH})
            if(EXISTS "${LEVEL_ZERO_V1_SDK_PATH}")
                target_include_directories(ggml-sycl SYSTEM PRIVATE "${LEVEL_ZERO_V1_SDK_PATH}/include")
                set(LEVEL_ZERO_V1_SDK_LIB_PATH "${LEVEL_ZERO_V1_SDK_PATH}/lib")
            else()
                message(WARNING "LEVEL_ZERO_V1_SDK_PATH set but folder not found: ${LEVEL_ZERO_V1_SDK_PATH}")
            endif()
        endif()
    endif()
endif()

macro(detect_and_find_package package_name)
    set(test_source "
    cmake_minimum_required(VERSION ${CMAKE_VERSION})
    project(check_package LANGUAGES CXX)
    find_package(${package_name} QUIET)
    ")

    set(test_dir "${CMAKE_CURRENT_BINARY_DIR}/check_package_${package_name}")
    file(WRITE "${test_dir}/CMakeLists.txt" "${test_source}")

    set(cmake_args "")
    if(CMAKE_GENERATOR)
        list(APPEND cmake_args "-G" "${CMAKE_GENERATOR}")
    endif()
    if(CMAKE_GENERATOR_PLATFORM)
        list(APPEND cmake_args "-A" "${CMAKE_GENERATOR_PLATFORM}")
    endif()
    if(CMAKE_GENERATOR_TOOLSET)
        list(APPEND cmake_args "-T" "${CMAKE_GENERATOR_TOOLSET}")
    endif()
    if(CMAKE_CXX_COMPILER)
        list(APPEND cmake_args "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
    endif()

    execute_process(
        COMMAND ${CMAKE_COMMAND} ${cmake_args} .
        WORKING_DIRECTORY "${test_dir}"
        RESULT_VARIABLE result
        OUTPUT_QUIET
        ERROR_QUIET
    )

    if(result EQUAL 0)
        find_package(${package_name} ${ARGN})
    else()
        message(WARNING "Detection of ${package_name} failed. The package might be broken or incompatible.")
        set(${package_name}_FOUND FALSE)
    endif()
endmacro()

detect_and_find_package(IntelSYCL)
if (IntelSYCL_FOUND)
    # Use oneAPI CMake when possible
    target_link_libraries(ggml-sycl PRIVATE IntelSYCL::SYCL_CXX)
else()
    # Fallback to the simplest way of enabling SYCL when using intel/llvm nightly for instance
    target_compile_options(ggml-sycl PRIVATE "-fsycl")
    target_link_options(ggml-sycl PRIVATE "-fsycl")
endif()

target_compile_options(ggml-sycl PRIVATE "-Wno-narrowing")

if (GGML_SYCL_DEVICE_CODE_SPLIT)
    target_compile_options(ggml-sycl PRIVATE "-fsycl-device-code-split=per_kernel")
    target_link_options(ggml-sycl PRIVATE "-fsycl-device-code-split=per_kernel")
endif()

message(STATUS "GGML_SYCL_DEVICE_CODE_SPLIT ${GGML_SYCL_DEVICE_CODE_SPLIT}")

message(STATUS "GGML_SYCL_SUPPORT_LEVEL_ZERO_API ${GGML_SYCL_SUPPORT_LEVEL_ZERO_API}")
set(GGML_SYCL_L0_INCLUDE_DIRS "")
set(GGML_SYCL_L0_LINK_LIBS "")
if (GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
    find_package(PkgConfig)
    if (PkgConfig_FOUND)
        pkg_check_modules(LEVEL_ZERO level-zero)
        if (LEVEL_ZERO_FOUND)
            set(GGML_SYCL_L0_INCLUDE_DIRS ${LEVEL_ZERO_INCLUDE_DIRS})
            set(GGML_SYCL_L0_LINK_LIBS ${LEVEL_ZERO_LINK_LIBRARIES})
            target_include_directories(ggml-sycl PRIVATE ${GGML_SYCL_L0_INCLUDE_DIRS})
            target_link_libraries(ggml-sycl PRIVATE ${GGML_SYCL_L0_LINK_LIBS})
            target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
            message(STATUS "Level Zero loader found: ${GGML_SYCL_L0_LINK_LIBS}")
            message(STATUS "Level Zero development headers found: ${GGML_SYCL_L0_INCLUDE_DIRS}")
        endif()
    endif()
    if (NOT GGML_SYCL_L0_LINK_LIBS)
        # Link against Level Zero loader for direct device memory allocation.
        # Avoids sycl::malloc_device triggering DMA-buf/TTM system RAM staging
        # in the xe kernel driver during multi-GPU inference.
        find_path(LEVEL_ZERO_DEV_INCLUDE_DIR level_zero/ze_api.h HINTS ${ONEAPI_ROOT}/include ${LEVEL_ZERO_V1_SDK_PATH}/include)
        find_library(ZE_LOADER_LIB ze_loader HINTS ${ONEAPI_ROOT}/lib ${LEVEL_ZERO_V1_SDK_LIB_PATH} ENV LD_LIBRARY_PATH)
        if(ZE_LOADER_LIB AND LEVEL_ZERO_DEV_INCLUDE_DIR)
            set(GGML_SYCL_L0_INCLUDE_DIRS "${LEVEL_ZERO_DEV_INCLUDE_DIR}")
            set(GGML_SYCL_L0_LINK_LIBS "${ZE_LOADER_LIB}")
            target_include_directories(ggml-sycl PRIVATE ${GGML_SYCL_L0_INCLUDE_DIRS})
            target_link_libraries(ggml-sycl PRIVATE ${GGML_SYCL_L0_LINK_LIBS})
            target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
            message(STATUS "Level Zero loader found: ${ZE_LOADER_LIB}")
            message(STATUS "Level Zero development headers found: ${LEVEL_ZERO_DEV_INCLUDE_DIR}")
        else()
            message(WARNING "Level Zero loader or development headers not found, "
                            "Level Zero API support disabled. "
                            "Please install the Level Zero SDK/development package "
                            "to support Level Zero API features. "
                            "Level Zero API is not mandatory for SYCL backend, "
                            "but it is required by the special features for better "
                            "function & performance on Intel GPUs.")
        endif()
    endif()
endif()

if (GGML_SYCL_SUPPORT_LEVEL_ZERO_API AND GGML_SYCL_L0_LINK_LIBS AND GGML_SYCL_L0_INCLUDE_DIRS)
    get_filename_component(GGML_SYCL_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_program(GGML_SYCL_OPENCL_CLANG
                 NAMES clang
                 HINTS "${GGML_SYCL_COMPILER_BIN_DIR}/compiler"
                 NO_DEFAULT_PATH)
    find_program(GGML_SYCL_LLVM_SPIRV NAMES llvm-spirv)
    if (GGML_SYCL_OPENCL_CLANG AND GGML_SYCL_LLVM_SPIRV)
        set(MUTABLE_PROBE_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/sycl-mutable-command-list-probe.cl")
        set(MUTABLE_PROBE_BITCODE "${CMAKE_CURRENT_BINARY_DIR}/sycl-mutable-command-list-probe.bc")
        set(MUTABLE_PROBE_SPIRV "${CMAKE_CURRENT_BINARY_DIR}/sycl-mutable-command-list-probe.spv")
        add_custom_command(
            OUTPUT "${MUTABLE_PROBE_SPIRV}"
            BYPRODUCTS "${MUTABLE_PROBE_BITCODE}"
            COMMAND "${GGML_SYCL_OPENCL_CLANG}" -cc1 -triple spir64 -cl-std=CL2.0
                    -finclude-default-header -emit-llvm-bc "${MUTABLE_PROBE_SOURCE}"
                    -o "${MUTABLE_PROBE_BITCODE}"
            COMMAND "${GGML_SYCL_LLVM_SPIRV}" "${MUTABLE_PROBE_BITCODE}" -o "${MUTABLE_PROBE_SPIRV}"
            DEPENDS "${MUTABLE_PROBE_SOURCE}"
            VERBATIM)
        add_executable(sycl-mutable-command-list-probe EXCLUDE_FROM_ALL
                       sycl-mutable-command-list-probe.cpp)
        target_include_directories(sycl-mutable-command-list-probe PRIVATE ${GGML_SYCL_L0_INCLUDE_DIRS})
        target_link_libraries(sycl-mutable-command-list-probe PRIVATE ${GGML_SYCL_L0_LINK_LIBS})
        target_compile_definitions(
            sycl-mutable-command-list-probe
            PRIVATE MUTABLE_PROBE_SPIRV_PATH="${MUTABLE_PROBE_SPIRV}")
        add_custom_target(sycl-mutable-command-list-probe-spirv DEPENDS "${MUTABLE_PROBE_SPIRV}")
        add_dependencies(sycl-mutable-command-list-probe sycl-mutable-command-list-probe-spirv)
    else()
        message(STATUS "Mutable command-list probe disabled: OpenCL clang or llvm-spirv not found")
    endif()
endif()

# Link against oneDNN
set(GGML_SYCL_DNNL 0)
if(GGML_SYCL_DNN)
    # oneAPI installs dnnl-config.cmake under a versioned path CMake does not
    # search by default. When the user did not point CMake at it explicitly
    # (DNNL_DIR), auto-detect the oneAPI-bundled GPU build via the DNNLROOT
    # environment variable or the standard oneAPI install prefixes. A shell
    # with setvars.sh sourced already exports CMAKE_PREFIX_PATH and finds it
    # without any of this.
    if(NOT DEFINED DNNL_DIR)
        if(DEFINED ENV{DNNLROOT} AND EXISTS "$ENV{DNNLROOT}/lib/cmake/dnnl/dnnl-config.cmake")
            set(DNNL_DIR "$ENV{DNNLROOT}/lib/cmake/dnnl")
        elseif(EXISTS "/opt/intel/oneapi/dnnl/latest/lib/cmake/dnnl/dnnl-config.cmake")
            set(DNNL_DIR "/opt/intel/oneapi/dnnl/latest/lib/cmake/dnnl")
        elseif(EXISTS "/usr/intel/oneapi/dnnl/latest/lib/cmake/dnnl/dnnl-config.cmake")
            set(DNNL_DIR "/usr/intel/oneapi/dnnl/latest/lib/cmake/dnnl")
        endif()
        if(DEFINED DNNL_DIR)
            message(STATUS "oneDNN: auto-detected config at ${DNNL_DIR}")
        endif()
    endif()
    find_package(DNNL)
    if(NOT DNNL_FOUND)
        # GGML_SYCL_DNN defaults to ON, so a plain build used to continue
        # silently without oneDNN: every flash-attention then runs the much
        # slower MKL-FA path (20-40% prefill loss on long prompts). Fail
        # loudly instead of producing a degraded binary.
        message(FATAL_ERROR
            "oneDNN (DNNL) was requested (GGML_SYCL_DNN=ON) but not found. "
            "The SYCL backend needs the oneAPI-bundled GPU build: install "
            "intel-oneapi-dnnl and intel-oneapi-dnnl-devel from the oneAPI "
            "repo, source setvars.sh, or pass "
            "-DDNNL_DIR=<dnnl-prefix>/lib/cmake/dnnl (or export DNNLROOT). "
            "To build without oneDNN on purpose, pass -DGGML_SYCL_DNN=OFF.")
    endif()
    if(NOT DEFINED DNNL_GPU_VENDOR)
        # A DNNL package that does not declare DNNL_GPU_VENDOR has no GPU/SYCL
        # support compiled in (e.g. Debian/Ubuntu's CPU-only libdnnl-dev).
        # The old code defaulted the vendor to INTEL here, which fake-passed
        # the target check below and silently linked a CPU-only library into
        # the SYCL backend.
        message(FATAL_ERROR
            "Found oneDNN at ${DNNL_DIR} but it does not declare "
            "DNNL_GPU_VENDOR - it is a CPU-only build (Debian/Ubuntu "
            "libdnnl-dev?). Install the oneAPI-bundled GPU build "
            "(intel-oneapi-dnnl-devel) instead.")
    endif()

    # Verify oneDNN was compiled for the same target as llama
    if("${GGML_SYCL_TARGET}" STREQUAL "${DNNL_GPU_VENDOR}")
        target_link_libraries(ggml-sycl PRIVATE DNNL::dnnl)
        set(GGML_SYCL_DNNL 1)
        set(_ggml_sycl_dnnl_lib "")
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _ggml_sycl_bt_upper)
        if (_ggml_sycl_bt_upper)
            get_target_property(_ggml_sycl_dnnl_lib DNNL::dnnl IMPORTED_LOCATION_${_ggml_sycl_bt_upper})
            if (NOT _ggml_sycl_dnnl_lib)
                set(_ggml_sycl_dnnl_lib "")
            endif()
        endif()
        if (NOT _ggml_sycl_dnnl_lib)
            get_target_property(_ggml_sycl_dnnl_lib DNNL::dnnl IMPORTED_LOCATION_RELEASE)
            if (NOT _ggml_sycl_dnnl_lib)
                set(_ggml_sycl_dnnl_lib "")
            endif()
        endif()
        if (NOT _ggml_sycl_dnnl_lib)
            get_target_property(_ggml_sycl_dnnl_lib DNNL::dnnl IMPORTED_LOCATION)
            if (NOT _ggml_sycl_dnnl_lib)
                set(_ggml_sycl_dnnl_lib "")
            endif()
        endif()
        get_target_property(CONFIGS DNNL::dnnl IMPORTED_CONFIGURATIONS)
        foreach(CONFIG ${CONFIGS})
            get_target_property(DNNL_LIB DNNL::dnnl IMPORTED_LOCATION_${CONFIG})
            if (DNNL_LIB AND NOT _ggml_sycl_dnnl_lib)
                set(_ggml_sycl_dnnl_lib "${DNNL_LIB}")
            endif()
            message(STATUS "Found oneDNN: ${DNNL_LIB}")
        endforeach()
        set(GGML_SYCL_DNNL_LIB "${_ggml_sycl_dnnl_lib}" CACHE INTERNAL "Resolved oneDNN library path for SBOM")
        set(GGML_SYCL_DNNL_VERSION "${DNNL_VERSION}" CACHE INTERNAL "Resolved oneDNN version for SBOM")
    else()
        message(FATAL_ERROR
            "oneDNN must be compiled for the same target as llama.cpp: "
            "llama.cpp: ${GGML_SYCL_TARGET}, oneDNN: ${DNNL_GPU_VENDOR}. "
            "Pass -DGGML_SYCL_DNN=OFF to build without oneDNN.")
    endif()
else()
    message(STATUS "oneDNN support disabled by the user")
    set(GGML_SYCL_DNNL_LIB "" CACHE INTERNAL "Resolved oneDNN library path for SBOM")
    set(GGML_SYCL_DNNL_VERSION "" CACHE INTERNAL "Resolved oneDNN version for SBOM")
endif()
target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_DNNL=${GGML_SYCL_DNNL})
set(GGML_SYCL_DNNL_EFFECTIVE "${GGML_SYCL_DNNL}" CACHE INTERNAL "Effective oneDNN enablement for SBOM")

# 256-GRF variants of the flash-attention kernels (option in ggml/CMakeLists.txt, runtime
# knob GGML_SYCL_FA_LARGE_GRF). Off by default: every FA tile kernel would carry a second
# device image, and an AOT build compiles each twice.
if (GGML_SYCL_FA_LARGE_GRF)
    if (NOT "${GGML_SYCL_DEVICE_ARCH_NORMALIZED}" STREQUAL "")
        message(WARNING "GGML_SYCL_FA_LARGE_GRF=ON with GGML_SYCL_DEVICE_ARCH=${GGML_SYCL_DEVICE_ARCH}: every flash-attention tile kernel is compiled twice ahead of time; this combination has not been built by the fork")
    endif()
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_FA_LARGE_GRF_VARIANTS=1)
else()
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_FA_LARGE_GRF_VARIANTS=0)
endif()
message(STATUS "GGML_SYCL_FA_LARGE_GRF ${GGML_SYCL_FA_LARGE_GRF}")


if (GGML_SYCL_F16)
    add_compile_definitions(GGML_SYCL_F16)
endif()

if (GGML_SYCL_SUPPORT_XMX)
    add_compile_definitions(GGML_SYCL_SUPPORT_XMX)
endif()

if (GGML_SYCL_XMX_EMULATION)
    # xmx-compat.hpp: dpas and joint_matrix in software, so kernels run on devices without their XMX shape
    add_compile_definitions(GGML_SYCL_XMX_EMULATION)
endif()

option(GGML_SYCL_SCALAR_MMQ "Force scalar MMQ tile sizes (for B70 without XMX kernels)" OFF)
if (GGML_SYCL_SCALAR_MMQ)
    add_compile_definitions(GGML_SYCL_SCALAR_MMQ)
endif()

if (GGML_SYCL_TURBO_QUANT)
    add_compile_definitions(GGML_SYCL_TURBO_QUANT)
endif()

if (GGML_SYCL_TARGET STREQUAL "INTEL")
    add_compile_definitions(GGML_SYCL_WARP_SIZE=16)
    # With AOT the option goes to ocloc inside -options (see GGML_SYCL_DEVICE_ARCH below): a bare
    # -Xs hands it to ocloc as a command-line flag, which fails the device link.
    if ("${GGML_SYCL_DEVICE_ARCH_NORMALIZED}" STREQUAL "")
        target_link_options(ggml-sycl PRIVATE -Xs -ze-intel-greater-than-4GB-buffer-required)
    else()
        message(STATUS "spir64_gen AOT: -ze-intel-greater-than-4GB-buffer-required passed to ocloc")
    endif()

    # Link against Intel oneMKL
    if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set(SYCL_COMPILER ON)
    endif()
    find_package(MKL REQUIRED)
    set(GGML_SYCL_MKL_VERSION "${MKL_VERSION}" CACHE INTERNAL "Resolved MKL version for SBOM")
    target_link_libraries(ggml-sycl PRIVATE MKL::MKL_SYCL::BLAS)
else()
    # default for other target
    message(FATAL_ERROR "GGML_SYCL_TARGET is not supported")
    add_compile_definitions(GGML_SYCL_WARP_SIZE=32)
endif()

if (GGML_SYCL_GRAPH)
    message(STATUS "find GGML_SYCL_GRAPH")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_GRAPH)
endif()

if (GGML_SYCL_HOST_MEM_FALLBACK)
    message(STATUS "find GGML_SYCL_HOST_MEM_FALLBACK")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_HOST_MEM_FALLBACK)
endif()

# Resolve policy in the outer and nested configure; keep mixed-target images separate.
if (GGML_SYCL_XMX_GATHER_EFFECTIVE STREQUAL "OFF")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_NO_XMX_GATHER)
endif()
target_compile_definitions(ggml-sycl PRIVATE
    GGML_SYCL_XMX_GATHER_REQUESTED="${GGML_SYCL_XMX_GATHER}"
    GGML_SYCL_XMX_GATHER_EFFECTIVE="${GGML_SYCL_XMX_GATHER_EFFECTIVE}")

if (NOT "${GGML_SYCL_DEVICE_ARCH_NORMALIZED}" STREQUAL "")
    set(ggml_sycl_aot_arch "${GGML_SYCL_DEVICE_ARCH_NORMALIZED}")
    message(STATUS "GGML_SYCL_DEVICE_ARCH=${GGML_SYCL_DEVICE_ARCH} (AOT via spir64_gen)")
    # AOT (oneAPI 2026.2) ignores the grf_size<256> kernel property on ESIMD kernels and builds them
    # with 128 registers, which made the ESIMD MoE GEMM 1.7-3.9x slower than under JIT; SPMD kernels
    # keep honouring the property. A module-wide -doubleGRF also moves the ESIMD kernels that ask for
    # 128 to 256, and a server built with it hung on its first request, so IGC picks the size per
    # kernel from its register pressure instead (ESIMD kernels too; -ze-opt-large-grf-kernel does not
    # reach them).
    set(ggml_sycl_ocloc_options "-ze-intel-greater-than-4GB-buffer-required -ze-opt-enable-auto-large-GRF-mode")
    set(GGML_SYCL_AOT_BACKEND_OPTIONS "-device ${ggml_sycl_aot_arch} -options '${ggml_sycl_ocloc_options}'")
    target_compile_options(
        ggml-sycl PRIVATE
        -fsycl-targets=spir64_gen
        "SHELL:-Xsycl-target-backend=spir64_gen \"${GGML_SYCL_AOT_BACKEND_OPTIONS}\""
    )

    # Pass through parallel job (process) count for parallelising the
    # `llvm-foreach -- ocloc` invocation for compiling AOT device images.
    include(ProcessorCount)
    ProcessorCount(_ggml_sycl_nproc)
    if (_ggml_sycl_nproc LESS 1)
        set(_ggml_sycl_nproc 1)
    endif()
    set(GGML_SYCL_MAX_PARALLEL_LINK_JOBS ${_ggml_sycl_nproc} CACHE STRING
        "Parallel ocloc jobs for spir64_gen AOT device-image lowering")
    target_link_options(
        ggml-sycl PRIVATE
        -fsycl-targets=spir64_gen
        "SHELL:-Xsycl-target-backend=spir64_gen \"${GGML_SYCL_AOT_BACKEND_OPTIONS}\""
        -fsycl-max-parallel-link-jobs=${GGML_SYCL_MAX_PARALLEL_LINK_JOBS}
    )

    # The XMX dequant-GEMM tiles need the sub-group size of the target: 8 on Xe-HPG (DG2, ARL-H),
    # 16 on Xe-HPC and Xe2 or newer. ocloc fails on the other size, so build only the one that fits.
    # 0 (unknown name, mixed list, or no XMX) builds no XMX tile and the path stays off.
    function(ggml_sycl_xmx_sg arch output)
        set(_ggml_sycl_xmx_sg "")
        string(REPLACE "," ";" _ggml_sycl_archs "${arch}")
        foreach(_arch IN LISTS _ggml_sycl_archs)
            if (_arch MATCHES "^(dg2|acm|ats-m|arl-h|xe-hpg|12\\.5[567]\\.|12\\.74\\.)")
                set(_sg 8)
            elseif (_arch MATCHES "^(pvc|bmg|lnl|ptl|wcl|nvl|cri|xe2|xe3|xe-hpc|12\\.60\\.|20\\.|30\\.)")
                set(_sg 16)
            else()
                set(_sg 0)
            endif()
            if (_ggml_sycl_xmx_sg STREQUAL "" OR _ggml_sycl_xmx_sg EQUAL _sg)
                set(_ggml_sycl_xmx_sg ${_sg})
            else()
                set(_ggml_sycl_xmx_sg 0)
            endif()
        endforeach()
        set(${output} ${_ggml_sycl_xmx_sg} PARENT_SCOPE)
    endfunction()
    ggml_sycl_xmx_sg("${ggml_sycl_aot_arch}" _ggml_sycl_xmx_sg)
    message(STATUS "GGML_SYCL_DEVICE_ARCH: XMX dequant-GEMM sub-group size ${_ggml_sycl_xmx_sg} (0 = off)")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_XMX_AOT_SG=${_ggml_sycl_xmx_sg})
endif()

# Prelink only the gather unit for admitted targets; the backend's other kernels keep the full list.
if (NOT "${GGML_SYCL_DEVICE_ARCH_NORMALIZED}" STREQUAL "" AND NOT GGML_SYCL_XMX_GATHER_EFFECTIVE STREQUAL "OFF"
        AND NOT GGML_SYCL_XMX_GATHER_EFFECTIVE STREQUAL GGML_SYCL_DEVICE_ARCH_NORMALIZED)
    get_target_property(sycl_sources ggml-sycl SOURCES)
    list(REMOVE_ITEM sycl_sources "${CMAKE_CURRENT_SOURCE_DIR}/fused-gemm.cpp")
    set_property(TARGET ggml-sycl PROPERTY SOURCES "${sycl_sources}")
    add_library(ggml-sycl-gather OBJECT fused-gemm.cpp)
    set_target_properties(ggml-sycl-gather PROPERTIES POSITION_INDEPENDENT_CODE ON)
    get_target_property(sycl_vs_toolset ggml-sycl VS_PLATFORM_TOOLSET)
    if (sycl_vs_toolset)
        set_property(TARGET ggml-sycl-gather PROPERTY VS_PLATFORM_TOOLSET "${sycl_vs_toolset}")
    endif()
    foreach(prop COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES)
        set_property(TARGET ggml-sycl-gather PROPERTY ${prop} "$<TARGET_PROPERTY:ggml-sycl,${prop}>")
    endforeach()
    target_link_libraries(ggml-sycl-gather PRIVATE $<TARGET_PROPERTY:ggml-sycl,LINK_LIBRARIES>)
    ggml_sycl_xmx_sg("${GGML_SYCL_XMX_GATHER_EFFECTIVE}" gather_sg)
    target_compile_definitions(ggml-sycl-gather PRIVATE GGML_SYCL_XMX_GATHER_AOT_SG=${gather_sg})

    get_filename_component(sycl_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_program(SYCL_OFFLOAD_BUNDLER NAMES clang-offload-bundler
        HINTS "${sycl_compiler_dir}/compiler" "${sycl_compiler_dir}")
    if (NOT SYCL_OFFLOAD_BUNDLER)
        message(FATAL_ERROR "AOT XMX gather needs clang-offload-bundler beside the SYCL compiler")
    endif()
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -dumpmachine
        OUTPUT_VARIABLE sycl_host_triple OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE sycl_triple_result)
    if (NOT sycl_triple_result EQUAL 0 OR NOT sycl_host_triple)
        message(FATAL_ERROR "Could not determine the SYCL host triple")
    endif()
    if (CMAKE_CONFIGURATION_TYPES AND CMAKE_VERSION VERSION_LESS 3.20)
        message(FATAL_ERROR "Multi-config AOT XMX gather requires CMake 3.20 or newer")
    endif()
    set(gather_config_dir "${CMAKE_CURRENT_BINARY_DIR}")
    if (CMAKE_CONFIGURATION_TYPES)
        string(APPEND gather_config_dir "/$<CONFIG>")
    endif()
    set(gather_host "${gather_config_dir}/gather-host${CMAKE_CXX_OUTPUT_EXTENSION}")
    set(gather_device "${gather_config_dir}/gather-device${CMAKE_CXX_OUTPUT_EXTENSION}")
    set(gather_pic)
    if (NOT WIN32)
        set(gather_pic -fPIC)
    endif()
    add_custom_command(OUTPUT "${gather_host}" "${gather_device}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${gather_config_dir}"
        COMMAND "${SYCL_OFFLOAD_BUNDLER}" -unbundle -type=o "-targets=host-${sycl_host_triple}"
            "-input=$<TARGET_OBJECTS:ggml-sycl-gather>" "-output=${gather_host}"
        COMMAND "${CMAKE_CXX_COMPILER}" -fsycl ${gather_pic} -fsycl-targets=spir64_gen
            -fsycl-device-code-split=per_kernel -Xsycl-target-backend=spir64_gen
            "-device ${GGML_SYCL_XMX_GATHER_EFFECTIVE} -options '${ggml_sycl_ocloc_options}'" -fsycl-link
            $<TARGET_OBJECTS:ggml-sycl-gather> -o "${gather_device}"
        DEPENDS ggml-sycl-gather $<TARGET_OBJECTS:ggml-sycl-gather>
        VERBATIM COMMAND_EXPAND_LISTS)
    add_custom_target(ggml-sycl-gather-images DEPENDS "${gather_host}" "${gather_device}")
    add_dependencies(ggml-sycl ggml-sycl-gather-images)
    # Bypass a second device link; static archives must carry registration with the host entry points.
    get_target_property(sycl_library_type ggml-sycl TYPE)
    if (sycl_library_type STREQUAL "STATIC_LIBRARY")
        if (WIN32)
            message(FATAL_ERROR "Mixed-target static XMX gather needs ELF partial linking; use BUILD_SHARED_LIBS=ON, separate target packages, or GGML_SYCL_XMX_GATHER=OFF")
        endif()
        find_program(SYCL_OBJCOPY NAMES llvm-objcopy HINTS "${sycl_compiler_dir}/compiler" "${sycl_compiler_dir}")
        if (NOT SYCL_OBJCOPY)
            message(FATAL_ERROR "Mixed-target static XMX gather requires llvm-objcopy")
        endif()
        set(gather_combined "${gather_config_dir}/gather-combined${CMAKE_CXX_OUTPUT_EXTENSION}")
        add_custom_command(OUTPUT "${gather_combined}"
            BYPRODUCTS "${gather_config_dir}/gather-native${CMAKE_CXX_OUTPUT_EXTENSION}"
            COMMAND "${SYCL_OBJCOPY}" --rename-section=__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen=.rodata.ggml_sycl_gather
                "${gather_device}" "${gather_config_dir}/gather-native${CMAKE_CXX_OUTPUT_EXTENSION}"
            COMMAND "${CMAKE_CXX_COMPILER}" -r -nostdlib "${gather_host}"
                "${gather_config_dir}/gather-native${CMAKE_CXX_OUTPUT_EXTENSION}" -o "${gather_combined}"
            DEPENDS "${gather_host}" "${gather_device}" VERBATIM)
        target_sources(ggml-sycl PRIVATE "${gather_combined}")
    else()
        target_sources(ggml-sycl PRIVATE "${gather_host}")
        target_link_options(ggml-sycl PRIVATE "LINKER:${gather_device}")
        set_property(TARGET ggml-sycl APPEND PROPERTY LINK_DEPENDS "${gather_device}")
    endif()
endif()

if (LLAMA_BUILD_TESTS)
    add_executable(test-sycl-xmx-gather-stubs
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-xmx-gather-stubs.cpp fused-gemm.cpp)
    foreach(prop COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES)
        set_property(TARGET test-sycl-xmx-gather-stubs PROPERTY ${prop} "$<TARGET_PROPERTY:ggml-sycl,${prop}>")
    endforeach()
    get_target_property(sycl_vs_toolset ggml-sycl VS_PLATFORM_TOOLSET)
    if (sycl_vs_toolset)
        set_property(TARGET test-sycl-xmx-gather-stubs PROPERTY VS_PLATFORM_TOOLSET "${sycl_vs_toolset}")
    endif()
    target_compile_definitions(test-sycl-xmx-gather-stubs PRIVATE GGML_SYCL_NO_XMX_GATHER)
    get_target_property(stub_libraries ggml-sycl LINK_LIBRARIES)
    list(REMOVE_ITEM stub_libraries ggml-base)
    target_link_libraries(test-sycl-xmx-gather-stubs PRIVATE ${stub_libraries})
    get_target_property(stub_link_options ggml-sycl LINK_OPTIONS)
    list(REMOVE_ITEM stub_link_options "LINKER:${gather_device}")
    target_link_options(test-sycl-xmx-gather-stubs PRIVATE ${stub_link_options})
endif()

if (LLAMA_BUILD_TESTS AND DEFINED gather_device)
    add_executable(test-sycl-xmx-gather-images
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test-sycl-xmx-gather-images.cpp fused-gemm-esimd.cpp)
    if (DEFINED gather_combined)
        add_library(test-sycl-gather-archive STATIC "${gather_combined}")
        set_target_properties(test-sycl-gather-archive PROPERTIES LINKER_LANGUAGE CXX)
        target_link_libraries(test-sycl-xmx-gather-images PRIVATE test-sycl-gather-archive)
    else()
        target_sources(test-sycl-xmx-gather-images PRIVATE "${gather_host}")
        target_link_options(test-sycl-xmx-gather-images PRIVATE "LINKER:${gather_device}")
    endif()
    add_dependencies(test-sycl-xmx-gather-images ggml-sycl-gather-images)
    if (sycl_vs_toolset)
        set_property(TARGET test-sycl-xmx-gather-images PROPERTY VS_PLATFORM_TOOLSET "${sycl_vs_toolset}")
    endif()
    foreach(prop COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES)
        set_property(TARGET test-sycl-xmx-gather-images PROPERTY ${prop} "$<TARGET_PROPERTY:ggml-sycl,${prop}>")
    endforeach()
    target_link_libraries(test-sycl-xmx-gather-images PRIVATE ${stub_libraries})
    target_link_options(test-sycl-xmx-gather-images PRIVATE ${stub_link_options})
    set_property(TARGET test-sycl-xmx-gather-images APPEND PROPERTY LINK_DEPENDS "${gather_device}")
endif()
