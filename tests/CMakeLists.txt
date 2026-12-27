find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_build_chat_test)
    if (TARGET server-context AND NOT TARGET test-chat)
        llama_build_and_test(${PROJECT_SOURCE_DIR}/tests/test-chat.cpp LABEL behavior WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
        target_link_libraries(test-chat PRIVATE server-context)
        llama_test(test-chat NAME test-chat-utf8-repair ARGS --utf8-repair-only)
    endif()
    if (TARGET server-context AND NOT TARGET test-server-component)
        llama_build_and_test(${PROJECT_SOURCE_DIR}/tests/test-server-component.cpp LABEL behavior)
        target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
        target_link_libraries(test-server-component PRIVATE server-context)
    endif()
endfunction()

function(llama_build_mtmd_tests)
    if (TARGET mtmd)
        if (NOT TARGET test-mtmd-c-api)
            set(LLAMA_TEST_NAME test-mtmd-c-api)
            llama_build_and_test(${PROJECT_SOURCE_DIR}/tests/test-mtmd-c-api.c LABEL behavior LINK mtmd)
            unset(LLAMA_TEST_NAME)
        endif()

        if (NOT TARGET test-mtmd-impl)
            llama_build_and_test(${PROJECT_SOURCE_DIR}/tests/test-mtmd-impl.cpp LABEL behavior LINK mtmd llama-common)
        endif()
        if (NOT TARGET test-mtmd-model)
            llama_build_and_test(${PROJECT_SOURCE_DIR}/tests/test-mtmd-model.cpp LABEL "behavior backend" LINK mtmd)
        endif()
    endif()
endfunction()

llama_test_cmd(${CMAKE_COMMAND} NAME test-sycl-xmx-gather
               ARGS -P ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-xmx-gather.cmake)
llama_test_cmd(${CMAKE_COMMAND} NAME test-sycl-build-metadata
               ARGS -P ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-build-metadata.cmake)

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

llama_build_and_test(test-gdn-ingredient-replay.cpp LABEL "turbo")
llama_build_and_test(test-upstream-api-shims.cpp LABEL "main")
target_include_directories(test-upstream-api-shims PRIVATE ${PROJECT_SOURCE_DIR}/src)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp test-sampling-dist.cpp LABEL behavior)
    if (BUILD_SHARED_LIBS)
        llama_build_and_test(test-cpp-abi-client.cpp)
        target_link_libraries(test-cpp-abi-client PRIVATE ${CMAKE_DL_LIBS})
    endif()
    llama_build_and_test(test-drama3-rope.cpp LABEL behavior LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-speculative-cb.cpp    LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_chat_test()
    llama_build_and_test(test-common-json-const.cpp LABEL behavior)
    llama_build_and_test(test-imatrix-loader.cpp LABEL behavior)
    # TODO: disabled on loongarch64 because the ggml-ci node lacks Python 3.8
    if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
        llama_build_and_test(test-json-schema-to-grammar.cpp LABEL behavior WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        target_include_directories(test-json-schema-to-grammar PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    endif()

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_build_and_test(test-qwen4exp-mtp.cpp)
    llama_test(test-qwen4exp-mtp NAME test-qwen4exp-mtp-q8 ARGS --q8-kv)
    if (CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
        llama_test(test-qwen4exp-mtp NAME test-qwen4exp-mtp-release-sampling ARGS --release-sampling-fixtures)
    endif()
    if (GGML_SYCL AND NOT GGML_SYCL_SEPARATE_BUILD)
        llama_test(test-qwen4exp-mtp NAME test-qwen4exp-mtp-sycl-f16 LABEL sycl ARGS --backend SYCL0)
        llama_test(test-qwen4exp-mtp NAME test-qwen4exp-mtp-sycl-q8 LABEL sycl ARGS --backend SYCL0 --q8-kv)
        set_tests_properties(test-qwen4exp-mtp-sycl-f16 test-qwen4exp-mtp-sycl-q8
            PROPERTIES TIMEOUT 180 RESOURCE_LOCK sycl0)
    endif()
endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
if (LLAMA_SUBPROCESS)
    llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
endif()
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
target_compile_definitions(test-arg-parser PRIVATE LLAMA_DOWNLOAD_ENABLED=$<BOOL:${LLAMA_DOWNLOAD}>)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend quantize"  LINK llama)
if (TARGET cpp-httplib)
    llama_build_and_test(test-model-resolution.cpp LABEL behavior)
    # the test serves its repos from an httplib server, and the library links it privately
    target_link_libraries(test-model-resolution PRIVATE cpp-httplib)
endif()

llama_build_and_test(test-speculative-adaptive.cpp)
llama_build_and_test(test-mtp-export-policy.cpp)
llama_build_and_test(test-server-memory.cpp)
llama_build_and_test(test-speculative-cycle.cpp)
llama_build_and_test(test-speculative-logits.cpp ARGS --self-test)

find_package(Python3 QUIET COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
    llama_test_cmd(${Python3_EXECUTABLE} NAME test-spec-distribution-oracle LABEL python
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} ARGS -m unittest scripts.test_spec_distribution_oracle)
    if (EXISTS "${PROJECT_SOURCE_DIR}/scripts/test_collect_sbom.py")
        llama_test_cmd(${Python3_EXECUTABLE} NAME test-collect-sbom LABEL python
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} ARGS -m unittest scripts.test_collect_sbom)
    endif()
endif()

# Synthetic checks always run; absent GPU traces are explicitly skipped.
llama_build_and_test(test-spec-adaptive-curve.cpp)
set_tests_properties(test-spec-adaptive-curve PROPERTIES SKIP_RETURN_CODE 77)
llama_test(test-spec-adaptive-curve NAME test-spec-adaptive-curve-self-test ARGS --self-test)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

set(LLAMA_TEST_NAME test-backend-ops)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK ggml Threads::Threads)
# every test case must be registered from the file of its group
llama_test(test-backend-ops NAME test-backend-ops-groups ARGS --check-groups)
unset(LLAMA_TEST_NAME)
llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)
if (NOT LLAMA_USE_SYSTEM_GGML)
    llama_build(test-moe-cache.cpp)
    llama_test(test-moe-cache LABEL "main;backend")
    llama_test(test-moe-cache NAME test-moe-cache-invalidation ARGS --invalidation-only LABEL "main;backend")
    # The test exits 77 when no supported cache provider is present. ctest only treats that
    # as a skip when SKIP_RETURN_CODE says so; without it, every CPU-only
    # runner records the skip as a failure.
    set_tests_properties(test-moe-cache PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

llama_build_and_test(test-moe-cache-fit.cpp)

if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL AND NOT LLAMA_USE_SYSTEM_GGML)
    add_executable(test-sched-stream-ordered test-sched-stream-ordered.cpp)
    target_link_libraries(test-sched-stream-ordered PRIVATE ggml ggml-cpu)
    llama_test(test-sched-stream-ordered LABEL "main;backend")
    set_tests_properties(test-sched-stream-ordered PROPERTIES TIMEOUT 30 ENVIRONMENT "GGML_SCHED_COPY_SYNC=0")
    add_test(NAME test-sched-stream-ordered-default COMMAND ${CMAKE_COMMAND} -E env
        --unset=GGML_SCHED_COPY_SYNC $<TARGET_FILE:test-sched-stream-ordered> --expect-sync)
    add_test(NAME test-sched-stream-ordered-sync COMMAND ${CMAKE_COMMAND} -E env
        GGML_SCHED_COPY_SYNC=1 $<TARGET_FILE:test-sched-stream-ordered> --expect-sync)
    set_tests_properties(test-sched-stream-ordered-default test-sched-stream-ordered-sync
        PROPERTIES TIMEOUT 30 LABELS "main;backend")

    add_executable(test-sched-prefetch test-sched-prefetch.cpp)
    target_link_libraries(test-sched-prefetch PRIVATE ggml ggml-cpu)
    llama_test(test-sched-prefetch LABEL "main;backend")
    set_tests_properties(test-sched-prefetch PROPERTIES TIMEOUT 30)
endif()

llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_mtmd_tests()

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

# TurboQuant WHT round-trip test (links ggml turbo codec symbols via llama)
llama_build_and_test(test-turbo-quant.c LABEL "turbo")

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-buffer.cpp LABEL "behavior backend" LINK ggml)
    llama_build_and_test(test-backend-meta.cpp   LABEL "behavior backend" LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

find_program(LLAMA_TEST_BASH NAMES bash)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND LLAMA_TEST_BASH)
    llama_test_cmd(${LLAMA_TEST_BASH} NAME test-turbo-quality-gate ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-turbo-quality-gate.sh)
endif()

if (LLAMA_TEST_BASH AND TARGET test-llama-archs AND TARGET test-export-graph-ops)
    add_custom_target(
        test-turbo-attention-architectures
        DEPENDS test-llama-archs test-export-graph-ops
    )
    llama_test_cmd(
        ${LLAMA_TEST_BASH}
        NAME test-turbo-attention-architectures
        ARGS
            ${CMAKE_CURRENT_SOURCE_DIR}/test-turbo-attention-architectures.sh
            $<TARGET_FILE:test-llama-archs>
            $<TARGET_FILE:test-export-graph-ops>
    )
endif()

if (Python3_Interpreter_FOUND)
    add_test(NAME test-moe-trace-simulate
        COMMAND ${Python3_EXECUTABLE} -m unittest test_moe_trace_simulate
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test-moe-trace-simulate PROPERTIES LABELS "python" TIMEOUT 60)
endif()

if (LLAMA_TEST_BASH AND TARGET test-llama-archs)
    llama_build(test-moe-pack.cpp)
    llama_test_cmd(
        ${LLAMA_TEST_BASH}
        NAME test-moe-pack
        ARGS
            ${CMAKE_CURRENT_SOURCE_DIR}/test-moe-pack.sh
            $<TARGET_FILE:test-llama-archs>
            $<TARGET_FILE:test-moe-pack>
            # tools/ is configured after tests/, so the target is checked at generate time
            $<$<TARGET_EXISTS:llama-bench>:$<TARGET_FILE:llama-bench>>
    )
    set_tests_properties(test-moe-pack PROPERTIES TIMEOUT 300)
endif()

# Fork-specific TurboQuant and SYCL tests.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(P45A_DEPS bash jq timeout sha256sum ldd fuser git realpath stat grep hostname
        find cut sed sort tail env dirname mktemp rm mkdir ln cat chmod mv cp)
    foreach (P45A_DEP ${P45A_DEPS})
        find_program(P45A_TEST_${P45A_DEP} NAMES ${P45A_DEP})
    endforeach()
    set(P45A_FOUND TRUE)
    foreach (P45A_DEP ${P45A_DEPS})
        if (NOT P45A_TEST_${P45A_DEP})
            set(P45A_FOUND FALSE)
        endif()
    endforeach()
    if (P45A_FOUND)
        execute_process(
            COMMAND ${P45A_TEST_git} rev-parse --show-toplevel
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            OUTPUT_VARIABLE P45A_GIT_TOPLEVEL
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE P45A_GIT_TOPLEVEL_RESULT
        )
        get_filename_component(P45A_SOURCE_ROOT "${PROJECT_SOURCE_DIR}" REALPATH)
        if (P45A_GIT_TOPLEVEL_RESULT EQUAL 0)
            get_filename_component(P45A_GIT_ROOT "${P45A_GIT_TOPLEVEL}" REALPATH)
        endif()
        if (NOT P45A_GIT_TOPLEVEL_RESULT EQUAL 0 OR NOT P45A_GIT_ROOT STREQUAL P45A_SOURCE_ROOT)
            set(P45A_FOUND FALSE)
        endif()
    endif()
    if (P45A_FOUND)
        llama_test_cmd(
            ${P45A_TEST_bash}
            NAME test-validate-dense-turbo4-capacity
            WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-validate-dense-turbo4-capacity.sh
        )
    endif()
endif()


if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build(test-kv-cache-adaptive-mode.cpp)
    llama_test(test-kv-cache-adaptive-mode)
endif()

llama_build(test-turbo-innerq-runtime.cpp)
llama_test(test-turbo-innerq-runtime)

if (GGML_OPENVINO AND GGML_CPU AND NOT GGML_BACKEND_DL AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    find_package(OpenVINO REQUIRED COMPONENTS Runtime)
    add_executable(test-openvino-repeat test-openvino-repeat.cpp)
    target_include_directories(test-openvino-repeat PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-openvino-repeat PRIVATE ggml ggml-cpu ggml-openvino openvino::runtime)
    llama_test(test-openvino-repeat LABEL openvino)
endif()

if (GGML_SYCL AND NOT GGML_SYCL_SEPARATE_BUILD)
    add_executable(test-sycl-turbo test-sycl-turbo.cpp)
    target_link_libraries(test-sycl-turbo PRIVATE llama-common ggml-sycl)
    add_test(NAME test-sycl-turbo COMMAND test-sycl-turbo)

    add_executable(test-stress-context test-stress-context.cpp)
    target_link_libraries(test-stress-context PRIVATE llama-common ggml-sycl)
    add_test(NAME test-stress-context COMMAND test-stress-context)

    add_executable(test-sycl-fuzz test-sycl-fuzz.cpp)
    target_link_libraries(test-sycl-fuzz PRIVATE llama-common ggml-sycl)
    add_test(NAME test-sycl-fuzz COMMAND test-sycl-fuzz)

    add_executable(test-sycl-stress-deep test-sycl-stress-deep.cpp)
    target_link_libraries(test-sycl-stress-deep PRIVATE llama-common ggml-sycl)
    add_test(NAME test-sycl-stress-deep COMMAND test-sycl-stress-deep)

    # xe KMD runtime defaults: pure sysfs/env logic, no GPU needed (see the note below
    # about linking `ggml` explicitly for the include path). Linux only: the probe is a
    # stub elsewhere and the test builds a fake sysfs tree with symlinks.
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(test-sycl-xe-defaults test-sycl-xe-defaults.cpp)
        target_link_libraries(test-sycl-xe-defaults PRIVATE ggml ggml-sycl)
        target_include_directories(test-sycl-xe-defaults PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src)
        add_test(NAME test-sycl-xe-defaults COMMAND test-sycl-xe-defaults)
        set_property(TEST test-sycl-xe-defaults PROPERTY LABELS sycl)
    endif()

    add_executable(test-sycl-turbo-correctness test-sycl-turbo-correctness.cpp)
    target_link_libraries(test-sycl-turbo-correctness PRIVATE llama llama-common ggml-cpu ggml-sycl)
    add_test(NAME test-sycl-turbo-correctness COMMAND test-sycl-turbo-correctness)
    set_property(TEST test-sycl-turbo-correctness PROPERTY LABELS sycl)
    set_property(TEST test-sycl-turbo-correctness PROPERTY TIMEOUT 180)
    # Distinct multipliers catch both K/V tag mistakes and selection of the wrong V setting.
    set_property(TEST test-sycl-turbo-correctness PROPERTY ENVIRONMENT
                 "GGML_SYCL_TURBO_NORM_ALPHA_V=0.5;GGML_SYCL_TURBO4_NORM_ALPHA_V=2")
    # GGML_SYCL_FA_LARGE_GRF: the pure parse and launch decision, no GPU needed.
    add_executable(test-sycl-fa-large-grf test-sycl-fa-large-grf.cpp)
    target_link_libraries(test-sycl-fa-large-grf PRIVATE ggml ggml-sycl)
    target_include_directories(test-sycl-fa-large-grf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src)
    add_test(NAME test-sycl-fa-large-grf COMMAND test-sycl-fa-large-grf)
    set_property(TEST test-sycl-fa-large-grf PROPERTY LABELS sycl)
    add_executable(test-sycl-decode-fusions test-sycl-decode-fusions.cpp)
    target_link_libraries(test-sycl-decode-fusions PRIVATE ggml ggml-cpu ggml-sycl)
    add_test(NAME test-sycl-decode-fusions COMMAND test-sycl-decode-fusions)
    set_tests_properties(test-sycl-decode-fusions PROPERTIES LABELS sycl TIMEOUT 120 RESOURCE_LOCK sycl0)
    if (GGML_SYCL_FA_LARGE_GRF)
        # The oracle with the 256-GRF tile variants selected and the FA geometry profile on;
        # the wrapper requires the selection signal (a TILE prefill launch at grf=256, or the
        # per-device warning that the architecture has no 256-GRF mode), not just a green sweep.
        add_test(NAME test-sycl-turbo-correctness-large-grf
                 COMMAND ${CMAKE_COMMAND} -DORACLE=$<TARGET_FILE:test-sycl-turbo-correctness>
                         -P ${CMAKE_CURRENT_SOURCE_DIR}/check-sycl-fa-large-grf.cmake)
        set_property(TEST test-sycl-turbo-correctness-large-grf PROPERTY LABELS sycl)
        set_property(TEST test-sycl-turbo-correctness-large-grf PROPERTY TIMEOUT 660)
    endif()

    # NOTE: linking only ggml-sycl does NOT bring in ggml/include (that dir is exported PUBLIC
    # by the `ggml`/`ggml-base` targets only, see ggml/src/CMakeLists.txt); a test that links
    # ggml-sycl alone gets zero -I flags and silently falls through to the C compiler's system
    # include path. On this machine that resolves to an unrelated system-installed
    # llama.cpp-openvino package's stale /usr/include/ggml*.h instead of this tree's headers -
    # a silent ABI/declaration mismatch, not a build error, so every one of these targets must
    # also link `ggml` explicitly.
    add_executable(test-sycl-fusion-eligibility test-sycl-fusion-eligibility.cpp)
    # fusion.hpp pulls in <sycl/sycl.hpp> and <oneapi/mkl.hpp> via common.hpp/dpct/helper.hpp,
    # so this translation unit needs -fsycl and the MKL SYCL headers itself; linking against
    # ggml-sycl does not propagate its PRIVATE compile options/includes to consumers.
    target_compile_options(test-sycl-fusion-eligibility PRIVATE "-fsycl")
    target_link_options(test-sycl-fusion-eligibility PRIVATE "-fsycl")
    # common.hpp also reaches for the private ggml-impl.h (ggml/src, not the public ggml/include).
    target_include_directories(test-sycl-fusion-eligibility PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src)
    # common.hpp needs the same directory-scoped defines ggml/src/ggml-sycl/CMakeLists.txt sets
    # via add_compile_definitions() for its own translation units, which (being directory-scoped,
    # not target-scoped) do not reach this file's separate directory/target at all.
    if (GGML_SYCL_TARGET STREQUAL "INTEL")
        target_compile_definitions(test-sycl-fusion-eligibility PRIVATE GGML_SYCL_WARP_SIZE=16)
    endif()
    if (GGML_SYCL_F16)
        target_compile_definitions(test-sycl-fusion-eligibility PRIVATE GGML_SYCL_F16)
    endif()
    target_link_libraries(test-sycl-fusion-eligibility PRIVATE ggml ggml-sycl MKL::MKL_SYCL::BLAS)
    add_test(NAME test-sycl-fusion-eligibility COMMAND test-sycl-fusion-eligibility)
    set_property(TEST test-sycl-fusion-eligibility PROPERTY LABELS sycl)

    if (NOT GGML_SYCL_XMX_GATHER_EFFECTIVE STREQUAL "OFF")
        add_executable(test-sycl-grouped-gemm test-sycl-grouped-gemm.cpp)
        target_compile_options(test-sycl-grouped-gemm PRIVATE -fsycl)
        target_link_options(test-sycl-grouped-gemm PRIVATE -fsycl)
        target_compile_definitions(test-sycl-grouped-gemm PRIVATE GGML_SYCL_WARP_SIZE=16)
        if (GGML_SYCL_F16)
            target_compile_definitions(test-sycl-grouped-gemm PRIVATE GGML_SYCL_F16)
        endif()
        target_include_directories(test-sycl-grouped-gemm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src)
        target_link_libraries(test-sycl-grouped-gemm PRIVATE ggml ggml-sycl MKL::MKL_SYCL::BLAS)
        add_test(NAME test-sycl-grouped-gemm COMMAND test-sycl-grouped-gemm)
        set_tests_properties(test-sycl-grouped-gemm PROPERTIES LABELS sycl SKIP_RETURN_CODE 77 TIMEOUT 180 RESOURCE_LOCK sycl0)
    endif()

    add_executable(test-sycl-fattn-mkl-policy test-sycl-fattn-mkl-policy.cpp)
    target_include_directories(test-sycl-fattn-mkl-policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-sycl)
    target_link_libraries(test-sycl-fattn-mkl-policy PRIVATE ggml ggml-sycl)
    add_test(NAME test-sycl-fattn-mkl-policy COMMAND test-sycl-fattn-mkl-policy)
    set_property(TEST test-sycl-fattn-mkl-policy PROPERTY LABELS sycl)

    add_executable(test-sycl-status-propagation test-sycl-status-propagation.cpp)
    target_link_libraries(test-sycl-status-propagation PRIVATE ggml ggml-sycl)
    add_test(NAME test-sycl-status-propagation COMMAND test-sycl-status-propagation)
    set_property(TEST test-sycl-status-propagation PROPERTY LABELS sycl)

    add_executable(test-sycl-graph-update-guard test-sycl-graph-update-guard.cpp)
    target_include_directories(test-sycl-graph-update-guard PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-sycl)
    target_link_libraries(test-sycl-graph-update-guard PRIVATE ggml ggml-sycl)
    add_test(NAME test-sycl-graph-update-guard COMMAND test-sycl-graph-update-guard)
    set_property(TEST test-sycl-graph-update-guard PROPERTY LABELS sycl)

    add_executable(test-sycl-persistent-cache-guard test-sycl-persistent-cache-guard.cpp)
    target_include_directories(test-sycl-persistent-cache-guard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src)
    target_link_libraries(test-sycl-persistent-cache-guard PRIVATE ggml ggml-sycl)
    add_test(NAME test-sycl-persistent-cache-guard COMMAND test-sycl-persistent-cache-guard)
    set_property(TEST test-sycl-persistent-cache-guard PROPERTY LABELS sycl)

    # scheduler refuses an in-place op assigned to a backend that cannot reach its destination
    add_executable(test-sycl-sched-inplace-guard test-sycl-sched-inplace-guard.cpp)
    target_link_libraries(test-sycl-sched-inplace-guard PRIVATE ggml ggml-sycl)
    add_test(NAME test-sycl-sched-inplace-guard COMMAND test-sycl-sched-inplace-guard)
    set_property(TEST test-sycl-sched-inplace-guard PROPERTY LABELS sycl)

    # DSV4 rollback bookkeeping under a graph failure reported asynchronously:
    # needs a SYCL device for the injection and the generated DSV4 test model.
    if (DEFINED MODEL_DIR)
        add_executable(test-dsv4-async-failure test-dsv4-async-failure.cpp)
        target_link_libraries(test-dsv4-async-failure PRIVATE llama ggml ggml-sycl)
        add_test(NAME test-dsv4-async-failure COMMAND test-dsv4-async-failure -m "${MODEL_DIR}/deepseek4-moe.gguf")
        set_tests_properties(test-dsv4-async-failure PROPERTIES LABELS sycl FIXTURES_REQUIRED generate-models)
    endif()
endif()

if (TARGET test-sycl-xmx-gather-stubs)
    add_test(NAME test-sycl-xmx-gather-stubs COMMAND test-sycl-xmx-gather-stubs)
    set_tests_properties(test-sycl-xmx-gather-stubs PROPERTIES LABELS "sycl-build" TIMEOUT 30)
endif()

if (TARGET test-sycl-xmx-gather-images)
    add_test(NAME test-sycl-xmx-gather-images COMMAND test-sycl-xmx-gather-images)
    set_tests_properties(test-sycl-xmx-gather-images PROPERTIES LABELS "sycl-build" TIMEOUT 30)
endif()

# Deliberately separate build: synthetic consumer hooks are absent by default.
option(LLAMA_TEST_SPEC_CONSUMER "Build synthetic P06 executable consumer fixtures" OFF)
if (LLAMA_TEST_SPEC_CONSUMER)
    if (NOT UNIX OR NOT TARGET test-qwen4exp-mtp)
        message(FATAL_ERROR "P06 consumer fixtures require POSIX and the existing Qwen4Exp generator")
    endif()
    if (NOT LLAMA_BUILD_SERVER OR NOT LLAMA_BUILD_EXAMPLES OR NOT LLAMA_BUILD_TOOLS)
        message(FATAL_ERROR "P06 consumer fixtures require server, tools and examples")
    endif()
    if (GGML_SYCL OR GGML_VULKAN OR GGML_OPENVINO)
        message(FATAL_ERROR "P06 synthetic consumer fixtures require a CPU-only build")
    endif()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    target_compile_definitions(llama-common PUBLIC LLAMA_TEST_SPEC_CONSUMER)
    add_test(NAME test-speculative-consumers
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test-speculative-consumers.py
            --generator $<TARGET_FILE:test-qwen4exp-mtp>
            --server $<TARGET_FILE:llama-server>
            --simple $<TARGET_FILE:llama-speculative-simple>
            --output ${CMAKE_CURRENT_BINARY_DIR}/p06-consumer-evidence)
    set_tests_properties(test-speculative-consumers PROPERTIES TIMEOUT 600 LABELS "main;synthetic")
endif()
