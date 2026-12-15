# the engine: used by llama-schema-decision and by llama-server's /v1/decision endpoint
add_library(llama-schema-decision-engine STATIC schema-decision.cpp schema-decision.h)
target_include_directories(llama-schema-decision-engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(llama-schema-decision-engine PUBLIC llama-common)
target_compile_features(llama-schema-decision-engine PUBLIC cxx_std_17)
# llama-server links it into a shared library
set_target_properties(llama-schema-decision-engine PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(TARGET llama-schema-decision)
add_executable(${TARGET} schema-decision-cli.cpp)
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
target_link_libraries(${TARGET} PRIVATE llama-schema-decision-engine)

# tests; registered here because tests/ is configured before tools/
if (LLAMA_BUILD_TESTS AND NOT CMAKE_JS_VERSION)
    llama_build("${PROJECT_SOURCE_DIR}/tests/test-schema-decision.cpp" LINK llama-schema-decision-engine)
    llama_test(test-schema-decision NAME test-schema-decision-vocab LABEL "main behavior"
               ARGS --vocab "${PROJECT_SOURCE_DIR}/models")
    set_tests_properties(test-schema-decision-vocab PROPERTIES TIMEOUT 300)
    if (LLAMA_TEST_BASH AND TARGET test-llama-archs)
        add_dependencies(test-schema-decision test-llama-archs)
        llama_test_cmd(${LLAMA_TEST_BASH} NAME test-schema-decision LABEL "main behavior backend"
                       ARGS "${PROJECT_SOURCE_DIR}/tests/test-schema-decision.sh"
                            $<TARGET_FILE:test-llama-archs> $<TARGET_FILE:test-schema-decision>)
        set_tests_properties(test-schema-decision PROPERTIES TIMEOUT 900)
    endif()
endif()
