set(TARGET llama-fission)

add_executable(${TARGET}
    main.cpp
    fission-prompts.h
    fission-verifier.h
    fission-client.h
)

target_include_directories(${TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/vendor
)

target_link_libraries(${TARGET} PRIVATE
    vendor::cpp-httplib
    ${CMAKE_THREAD_LIBS_INIT}
)

target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
