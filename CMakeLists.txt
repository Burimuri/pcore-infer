cmake_minimum_required(VERSION 3.16)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
project(pcore_infer LANGUAGES CXX)

include(FetchContent)
FetchContent_Declare(
    httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG v0.18.3
)
FetchContent_MakeAvailable(httplib)

# Optional GPU backends (macOS defaults to Metal with embedded shaders; Windows/Linux default to Vulkan)
if(APPLE)
    option(PCORE_ENABLE_VULKAN "Enable Vulkan iGPU/dGPU backend" OFF)
    option(PCORE_ENABLE_METAL  "Enable Apple Metal GPU backend" ON)
else()
    option(PCORE_ENABLE_VULKAN "Enable Vulkan iGPU/dGPU backend" ON)
    option(PCORE_ENABLE_METAL  "Enable Apple Metal GPU backend" OFF)
endif()
option(PCORE_ENABLE_CUDA   "Enable NVIDIA CUDA backend" OFF)
option(PCORE_ENABLE_AVX512 "Enable AVX-512 instructions on x86_64 CPUs" OFF)
option(PCORE_ENABLE_MTMD   "Enable multimodal vision support via llama.cpp mtmd" ON)

set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
if(PCORE_ENABLE_MTMD)
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
    set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
else()
    set(LLAMA_BUILD_MTMD OFF CACHE BOOL "" FORCE)
endif()
option(GGML_NATIVE "Optimise llama.cpp for the build machine" ON)
set(GGML_VULKAN ${PCORE_ENABLE_VULKAN} CACHE BOOL "" FORCE)
set(GGML_CUDA ${PCORE_ENABLE_CUDA} CACHE BOOL "" FORCE)
if(PCORE_ENABLE_AVX512)
    set(GGML_AVX512 ON CACHE BOOL "" FORCE)
endif()
if(APPLE)
    set(GGML_METAL ${PCORE_ENABLE_METAL} CACHE BOOL "" FORCE)
    set(GGML_METAL_EMBED_LIBRARY ${PCORE_ENABLE_METAL} CACHE BOOL "" FORCE)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    add_subdirectory(third_party/llama.cpp)
else()
    FetchContent_Declare(llama_cpp
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG v1.2.0
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(llama_cpp)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/O2 /fp:fast /W3 /utf-8)
else()
    add_compile_options(-O3 -ffast-math -Wall -Wextra)
endif()

# Embed web frontend files into a generated C++ header (no MSVC C2026 literal limits)
set(PCORE_WEB_ASSETS_HPP "${CMAKE_CURRENT_BINARY_DIR}/generated/web_assets.hpp")
add_custom_command(
    OUTPUT "${PCORE_WEB_ASSETS_HPP}"
    COMMAND ${CMAKE_COMMAND}
        "-DIN_HTML=${CMAKE_CURRENT_SOURCE_DIR}/web/index.html"
        "-DIN_CSS=${CMAKE_CURRENT_SOURCE_DIR}/web/styles.css"
        "-DIN_JS=${CMAKE_CURRENT_SOURCE_DIR}/web/app.js"
        "-DOUT_HPP=${PCORE_WEB_ASSETS_HPP}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web.cmake"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web.cmake"
        "${CMAKE_CURRENT_SOURCE_DIR}/web/index.html"
        "${CMAKE_CURRENT_SOURCE_DIR}/web/styles.css"
        "${CMAKE_CURRENT_SOURCE_DIR}/web/app.js"
    COMMENT "Embedding web assets into web_assets.hpp"
    VERBATIM
)

# 1. Endnutzer-Produkt (Web-UI, OpenAI-API, Hybrid-Orchestrierung)
add_executable(pcore-infer src/main.cpp "${PCORE_WEB_ASSETS_HPP}")
target_compile_features(pcore-infer PRIVATE cxx_std_20)
target_include_directories(pcore-infer PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(PCORE_ENABLE_MTMD)
    target_link_libraries(pcore-infer PRIVATE llama llama-common mtmd httplib::httplib)
    target_compile_definitions(pcore-infer PRIVATE PCORE_ENABLE_MTMD=1)
else()
    target_link_libraries(pcore-infer PRIVATE llama llama-common httplib::httplib)
endif()

if(WIN32)
    target_link_libraries(pcore-infer PRIVATE ws2_32)
endif()

# Real-model comparison; kept out of the default end-user build.
add_executable(pcore-chat-bench EXCLUDE_FROM_ALL src/bench_chat.cpp)
target_compile_features(pcore-chat-bench PRIVATE cxx_std_20)
target_link_libraries(pcore-chat-bench PRIVATE llama llama-common)

# 2. 100% eigene Zero-Dependency Engine (pcore-core)
add_executable(pcore-core src/core/main_core.cpp)
add_executable(pcore-core-test EXCLUDE_FROM_ALL src/test_core.cpp)
foreach(target pcore-core pcore-core-test)
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_include_directories(${target} PRIVATE src)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
        if(MSVC)
            if(PCORE_ENABLE_AVX512)
                target_compile_options(${target} PRIVATE /arch:AVX512)
            else()
                target_compile_options(${target} PRIVATE /arch:AVX2)
            endif()
        else()
            if(PCORE_ENABLE_AVX512)
                target_compile_options(${target} PRIVATE -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c)
            else()
                target_compile_options(${target} PRIVATE -mavx2 -mfma -mf16c)
            endif()
        endif()
    endif()
endforeach()
