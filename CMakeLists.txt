cmake_minimum_required(VERSION 3.20)
project(spectral_stream_cpp VERSION 13.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SPECTRAL_ENABLE_VULKAN "Enable RDNA 2 Vulkan 1.3 compute backend" OFF)
option(SPECTRAL_ENABLE_AVX2 "Enable x86-64 AVX2/FMA/BMI2/F16C SIMD flags" ON)
option(SPECTRAL_ENABLE_LTO "Enable Link-Time Optimization (-flto=auto) for Release builds" OFF)
option(SPECTRAL_TUNE_ZNVER1 "Tune AVX2 scheduling for AMD Zen+ (Ryzen 7 2700X)" OFF)
set(SPECTRAL_SANITIZER "none" CACHE STRING "Sanitizer preset: none, asan_ubsan, tsan")
set_property(CACHE SPECTRAL_SANITIZER PROPERTY STRINGS none asan_ubsan tsan)

add_library(spectral_headers INTERFACE)
target_include_directories(spectral_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(spectral_headers INTERFACE
    -fno-math-errno -fno-trapping-math
    -Wall -Wextra -Wpedantic -Werror
)
if(SPECTRAL_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    target_compile_options(spectral_headers INTERFACE -mavx2 -mfma -mbmi2 -mf16c)
    if(SPECTRAL_TUNE_ZNVER1)
        target_compile_options(spectral_headers INTERFACE -mtune=znver1)
    endif()
endif()

if(SPECTRAL_SANITIZER STREQUAL "asan_ubsan")
    target_compile_options(spectral_headers INTERFACE
        -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all
        $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>
    )
    target_link_options(spectral_headers INTERFACE
        -fsanitize=address,undefined -fno-sanitize-recover=all
    )
elseif(SPECTRAL_SANITIZER STREQUAL "tsan")
    target_compile_options(spectral_headers INTERFACE
        -O1 -g -fno-omit-frame-pointer -fsanitize=thread
    )
    target_link_options(spectral_headers INTERFACE
        -fsanitize=thread
    )
else()
    target_compile_options(spectral_headers INTERFACE -O3)
    if(SPECTRAL_ENABLE_LTO)
        target_compile_options(spectral_headers INTERFACE -flto=auto)
        target_link_options(spectral_headers INTERFACE -flto=auto)
    endif()
endif()

find_package(Threads REQUIRED)
target_link_libraries(spectral_headers INTERFACE Threads::Threads)

if(SPECTRAL_ENABLE_VULKAN)
    find_package(Vulkan REQUIRED)
    target_compile_definitions(spectral_headers INTERFACE SPECTRAL_HAS_VULKAN=1)
    target_link_libraries(spectral_headers INTERFACE Vulkan::Vulkan)
endif()

# ============================================================================
# Phase 3 RDNA 2 (gfx1032) Vulkan 1.3 SPIR-V Compute Shader Compilation Pipeline
#   - Uses glslc (--target-env=vulkan1.3 -O) or falls back to glslangValidator
#     (-V --target-env vulkan1.3) to compile all 22 wired shaders/*.comp into
#     ${CMAKE_BINARY_DIR}/shaders/<name>.spv (1-to-1 with vk_rdna2_ctx.hpp).
# ============================================================================
function(compile_glsl_shaders target_name)
    find_program(SPECTRAL_GLSLC glslc HINTS "$ENV{VULKAN_SDK}/bin")
    find_program(SPECTRAL_GLSLANG glslangValidator HINTS "$ENV{VULKAN_SDK}/bin")

    if(NOT SPECTRAL_GLSLC AND NOT SPECTRAL_GLSLANG)
        if(SPECTRAL_ENABLE_VULKAN)
            message(FATAL_ERROR "Neither glslc nor glslangValidator found; required when SPECTRAL_ENABLE_VULKAN=ON")
        else()
            message(STATUS "SPIR-V compiler (glslc / glslangValidator) not found; skipping ${target_name}")
            return()
        endif()
    endif()

    set(shader_out_dir "${CMAKE_BINARY_DIR}/shaders")
    file(MAKE_DIRECTORY "${shader_out_dir}")
    set(spv_outputs "")

    foreach(shader_rel ${ARGN})
        set(src_path "${CMAKE_CURRENT_SOURCE_DIR}/${shader_rel}")
        get_filename_component(shader_stem "${shader_rel}" NAME_WE)
        set(dst_path "${shader_out_dir}/${shader_stem}.spv")

        if(SPECTRAL_GLSLC)
            add_custom_command(
                OUTPUT "${dst_path}"
                COMMAND "${SPECTRAL_GLSLC}" --target-env=vulkan1.3 -O "${src_path}" -o "${dst_path}"
                DEPENDS "${src_path}"
                COMMENT "Compiling SPIR-V (glslc): ${shader_rel} -> shaders/${shader_stem}.spv"
                VERBATIM
            )
        else()
            add_custom_command(
                OUTPUT "${dst_path}"
                COMMAND "${SPECTRAL_GLSLANG}" -V --target-env vulkan1.3 "${src_path}" -o "${dst_path}"
                DEPENDS "${src_path}"
                COMMENT "Compiling SPIR-V (glslangValidator): ${shader_rel} -> shaders/${shader_stem}.spv"
                VERBATIM
            )
        endif()
        list(APPEND spv_outputs "${dst_path}")
    endforeach()

    add_custom_target(${target_name} ALL DEPENDS ${spv_outputs})
endfunction()

set(SPECTRAL_WIRED_SHADERS
    shaders/butterfly_orbit_cptc_gemv.comp
    shaders/cptc_trellis_gemv.comp
    shaders/csa2_fp4_attn.comp
    shaders/engram_conv_gate.comp
    shaders/gkp_clifford_moe_v11.comp
    shaders/iq4_nl_gemv.comp
    shaders/kv_polar2_attn.comp
    shaders/leech24_gemv.comp
    shaders/littlebit2_joint_itq_gemv.comp
    shaders/mega_mhc.comp
    shaders/mhc_sinkhorn.comp
    shaders/mla_absorbed_decode.comp
    shaders/mpo2_contract_gemv.comp
    shaders/mxfp4_gemv.comp
    shaders/plasma_sherry_gemv.comp
    shaders/qaw_unified_gemv.comp
    shaders/qawm_moe_swiglu_fused.comp
    shaders/rms_rht_fused.comp
    shaders/rmsnorm_fused.comp
    shaders/tied_embed_lmhead.comp
    shaders/tiled_sherry_gemv.comp
    shaders/usla_v2_floquet_kuramoto.comp
)
compile_glsl_shaders(spectral_shaders ${SPECTRAL_WIRED_SHADERS})

# Raw Linux <linux/io_uring.h> syscalls are used directly in nvme_uring_slab.hpp (zero external -luring dependency)

function(add_spectral_bin name src)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE spectral_headers)
endfunction()

# All 14 unified C++20 v13.0 binaries (+ optional Z3 formal verifier below)
add_spectral_bin(spectral           src/spectral_cli.cpp)
add_spectral_bin(spectral-bake      src/bake/spectral_bake.cpp)
add_spectral_bin(spectral-serve     src/serve/spectral_serve.cpp)
add_spectral_bin(spectral-bench     src/bench/spectral_bench.cpp)
add_spectral_bin(spectral-e2e       src/bench/spectral_e2e_toks.cpp)
add_spectral_bin(spectral-2000x     src/bench/spectral_2000x_proof.cpp)
add_spectral_bin(spectral-eval      src/eval/spectral_eval.cpp)
add_spectral_bin(spectral-dial      src/eval/spectral_deepseek_dial.cpp)
add_spectral_bin(spectral-sim       src/sim/spectral_sim.cpp)
add_spectral_bin(spectral-finetune  src/train/spectral_finetune.cpp)
add_spectral_bin(spectral-heal      src/train/spectral_heal.cpp)
add_spectral_bin(spectral-probe-moe src/tools/spectral_probe_moe.cpp)
add_spectral_bin(spectral-loop      src/train/spectral_loop.cpp)
add_spectral_bin(micro_rd_harness   benchmarks/micro_rd_harness/micro_rd_harness.cpp)
add_spectral_bin(test_all            tests/test_all.cpp)
add_spectral_bin(test_e2e_subprocess tests/test_e2e_subprocess.cpp)

# Optional formal Z3 SMT verifier (built automatically when libz3-dev is present)
find_path(SPECTRAL_Z3_INCLUDE_DIR z3++.h)
find_library(SPECTRAL_Z3_LIBRARY z3)
if(SPECTRAL_Z3_INCLUDE_DIR AND SPECTRAL_Z3_LIBRARY)
    add_spectral_bin(spectral-z3-verify src/tools/spectral_z3_verify.cpp)
    target_include_directories(spectral-z3-verify PRIVATE ${SPECTRAL_Z3_INCLUDE_DIR})
    target_link_libraries(spectral-z3-verify PRIVATE ${SPECTRAL_Z3_LIBRARY})
endif()

enable_testing()
add_test(NAME test_all COMMAND test_all WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME ks_gate_fast COMMAND micro_rd_harness --ablation --ks-gate WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(
    NAME cpg_ricci_audit
    COMMAND spectral-eval --kg-gnn --cpg-audit --glsl-abi
            --repo ${CMAKE_CURRENT_SOURCE_DIR}
            --out ${CMAKE_CURRENT_BINARY_DIR}/kg_v13.json
            --out-audit ${CMAKE_CURRENT_BINARY_DIR}/cpg_audit_v13.json
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(
    NAME pentad_readiness_and_mutation
    COMMAND spectral-eval --pentad --mutation-bench
            --repo ${CMAKE_CURRENT_SOURCE_DIR}
            --model-config ${CMAKE_CURRENT_SOURCE_DIR}/configs/models/deepseek_v41_flash.json
            --vram-budget-mb 2304
            --out-pentad ${CMAKE_CURRENT_BINARY_DIR}/pentad_readiness_v14.json
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
if(TARGET spectral-z3-verify)
    add_test(NAME z3_formal_verify COMMAND spectral-z3-verify)
endif()
add_test(
    NAME hygiene_zero_python
    COMMAND /bin/sh -c "test $(find \"${CMAKE_CURRENT_SOURCE_DIR}\" -name '*.py' | wc -l) -eq 0"
)
add_test(
    NAME hygiene_single_hsum
    COMMAND /bin/sh -c "test $(grep -rn 'inline float hsum256' \"${CMAKE_CURRENT_SOURCE_DIR}/include/spectral/\" | wc -l) -eq 1"
)
add_test(
    NAME hygiene_single_crc32c
    COMMAND /bin/sh -c "test $(grep -rn --exclude-dir=eval '0x82F63B78u' \"${CMAKE_CURRENT_SOURCE_DIR}/include/spectral/\" | wc -l) -eq 1"
)
add_test(
    NAME e2e_subprocess_pipeline
    COMMAND test_e2e_subprocess ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(
    NAME colab_bundle_export_contract
    COMMAND /usr/bin/env bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/export_colab_bundle.sh" /tmp/spectral_ctest_bundle
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_custom_target(
    export-colab-bundle
    COMMAND /usr/bin/env bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/export_colab_bundle.sh"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Exporting clean Spectral-Stream-CPP v13.1 zip (minus .git/ and build/) + plain .ipynb to ~/Documents"
)
