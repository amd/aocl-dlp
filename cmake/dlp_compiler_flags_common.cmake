#
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
# ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (
# INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
# OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
# EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#

# Test for specific ZnVer Flags using macros
include(CheckCCompilerFlag)
include(CheckCXXCompilerFlag)

# Function to check if a specific compiler flag is supported
# Parameters:
#   flag - The flag to test for support
#   variable - The variable to store the result in (will be set to TRUE/FALSE)
function(dlp_check_compiler_flag flag variable)
    # Strip the -march= prefix if present for the flag variable name
    string(REGEX REPLACE "^-march=" "" flag_name ${flag})
    string(REPLACE "+" "x" flag_name ${flag_name})
    string(REPLACE "-" "_" flag_name ${flag_name})
    string(TOUPPER ${flag_name} flag_name)

    # Check if the C compiler supports the flag
    set(c_var "C_SUPPORTS_${flag_name}")
    check_c_compiler_flag("${flag}" ${c_var})

    # Check if the C++ compiler supports the flag
    set(cxx_var "CXX_SUPPORTS_${flag_name}")
    check_cxx_compiler_flag("${flag}" ${cxx_var})

    # Flag is supported if both C and C++ compilers support it
    if(${c_var} AND ${cxx_var})
        set(${variable} TRUE PARENT_SCOPE)
    else()
        set(${variable} FALSE PARENT_SCOPE)
    endif()
endfunction()

# Internal helper: collect active AOCL-DLP sanitizer flags (if any) so atomic
# probes compile and link with the same sanitizer instrumentation as the library.
function(_dlp_get_active_sanitizer_flags out_var)
    set(_san_flags)
    if(DLP_ENABLE_ASAN)
        if(COMMAND dlp_get_asan_flags)
            dlp_get_asan_flags(_asan_flags)
            list(APPEND _san_flags ${_asan_flags})
        else()
            list(APPEND _san_flags -fsanitize=address)
        endif()
    endif()
    if(DLP_ENABLE_UBSAN)
        if(COMMAND dlp_get_ubsan_flags)
            dlp_get_ubsan_flags(_ubsan_flags)
            list(APPEND _san_flags ${_ubsan_flags})
        else()
            list(APPEND _san_flags -fsanitize=undefined)
        endif()
    endif()
    if(DLP_ENABLE_TSAN)
        list(APPEND _san_flags -fsanitize=thread)
    endif()
    set(${out_var} ${_san_flags} PARENT_SCOPE)
endfunction()

# Internal helper: determine whether language lang (C or CXX) is Clang with a
# GNU-like driver (honoring dlp_platform.cmake's variables when set, with a
# standalone fallback when this file is included directly).
function(_dlp_lang_is_gnu_clang lang out_var)
    set(_is_clang FALSE)
    if(lang STREQUAL "C")
        if(DLP_COMPILER_CLANG AND NOT MSVC)
            set(_is_clang TRUE)
        elseif(NOT DEFINED DLP_COMPILER_CLANG
               AND CMAKE_C_COMPILER_ID MATCHES "Clang"
               AND NOT MSVC)
            set(_is_clang TRUE)
        endif()
    elseif(lang STREQUAL "CXX")
        if(DLP_CXX_COMPILER_CLANG AND NOT MSVC)
            set(_is_clang TRUE)
        elseif(NOT DEFINED DLP_CXX_COMPILER_CLANG
               AND CMAKE_CXX_COMPILER_ID MATCHES "Clang"
               AND NOT MSVC)
            set(_is_clang TRUE)
        endif()
    endif()
    set(${out_var} ${_is_clang} PARENT_SCOPE)
endfunction()

# Internal helper: compile and link a single-file C or C++ probe as an
# executable without caching, honoring the active build configuration, active
# sanitizers, and any Clang DLP_GCC_TOOLCHAIN override (including paths with
# spaces).
function(_dlp_try_link_source lang src out_var)
    set(options "")
    set(oneValueArgs CONFIG DESCRIPTION OUTPUT_VARIABLE)
    set(multiValueArgs LINK_OPTIONS LINK_LIBRARIES)
    cmake_parse_arguments(PARSE_ARGV 3 _ARG "${options}" "${oneValueArgs}" "${multiValueArgs}")

    if(lang STREQUAL "C")
        set(_ext "c")
    elseif(lang STREQUAL "CXX")
        set(_ext "cxx")
    else()
        message(FATAL_ERROR "_dlp_try_link_source: unsupported language '${lang}'")
    endif()
    _dlp_lang_is_gnu_clang(${lang} _use_gcc_toolchain)

    # Force EXECUTABLE locally so the probe always exercises the linker even if
    # a toolchain file set CMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY, and
    # set CMAKE_TRY_COMPILE_CONFIGURATION explicitly so per-config flags apply.
    # On multi-config generators, also forward CMAKE_CONFIGURATION_TYPES so
    # custom configurations (e.g. Coverage) exist in the try_compile project.
    # Function scope shadows parent/cache values without mutating them.
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(_cmake_flags)
    if(DEFINED _ARG_CONFIG AND NOT "${_ARG_CONFIG}" STREQUAL "")
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${_ARG_CONFIG}")
        get_property(_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        if(_is_multi_config)
            list(APPEND _cmake_flags "-DCMAKE_CONFIGURATION_TYPES:STRING=${_ARG_CONFIG}")
        endif()
        string(TOUPPER "${_ARG_CONFIG}" _cfg_upper)
        if(CMAKE_EXE_LINKER_FLAGS_${_cfg_upper})
            list(APPEND _cmake_flags
                "-DCMAKE_EXE_LINKER_FLAGS_${_cfg_upper}:STRING=${CMAKE_EXE_LINKER_FLAGS_${_cfg_upper}}"
            )
        endif()
    else()
        set(CMAKE_TRY_COMPILE_CONFIGURATION "")
    endif()

    set(_try_args)
    set(_compile_flags_parts)
    set(_link_opts ${_ARG_LINK_OPTIONS})

    # Mirror dlp_clang_gcc_toolchain()'s per-language gating so mixed
    # CC=gcc/CXX=clang++ builds don't pass --gcc-install-dir to GCC.
    # Quote in COMPILE_DEFINITIONS so paths containing spaces are not split.
    if(DLP_GCC_TOOLCHAIN AND _use_gcc_toolchain)
        list(APPEND _compile_flags_parts "\"--gcc-install-dir=${DLP_GCC_TOOLCHAIN}\"")
        list(APPEND _link_opts "--gcc-install-dir=${DLP_GCC_TOOLCHAIN}")
    endif()

    # Propagate active sanitizer flags (which live on the dlp_compiler_flags
    # interface target rather than CMAKE_<LANG>_FLAGS).
    _dlp_get_active_sanitizer_flags(_san_flags)
    if(_san_flags)
        list(APPEND _compile_flags_parts ${_san_flags})
        list(APPEND _link_opts ${_san_flags})
    endif()

    if(_compile_flags_parts)
        string(JOIN " " _compile_flags_str ${_compile_flags_parts})
        list(APPEND _cmake_flags "-DCOMPILE_DEFINITIONS:STRING=${_compile_flags_str}")
    endif()
    if(_cmake_flags)
        list(APPEND _try_args CMAKE_FLAGS ${_cmake_flags})
    endif()
    if(_link_opts)
        list(APPEND _try_args LINK_OPTIONS ${_link_opts})
    endif()
    if(_ARG_LINK_LIBRARIES)
        list(APPEND _try_args LINK_LIBRARIES ${_ARG_LINK_LIBRARIES})
    endif()
    if(_ARG_DESCRIPTION)
        list(APPEND _try_args LOG_DESCRIPTION "${_ARG_DESCRIPTION}")
    endif()

    try_compile(_ok
        SOURCE_FROM_VAR "dlp_probe.${_ext}" src
        NO_CACHE
        ${_try_args}
        OUTPUT_VARIABLE _probe_output
    )
    set(${out_var} ${_ok} PARENT_SCOPE)
    if(_ARG_OUTPUT_VARIABLE)
        set(${_ARG_OUTPUT_VARIABLE} "${_probe_output}" PARENT_SCOPE)
    endif()
endfunction()

# Internal helper: create (once) and export the dlp_atomic_interface
# (AoclDlp::atomic) dependency target used by ${PROJECT_NAME}_static.
# In-tree consumers receive the resolved library via $<BUILD_INTERFACE:...>;
# installed consumers resolve AoclDlp::atomic via find_library in
# AoclDlpConfig.cmake so packages remain usable and relocatable even when
# libatomic lives in a nonstandard directory.
function(_dlp_ensure_atomic_interface)
    if(NOT TARGET dlp_atomic_interface)
        add_library(dlp_atomic_interface INTERFACE)
        add_library(dlp::atomic ALIAS dlp_atomic_interface)
        set_target_properties(dlp_atomic_interface PROPERTIES EXPORT_NAME atomic)
        install(TARGETS dlp_atomic_interface EXPORT AoclDlpTargets)
    endif()
endfunction()

# Internal helper: attach a resolved libatomic target (bare "atomic" or an
# absolute library path) onto the shared library and the exported static
# dependency interface target.
function(_dlp_link_libatomic_target lib)
    set(options PROPAGATE_GCC_TOOLCHAIN)
    set(oneValueArgs CONFIG)
    set(multiValueArgs "")
    cmake_parse_arguments(PARSE_ARGV 1 _ARG "${options}" "${oneValueArgs}" "${multiValueArgs}")

    _dlp_ensure_atomic_interface()

    if(DEFINED _ARG_CONFIG AND NOT "${_ARG_CONFIG}" STREQUAL "")
        target_link_libraries(${PROJECT_NAME} PRIVATE "$<$<CONFIG:${_ARG_CONFIG}>:${lib}>")
        target_link_libraries(dlp_atomic_interface INTERFACE
            "$<BUILD_INTERFACE:$<$<CONFIG:${_ARG_CONFIG}>:${lib}>>"
        )
        if(_ARG_PROPAGATE_GCC_TOOLCHAIN AND DLP_GCC_TOOLCHAIN)
            target_link_options(dlp_atomic_interface INTERFACE
                "$<BUILD_INTERFACE:$<$<AND:$<CONFIG:${_ARG_CONFIG}>,$<OR:$<LINK_LANG_AND_ID:C,Clang>,$<LINK_LANG_AND_ID:CXX,Clang>>>:--gcc-install-dir=${DLP_GCC_TOOLCHAIN}>>"
            )
        endif()
        target_link_libraries(${PROJECT_NAME}_static PRIVATE
            "$<$<CONFIG:${_ARG_CONFIG}>:$<TARGET_NAME:dlp_atomic_interface>>"
        )
    else()
        target_link_libraries(${PROJECT_NAME} PRIVATE "${lib}")
        target_link_libraries(dlp_atomic_interface INTERFACE
            "$<BUILD_INTERFACE:${lib}>"
        )
        if(_ARG_PROPAGATE_GCC_TOOLCHAIN AND DLP_GCC_TOOLCHAIN)
            target_link_options(dlp_atomic_interface INTERFACE
                "$<BUILD_INTERFACE:$<$<OR:$<LINK_LANG_AND_ID:C,Clang>,$<LINK_LANG_AND_ID:CXX,Clang>>:--gcc-install-dir=${DLP_GCC_TOOLCHAIN}>>"
            )
        endif()
        target_link_libraries(${PROJECT_NAME}_static PRIVATE dlp_atomic_interface)
    endif()
endfunction()

# Internal helper: query a compiler driver with -print-file-name for libatomic
# and return any resolved directories in out_var.
function(_dlp_query_compiler_libatomic_dirs lang out_var)
    set(options WITH_GCC_TOOLCHAIN)
    cmake_parse_arguments(PARSE_ARGV 2 _ARG "${options}" "" "")

    set(_dirs)
    set(_compiler "${CMAKE_${lang}_COMPILER}")
    if(_compiler)
        set(_cmd "${_compiler}")
        if(CMAKE_${lang}_COMPILER_ARG1)
            separate_arguments(_arg1 NATIVE_COMMAND "${CMAKE_${lang}_COMPILER_ARG1}")
            list(APPEND _cmd ${_arg1})
        endif()
        if(_ARG_WITH_GCC_TOOLCHAIN AND DLP_GCC_TOOLCHAIN)
            list(APPEND _cmd "--gcc-install-dir=${DLP_GCC_TOOLCHAIN}")
        endif()
        foreach(_libname IN ITEMS "libatomic.so" "libatomic.a" "libatomic.dll.a")
            execute_process(
                COMMAND ${_cmd} "-print-file-name=${_libname}"
                OUTPUT_VARIABLE _printed
                ERROR_QUIET
                RESULT_VARIABLE _rc
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            if(_rc EQUAL 0 AND IS_ABSOLUTE "${_printed}" AND EXISTS "${_printed}")
                get_filename_component(_printed_dir "${_printed}" DIRECTORY)
                list(APPEND _dirs "${_printed_dir}")
            endif()
        endforeach()
    endif()
    set(${out_var} ${_dirs} PARENT_SCOPE)
endfunction()

# Internal helper: locate libatomic via find_library (NO_CACHE). Prioritizes
# DLP_GCC_TOOLCHAIN (including Clang -print-file-name with --gcc-install-dir)
# and ENV LIBRARY_PATH ahead of implicit link dirs, and queries the compiler
# driver via -print-file-name when implicit dirs are unavailable (for example
# when CMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY skipped ABI link detection).
function(_dlp_find_libatomic_fallback out_var)
    set(_find_hints)
    _dlp_lang_is_gnu_clang(C _c_is_clang)
    _dlp_lang_is_gnu_clang(CXX _cxx_is_clang)
    if(DLP_GCC_TOOLCHAIN AND (_c_is_clang OR _cxx_is_clang))
        foreach(_lang IN ITEMS CXX C)
            _dlp_lang_is_gnu_clang(${_lang} _lang_is_clang)
            if(_lang_is_clang)
                _dlp_query_compiler_libatomic_dirs(${_lang} _tc_dirs WITH_GCC_TOOLCHAIN)
                list(APPEND _find_hints ${_tc_dirs})
            endif()
        endforeach()
        list(APPEND _find_hints
            "${DLP_GCC_TOOLCHAIN}"
            "${DLP_GCC_TOOLCHAIN}/../../../../lib64"
            "${DLP_GCC_TOOLCHAIN}/../../../../lib"
        )
    endif()
    list(APPEND _find_hints
        ENV LIBRARY_PATH
        ${CMAKE_C_IMPLICIT_LINK_DIRECTORIES}
        ${CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES}
    )

    # Query the compiler driver(s) for libatomic's directory when implicit link
    # directories are empty (e.g. STATIC_LIBRARY try-compile mode).
    if(NOT CMAKE_C_IMPLICIT_LINK_DIRECTORIES AND NOT CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
        foreach(_lang IN ITEMS CXX C)
            _dlp_lang_is_gnu_clang(${_lang} _lang_is_clang)
            if(DLP_GCC_TOOLCHAIN AND _lang_is_clang)
                _dlp_query_compiler_libatomic_dirs(${_lang} _drv_dirs WITH_GCC_TOOLCHAIN)
            else()
                _dlp_query_compiler_libatomic_dirs(${_lang} _drv_dirs)
            endif()
            list(APPEND _find_hints ${_drv_dirs})
        endforeach()
    endif()

    set(_found "_found-NOTFOUND")
    find_library(_found NAMES atomic
        HINTS ${_find_hints}
        NO_CACHE
    )
    set(${out_var} "${_found}" PARENT_SCOPE)
endfunction()

# Probe whether the active toolchain links AOCL-DLP's 1/4/8-byte atomic
# operations without libatomic. Only searches for and links libatomic when the
# compiler/flags/target actually emit out-of-line __atomic_* calls (for example
# under -fno-inline-atomics or on targets lacking native 64-bit atomics).
function(dlp_probe_and_link_libatomic missing_hint)
    # File-scope globals + argc inputs prevent the optimizer from eliminating
    # the atomic operations at -O3. Covers all 1/4/8-byte ops in dlp_compat.h
    # and std::atomic types used in AOCL-DLP.
    set(_c_atomic_src "
#include <stdint.h>
extern uint8_t          dlp_atomic_probe_u8;
extern volatile int32_t dlp_atomic_probe_i32;
extern volatile int64_t dlp_atomic_probe_i64;
uint8_t          dlp_atomic_probe_u8  = 0;
volatile int32_t dlp_atomic_probe_i32 = 0;
volatile int64_t dlp_atomic_probe_i64 = 0;
int main(int argc, char** argv) {
    (void)argv;
    uint8_t exp = (uint8_t)argc;
    uint8_t r1 = __atomic_load_n(&dlp_atomic_probe_u8, __ATOMIC_RELAXED);
    __atomic_store_n(&dlp_atomic_probe_u8, (uint8_t)(r1 + 1), __ATOMIC_RELEASE);
    __atomic_compare_exchange_n(&dlp_atomic_probe_u8, &exp, (uint8_t)(r1 + 1), 0,
                                __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    int32_t r4 = __atomic_load_n(&dlp_atomic_probe_i32, __ATOMIC_ACQUIRE);
    __atomic_store_n(&dlp_atomic_probe_i32, r4 + argc, __ATOMIC_RELEASE);
    int64_t r8 = __atomic_load_n(&dlp_atomic_probe_i64, __ATOMIC_ACQUIRE);
    __atomic_store_n(&dlp_atomic_probe_i64, r8 + argc, __ATOMIC_RELEASE);
    r8 = __atomic_add_fetch(&dlp_atomic_probe_i64, 1, __ATOMIC_ACQ_REL);
    r8 = __atomic_fetch_xor(&dlp_atomic_probe_i64, 1, __ATOMIC_RELEASE);
    return (int)(r1 + r4 + r8);
}
")

    set(_cxx_atomic_src "
#include <atomic>
#include <cstddef>
#include <cstdint>
extern std::atomic<bool>        dlp_atomic_probe_b;
extern std::atomic<void*>       dlp_atomic_probe_p;
extern std::atomic<std::size_t> dlp_atomic_probe_s;
extern std::atomic<int64_t>     dlp_atomic_probe_i;
std::atomic<bool>        dlp_atomic_probe_b{false};
std::atomic<void*>       dlp_atomic_probe_p{nullptr};
std::atomic<std::size_t> dlp_atomic_probe_s{0};
std::atomic<int64_t>     dlp_atomic_probe_i{0};
int main(int argc, char** argv) {
    dlp_atomic_probe_b.store(argc > 0, std::memory_order_release);
    bool b = dlp_atomic_probe_b.load(std::memory_order_acquire);
    dlp_atomic_probe_p.store(argv, std::memory_order_release);
    void* p = dlp_atomic_probe_p.load(std::memory_order_acquire);
    std::size_t s = dlp_atomic_probe_s.fetch_add(1, std::memory_order_acq_rel);
    int64_t i = dlp_atomic_probe_i.fetch_add(argc, std::memory_order_acq_rel);
    return (b && p != nullptr) ? static_cast<int>(s + static_cast<std::size_t>(i)) : 0;
}
")

    # Determine configurations to probe. Query GENERATOR_IS_MULTI_CONFIG rather
    # than checking CMAKE_CONFIGURATION_TYPES, since dlp_compiler_flags_linux.cmake
    # appends Coverage to CMAKE_CONFIGURATION_TYPES even on single-config generators.
    get_property(_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    set(_probe_configs)
    if(_is_multi_config)
        foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
            if(NOT "${_cfg}" STREQUAL "")
                list(APPEND _probe_configs "${_cfg}")
            endif()
        endforeach()
        if(_probe_configs)
            list(REMOVE_DUPLICATES _probe_configs)
        endif()
    elseif(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
        set(_probe_configs "${CMAKE_BUILD_TYPE}")
    endif()
    if(NOT _probe_configs)
        # Sentinel for a single unconfigured build (empty CMAKE_BUILD_TYPE).
        set(_probe_configs "<DEFAULT>")
    endif()

    # Probe once whether the compiler driver supports -fno-link-libatomic
    # (GCC 15+) so implicit -latomic_asneeded cannot hide real libatomic needs.
    list(GET _probe_configs 0 _first_cfg)
    if(_first_cfg STREQUAL "<DEFAULT>")
        set(_first_cfg_arg "")
    else()
        set(_first_cfg_arg "${_first_cfg}")
    endif()
    _dlp_try_link_source(C "int main(void) { return 0; }\n" _c_no_link_libatomic
        CONFIG "${_first_cfg_arg}"
        DESCRIPTION "Check C compiler supports -fno-link-libatomic"
        LINK_OPTIONS "-fno-link-libatomic"
    )
    _dlp_try_link_source(CXX "int main() { return 0; }\n" _cxx_no_link_libatomic
        CONFIG "${_first_cfg_arg}"
        DESCRIPTION "Check C++ compiler supports -fno-link-libatomic"
        LINK_OPTIONS "-fno-link-libatomic"
    )

    set(_c_no_link_opts)
    if(_c_no_link_libatomic)
        set(_c_no_link_opts LINK_OPTIONS "-fno-link-libatomic")
    endif()
    set(_cxx_no_link_opts)
    if(_cxx_no_link_libatomic)
        set(_cxx_no_link_opts LINK_OPTIONS "-fno-link-libatomic")
    endif()

    set(_searched_atomic_lib FALSE)
    set(_dlp_atomic_library "_dlp_atomic_library-NOTFOUND")
    set(_configs_needing_lib)
    set(_resolved_libs)
    set(_propagate_tc_flags)
    _dlp_lang_is_gnu_clang(C _c_is_clang)
    _dlp_lang_is_gnu_clang(CXX _cxx_is_clang)
    set(_clang_uses_gcc_toolchain FALSE)
    if(DLP_GCC_TOOLCHAIN AND (_c_is_clang OR _cxx_is_clang))
        set(_clang_uses_gcc_toolchain TRUE)
    endif()

    foreach(_cfg IN LISTS _probe_configs)
        if(_cfg STREQUAL "<DEFAULT>")
            set(_cfg_arg "")
            set(_cfg_label "")
            set(_cfg_desc_suffix "")
        else()
            set(_cfg_arg "${_cfg}")
            set(_cfg_label " for configuration '${_cfg}'")
            set(_cfg_desc_suffix ", config ${_cfg}")
        endif()

        _dlp_try_link_source(C "${_c_atomic_src}" _have_builtin_c
            CONFIG "${_cfg_arg}"
            DESCRIPTION "Check C atomic operations (built-in${_cfg_desc_suffix})"
            ${_c_no_link_opts}
            OUTPUT_VARIABLE _builtin_c_out
        )
        _dlp_try_link_source(CXX "${_cxx_atomic_src}" _have_builtin_cxx
            CONFIG "${_cfg_arg}"
            DESCRIPTION "Check C++ atomic operations (built-in${_cfg_desc_suffix})"
            ${_cxx_no_link_opts}
            OUTPUT_VARIABLE _builtin_cxx_out
        )
        if(_have_builtin_c AND _have_builtin_cxx)
            continue()
        endif()

        # Candidate list: try bare -latomic first when no DLP_GCC_TOOLCHAIN
        # override is active, then fall back to find_library. When
        # DLP_GCC_TOOLCHAIN is active for Clang, bare -latomic may succeed only
        # because --gcc-install-dir was passed to the probe; resolve and retain
        # the concrete library path first so in-tree static consumers without
        # --gcc-install-dir still link cleanly.
        set(_cfg_resolved "")
        set(_cfg_propagate_tc FALSE)
        set(_last_err "")

        if(_clang_uses_gcc_toolchain)
            set(_pass_order "PATH" "FLAG")
        else()
            set(_pass_order "FLAG" "PATH")
        endif()

        foreach(_pass IN LISTS _pass_order)
            if(_pass STREQUAL "FLAG")
                set(_cand_lib "atomic")
            else()
                if(NOT _searched_atomic_lib)
                    _dlp_find_libatomic_fallback(_dlp_atomic_library)
                    set(_searched_atomic_lib TRUE)
                endif()
                if(NOT _dlp_atomic_library)
                    continue()
                endif()
                set(_cand_lib "${_dlp_atomic_library}")
            endif()

            # The final shared library always links via the C++ driver, so the
            # C++ driver must always accept the candidate library. Only re-probe
            # C when the built-in C probe failed (avoids forcing -latomic onto a
            # mixed C compiler like icc that already has built-in atomics).
            _dlp_try_link_source(CXX "${_cxx_atomic_src}" _cand_cxx_ok
                CONFIG "${_cfg_arg}"
                DESCRIPTION "Check C++ atomic operations (with ${_cand_lib}${_cfg_desc_suffix})"
                ${_cxx_no_link_opts}
                LINK_LIBRARIES "${_cand_lib}"
                OUTPUT_VARIABLE _cand_cxx_out
            )
            set(_cand_c_ok TRUE)
            set(_cand_c_out "")
            if(_cand_cxx_ok AND NOT _have_builtin_c)
                _dlp_try_link_source(C "${_c_atomic_src}" _cand_c_ok
                    CONFIG "${_cfg_arg}"
                    DESCRIPTION "Check C atomic operations (with ${_cand_lib}${_cfg_desc_suffix})"
                    ${_c_no_link_opts}
                    LINK_LIBRARIES "${_cand_lib}"
                    OUTPUT_VARIABLE _cand_c_out
                )
            endif()

            if(_cand_cxx_ok AND _cand_c_ok)
                set(_cfg_resolved "${_cand_lib}")
                if(_pass STREQUAL "FLAG" AND _clang_uses_gcc_toolchain)
                    set(_cfg_propagate_tc TRUE)
                endif()
                break()
            endif()
            if(NOT _cand_cxx_ok)
                set(_last_err "${_cand_cxx_out}")
            else()
                set(_last_err "${_cand_c_out}")
            endif()
        endforeach()

        if(_cfg_resolved)
            list(APPEND _configs_needing_lib "${_cfg}")
            list(APPEND _resolved_libs "${_cfg_resolved}")
            list(APPEND _propagate_tc_flags "${_cfg_propagate_tc}")
            continue()
        endif()

        # Before blaming libatomic, verify that a trivial non-atomic program
        # compiles and links for the failing language(s) in this configuration.
        if(NOT _have_builtin_c)
            _dlp_try_link_source(C "int main(void) { return 0; }\n" _trivial_c_ok
                CONFIG "${_cfg_arg}"
                DESCRIPTION "Sanity-check C compile/link (trivial${_cfg_desc_suffix})"
                OUTPUT_VARIABLE _trivial_c_out
            )
            if(NOT _trivial_c_ok)
                message(FATAL_ERROR
                    "Atomic support probe failed to compile/link a trivial C program${_cfg_label}; "
                    "check your C compiler/linker flags and toolchain configuration "
                    "(this is not a libatomic failure).\n"
                    "Probe output:\n${_trivial_c_out}")
            endif()
        endif()
        if(NOT _have_builtin_cxx)
            _dlp_try_link_source(CXX "int main() { return 0; }\n" _trivial_cxx_ok
                CONFIG "${_cfg_arg}"
                DESCRIPTION "Sanity-check C++ compile/link (trivial${_cfg_desc_suffix})"
                OUTPUT_VARIABLE _trivial_cxx_out
            )
            if(NOT _trivial_cxx_ok)
                message(FATAL_ERROR
                    "Atomic support probe failed to compile/link a trivial C++ program${_cfg_label}; "
                    "check your C++ compiler/linker flags and toolchain configuration "
                    "(this is not a libatomic failure).\n"
                    "Probe output:\n${_trivial_cxx_out}")
            endif()
        endif()

        if(NOT _last_err)
            if(NOT _have_builtin_c)
                set(_last_err "${_builtin_c_out}")
            else()
                set(_last_err "${_builtin_cxx_out}")
            endif()
        endif()
        message(FATAL_ERROR
            "This toolchain/flags configuration requires libatomic for atomic operations${_cfg_label}, "
            "but a working libatomic was not found. ${missing_hint}\n"
            "Last probe output:\n${_last_err}")
    endforeach()

    if(NOT _configs_needing_lib)
        message(STATUS "Atomics: built-in lock-free support verified (libatomic not required)")
        return()
    endif()

    list(LENGTH _probe_configs _num_total_configs)
    list(LENGTH _configs_needing_lib _num_needed_configs)
    set(_unique_libs ${_resolved_libs})
    list(REMOVE_DUPLICATES _unique_libs)
    list(LENGTH _unique_libs _num_unique_libs)
    set(_unique_tc_flags ${_propagate_tc_flags})
    list(REMOVE_DUPLICATES _unique_tc_flags)
    list(LENGTH _unique_tc_flags _num_unique_tc_flags)

    if(NOT _is_multi_config
       OR (_num_needed_configs EQUAL _num_total_configs
           AND _num_unique_libs EQUAL 1
           AND _num_unique_tc_flags EQUAL 1))
        list(GET _unique_libs 0 _common_lib)
        list(GET _unique_tc_flags 0 _common_tc_flag)
        set(_link_opts)
        if(_common_tc_flag)
            list(APPEND _link_opts PROPAGATE_GCC_TOOLCHAIN)
        endif()
        _dlp_link_libatomic_target("${_common_lib}" ${_link_opts})
        if(_common_lib STREQUAL "atomic")
            message(STATUS "Atomics: linking with libatomic (-latomic)")
        else()
            message(STATUS "Atomics: linking with libatomic (${_common_lib})")
        endif()
    else()
        set(_summary_parts)
        math(EXPR _last_idx "${_num_needed_configs} - 1")
        foreach(_idx RANGE 0 ${_last_idx})
            list(GET _configs_needing_lib ${_idx} _cfg)
            list(GET _resolved_libs ${_idx} _lib)
            list(GET _propagate_tc_flags ${_idx} _tc_flag)
            set(_link_opts CONFIG "${_cfg}")
            if(_tc_flag)
                list(APPEND _link_opts PROPAGATE_GCC_TOOLCHAIN)
            endif()
            _dlp_link_libatomic_target("${_lib}" ${_link_opts})
            if(_lib STREQUAL "atomic")
                list(APPEND _summary_parts "${_cfg}:-latomic")
            else()
                list(APPEND _summary_parts "${_cfg}:${_lib}")
            endif()
        endforeach()
        string(JOIN ", " _summary_str ${_summary_parts})
        message(STATUS "Atomics: linking with libatomic per-config (${_summary_str})")
    endif()
endfunction()
