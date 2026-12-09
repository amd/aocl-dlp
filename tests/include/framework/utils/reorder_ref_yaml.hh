/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES ( INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 */

#pragma once

#include "aocl_dlp.h"

#include <ostream>
#include <string>
#include <vector>

namespace dlp { namespace testing { namespace utils {

    /**
     * @struct ReorderRefCase
     * @brief One expanded (dtype, k, n, order) case from
     * configs/reorder_ref_coverage.yaml, plus the blocking grid to sweep for
     * it.
     *
     * Produced by loadReorderRefCases(). Each YAML `dtypes` x `k` x `n` x
     * `orders` combination (subject to the set's size caps) becomes one
     * ReorderRefCase; NR/NC/KC blocking stays a vector so the test body can
     * still sweep and skip illegal combinations per-case.
     */
    struct ReorderRefCase
    {
        std::string                      set;
        std::string                      dtype;
        char                             order{};
        char                             trans{};
        md_t                             k{};
        md_t                             n{};
        md_t                             min_nr{};
        md_t                             k_factor{};
        std::vector<dlp_gemm_blocking_t> blocks;
    };

    /**
     * @brief gtest value-printer for ReorderRefCase (found via ADL from
     * dlp::testing::utils).
     */
    void PrintTo(const ReorderRefCase& c, std::ostream* os);

    /**
     * @brief Parse configs/reorder_ref_coverage.yaml (or any file following the
     * same `reorder_ref_tests` schema) and expand it into a flat list of
     * round-trip cases.
     *
     * @param path       Path to the YAML file.
     * @param f32_min_nr The f32 pack-B min_nr to use for every f32 entry.
     *                   f32's pack-B tile width is ISA-dependent (AVX2
     *                   YMM=8, AVX-512 ZMM=16), so the caller resolves it
     *                   (e.g. via dlp_get_packb_f32f32f32of32_min_NR()) and
     *                   passes it in here, rather than this framework-level
     *                   YAML utility linking against that kernel-internal
     *                   symbol itself. That keeps callers that only need
     *                   this utility (e.g. benchmarks, which link the main
     *                   library dynamically on Windows) from depending on a
     *                   non-exported internal symbol.
     * @return One ReorderRefCase per (dtype, k, n, order) combination that
     *         survives the set's `max_elems` / `col_major_max_elems` caps.
     *         Order (r/c) and trans (n/t) are accepted case-insensitively and
     *         normalized to lowercase. Omitted trans defaults to n.
     *
     * @throws std::runtime_error for missing required fields, empty or
     *         non-sequence lists, invalid order/trans values, or malformed
     *         set/dtype entries, or min_nr/k_factor values below 1 (including
     *         the caller-supplied f32_min_nr). Also throws if a non-f32
     *         entry omits `min_nr`, or a `f32` entry sets `min_nr` explicitly.
     *         YAML must not configure f32 min_nr itself, so a stale/incorrect
     *         value in the file can no longer silently diverge from
     *         `f32_min_nr`.
     */
    std::vector<ReorderRefCase> loadReorderRefCases(const std::string& path,
                                                    md_t f32_min_nr);

    /**
     * @brief Expand an in-memory YAML document using the same schema and
     * validation as loadReorderRefCases(), without accessing the filesystem.
     *
     * @param yaml        YAML document contents.
     * @param f32_min_nr  Caller-resolved f32 pack-B min_nr.
     * @param source_name Label used in schema-validation error messages.
     * @return Expanded cases, subject to the same size caps as the file API.
     * @throws std::runtime_error for the same schema errors as the file API.
     *         Invalid YAML syntax raises a yaml-cpp exception.
     */
    std::vector<ReorderRefCase> loadReorderRefCasesFromString(
        const std::string& yaml,
        md_t               f32_min_nr,
        const std::string& source_name);

}}} // namespace dlp::testing::utils
