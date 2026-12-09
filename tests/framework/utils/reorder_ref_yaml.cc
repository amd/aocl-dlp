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

#include "framework/utils/reorder_ref_yaml.hh"

#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace dlp { namespace testing { namespace utils {

    void PrintTo(const ReorderRefCase& c, std::ostream* os)
    {
        *os << c.set << " " << c.dtype << " k=" << c.k << " n=" << c.n
            << " order=" << c.order << " trans=" << c.trans;
    }

    namespace {

        YAML::Node requiredSequence(const YAML::Node&  node,
                                    const std::string& key,
                                    const std::string& context)
        {
            const auto value = node[key];
            if (!value || !value.IsSequence() || value.size() == 0) {
                throw std::runtime_error(context + ": '" + key
                                         + "' must be a non-empty sequence");
            }
            return value;
        }

        std::string requiredString(const YAML::Node&  node,
                                   const std::string& key,
                                   const std::string& context)
        {
            const auto value = node[key];
            if (!value || !value.IsScalar()
                || value.as<std::string>().empty()) {
                throw std::runtime_error(context + ": '" + key
                                         + "' must be a non-empty scalar");
            }
            return value.as<std::string>();
        }

        char parseFlag(const YAML::Node&  node,
                       const std::string& key,
                       char               first,
                       char               second,
                       const std::string& context)
        {
            if (node.IsScalar()) {
                const auto value = node.as<std::string>();
                if (value.size() == 1) {
                    const char c = value[0];
                    if (c == first || c == first - 'a' + 'A') {
                        return first;
                    }
                    if (c == second || c == second - 'a' + 'A') {
                        return second;
                    }
                }
            }
            throw std::runtime_error(context + ": '" + key + "' must be '"
                                     + first + "' or '" + second
                                     + "' (case-insensitive)");
        }

        std::vector<md_t> asMdList(const YAML::Node& node)
        {
            std::vector<md_t> out;
            for (const auto& v : node) {
                out.push_back((md_t)v.as<int64_t>());
            }
            return out;
        }

        std::vector<ReorderRefCase> parseReorderRefCases(
            const YAML::Node&  root,
            md_t               f32_min_nr,
            const std::string& source_name)
        {
            if (!root.IsMap() || !root["reorder_ref_tests"]
                || !root["reorder_ref_tests"].IsSequence()) {
                throw std::runtime_error("reorder_ref_tests missing in "
                                         + source_name);
            }
            const auto sets =
                requiredSequence(root, "reorder_ref_tests", source_name);

            std::vector<ReorderRefCase> out;
            for (const auto& set : sets) {
                const std::string entry_context =
                    "reorder_ref_tests entry (" + source_name + ")";
                if (!set.IsMap()) {
                    throw std::runtime_error(entry_context
                                             + ": expected a map");
                }
                const auto name = requiredString(set, "name", entry_context);
                const std::string context = "reorder_ref_tests set '" + name
                                            + "' (" + source_name + ")";
                const char trans =
                    set["trans"]
                        ? parseFlag(set["trans"], "trans", 'n', 't', context)
                        : 'n';
                const uint64_t max_elems = set["max_elems"]
                                               ? set["max_elems"].as<uint64_t>()
                                               : 4000000ull;
                const uint64_t col_cap =
                    set["col_major_max_elems"]
                        ? set["col_major_max_elems"].as<uint64_t>()
                        : 65536ull;

                std::vector<char> orders;
                for (const auto& o : requiredSequence(set, "orders", context)) {
                    orders.push_back(parseFlag(o, "orders", 'r', 'c', context));
                }

                const auto ks  = asMdList(requiredSequence(set, "k", context));
                const auto ns  = asMdList(requiredSequence(set, "n", context));
                const auto nrs = asMdList(requiredSequence(set, "nr", context));
                const auto nc_mul =
                    asMdList(requiredSequence(set, "nc_mul", context));
                const auto kcs = asMdList(requiredSequence(set, "kc", context));
                const auto dtypes = requiredSequence(set, "dtypes", context);

                std::vector<dlp_gemm_blocking_t> blocks;
                for (md_t nr : nrs) {
                    for (md_t mul : nc_mul) {
                        for (md_t kc : kcs) {
                            blocks.push_back({ 0, nr, 0, nr * mul, kc });
                        }
                    }
                }

                for (const auto& dt : dtypes) {
                    if (!dt.IsMap()) {
                        throw std::runtime_error(
                            context + ": 'dtypes' entries must be maps");
                    }
                    ReorderRefCase proto;
                    proto.set   = name;
                    proto.dtype = requiredString(dt, "name", context);
                    proto.trans = trans;
                    requiredString(dt, "k_factor",
                                   context + " dtype '" + proto.dtype + "'");
                    proto.k_factor = (md_t)dt["k_factor"].as<int64_t>();
                    if (proto.k_factor < 1) {
                        throw std::runtime_error(
                            "reorder_ref_tests set '" + name + "': dtype '"
                            + proto.dtype + "' k_factor must be >= 1 ("
                            + source_name + ")");
                    }

                    // f32 pack-B SIMD width is ISA-dependent (AVX2 YMM=8,
                    // AVX-512 ZMM=16), so it always comes from the
                    // caller-supplied f32_min_nr rather than being read from
                    // YAML. A `min_nr` under an f32 entry would silently be
                    // discarded, which is worse than not supporting it at all,
                    // so reject the input instead.
                    if (proto.dtype == "f32") {
                        if (dt["min_nr"]) {
                            throw std::runtime_error(
                                "reorder_ref_tests set '" + name
                                + "': f32 entries must not set min_nr; it is "
                                  "supplied by the caller at runtime ("
                                + source_name + ")");
                        }
                        proto.min_nr = f32_min_nr;
                    } else {
                        if (!dt["min_nr"]) {
                            throw std::runtime_error(
                                "reorder_ref_tests set '" + name + "': dtype '"
                                + proto.dtype + "' is missing required min_nr ("
                                + source_name + ")");
                        }
                        proto.min_nr = (md_t)dt["min_nr"].as<int64_t>();
                    }
                    if (proto.min_nr < 1) {
                        throw std::runtime_error(
                            "reorder_ref_tests set '" + name + "': dtype '"
                            + proto.dtype + "' min_nr must be >= 1 ("
                            + source_name + ")");
                    }
                    proto.blocks = blocks;

                    for (md_t k : ks) {
                        for (md_t n : ns) {
                            if ((uint64_t)k * (uint64_t)n > max_elems) {
                                continue;
                            }
                            for (char order : orders) {
                                if (order == 'c'
                                    && ((uint64_t)k * (uint64_t)n > col_cap)) {
                                    continue;
                                }
                                ReorderRefCase c = proto;
                                c.order          = order;
                                c.k              = k;
                                c.n              = n;
                                out.push_back(c);
                            }
                        }
                    }
                }
            }
            return out;
        }

    } // namespace

    std::vector<ReorderRefCase> loadReorderRefCases(const std::string& path,
                                                    md_t f32_min_nr)
    {
        return parseReorderRefCases(YAML::LoadFile(path), f32_min_nr, path);
    }

    std::vector<ReorderRefCase> loadReorderRefCasesFromString(
        const std::string& yaml,
        md_t               f32_min_nr,
        const std::string& source_name)
    {
        return parseReorderRefCases(YAML::Load(yaml), f32_min_nr, source_name);
    }

}}} // namespace dlp::testing::utils
