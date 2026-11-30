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

#include "classic/aocl_fp16_type.h"
#include "framework/ual.hh"
#include <limits>
#include <vector>

namespace dlp::testing::framework {

struct PreparedBatchGemmArgs
{
    MatrixType a_type   = MatrixType::f32;
    MatrixType b_type   = MatrixType::f32;
    MatrixType c_type   = MatrixType::f32;
    MatrixType acc_type = MatrixType::f32;

    md_t   group_count    = 0;
    size_t total_matrices = 0;

    std::vector<char> order;
    std::vector<char> transa;
    std::vector<char> transb;

    std::vector<md_t> m;
    std::vector<md_t> n;
    std::vector<md_t> k;

    std::vector<double> alpha;
    std::vector<double> beta;

    std::vector<char> mem_format_a;
    std::vector<char> mem_format_b;

    std::vector<md_t> lda;
    std::vector<md_t> ldb;
    std::vector<md_t> ldc;

    std::vector<md_t> group_size;

    std::vector<const void*> a_ptrs;
    std::vector<const void*> b_ptrs;
    std::vector<void*>       c_ptrs;

    // Backend-specific metadata (raw pointers for zero-overhead access)
    std::vector<void*> backend_metadata;

    // Storage to manage metadata lifetime (keeps objects alive)
    std::vector<std::shared_ptr<void>> backend_metadata_storage;

    // Post-operation params per group (stored for lifetime management)
    std::vector<std::vector<std::unique_ptr<IOperationParam>>> post_ops;

    // A_Quant params per group (stored for lifetime management)
    std::vector<std::unique_ptr<AQuantParam>> a_quant_per_group;

    // GroupScale params per group (stored for lifetime management)
    std::vector<std::unique_ptr<GroupScaleParam>> group_scale_per_group;

    // WOQ params per group (stored for lifetime management). Required so
    // batch_prepare_metadata can setWOQ on cached DlpUalPlan metadata;
    // without this, prepared bf16s4/u4 dispatches see null b_quant_op.
    std::vector<std::unique_ptr<WOQParam>> woq_per_group;

    // Flag indicating any group has group_scale (for sym_quant dispatch)
    bool has_group_scale = false;

    // Pre-converted alpha/beta for zero-overhead type casting
    // These are populated during metadata preparation based on data types
    std::vector<float>   alpha_f32;
    std::vector<float>   beta_f32;
    std::vector<float16> alpha_fp16;
    std::vector<float16> beta_fp16;
    std::vector<int32_t> alpha_s32;
    std::vector<int32_t> beta_s32;

    void clear() { *this = PreparedBatchGemmArgs{}; }
};

inline bool
validate_type_consistency(const Matrix& A,
                          const Matrix& B,
                          const Matrix& C,
                          bool&         first_group,
                          MatrixType&   a_type,
                          MatrixType&   b_type,
                          MatrixType&   c_type)
{
    if (first_group) {
        a_type      = A.getMatrixType();
        b_type      = B.getMatrixType();
        c_type      = C.getMatrixType();
        first_group = false;
        return true;
    }

    return A.getMatrixType() == a_type && B.getMatrixType() == b_type
           && C.getMatrixType() == c_type;
}

inline UALError
prepare_batch_gemm_args(const std::vector<BatchGroup>& groups,
                        MatrixType                     accType,
                        PreparedBatchGemmArgs&         out,
                        std::size_t* failed_group_index = nullptr)
{
    out.clear();
    if (failed_group_index != nullptr) {
        *failed_group_index = groups.size();
    }

    if (groups.empty()) {
        return UALError::UAL_FAILURE;
    }

    if (groups.size() > static_cast<size_t>(std::numeric_limits<md_t>::max())) {
        return UALError::UAL_NOT_SUPPORTED;
    }

    out.group_count = static_cast<md_t>(groups.size());
    out.acc_type    = accType;

    out.order.reserve(groups.size());
    out.transa.reserve(groups.size());
    out.transb.reserve(groups.size());
    out.m.reserve(groups.size());
    out.n.reserve(groups.size());
    out.k.reserve(groups.size());
    out.alpha.reserve(groups.size());
    out.beta.reserve(groups.size());
    out.mem_format_a.reserve(groups.size());
    out.mem_format_b.reserve(groups.size());
    out.lda.reserve(groups.size());
    out.ldb.reserve(groups.size());
    out.ldc.reserve(groups.size());
    out.group_size.reserve(groups.size());

    bool       first_group  = true;
    MatrixType first_a_type = MatrixType::f32;
    MatrixType first_b_type = MatrixType::f32;
    MatrixType first_c_type = MatrixType::f32;

    size_t total_matrices = 0;

    for (std::size_t group_index = 0; group_index < groups.size();
         ++group_index) {
        const auto& group = groups[group_index];
        if (!group.validate()) {
            if (failed_group_index != nullptr) {
                *failed_group_index = group_index;
            }
            return UALError::UAL_FAILURE;
        }

        if (group.A_matrices.size()
            > static_cast<size_t>(std::numeric_limits<md_t>::max())) {
            if (failed_group_index != nullptr) {
                *failed_group_index = group_index;
            }
            return UALError::UAL_NOT_SUPPORTED;
        }

        // For empty groups (group_size=0), we still need to populate arrays
        // with default values For non-empty groups, validate type consistency
        // and extract matrix properties
        if (!group.A_matrices.empty()) {
            const Matrix& A = group.A_matrices.front();
            const Matrix& B = group.B_matrices.front();
            const Matrix& C = group.C_matrices.front();

            if (!validate_type_consistency(A, B, C, first_group, first_a_type,
                                           first_b_type, first_c_type)) {
                if (failed_group_index != nullptr) {
                    *failed_group_index = group_index;
                }
                return UALError::UAL_NOT_SUPPORTED;
            }

            // PreparedBatchGemmArgs has only a single `order` field per
            // group (derived from A alone below), not separate layouts for
            // A/B/C. BatchGroup::validate() only requires each matrix to be
            // consistent with its OWN role's reference layout (A_matrices[i]
            // vs A_matrices.front(), etc.) -- it does NOT require A, B, and
            // C to share the same layout, so a group with e.g. row-major A
            // and C but column-major B is a valid BatchGroup. oneDNN's
            // batch_prepare_metadata() then derives a single `layout` from
            // this one `order` entry and applies it uniformly to A's, B's,
            // AND C's memory descriptors -- misinterpreting whichever
            // operand actually has a different physical layout, producing
            // a wrong result even for a single 2x2 GEMM. Reject mixed
            // layouts here, before they're silently collapsed into one
            // shared `order` value.
            if (A.getLayout() != B.getLayout()
                || A.getLayout() != C.getLayout()) {
                if (failed_group_index != nullptr) {
                    *failed_group_index = group_index;
                }
                return UALError::UAL_NOT_SUPPORTED;
            }

            // PreparedBatchGemmArgs has no transc field -- C's transpose
            // flag has no way to survive past this function, and every
            // backend consumer (DLP's classic aocl_gemm_* APIs, and
            // oneDNN's batch_prepare_metadata()/batch_gemm(prepared)) then
            // unconditionally builds a non-transposed output
            // descriptor/call. DLP's own raw-pointer gemm() already
            // rejects a transposed C for the same structural reason (its
            // classic API has no transc parameter either), and oneDNN's
            // vector batch_gemm(groups, accType) overload rejects it too.
            // Reject here as well -- this is the one place in the batch
            // path shared by every backend that still has the real Matrix
            // object (and thus isTransposed()) to check, before that
            // information is discarded into raw pointers + flat per-group
            // arrays. Without this, a transposed C silently reaches a
            // descriptor built assuming non-transposed strides, which can
            // write outside C's actual (smaller, differently-shaped)
            // physical allocation.
            //
            // Check EVERY matrix in the group against its role's front()
            // matrix, not just C's transpose flag: BatchGroup::validate()
            // only requires each matrix to match its role's front() on
            // EFFECTIVE shape/type/layout -- it does NOT require the same
            // transpose flag (a transposed matrix can still report the same
            // effective rows/cols as a non-transposed one of swapped
            // physical shape, e.g. when square) or the same leading
            // dimension. Every field pushed below (out.transa/transb/lda/
            // ldb/ldc) is derived from A/B/C (i.e. matrix 0 of each role)
            // alone and applied uniformly to the WHOLE group by every
            // consumer (DLP's classic aocl_gemm_* APIs and oneDNN's
            // batch_prepare_metadata()/batch_gemm(prepared), which share
            // this one struct). A later matrix in the group with a
            // different transpose flag or leading dimension -- even while
            // staying byte-contiguous, so it still passes oneDNN's
            // zero-copy contiguity check -- would then be executed with
            // matrix 0's orientation/stride instead of its own, silently
            // computing the wrong product for that matrix while still
            // reporting UAL_SUCCESS. Reject any such nonuniformity here,
            // before it's discarded into the single shared scalar fields.
            for (size_t i = 0; i < group.size(); ++i) {
                if (group.C_matrices[i].isTransposed()
                    || group.A_matrices[i].isTransposed() != A.isTransposed()
                    || group.B_matrices[i].isTransposed() != B.isTransposed()
                    || group.A_matrices[i].getLeadingDimension()
                           != A.getLeadingDimension()
                    || group.B_matrices[i].getLeadingDimension()
                           != B.getLeadingDimension()
                    || group.C_matrices[i].getLeadingDimension()
                           != C.getLeadingDimension()) {
                    if (failed_group_index != nullptr) {
                        *failed_group_index = group_index;
                    }
                    return UALError::UAL_NOT_SUPPORTED;
                }
            }

            out.order.push_back(A.getLayout() == MatrixLayout::ROW_MAJOR ? 'r'
                                                                         : 'c');
            out.transa.push_back(A.isTransposed() ? 't' : 'n');

            char transb_char = B.isReordered() ? 'n'
                                               : (B.isTransposed() ? 't' : 'n');
            out.transb.push_back(transb_char);

            out.mem_format_a.push_back(to_aocl_mem_format(group.memFormatA));
            out.mem_format_b.push_back(to_aocl_mem_format(group.memFormatB));

            out.lda.push_back(A.getLeadingDimension());
            out.ldb.push_back(B.getLeadingDimension());
            out.ldc.push_back(C.getLeadingDimension());
        } else {
            // Empty group: use default values
            out.order.push_back('r');        // Default row-major
            out.transa.push_back('n');       // Default no transpose
            out.transb.push_back('n');       // Default no transpose
            out.mem_format_a.push_back('n'); // Default unpacked
            out.mem_format_b.push_back('n'); // Default unpacked
            out.lda.push_back(group.k);      // Use group dims for defaults
            out.ldb.push_back(group.n);
            out.ldc.push_back(group.n);
        }

        out.m.push_back(group.m);
        out.n.push_back(group.n);
        out.k.push_back(group.k);

        out.alpha.push_back(group.alpha);
        out.beta.push_back(group.beta);

        md_t group_sz = static_cast<md_t>(group.A_matrices.size());
        out.group_size.push_back(group_sz);

        total_matrices += group.A_matrices.size();
    }

    out.a_ptrs.reserve(total_matrices);
    out.b_ptrs.reserve(total_matrices);
    out.c_ptrs.reserve(total_matrices);
    out.post_ops.reserve(groups.size());
    out.a_quant_per_group.reserve(groups.size());
    out.group_scale_per_group.reserve(groups.size());
    out.woq_per_group.reserve(groups.size());

    for (const auto& group : groups) {
        for (iter_t i = 0; i < static_cast<md_t>(group.A_matrices.size());
             ++i) {
            out.a_ptrs.push_back(static_cast<const void*>(
                group.A_matrices[i].getMatrixData().getMatrixPtr()));
            out.b_ptrs.push_back(static_cast<const void*>(
                group.B_matrices[i].getMatrixData().getMatrixPtr()));
            out.c_ptrs.push_back(
                group.C_matrices[i].getMatrixData().getMatrixPtr());
        }

        // Store post-operations per group (clone params)
        std::vector<std::unique_ptr<IOperationParam>> cloned_params;
        for (const auto& p : group.post_op_params) {
            if (p) {
                cloned_params.push_back(p->clone());
            }
        }
        out.post_ops.push_back(std::move(cloned_params));

        // Store a_quant per group
        if (group.a_quant) {
            out.a_quant_per_group.push_back(
                std::make_unique<AQuantParam>(*group.a_quant));
        } else {
            out.a_quant_per_group.push_back(nullptr);
        }

        // Store group_scale per group
        if (group.group_scale) {
            out.group_scale_per_group.push_back(
                std::make_unique<GroupScaleParam>(*group.group_scale));
            out.has_group_scale = true;
        } else {
            out.group_scale_per_group.push_back(nullptr);
        }

        // Store WOQ per group (bf16s4/u4 need b_quant_op in cached metadata)
        if (group.woq) {
            out.woq_per_group.push_back(std::make_unique<WOQParam>(*group.woq));
        } else {
            out.woq_per_group.push_back(nullptr);
        }
    }

    // Validate group_scale consistency: all-or-nothing
    if (out.has_group_scale) {
        for (std::size_t group_index = 0;
             group_index < out.group_scale_per_group.size(); ++group_index) {
            if (!out.group_scale_per_group[group_index]) {
                if (failed_group_index != nullptr) {
                    *failed_group_index = group_index;
                }
                return UALError::UAL_NOT_SUPPORTED;
            }
        }
    }

    out.total_matrices = total_matrices;
    out.a_type         = first_a_type;
    out.b_type         = first_b_type;
    out.c_type         = first_c_type;

    return UALError::UAL_SUCCESS;
}

} // namespace dlp::testing::framework
