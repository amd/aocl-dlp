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

/**
 * @file ual_dlp.cc
 * @brief Implementation of the DLP Unified Abstraction Layer
 *
 * This file contains the implementation of the DLP-based UAL, providing
 * optimized matrix operations with support for various data types, memory
 * layouts, and virtual transposition.
 */

#include "adaptors/dlp/ual_dlp.hh"
#include "adaptors/dlp/ual_plan_dlp.hh"
#include "framework/batch_gemm_args.hh"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

#include "aocl_dlp.h" // IWYU pragma: keep
#include "classic/aocl_fp16_convert.h"
#include "classic/aocl_fp16_type.h"
#include "classic/aocl_gemm_metadata.h"
#include "classic/dlp_errors.h"

using namespace dlp::testing::framework;

namespace dlp::testing::classic {

/**
 * @brief Constructor for UalDlp
 *
 * Initializes a DLP-based Unified Abstraction Layer implementation.
 */
UalDlp::UalDlp()
    : IUal(UALType::DLP)
{
}

std::unique_ptr<dlp::testing::framework::IUalPlan>
UalDlp::createPlan()
{
    return std::make_unique<DlpUalPlan>();
}

UALType
UalDlp::getUALType() const
{
    return UALType::DLP;
}

/**
 * @brief Public reorder interface that unpacks Matrix object
 *
 * @param in Input matrix to reorder
 * @param out Output matrix to store reordered data
 * @param A_type Type of matrix A in GEMM context
 * @param B_type Type of matrix B in GEMM context
 * @param C_type Type of matrix C in GEMM context
 * @param accType Target accumulation type
 * @param M M dimension (unused by DLP, for API compatibility)
 * @param transA Whether A is transposed (unused by DLP)
 * @param group_scale Optional symmetric-quantization group-scale parameters;
 *                    when non-null selects the sym_quant reorder path
 * @return UALError Error code indicating success or failure
 */
void
UalDlp::setTuningKnobs(md_t MR,
                       md_t NR,
                       md_t MC,
                       md_t NC,
                       md_t KC,
                       md_t MT,
                       md_t NT,
                       md_t KT,
                       bool has_blocking,
                       bool has_sup_thresholds,
                       md_t m_hint,
                       md_t nt_hint,
                       bool has_gemm_hints)
{
    m_block_params.MR    = MR;
    m_block_params.NR    = NR;
    m_block_params.MC    = MC;
    m_block_params.NC    = NC;
    m_block_params.KC    = KC;
    m_sup_thres.MT       = MT;
    m_sup_thres.NT       = NT;
    m_sup_thres.KT       = KT;
    m_gemm_hints.m_hint  = m_hint;
    m_gemm_hints.nt_hint = nt_hint;
    m_has_blocking       = has_blocking;
    m_has_sup_thres      = has_sup_thresholds;
    m_has_gemm_hints     = has_gemm_hints;
}

void
UalDlp::clearTuningKnobs()
{
    m_has_blocking   = false;
    m_has_sup_thres  = false;
    m_has_gemm_hints = false;
}

UALError
UalDlp::reorder(const Matrix&          in,
                Matrix&                out,
                MatrixType             A_type,
                MatrixType             B_type,
                MatrixType             C_type,
                MatrixType             accType,
                md_t                   M,
                bool                   transA,
                const GroupScaleParam* group_scale,
                const WOQParam*        woq)
{
    // M and transA are unused by DLP - its blocking is independent of M
    (void)M;
    (void)transA;

    m_last_error_code = DLP_CLSC_SUCCESS;

    dlp_metadata_t meta{};
    meta.error_hndl.error_code = DLP_CLSC_SUCCESS;
    dlp_quant_op_t b_quant_op{};

    // Attach tuning knobs (blocking params / SUP thresholds) so the buffer-size
    // query and the packing below use the SAME block sizes that the GEMM will
    // use. This is the "set before reorder" use case: mismatched block sizes
    // between reorder and GEMM would corrupt the packed layout. When unset,
    // the pointers stay NULL and the library uses its default block sizes.
    if (m_has_blocking) {
        meta.block_params = &m_block_params;
    }
    if (m_has_sup_thres) {
        meta.sup_thresholds = &m_sup_thres;
    }
    if (m_has_gemm_hints) {
        meta.gemm_hints = &m_gemm_hints;
    }

    // Use effective (logical) dimensions for reordering
    md_t effective_rows = in.getEffectiveRows();
    md_t effective_cols = in.getEffectiveCols();

    // Detect symmetric-quantization reorder path:
    // s8 input, s32 accumulation, f32 or bf16 output, and group_scale provided.
    const bool sym_quant =
        (group_scale != nullptr) && (in.getMatrixType() == MatrixType::s8)
        && (accType == MatrixType::s32)
        && (C_type == MatrixType::f32 || C_type == MatrixType::bf16);

    if (sym_quant) {
        b_quant_op.quant_op_kind = DLP_QUANT_OP_QUANTIZE;
        b_quant_op.src_type      = DLP_S8;
        b_quant_op.dst_type      = DLP_S8;
        b_quant_op.group_size    = group_scale->getGroupSize();
        meta.b_quant_op          = &b_quant_op;
    }

    // s8 x s4 sym-quant reorder path: s4 B, s32 accumulation, f32/bf16 output,
    // and group_scale provided. The s8s4 reorder API is always sym-quant based
    // (there is no non-sym-quant s8s4 reorder); when no group_scale is given we
    // fall back to the bf16s4 weight-only-quant reorder below.
    const bool sym_quant_s4 =
        (group_scale != nullptr) && (in.getMatrixType() == MatrixType::s4)
        && (accType == MatrixType::s32)
        && (C_type == MatrixType::f32 || C_type == MatrixType::bf16);

    if (sym_quant_s4) {
        // The s8s4 reorder reads only the B-side quantization group size from
        // the unified quant metadata (mirroring the s8s8 sym-quant reorder).
        // s4 weights are widened to s8 for the VNNI kernel, so dst_type is s8.
        b_quant_op.quant_op_kind = DLP_QUANT_OP_QUANTIZE;
        b_quant_op.src_type      = DLP_S4;
        b_quant_op.dst_type      = DLP_S8;
        b_quant_op.group_size    = group_scale->getGroupSize();
        meta.b_quant_op          = &b_quant_op;
    }

    // bf16s4 and bf16u4 WOQ share the bf16s4 reorder layout. Its KC must
    // match the partial quantization group that GEMM later puts in its local
    // context, so pass the group to both the size query and reorder. No scale
    // data is needed to pack nibbles; the API only consumes the op kind and
    // group size here.
    const bool woq_s4 =
        (woq != nullptr)
        && ((in.getMatrixType() == MatrixType::s4)
            || (in.getMatrixType() == MatrixType::u4))
        && (A_type == MatrixType::bf16) && (accType == MatrixType::f32)
        && (C_type == MatrixType::f32 || C_type == MatrixType::bf16);

    if (woq_s4) {
        b_quant_op.quant_op_kind = DLP_QUANT_OP_DEQUANTIZE;
        b_quant_op.src_type      = DLP_BF16;
        b_quant_op.dst_type      = DLP_BF16;
        b_quant_op.group_size    = woq->getGroupSize();
        meta.b_quant_op          = &b_quant_op;
    }

    // Determine appropriate reorder function based on input type and GEMM
    // context The A, B, C types provide context for optimal reordering strategy
    msz_t alloc_bytes = 0;

    // Select reorder function based on input matrix type and GEMM context
    if (in.getMatrixType() == MatrixType::f32) {
        // For mixed precision scenarios, we might need different handling
        if (A_type == MatrixType::f32 && B_type == MatrixType::f32
            && C_type == MatrixType::f32) {
            alloc_bytes = aocl_get_reorder_buf_size_f32f32f32of32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        } else {
            // Handle mixed precision cases - for now, fall back to standard f32
            // reorder
            alloc_bytes = aocl_get_reorder_buf_size_f32f32f32of32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        }
    } else if (in.getMatrixType() == MatrixType::bf16) {
        // For bf16, consider the accumulation type and output type
        if (accType == MatrixType::f32) {
            alloc_bytes = aocl_get_reorder_buf_size_bf16bf16f32of32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        } else {
            // Handle other accumulation types - for now, fall back to standard
            alloc_bytes = aocl_get_reorder_buf_size_bf16bf16f32of32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        }
    } else if (in.getMatrixType() == MatrixType::s8) {
        // B is s8 for both integer APIs. Select the layout from A's type:
        // S8S8 carries column sums, while U8S8 does not.
        if (sym_quant) {
            alloc_bytes = aocl_get_reorder_buf_size_s8s8s32os32_sym_quant(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        } else if (A_type == MatrixType::u8) {
            alloc_bytes = aocl_get_reorder_buf_size_u8s8s32os32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        } else {
            alloc_bytes = aocl_get_reorder_buf_size_s8s8s32os32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        }
    } else if (in.getMatrixType() == MatrixType::fp16) {
        // For fp16 B matrix, select reorder based on GEMM context:
        // F32×FP16→F32 uses NR=64 packing, pure FP16 uses NR=128
        if (A_type == MatrixType::f32 && C_type == MatrixType::f32
            && accType == MatrixType::f32) {
            alloc_bytes = aocl_get_reorder_buf_size_f32f16f32of32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        } else {
            alloc_bytes = aocl_get_reorder_buf_size_f16f16f16of16(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        }
    } else if (in.getMatrixType() == MatrixType::s4) {
        if (sym_quant_s4) {
            // s8 x s4 symmetric static quantization reorder sizing. The
            // quantization group size is carried in meta.b_quant_op; a
            // group_size of 0 is treated as one group spanning the full K
            // dimension by the reorder API.
            alloc_bytes = aocl_get_reorder_buf_size_s8s4s32os32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        } else {
            // For s4, bf16s4 with f32 accumulation
            // Note: s4 is used with bf16 A matrix and f32 accumulation
            alloc_bytes = aocl_get_reorder_buf_size_bf16s4f32of32(
                in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
                in.isTransposed() ? 't' : 'n', 'B', effective_rows,
                effective_cols, &meta);
        }
    } else if (in.getMatrixType() == MatrixType::u4) {
        // For u4, bf16u4 with f32 accumulation (same buffer layout as bf16s4)
        alloc_bytes = aocl_get_reorder_buf_size_bf16s4f32of32(
            in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c',
            in.isTransposed() ? 't' : 'n', 'B', effective_rows, effective_cols,
            &meta);
    } else {
        m_last_error_code = DLP_CLSC_NOT_SUPPORTED;
        return UALError::UAL_NOT_SUPPORTED;
    }

    m_last_error_code = meta.error_hndl.error_code;
    if (meta.error_hndl.error_code == DLP_CLSC_NOT_SUPPORTED) {
        return UALError::UAL_NOT_SUPPORTED;
    }
    if (meta.error_hndl.error_code != DLP_CLSC_SUCCESS) {
        return UALError::UAL_FAILURE;
    }

    // Create output matrix with dimensions that preserve the logical operation
    // If input was transposed, the reordered output should have physical
    // dimensions that match the effective dimensions (since reordering handles
    // transposition)
    md_t out_rows       = effective_rows;
    md_t out_cols       = effective_cols;
    md_t out_leadingDim = in.getLayout() == MatrixLayout::ROW_MAJOR ? out_cols
                                                                    : out_rows;

    // Create output matrix using the new interface with external memory
    // allocation
    // Leading dimension needs to be recomputed as the matrix is copied.
    auto memory = MatrixMemory::allocateBytes(alloc_bytes, 4096);
    out =
        Matrix(out_rows, out_cols, in.getMatrixType(), std::move(memory),
               alloc_bytes, in.getLayout(), out_leadingDim, false, true, 4096);

    char layout = in.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c';

    // Use the type information to select appropriate reorder function
    switch (in.getMatrixType()) {
        case MatrixType::f32:
            // Consider GEMM context for optimal reordering
            if (A_type == MatrixType::f32 && B_type == MatrixType::f32
                && C_type == MatrixType::f32) {
                aocl_reorder_f32f32f32of32(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const float*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<float*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            } else {
                // Handle mixed precision - for now, use standard f32 reorder
                aocl_reorder_f32f32f32of32(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const float*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<float*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            }
            break;
        case MatrixType::bf16:
            // Consider accumulation type for bf16 reordering
            aocl_reorder_bf16bf16f32of32(
                layout, in.isTransposed() ? 't' : 'n', 'B',
                reinterpret_cast<const bfloat16*>(
                    in.getMatrixData().getMatrixPtr()),
                reinterpret_cast<bfloat16*>(out.getMatrixData().getMatrixPtr()),
                effective_rows, effective_cols, in.getLeadingDimension(),
                &meta);
            break;
        case MatrixType::s8:
            if (sym_quant) {
                aocl_reorder_s8s8s32os32_sym_quant(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const int8_t*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<int8_t*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            } else if (A_type == MatrixType::u8) {
                aocl_reorder_u8s8s32os32(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const int8_t*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<int8_t*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            } else {
                aocl_reorder_s8s8s32os32(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const int8_t*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<int8_t*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            }
            break;
        case MatrixType::fp16:
            if (A_type == MatrixType::f32 && C_type == MatrixType::f32
                && accType == MatrixType::f32) {
                aocl_reorder_f32f16f32of32(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const float16*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<float16*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            } else {
                aocl_reorder_f16f16f16of16(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const float16*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<float16*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            }
            break;
        case MatrixType::s4:
            if (sym_quant_s4) {
                // s8 x s4 symmetric static quantization reorder. The
                // quantization group size is carried in meta.b_quant_op.
                aocl_reorder_s8s4s32os32(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const int8_t*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<int8_t*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            } else {
                // For s4, use bf16s4 reorder function
                aocl_reorder_bf16s4f32of32(
                    layout, in.isTransposed() ? 't' : 'n', 'B',
                    reinterpret_cast<const int8_t*>(
                        in.getMatrixData().getMatrixPtr()),
                    reinterpret_cast<int8_t*>(
                        out.getMatrixData().getMatrixPtr()),
                    effective_rows, effective_cols, in.getLeadingDimension(),
                    &meta);
            }
            break;
        case MatrixType::u4:
            // For u4, same packed layout as s4; reuse bf16s4 reorder (uint8_t
            // and int8_t have same bit layout for 4-bit nibbles)
            aocl_reorder_bf16s4f32of32(
                layout, in.isTransposed() ? 't' : 'n', 'B',
                reinterpret_cast<const int8_t*>(
                    in.getMatrixData().getMatrixPtr()),
                reinterpret_cast<int8_t*>(out.getMatrixData().getMatrixPtr()),
                effective_rows, effective_cols, in.getLeadingDimension(),
                &meta);
            break;
        default:
            m_last_error_code = DLP_CLSC_NOT_SUPPORTED;
            return UALError::UAL_NOT_SUPPORTED;
    }

    m_last_error_code = meta.error_hndl.error_code;
    if (meta.error_hndl.error_code == DLP_CLSC_NOT_SUPPORTED) {
        return UALError::UAL_NOT_SUPPORTED;
    }
    if (meta.error_hndl.error_code != DLP_CLSC_SUCCESS) {
        return UALError::UAL_FAILURE;
    }

    return UALError::UAL_SUCCESS;
}

std::vector<UALError>
UalDlp::batch_gemm(std::vector<BatchGroup>& groups, MatrixType accType)
{
    std::vector<UALError> group_status(groups.size(),
                                       UALError::UAL_NOT_EXECUTED);
    if (groups.empty()) {
        return group_status;
    }

    PreparedBatchGemmArgs prepared;
    std::size_t           failed_group_index = groups.size();
    UALError              prep_status =
        prepare_batch_gemm_args(groups, accType, prepared, &failed_group_index);
    if (prep_status != UALError::UAL_SUCCESS) {
        if (failed_group_index < group_status.size()) {
            group_status[failed_group_index] = prep_status;
        } else {
            for (auto& status : group_status) {
                status = prep_status;
            }
        }
        return group_status;
    }

    // Build metadata for each group using DlpUalPlan for post-ops
    std::vector<std::unique_ptr<DlpUalPlan>>     plan_storage(groups.size());
    std::vector<std::shared_ptr<dlp_metadata_t>> metadata_storage(
        groups.size());
    std::vector<dlp_metadata_t*> metadata(groups.size());

    for (std::size_t i = 0; i < groups.size(); ++i) {
        bool hasOps = !groups[i].post_op_params.empty() || groups[i].a_quant
                      || groups[i].group_scale || groups[i].woq;
        if (hasOps) {
            // Build metadata via DlpUalPlan
            auto plan = std::make_unique<DlpUalPlan>();
            for (const auto& p : groups[i].post_op_params) {
                if (p) {
                    plan->addPostOp(p->clone());
                }
            }
            if (groups[i].a_quant) {
                plan->setAQuant(
                    std::make_unique<AQuantParam>(*groups[i].a_quant));
            }
            if (groups[i].group_scale) {
                plan->setGroupScale(
                    std::make_unique<GroupScaleParam>(*groups[i].group_scale));
            }
            if (groups[i].woq) {
                plan->setWOQ(std::make_unique<WOQParam>(*groups[i].woq));
            }
            // Configure minimal dimensions for prepare(). Empty groups
            // (group_size 0) have no A/B/C matrices — use prepared types
            // instead of indexing [0].
            plan->setDimensions(groups[i].m, groups[i].n, groups[i].k);
            if (!groups[i].A_matrices.empty() && !groups[i].B_matrices.empty()
                && !groups[i].C_matrices.empty()) {
                plan->setTypes(groups[i].A_matrices[0].getMatrixType(),
                               groups[i].B_matrices[0].getMatrixType(),
                               groups[i].C_matrices[0].getMatrixType(),
                               accType);
            } else {
                plan->setTypes(prepared.a_type, prepared.b_type,
                               prepared.c_type, accType);
            }
            plan->setAlpha(groups[i].alpha);
            plan->setBeta(groups[i].beta);
            plan->prepare();
            metadata[i]     = plan->getMetadata();
            plan_storage[i] = std::move(plan);
        } else {
            metadata_storage[i] = std::make_shared<dlp_metadata_t>();
            std::memset(metadata_storage[i].get(), 0, sizeof(dlp_metadata_t));
            metadata[i] = metadata_storage[i].get();
        }
    }

    uint64_t type = encode_types(prepared.a_type, prepared.b_type,
                                 prepared.c_type, accType);

    // Detect group_scale for sym_quant dispatch.
    // Sym_quant is all-or-nothing: all groups must consistently have
    // group_scale or none should. Mixed groups are not supported.
    bool has_group_scale = false;
    for (const auto& g : groups) {
        if (g.group_scale) {
            has_group_scale = true;
            break;
        }
    }
    if (has_group_scale) {
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (!groups[i].group_scale) {
                group_status[i] = UALError::UAL_NOT_SUPPORTED;
                return group_status;
            }
        }
    }

    switch (type) {
        case encode_types<MatrixType::f32, MatrixType::f32, MatrixType::f32,
                          MatrixType::f32>(): {
            std::vector<float> alpha_f32(prepared.group_count);
            std::vector<float> beta_f32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_f32[i] = static_cast<float>(prepared.alpha[i]);
                beta_f32[i]  = static_cast<float>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const float* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32f32f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_f32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const float**>(b_ptrs), prepared.ldb.data(),
                beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::bf16, MatrixType::f32,
                          MatrixType::f32>(): {
            std::vector<float> alpha_f32(prepared.group_count);
            std::vector<float> beta_f32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_f32[i] = static_cast<float>(prepared.alpha[i]);
                beta_f32[i]  = static_cast<float>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16bf16f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const bfloat16**>(b_ptrs), prepared.ldb.data(),
                beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::bf16, MatrixType::bf16,
                          MatrixType::f32>(): {
            std::vector<float> alpha_f32(prepared.group_count);
            std::vector<float> beta_f32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_f32[i] = static_cast<float>(prepared.alpha[i]);
                beta_f32[i]  = static_cast<float>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16bf16f32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const bfloat16**>(b_ptrs), prepared.ldb.data(),
                beta_f32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int32_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32os32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<int32_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32os8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<int8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<uint8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32ou8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<uint8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int32_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_s8s8s32os32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<int32_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_s8s8s32os8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<int8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            if (has_group_scale) {
                aocl_batch_gemm_s8s8s32of32_sym_quant(
                    prepared.order.data(), prepared.transa.data(),
                    prepared.transb.data(), prepared.m.data(),
                    prepared.n.data(), prepared.k.data(), alpha_s32.data(),
                    const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                    const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                    beta_s32.data(), const_cast<float**>(c_ptrs),
                    prepared.ldc.data(), prepared.group_count,
                    prepared.group_size.data(), prepared.mem_format_a.data(),
                    prepared.mem_format_b.data(), metadata.data());
            } else {
                aocl_batch_gemm_s8s8s32of32(
                    prepared.order.data(), prepared.transa.data(),
                    prepared.transb.data(), prepared.m.data(),
                    prepared.n.data(), prepared.k.data(), alpha_s32.data(),
                    const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                    const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                    beta_s32.data(), const_cast<float**>(c_ptrs),
                    prepared.ldc.data(), prepared.group_count,
                    prepared.group_size.data(), prepared.mem_format_a.data(),
                    prepared.mem_format_b.data(), metadata.data());
            }
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            if (has_group_scale) {
                aocl_batch_gemm_s8s8s32obf16_sym_quant(
                    prepared.order.data(), prepared.transa.data(),
                    prepared.transb.data(), prepared.m.data(),
                    prepared.n.data(), prepared.k.data(), alpha_s32.data(),
                    const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                    const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                    beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                    prepared.ldc.data(), prepared.group_count,
                    prepared.group_size.data(), prepared.mem_format_a.data(),
                    prepared.mem_format_b.data(), metadata.data());
            } else {
                aocl_batch_gemm_s8s8s32obf16(
                    prepared.order.data(), prepared.transa.data(),
                    prepared.transb.data(), prepared.m.data(),
                    prepared.n.data(), prepared.k.data(), alpha_s32.data(),
                    const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                    const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                    beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                    prepared.ldc.data(), prepared.group_count,
                    prepared.group_size.data(), prepared.mem_format_a.data(),
                    prepared.mem_format_b.data(), metadata.data());
            }
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<uint8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_s8s8s32ou8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<uint8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

            // ==================================================================
            // BF16xS8 with S32 accumulation (5 output variants)
            // ==================================================================

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int32_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32os32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<int32_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32os8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<int8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<uint8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32ou8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<uint8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

            // ==================================================================
            // F32xS8 with S32 accumulation (5 output variants)
            // ==================================================================

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int32_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32os32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<int32_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32os8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<int8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            std::vector<int32_t> alpha_s32(prepared.group_count);
            std::vector<int32_t> beta_s32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_s32[i] = static_cast<int32_t>(prepared.alpha[i]);
                beta_s32[i]  = static_cast<int32_t>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<uint8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32ou8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_s32.data(), const_cast<uint8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::fp16, MatrixType::fp16, MatrixType::fp16,
                          MatrixType::fp16>(): {
            std::vector<float16> alpha_fp16(prepared.group_count);
            std::vector<float16> beta_fp16(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_fp16[i] =
                    f32_to_fp16(static_cast<float>(prepared.alpha[i]));
                beta_fp16[i] =
                    f32_to_fp16(static_cast<float>(prepared.beta[i]));
            }

            auto a_ptrs =
                reinterpret_cast<const float16* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const float16* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f16f16f16of16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_fp16.data(),
                const_cast<const float16**>(a_ptrs), prepared.lda.data(),
                const_cast<const float16**>(b_ptrs), prepared.ldb.data(),
                beta_fp16.data(), const_cast<float16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::fp16, MatrixType::fp16, MatrixType::f32,
                          MatrixType::fp16>(): {
            std::vector<float16> alpha_fp16(prepared.group_count);
            std::vector<float16> beta_fp16(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_fp16[i] =
                    f32_to_fp16(static_cast<float>(prepared.alpha[i]));
                beta_fp16[i] =
                    f32_to_fp16(static_cast<float>(prepared.beta[i]));
            }

            auto a_ptrs =
                reinterpret_cast<const float16* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const float16* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f16f16f16of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_fp16.data(),
                const_cast<const float16**>(a_ptrs), prepared.lda.data(),
                const_cast<const float16**>(b_ptrs), prepared.ldb.data(),
                beta_fp16.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::fp16, MatrixType::f32,
                          MatrixType::f32>(): {
            std::vector<float> alpha_f32(prepared.group_count);
            std::vector<float> beta_f32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_f32[i] = static_cast<float>(prepared.alpha[i]);
                beta_f32[i]  = static_cast<float>(prepared.beta[i]);
            }

            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const float16* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32f16f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_f32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const float16**>(b_ptrs), prepared.ldb.data(),
                beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

            // ==================================================================
            // BF16xS4 / BF16xU4 WOQ (of32 + obf16). Requires WOQ metadata and
            // reordered compact B (mtagB='r').
            // ==================================================================

        case encode_types<MatrixType::bf16, MatrixType::s4, MatrixType::f32,
                          MatrixType::f32>(): {
            std::vector<float> alpha_f32(prepared.group_count);
            std::vector<float> beta_f32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_f32[i] = static_cast<float>(prepared.alpha[i]);
                beta_f32[i]  = static_cast<float>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s4f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s4, MatrixType::bf16,
                          MatrixType::f32>(): {
            std::vector<float> alpha_f32(prepared.group_count);
            std::vector<float> beta_f32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_f32[i] = static_cast<float>(prepared.alpha[i]);
                beta_f32[i]  = static_cast<float>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s4f32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                beta_f32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::u4, MatrixType::f32,
                          MatrixType::f32>(): {
            std::vector<float> alpha_f32(prepared.group_count);
            std::vector<float> beta_f32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_f32[i] = static_cast<float>(prepared.alpha[i]);
                beta_f32[i]  = static_cast<float>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16u4f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const uint8_t**>(b_ptrs), prepared.ldb.data(),
                beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::u4, MatrixType::bf16,
                          MatrixType::f32>(): {
            std::vector<float> alpha_f32(prepared.group_count);
            std::vector<float> beta_f32(prepared.group_count);
            for (std::size_t i = 0;
                 i < static_cast<size_t>(prepared.group_count); ++i) {
                alpha_f32[i] = static_cast<float>(prepared.alpha[i]);
                beta_f32[i]  = static_cast<float>(prepared.beta[i]);
            }

            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16u4f32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const uint8_t**>(b_ptrs), prepared.ldb.data(),
                beta_f32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata.data());
            break;
        }

        default:
            // No aocl_batch_gemm_* for this (a,b,c,acc) tuple.
            for (auto& status : group_status) {
                status = UALError::UAL_NO_MATCHING_API;
            }
            return group_status;
    }

    // The classic batch guard reports a NULL array argument on every group
    // before processing any of them. Keep that batch-wide rejection on every
    // UAL status instead of treating groups after the first as skipped.
    bool all_null_pointer = !metadata.empty();
    for (std::size_t i = 0; i < metadata.size(); ++i) {
        all_null_pointer =
            all_null_pointer && metadata[i] != nullptr
            && metadata[i]->error_hndl.error_code == DLP_CLSC_NULL_POINTER;
    }
    if (all_null_pointer) {
        for (auto& status : group_status) {
            status = UALError::UAL_FAILURE;
        }
        return group_status;
    }

    // A batch-level ISA gate writes NOT_SUPPORTED to every group without
    // processing any of them. Preserve that result across the vector.
    bool all_not_supported = !metadata.empty();
    for (std::size_t i = 0; i < metadata.size(); ++i) {
        all_not_supported =
            all_not_supported && metadata[i] != nullptr
            && metadata[i]->error_hndl.error_code == DLP_CLSC_NOT_SUPPORTED;
    }
    if (all_not_supported) {
        for (auto& status : group_status) {
            status = UALError::UAL_NOT_SUPPORTED;
        }
        return group_status;
    }

    // Map the first processed failure, then label its skipped tail explicitly.
    bool failed = false;
    for (std::size_t i = 0; i < metadata.size(); ++i) {
        if (failed) {
            group_status[i] = UALError::UAL_NOT_EXECUTED;
            continue;
        }
        if (metadata[i] != nullptr) {
            const dlp_clsc_err_t error_code =
                metadata[i]->error_hndl.error_code;
            if (error_code == DLP_CLSC_SUCCESS) {
                group_status[i] = UALError::UAL_SUCCESS;
            } else if (error_code == DLP_CLSC_NOT_SUPPORTED) {
                group_status[i] = UALError::UAL_NOT_SUPPORTED;
                failed          = true;
            } else {
                group_status[i] = UALError::UAL_FAILURE;
                failed          = true;
            }
        } else {
            group_status[i] = UALError::UAL_FAILURE;
            failed          = true;
        }
    }

    return group_status;
}

void
UalDlp::batch_prepare_metadata(PreparedBatchGemmArgs& args)
{
    args.backend_metadata.resize(args.group_count);
    args.backend_metadata_storage.reserve(args.group_count);

    for (std::size_t i = 0; i < static_cast<size_t>(args.group_count); ++i) {
        bool hasPostOps = i < args.post_ops.size() && !args.post_ops[i].empty();
        bool hasAQuant  = i < args.a_quant_per_group.size()
                         && args.a_quant_per_group[i] != nullptr;
        bool hasGroupScale = i < args.group_scale_per_group.size()
                             && args.group_scale_per_group[i] != nullptr;
        bool hasWoq =
            i < args.woq_per_group.size() && args.woq_per_group[i] != nullptr;

        if (hasPostOps || hasAQuant || hasGroupScale || hasWoq) {
            // Build metadata via DlpUalPlan for post-ops / a_quant /
            // group_scale / WOQ (b_quant_op)
            auto plan = std::make_shared<DlpUalPlan>();
            if (hasPostOps) {
                for (const auto& p : args.post_ops[i]) {
                    if (p) {
                        plan->addPostOp(p->clone());
                    }
                }
            }
            if (hasAQuant) {
                plan->setAQuant(
                    std::make_unique<AQuantParam>(*args.a_quant_per_group[i]));
            }
            if (hasGroupScale) {
                plan->setGroupScale(std::make_unique<GroupScaleParam>(
                    *args.group_scale_per_group[i]));
            }
            if (hasWoq) {
                plan->setWOQ(
                    std::make_unique<WOQParam>(*args.woq_per_group[i]));
            }
            plan->setTypes(args.a_type, args.b_type, args.c_type,
                           args.acc_type);
            plan->setDimensions(args.m[i], args.n[i], args.k[i]);
            plan->prepare();
            args.backend_metadata[i] = plan->getMetadata();
            args.backend_metadata_storage.push_back(std::move(plan));
        } else {
            auto meta = std::make_shared<dlp_metadata_t>();
            std::memset(meta.get(), 0, sizeof(dlp_metadata_t));
            args.backend_metadata[i] = meta.get();
            args.backend_metadata_storage.push_back(std::move(meta));
        }
    }

    // Precompute alpha/beta in correct types based on matrix types
    // This eliminates per-iteration allocation in the hot loop

    // Check if we need float or int32 alpha/beta
    // Mixed-precision APIs (bf16s8s32, f32s8s32) use int32_t alpha/beta
    // despite having bf16/f32 a_type, so check b_type + acc_type too.
    bool is_mixed_int_accum =
        (args.b_type == MatrixType::s8 && args.acc_type == MatrixType::s32);
    bool needs_f32 =
        !is_mixed_int_accum
        && (args.a_type == MatrixType::f32 || args.a_type == MatrixType::bf16);
    bool needs_s32 = (args.a_type == MatrixType::u8
                      || args.a_type == MatrixType::s8 || is_mixed_int_accum);

    if (needs_f32) {
        args.alpha_f32.resize(args.group_count);
        args.beta_f32.resize(args.group_count);
        for (std::size_t i = 0; i < static_cast<size_t>(args.group_count);
             ++i) {
            args.alpha_f32[i] = static_cast<float>(args.alpha[i]);
            args.beta_f32[i]  = static_cast<float>(args.beta[i]);
        }
    }

    if (args.a_type == MatrixType::fp16) {
        args.alpha_fp16.resize(args.group_count);
        args.beta_fp16.resize(args.group_count);
        for (std::size_t i = 0; i < static_cast<size_t>(args.group_count);
             ++i) {
            args.alpha_fp16[i] = f32_to_fp16(static_cast<float>(args.alpha[i]));
            args.beta_fp16[i]  = f32_to_fp16(static_cast<float>(args.beta[i]));
        }
    }

    if (needs_s32) {
        args.alpha_s32.resize(args.group_count);
        args.beta_s32.resize(args.group_count);
        for (std::size_t i = 0; i < static_cast<size_t>(args.group_count);
             ++i) {
            args.alpha_s32[i] = static_cast<int32_t>(args.alpha[i]);
            args.beta_s32[i]  = static_cast<int32_t>(args.beta[i]);
        }
    }
}

UALError
UalDlp::batch_gemm(const PreparedBatchGemmArgs& prepared)
{
    // NOTE: No validation - assumes batch_prepare_metadata() was called
    // successfully. This is intentional for performance: validation should
    // happen once at setup, not on every hot-path call.

    // Pre-computed metadata and alpha/beta - ZERO allocations in this function!
    dlp_metadata_t** metadata = reinterpret_cast<dlp_metadata_t**>(
        const_cast<void**>(prepared.backend_metadata.data()));

    uint64_t type = encode_types(prepared.a_type, prepared.b_type,
                                 prepared.c_type, prepared.acc_type);

    bool has_group_scale = prepared.has_group_scale;

    switch (type) {
        case encode_types<MatrixType::f32, MatrixType::f32, MatrixType::f32,
                          MatrixType::f32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const float* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32f32f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_f32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const float**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::bf16, MatrixType::f32,
                          MatrixType::f32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16bf16f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const bfloat16**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::bf16, MatrixType::bf16,
                          MatrixType::f32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16bf16f32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const bfloat16**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_f32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int32_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32os32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<int32_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32os8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<int8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<uint8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_u8s8s32ou8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const uint8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<uint8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int32_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_s8s8s32os32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<int32_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_s8s8s32os8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<int8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            if (has_group_scale) {
                aocl_batch_gemm_s8s8s32of32_sym_quant(
                    prepared.order.data(), prepared.transa.data(),
                    prepared.transb.data(), prepared.m.data(),
                    prepared.n.data(), prepared.k.data(),
                    prepared.alpha_s32.data(),
                    const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                    const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                    prepared.beta_s32.data(), const_cast<float**>(c_ptrs),
                    prepared.ldc.data(), prepared.group_count,
                    prepared.group_size.data(), prepared.mem_format_a.data(),
                    prepared.mem_format_b.data(), metadata);
            } else {
                aocl_batch_gemm_s8s8s32of32(
                    prepared.order.data(), prepared.transa.data(),
                    prepared.transb.data(), prepared.m.data(),
                    prepared.n.data(), prepared.k.data(),
                    prepared.alpha_s32.data(),
                    const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                    const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                    prepared.beta_s32.data(), const_cast<float**>(c_ptrs),
                    prepared.ldc.data(), prepared.group_count,
                    prepared.group_size.data(), prepared.mem_format_a.data(),
                    prepared.mem_format_b.data(), metadata);
            }
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            if (has_group_scale) {
                aocl_batch_gemm_s8s8s32obf16_sym_quant(
                    prepared.order.data(), prepared.transa.data(),
                    prepared.transb.data(), prepared.m.data(),
                    prepared.n.data(), prepared.k.data(),
                    prepared.alpha_s32.data(),
                    const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                    const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                    prepared.beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                    prepared.ldc.data(), prepared.group_count,
                    prepared.group_size.data(), prepared.mem_format_a.data(),
                    prepared.mem_format_b.data(), metadata);
            } else {
                aocl_batch_gemm_s8s8s32obf16(
                    prepared.order.data(), prepared.transa.data(),
                    prepared.transb.data(), prepared.m.data(),
                    prepared.n.data(), prepared.k.data(),
                    prepared.alpha_s32.data(),
                    const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                    const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                    prepared.beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                    prepared.ldc.data(), prepared.group_count,
                    prepared.group_size.data(), prepared.mem_format_a.data(),
                    prepared.mem_format_b.data(), metadata);
            }
            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<uint8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_s8s8s32ou8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const int8_t**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<uint8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

            // ==================================================================
            // BF16xS8 with S32 accumulation (5 output variants)
            // ==================================================================

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int32_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32os32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<int32_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32os8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<int8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<uint8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s8s32ou8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<uint8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

            // ==================================================================
            // F32xS8 with S32 accumulation (5 output variants)
            // ==================================================================

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int32_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32os32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<int32_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<int8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32os8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<int8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<uint8_t* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32s8s32ou8(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_s32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_s32.data(), const_cast<uint8_t**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::fp16, MatrixType::fp16, MatrixType::fp16,
                          MatrixType::fp16>(): {
            auto a_ptrs =
                reinterpret_cast<const float16* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const float16* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f16f16f16of16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_fp16.data(),
                const_cast<const float16**>(a_ptrs), prepared.lda.data(),
                const_cast<const float16**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_fp16.data(), const_cast<float16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::fp16, MatrixType::fp16, MatrixType::f32,
                          MatrixType::fp16>(): {
            auto a_ptrs =
                reinterpret_cast<const float16* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const float16* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f16f16f16of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_fp16.data(),
                const_cast<const float16**>(a_ptrs), prepared.lda.data(),
                const_cast<const float16**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_fp16.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::f32, MatrixType::fp16, MatrixType::f32,
                          MatrixType::f32>(): {
            // Use precomputed alpha/beta - NO allocation!
            auto a_ptrs =
                reinterpret_cast<const float* const*>(prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const float16* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_f32f16f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_f32.data(),
                const_cast<const float**>(a_ptrs), prepared.lda.data(),
                const_cast<const float16**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s4, MatrixType::f32,
                          MatrixType::f32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s4f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s4, MatrixType::bf16,
                          MatrixType::f32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const int8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16s4f32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const int8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_f32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::u4, MatrixType::f32,
                          MatrixType::f32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<float* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16u4f32of32(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const uint8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_f32.data(), const_cast<float**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::u4, MatrixType::bf16,
                          MatrixType::f32>(): {
            auto a_ptrs = reinterpret_cast<const bfloat16* const*>(
                prepared.a_ptrs.data());
            auto b_ptrs =
                reinterpret_cast<const uint8_t* const*>(prepared.b_ptrs.data());
            auto c_ptrs =
                reinterpret_cast<bfloat16* const*>(prepared.c_ptrs.data());

            aocl_batch_gemm_bf16u4f32obf16(
                prepared.order.data(), prepared.transa.data(),
                prepared.transb.data(), prepared.m.data(), prepared.n.data(),
                prepared.k.data(), prepared.alpha_f32.data(),
                const_cast<const bfloat16**>(a_ptrs), prepared.lda.data(),
                const_cast<const uint8_t**>(b_ptrs), prepared.ldb.data(),
                prepared.beta_f32.data(), const_cast<bfloat16**>(c_ptrs),
                prepared.ldc.data(), prepared.group_count,
                prepared.group_size.data(), prepared.mem_format_a.data(),
                prepared.mem_format_b.data(), metadata);
            break;
        }

        default:
            // No aocl_batch_gemm_* for this (a,b,c,acc) tuple.
            return UALError::UAL_NO_MATCHING_API;
    }

    // Error checking
    for (std::size_t i = 0; i < static_cast<size_t>(prepared.group_count);
         ++i) {
        if (metadata[i]->error_hndl.error_code == DLP_CLSC_NOT_SUPPORTED) {
            return UALError::UAL_NOT_SUPPORTED;
        }
        if (metadata[i]->error_hndl.error_code != DLP_CLSC_SUCCESS) {
            return UALError::UAL_FAILURE;
        }
    }
    return UALError::UAL_SUCCESS;
}

UALError
UalDlp::gemm(md_t         m,
             md_t         n,
             md_t         k,
             void*        matA,
             MatrixType   matA_type,
             MatrixLayout matA_layout,
             bool         matA_transposed,
             char         memFormatA,
             md_t         matA_leadingDim,
             void*        matB,
             MatrixType   matB_type,
             MatrixLayout matB_layout,
             bool         matB_transposed,
             char         memFormatB,
             md_t         matB_leadingDim,
             void*        matC,
             MatrixType   matC_type,
             MatrixLayout matC_layout,
             bool         matC_transposed,
             md_t         matC_leadingDim,
             MatrixType   accType,
             double       alpha,
             double       beta)
{
    // For now, if no postOps are provided, delegate to the original gemm method
    std::unique_ptr<dlp_metadata_t> err_code =
        std::make_unique<dlp_metadata_t>();

    uint64_t type = encode_types(matA_type, matB_type, matC_type, accType);

    char transA = matA_transposed ? 't' : 'n';
    // Reordered B has transposition baked in; pass 'n' to GEMM.
    // This matches the Matrix-based gemm() overload behaviour.
    char transB = (memFormatB == 'r') ? 'n' : (matB_transposed ? 't' : 'n');

    // The underlying aocl_gemm_* API takes a single `order` char shared by
    // A/B/C and has no transc parameter (C is always non-transposed). Mixed
    // layouts or a transposed C cannot be represented, so reject them instead
    // of silently reinterpreting B/C under A's layout.
    if (matA_layout != matB_layout || matA_layout != matC_layout
        || matC_transposed) {
        return UALError::UAL_NOT_SUPPORTED;
    }
    char layoutA = matA_layout == MatrixLayout::ROW_MAJOR ? 'r' : 'c';

    switch (type) {
        case encode_types<MatrixType::f32, MatrixType::f32, MatrixType::f32,
                          MatrixType::f32>(): {
            // For f32 operations, alpha/beta are float type
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            aocl_gemm_f32f32f32of32(
                layoutA, transA, transB, m, n, k, alpha_f32,
                reinterpret_cast<float*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<float*>(matB), matB_leadingDim, memFormatB,
                beta_f32, reinterpret_cast<float*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::bf16, MatrixType::f32,
                          MatrixType::f32>(): {
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            aocl_gemm_bf16bf16f32of32(
                layoutA, transA, transB, m, n, k, alpha_f32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<bfloat16*>(matB), matB_leadingDim, memFormatB,
                beta_f32, reinterpret_cast<float*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::bf16, MatrixType::bf16,
                          MatrixType::f32>(): {
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            aocl_gemm_bf16bf16f32obf16(
                layoutA, transA, transB, m, n, k, alpha_f32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<bfloat16*>(matB), matB_leadingDim, memFormatB,
                beta_f32, reinterpret_cast<bfloat16*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_u8s8s32os32(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<uint8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<int32_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_u8s8s32os8(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<uint8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<int8_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_u8s8s32ou8(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<uint8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<uint8_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_u8s8s32of32(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<uint8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<float*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_u8s8s32obf16(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<uint8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<bfloat16*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_s8s8s32os32(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<int8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<int32_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_s8s8s32os8(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<int8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<int8_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_s8s8s32ou8(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<int8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<uint8_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_s8s8s32of32(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<int8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<float*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_s8s8s32obf16(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<int8_t*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<bfloat16*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }
        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_bf16s8s32obf16(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<bfloat16*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }
        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_bf16s8s32of32(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<float*>(matC), matC_leadingDim,
                err_code.get());
            break;
        }
        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_bf16s8s32os32(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<int32_t*>(matC), matC_leadingDim,
                err_code.get());
            break;
        }
        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_bf16s8s32os8(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<int8_t*>(matC), matC_leadingDim,
                err_code.get());
            break;
        }
        case encode_types<MatrixType::bf16, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_bf16s8s32ou8(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<uint8_t*>(matC), matC_leadingDim,
                err_code.get());
            break;
        }
        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_f32s8s32of32(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<float*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<float*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }
        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_f32s8s32os32(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<float*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<int32_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }
        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_f32s8s32obf16(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<float*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<bfloat16*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }
        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_f32s8s32os8(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<float*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<int8_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }
        case encode_types<MatrixType::f32, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            aocl_gemm_f32s8s32ou8(
                layoutA, transA, transB, m, n, k, alpha_s32,
                reinterpret_cast<float*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_s32, reinterpret_cast<uint8_t*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::fp16, MatrixType::fp16, MatrixType::fp16,
                          MatrixType::fp16>(): {
            // Native FP16 GEMM with FP16 accumulation (f16f16f16of16)
            // Runtime ISA check handled by JIT kernel
            // float16 is a raw uint16_t bit pattern, not a numeric type, so
            // alpha/beta must go through the bit-level IEEE-754 conversion
            // (f32_to_fp16) rather than a plain numeric static_cast.
            float16 alpha_fp16 = ::f32_to_fp16(static_cast<float>(alpha));
            float16 beta_fp16  = ::f32_to_fp16(static_cast<float>(beta));

            aocl_gemm_f16f16f16of16(
                layoutA, transA, transB, m, n, k, alpha_fp16,
                reinterpret_cast<float16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<float16*>(matB), matB_leadingDim, memFormatB,
                beta_fp16, reinterpret_cast<float16*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s4, MatrixType::f32,
                          MatrixType::f32>(): {
            // bf16 × s4 → f32 with f32 accumulation
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            aocl_gemm_bf16s4f32of32(
                layoutA, transA, transB, m, n, k, alpha_f32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_f32, reinterpret_cast<float*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::s4, MatrixType::bf16,
                          MatrixType::f32>(): {
            // bf16 × s4 → bf16 with f32 accumulation
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            aocl_gemm_bf16s4f32obf16(
                layoutA, transA, transB, m, n, k, alpha_f32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<int8_t*>(matB), matB_leadingDim, memFormatB,
                beta_f32, reinterpret_cast<bfloat16*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::u4, MatrixType::f32,
                          MatrixType::f32>(): {
            // bf16 × u4 → f32 with f32 accumulation
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            aocl_gemm_bf16u4f32of32(
                layoutA, transA, transB, m, n, k, alpha_f32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<uint8_t*>(matB), matB_leadingDim, memFormatB,
                beta_f32, reinterpret_cast<float*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        case encode_types<MatrixType::bf16, MatrixType::u4, MatrixType::bf16,
                          MatrixType::f32>(): {
            // bf16 × u4 → bf16 with f32 accumulation
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            aocl_gemm_bf16u4f32obf16(
                layoutA, transA, transB, m, n, k, alpha_f32,
                reinterpret_cast<bfloat16*>(matA), matA_leadingDim, memFormatA,
                reinterpret_cast<uint8_t*>(matB), matB_leadingDim, memFormatB,
                beta_f32, reinterpret_cast<bfloat16*>(matC), matC_leadingDim,
                err_code.get());

            break;
        }

        default:
            return UALError::UAL_FAILURE;
    }

    if (err_code->error_hndl.error_code == DLP_CLSC_NOT_SUPPORTED)
        return UALError::UAL_NOT_SUPPORTED;

    return err_code->error_hndl.error_code == DLP_CLSC_SUCCESS
               ? UALError::UAL_SUCCESS
               : UALError::UAL_FAILURE;
}

} // namespace dlp::testing::classic
