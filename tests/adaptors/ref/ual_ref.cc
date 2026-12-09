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

#define _USE_MATH_DEFINES

/**
 * @file ual_ref.cc
 * @brief Implementation of the Reference Unified Abstraction Layer
 *
 * This file contains the implementation of the reference-based UAL, providing
 * basic matrix operations with support for various data types, memory
 * layouts, and virtual transposition.
 */

#include "adaptors/ref/ual_ref.hh"
#include "adaptors/ref/gemm_ref.hh"
#include "adaptors/ref/ual_plan_ref.hh"
#include "framework/operation.hh"
#include "utils/conversion_utils.hh"
#include "utils/matrix_conversion_utils.hh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <type_traits>
#include <variant>

extern "C"
{
#include "aocl_dlp.h"
}

namespace dlp::testing::classic {

using dlp::testing::framework::BatchGroup;
using dlp::testing::framework::Matrix;
using dlp::testing::framework::MatrixType;
using dlp::testing::framework::UALError;
using dlp::testing::utils::bf16_to_f32;

namespace {

    /**
     * @brief Create and optionally initialize a temporary matrix for type
     * conversion
     * @tparam IntermediateT Intermediate type (float or int32_t)
     * @param C Destination matrix (provides dimensions and layout)
     * @param beta Beta value for initialization (0 = skip initialization)
     * @return Temporary matrix with same dimensions/layout as C
     */
    template<typename IntermediateT>
    Matrix createAndInitializeTempMatrix(const Matrix& C, IntermediateT beta)
    {
        // Determine MatrixType from IntermediateT
        MatrixType tempType;
        if constexpr (std::is_same_v<IntermediateT, float>) {
            tempType = MatrixType::f32;
        } else if constexpr (std::is_same_v<IntermediateT, int32_t>) {
            tempType = MatrixType::s32;
        }

        // Create temporary matrix matching C's layout and dimensions
        md_t   M = C.getEffectiveRows();
        md_t   N = C.getEffectiveCols();
        Matrix temp(M, N, tempType, C.getLayout(), C.getLeadingDimension());

        // Initialize with beta*C if beta != 0
        if (beta != static_cast<IntermediateT>(0)) {
            if constexpr (std::is_same_v<IntermediateT, int32_t>) {
                // Integer-accumulate GEMM (u8s8/s8s8 -> s32): the input C is
                // quantized into the s32 accumulator. A direct
                // copyMatrixTo<int32_t> would TRUNCATE a fractional C
                // (e.g. 0.75 -> 0), which diverges from DLP. Instead route
                // through the shared float conversion path: copyToMatrix<float>
                // converts float -> s32 via std::rint (round-to-nearest-even,
                // honoring FE_TONEAREST) with saturation, matching DLP's
                // quantization of C (e.g. 0.75 -> 1, 0.5 -> 0). First
                // materialize C as float (exact), then convert into the s32
                const size_t count = temp.getDataSizeBytes() / sizeof(int32_t);
                std::unique_ptr<float[]> c_as_float(new float[count]);
                dlp::testing::utils::copyMatrixTo<float>(
                    C, c_as_float.get(), temp.getLeadingDimension(),
                    temp.getLayout());
                dlp::testing::utils::copyToMatrix<float>(
                    c_as_float.get(), temp.getLeadingDimension(), temp,
                    temp.getLayout());
            } else {
                dlp::testing::utils::copyMatrixTo<IntermediateT>(
                    C, reinterpret_cast<IntermediateT*>(temp.getData()),
                    temp.getLeadingDimension(), temp.getLayout());
            }
        }

        return temp;
    }

} // anonymous namespace

/**
 * @brief Constructor for UalRef
 *
 * Initializes a reference-based Unified Abstraction Layer implementation.
 */
UalRef::UalRef()
    : IUal(UALType::REF)
{
}

std::unique_ptr<dlp::testing::framework::IUalPlan>
UalRef::createPlan()
{
    return std::make_unique<RefUalPlan>();
}

UALType
UalRef::getUALType() const
{
    return UALType::REF;
}

/**
 * @brief Templated helper function for matrix reordering
 *
 * @tparam T Data type of the matrix elements
 * @param in Input matrix
 * @param out Output matrix (already created)
 * @param input_rows Number of input rows
 * @param input_cols Number of input columns
 * @param layout Matrix layout (ROW_MAJOR or COLUMN_MAJOR)
 * @param transposed Whether input matrix is transposed
 * @return bool Success status
 */
template<typename T>
bool
reorderTyped(const Matrix& in,
             Matrix&       out,
             md_t          input_rows,
             md_t          input_cols,
             MatrixLayout  layout,
             bool          transposed)
{
    const T* src_data = reinterpret_cast<const T*>(in.getData());
    T*       dst_data = reinterpret_cast<T*>(out.getData());

    md_t src_ld = in.getLeadingDimension();
    md_t dst_ld = out.getLeadingDimension();

    // Pre-calculate bounds for efficiency
    size_t max_src_elements = in.getDataSizeBytes() / sizeof(T);
    size_t max_dst_elements = out.getDataSizeBytes() / sizeof(T);

    // Copy data with proper layout handling using templated helper
    auto copyMatrix = [&](auto getSrcIndex, auto getDstIndex) {
        for (iter_t i = 0; i < input_rows; ++i) {
            for (iter_t j = 0; j < input_cols; ++j) {
                auto src_idx = getSrcIndex(i, j, src_ld);
                auto dst_idx = getDstIndex(i, j, dst_ld);

                // Optimized bounds check - check once per row if possible
                if (static_cast<size_t>(src_idx) < max_src_elements
                    && static_cast<size_t>(dst_idx) < max_dst_elements) {
                    dst_data[dst_idx] = src_data[src_idx];
                }
            }
        }
    };

    if (layout == MatrixLayout::ROW_MAJOR) {
        if (transposed) {
            // Input is transposed: src[i][j] represents logical[j][i]
            // Output is not transposed: dst[i][j] represents logical[i][j]
            // So we need: dst[j][i] = src[i][j]
            copyMatrix([](md_t i, md_t j, md_t ld) { return i * ld + j; },
                       [](md_t i, md_t j, md_t ld) { return j * ld + i; });
        } else {
            // Direct copy for non-transposed matrices
            copyMatrix([](md_t i, md_t j, md_t ld) { return i * ld + j; },
                       [](md_t i, md_t j, md_t ld) { return i * ld + j; });
        }
    } else { // COLUMN_MAJOR
        if (transposed) {
            // Input is transposed column-major: src[j][i] represents
            // logical[i][j] Output is non-transposed column-major: dst[i][j]
            // represents logical[i][j] So we need: dst[i][j] = src[j][i]
            copyMatrix([](md_t i, md_t j, md_t ld) { return j * ld + i; },
                       [](md_t i, md_t j, md_t ld) { return i * ld + j; });
        } else {
            // Direct copy for non-transposed matrices
            copyMatrix([](md_t i, md_t j, md_t ld) { return j * ld + i; },
                       [](md_t i, md_t j, md_t ld) { return j * ld + i; });
        }
    }

    return true;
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
 * @param M M dimension (unused by Ref)
 * @param transA Whether A is transposed (unused by Ref)
 * @param group_scale Optional symmetric-quantization group-scale parameters
 *                    (unused by Ref)
 * @return UALError Error code indicating success or failure
 */
UALError
UalRef::reorder(const Matrix& in,
                Matrix&       out,
                MatrixType    A_type,
                MatrixType    B_type,
                MatrixType    C_type,
                MatrixType    accType,
                md_t          M,
                bool          transA,
                const GroupScaleParam* /*group_scale*/,
                const WOQParam* /*woq*/)
{
    // M and transA are unused by reference implementation
    (void)M;
    (void)transA;
    /*
        Reordering operation in reference is
        1. Apply transpose if needed
        2. Copy the data to a new matrix with the leading dimension same as
             in row major if m x n matrix n is leading dim
             in column major if m x n matrix m is leading dim
        3. Set this new matrix as the output matrix
    */

    // Get input matrix properties
    md_t         input_rows = in.getRows();
    md_t         input_cols = in.getCols();
    MatrixType   input_type = in.getMatrixType();
    MatrixLayout layout     = in.getLayout();
    bool         transposed = in.isTransposed();

    // The A_type, B_type, C_type parameters provide context about the GEMM
    // operation where this reordered matrix will be used. This enables
    // optimizations based on the full type combination, handling edge cases
    // where mixed precision is involved. For reference implementation, we use
    // the input type but could apply different reordering strategies based on
    // the GEMM context.

    // For reordering, we need to determine the output matrix dimensions
    // If the input matrix is transposed, we need to swap dimensions to get the
    // logical layout

    md_t output_rows, output_cols, min_leading_dim;
    if (transposed) {
        // Swap dimensions to match logical layout (like DLP does)
        output_rows = input_cols;
        output_cols = input_rows;
    } else {
        // Keep same dimensions
        output_rows = input_rows;
        output_cols = input_cols;
    }

    // Calculate minimum required leading dimension for the reordered matrix
    if (layout == MatrixLayout::ROW_MAJOR) {
        // For row-major: leading dimension should be >= number of columns
        min_leading_dim = output_cols;
    } else {
        // For column-major: leading dimension should be >= number of rows
        min_leading_dim = output_rows;
    }

    // Create output matrix with minimum required leading dimension
    // The reordered matrix is no longer transposed (data is physically
    // reordered)
    out = Matrix(output_rows, output_cols, input_type, layout, min_leading_dim,
                 false, // not transposed after reordering
                 true   // mark as reordered
    );

    // Templated reorder implementation to avoid code duplication
    bool success = false;
    switch (input_type) {
        case MatrixType::f32:
            success = reorderTyped<float>(in, out, input_rows, input_cols,
                                          layout, transposed);
            break;
        case MatrixType::bf16:
            success = reorderTyped<bfloat16>(in, out, input_rows, input_cols,
                                             layout, transposed);
            break;
        case MatrixType::fp16:
            success = reorderTyped<float16>(in, out, input_rows, input_cols,
                                            layout, transposed);
            break;
        case MatrixType::u8:
            success = reorderTyped<uint8_t>(in, out, input_rows, input_cols,
                                            layout, transposed);
            break;
        case MatrixType::s8:
            success = reorderTyped<int8_t>(in, out, input_rows, input_cols,
                                           layout, transposed);
            break;
        default:
            // For other data types, return not supported
            return UALError::UAL_NOT_SUPPORTED;
    }

    return success ? UALError::UAL_SUCCESS : UALError::UAL_FAILURE;
}

/**
 * @brief Internal implementation of reorder with direct parameter access
 *
 * @param A Pointer to matrix data
 * @param AType Type of matrix data
 * @param rows Number of rows
 * @param cols Number of columns
 * @param leadingDim Leading dimension
 * @param layout Memory layout
 * @param transposed Whether the matrix is transposed
 * @param accType Target accumulation type
 * @return bool Success status
 */
bool
UalRef::reorder(void*        A,
                MatrixType   AType,
                uint32_t     rows,
                uint32_t     cols,
                uint32_t     leadingDim,
                MatrixLayout layout,
                bool         transposed,
                MatrixType   accType)
{
    // Implementation would depend on reference library calls
    // This is a placeholder
    return true;
}

/**
 * @brief Validate GEMM parameters for correctness
 *
 * This function follows the exact logic from AOCL_DLP_GEMM_CHECK macro in
 * aocl_dlp_gemm_check.h
 *
 * @param A First input matrix
 * @param B Second input matrix
 * @param C Output matrix
 * @param hasMetadata Whether the plan has post-ops metadata
 * @param group_size Group size along K (0 is valid; means one group over full
 * K)
 * @return bool True if parameters are valid, false otherwise
 */
bool
UalRef::checkValidGemmParams(const Matrix& A,
                             const Matrix& B,
                             const Matrix& C,
                             bool          hasMetadata,
                             md_t          group_size)
{
    // Get GEMM operation dimensions (logical dimensions)
    uint32_t m = A.getEffectiveRows(); // Rows of A (and C)
    uint32_t n = B.getEffectiveCols(); // Cols of B (and C)
    uint32_t k = A.getEffectiveCols(); // Cols of A, Rows of B

    bool col_stored = (A.getLayout() == MatrixLayout::COLUMN_MAJOR);
    bool row_stored = (A.getLayout() == MatrixLayout::ROW_MAJOR);

    bool nota = !A.isTransposed(); // not transposed A
    bool notb = !B.isTransposed(); // not transposed B
    bool ta   = A.isTransposed();  // transposed A
    bool tb   = B.isTransposed();  // transposed B

    if (col_stored) {
        switch (A.getMatrixType()) {
            case MatrixType::u8:
                return false;
            case MatrixType::s8:
                if (hasMetadata)
                    return false;
                break;

            case MatrixType::f32:
            case MatrixType::bf16:
                break;
            default:
                // Unsupported matrix type
                break;
        }
    }

    // All matrices should have the same layout
    if (A.getLayout() != B.getLayout() || A.getLayout() != C.getLayout()) {
        return false;
    }

    // Check basic dimensions - must be positive (same as macro: m <= 0, n <= 0,
    // k <= 0)
    if (m <= 0) {
        return false; // info = 4 in macro
    }
    if (n <= 0) {
        return false; // info = 5 in macro
    }
    if (k <= 0) {
        return false; // info = 6 in macro
    }

    // Check dimension compatibility for matrix multiplication
    if (A.getEffectiveCols() != B.getEffectiveRows()) {
        return false;
    }

    // Matrix A leading dimension checks (info = 9 in macro)
    // For reordered matrices, skip the leading dimension check as they have
    // custom layouts
    if (!A.isReordered()) {
        if (row_stored
            && ((nota && (A.getLeadingDimension() < k))
                || (ta && (A.getLeadingDimension() < m)))) {
            return false;
        }
        if (col_stored
            && ((nota && (A.getLeadingDimension() < m))
                || (ta && (A.getLeadingDimension() < k)))) {
            return false;
        }
    } else {
        return false;
    }

    // Matrix B leading dimension checks (info = 12 in macro)
    // For reordered matrices, skip the leading dimension check as they have
    // custom layouts
    if (!B.isReordered()) {
        if (row_stored
            && ((notb && (B.getLeadingDimension() < n))
                || (tb && (B.getLeadingDimension() < k)))) {
            return false;
        }
        if (col_stored
            && ((notb && (B.getLeadingDimension() < k))
                || (tb && (B.getLeadingDimension() < n)))) {
            return false;
        }
    } else {
        if (row_stored) {
            if (notb && (B.getLeadingDimension() < B.getCols())) {
                return false;
            }
            if (tb && (B.getLeadingDimension() < B.getRows())) {
                return false;
            }
        } else {
            return false;
        }
    }

    // Matrix C leading dimension checks (info = 16 in macro)
    // C is never reordered, so always check
    if (row_stored && (C.getLeadingDimension() < n)) {
        return false;
    }
    if (col_stored && (C.getLeadingDimension() < m)) {
        return false;
    }

    // group_size: must be <= k, non-negative; 0 means one group over full k.
    if ((group_size > k) || (group_size < 0)) {
        return false;
    }

    return true;
}

// Core GEMM
/**
 * @brief Public GEMM interface that unpacks Matrix objects
 *
 * @param A First input matrix
 * @param B Second input matrix
 * @param C Output matrix
 * @param accType Accumulation type
 * @param alpha Scaling factor for A*B
 * @param beta Scaling factor for C
 * @return bool Success status
 */
bool
UalRef::gemm(const Matrix& A,
             const Matrix& B,
             Matrix&       C,
             MatrixType    accType,
             double        alpha,
             double        beta)
{
    // Validation Check Removed Intentionally
    uint64_t type = encode_types(A.getMatrixType(), B.getMatrixType(),
                                 C.getMatrixType(), accType);

    char transA = A.isTransposed() ? 't' : 'n';
    char transB = B.isReordered() ? 'n' : (B.isTransposed() ? 't' : 'n');
    // char transC = C.isTransposed() ? 't' : 'n';

    char layoutA = A.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c';
    // char layoutB = B.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c';
    // char layoutC = C.getLayout() == MatrixLayout::ROW_MAJOR ? 'r' : 'c';

    // Might have 'p' for packed
    char isAReordered = A.isReordered() ? 'r' : 'n';
    char isBReordered = B.isReordered() ? 'r' : 'n';

    switch (type) {
        case encode_types<MatrixType::f32, MatrixType::f32, MatrixType::f32,
                          MatrixType::f32>(): {
            // For f32 operations, alpha/beta are float type
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            dlp::testing::classic::ref::aocl_gemm_f32f32f32of32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_f32,
                reinterpret_cast<const float*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const float*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_f32,
                reinterpret_cast<float*>(C.getMatrixData().getMatrixPtr()),
                static_cast<int>(C.getLeadingDimension()), nullptr);

            return true;
        }

        case encode_types<MatrixType::bf16, MatrixType::bf16, MatrixType::f32,
                          MatrixType::f32>(): {
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            dlp::testing::classic::ref::aocl_gemm_bf16bf16f32of32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_f32,
                reinterpret_cast<const bfloat16*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const bfloat16*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_f32,
                reinterpret_cast<float*>(C.getMatrixData().getMatrixPtr()),
                static_cast<int>(C.getLeadingDimension()), nullptr);

            return true;
        }

        case encode_types<MatrixType::bf16, MatrixType::bf16, MatrixType::bf16,
                          MatrixType::f32>(): {
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            // Use f32 output with conversion to bf16
            Matrix tempC_f32 =
                createAndInitializeTempMatrix<float>(C, beta_f32);

            dlp::testing::classic::ref::aocl_gemm_bf16bf16f32of32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_f32,
                reinterpret_cast<const bfloat16*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const bfloat16*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_f32,
                reinterpret_cast<float*>(tempC_f32.getData()),
                static_cast<int>(tempC_f32.getLeadingDimension()), nullptr);

            // Convert f32 to bf16
            dlp::testing::utils::copyToMatrix<float>(
                reinterpret_cast<const float*>(tempC_f32.getData()),
                tempC_f32.getLeadingDimension(), C, tempC_f32.getLayout());

            return true;
        }

        case encode_types<MatrixType::fp16, MatrixType::fp16, MatrixType::fp16,
                          MatrixType::fp16>(): {
            // Native FP16 accumulation (accumulator type is fp16, not f32!)
            // Use proper f32_to_fp16 conversion instead of static_cast
            // static_cast<float16>(double) would truncate to uint16, NOT
            // convert to fp16!
            float16 alpha_fp16 =
                dlp::testing::utils::f32_to_fp16(static_cast<float>(alpha));
            float16 beta_fp16 =
                dlp::testing::utils::f32_to_fp16(static_cast<float>(beta));

            dlp::testing::classic::ref::aocl_gemm_f16f16f16of16_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_fp16,
                reinterpret_cast<const float16*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const float16*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_fp16,
                reinterpret_cast<float16*>(C.getMatrixData().getMatrixPtr()),
                static_cast<int>(C.getLeadingDimension()), nullptr);

            return true;
        }

        // A=fp16, B=fp16, C=f32, accum=fp16 (native FP16 fma; F32 only at
        // the post-ops boundary). alpha/beta arrive as f32 from the test
        // harness and must be widened via f32_to_fp16 (NOT
        // static_cast<float16>) to match the kernel's FP16 alpha/beta
        // contract bit-for-bit.
        case encode_types<MatrixType::fp16, MatrixType::fp16, MatrixType::f32,
                          MatrixType::fp16>(): {
            float16 alpha_fp16 =
                dlp::testing::utils::f32_to_fp16(static_cast<float>(alpha));
            float16 beta_fp16 =
                dlp::testing::utils::f32_to_fp16(static_cast<float>(beta));

            dlp::testing::classic::ref::aocl_gemm_f16f16f16of32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_fp16,
                reinterpret_cast<const float16*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const float16*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_fp16,
                reinterpret_cast<float*>(C.getMatrixData().getMatrixPtr()),
                static_cast<int>(C.getLeadingDimension()), nullptr);

            return true;
        }

        case encode_types<MatrixType::f32, MatrixType::fp16, MatrixType::f32,
                          MatrixType::f32>(): {
            // F32×FP16→F32 mixed-precision reference
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            dlp::testing::classic::ref::aocl_gemm_f32f16f32of32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_f32,
                reinterpret_cast<const float*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const float16*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_f32,
                reinterpret_cast<float*>(C.getMatrixData().getMatrixPtr()),
                static_cast<int>(C.getLeadingDimension()), nullptr);

            return true;
        }

        case encode_types<MatrixType::f32, MatrixType::bf16, MatrixType::f32,
                          MatrixType::f32>(): {
            float alpha_f32 = static_cast<float>(alpha);
            float beta_f32  = static_cast<float>(beta);

            dlp::testing::classic::ref::aocl_gemm_f32bf16f32of32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_f32,
                reinterpret_cast<const float*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const bfloat16*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_f32,
                reinterpret_cast<float*>(C.getMatrixData().getMatrixPtr()),
                static_cast<int>(C.getLeadingDimension()), nullptr);

            return true;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            // For u8/s8 operations, alpha/beta are int32_t type
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            dlp::testing::classic::ref::aocl_gemm_u8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const uint8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(C.getMatrixData().getMatrixPtr()),
                static_cast<int>(C.getLeadingDimension()), nullptr);

            return true;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::s32,
                          MatrixType::s32>(): {
            // For s8/s8 operations, alpha/beta are int32_t type
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            dlp::testing::classic::ref::aocl_gemm_s8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const int8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(C.getMatrixData().getMatrixPtr()),
                static_cast<int>(C.getLeadingDimension()), nullptr);

            return true;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            // Use s32 output with conversion to f32
            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_u8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const uint8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            // Convert s32 to f32
            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::fp16,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_u8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const uint8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            // Use s32 output with conversion to s8
            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_u8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const uint8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            // Convert s32 to s8 with saturation
            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }
        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            // Use s32 output with conversion to u8
            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_u8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const uint8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            // Convert s32 to u8 with saturation
            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        case encode_types<MatrixType::u8, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            // Use s32 output with conversion to bf16
            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_u8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const uint8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            // Convert s32 to bf16
            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::f32,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            // Use s32 output with conversion to f32
            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_s8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const int8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            // Convert s32 to f32
            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::fp16,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_s8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const int8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::s8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            // Use s32 output with conversion to s8
            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_s8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const int8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            // Convert s32 to s8 with saturation
            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::bf16,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            // Use s32 output with conversion to bf16
            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_s8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const int8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            // Convert s32 to bf16
            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        case encode_types<MatrixType::s8, MatrixType::s8, MatrixType::u8,
                          MatrixType::s32>(): {
            int32_t alpha_s32 = static_cast<int32_t>(alpha);
            int32_t beta_s32  = static_cast<int32_t>(beta);

            // Use s32 output with conversion to u8
            Matrix tempC_s32 =
                createAndInitializeTempMatrix<int32_t>(C, beta_s32);

            dlp::testing::classic::ref::aocl_gemm_s8s8s32os32_ref(
                layoutA, transA, transB, A.getEffectiveRows(),
                B.getEffectiveCols(), A.getEffectiveCols(), alpha_s32,
                reinterpret_cast<const int8_t*>(
                    A.getMatrixData().getMatrixPtr()),
                static_cast<int>(A.getLeadingDimension()),
                reinterpret_cast<const int8_t*>(
                    B.getMatrixData().getMatrixPtr()),
                static_cast<int>(B.getLeadingDimension()), beta_s32,
                reinterpret_cast<int32_t*>(tempC_s32.getData()),
                static_cast<int>(tempC_s32.getLeadingDimension()), nullptr);

            // Convert s32 to u8 with saturation
            dlp::testing::utils::copyToMatrix<int32_t>(
                reinterpret_cast<const int32_t*>(tempC_s32.getData()),
                tempC_s32.getLeadingDimension(), C, tempC_s32.getLayout());

            return true;
        }

        default:
            return false;
    }
}

/**
 * @brief Apply element-wise post-operation to a matrix
 */
template<>
void
UalRef::applyPostOperation(Matrix& matrix,
                           const dlp::testing::framework::ElementWiseParam& op)
{
    switch (op.getOperation()) {
        case dlp::testing::framework::ElementWiseOperation::Relu:
            applyRelu(matrix);
            break;
        case dlp::testing::framework::ElementWiseOperation::Prelu:
            applyPrelu(matrix, op.getAlpha());
            break;
        case dlp::testing::framework::ElementWiseOperation::Gelu_Tanh:
            applyGeluTanh(matrix);
            break;
        case dlp::testing::framework::ElementWiseOperation::Gelu_Erf:
            applyGeluErf(matrix);
            break;
        case dlp::testing::framework::ElementWiseOperation::Clip:
            applyClip(matrix, op.getAlpha(), op.getBeta());
            break;
        case dlp::testing::framework::ElementWiseOperation::Swish:
            applySwish(matrix, op.getAlpha());
            break;
        case dlp::testing::framework::ElementWiseOperation::Tanh:
            applyTanh(matrix);
            break;
        case dlp::testing::framework::ElementWiseOperation::Sigmoid:
            applySigmoid(matrix);
            break;
        case dlp::testing::framework::ElementWiseOperation::Mish:
            applyMish(matrix);
            break;
        default:
            break;
    }
}

/**
 * @brief Apply scale post-operation to a matrix
 */
template<>
void
UalRef::applyPostOperation(Matrix&                                    matrix,
                           const dlp::testing::framework::ScaleParam& op)
{
    applyScale(matrix, op.getScaleFactor(), op.getScaleFactorDim(),
               op.getZeroPoint());
}

/**
 * @brief Apply bias post-operation to a matrix
 */
template<>
void
UalRef::applyPostOperation(Matrix&                                   matrix,
                           const dlp::testing::framework::BiasParam& op)
{
    applyBias(matrix, op.getBias(), op.getScaleFactor(), op.getZeroPoint());
}

/**
 * @brief Apply matrix add post-operation to a matrix
 */
template<>
void
UalRef::applyPostOperation(Matrix& matrix,
                           const dlp::testing::framework::MatrixAddParam& op)
{
    applyMatrixAdd(matrix, op.getMatrix(), op.getScaleFactor());
}

/**
 * @brief Apply matrix multiply post-operation to a matrix
 */
template<>
void
UalRef::applyPostOperation(Matrix& matrix,
                           const dlp::testing::framework::MatrixMulParam& op)
{
    applyMatrixMul(matrix, op.getMatrix(), op.getScaleFactor());
}

/**
 * @brief Apply A_Quant post-operation to a matrix
 * @note This is a no-op for the reference implementation as quantization
 *       is handled inline in the aocl_gemm_bf16s8s32of32_ref or
 *       aocl_gemm_f32s8s32of32_ref functions
 */
template<>
void
UalRef::applyPostOperation(Matrix&                                     matrix,
                           const dlp::testing::framework::AQuantParam& op)
{
}

/**
 * @brief Apply WOQ post-operation to a matrix
 * @note No-op for ref: WOQ (B scale/zp) is applied inline in
 *       aocl_gemm_bf16s4f32of32_ref and aocl_gemm_bf16u4f32of32_ref
 */
template<>
void
UalRef::applyPostOperation(Matrix&                                  matrix,
                           const dlp::testing::framework::WOQParam& op)
{
}

std::vector<UALError>
UalRef::batch_gemm(std::vector<BatchGroup>& groups, MatrixType accType)
{
    std::vector<UALError> group_status(groups.size(),
                                       UALError::UAL_NOT_EXECUTED);

    for (std::size_t group_index = 0; group_index < groups.size();
         ++group_index) {
        auto& group = groups[group_index];
        if (!group.validate()) {
            group_status[group_index] = UALError::UAL_FAILURE;
            return group_status;
        }

        // Validate group_size - must be positive (0 is invalid)
        if (group.size() <= 0) {
            group_status[group_index] = UALError::UAL_FAILURE;
            return group_status;
        }

        for (std::size_t i = 0; i < group.A_matrices.size(); ++i) {
            auto plan = createPlan();
            plan->configureFrom(group.A_matrices[i], group.B_matrices[i],
                                group.C_matrices[i], accType, group.alpha,
                                group.beta);
            for (const auto& p : group.post_op_params) {
                if (p) {
                    plan->addPostOp(p->clone());
                }
            }
            if (group.a_quant) {
                plan->setAQuant(
                    std::make_unique<dlp::testing::framework::AQuantParam>(
                        *group.a_quant));
            }
            if (group.group_scale) {
                plan->setGroupScale(
                    std::make_unique<dlp::testing::framework::GroupScaleParam>(
                        *group.group_scale));
            }
            if (group.woq) {
                plan->setWOQ(
                    std::make_unique<dlp::testing::framework::WOQParam>(
                        *group.woq));
            }
            plan->prepare();
            plan->setBuffers(group.A_matrices[i], group.B_matrices[i],
                             group.C_matrices[i]);
            UALError status = plan->execute();
            if (status != UALError::UAL_SUCCESS) {
                group_status[group_index] = status;
                return group_status;
            }
        }
        group_status[group_index] = UALError::UAL_SUCCESS;
    }

    return group_status;
}

void
UalRef::batch_prepare_metadata(PreparedBatchGemmArgs& args)
{
    // Reference implementation doesn't use backend-specific metadata
    // No-op: Reference just iterates over groups and calls gemm individually
    (void)args; // Suppress unused parameter warning
}

UALError
UalRef::batch_gemm(const PreparedBatchGemmArgs& prepared)
{
    // Reference implementation doesn't optimize with metadata
    // Just delegate to the existing batch_gemm implementation
    // Note: This is not optimal but maintains correctness for reference

    // Since the reference doesn't track the original groups after prepare,
    // we just return success. The benchmark will use batch_prepare_metadata
    // followed by this method for DLP, but reference doesn't need it.
    // For testing, test_batch_gemm.cc uses the vector<BatchGroup> variant.

    // For now, just indicate not supported to force use of vector<BatchGroup>
    // variant
    return UALError::UAL_NOT_SUPPORTED;
}

UALError
UalRef::gemm(md_t         m,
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
    // For now, this is a stub implementation that returns failure
    // indicating the operation is not supported in the reference implementation
    // TODO: Implement reference GEMM logic if needed for benchmarking
    return UALError::UAL_FAILURE;
}

// Helper function to copy and convert source matrix to s32 matrix
// src can have any layout/transposition, dst_s32 is always simple row-major
void
UalRef::copyAndConvertToS32(const Matrix& src, Matrix& dst_s32)
{
    md_t rows   = src.getEffectiveRows();
    md_t cols   = src.getEffectiveCols();
    md_t src_ld = src.getLeadingDimension();
    md_t dst_ld = dst_s32.getLeadingDimension();

    int32_t*     dst_data       = reinterpret_cast<int32_t*>(dst_s32.getData());
    MatrixLayout src_layout     = src.getLayout();
    bool         src_transposed = src.isTransposed();

    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            // Calculate source index accounting for layout and transposition
            size_t src_idx;
            if (src_transposed) {
                src_idx = (src_layout == MatrixLayout::ROW_MAJOR)
                              ? (static_cast<size_t>(j) * src_ld + i)
                              : (static_cast<size_t>(i) * src_ld + j);
            } else {
                src_idx = (src_layout == MatrixLayout::ROW_MAJOR)
                              ? (static_cast<size_t>(i) * src_ld + j)
                              : (static_cast<size_t>(j) * src_ld + i);
            }

            // Destination: simple row-major
            size_t dst_idx = static_cast<size_t>(i) * dst_ld + j;

            float src_value = dlp::testing::utils::convertTo<float>(
                src.getData(), src.getMatrixType(), src_idx);
            dst_data[dst_idx] = static_cast<int32_t>(src_value);
        }
    }
}

// Helper function to convert s32 matrix to target integer type with saturation
// src_s32 is always simple row-major, dst can have any layout/transposition
void
UalRef::convertS32MatrixToTarget(const Matrix& src_s32,
                                 Matrix&       dst,
                                 MatrixType    targetType)
{
    md_t rows   = dst.getEffectiveRows();
    md_t cols   = dst.getEffectiveCols();
    md_t src_ld = src_s32.getLeadingDimension();
    md_t dst_ld = dst.getLeadingDimension();

    const int32_t* src_data =
        reinterpret_cast<const int32_t*>(src_s32.getData());
    MatrixLayout dst_layout     = dst.getLayout();
    bool         dst_transposed = dst.isTransposed();

    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            // Source: simple row-major
            size_t src_idx = static_cast<size_t>(i) * src_ld + j;

            // Calculate destination index accounting for layout and
            // transposition
            size_t dst_idx;
            if (dst_transposed) {
                dst_idx = (dst_layout == MatrixLayout::ROW_MAJOR)
                              ? (static_cast<size_t>(j) * dst_ld + i)
                              : (static_cast<size_t>(i) * dst_ld + j);
            } else {
                dst_idx = (dst_layout == MatrixLayout::ROW_MAJOR)
                              ? (static_cast<size_t>(i) * dst_ld + j)
                              : (static_cast<size_t>(j) * dst_ld + i);
            }

            float value = static_cast<float>(src_data[src_idx]);
            dlp::testing::utils::convertFrom<float>(dst.getData(), targetType,
                                                    dst_idx, value);
        }
    }
}

// Helper function to copy and convert source matrix to f32 matrix
// src can have any layout/transposition, dst_f32 is always simple row-major
void
UalRef::copyAndConvertToF32(const Matrix& src, Matrix& dst_f32)
{
    md_t rows   = src.getEffectiveRows();
    md_t cols   = src.getEffectiveCols();
    md_t src_ld = src.getLeadingDimension();
    md_t dst_ld = dst_f32.getLeadingDimension();

    float*       dst_data       = reinterpret_cast<float*>(dst_f32.getData());
    MatrixLayout src_layout     = src.getLayout();
    MatrixLayout dst_layout     = dst_f32.getLayout();
    bool         src_transposed = src.isTransposed();

    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            // Calculate source index accounting for layout and transposition
            size_t src_idx;
            if (src_transposed) {
                src_idx = (src_layout == MatrixLayout::ROW_MAJOR)
                              ? (static_cast<size_t>(j) * src_ld + i)
                              : (static_cast<size_t>(i) * src_ld + j);
            } else {
                src_idx = (src_layout == MatrixLayout::ROW_MAJOR)
                              ? (static_cast<size_t>(i) * src_ld + j)
                              : (static_cast<size_t>(j) * src_ld + i);
            }

            // Calculate destination index based on layout
            size_t dst_idx = (dst_layout == MatrixLayout::ROW_MAJOR)
                                 ? (static_cast<size_t>(i) * dst_ld + j)
                                 : (static_cast<size_t>(j) * dst_ld + i);

            dst_data[dst_idx] = dlp::testing::utils::convertTo<float>(
                src.getData(), src.getMatrixType(), src_idx);
        }
    }
}

// Helper function to convert f32 matrix to target type with proper
// rounding/saturation. src_f32 is always simple row-major, dst can have any
// layout/transposition
void
UalRef::convertF32MatrixToTarget(const Matrix& src_f32,
                                 Matrix&       dst,
                                 MatrixType    targetType)
{
    md_t rows   = dst.getEffectiveRows();
    md_t cols   = dst.getEffectiveCols();
    md_t src_ld = src_f32.getLeadingDimension();
    md_t dst_ld = dst.getLeadingDimension();

    const float* src_data   = reinterpret_cast<const float*>(src_f32.getData());
    MatrixLayout src_layout = src_f32.getLayout();
    MatrixLayout dst_layout = dst.getLayout();
    bool         dst_transposed = dst.isTransposed();

    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            // Calculate source index based on source layout
            size_t src_idx = (src_layout == MatrixLayout::ROW_MAJOR)
                                 ? (static_cast<size_t>(i) * src_ld + j)
                                 : (static_cast<size_t>(j) * src_ld + i);

            // Calculate destination index accounting for layout and
            // transposition
            size_t dst_idx;
            if (dst_transposed) {
                dst_idx = (dst_layout == MatrixLayout::ROW_MAJOR)
                              ? (static_cast<size_t>(j) * dst_ld + i)
                              : (static_cast<size_t>(i) * dst_ld + j);
            } else {
                dst_idx = (dst_layout == MatrixLayout::ROW_MAJOR)
                              ? (static_cast<size_t>(i) * dst_ld + j)
                              : (static_cast<size_t>(j) * dst_ld + i);
            }

            dlp::testing::utils::convertFrom<float>(dst.getData(), targetType,
                                                    dst_idx, src_data[src_idx]);
        }
    }
}

// Unified postop helper that handles type conversion
void
UalRef::applyUnifiedPostOp(Matrix&                             matrix,
                           std::function<void(float*, size_t)> operation)
{
    MatrixType original_type = matrix.getMatrixType();

    // If already f32, apply operation directly with proper indexing
    if (original_type == MatrixType::f32) {
        float* data = reinterpret_cast<float*>(matrix.getData());
        md_t   rows = matrix.getRows();
        md_t   cols = matrix.getCols();
        md_t   ld   = matrix.getLeadingDimension();

        // Apply operation element by element with proper leading dimension
        // handling
        for (iter_t i = 0; i < rows; ++i) {
            for (iter_t j = 0; j < cols; ++j) {
                size_t idx = (matrix.getLayout() == MatrixLayout::ROW_MAJOR)
                                 ? (static_cast<size_t>(i) * ld + j)
                                 : (static_cast<size_t>(j) * ld + i);
                float  temp_val = data[idx];
                operation(&temp_val, 1);
                data[idx] = temp_val;
            }
        }
        return;
    }

    // For other types, convert to float, apply operation, convert back
    md_t rows = matrix.getRows();
    md_t cols = matrix.getCols();
    md_t ld   = cols; // Use simple row-major layout for temp matrix

    // Create temporary float matrix
    std::unique_ptr<float[]> temp_data(new float[rows * ld]);

    // Convert to float
    if (!dlp::testing::utils::copyMatrixTo<float>(matrix, temp_data.get(), ld,
                                                  MatrixLayout::ROW_MAJOR)) {
        return;
    }

    // Apply operation in float with proper indexing
    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            size_t idx      = static_cast<size_t>(i) * ld + j;
            float  temp_val = temp_data[idx];
            operation(&temp_val, 1);
            temp_data[idx] = temp_val;
        }
    }

    if (dlp::testing::utils::isIntegerType(original_type)) {
        dlp::testing::utils::truncateF32ToMicro(
            temp_data.get(), static_cast<size_t>(rows) * cols);
    }

    // Convert back to original type
    dlp::testing::utils::copyToMatrix<float>(temp_data.get(), ld, matrix,
                                             MatrixLayout::ROW_MAJOR);
}

// Helper methods for specific operations
void
UalRef::applyRelu(Matrix& matrix)
{
    applyUnifiedPostOp(matrix, [](float* data, size_t size) {
        for (std::size_t i = 0; i < size; ++i) {
            data[i] = std::max(0.0f, data[i]);
        }
    });
}

void
UalRef::applyPrelu(Matrix& matrix, const Matrix* alpha)
{
    MatrixType original_type = matrix.getMatrixType();

    // Get alpha value
    float alpha_val = 0.01f; // Default alpha
    if (alpha) {
        alpha_val = dlp::testing::utils::convertTo<float>(
            alpha->getData(), alpha->getMatrixType(), 0);
    }

    // If already f32, apply directly
    if (original_type == MatrixType::f32) {
        float* data = reinterpret_cast<float*>(matrix.getData());
        md_t   rows = matrix.getRows();
        md_t   cols = matrix.getCols();
        md_t   ld   = matrix.getLeadingDimension();

        // Apply PReLU element by element with proper leading dimension handling
        for (iter_t i = 0; i < rows; ++i) {
            for (iter_t j = 0; j < cols; ++j) {
                size_t idx = (matrix.getLayout() == MatrixLayout::ROW_MAJOR)
                                 ? (static_cast<size_t>(i) * ld + j)
                                 : (static_cast<size_t>(j) * ld + i);
                if (data[idx] < 0.0f) {
                    data[idx] *= alpha_val;
                }
            }
        }
        return;
    }

    // For other types, convert to float, apply operation, convert back
    md_t rows = matrix.getRows();
    md_t cols = matrix.getCols();
    md_t ld   = cols; // Use simple row-major layout for temp matrix

    // Create temporary float matrix
    std::unique_ptr<float[]> temp_data(new float[rows * ld]);

    // Convert to float
    if (!dlp::testing::utils::copyMatrixTo<float>(matrix, temp_data.get(), ld,
                                                  MatrixLayout::ROW_MAJOR)) {
        return;
    }

    // Apply PReLU in float
    size_t size = rows * cols;
    for (std::size_t i = 0; i < size; ++i) {
        if (temp_data[i] < 0.0f) {
            temp_data[i] *= alpha_val;
        }
    }

    // Convert back to original type
    dlp::testing::utils::copyToMatrix<float>(temp_data.get(), ld, matrix,
                                             MatrixLayout::ROW_MAJOR);
}

void
UalRef::applyGeluTanh(Matrix& matrix)
{
    applyUnifiedPostOp(matrix, [](float* data, size_t size) {
        for (std::size_t i = 0; i < size; ++i) {
            float x = data[i];
            float tanh_arg =
                std::sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x);
            data[i] = 0.5f * x * (1.0f + std::tanh(tanh_arg));
        }
    });
}

void
UalRef::applyGeluErf(Matrix& matrix)
{
    applyUnifiedPostOp(matrix, [](float* data, size_t size) {
        for (std::size_t i = 0; i < size; ++i) {
            float x = data[i];
            data[i] = 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
        }
    });
}

void
UalRef::applyClip(Matrix& matrix, const Matrix* lower, const Matrix* upper)
{
    float lower_val = -6.0f; // Default lower bound
    float upper_val = 6.0f;  // Default upper bound

    // Support any datatype for lower bound (alpha parameter)
    if (lower) {
        lower_val = dlp::testing::utils::convertTo<float>(
            lower->getData(), lower->getMatrixType(), 0);
    }
    // Support any datatype for upper bound (beta parameter)
    if (upper) {
        upper_val = dlp::testing::utils::convertTo<float>(
            upper->getData(), upper->getMatrixType(), 0);
    }

    applyUnifiedPostOp(
        matrix, [lower_val, upper_val](float* data, size_t size) {
            for (std::size_t i = 0; i < size; ++i) {
                data[i] = std::max(lower_val, std::min(upper_val, data[i]));
            }
        });
}

/**
 * @brief Apply Swish activation function to matrix elements
 *
 * Swish activation: swish(x) = x * sigmoid(alpha*x) = x / (1 + e^(-alpha*x))
 * where sigmoid(y) = 1 / (1 + e^(-y))
 *
 * @param matrix Matrix on which Swish activation function is to be applied
 * @param alpha Scaling factor for the sigmoid (default: 2.0)
 */
void
UalRef::applySwish(Matrix& matrix, const Matrix* alpha)
{
    // Get alpha value
    float alpha_val = 2.0f; // Default alpha(=2.0f)
    if (alpha) {
        alpha_val = dlp::testing::utils::convertTo<float>(
            alpha->getData(), alpha->getMatrixType(), 0);
    }

    applyUnifiedPostOp(matrix, [alpha_val](float* data, size_t size) {
        for (std::size_t i = 0; i < size; ++i) {
            float x = data[i];
            data[i] = x / (1.0f + std::exp(-(alpha_val)*x));
        }
    });
}

void
UalRef::applyTanh(Matrix& matrix)
{
    applyUnifiedPostOp(matrix, [](float* data, size_t size) {
        for (std::size_t i = 0; i < size; ++i) {
            data[i] = std::tanh(data[i]);
        }
    });
}

void
UalRef::applySigmoid(Matrix& matrix)
{
    applyUnifiedPostOp(matrix, [](float* data, size_t size) {
        for (std::size_t i = 0; i < size; ++i) {
            data[i] = 1.0f / (1.0f + std::exp(-data[i]));
        }
    });
}

/**
 * @brief Apply Mish activation function to matrix elements
 *
 * Mish: mish(x) = x * tanh(softplus(x))
 *      softplus(x) = max(x, 0) + log1p(exp(-|x|))   (numerically stable)
 *
 * @param matrix Matrix on which Mish activation function is to be applied
 */
void
UalRef::applyMish(Matrix& matrix)
{
    applyUnifiedPostOp(matrix, [](float* data, size_t size) {
        for (std::size_t i = 0; i < size; ++i) {
            float x  = data[i];
            float sp = std::fmax(x, 0.f) + std::log1p(std::exp(-std::fabs(x)));
            data[i]  = x * std::tanh(sp);
        }
    });
}

void
UalRef::applyScale(Matrix&       matrix,
                   const Matrix* scaleFactor,
                   ParamDim      sfDim,
                   const Matrix* zeroPoint)
{
    bool has_sf         = (scaleFactor != nullptr);
    bool has_zero_point = (zeroPoint != nullptr);

    if (!has_sf && !has_zero_point)
        return;

    // Use explicit dimension — no shape inference.
    bool per_row     = has_sf && (sfDim == ParamDim::PerToken);
    bool per_channel = has_sf && (sfDim == ParamDim::PerChannel);
    bool per_channel_zp =
        has_zero_point && ((zeroPoint->getRows() * zeroPoint->getCols()) > 1);

    if (!per_row && !per_channel && !per_channel_zp) {
        float scale = has_sf ? dlp::testing::utils::convertTo<float>(
                                   scaleFactor->getData(),
                                   scaleFactor->getMatrixType(), 0)
                             : 1.0f;
        float zp    = 0.0f;
        if (has_zero_point) {
            zp = dlp::testing::utils::convertTo<float>(
                zeroPoint->getData(), zeroPoint->getMatrixType(), 0);
        }
        applyUnifiedPostOp(matrix, [scale, zp](float* data, size_t size) {
            for (std::size_t i = 0; i < size; ++i) {
                data[i] = data[i] * scale + zp;
            }
        });
        return;
    }

    md_t rows = matrix.getRows();
    md_t cols = matrix.getCols();
    md_t ld   = matrix.getLeadingDimension();

    md_t                     scale_size = 0;
    std::unique_ptr<float[]> scale_data;
    if (has_sf) {
        scale_size = scaleFactor->getRows() * scaleFactor->getCols();
        scale_data.reset(new float[scale_size]);
        for (iter_t i = 0; i < scale_size; ++i) {
            scale_data[i] = dlp::testing::utils::convertTo<float>(
                scaleFactor->getData(), scaleFactor->getMatrixType(), i);
        }
    }

    md_t                     zp_size = 0;
    std::unique_ptr<float[]> zp_data;
    if (has_zero_point) {
        zp_size = zeroPoint->getRows() * zeroPoint->getCols();
        zp_data.reset(new float[zp_size]);
        for (iter_t i = 0; i < zp_size; ++i) {
            zp_data[i] = dlp::testing::utils::convertTo<float>(
                zeroPoint->getData(), zeroPoint->getMatrixType(), i);
        }
    }

    if (matrix.getMatrixType() == MatrixType::f32) {
        float* data = reinterpret_cast<float*>(matrix.getData());

        for (iter_t i = 0; i < rows; ++i) {
            for (iter_t j = 0; j < cols; ++j) {
                // per_row: index by row; per_channel: index by column
                float  scale = has_sf ? (per_row ? scale_data[i % scale_size]
                                                 : scale_data[j % scale_size])
                                      : 1.0f;
                float  zp    = has_zero_point ? zp_data[j % zp_size] : 0.0f;
                size_t idx   = (matrix.getLayout() == MatrixLayout::ROW_MAJOR)
                                   ? (static_cast<size_t>(i) * ld + j)
                                   : (static_cast<size_t>(j) * ld + i);
                data[idx]    = data[idx] * scale + zp;
            }
        }
        return;
    }

    // For other types, convert to float, apply operation, convert back
    md_t temp_ld = cols; // Use simple row-major layout for temp matrix

    // Create temporary float matrix
    std::unique_ptr<float[]> temp_data(new float[rows * temp_ld]);

    // Convert to float
    if (!dlp::testing::utils::copyMatrixTo<float>(
            matrix, temp_data.get(), temp_ld, MatrixLayout::ROW_MAJOR)) {
        return;
    }

    // Apply scaling in float
    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            float  scale   = has_sf ? (per_row ? scale_data[i % scale_size]
                                               : scale_data[j % scale_size])
                                    : 1.0f;
            float  zp      = has_zero_point ? zp_data[j % zp_size] : 0.0f;
            size_t idx     = static_cast<size_t>(i) * temp_ld + j;
            temp_data[idx] = temp_data[idx] * scale + zp;
        }
    }

    // Convert back to original type
    dlp::testing::utils::copyToMatrix<float>(temp_data.get(), temp_ld, matrix,
                                             MatrixLayout::ROW_MAJOR);
}

void
UalRef::applyBias(Matrix&       matrix,
                  const Matrix& bias,
                  const Matrix* scaleFactor,
                  const Matrix* zeroPoint)
{
    md_t bias_size = bias.getRows() * bias.getCols();

    // Convert bias to float array
    std::unique_ptr<float[]> bias_data(new float[bias_size]);
    for (iter_t i = 0; i < bias_size; ++i) {
        bias_data[i] = dlp::testing::utils::convertTo<float>(
            bias.getData(), bias.getMatrixType(), i);
    }

    // Apply dequantization to bias if scale factor or zero point is provided
    if (scaleFactor || zeroPoint) {
        // Determine if per-tensor or per-channel
        bool per_channel_sf =
            scaleFactor
            && ((scaleFactor->getRows() * scaleFactor->getCols()) > 1);
        bool per_channel_zp =
            zeroPoint && ((zeroPoint->getRows() * zeroPoint->getCols()) > 1);

        if (!per_channel_sf && !per_channel_zp) {
            // Per-tensor: single scale and zero point
            float scale = 1.0f;
            float zp    = 0.0f;
            if (scaleFactor) {
                scale = dlp::testing::utils::convertTo<float>(
                    scaleFactor->getData(), scaleFactor->getMatrixType(), 0);
            }
            if (zeroPoint) {
                zp = dlp::testing::utils::convertTo<float>(
                    zeroPoint->getData(), zeroPoint->getMatrixType(), 0);
            }
            // Dequantize: bias = (bias - zp) * scale
            for (iter_t i = 0; i < bias_size; ++i) {
                bias_data[i] = (bias_data[i] - zp) * scale;
            }
        } else {
            // Per-channel: scale and/or zero point arrays
            std::unique_ptr<float[]> scale_data;
            std::unique_ptr<float[]> zp_data;
            md_t                     scale_size = 1;
            md_t                     zp_size    = 1;

            if (scaleFactor) {
                scale_size = scaleFactor->getRows() * scaleFactor->getCols();
                scale_data.reset(new float[scale_size]);
                for (iter_t i = 0; i < scale_size; ++i) {
                    scale_data[i] = dlp::testing::utils::convertTo<float>(
                        scaleFactor->getData(), scaleFactor->getMatrixType(),
                        i);
                }
            }
            if (zeroPoint) {
                zp_size = zeroPoint->getRows() * zeroPoint->getCols();
                zp_data.reset(new float[zp_size]);
                for (iter_t i = 0; i < zp_size; ++i) {
                    zp_data[i] = dlp::testing::utils::convertTo<float>(
                        zeroPoint->getData(), zeroPoint->getMatrixType(), i);
                }
            }

            // Dequantize per-channel: bias = (bias - zp) * scale
            for (iter_t i = 0; i < bias_size; ++i) {
                float scale  = scaleFactor ? scale_data[i % scale_size] : 1.0f;
                float zp     = zeroPoint ? zp_data[i % zp_size] : 0.0f;
                bias_data[i] = (bias_data[i] - zp) * scale;
            }
        }
    }

    // If matrix is already f32, apply directly
    if (matrix.getMatrixType() == MatrixType::f32) {
        float* data = reinterpret_cast<float*>(matrix.getData());
        md_t   rows = matrix.getRows();
        md_t   cols = matrix.getCols();
        md_t   ld   = matrix.getLeadingDimension();

        // Apply bias to each row/column depending on bias size
        for (iter_t i = 0; i < rows; ++i) {
            for (iter_t j = 0; j < cols; ++j) {
                size_t idx = (matrix.getLayout() == MatrixLayout::ROW_MAJOR)
                                 ? (static_cast<size_t>(i) * ld + j)
                                 : (static_cast<size_t>(j) * ld + i);
                size_t bias_idx = j % bias_size; // Broadcast bias
                data[idx] += bias_data[bias_idx];
            }
        }
        return;
    }

    // For other types, convert to float, apply operation, convert back
    md_t rows = matrix.getRows();
    md_t cols = matrix.getCols();
    md_t ld   = cols; // Use simple row-major layout for temp matrix

    // Create temporary float matrix
    std::unique_ptr<float[]> temp_data(new float[rows * ld]);

    // Convert to float
    if (!dlp::testing::utils::copyMatrixTo<float>(matrix, temp_data.get(), ld,
                                                  MatrixLayout::ROW_MAJOR)) {
        return;
    }

    // Apply bias in float
    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            size_t idx      = static_cast<size_t>(i) * ld + j;
            size_t bias_idx = j % bias_size; // Broadcast bias
            temp_data[idx] += bias_data[bias_idx];
        }
    }

    // Convert back to original type
    dlp::testing::utils::copyToMatrix<float>(temp_data.get(), ld, matrix,
                                             MatrixLayout::ROW_MAJOR);
}

void
UalRef::applyMatrixAdd(Matrix&       matrix,
                       const Matrix& addMatrix,
                       const Matrix* scaleFactor)
{
    bool has_sf = (scaleFactor != nullptr);
    bool per_channel =
        has_sf && ((scaleFactor->getRows() * scaleFactor->getCols()) > 1);

    // Prepare scale factor data for per-channel case
    md_t                     scale_size = 1;
    std::unique_ptr<float[]> scale_data;
    float                    scalar_scale = 1.0f;

    if (has_sf) {
        if (per_channel) {
            scale_size = scaleFactor->getRows() * scaleFactor->getCols();
            scale_data.reset(new float[scale_size]);
            for (iter_t i = 0; i < scale_size; ++i) {
                scale_data[i] = dlp::testing::utils::convertTo<float>(
                    scaleFactor->getData(), scaleFactor->getMatrixType(), i);
            }
        } else {
            scalar_scale = dlp::testing::utils::convertTo<float>(
                scaleFactor->getData(), scaleFactor->getMatrixType(), 0);
        }
    }

    // If both matrices are f32, apply directly
    if (matrix.getMatrixType() == MatrixType::f32
        && addMatrix.getMatrixType() == MatrixType::f32) {
        float*       data = reinterpret_cast<float*>(matrix.getData());
        const float* add_data =
            reinterpret_cast<const float*>(addMatrix.getData());

        md_t rows          = matrix.getRows();
        md_t cols          = matrix.getCols();
        md_t matrix_ld     = matrix.getLeadingDimension();
        md_t add_matrix_ld = addMatrix.getLeadingDimension();

        // Apply matrix addition with proper leading dimension handling
        for (iter_t i = 0; i < rows; ++i) {
            for (iter_t j = 0; j < cols; ++j) {
                size_t matrix_idx =
                    (matrix.getLayout() == MatrixLayout::ROW_MAJOR)
                        ? (static_cast<size_t>(i) * matrix_ld + j)
                        : (static_cast<size_t>(j) * matrix_ld + i);
                size_t add_idx =
                    (addMatrix.getLayout() == MatrixLayout::ROW_MAJOR)
                        ? (static_cast<size_t>(i) * add_matrix_ld + j)
                        : (static_cast<size_t>(j) * add_matrix_ld + i);
                // Use per-channel scale if available, otherwise use scalar
                float scale = per_channel ? scale_data[j % scale_size]
                                          : scalar_scale;
                data[matrix_idx] += add_data[add_idx] * scale;
            }
        }
        return;
    }

    // For other types, convert to float, apply operation, convert back
    md_t rows = matrix.getRows();
    md_t cols = matrix.getCols();
    md_t ld   = cols; // Use simple row-major layout for temp matrix

    // Create temporary float matrices
    std::unique_ptr<float[]> temp_matrix(new float[rows * ld]);
    std::unique_ptr<float[]> temp_add(new float[rows * ld]);

    // Convert both matrices to float
    if (!dlp::testing::utils::copyMatrixTo<float>(matrix, temp_matrix.get(), ld,
                                                  MatrixLayout::ROW_MAJOR)
        || !dlp::testing::utils::copyMatrixTo<float>(
            addMatrix, temp_add.get(), ld, MatrixLayout::ROW_MAJOR)) {
        return;
    }

    // Apply matrix addition in float with proper indexing
    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            size_t idx = static_cast<size_t>(i) * ld + j;
            // Use per-channel scale if available, otherwise use scalar
            float scale = per_channel ? scale_data[j % scale_size]
                                      : scalar_scale;
            temp_matrix[idx] += temp_add[idx] * scale;
        }
    }

    // Convert back to original type
    dlp::testing::utils::copyToMatrix<float>(temp_matrix.get(), ld, matrix,
                                             MatrixLayout::ROW_MAJOR);
}

void
UalRef::applyMatrixMul(Matrix&       matrix,
                       const Matrix& mulMatrix,
                       const Matrix* scaleFactor)
{
    bool has_sf = (scaleFactor != nullptr);
    bool per_channel =
        has_sf && ((scaleFactor->getRows() * scaleFactor->getCols()) > 1);

    // Prepare scale factor data for per-channel case
    md_t                     scale_size = 1;
    std::unique_ptr<float[]> scale_data;
    float                    scalar_scale = 1.0f;

    if (has_sf) {
        if (per_channel) {
            scale_size = scaleFactor->getRows() * scaleFactor->getCols();
            scale_data.reset(new float[scale_size]);
            for (iter_t i = 0; i < scale_size; ++i) {
                scale_data[i] = dlp::testing::utils::convertTo<float>(
                    scaleFactor->getData(), scaleFactor->getMatrixType(), i);
            }
        } else {
            scalar_scale = dlp::testing::utils::convertTo<float>(
                scaleFactor->getData(), scaleFactor->getMatrixType(), 0);
        }
    }

    // If both matrices are f32, apply directly
    if (matrix.getMatrixType() == MatrixType::f32
        && mulMatrix.getMatrixType() == MatrixType::f32) {
        float*       data = reinterpret_cast<float*>(matrix.getData());
        const float* mul_data =
            reinterpret_cast<const float*>(mulMatrix.getData());

        md_t rows          = matrix.getRows();
        md_t cols          = matrix.getCols();
        md_t matrix_ld     = matrix.getLeadingDimension();
        md_t mul_matrix_ld = mulMatrix.getLeadingDimension();

        // Apply matrix multiplication with proper leading dimension handling
        for (iter_t i = 0; i < rows; ++i) {
            for (iter_t j = 0; j < cols; ++j) {
                size_t matrix_idx =
                    (matrix.getLayout() == MatrixLayout::ROW_MAJOR)
                        ? (static_cast<size_t>(i) * matrix_ld + j)
                        : (static_cast<size_t>(j) * matrix_ld + i);
                size_t mul_idx =
                    (mulMatrix.getLayout() == MatrixLayout::ROW_MAJOR)
                        ? (static_cast<size_t>(i) * mul_matrix_ld + j)
                        : (static_cast<size_t>(j) * mul_matrix_ld + i);
                // Use per-channel scale if available, otherwise use scalar
                float scale = per_channel ? scale_data[j % scale_size]
                                          : scalar_scale;
                data[matrix_idx] *= mul_data[mul_idx] * scale;
            }
        }
        return;
    }

    // For other types, convert to float, apply operation, convert back
    md_t rows = matrix.getRows();
    md_t cols = matrix.getCols();
    md_t ld   = cols; // Use simple row-major layout for temp matrix

    // Create temporary float matrices
    std::unique_ptr<float[]> temp_matrix(new float[rows * ld]);
    std::unique_ptr<float[]> temp_mul(new float[rows * ld]);

    // Convert both matrices to float
    if (!dlp::testing::utils::copyMatrixTo<float>(matrix, temp_matrix.get(), ld,
                                                  MatrixLayout::ROW_MAJOR)
        || !dlp::testing::utils::copyMatrixTo<float>(
            mulMatrix, temp_mul.get(), ld, MatrixLayout::ROW_MAJOR)) {
        return;
    }

    // Apply element-wise multiplication in float with proper indexing
    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < cols; ++j) {
            size_t idx = static_cast<size_t>(i) * ld + j;
            // Use per-channel scale if available, otherwise use scalar
            float scale = per_channel ? scale_data[j % scale_size]
                                      : scalar_scale;
            temp_matrix[idx] *= temp_mul[idx] * scale;
        }
    }

    // Convert back to original type
    dlp::testing::utils::copyToMatrix<float>(temp_matrix.get(), ld, matrix,
                                             MatrixLayout::ROW_MAJOR);
}

template<>
void
UalRef::applyPostOperation(Matrix&                                  matrix,
                           const dlp::testing::framework::GluParam& op)
{
    // Dispatch to the per-variant implementation. No default case: a future
    // GluOperation left unhandled here triggers a -Wswitch compiler warning.
    switch (op.getOperation()) {
        case GluOperation::GatedSwiglu:
            applyGatedSwiglu(matrix);
            break;
        case GluOperation::GatedSwigluAndMul:
            applyGatedSwigluAndMul(matrix);
            break;
    }
}

void
UalRef::applyGluHalfWidth(Matrix&                                   matrix,
                          const std::function<float(float, float)>& op)
{
    // Operates on the f32 post-op intermediate (M x 2I). For each row, the low
    // I = cols/2 columns are overwritten with op(gate, up) computed from the
    // column-interleaved (gate = col 2j, up = col 2j+1) pair; columns [I, 2I)
    // are left as-is. The gate/up interleaving is along the N (column) axis, so
    // element addressing must honor the storage layout: row-major uses a column
    // stride of 1 and a row stride of ld; column-major uses a row stride of 1
    // and a column stride of ld. Processing j in increasing order is alias-safe
    // in BOTH layouts: writing output column j never clobbers a source column
    // 2j'/2j'+1 of a later j' (all > j), and each row's writes only touch that
    // same row's elements, so distinct rows never interfere.
    float*     data     = reinterpret_cast<float*>(matrix.getData());
    const md_t rows     = matrix.getRows();
    const md_t cols     = matrix.getCols(); // = 2I
    const md_t ld       = matrix.getLeadingDimension();
    const md_t I        = cols / 2;
    const bool rowMajor = (matrix.getLayout() == MatrixLayout::ROW_MAJOR);

    for (iter_t i = 0; i < rows; ++i) {
        for (iter_t j = 0; j < I; ++j) {
            const size_t gateIdx = rowMajor
                                       ? (static_cast<size_t>(i) * ld + 2 * j)
                                       : (static_cast<size_t>(2 * j) * ld + i);
            const size_t upIdx =
                rowMajor ? (static_cast<size_t>(i) * ld + 2 * j + 1)
                         : (static_cast<size_t>(2 * j + 1) * ld + i);
            const size_t outIdx = rowMajor ? (static_cast<size_t>(i) * ld + j)
                                           : (static_cast<size_t>(j) * ld + i);
            const float  gate   = data[gateIdx];
            const float  up     = data[upIdx];
            data[outIdx]        = op(gate, up);
        }
    }
}

void
UalRef::applyGatedSwiglu(Matrix& matrix)
{
    // silu(gate) * up  (unclamped; no runtime scalars).
    applyGluHalfWidth(matrix, [](float gate, float up) {
        const float silu = gate / (1.0f + std::exp(-gate));
        return silu * up;
    });
}

void
UalRef::applyGatedSwigluAndMul(Matrix& matrix)
{
    // (clip(up,-limit,limit)+1) * clip(gate,max=limit)
    //                          * sigmoid(alpha*clip(gate,max=limit))
    // OAI constants baked in, mirroring the kernel.
    applyGluHalfWidth(matrix, [](float gate, float up) {
        constexpr float kAlpha = 1.702f;
        constexpr float kLimit = 7.0f;
        const float     g      = std::min(gate, kLimit);
        const float     u      = std::max(-kLimit, std::min(up, kLimit));
        return (u + 1.0f) * g / (1.0f + std::exp(-kAlpha * g));
    });
}

} // namespace dlp::testing::classic
