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

/*
 * Example demonstrating the usage of AOCL-DLP's mixed-precision
 * F32 x BF16 -> F32 GEMM operation (aocl_gemm_f32bf16f32of32)
 *
 * A (activations) is F32, B (weights) is BF16, C is F32. A is rounded to
 * BF16 (round-to-nearest-even) inside the kernel, so no separate conversion
 * pass or BF16 copy of A is needed.
 *
 * This example shows how to:
 * 1. Run the GEMM with an F32 A and a plain (non-reordered) BF16 B
 * 2. Reorder B once with the BF16 reorder API (aocl_reorder_bf16bf16f32of32)
 *    and run the GEMM on the reordered B, as done for weights reused across
 *    many calls
 * 3. Check both results against a reference that rounds A to BF16
 *
 * Requires an AVX512-BF16 capable CPU. Supported: row-major storage, A not
 * transposed and not reordered (mem_format_a = 'N').
 */

#include "aocl_dlp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Round a float to BF16 (round-to-nearest-even), as the kernel does for A.
static bfloat16
f32_to_bf16_rne(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return (bfloat16)(bits >> 16);
}

static float
bf16_to_f32(bfloat16 value)
{
    uint32_t bits = ((uint32_t)value) << 16;
    float    result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

// Reference: C = alpha * bf16(A) * B + beta * C, accumulated in F32.
static void
gemm_ref_f32bf16(md_t            m,
                 md_t            n,
                 md_t            k,
                 float           alpha,
                 const float*    a,
                 md_t            lda,
                 const bfloat16* b,
                 md_t            ldb,
                 float           beta,
                 float*          c,
                 md_t            ldc)
{
    for (md_t i = 0; i < m; i++) {
        for (md_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (md_t p = 0; p < k; p++) {
                sum += bf16_to_f32(f32_to_bf16_rne(a[i * lda + p]))
                       * bf16_to_f32(b[p * ldb + j]);
            }
            c[i * ldc + j] = alpha * sum + beta * c[i * ldc + j];
        }
    }
}

static float
max_rel_diff(const float* x, const float* ref, md_t m, md_t n, md_t ld)
{
    float max_diff = 0.0f;
    for (md_t i = 0; i < m; i++) {
        for (md_t j = 0; j < n; j++) {
            float r    = ref[i * ld + j];
            float diff = fabsf(x[i * ld + j] - r) / fmaxf(fabsf(r), 1.0f);
            // Inputs and reference are finite, so a NaN or Inf here is an
            // invalid result; a NaN would also slip past the comparison below.
            if (!isfinite(diff)) {
                return INFINITY;
            }
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }
    return max_diff;
}

static void
print_float_matrix_section(const char*  name,
                           const float* matrix,
                           md_t         rows,
                           md_t         cols,
                           md_t         ld,
                           md_t         max_rows,
                           md_t         max_cols)
{
    printf("%s (%ld x %ld) - showing top-left %ld x %ld:\n", name, (long)rows,
           (long)cols, (long)max_rows, (long)max_cols);
    for (md_t i = 0; i < max_rows && i < rows; i++) {
        for (md_t j = 0; j < max_cols && j < cols; j++) {
            printf("%10.4f ", matrix[i * ld + j]);
        }
        printf("\n");
    }
    printf("\n");
}

int
main()
{
    // Matrix dimensions
    md_t m = 128; // Rows of A and C
    md_t n = 256; // Columns of B and C
    md_t k = 512; // Columns of A and rows of B

    // Leading dimensions (row-major storage)
    md_t lda = k;
    md_t ldb = n;
    md_t ldc = n;

    float alpha = 1.0f;
    float beta  = 0.0f;

    // A rounded to BF16 inside the kernel must not exceed this relative error
    // against the reference (the two differ only in F32 accumulation order).
    const float tolerance = 1.0e-3f;

    float*    a     = (float*)malloc((size_t)lda * m * sizeof(float));
    bfloat16* b     = (bfloat16*)malloc((size_t)ldb * k * sizeof(bfloat16));
    float*    c     = (float*)malloc((size_t)ldc * m * sizeof(float));
    float*    c_ref = (float*)malloc((size_t)ldc * m * sizeof(float));
    bfloat16* b_reordered = NULL;
    int       ret         = -1;

    if (!a || !b || !c || !c_ref) {
        printf("Memory allocation failed\n");
        goto cleanup;
    }

    // A holds values that are not exactly representable in BF16, to show the
    // in-kernel rounding. B is BF16 already (e.g. converted model weights).
    for (md_t i = 0; i < m; i++) {
        for (md_t p = 0; p < k; p++) {
            a[i * lda + p] = 0.01f * (float)((i * 7 + p * 3) % 97) - 0.37f;
        }
    }
    for (md_t p = 0; p < k; p++) {
        for (md_t j = 0; j < n; j++) {
            b[p * ldb + j] =
                f32_to_bf16_rne(0.02f * (float)((p * 5 + j * 11) % 89) - 0.8f);
        }
    }

    memset(c_ref, 0, (size_t)ldc * m * sizeof(float));
    gemm_ref_f32bf16(m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc);

    // 1. GEMM with a plain BF16 B (mem_format_b = 'N').
    dlp_metadata_t metadata;
    memset(&metadata, 0, sizeof(metadata));
    memset(c, 0, (size_t)ldc * m * sizeof(float));

    aocl_gemm_f32bf16f32of32('R', 'N', 'N', m, n, k, alpha, a, lda, 'N', b, ldb,
                             'N', beta, c, ldc, &metadata);
    if (metadata.error_hndl.error_code != DLP_CLSC_SUCCESS) {
        printf("aocl_gemm_f32bf16f32of32 failed, error_code=%d "
               "(AVX512 BF16 required).\n",
               (int)metadata.error_hndl.error_code);
        goto cleanup;
    }

    print_float_matrix_section("Result C, plain B (F32)", c, m, n, ldc, 3, 3);
    float diff_plain = max_rel_diff(c, c_ref, m, n, ldc);
    printf("Plain B: max relative difference vs reference = %e\n\n",
           diff_plain);

    // 2. Reorder B once and reuse it. B is packed exactly as for the BF16 API,
    //    so the BF16 reorder functions are used for this API too.
    dlp_metadata_t meta_reorder;
    memset(&meta_reorder, 0, sizeof(meta_reorder));

    msz_t reorder_bytes = aocl_get_reorder_buf_size_bf16bf16f32of32(
        'R', 'N', 'B', k, n, &meta_reorder);
    if (reorder_bytes == 0
        || meta_reorder.error_hndl.error_code != DLP_CLSC_SUCCESS) {
        printf("Reorder buffer sizing failed, error_code=%d\n",
               (int)meta_reorder.error_hndl.error_code);
        goto cleanup;
    }

    b_reordered = (bfloat16*)malloc(reorder_bytes);
    if (!b_reordered) {
        printf("Memory allocation failed\n");
        goto cleanup;
    }

    aocl_reorder_bf16bf16f32of32('R', 'N', 'B', b, b_reordered, k, n, ldb,
                                 &meta_reorder);
    if (meta_reorder.error_hndl.error_code != DLP_CLSC_SUCCESS) {
        printf("aocl_reorder_bf16bf16f32of32 failed, error_code=%d\n",
               (int)meta_reorder.error_hndl.error_code);
        goto cleanup;
    }

    memset(&metadata, 0, sizeof(metadata));
    memset(c, 0, (size_t)ldc * m * sizeof(float));

    // mem_format_b = 'R' marks B as reordered.
    aocl_gemm_f32bf16f32of32('R', 'N', 'N', m, n, k, alpha, a, lda, 'N',
                             b_reordered, ldb, 'R', beta, c, ldc, &metadata);
    if (metadata.error_hndl.error_code != DLP_CLSC_SUCCESS) {
        printf("aocl_gemm_f32bf16f32of32 (reordered B) failed, "
               "error_code=%d\n",
               (int)metadata.error_hndl.error_code);
        goto cleanup;
    }

    print_float_matrix_section("Result C, reordered B (F32)", c, m, n, ldc, 3,
                               3);
    float diff_reordered = max_rel_diff(c, c_ref, m, n, ldc);
    printf("Reordered B: max relative difference vs reference = %e\n\n",
           diff_reordered);

    if ((diff_plain <= tolerance) && (diff_reordered <= tolerance)) {
        printf("PASSED: results match the BF16-rounded-A reference "
               "(tolerance %e)\n",
               tolerance);
        ret = 0;
    } else {
        printf("FAILED: results exceed tolerance %e\n", tolerance);
    }

cleanup:
    free(a);
    free(b);
    free(c);
    free(c_ref);
    free(b_reordered);

    return ret;
}
