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
 */

#include "adaptors/ref/gemm_ref.hh"
#include "utils/conversion_utils.hh"

namespace dlp::testing::classic::ref {

using dlp::testing::utils::bf16_to_f32;
using dlp::testing::utils::f32_to_bf16_vcvtneps2bf16;

void
aocl_gemm_f32bf16f32of32_ref(const char      order,
                             const char      transa,
                             const char      transb,
                             const md_t      m,
                             const md_t      n,
                             const md_t      k,
                             float           alpha,
                             const float*    A,
                             int             lda,
                             const bfloat16* B,
                             int             ldb,
                             float           beta,
                             float*          C,
                             int             ldc,
                             dlp_metadata_t* /*post_ops*/)
{
    const bool row_major = (order == 'R' || order == 'r');
    const bool a_trans   = (transa == 'T' || transa == 't');
    const bool b_trans   = (transb == 'T' || transb == 't');

    md_t i, j, l;
    for (i = 0; i < m; ++i) {
        for (j = 0; j < n; ++j) {
            float           sum = 0.0f;
            const float*    a_ptr;
            const bfloat16* b_ptr;
            int             a_stride, b_stride;

            if (row_major != a_trans) {
                a_ptr    = A + i * lda;
                a_stride = 1;
            } else {
                a_ptr    = A + i;
                a_stride = lda;
            }

            if (row_major != b_trans) {
                b_ptr    = B + j;
                b_stride = ldb;
            } else {
                b_ptr    = B + j * ldb;
                b_stride = 1;
            }

            // BLAS contract: A and B are not referenced when alpha == 0.
            if (alpha != 0.0f) {
                const float*    a_k = a_ptr;
                const bfloat16* b_k = b_ptr;
                for (l = 0; l < k; ++l) {
                    // The API rounds A to BF16 with VCVTNEPS2BF16 semantics
                    // (RNE, denormals flushed to zero).
                    sum += bf16_to_f32(f32_to_bf16_vcvtneps2bf16(*a_k))
                           * bf16_to_f32(*b_k);
                    a_k += a_stride;
                    b_k += b_stride;
                }
            }

            float* c_ij = row_major ? &C[i * ldc + j] : &C[j * ldc + i];
            // C is not read when beta == 0 so NaN/Inf in C cannot propagate.
            *c_ij = (beta != 0.0f) ? alpha * sum + beta * *c_ij : alpha * sum;
        }
    }
}

} // namespace dlp::testing::classic::ref
