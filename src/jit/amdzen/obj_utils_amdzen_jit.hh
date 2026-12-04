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

#include "kernels/kernel_base.hh"
#include "utils/obj_utils.hh"

namespace dlp::utils {

// Copying all of dlp_gemm_post_op_attr is the cost the old by-value
// dlp_execute_kernel argument used to pay, and the cost the primary
// objStateRestoreGuard still pays. The kernel only advances
// post_op_c_i, post_op_c_j, and b_sum_offset, which must be restored
// before the caller reuses the attribute. This specialization snapshots
// and restores those three fields, and does nothing for a null pointer.
template<>
struct objStateRestoreGuard<dlp_gemm_post_op_attr>
{
    objStateRestoreGuard(dlp_gemm_post_op_attr* actualObj)
        : actualObj(actualObj)
        , post_op_c_i(actualObj ? actualObj->post_op_c_i : 0)
        , post_op_c_j(actualObj ? actualObj->post_op_c_j : 0)
        , b_sum_offset(actualObj ? actualObj->b_sum_offset : 0)
    {
    }

    ~objStateRestoreGuard()
    {
        if (actualObj != nullptr) {
            actualObj->post_op_c_i  = post_op_c_i;
            actualObj->post_op_c_j  = post_op_c_j;
            actualObj->b_sum_offset = b_sum_offset;
        }
    }

    objStateRestoreGuard(const objStateRestoreGuard&)            = delete;
    objStateRestoreGuard& operator=(const objStateRestoreGuard&) = delete;
    objStateRestoreGuard(objStateRestoreGuard&&)                 = delete;
    objStateRestoreGuard& operator=(objStateRestoreGuard&&)      = delete;

  private:
    dlp_gemm_post_op_attr* actualObj;
    uint64_t               post_op_c_i;
    uint64_t               post_op_c_j;
    uint64_t               b_sum_offset;
};

// Of all the fields of dlp_gemm_quant_op_attr, the quant kernels only
// modify three:
//   - grp_post_op_i: row base of the M-fringe tile (host executeKernel).
//   - grp_post_op_j: column base, advanced across the n tiles (host
//     executeKernel and the M1 quant GEMV JIT code).
//   - grp_post_op_k: K-group base. The JIT/host path only reads it, but the
//     classic gemv_m group kernel assigns it, so it is covered here too for
//     when those kernels share the frame's attribute.
// The rest (scale/zero-point pointers and lengths, group_size,
// lda/ldb/sum_ld, ...) is read-only. This specialization snapshots and
// restores just those three fields, and does nothing for a null pointer.
template<>
struct objStateRestoreGuard<dlp_gemm_quant_op_attr>
{
    objStateRestoreGuard(dlp_gemm_quant_op_attr* actualObj)
        : actualObj(actualObj)
        , grp_post_op_i(actualObj ? actualObj->grp_post_op_i : 0)
        , grp_post_op_j(actualObj ? actualObj->grp_post_op_j : 0)
        , grp_post_op_k(actualObj ? actualObj->grp_post_op_k : 0)
    {
    }

    ~objStateRestoreGuard()
    {
        if (actualObj != nullptr) {
            actualObj->grp_post_op_i = grp_post_op_i;
            actualObj->grp_post_op_j = grp_post_op_j;
            actualObj->grp_post_op_k = grp_post_op_k;
        }
    }

    objStateRestoreGuard(const objStateRestoreGuard&)            = delete;
    objStateRestoreGuard& operator=(const objStateRestoreGuard&) = delete;
    objStateRestoreGuard(objStateRestoreGuard&&)                 = delete;
    objStateRestoreGuard& operator=(objStateRestoreGuard&&)      = delete;

  private:
    dlp_gemm_quant_op_attr* actualObj;
    uint64_t                grp_post_op_i;
    uint64_t                grp_post_op_j;
    uint64_t                grp_post_op_k;
};

// Of all the fields of dlp_gemm_pre_op_attr, the WOQ kernels only modify
// pre_op_b_j (column base, advanced across the n tiles in host
// executeWidenInKernel and classic BF16x{s4,u4} kernels). The rest
// (scale_factor / zero_point pointers, lengths, types, dims, pre_op_b_i,
// group_size, pre_op_ld) is read-only. This specialization snapshots and
// restores just pre_op_b_j, and does nothing for a null pointer.
template<>
struct objStateRestoreGuard<dlp_gemm_pre_op_attr>
{
    objStateRestoreGuard(dlp_gemm_pre_op_attr* actualObj)
        : actualObj(actualObj)
        , pre_op_b_j(actualObj ? actualObj->pre_op_b_j : 0)
    {
    }

    ~objStateRestoreGuard()
    {
        if (actualObj != nullptr) {
            actualObj->pre_op_b_j = pre_op_b_j;
        }
    }

    objStateRestoreGuard(const objStateRestoreGuard&)            = delete;
    objStateRestoreGuard& operator=(const objStateRestoreGuard&) = delete;
    objStateRestoreGuard(objStateRestoreGuard&&)                 = delete;
    objStateRestoreGuard& operator=(objStateRestoreGuard&&)      = delete;

  private:
    dlp_gemm_pre_op_attr* actualObj;
    md_t                  pre_op_b_j;
};

} // namespace dlp::utils
