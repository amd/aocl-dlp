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
 * Batch GEMM for asymmetric weight-only quantization (WOQ):
 * C = alpha * A * B + beta * C
 * - A: bfloat16, B: unsigned 4-bit (u4) quantized, C: float or bfloat16.
 * - B must be provided in reordered format.
 * - Both scale factor and zero point are required for asymmetric WOQ.
 * - Two output variants: aocl_batch_gemm_bf16u4f32of32 (float C),
 *   aocl_batch_gemm_bf16u4f32obf16 (bfloat16 C).
 */

#include "aocl_dlp_gemm_check.h"
#include "classic/aocl_gemm_interface_apis.h"
#include "config/dlp_gemm_config.h"
#include "dlp_gemm_5loop_interface_apis.h"
#include "dlp_gemm_post_ops.h"
#include "dlp_gemm_types.h"
#include "gemm_utils/dlp_gemm_utils.h"
#include "logging/dlp_gemm_logger.h"
#include "threading/dlp_gemm_thread_decor_openmp.h"

static void
aocl_batch_gemm_bf16u4f32_impl(const char*       order,
                               const char*       transa,
                               const char*       transb,
                               const md_t*       m,
                               const md_t*       n,
                               const md_t*       k,
                               const float*      alpha,
                               const bfloat16**  a,
                               const md_t*       lda,
                               const uint8_t**   b,
                               const md_t*       ldb,
                               const float*      beta,
                               void**            c,
                               const md_t*       ldc,
                               const md_t        group_count,
                               const md_t*       group_size,
                               const char*       mem_format_a,
                               const char*       mem_format_b,
                               dlp_metadata_t**  metadata,
                               const char*       func_name,
                               kernel_datatype_t krnl_dtype,
                               DLP_TYPE          c_dtype)
{
    AOCL_DLP_BATCH_GEMM_NULL_ARGS_CHECK(
        func_name, order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta,
        c, ldc, group_count, group_size, mem_format_a, mem_format_b, metadata);

    md_t first_unprocessed_group = group_count;

    DLP_GEMM_START_LOGGER();
    BATCH_DLP_GEMM_WRITE_LOGGER(func_name, order, transa, transb, group_count,
                                group_size, m, n, k, ((float*)alpha), lda,
                                mem_format_a, ldb, mem_format_b, ((float*)beta),
                                ldc, metadata);

    // packsclb / in-kernel u4 widen use vpmultishiftqb (VBMI).
    // AVX512-VL is required for EVEX-YMM loads in classic u4 paths.
    if ((dlp_cpuid_is_avx512bf16_configured() == FALSE)
        || (dlp_cpuid_is_avx512vbmi_supported() == FALSE)
        || (dlp_cpuid_is_avx512vl_supported() == FALSE)) {
        dlp_print_msg(" AVX512_BF16, AVX512_VBMI and AVX512_VL are required, "
                      "cannot perform bf16u4f32 gemm.",
                      __FILE__, __LINE__);
        for (iter_t gc_i = 0; gc_i < group_count; gc_i++) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
        }
        goto err_hndl;
    }

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    // offset to get subsequent matrix when group_count > 1
    md_t mat_idx = 0;

    // check for validity of params.
    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;

    for (iter_t gc_i = 0; gc_i < group_count; gc_i++) {

        DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_SUCCESS);
        first_unprocessed_group = gc_i + 1;

        md_t g_sz = group_size[gc_i];
        // check for validity of params.
        AOCL_DLP_BATCH_GEMM_CHECK(
            func_name, order[gc_i], transa[gc_i], transb[gc_i], group_count,
            g_sz, m[gc_i], n[gc_i], k[gc_i], a[gc_i], lda[gc_i],
            mem_format_a[gc_i], b[gc_i], ldb[gc_i], mem_format_b[gc_i], c[gc_i],
            ldc[gc_i], err_no);
        AOCL_DLP_BATCH_GEMM_MATRIX_PTR_CHECK(a, b, c, mat_idx, g_sz, err_no);

        if (err_no != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err_no);
            goto err_hndl;
        }

        if (metadata[gc_i] == NULL) {
            // Per-group metadata is required; cannot write error_hndl when the
            // pointer itself is NULL (void API).
            dlp_print_msg(
                " Required parameters for WOQ batch GEMM through metadata are "
                "missing. Exiting..",
                __FILE__, __LINE__);
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NULL_POINTER);
            goto err_hndl;
        }

        dlp_clsc_err_t err = dlp_gemm_validate_woq_quant_op(
            metadata[gc_i]->b_quant_op, n[gc_i], k[gc_i], true);
        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        // Batch metadata is per group, shared by every matrix in that group.
        // group_size[] can mix 1 and >1 across groups; a single glu_d would
        // overwrite/race when any group has multiple members. Reject GLU for
        // all group sizes until per-matrix D destinations are supported.
        if (metadata[gc_i]->glu != NULL) {
            dlp_print_msg(
                " GLU is not supported in batch GEMM: metadata (and glu_d) "
                "are shared by every member of a group, which can overwrite "
                "results or race under OpenMP. Exiting..",
                __FILE__, __LINE__);
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
            goto err_hndl;
        }

        md_t rs_a;
        md_t cs_a;

        md_t rs_b;
        md_t cs_b;

        md_t rs_c;
        md_t cs_c;

        AOCL_DLP_MEMORY_TAG mtag_a;
        AOCL_DLP_MEMORY_TAG mtag_b;

        dlp_gemm_post_op post_op_list[AOCL_DLP_MAX_POST_OPS + 1];
        // Convert post op struct to post op linked list format.
        err = dlp_gemm_translate_to_post_ops_list(
            metadata[gc_i], post_op_list, (void*)c[gc_i],
            (void*)((order + gc_i)), m[gc_i], n[gc_i]);

        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        md_t term_glu_offset =
            (metadata[gc_i] != NULL)
                ? ((metadata[gc_i]->seq_length > 0) ? metadata[gc_i]->seq_length
                                                    : 0)
                : 0;
        err = dlp_gemm_translate_glu_term_op(
            metadata[gc_i], post_op_list + term_glu_offset, post_op_list,
            (void*)((order + gc_i)), m[gc_i], n[gc_i]);
        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        const bfloat16** a_local;
        const uint8_t**  b_local;
        md_t             m_local, n_local, k_local;

        dlp_trans_t dlp_transa;
        dlp_trans_t dlp_transb;

        /* Map BLAS chars to their corresponding DLP enumerated type value. */
        dlp_param_map_netlib_to_dlp_trans(transa[gc_i], &dlp_transa);
        dlp_param_map_netlib_to_dlp_trans(transb[gc_i], &dlp_transb);

        bool is_column_major = ((order[gc_i] == 'c') || (order[gc_i] == 'C'));

        if (is_column_major == TRUE) {
            dlp_print_msg("Column major inputs not supported.", __FILE__,
                          __LINE__);
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
            goto err_hndl;
        } else // row-major
        {
            rs_a = lda[gc_i];
            cs_a = 1;

            if (dlp_is_trans(dlp_transa)) {
                rs_a = 1;
                cs_a = lda[gc_i];
            }

            rs_b = ldb[gc_i];
            cs_b = 1;

            if (dlp_is_trans(dlp_transb)) {
                rs_b = 1;
                cs_b = ldb[gc_i];
            }

            dlp_param_map_char_to_lpmtag(mem_format_a[gc_i], &(mtag_a));
            dlp_param_map_char_to_lpmtag(mem_format_b[gc_i], &(mtag_b));

            // Reorder is not supported for A matrix
            if (mtag_a == REORDERED) {
                dlp_print_msg(" Reordering of A matrix is not supported in row "
                              "major case.",
                              __FILE__, __LINE__);
                DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
                goto err_hndl;
            }

            if (dlp_is_trans(dlp_transa)) {
                mtag_a = PACK;
            }

            // B must be reordered for u4 WOQ
            if (mtag_b != REORDERED) {
                dlp_print_msg(" Reordering of B matrix is mandatory.", __FILE__,
                              __LINE__);
                DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
                goto err_hndl;
            }

            // copy the values of m & n
            m_local = m[gc_i];
            n_local = n[gc_i];

            // copy the values of a & b pointers
            a_local = (a + mat_idx);
            b_local = (b + mat_idx);
        }

        k_local = k[gc_i];

        rs_c = ldc[gc_i];
        cs_c = 1;

        // Initialize a local runtime with global settings if necessary. Note
        // that in the case that a runtime is passed in, we make a local copy.
        dlp_rntm_t rntm_g;
        dlp_rntm_init_from_global(&rntm_g);

        dlp_gemm_cntx_t lcntx_g =
            *(dlp_gemm_get_global_cntx_obj(BF16U4F32OF32));
        // Same group-aligned KC as aocl_reorder_bf16s4f32of32 for 'R' B.
        // Validation accepts 0 as full K but leaves the field unchanged.
        md_t woq_group_size = (metadata[gc_i]->b_quant_op->group_size == 0)
                                  ? k_local
                                  : metadata[gc_i]->b_quant_op->group_size;
        if (woq_group_size != k_local) {
            lcntx_g.blksz.KC =
                dlp_gemm_align_kc_to_group(lcntx_g.blksz.KC, woq_group_size);
        }

        // Same DE + JIT contract as single-GEMM bf16u4. u4 JIT-only (incl.
        // GLU) forces pre-widen; in-kernel falls back to classic intrinsic.
        lcntx_g.thread_info.num_threads           = rntm_g.num_threads;
        lcntx_g.thread_info.ic_ways               = rntm_g.ic_ways;
        lcntx_g.thread_info.jc_ways               = rntm_g.jc_ways;
        lcntx_g.dlp_quant_kernel_hndl.kernel_base = NULL;
        dlp_init_and_get_gemm_quant_kernel_hndl(
            krnl_dtype, order[gc_i], mtag_a, mtag_b, m_local, n_local, k_local,
            rs_a, cs_a, rs_b, cs_b, rs_c, cs_c, (void*)&alpha[gc_i],
            (void*)&beta[gc_i], post_op_list, NULL, metadata[gc_i]->b_quant_op,
            &lcntx_g, c_dtype);
        rntm_g.ic_ways = lcntx_g.thread_info.ic_ways;
        rntm_g.jc_ways = lcntx_g.thread_info.jc_ways;

        if ((lcntx_g.dlp_quant_kernel_hndl.kernel_base == NULL)
            && (lcntx_g.dlp_quant_kernel_hndl.nibble_widen_site
                != DLP_NIBBLE_WIDEN_IN_KERNEL)) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_INVALID_JIT_KERNEL);
            goto err_hndl;
        }

        // Intrinsic in-kernel path cannot serve JIT-only ops (incl. GLU).
        if ((lcntx_g.dlp_quant_kernel_hndl.nibble_widen_site
             == DLP_NIBBLE_WIDEN_IN_KERNEL)
            && (dlp_gemm_post_op_list_has_jit_only_op(post_op_list) == true)) {
            dlp_print_msg(" Requested post-op is not supported in the "
                          "classic kernel.",
                          __FILE__, __LINE__);
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
            goto err_hndl;
        }

        dlp_gemm_ops_bundle_t ops = DLP_GEMM_OPS_BUNDLE_INIT_WOQ(
            metadata[gc_i]->b_quant_op, post_op_list);

#ifdef DLP_ENABLE_OPENMP
        batch_dlp_gemm_bf16u4f32of32_openmp_thread_decorator(
            g_sz, &m_local, &n_local, &k_local, (const bfloat16**)a_local,
            &rs_a, &cs_a, &mtag_a, (const uint8_t**)b_local, &rs_b, &cs_b,
            &mtag_b, (float**)&c[mat_idx], &rs_c, &cs_c, alpha[gc_i],
            beta[gc_i], &rntm_g, &lcntx_g, &ops, c_dtype);

#else
        batch_dlp_gemm_bf16u4f32of32_thread_decorator(
            g_sz, &m_local, &n_local, &k_local, (const bfloat16**)a_local,
            &rs_a, &cs_a, &mtag_a, (const uint8_t**)b_local, &rs_b, &cs_b,
            &mtag_b, (float**)&c[mat_idx], &rs_c, &cs_c, alpha[gc_i],
            beta[gc_i], &rntm_g, &lcntx_g, &ops, c_dtype);
#endif
        mat_idx += g_sz;
    }
err_hndl:;
    dlp_batch_mark_remaining_groups_failed(first_unprocessed_group, group_count,
                                           metadata);
    DLP_GEMM_STOP_LOGGER();
}

void
aocl_batch_gemm_bf16u4f32of32(const char*      order,
                              const char*      transa,
                              const char*      transb,
                              const md_t*      m,
                              const md_t*      n,
                              const md_t*      k,
                              const float*     alpha,
                              const bfloat16** a,
                              const md_t*      lda,
                              const uint8_t**  b,
                              const md_t*      ldb,
                              const float*     beta,
                              float**          c,
                              const md_t*      ldc,
                              const md_t       group_count,
                              const md_t*      group_size,
                              const char*      mem_format_a,
                              const char*      mem_format_b,
                              dlp_metadata_t** metadata)
{
    aocl_batch_gemm_bf16u4f32_impl(
        order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, (void**)c,
        ldc, group_count, group_size, mem_format_a, mem_format_b, metadata,
        "batch_bf16u4f32of32", DLP_KERNEL_BF16U4F32OF32, DLP_F32);
}

void
aocl_batch_gemm_bf16u4f32obf16(const char*      order,
                               const char*      transa,
                               const char*      transb,
                               const md_t*      m,
                               const md_t*      n,
                               const md_t*      k,
                               const float*     alpha,
                               const bfloat16** a,
                               const md_t*      lda,
                               const uint8_t**  b,
                               const md_t*      ldb,
                               const float*     beta,
                               bfloat16**       c,
                               const md_t*      ldc,
                               const md_t       group_count,
                               const md_t*      group_size,
                               const char*      mem_format_a,
                               const char*      mem_format_b,
                               dlp_metadata_t** metadata)
{
    aocl_batch_gemm_bf16u4f32_impl(
        order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, (void**)c,
        ldc, group_count, group_size, mem_format_a, mem_format_b, metadata,
        "batch_bf16u4f32obf16", DLP_KERNEL_BF16U4F32OBF16, DLP_BF16);
}
