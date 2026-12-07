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

#include "aocl_dlp_gemm_check.h"
#include "classic/aocl_gemm_interface_apis.h"
#include "config/dlp_gemm_config.h"
#include "dlp_gemm_ops_bundle.h"
#include "dlp_gemm_post_ops.h"
#include "dlp_gemm_types.h"
#include "gemm_utils/dlp_gemm_utils.h"
#include "logging/dlp_gemm_logger.h"
#include "runtime/dlp_runtime.h"
#include "threading/dlp_gemm_thread_decor_openmp.h"

static dlp_clsc_err_t
dlp_batch_prepare_s8s8_cntx(dlp_gemm_cntx_t* cntx, dlp_metadata_t* metadata)
{
    dlp_clsc_err_t err =
        dlp_gemm_upd_cntx_with_metadata(S8S8S32OS32, cntx, metadata);

    if (err != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Failed to update context with metadata.", __FILE__,
                      __LINE__);
        return err;
    }

    // A batch decorator divides the runtime pool among the GEMMs in a group,
    // so there is no single call-wide thread count to compare with nt_hint.
    // Match the BF16 batch contract and reject only malformed hint values.
    err = dlp_gemm_validate_hints(cntx);
    if (err != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "GEMM hints must be zero (unset) or positive, got "
                 "m_hint: %ld nt_hint: %ld\n",
                 (cntx->gemm_kernel_hints).m_hint,
                 (cntx->gemm_kernel_hints).nt_hint);
        dlp_print_msg(msg, __FILE__, __LINE__);
    }
    return err;
}

static dlp_clsc_err_t
dlp_batch_init_s8s8_packb(kernel_datatype_t k_dtype,
                          md_t              n,
                          md_t              k,
                          md_t              rs_b,
                          md_t              cs_b,
                          dlp_gemm_cntx_t*  cntx,
                          dlp_metadata_t*   metadata)
{
    cntx->dlp_pack_kernel_hndl.pack_b_hndl.kernel_base = NULL;
    dlp_init_and_get_packb_kernel_hndl(k_dtype, n, k, rs_b, cs_b, cntx);

    if ((cntx->blksz.NR > 1)
        && (cntx->dlp_pack_kernel_hndl.pack_b_hndl.kernel_base == NULL)) {
        return DLP_CLSC_INVALID_JIT_KERNEL;
    }

    dlp_upd_pack_strides(k_dtype, cntx);

    dlp_clsc_err_t err = dlp_gemm_validate_metadata_with_lcntx(metadata, cntx);
    if (err != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Local cntx diverged or corrupted from metadata, "
                 "local cntx values -> MC: %ld, NC: %ld, KC: %ld, "
                 "MR: %ld, NR: %ld\n",
                 cntx->blksz.MC, cntx->blksz.NC, cntx->blksz.KC, cntx->blksz.MR,
                 cntx->blksz.NR);
        dlp_print_msg(msg, __FILE__, __LINE__);
    }
    return err;
}

void
aocl_batch_gemm_s8s8s32of32_sym_quant(const char*      order,
                                      const char*      transa,
                                      const char*      transb,
                                      const md_t*      m,
                                      const md_t*      n,
                                      const md_t*      k,
                                      const int32_t*   alpha,
                                      const int8_t**   a,
                                      const md_t*      lda,
                                      const int8_t**   b,
                                      const md_t*      ldb,
                                      const int32_t*   beta,
                                      float**          c,
                                      const md_t*      ldc,
                                      const md_t       group_count,
                                      const md_t*      group_size,
                                      const char*      mem_format_a,
                                      const char*      mem_format_b,
                                      dlp_metadata_t** metadata)
{
    AOCL_DLP_BATCH_GEMM_NULL_ARGS_CHECK(
        "batch_s8s8s32of32_sym_quant", order, transa, transb, m, n, k, alpha, a,
        lda, b, ldb, beta, c, ldc, group_count, group_size, mem_format_a,
        mem_format_b, metadata);

    md_t first_unprocessed_group = group_count;

    DLP_GEMM_START_LOGGER();
    BATCH_DLP_GEMM_WRITE_LOGGER("s8s8s32of32_sym_quant", order, transa, transb,
                                group_count, group_size, m, n, k, alpha, lda,
                                mem_format_a, ldb, mem_format_b, beta, ldc,
                                metadata);

    // Check if avx512_vnni ISA is supported, dlp_gemm matmul only works with
    // it.
    if (dlp_cpuid_is_avx512vnni_configured() == FALSE) {
        dlp_print_msg(" AVX512_VNNI ISA not supported by processor, "
                      "cannot perform s8s8s32 gemm.",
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
            "batch_s8s8s32of32_sym_quant", order[gc_i], transa[gc_i],
            transb[gc_i], group_count, g_sz, m[gc_i], n[gc_i], k[gc_i], a[gc_i],
            lda[gc_i], mem_format_a[gc_i], b[gc_i], ldb[gc_i],
            mem_format_b[gc_i], c[gc_i], ldc[gc_i], err_no);
        AOCL_DLP_BATCH_GEMM_MATRIX_PTR_CHECK(a, b, c, mat_idx, g_sz, err_no);

        if (err_no != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err_no);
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

        const int8_t **a_local, **b_local;
        md_t           m_local, n_local, k_local;

        if (metadata[gc_i] == NULL) {
            dlp_print_msg(
                " Required parameters for sym quant batch GEMM through "
                "metadata are missing. Exiting..",
                __FILE__, __LINE__);
            goto err_hndl;
        }

        dlp_clsc_err_t err = dlp_gemm_validate_sym_quant_ops(
            metadata[gc_i]->a_quant_op, metadata[gc_i]->b_quant_op, m[gc_i],
            n[gc_i], k[gc_i]);

        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        // Convert post op struct to post op linked list format.
        dlp_gemm_post_op post_op_list[AOCL_DLP_MAX_POST_OPS];

        err = dlp_gemm_translate_to_post_ops_list(
            metadata[gc_i], post_op_list, (void*)c[gc_i], (void*)(order + gc_i),
            m[gc_i], n[gc_i]);

        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        /* Capability gate (fail-fast): sym_quant has no JIT alternative;
         * post-ops with op_code > DLP_CLASSIC_MAX_POST_OP_CODE have no
         * entry in the classic post_ops_labels[] dispatch table. Reject
         * the whole batch on the first offending element. */
        if (dlp_gemm_post_op_list_has_jit_only_op(post_op_list) == true) {
            dlp_print_msg(" Requested post-op is not supported in the "
                          "classic kernel.",
                          __FILE__, __LINE__);
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
            goto err_hndl;
        }

        dlp_trans_t dlp_transa;
        dlp_trans_t dlp_transb;

        /* Map BLAS chars to their corresponding DLP enumerated type value. */
        dlp_param_map_netlib_to_dlp_trans(transa[gc_i], &dlp_transa);
        dlp_param_map_netlib_to_dlp_trans(transb[gc_i], &dlp_transb);

        bool is_column_major = ((order[gc_i] == 'c') || (order[gc_i] == 'C'));
        // Column major support disabled for int API's till micro-kernel
        // post-ops are updated to account for column major.
        if ((is_column_major == TRUE) && (metadata[gc_i] != NULL)
            && (metadata[gc_i]->seq_length > 0)) {
            dlp_print_msg("Column major inputs not supported with Post-ops.",
                          __FILE__, __LINE__);
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
            goto err_hndl;
        }

        if (is_column_major == TRUE) {
            rs_a = ldb[gc_i];
            cs_a = 1;

            if (dlp_is_trans(dlp_transb)) {
                rs_a = 1;
                cs_a = ldb[gc_i];
            }

            rs_b = lda[gc_i];
            cs_b = 1;

            if (dlp_is_trans(dlp_transa)) {
                rs_b = 1;
                cs_b = lda[gc_i];
            }

            dlp_param_map_char_to_lpmtag(mem_format_a[gc_i], &(mtag_b));
            dlp_param_map_char_to_lpmtag(mem_format_b[gc_i], &(mtag_a));

            // Inputs swapped in column major, A becomes B from kernel point
            // of view. Reorder is not supported for column major matrices.
            if ((mtag_b == REORDERED) || (mtag_a == REORDERED)) {
                dlp_print_msg(" Reordering of column major matrices is not "
                              "supported.",
                              __FILE__, __LINE__);
                DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
                goto err_hndl;
            }
            // A matrix packing is done in column major case, only when the
            // matrix has to be transposed to row-major format. In col-maj
            // case, inputs are swapped and B becomes A from kernel point of
            // view. Hence, if B is packed, set B to unpacked and proceed
            // with GEMM.
            if (mtag_b == PACK) {
                mtag_b = UNPACKED;
            }
            // From 5-loop function point of view,
            // A matrix when in column major storage needs to be packed to
            // row-major storage as kernel expects A matrix to be in
            // row-major format. Inputs swapped in column major, A becomes B
            // from kernel point of view.
            if (dlp_is_trans(dlp_transb)) {
                mtag_a = PACK;
            }

            // swap m & n in case of col-major matrices
            m_local = n[gc_i];
            n_local = m[gc_i];

            // swap a & b pointers in case of col-major matrices
            a_local = (b + mat_idx);
            b_local = (a + mat_idx);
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
            // A matrix packing is not supported in row major case.
            // If A matrix is packed and not transposed, set to Unpack
            // and proceed with GEMM.
            if ((mtag_a == PACK) && (!dlp_is_trans(dlp_transa))) {
                mtag_a = UNPACKED;
            }
            // From 5-loop function point of view,
            // A matrix when in column major storage needs to be packed to
            // row-major storage as kernel expects A matrix to be in
            // row-major format.
            if (dlp_is_trans(dlp_transa)) {
                mtag_a = PACK;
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

        // From 5-loop function point of view
        // B matrix needs to be packed in a certain format in order to be
        // loaded and used in bf16 instrution. As such the mtag_b always
        // needs to be either packed or reordered. B matrix as it is
        // (unpacked) cannot be used, and the mtag_b is set to packed to
        // enable runtime packing.
        if (mtag_b == UNPACKED) {
            mtag_b = PACK;
        }

        // Initialize a local runtime with global settings if necessary. Note
        // that in the case that a runtime is passed in, we make a local copy.
        dlp_rntm_t rntm_g;
        dlp_rntm_init_from_global(&rntm_g);

        // Create local copy, since each thread in a multi-instance setup
        // modifies the context object.
        dlp_gemm_cntx_t lcntx_l = *(dlp_gemm_get_global_cntx_obj(S8S8S32OS32));

        lcntx_l.thread_info.ic_ways = rntm_g.ic_ways;
        lcntx_l.thread_info.jc_ways = rntm_g.jc_ways;

        err = dlp_batch_prepare_s8s8_cntx(&lcntx_l, metadata[gc_i]);
        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        // n==1 GEMV keeps the old align, so KC stays divisible by the group.
        // The wide path keeps the table KC for a single group.
        md_t group_size_kc = dlp_gemm_get_quant_group_size(
            metadata[gc_i]->a_quant_op->group_size,
            metadata[gc_i]->b_quant_op->group_size, k[gc_i]);
        {
            md_t base_kc = dlp_gemm_get_global_cntx_obj(S8S8S32OS32)->blksz.KC;
            lcntx_l.blksz.KC =
                ((n_local == 1) || (group_size_kc != k[gc_i]))
                    ? dlp_gemm_align_kc_to_group(base_kc, group_size_kc)
                    : base_kc;
        }

        // Create ops bundle for GRP GEMM (group post-ops + post-ops)
        dlp_gemm_ops_bundle_t ops = DLP_GEMM_OPS_BUNDLE_INIT_QUANT_AB(
            metadata[gc_i]->a_quant_op, metadata[gc_i]->b_quant_op,
            post_op_list);

        lcntx_l.dlp_quant_kernel_hndl.kernel_base = NULL;
        dlp_init_and_get_gemm_quant_kernel_hndl(
            DLP_KERNEL_S8S8S32OF32_SYM_QUANT, order[gc_i], mtag_a, mtag_b,
            m_local, n_local, k_local, rs_a, cs_a, rs_b, cs_b, rs_c, cs_c,
            (void*)&alpha[gc_i], (void*)&beta[gc_i], post_op_list,
            metadata[gc_i]->a_quant_op, metadata[gc_i]->b_quant_op, &lcntx_l,
            DLP_F32);

        if (lcntx_l.dlp_quant_kernel_hndl.kernel_base == NULL) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_INVALID_JIT_KERNEL);
            goto err_hndl;
        }

        if (mtag_b == PACK) {
            err = dlp_batch_init_s8s8_packb(DLP_KERNEL_S8S8S32OS32, n_local,
                                            k_local, rs_b, cs_b, &lcntx_l,
                                            metadata[gc_i]);

            if (err != DLP_CLSC_SUCCESS) {
                DLP_METADATA_SET_ERROR(metadata[gc_i], err);
                goto err_hndl;
            }
        } else if (mtag_b == REORDERED) {
            dlp_upd_pack_strides(DLP_KERNEL_S8S8S32OS32, &lcntx_l);
        }

#ifdef DLP_ENABLE_OPENMP
        batch_dlp_gemm_s8s8s32o32_sym_quant_openmp_thread_decorator(
            g_sz, &m_local, &n_local, &k_local, (const int8_t**)a_local, &rs_a,
            &cs_a, &mtag_a, (const int8_t**)b_local, &rs_b, &cs_b, &mtag_b,
            &c[mat_idx], &rs_c, &cs_c, alpha[gc_i], beta[gc_i], &rntm_g,
            &lcntx_l, &ops, DLP_F32);
#else
        batch_dlp_gemm_s8s8s32o32_sym_quant_thread_decorator(
            g_sz, &m_local, &n_local, &k_local, (const int8_t**)a_local, &rs_a,
            &cs_a, &mtag_a, (const int8_t**)b_local, &rs_b, &cs_b, &mtag_b,
            &c[mat_idx], &rs_c, &cs_c, alpha[gc_i], beta[gc_i], &rntm_g,
            &lcntx_l, &ops, DLP_F32);
#endif
        mat_idx += g_sz;
    }
err_hndl:;
    dlp_batch_mark_remaining_groups_failed(first_unprocessed_group, group_count,
                                           metadata);
    DLP_GEMM_STOP_LOGGER();
}

void
aocl_batch_gemm_s8s8s32obf16_sym_quant(const char*      order,
                                       const char*      transa,
                                       const char*      transb,
                                       const md_t*      m,
                                       const md_t*      n,
                                       const md_t*      k,
                                       const int32_t*   alpha,
                                       const int8_t**   a,
                                       const md_t*      lda,
                                       const int8_t**   b,
                                       const md_t*      ldb,
                                       const int32_t*   beta,
                                       bfloat16**       c,
                                       const md_t*      ldc,
                                       const md_t       group_count,
                                       const md_t*      group_size,
                                       const char*      mem_format_a,
                                       const char*      mem_format_b,
                                       dlp_metadata_t** metadata)
{
    AOCL_DLP_BATCH_GEMM_NULL_ARGS_CHECK(
        "batch_s8s8s32obf16_sym_quant", order, transa, transb, m, n, k, alpha,
        a, lda, b, ldb, beta, c, ldc, group_count, group_size, mem_format_a,
        mem_format_b, metadata);

    md_t first_unprocessed_group = group_count;

    DLP_GEMM_START_LOGGER();
    BATCH_DLP_GEMM_WRITE_LOGGER("s8s8s32obf16_sym_quant", order, transa, transb,
                                group_count, group_size, m, n, k, alpha, lda,
                                mem_format_a, ldb, mem_format_b, beta, ldc,
                                metadata);

    // Check if avx512_vnni ISA is supported, dlp_gemm matmul only works with
    // it.
    if (dlp_cpuid_is_avx512vnni_configured() == FALSE) {
        dlp_print_msg(" AVX512_VNNI ISA not supported by processor, "
                      "cannot perform s8s8s32 gemm.",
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
            "batch_s8s8s32obf16_sym_quant", order[gc_i], transa[gc_i],
            transb[gc_i], group_count, g_sz, m[gc_i], n[gc_i], k[gc_i], a[gc_i],
            lda[gc_i], mem_format_a[gc_i], b[gc_i], ldb[gc_i],
            mem_format_b[gc_i], c[gc_i], ldc[gc_i], err_no);
        AOCL_DLP_BATCH_GEMM_MATRIX_PTR_CHECK(a, b, c, mat_idx, g_sz, err_no);

        if (err_no != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err_no);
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

        const int8_t **a_local, **b_local;
        md_t           m_local, n_local, k_local;

        if (metadata[gc_i] == NULL) {
            dlp_print_msg(
                " Required parameters for sym quant batch GEMM through "
                "metadata are missing. Exiting..",
                __FILE__, __LINE__);
            goto err_hndl;
        }

        dlp_clsc_err_t err = dlp_gemm_validate_sym_quant_ops(
            metadata[gc_i]->a_quant_op, metadata[gc_i]->b_quant_op, m[gc_i],
            n[gc_i], k[gc_i]);

        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        // Convert post op struct to post op linked list format.
        dlp_gemm_post_op post_op_list[AOCL_DLP_MAX_POST_OPS];

        err = dlp_gemm_translate_to_post_ops_list(
            metadata[gc_i], post_op_list, (void*)c[gc_i], (void*)(order + gc_i),
            m[gc_i], n[gc_i]);

        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        /* Capability gate (fail-fast): sym_quant has no JIT alternative;
         * post-ops with op_code > DLP_CLASSIC_MAX_POST_OP_CODE have no
         * entry in the classic post_ops_labels[] dispatch table. Reject
         * the whole batch on the first offending element. */
        if (dlp_gemm_post_op_list_has_jit_only_op(post_op_list) == true) {
            dlp_print_msg(" Requested post-op is not supported in the "
                          "classic kernel.",
                          __FILE__, __LINE__);
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
            goto err_hndl;
        }

        dlp_trans_t dlp_transa;
        dlp_trans_t dlp_transb;

        /* Map BLAS chars to their corresponding DLP enumerated type value. */
        dlp_param_map_netlib_to_dlp_trans(transa[gc_i], &dlp_transa);
        dlp_param_map_netlib_to_dlp_trans(transb[gc_i], &dlp_transb);

        bool is_column_major = ((order[gc_i] == 'c') || (order[gc_i] == 'C'));
        // Column major support disabled for int API's till micro-kernel
        // post-ops are updated to account for column major.
        if ((is_column_major == TRUE) && (metadata[gc_i] != NULL)
            && (metadata[gc_i]->seq_length > 0)) {
            dlp_print_msg("Column major inputs not supported with Post-ops.",
                          __FILE__, __LINE__);
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
            goto err_hndl;
        }

        if (is_column_major == TRUE) {
            rs_a = ldb[gc_i];
            cs_a = 1;

            if (dlp_is_trans(dlp_transb)) {
                rs_a = 1;
                cs_a = ldb[gc_i];
            }

            rs_b = lda[gc_i];
            cs_b = 1;

            if (dlp_is_trans(dlp_transa)) {
                rs_b = 1;
                cs_b = lda[gc_i];
            }

            dlp_param_map_char_to_lpmtag(mem_format_a[gc_i], &(mtag_b));
            dlp_param_map_char_to_lpmtag(mem_format_b[gc_i], &(mtag_a));

            // Inputs swapped in column major, A becomes B from kernel point
            // of view. Reorder is not supported for column major matrices.
            if ((mtag_b == REORDERED) || (mtag_a == REORDERED)) {
                dlp_print_msg(" Reordering of column major matrices is not "
                              "supported.",
                              __FILE__, __LINE__);
                DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_NOT_SUPPORTED);
                goto err_hndl;
            }
            if (mtag_b == PACK) {
                mtag_b = UNPACKED;
            }
            if (dlp_is_trans(dlp_transb)) {
                mtag_a = PACK;
            }

            // swap m & n in case of col-major matrices
            m_local = n[gc_i];
            n_local = m[gc_i];

            // swap a & b pointers in case of col-major matrices
            a_local = (b + mat_idx);
            b_local = (a + mat_idx);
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
            if ((mtag_a == PACK) && (!dlp_is_trans(dlp_transa))) {
                mtag_a = UNPACKED;
            }
            if (dlp_is_trans(dlp_transa)) {
                mtag_a = PACK;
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

        // From 5-loop function point of view
        // B matrix needs to be packed in a certain format in order to be
        // loaded and used in bf16 instrution. As such the mtag_b always
        // needs to be either packed or reordered. B matrix as it is
        // (unpacked) cannot be used, and the mtag_b is set to packed to
        // enable runtime packing.
        if (mtag_b == UNPACKED) {
            mtag_b = PACK;
        }

        // Initialize a local runtime with global settings if necessary. Note
        // that in the case that a runtime is passed in, we make a local copy.
        dlp_rntm_t rntm_g;
        dlp_rntm_init_from_global(&rntm_g);

        // Create local copy, since each thread in a multi-instance setup
        // modifies the context object.
        dlp_gemm_cntx_t lcntx_l = *(dlp_gemm_get_global_cntx_obj(S8S8S32OS32));

        lcntx_l.thread_info.ic_ways = rntm_g.ic_ways;
        lcntx_l.thread_info.jc_ways = rntm_g.jc_ways;

        err = dlp_batch_prepare_s8s8_cntx(&lcntx_l, metadata[gc_i]);
        if (err != DLP_CLSC_SUCCESS) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], err);
            goto err_hndl;
        }

        // n==1 GEMV keeps the old align, so KC stays divisible by the group.
        // The wide path keeps the table KC for a single group.
        md_t group_size_kc = dlp_gemm_get_quant_group_size(
            metadata[gc_i]->a_quant_op->group_size,
            metadata[gc_i]->b_quant_op->group_size, k[gc_i]);
        {
            md_t base_kc = dlp_gemm_get_global_cntx_obj(S8S8S32OS32)->blksz.KC;
            lcntx_l.blksz.KC =
                ((n_local == 1) || (group_size_kc != k[gc_i]))
                    ? dlp_gemm_align_kc_to_group(base_kc, group_size_kc)
                    : base_kc;
        }

        // Create ops bundle for GRP GEMM (group post-ops + post-ops)
        dlp_gemm_ops_bundle_t ops = DLP_GEMM_OPS_BUNDLE_INIT_QUANT_AB(
            metadata[gc_i]->a_quant_op, metadata[gc_i]->b_quant_op,
            post_op_list);

        lcntx_l.dlp_quant_kernel_hndl.kernel_base = NULL;
        dlp_init_and_get_gemm_quant_kernel_hndl(
            DLP_KERNEL_S8S8S32OBF16_SYM_QUANT, order[gc_i], mtag_a, mtag_b,
            m_local, n_local, k_local, rs_a, cs_a, rs_b, cs_b, rs_c, cs_c,
            (void*)&alpha[gc_i], (void*)&beta[gc_i], post_op_list,
            metadata[gc_i]->a_quant_op, metadata[gc_i]->b_quant_op, &lcntx_l,
            DLP_BF16);

        if (lcntx_l.dlp_quant_kernel_hndl.kernel_base == NULL) {
            DLP_METADATA_SET_ERROR(metadata[gc_i], DLP_CLSC_INVALID_JIT_KERNEL);
            goto err_hndl;
        }

        if (mtag_b == PACK) {
            err = dlp_batch_init_s8s8_packb(DLP_KERNEL_S8S8S32OS32, n_local,
                                            k_local, rs_b, cs_b, &lcntx_l,
                                            metadata[gc_i]);

            if (err != DLP_CLSC_SUCCESS) {
                DLP_METADATA_SET_ERROR(metadata[gc_i], err);
                goto err_hndl;
            }
        } else if (mtag_b == REORDERED) {
            dlp_upd_pack_strides(DLP_KERNEL_S8S8S32OS32, &lcntx_l);
        }

        // The sym_quant 5-loop takes float* c. For bf16 output, the
        // c_downscale parameter (DLP_BF16) tells the micro-kernel to
        // downscale the float accumulation result to bfloat16.
#ifdef DLP_ENABLE_OPENMP
        batch_dlp_gemm_s8s8s32o32_sym_quant_openmp_thread_decorator(
            g_sz, &m_local, &n_local, &k_local, (const int8_t**)a_local, &rs_a,
            &cs_a, &mtag_a, (const int8_t**)b_local, &rs_b, &cs_b, &mtag_b,
            (float**)&c[mat_idx], &rs_c, &cs_c, alpha[gc_i], beta[gc_i],
            &rntm_g, &lcntx_l, &ops, DLP_BF16);
#else
        batch_dlp_gemm_s8s8s32o32_sym_quant_thread_decorator(
            g_sz, &m_local, &n_local, &k_local, (const int8_t**)a_local, &rs_a,
            &cs_a, &mtag_a, (const int8_t**)b_local, &rs_b, &cs_b, &mtag_b,
            (float**)&c[mat_idx], &rs_c, &cs_c, alpha[gc_i], beta[gc_i],
            &rntm_g, &lcntx_l, &ops, DLP_BF16);
#endif
        mat_idx += g_sz;
    }
err_hndl:;
    dlp_batch_mark_remaining_groups_failed(first_unprocessed_group, group_count,
                                           metadata);
    DLP_GEMM_STOP_LOGGER();
}
