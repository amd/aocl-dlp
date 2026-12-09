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
 * @file aocl_gemm_f32bf16f32of32.c
 * @brief C API entry point for F32×BF16→F32 mixed-precision GEMM
 *
 * A and alpha/beta are F32, B is BF16, C is F32. Accumulation is F32.
 *
 * The product is computed by the BF16 microkernel (VDPBF16PS). A is rounded
 * to BF16 (round-to-nearest-even, VCVTNEPS2BF16) as the kernel reads it, so
 * the inputs to the products are those aocl_gemm_bf16bf16f32of32 sees on a
 * pre-rounded A. The F32 results match that API's up to accumulation order,
 * which differs where the two take different kernel paths (see the operation
 * transpose below). B, its packing/reorder format, the tile and the block
 * sizes are those of the BF16 API: a B reordered with
 * aocl_reorder_bf16bf16f32of32 can be passed as is.
 *
 * Supported: row-major storage, A not transposed and unpacked, on an
 * AVX512-BF16 configured architecture. GEMV shapes (m == 1 or n == 1) run on
 * the BF16 GEMV kernels, generated likewise to round A as they read it; the
 * BF16 API's "operation transpose" of an m == 1 call with a transposed B is
 * not applied, so that case packs B and runs the m == 1 kernel where the BF16
 * API runs the n == 1 one; the reduction order, and so the last bits of C,
 * can differ between the two APIs there.
 */

#include "aocl_dlp_gemm_check.h"
#include "classic/aocl_gemm_interface_apis.h"
#include "config/dlp_gemm_config.h"
#include "dlp_gemm_5loop_interface_apis.h"
#include "dlp_gemm_ops_bundle.h"
#include "dlp_gemm_post_ops.h"
#include "dlp_gemm_types.h"
#include "gemm_utils/dlp_gemm_utils.h"
#include "kernels/dlp_kernels.h"
#include "logging/dlp_gemm_logger.h"
#include "runtime/dlp_runtime.h"
#include "sys_utils/dlp_gemm_sys.h"
#include "threading/dlp_gemm_thread_decor_openmp.h"

void
aocl_gemm_f32bf16f32of32(const char      order,
                         const char      transa,
                         const char      transb,
                         const md_t      m,
                         const md_t      n,
                         const md_t      k,
                         const float     alpha,
                         const float*    a,
                         const md_t      lda,
                         const char      mem_format_a,
                         const bfloat16* b,
                         const md_t      ldb,
                         const char      mem_format_b,
                         const float     beta,
                         float*          c,
                         const md_t      ldc,
                         dlp_metadata_t* metadata)
{
    DLP_GEMM_START_LOGGER();
    DLP_GEMM_WRITE_LOGGER("f32bf16f32of32", order, transa, transb, m, n, k,
                          ((float)alpha), lda, mem_format_a, ldb, mem_format_b,
                          ((float)beta), ldc, metadata);

    DLP_METADATA_SET_ERROR(metadata,
                           DLP_CLSC_SUCCESS); // Set default error to success.

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    // A is rounded to BF16 and multiplied with VDPBF16PS, so unlike the BF16
    // API there is no F32 kernel to fall back on: the configured architecture
    // (after any AOCL_DLP_ENABLE_INSTRUCTIONS downgrade) must have AVX512-BF16.
    if (dlp_cpuid_is_avx512bf16_configured() == FALSE) {
        dlp_print_msg(" AVX512_BF16 ISA not supported by the configured "
                      "architecture, cannot perform f32bf16f32of32 gemm.",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        goto err_hndl;
    }

    // check for validity of params.
    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_GEMM_CHECK("f32bf16f32of32", order, transa, transb, m, n, k, a,
                        lda, mem_format_a, b, ldb, mem_format_b, c, ldc,
                        err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        goto err_hndl;
    }

    dlp_trans_t dlp_transa;
    dlp_trans_t dlp_transb;
    /* Map BLAS chars to their corresponding DLP enumerated type value. */
    dlp_param_map_netlib_to_dlp_trans(transa, &dlp_transa);
    dlp_param_map_netlib_to_dlp_trans(transb, &dlp_transb);

    bool is_column_major = ((order == 'c') || (order == 'C'));

    // Column major is realised in the BF16 API by swapping A and B, which
    // needs both to be of the same type.
    if (is_column_major == TRUE) {
        dlp_print_msg(
            " Column-major layout is not supported for f32bf16f32of32 gemm.",
            __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        goto err_hndl;
    }

    // The strides are set assuming a row major kernel.
    const md_t rs_a = lda;
    const md_t cs_a = 1;

    md_t rs_b = ldb;
    md_t cs_b = 1;

    if (dlp_is_trans(dlp_transb)) {
        rs_b = 1;
        cs_b = ldb;
    }
    const md_t rs_c = ldc;
    const md_t cs_c = 1;

    AOCL_DLP_MEMORY_TAG mtag_a;
    AOCL_DLP_MEMORY_TAG mtag_b;

    dlp_param_map_char_to_lpmtag(mem_format_a, &mtag_a);
    dlp_param_map_char_to_lpmtag(mem_format_b, &mtag_b);

    /* PackA and ReorderA are not supported for F32×BF16→F32: the pack-A
     * kernel takes a BF16 A. */
    if ((mtag_a == REORDERED) || (mtag_a == PACK)) {
        dlp_print_msg(" Packing/reordering of A matrix is not supported for "
                      "f32bf16f32of32. A must be unpacked.",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        goto err_hndl;
    }

    /* transA requires packA to bring A to the row-major form the kernel
     * reads, which is not supported for F32×BF16→F32. */
    if (dlp_is_trans(dlp_transa)) {
        dlp_print_msg(" Transpose of A matrix is not supported for "
                      "f32bf16f32of32 (requires packA).",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        goto err_hndl;
    }

#ifndef DLP_KERNELS_ZEN4
    // The GEMV loops over the BF16 GEMV kernels are built with the zen4
    // kernels only.
    if ((m == 1) || (n == 1)) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        goto err_hndl;
    }
#endif

    // From 5-loop function point of view
    // B matrix needs to be packed in a certain format in order to be loaded
    // and used in bf16 instrution. As such the mtag_b always needs to be either
    // packed or reordered. B matrix as it is (unpacked) cannot be used, and
    // the mtag_b is set to packed to enable runtime packing.
    if (mtag_b == UNPACKED) {
        mtag_b = PACK;
    }

    // Convert post op struct to post op linked list format.
    // +1 for GLU terminal ops.
    dlp_gemm_post_op post_op_list[AOCL_DLP_MAX_POST_OPS + 1];
    dlp_clsc_err_t   err = dlp_gemm_translate_to_post_ops_list(
        metadata, post_op_list, (void*)c, (void*)(&order), m, n);
    if (err != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err);
        goto err_hndl;
    }

    md_t term_glu_offset =
        (metadata != NULL)
            ? ((metadata->seq_length > 0) ? metadata->seq_length : 0)
            : 0;
    // GLU terminal ops.
    err =
        dlp_gemm_translate_glu_term_op(metadata, post_op_list + term_glu_offset,
                                       post_op_list, (void*)(&order), m, n);
    if (err != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err);
        goto err_hndl;
    }

    // Initialize a local runtime with global settings if necessary. Note
    // that in the case that a runtime is passed in, we make a local copy.
    dlp_rntm_t rntm_g;
    dlp_rntm_init_from_global(&rntm_g);

    // The BF16 context: the tile, the block sizes and the B pack/reorder
    // format are all those of the BF16 API. Create a local copy, since each
    // thread in a multi-instance setup modifies the context object.
    dlp_gemm_cntx_t lcntx_l = *(dlp_gemm_get_global_cntx_obj(BF16BF16F32OF32));

    // Hand the threading state to the DE, as the BF16 API does. The ways carry
    // the -1 sentinels unless the application pinned them through DLP_IC_NT /
    // DLP_JC_NT, and the DE writes the split it resolved back here.
    lcntx_l.thread_info.num_threads = rntm_g.num_threads;
    lcntx_l.thread_info.ic_ways     = rntm_g.ic_ways;
    lcntx_l.thread_info.jc_ways     = rntm_g.jc_ways;

    err = dlp_gemm_upd_cntx_with_metadata(BF16BF16F32OF32, &lcntx_l, metadata);
    if (err != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Failed to update context with metadata.", __FILE__,
                      __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err);
        goto err_hndl;
    }

    // Reject a GEMM that cannot be served against the panel its reordered B
    // was packed into, before a kernel is generated for it.
    err = dlp_gemm_validate_hints_with_call(
        &lcntx_l, mtag_b, rntm_g.num_threads, rntm_g.ic_ways, rntm_g.jc_ways);
    if (err != DLP_CLSC_SUCCESS) {
        char msg[256];
        if (err == DLP_CLSC_INVALID_GEMM_HINTS) {
            snprintf(msg, sizeof(msg),
                     "GEMM hints must be zero (unset) or positive, got "
                     "m_hint: %ld nt_hint: %ld\n",
                     (lcntx_l.gemm_kernel_hints).m_hint,
                     (lcntx_l.gemm_kernel_hints).nt_hint);
        } else {
            snprintf(msg, sizeof(msg),
                     "GEMM over a reordered B will run on a different thread "
                     "count than the buffer was reordered under, nt_hint: %ld "
                     "vs threads: %ld\n",
                     (lcntx_l.gemm_kernel_hints).nt_hint,
                     dlp_gemm_effective_thread_count(
                         rntm_g.num_threads, rntm_g.ic_ways, rntm_g.jc_ways));
        }
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err);
        goto err_hndl;
    }

    // Initialize DLP Plus kernel path. The kernel is the BF16 GEMM microkernel
    // (or, for m == 1 / n == 1, the BF16 GEMV kernel) generated to read an
    // F32 A.
    lcntx_l.dlp_kernel_hndl.kernel_base = NULL;

    dlp_init_and_get_kernel_hndl(DLP_KERNEL_F32BF16F32OF32, order, mtag_a,
                                 mtag_b, m, n, k, rs_a, cs_a, rs_b, cs_b, rs_c,
                                 cs_c, (void*)&alpha, (void*)&beta,
                                 post_op_list, &lcntx_l, DLP_F32);

    // Invalid handle means that the jit kernel generation has failed. Do not
    // attempt to execute the kernel, and return an error instead.
    if (lcntx_l.dlp_kernel_hndl.kernel_base == NULL) {
        dlp_print_msg(" F32xBF16 JIT kernel generation failed.", __FILE__,
                      __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_INVALID_JIT_KERNEL);
        goto err_hndl;
    }

    // Take the split the DE resolved; the decorator finds these set and hands
    // them back rather than deriving its own.
    rntm_g.ic_ways = lcntx_l.thread_info.ic_ways;
    rntm_g.jc_ways = lcntx_l.thread_info.jc_ways;

    // JIT pack B. B is BF16 and is packed exactly as for the BF16 API, so this
    // is the BF16 pack-B kernel. A reordered B is already in the packed
    // layout, so no pack-B kernel is needed.
    lcntx_l.dlp_pack_kernel_hndl.pack_b_hndl.kernel_base = NULL;
    if (mtag_b != REORDERED) {
        dlp_init_and_get_packb_kernel_hndl(DLP_KERNEL_BF16BF16F32OF32, n, k,
                                           rs_b, cs_b, &lcntx_l);

        // n == 1 gemv copies B rather than packing it into an NR panel
        // (NR == 1), and therefore needs no pack-B kernel.
        if ((lcntx_l.blksz.NR > 1)
            && (lcntx_l.dlp_pack_kernel_hndl.pack_b_hndl.kernel_base == NULL)) {
            DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_INVALID_JIT_KERNEL);
            goto err_hndl;
        }
    }

    // Both inits are done, so the tile the packed buffers are written against
    // is final.
    dlp_upd_pack_strides(DLP_KERNEL_BF16BF16F32OF32, &lcntx_l);

    err = dlp_gemm_validate_metadata_with_lcntx(metadata, &lcntx_l);
    if (err != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Local cntx diverged or corrupted from metadata, "
                 "local cntx values -> MC: %ld, NC: %ld, KC: %ld, "
                 "MR: %ld, NR: %ld\n",
                 lcntx_l.blksz.MC, lcntx_l.blksz.NC, lcntx_l.blksz.KC,
                 lcntx_l.blksz.MR, lcntx_l.blksz.NR);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err);
        goto err_hndl;
    }

    // Create ops bundle for standard GEMM (post-ops only)
    dlp_gemm_ops_bundle_t ops = DLP_GEMM_OPS_BUNDLE_INIT_STANDARD(post_op_list);

#ifdef DLP_ENABLE_OPENMP
    if (dlp_is_single_thread(&rntm_g) == FALSE) {
        dlp_gemm_f32bf16f32of32_openmp_thread_decorator(
            m, n, k, a, rs_a, cs_a, mtag_a, b, rs_b, cs_b, mtag_b, c, rs_c,
            cs_c, alpha, beta, &rntm_g, &lcntx_l, &ops, DLP_F32);
    } else
#endif
    {
        dlp_gemm_f32bf16f32of32_thread_decorator(
            m, n, k, a, rs_a, cs_a, mtag_a, b, rs_b, cs_b, mtag_b, c, rs_c,
            cs_c, alpha, beta, &rntm_g, &lcntx_l, &ops, DLP_F32);
    }

err_hndl:;
    DLP_GEMM_STOP_LOGGER();
}
