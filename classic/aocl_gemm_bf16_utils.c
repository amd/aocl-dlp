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
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS”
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

#include <string.h>

#include "aocl_dlp_gemm_check.h"
#include "bf16bf16f32/dlp_gemm_reorder_bf16.h"
#include "classic/aocl_gemm_interface_apis.h"
#include "config/dlp_gemm_config.h"
#include "dlp_gemm_types.h"
#include "gemm_utils/dlp_gemm_reorder_layout.h"
#include "gemm_utils/dlp_gemm_utils.h"
#include "kernels/bf16bf16f32/dlp_gemm_pack_bf16.h"

void
aocl_reorder_bf16bf16f32of32_reference(const char      order,
                                       const char      trans,
                                       const char      mat_type,
                                       const bfloat16* input_buf_addr,
                                       bfloat16*       reorder_buf_addr,
                                       const md_t      k,
                                       const md_t      n,
                                       const md_t      ldb,
                                       dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_REORDER_CHECK("bf16bf16f32of32_reference", order, trans, mat_type,
                           input_buf_addr, reorder_buf_addr, k, n, ldb, err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    dlp_trans_t dlp_trans;
    /* Map BLAS chars to their corresponding DLP enumerated type value. */
    dlp_param_map_netlib_to_dlp_trans(trans, &dlp_trans);

    md_t rs_b = 0, cs_b = 0;
    if ((order == 'r') || (order == 'R')) {
        rs_b = dlp_is_notrans(dlp_trans) ? ldb : 1;
        cs_b = dlp_is_notrans(dlp_trans) ? 1 : ldb;
    } else if ((order == 'c') || (order == 'C')) {
        rs_b = dlp_is_notrans(dlp_trans) ? 1 : ldb;
        cs_b = dlp_is_notrans(dlp_trans) ? ldb : 1;
    }

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);

    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return; // Only B is supported.
    }

    // n == 1 is a vector: GEMV wants it unreordered, and the size API
    // allocates k elements with no NR/k_factor pad.
    if (n == 1) {
        if (rs_b == 1) {
            memcpy(reorder_buf_addr, input_buf_addr, (k * sizeof(bfloat16)));
        } else {
            for (iter_t k0 = 0; k0 < k; k0++) {
                reorder_buf_addr[k0] = input_buf_addr[k0 * rs_b];
            }
        }
        return;
    }
    // Initialize a local runtime with global settings if necessary. Note
    // that in the case that a runtime is passed in, we make a local copy.
    dlp_rntm_t rntm_g;
    dlp_rntm_init_from_global(&rntm_g);

    dlp_gemm_cntx_t lcntx_g = *(dlp_gemm_get_global_cntx_obj(BF16BF16F32OF32));
    err_no =
        dlp_gemm_upd_cntx_with_metadata(BF16BF16F32OF32, &lcntx_g, metadata);
    if (err_no != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Failed to update context with metadata.", __FILE__,
                      __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    err_no = dlp_gemm_validate_hints(&lcntx_g);
    if (err_no != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "GEMM hints must be zero (unset) or positive, got "
                 "m_hint: %ld nt_hint: %ld\n",
                 (lcntx_g.gemm_kernel_hints).m_hint,
                 (lcntx_g.gemm_kernel_hints).nt_hint);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    // Hack to get the DE derived NR.
    lcntx_g.dlp_pack_kernel_hndl.pack_b_hndl.kernel_base = NULL;
    dlp_init_and_get_packb_kernel_hndl(DLP_KERNEL_BF16BF16F32OF32, n, k, rs_b,
                                       cs_b, &lcntx_g);

    // The init is done, so the panel width the reorder writes is final.
    dlp_upd_pack_strides(DLP_KERNEL_BF16BF16F32OF32, &lcntx_g);

    err_no = dlp_gemm_validate_metadata_with_lcntx(metadata, &lcntx_g);
    if (err_no != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Local cntx diverged or corrupted from metadata, "
                 "local cntx values -> MC: %ld, NC: %ld, KC: %ld, "
                 "MR: %ld, NR: %ld\n",
                 lcntx_g.blksz.MC, lcntx_g.blksz.NC, lcntx_g.blksz.KC,
                 lcntx_g.blksz.MR, lcntx_g.blksz.NR);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return;
    }

    if (!dlp_reorder_ref_blocks_legal(lcntx_g.blksz.NR,
                                      dlp_get_packb_bf16bf16f32of32_min_NR(),
                                      lcntx_g.blksz.KC, 2)) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_INVALID_BLOCK_PARAMS);
        return;
    }

    dlp_reorder_ref_reorderb(
        reorder_buf_addr, input_buf_addr, sizeof(bfloat16), 2, n, k,
        lcntx_g.blksz.NR, dlp_get_packb_bf16bf16f32of32_min_NR(),
        lcntx_g.blksz.NC, lcntx_g.blksz.KC, rs_b, cs_b, rntm_g.num_threads);
}

void
aocl_unreorder_bf16bf16f32of32_reference(const char      order,
                                         const char      trans,
                                         const char      mat_type,
                                         const bfloat16* reorder_buf_addr,
                                         bfloat16*       output_buf_addr,
                                         const md_t      k,
                                         const md_t      n,
                                         const md_t      ldb,
                                         dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_UNREORDER_CHECK("bf16bf16f32of32_reference", order, trans,
                             mat_type, reorder_buf_addr, output_buf_addr, k, n,
                             ldb, err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    dlp_trans_t dlp_trans;
    dlp_param_map_netlib_to_dlp_trans(trans, &dlp_trans);

    md_t rs_b = 0, cs_b = 0;
    dlp_reorder_plain_strides(order, dlp_trans, ldb, &rs_b, &cs_b);

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);

    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return; // Only B is supported.
    }

    // n == 1 is a vector: GEMV wants it unreordered, and the size API
    // allocates k elements with no NR/k_factor pad.
    if (n == 1) {
        if (rs_b == 1) {
            memcpy(output_buf_addr, reorder_buf_addr, (k * sizeof(bfloat16)));
        } else {
            for (iter_t k0 = 0; k0 < k; k0++) {
                output_buf_addr[k0 * rs_b] = reorder_buf_addr[k0];
            }
        }
        return;
    }

    // Initialize a local runtime with global settings if necessary. Note
    // that in the case that a runtime is passed in, we make a local copy.
    dlp_rntm_t rntm_g;
    dlp_rntm_init_from_global(&rntm_g);

    dlp_gemm_cntx_t lcntx_g = *(dlp_gemm_get_global_cntx_obj(BF16BF16F32OF32));
    err_no =
        dlp_gemm_upd_cntx_with_metadata(BF16BF16F32OF32, &lcntx_g, metadata);
    if (err_no != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Failed to update context with metadata.", __FILE__,
                      __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    err_no = dlp_gemm_validate_hints(&lcntx_g);
    if (err_no != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "GEMM hints must be zero (unset) or positive, got "
                 "m_hint: %ld nt_hint: %ld\n",
                 (lcntx_g.gemm_kernel_hints).m_hint,
                 (lcntx_g.gemm_kernel_hints).nt_hint);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    // Hack to get the DE derived NR.
    lcntx_g.dlp_pack_kernel_hndl.pack_b_hndl.kernel_base = NULL;
    dlp_init_and_get_packb_kernel_hndl(DLP_KERNEL_BF16BF16F32OF32, n, k, rs_b,
                                       cs_b, &lcntx_g);

    // The init is done, so the panel width the reorder writes is final.
    dlp_upd_pack_strides(DLP_KERNEL_BF16BF16F32OF32, &lcntx_g);

    err_no = dlp_gemm_validate_metadata_with_lcntx(metadata, &lcntx_g);
    if (err_no != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Local cntx diverged or corrupted from metadata, "
                 "local cntx values -> MC: %ld, NC: %ld, KC: %ld, "
                 "MR: %ld, NR: %ld\n",
                 lcntx_g.blksz.MC, lcntx_g.blksz.NC, lcntx_g.blksz.KC,
                 lcntx_g.blksz.MR, lcntx_g.blksz.NR);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return;
    }

    if (!dlp_reorder_ref_blocks_legal(lcntx_g.blksz.NR,
                                      dlp_get_packb_bf16bf16f32of32_min_NR(),
                                      lcntx_g.blksz.KC, 2)) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_INVALID_BLOCK_PARAMS);
        return;
    }

    dlp_reorder_ref_unreorderb(
        output_buf_addr, reorder_buf_addr, sizeof(bfloat16), 2, n, k,
        lcntx_g.blksz.NR, dlp_get_packb_bf16bf16f32of32_min_NR(),
        lcntx_g.blksz.NC, lcntx_g.blksz.KC, rs_b, cs_b, rntm_g.num_threads);
}

msz_t
aocl_get_reorder_buf_size_bf16bf16f32of32(const char      order,
                                          const char      trans,
                                          const char      mat_type,
                                          const md_t      k,
                                          const md_t      n,
                                          dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_REORDER_BUF_SIZE_CHECK("bf16bf16f32of32", order, trans, mat_type,
                                    k, n, err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return 0; // Error.
    }

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);

    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return 0; // Only B is supported.
    }

    dlp_gemm_cntx_t lcntx_l = *(dlp_gemm_get_global_cntx_obj(BF16BF16F32OF32));
    err_no =
        dlp_gemm_upd_cntx_with_metadata(BF16BF16F32OF32, &lcntx_l, metadata);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return 0;
    }
    err_no = dlp_gemm_validate_metadata_with_lcntx(metadata, &lcntx_l);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return 0;
    }
    if (!dlp_reorder_ref_blocks_legal(lcntx_l.blksz.NR,
                                      dlp_get_packb_bf16bf16f32of32_min_NR(),
                                      lcntx_l.blksz.KC, 2)) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_INVALID_BLOCK_PARAMS);
        return 0;
    }

    // Extra space since packing does width in multiples of 16. The bf16
    // instruction can be used as long as at least one zmm register can be fully
    // loaded; and since k_dim needs to be at least 2, having n_dim at least 16
    // should give 2x16=32 elements, enough for 1 zmm register.The padding is
    // not rounded to NR (=64), since that would result in memory wastage.
#ifdef DLP_KERNELS_ZEN4
    md_t n_reorder;
    /*It is expected that while bf16 input is passed to AVX2 kernels,
      the unreorder/conversion of bf16->f32 is done, which expects the
      reordered matrix to be padded with n multiple of 16, k multiple of 2. */
    if (n == 1) {
        n_reorder = 1;
    } else {
        n_reorder = dlp_make_multiple_of_n(n, 16);
    }

    // Extra space since packing does length in multiples of 2.
    md_t k_reorder;
    if (n == 1) {
        k_reorder = k;
    } else {
        k_reorder = dlp_make_multiple_of_n(k, 2);
    }
#else
    md_t n_reorder = dlp_make_multiple_of_n(n, 16);
    md_t k_reorder = dlp_make_multiple_of_n(k, 2);
#endif
    msz_t size_req = 0;
    if (!dlp_reorder_size_bytes(k_reorder, n_reorder, (md_t)sizeof(int16_t), 0,
                                &size_req)) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_INVALID_MATRIX_DIMENSION);
        return 0;
    }

    return size_req;
}

void
aocl_reorder_bf16bf16f32of32(const char      order,
                             const char      trans,
                             const char      mat_type,
                             const bfloat16* input_buf_addr,
                             bfloat16*       reorder_buf_addr,
                             const md_t      k,
                             const md_t      n,
                             const md_t      ldb,
                             dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    // Check if avx-2 or avx512_bf16 ISA is supported, dlp_gemm matmul only
    // works with it.
    if (dlp_cpuid_is_avx512bf16_supported() == FALSE) {
        if (dlp_cpuid_is_avx2fma3_supported() == FALSE) {
            dlp_print_msg(
                " AVX512_BF16 ISA  and AVX2 ISA not supported by processor, "
                "cannot perform bf16bf16f32/f32f32f32 gemm.",
                __FILE__, __LINE__);
            DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
            return; // Error.
        }

        aocl_reorder_bf16bf16f32of32_reference(order, trans, mat_type,
                                               input_buf_addr, reorder_buf_addr,
                                               k, n, ldb, metadata);

        return;
    }

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_REORDER_CHECK("bf16bf16f32of32", order, trans, mat_type,
                           input_buf_addr, reorder_buf_addr, k, n, ldb, err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    dlp_trans_t dlp_trans;
    /* Map BLAS chars to their corresponding DLP enumerated type value. */
    dlp_param_map_netlib_to_dlp_trans(trans, &dlp_trans);

    md_t rs_b = 0, cs_b = 0;
    if ((order == 'r') || (order == 'R')) {
        rs_b = dlp_is_notrans(dlp_trans) ? ldb : 1;
        cs_b = dlp_is_notrans(dlp_trans) ? 1 : ldb;
    } else if ((order == 'c') || (order == 'C')) {
        rs_b = dlp_is_notrans(dlp_trans) ? 1 : ldb;
        cs_b = dlp_is_notrans(dlp_trans) ? ldb : 1;
    }

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);

    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return; // Only B is supported.
    }

#ifdef DLP_KERNELS_ZEN4
    /*When AOCL_DLP_ENABLE_INSTRUCTIONS=AVX2, f32 kernels would be executed for
      bf16 input, for which re-ordered bf16 input is converted and unreordered
      to hold f32 values. The un-reorder/convert API considers the padded bf16
      input.*/
    if (dlp_gemm_get_enabled_arch() == DLP_ARCH_ZEN3) {
        aocl_reorder_bf16bf16f32of32_reference(order, trans, mat_type,
                                               input_buf_addr, reorder_buf_addr,
                                               k, n, ldb, metadata);
        return;
    }
    if (n == 1) {
        if (rs_b == 1) {
            memcpy(reorder_buf_addr, input_buf_addr, (k * sizeof(bfloat16)));
        } else {
            for (iter_t k0 = 0; k0 < k; k0++) {
                reorder_buf_addr[k0] = input_buf_addr[k0 * rs_b];
            }
        }
        return;
    }
#endif
    // Initialize a local runtime with global settings if necessary. Note
    // that in the case that a runtime is passed in, we make a local copy.
    dlp_rntm_t rntm_g;
    dlp_rntm_init_from_global(&rntm_g);

    dlp_gemm_cntx_t lcntx_g = *(dlp_gemm_get_global_cntx_obj(BF16BF16F32OF32));
    err_no =
        dlp_gemm_upd_cntx_with_metadata(BF16BF16F32OF32, &lcntx_g, metadata);
    if (err_no != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Failed to update context with metadata.", __FILE__,
                      __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    // A malformed hint is refused here rather than packed against. Only the
    // negative test applies: the pair describes the GEMMs that will consume
    // this panel, and this call is not one of them, so there is no thread count
    // to hold nt_hint to. The runtime this Reorder happens to run under
    // describes nothing about those GEMMs.
    err_no = dlp_gemm_validate_hints(&lcntx_g);
    if (err_no != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "GEMM hints must be zero (unset) or positive, got "
                 "m_hint: %ld nt_hint: %ld\n",
                 (lcntx_g.gemm_kernel_hints).m_hint,
                 (lcntx_g.gemm_kernel_hints).nt_hint);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    // JIT pack B (BF16): the pack-B kernel used by the reorder path, mirroring
    // the F32 reorder scaffolding. cs_b == 1 selects the row-major packer;
    // cs_b != 1 (with rs_b == 1, i.e. transB) selects the column-major 16x16
    // transpose packer. lcntx_g is already a local copy (with metadata-tuned
    // block sizes applied above), so installing the handle here does not mutate
    // the shared global context object.
    lcntx_g.dlp_pack_kernel_hndl.pack_b_hndl.kernel_base = NULL;
    dlp_init_and_get_packb_kernel_hndl(DLP_KERNEL_BF16BF16F32OF32, n, k, rs_b,
                                       cs_b, &lcntx_g);

    // An arch without AVX512-BF16 has already returned above (through the
    // reference reorder), so by this point a pack-B kernel is expected to
    // exist and a NULL handle means JIT generation failed. Honour that as an
    // error instead of silently falling back to the intrinsic packer.
    if (lcntx_g.dlp_pack_kernel_hndl.pack_b_hndl.kernel_base == NULL) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_INVALID_JIT_KERNEL);
        return; // Error.
    }

    // The init is done, so the panel width the reorder writes is final.
    dlp_upd_pack_strides(DLP_KERNEL_BF16BF16F32OF32, &lcntx_g);

    err_no = dlp_gemm_validate_metadata_with_lcntx(metadata, &lcntx_g);
    if (err_no != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Local cntx diverged or corrupted from metadata, "
                 "local cntx values -> MC: %ld, NC: %ld, KC: %ld, "
                 "MR: %ld, NR: %ld\n",
                 lcntx_g.blksz.MC, lcntx_g.blksz.NC, lcntx_g.blksz.KC,
                 lcntx_g.blksz.MR, lcntx_g.blksz.NR);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return;
    }

    // Create dummy b_reorder obj.
    dlp_gemm_obj_t b_reorder;
    b_reorder.storage.aligned_buffer = reorder_buf_addr;

    // Create dummy original b obj;
    dlp_gemm_obj_t b;
    b.storage.aligned_buffer = (void*)input_buf_addr;
    b.rs                     = rs_b;
    b.cs                     = cs_b;
    b.width                  = n;
    b.length                 = k;

    dlp_reorderb_nr64_bf16bf16f32of32(&b, &b_reorder, &rntm_g, &lcntx_g);
}

void
aocl_reorder_f32obf16(const char      order,
                      const char      trans,
                      const char      mat_type,
                      const float*    input_buf_addr,
                      bfloat16*       reorder_buf_addr,
                      const md_t      k,
                      const md_t      n,
                      const md_t      ldb,
                      dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    // Check if avx512_bf16 ISA is supported, dlp_gemm matmul only works with
    // it.
    if (dlp_cpuid_is_avx512bf16_supported() == FALSE) {
        dlp_print_msg(" AVX512_BF16 ISA not supported by processor, "
                      "cannot perform bf16bf16f32 gemm.",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return; // Error.
    }

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_REORDER_CHECK("f32obf16", order, trans, mat_type, input_buf_addr,
                           reorder_buf_addr, k, n, ldb, err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    dlp_trans_t dlp_trans;
    /* Map BLAS chars to their corresponding DLP enumerated type value. */
    dlp_param_map_netlib_to_dlp_trans(trans, &dlp_trans);

    md_t rs_b = 0, cs_b = 0;
    if ((order == 'r') || (order == 'R')) {
        rs_b = dlp_is_notrans(dlp_trans) ? ldb : 1;
        cs_b = dlp_is_notrans(dlp_trans) ? 1 : ldb;
    } else if ((order == 'c') || (order == 'C')) {
        rs_b = dlp_is_notrans(dlp_trans) ? 1 : ldb;
        cs_b = dlp_is_notrans(dlp_trans) ? ldb : 1;
    }

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);

    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return; // Only B is supported.
    }

#if (defined(DLP_KERNELS_ZEN4))
    if (n == 1) {
        if (rs_b == 1) {
            for (iter_t k0 = 0; k0 < k; k0++) {
                memcpy(&reorder_buf_addr[k0], (char*)(&input_buf_addr[k0]) + 2,
                       sizeof(bfloat16));
            }
        } else {
            for (iter_t k0 = 0; k0 < k; k0++) {
                memcpy(&reorder_buf_addr[k0],
                       (char*)(&input_buf_addr[k0 * rs_b]) + 2,
                       sizeof(bfloat16));
            }
        }
        return;
    }
#endif

    // Initialize a local runtime with global settings if necessary. Note
    // that in the case that a runtime is passed in, we make a local copy.
    dlp_rntm_t rntm_g;
    dlp_rntm_init_from_global(&rntm_g);

    dlp_gemm_cntx_t lcntx_g = *(dlp_gemm_get_global_cntx_obj(F32OBF16));
    err_no = dlp_gemm_upd_cntx_with_metadata(F32OBF16, &lcntx_g, metadata);
    if (err_no != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Failed to update context with metadata.", __FILE__,
                      __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    // Create dummy b_reorder obj.
    dlp_gemm_obj_t b_reorder;
    b_reorder.storage.aligned_buffer = reorder_buf_addr;

    // Create dummy original b obj;
    dlp_gemm_obj_t b;
    b.storage.aligned_buffer = (void*)input_buf_addr;
    b.rs                     = rs_b;
    b.cs                     = cs_b;
    b.width                  = n;
    b.length                 = k;

    dlp_reorderb_mxp_nr64_f32obf16(&b, &b_reorder, &rntm_g, &lcntx_g);
}

void
aocl_unreorder_bf16bf16f32of32(const char      order,
                               const char      trans,
                               const char      mat_type,
                               const bfloat16* reorder_buf_addr,
                               bfloat16*       output_buf_addr,
                               const md_t      k,
                               const md_t      n,
                               const md_t      ldb,
                               dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    // Check if avx512_bf16 ISA is supported, dlp_gemm matmul only works with
    // it.
    if (dlp_cpuid_is_avx512bf16_supported() == FALSE) {
        dlp_print_msg(" AVX512_BF16 ISA not supported by processor, "
                      "cannot perform bf16bf16f32 gemm.",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return; // Error.
    }

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_UNREORDER_CHECK("bf16bf16f32of32", order, trans, mat_type,
                             reorder_buf_addr, output_buf_addr, k, n, ldb,
                             err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    dlp_trans_t dlp_trans;
    dlp_param_map_netlib_to_dlp_trans(trans, &dlp_trans);

    md_t rs_b = 0, cs_b = 0;
    dlp_reorder_plain_strides(order, dlp_trans, ldb, &rs_b, &cs_b);

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);

    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return; // Only B is supported.
    }
#ifdef DLP_KERNELS_ZEN4
    if (n == 1) {
        if (rs_b == 1) {
            memcpy(output_buf_addr, reorder_buf_addr, (k * sizeof(bfloat16)));
        } else {
            for (iter_t k0 = 0; k0 < k; k0++) {
                output_buf_addr[k0 * rs_b] = reorder_buf_addr[k0];
            }
        }
        return;
    }
#endif
    // Initialize a local runtime with global settings if necessary. Note
    // that in the case that a runtime is passed in, we make a local copy.
    dlp_rntm_t rntm_g;
    dlp_rntm_init_from_global(&rntm_g);

    dlp_gemm_cntx_t lcntx_g = *(dlp_gemm_get_global_cntx_obj(BF16BF16F32OF32));
    err_no =
        dlp_gemm_upd_cntx_with_metadata(BF16BF16F32OF32, &lcntx_g, metadata);
    if (err_no != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Failed to update context with metadata.", __FILE__,
                      __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    err_no = dlp_gemm_validate_hints(&lcntx_g);
    if (err_no != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "GEMM hints must be zero (unset) or positive, got "
                 "m_hint: %ld nt_hint: %ld\n",
                 (lcntx_g.gemm_kernel_hints).m_hint,
                 (lcntx_g.gemm_kernel_hints).nt_hint);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    // Hack to get the DE derived NR.
    lcntx_g.dlp_pack_kernel_hndl.pack_b_hndl.kernel_base = NULL;
    dlp_init_and_get_packb_kernel_hndl(DLP_KERNEL_BF16BF16F32OF32, n, k, rs_b,
                                       cs_b, &lcntx_g);

    // The init is done, so the panel width the reorder writes is final.
    dlp_upd_pack_strides(DLP_KERNEL_BF16BF16F32OF32, &lcntx_g);

    err_no = dlp_gemm_validate_metadata_with_lcntx(metadata, &lcntx_g);
    if (err_no != DLP_CLSC_SUCCESS) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Local cntx diverged or corrupted from metadata, "
                 "local cntx values -> MC: %ld, NC: %ld, KC: %ld, "
                 "MR: %ld, NR: %ld\n",
                 lcntx_g.blksz.MC, lcntx_g.blksz.NC, lcntx_g.blksz.KC,
                 lcntx_g.blksz.MR, lcntx_g.blksz.NR);
        dlp_print_msg(msg, __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return;
    }

    // create dummy b_reorder obj.
    dlp_gemm_obj_t b_reorder;
    b_reorder.storage.aligned_buffer = (void*)reorder_buf_addr;

    // create dummy b obj.
    dlp_gemm_obj_t b;
    b.storage.aligned_buffer = (void*)output_buf_addr;
    b.rs                     = rs_b;
    b.cs                     = cs_b;
    b.width                  = n;
    b.length                 = k;

    dlp_unreorderb_nr64_bf16bf16f32of32(&b, &b_reorder, &rntm_g, &lcntx_g);
}

// Missing metadata or a missing B quant op is one group over K, which is
// how reorder is called before scales exist. A present op uses the same
// rule as dlp_gemm_translate_to_pre_ops_list(): dequantize or expand, 0
// means full K, and a smaller group must be even.
static dlp_clsc_err_t
dlp_get_bf16s4_group_size_from_metadata(const dlp_metadata_t* metadata,
                                        const md_t            k,
                                        md_t*                 group_size)
{
    if (group_size == NULL) {
        return DLP_CLSC_NULL_POINTER;
    }

    if ((metadata == NULL) || (metadata->b_quant_op == NULL)) {
        *group_size = k;
        return DLP_CLSC_SUCCESS;
    }

    const dlp_quant_op_t* op = metadata->b_quant_op;
    if ((op->quant_op_kind != DLP_QUANT_OP_DEQUANTIZE)
        && (op->quant_op_kind != DLP_QUANT_OP_EXPAND)) {
        return DLP_CLSC_NOT_SUPPORTED;
    }

    md_t gs = op->group_size;
    if (gs == 0) {
        gs = k;
    }
    if ((gs <= 0) || (gs > k)) {
        return DLP_CLSC_INVALID_GROUP_DIMENSION;
    }
    if ((gs != k) && ((gs % 2) != 0)) {
        return DLP_CLSC_INVALID_GROUP_DIMENSION;
    }

    *group_size = gs;
    return DLP_CLSC_SUCCESS;
}

msz_t
aocl_get_reorder_buf_size_bf16s4f32of32(const char      order,
                                        const char      trans,
                                        const char      mat_type,
                                        const md_t      k,
                                        const md_t      n,
                                        dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    // AVX512-BF16 selects the bf16 kernel. The s4 packers that consume this
    // reorder buffer execute vpmultishiftqb (VBMI) and EVEX-YMM ops (VL).
    if ((dlp_cpuid_is_avx512bf16_configured() == FALSE)
        || (dlp_cpuid_is_avx512vbmi_supported() == FALSE)
        || (dlp_cpuid_is_avx512vl_supported() == FALSE)) {
        dlp_print_msg(" AVX512_BF16, AVX512_VBMI and AVX512_VL are required, "
                      "cannot perform bf16s4f32 reorder.",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return 0; // Error.
    }

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_REORDER_BUF_SIZE_CHECK("bf16s4f32of32", order, trans, mat_type, k,
                                    n, err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return 0; // Error.
    }

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);

    // Only B is supported (same contract as s8s8 sym-quant / unreorder).
    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return 0;
    }

    md_t n_reorder;

    /*if (n == 1)
    {
        n_reorder = 1;
    }
    else*/
    {
        n_reorder = dlp_make_multiple_of_n(n, 16);
    }

    // Extra space since packing does length in multiples of 2.
    md_t k_reorder;
    /*if (n == 1)
    {
        k_reorder = k;
    }
    else*/
    {
        k_reorder = dlp_make_multiple_of_n(k, 2);
    }

    msz_t size_req = (sizeof(int8_t) * k_reorder * n_reorder) / 2;
    return size_req;
}

void
aocl_reorder_bf16s4f32of32(const char      order,
                           const char      trans,
                           const char      mat_type,
                           const int8_t*   input_buf_addr,
                           int8_t*         reorder_buf_addr,
                           const md_t      k,
                           const md_t      n,
                           const md_t      ldb,
                           dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    // AVX512-BF16 selects the bf16 kernel. The s4 packers that consume this
    // reorder buffer execute vpmultishiftqb (VBMI) and EVEX-YMM ops (VL).
    if ((dlp_cpuid_is_avx512bf16_configured() == FALSE)
        || (dlp_cpuid_is_avx512vbmi_supported() == FALSE)
        || (dlp_cpuid_is_avx512vl_supported() == FALSE)) {
        dlp_print_msg(" AVX512_BF16, AVX512_VBMI and AVX512_VL are required, "
                      "cannot perform bf16s4f32 reorder.",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return; // Error.
    }

    // Set MC, NC, KC, NR, MR.
    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_REORDER_CHECK("bf16s4f32of32", order, trans, mat_type,
                           input_buf_addr, reorder_buf_addr, k, n, ldb, err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    dlp_trans_t dlp_trans;
    /* Map BLAS chars to their corresponding DLP enumerated type value. */
    dlp_param_map_netlib_to_dlp_trans(trans, &dlp_trans);

    md_t rs_b = 0, cs_b = 0;
    if ((order == 'r') || (order == 'R')) {
        rs_b = dlp_is_notrans(dlp_trans) ? ldb : 1;
        cs_b = dlp_is_notrans(dlp_trans) ? 1 : ldb;
    } else if ((order == 'c') || (order == 'C')) {
        rs_b = dlp_is_notrans(dlp_trans) ? 1 : ldb;
        cs_b = dlp_is_notrans(dlp_trans) ? ldb : 1;
    } else {
        return; // Error
    }

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);

    // Only B is supported (same contract as s8s8 sym-quant / unreorder).
    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return;
    }

    // Initialize a local runtime with global settings if necessary. Note
    // that in the case that a runtime is passed in, we make a local copy.
    dlp_rntm_t rntm_g;
    dlp_rntm_init_from_global(&rntm_g);

    // Block sizes, SUP thresholds and GEMM hints are ignored. GEMM walks
    // the table blocks, so applying them here would pack panels
    // GEMM cannot read back. group_size selects KC alignment and must match
    // the GEMM/unreorder metadata; the packed buffer has no header.
    md_t group_size = 0;
    err_no = dlp_get_bf16s4_group_size_from_metadata(metadata, k, &group_size);
    if (err_no != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Invalid group size for bf16s4f32of32 reorder.",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return; // Error.
    }

    dlp_gemm_cntx_t lcntx_g = *(dlp_gemm_get_global_cntx_obj(BF16S4F32OF32));
    if (group_size != k) {
        lcntx_g.blksz.KC =
            dlp_gemm_align_kc_to_group(lcntx_g.blksz.KC, group_size);
    }

    // Create dummy b_reorder obj.
    dlp_gemm_obj_t b_reorder;
    b_reorder.storage.aligned_buffer = reorder_buf_addr;

    // Create dummy original b obj;
    dlp_gemm_obj_t b;
    b.storage.aligned_buffer = (void*)input_buf_addr;
    b.rs                     = rs_b;
    b.cs                     = cs_b;
    b.width                  = n;
    b.length                 = k;
    b.mat_type               = input_mat_type;

    dlp_reorderb_nr64_bf16s4f32of32(&b, &b_reorder, &rntm_g, &lcntx_g);
}

void
aocl_unreorder_bf16s4f32of32(const char      order,
                             const char      trans,
                             const char      mat_type,
                             const int8_t*   reorder_buf_addr,
                             int8_t*         output_buf_addr,
                             const md_t      k,
                             const md_t      n,
                             const md_t      ldb,
                             dlp_metadata_t* metadata)
{
    DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_SUCCESS);

    dlp_init_global_cntx();

    dlp_clsc_err_t err_no = DLP_CLSC_SUCCESS;
    AOCL_DLP_UNREORDER_CHECK("bf16s4f32of32", order, trans, mat_type,
                             reorder_buf_addr, output_buf_addr, k, n, ldb,
                             err_no);
    if (err_no != DLP_CLSC_SUCCESS) {
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return;
    }

    dlp_trans_t dlp_trans;
    dlp_param_map_netlib_to_dlp_trans(trans, &dlp_trans);

    md_t rs_b = 0, cs_b = 0;
    dlp_reorder_plain_strides(order, dlp_trans, ldb, &rs_b, &cs_b);

    AOCL_DLP_MATRIX_TYPE input_mat_type;
    dlp_param_map_char_to_lpmat_type(mat_type, &input_mat_type);
    if (input_mat_type != B_MATRIX) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_NOT_SUPPORTED);
        return;
    }

    // Must match the group_size used for reorder / GEMM; no packed header.
    md_t group_size = 0;
    err_no = dlp_get_bf16s4_group_size_from_metadata(metadata, k, &group_size);
    if (err_no != DLP_CLSC_SUCCESS) {
        dlp_print_msg(" Invalid group size for bf16s4f32of32 unreorder.",
                      __FILE__, __LINE__);
        DLP_METADATA_SET_ERROR(metadata, err_no);
        return;
    }

    dlp_gemm_cntx_t lcntx_g = *(dlp_gemm_get_global_cntx_obj(BF16S4F32OF32));
    // The s4 packer cuts a panel into 64-wide chunks, then a 48/32/16 fringe
    // and a 16-wide tail. That is min_NR 16. Metadata block sizes are not
    // applied, matching reorder.
    const md_t min_NR = 16;
    md_t       KC     = lcntx_g.blksz.KC;
    if (group_size != k) {
        KC = dlp_gemm_align_kc_to_group(KC, group_size);
    }
    if (!dlp_reorder_ref_blocks_legal(lcntx_g.blksz.NR, min_NR, KC, 2)) {
        DLP_METADATA_SET_ERROR(metadata, DLP_CLSC_INVALID_BLOCK_PARAMS);
        return;
    }

    dlp_rntm_t rntm_g;
    dlp_rntm_init_from_global(&rntm_g);

    dlp_reorder_s4_unreorderb(output_buf_addr, reorder_buf_addr, 2, n, k,
                              lcntx_g.blksz.NR, min_NR, lcntx_g.blksz.NC, KC,
                              rs_b, cs_b, rntm_g.num_threads);
}
