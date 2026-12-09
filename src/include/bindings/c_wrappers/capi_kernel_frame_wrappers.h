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

#ifndef CAPI_KERNEL_FRAME_WRAPPERS_H
#define CAPI_KERNEL_FRAME_WRAPPERS_H

#include <assert.h>
#include <stdint.h>

#include "classic/aocl_gemm_metadata.h"
#include "classic/dlp_base_types.h"
#include "classic/dlp_macros.h"

typedef enum
{
    UNPACKED  = 0,
    PACK      = 1,
    PACK_KC   = 2,
    PACK_NR   = 3,
    REORDERED = 4,
} AOCL_DLP_MEMORY_TAG;

// Post-ops codes.
typedef enum
{
    POST_OPS_DISABLE              = 0,
    POST_OPS_BIAS                 = 1,
    POST_OPS_RELU                 = 2,
    POST_OPS_RELU_SCALE           = 3,
    POST_OPS_GELU_TANH            = 4,
    POST_OPS_GELU_ERF             = 5,
    POST_OPS_CLIP                 = 6,
    POST_OPS_DOWNSCALE            = 7,
    POST_OPS_MATRIX_ADD           = 8,
    POST_OPS_SWISH                = 9,
    POST_OPS_MATRIX_MUL           = 10,
    POST_OPS_TANH                 = 11,
    POST_OPS_SIGMOID              = 12,
    POST_OPS_SUM                  = 13,
    POST_OPS_ADQUANTIZE           = 14,
    POST_OPS_MISH                 = 15,
    POST_OPS_GATED_SWIGLU         = 16,
    POST_OPS_GATED_SWIGLU_AND_MUL = 17,
    POST_OPS_MAX
} DLP_GEMM_POST_OP_CODE;

// Used as an internal structure.
typedef struct dlp_gemm_post_op_t
{
    uint64_t op_code;
    void*    op_args1; // zero_point, bias, sum_buff
    void*    op_args2; // alpha, storage order, sum_zero_point
    void*    op_args3; // beta, zero_point_len, bias_len
    void*    scale_factor;
    md_t     scale_factor_len;
    void*    bias_zp;     // Zero point pointer (for BIAS dequantization)
    md_t     bias_zp_len; // Zero point length (for BIAS dequantization)
    uint64_t stor_type;
    uint64_t zp_stor_type;
    uint64_t sf_stor_type; // Introduced for sf store type
    /* Granularity of scale_factor: per-tensor (scalar), per-channel (length N,
     * per-output-column) or per-token (length M, per-output-row). Mirrors
     * dlp_sf_t::scale_factor_dim from the user-facing metadata so the consumer
     * does not have to re-derive it from a flag. */
    DLP_PARAM_DIM_TYPE scale_factor_dim;
    /* Caller-provided compacted GLU output buffer D (m x I) and its leading
     * dimension, resolved from the user metadata (dlp_term_op_glu). The
     * terminal GLU writes its half-width result straight into D, so no scratch
     * or copy-back is needed. */
    void*                      glu_d;
    uint64_t                   glu_ld_d;
    struct dlp_gemm_post_op_t* next;
} dlp_gemm_post_op;

typedef struct
{
    dlp_quant_op_t* a_post_quant_op;
    dlp_quant_op_t* b_post_quant_op;
} dlp_group_op;

// Used as an internal structure. B-side WOQ (bf16s4) scale / zp metadata.
typedef struct dlp_gemm_pre_op_t
{
    uint64_t                  op_code;
    uint64_t                  group_size;
    void*                     scale_factor;
    uint64_t                  scale_factor_len;
    DLP_PARAM_DIM_TYPE        scale_factor_dim;
    uint64_t                  scale_factor_type;
    void*                     zero_point;
    uint64_t                  zero_point_len;
    DLP_PARAM_DIM_TYPE        zero_point_dim;
    uint64_t                  zero_point_type;
    struct dlp_gemm_pre_op_t* next;
} dlp_gemm_pre_op;

// Used as an internal structure.
typedef struct dlp_gemm_post_op_attr_t
{
    uint64_t post_op_c_i;
    uint64_t post_op_c_j;
    uint64_t rs_c_downscale;
    uint64_t cs_c_downscale;
    void*    buf_downscale;
    uint64_t is_first_k;
    uint64_t is_last_k;
    uint64_t c_stor_type;
    uint64_t b_sum_offset;
    int32_t* b_col_sum_vec;
    int16_t* b_col_sum_vec_s16;
    /* Caller-provided compacted GLU output buffer D (mandatory for a
     * shape-changing GLU). The terminal GLU half-width store writes its
     * converted (output-typed) result straight into D at the tile home
     * (row-major: column post_op_c_j/2; column-major: row post_op_c_i/2),
     * disjoint per thread -- so no scratch or copy-back is needed. Applies to
     * both f32 and bf16 output. */
    void* buf_d;
    /* Leading dimension of D (in OUTPUT elements): row-major row stride (>= I),
     * column-major column stride (>= m). Used as the compacted-axis stride by
     * the half-width store; the other axis is unit-stride. */
    uint64_t ld_d;
} dlp_gemm_post_op_attr;

typedef struct dlp_gemm_quant_op_attr_t
{
    void*    a_scale_factor;
    uint64_t a_scale_factor_len;
    void*    a_zp;
    uint64_t a_zp_len;
    void*    b_scale_factor;
    uint64_t b_scale_factor_len;
    void*    b_zp;
    uint64_t b_zp_len;
    uint64_t group_size;
    char     a_grp_mul; // 0: A ignores group index (per-token), 1: per-group
    char     b_grp_mul; // 0: B ignores group index (per-channel), 1: per-group
    uint64_t grp_post_op_i;
    uint64_t grp_post_op_j;
    uint64_t grp_post_op_k;
    uint64_t grp_post_op_lda;
    uint64_t grp_post_op_ldb;
    uint64_t grp_post_op_sum_ld;
    DLP_TYPE sf_stor_type;
    DLP_TYPE zp_stor_type;
} dlp_gemm_quant_op_attr;

// TODO: try and check by using same struct for sym-quant and WOQ post JIT
// implementation. Runtime B-side WOQ scale / zp tile state for the quant
// execute path. bf16×{s4,u4} frames fill this today (packsclb / classic
// in-kernel); a future in-kernel JIT widen will consume the same struct. s8
// group-quant callers pass a zeroed value.
typedef struct dlp_gemm_pre_op_attr_t
{
    void*              scale_factor;
    md_t               scale_factor_len;
    md_t               scale_factor_type;
    DLP_PARAM_DIM_TYPE scale_factor_dim;
    void*              zero_point;
    md_t               zero_point_len;
    md_t               zero_point_type;
    DLP_PARAM_DIM_TYPE zero_point_dim;
    md_t               pre_op_b_i;
    md_t               pre_op_b_j;
    md_t               group_size;
    md_t               pre_op_ld;
} dlp_gemm_pre_op_attr;

// Type definitions that can be used by both C and C++ code. The enum tokens
// should follow the exact sequence as in kernelDatatype(kernel_frame_base.h).
typedef enum
{
    DLP_KERNEL_INVALID = 0,
    DLP_KERNEL_U8S8S32OS32,
    DLP_KERNEL_U8S8S32OF32,
    DLP_KERNEL_U8S8S32OF16,
    DLP_KERNEL_U8S8S32OBF16,
    DLP_KERNEL_U8S8S32OU8,
    DLP_KERNEL_U8S8S32OS8,
    DLP_KERNEL_S8S8S32OU8,
    DLP_KERNEL_S8S8S32OS8,
    DLP_KERNEL_S8S8S32OBF16,
    DLP_KERNEL_S8S8S32OF32,
    DLP_KERNEL_S8S8S32OF16,
    DLP_KERNEL_S8S8S32OS32,
    DLP_KERNEL_BF16BF16F32OBF16,
    DLP_KERNEL_BF16BF16F32OF32,
    DLP_KERNEL_F32F32F32OF32,
    DLP_KERNEL_F16F16F16OF16,
    DLP_KERNEL_F16F16F16OF32,
    DLP_KERNEL_F32F16F32OF32,
    DLP_KERNEL_F32BF16F32OF32,
    // Symmetric group-quantized (GroupScale) quant kernel datatypes.
    DLP_KERNEL_S8S8S32OF32_SYM_QUANT,
    DLP_KERNEL_S8S8S32OBF16_SYM_QUANT,
    DLP_KERNEL_S8S4S32OF32_SYM_QUANT,
    DLP_KERNEL_S8S4S32OBF16_SYM_QUANT,
    // WOQ bf16×{s4,u4} quant-bucket keys (BF16 microkernel, frame-side
    // dequant).
    DLP_KERNEL_BF16S4F32OF32,
    DLP_KERNEL_BF16S4F32OBF16,
    DLP_KERNEL_BF16U4F32OF32,
    DLP_KERNEL_BF16U4F32OBF16,
    DLP_KERNEL_DATATYPE_MAX
} kernel_datatype_t;

typedef struct
{
    void*             kernel_base;
    md_t              mr;
    md_t              nr;
    kernel_datatype_t kDtype;
    bool              invokeRD;
} dlp_kernel_hndl_t;

typedef struct
{
    void*             kernel_base;
    md_t              panel_dim;
    md_t              k_factor;
    kernel_datatype_t kDtype;
    uint8_t           src_type;
    uint8_t           dst_type;
} dlp_pack_info_hndl_t;

// Resolved B representation consumed by the quantized GEMM kernel. This is an
// internal result from the decision engine, not an application tuning knob.
// PRE_KERNEL is zero so zero-initialized contexts safely retain the existing
// widened-s8 behavior.
typedef enum
{
    DLP_NIBBLE_WIDEN_PRE_KERNEL = 0,
    DLP_NIBBLE_WIDEN_IN_KERNEL,
} dlp_nibble_widen_site_t;

typedef struct
{
    void*             kernel_base;
    md_t              mr;
    md_t              nr;
    kernel_datatype_t kDtype;
    // Projection of bQuant.mode for the C frame: PRE means the kernel consumes
    // widened s8 bytes; IN means it consumes compact nibble-packed B.
    dlp_nibble_widen_site_t nibble_widen_site;
} dlp_gemm_quant_kernel_hndl_t;

typedef enum
{
    DLP_PACK_A    = 0x1,
    DLP_PACK_B    = 0x2,
    DLP_PACK_BOTH = 0x3
} dlp_pack_request_t;

typedef struct
{
    dlp_pack_info_hndl_t pack_b_hndl;
} dlp_pack_kernel_hndl_t;

typedef struct
{
    md_t MC;
    md_t NC;
    md_t KC;
    md_t NR;
    md_t MR;
} dlp_gemm_block_size_t;

typedef struct
{
    md_t packa_rs;
    md_t packa_cs;
    md_t packb_rs;
    md_t packb_cs;
} dlp_gemm_pack_strides_t;

typedef struct
{
    md_t MT;
    md_t NT;
    md_t KT;
} dlp_gemm_sup_thres_t;

// Thread configuration for the current call, in/out.
//
// On entry the pool is stated one of two ways, never both. Usually num_threads
// carries the count the runtime resolved. Where the caller pinned DLP_IC_NT /
// DLP_JC_NT the ways carry that pin instead and the count is left non-positive,
// ways outranking counts in the runtime's precedence. Non-positive throughout
// means no pool was supplied, which leaves the DE on the context tile and the
// split to the decorator.
//
// The ways travel with the tile because they are one decision: ic_ways bounds
// the M rows a way holds and jc_ways the N panels, so scoring a tile without
// them measures work no thread does. See decision_engine/de_shape_model.hh.
//
// On exit the three describe the partition the chosen tile was resolved under,
// with ic_ways * jc_ways == num_threads, which can be fewer threads than the
// pool offered where that divides the work more evenly. That holds only where
// the model resolved a split; otherwise the fields come back as they went in.
typedef struct
{
    md_t num_threads;
    md_t ic_ways;
    md_t jc_ways;
} dlp_gemm_thread_info_t;

// Provenance of the block sizes, one bit per dimension.
//
// Merging application metadata into the context is lossy on its own: once
// block_params->MR has been copied over the default, the two are the same
// number and nothing downstream can tell them apart. The DE needs to, because
// a value the application measured is a constraint while a default is only a
// starting point. These bits record the distinction at the one instant the
// merge still knows it.
//
// A zero mask means every block size came from the library defaults, which is
// the case for every call that supplies no metadata.
//
// These bits constrain tile selection only. Snapping MC, NC and KC onto the
// chosen tile is unconditional, and it is the validator that decides whether
// the resulting divergence from a stated value is an error.
#define DLP_BLKSZ_SET_MR (1u << 0)
#define DLP_BLKSZ_SET_NR (1u << 1)
#define DLP_BLKSZ_SET_MC (1u << 2)
#define DLP_BLKSZ_SET_NC (1u << 3)
#define DLP_BLKSZ_SET_KC (1u << 4)

typedef struct
{
    md_t m_hint;
    md_t nt_hint;
} dlp_gemm_kernel_hints_t;

typedef struct
{
    dlp_gemm_block_size_t blksz;
    md_t                  blksz_set_mask;
    opaq_fp_t             kern_fun_ptr;
    opaq_fp_t             packa_fun_ptr;
    opaq_fp_t             packb_fun_ptr;
    opaq_fp_t             unpackb_fun_ptr;
    union
    {
        opaq_fp_t packb_mxp_fun_ptr;
        opaq_fp_t packsclb_fun_ptr;
    };
    dlp_gemm_pack_strides_t pack_s;
    dlp_gemm_sup_thres_t    sup_thres;
    dlp_gemm_thread_info_t  thread_info;
    union
    {
        dlp_kernel_hndl_t            dlp_kernel_hndl;
        dlp_gemm_quant_kernel_hndl_t dlp_quant_kernel_hndl;
    };
    dlp_pack_kernel_hndl_t  dlp_pack_kernel_hndl;
    dlp_gemm_kernel_hints_t gemm_kernel_hints;
} dlp_gemm_cntx_t;

static_assert(
    sizeof(dlp_gemm_cntx_t) <= 256,
    "Crossing 256 byte boundary results in inefficient copy of the struct."
    " This can lead to performance degradation for smaller inputs and should"
    " therefore be carefully reviewed.");

// C linkage for function declarations only
DLP_BEGIN_EXTERN_C

void
dlp_init_and_get_kernel_hndl(kernel_datatype_t   k_dtype,
                             char                storage_format,
                             AOCL_DLP_MEMORY_TAG mtag_a,
                             AOCL_DLP_MEMORY_TAG mtag_b,
                             md_t                m,
                             md_t                n,
                             md_t                k,
                             md_t                rs_a,
                             md_t                cs_a,
                             md_t                rs_b,
                             md_t                cs_b,
                             md_t                rs_c,
                             md_t                cs_c,
                             void*               alpha,
                             void*               beta,
                             dlp_gemm_post_op*   metadata,
                             dlp_gemm_cntx_t*    cntx,
                             md_t                c_downscale);

// Selects the pack-B kernel, and with it the packed panel width.
//
// Whether the width is this call's to choose is read out of
// cntx->blksz_set_mask rather than being passed in. DLP_BLKSZ_SET_NR is set
// either by the application or by a kernel init earlier in the same call, and
// this honours it in both cases; where it is clear, the same rule the kernel
// init uses picks the width, and this records the result. So the two inits can
// run in either order, and a Reorder and a later GEMM given the same metadata
// cannot disagree about the panel.
//
// k is the real k, which the model needs and cntx->blksz.KC is not.
void
dlp_init_and_get_packb_kernel_hndl(kernel_datatype_t k_dtype,
                                   md_t              n,
                                   md_t              k,
                                   md_t              rs_src,
                                   md_t              cs_src,
                                   dlp_gemm_cntx_t*  cntx);

// Derives the strides of the packed A and B buffers from the tile in cntx.
//
// Call this once the inits above are done, not between them: MR is settled by
// the kernel init and NR by whichever of the two ran last, and a stride derived
// against a width other than the one the pack kernel writes returns wrong
// numbers rather than failing. A datatype whose tile no knob can move keeps the
// strides its global context was configured with and does not need this.
void
dlp_upd_pack_strides(kernel_datatype_t k_dtype, dlp_gemm_cntx_t* cntx);

// Single entry point for every quant path. k_dtype selects both the quant DE
// frontend and the kernel cache bucket: DLP_KERNEL_S8S8S32O*_SYM_QUANT for
// s8xs8, DLP_KERNEL_S8S4S32O*_SYM_QUANT for s8xs4, DLP_KERNEL_BF16{S,U}4F32O*
// for WOQ bf16×{s4,u4}.
// a_quant_op / b_quant_op are the A- and B-side scale (and optional ZP)
// descriptors for the kernel's operand order. WOQ bf16 paths pass a_quant_op
// as NULL and b_quant_op as the weight scales; int8 sym-quant passes both.
void
dlp_init_and_get_gemm_quant_kernel_hndl(kernel_datatype_t   k_dtype,
                                        char                storage_format,
                                        AOCL_DLP_MEMORY_TAG mtag_a,
                                        AOCL_DLP_MEMORY_TAG mtag_b,
                                        md_t                m,
                                        md_t                n,
                                        md_t                k,
                                        md_t                rs_a,
                                        md_t                cs_a,
                                        md_t                rs_b,
                                        md_t                cs_b,
                                        md_t                rs_c,
                                        md_t                cs_c,
                                        void*               alpha,
                                        void*               beta,
                                        dlp_gemm_post_op*   metadata,
                                        dlp_quant_op_t*     a_quant_op,
                                        dlp_quant_op_t*     b_quant_op,
                                        dlp_gemm_cntx_t*    cntx,
                                        md_t                c_downscale);

void
dlp_execute_gemm_quant_kernel(dlp_gemm_quant_kernel_hndl_t* kernel_hndl,
                              md_t                          m,
                              md_t                          n,
                              md_t                          k,
                              void*                         A,
                              md_t                          rs_a,
                              md_t                          cs_a,
                              md_t                          ps_a,
                              void*                         B,
                              md_t                          rs_b,
                              md_t                          cs_b,
                              md_t                          n_sub_updated,
                              md_t                          jc_cur_loop_rem,
                              void*                         C,
                              md_t                          rs_c,
                              md_t                          cs_c,
                              void*                         alpha,
                              void*                         beta,
                              dlp_gemm_post_op*             post_ops_list,
                              dlp_gemm_post_op_attr*        post_ops_attr,
                              dlp_gemm_pre_op_attr*         pre_ops_attr,
                              dlp_gemm_quant_op_attr*       quant_ops_attr);

// S8-generated INT8 kernels require col_sum and accumulate
// 128 * sum_k B[k, n] into it. F32, BF16, and U8-generated kernels pass NULL
// and do not emit column-sum instructions.
void
dlp_execute_packb_kernel(dlp_pack_info_hndl_t kernel_hndl,
                         void*                src,
                         void*                dst,
                         md_t                 n,
                         md_t                 k,
                         md_t                 rs_src,
                         md_t                 cs_src,
                         md_t*                rs_dst,
                         md_t*                cs_dst,
                         int32_t*             col_sum);

void
dlp_execute_kernel(dlp_kernel_hndl_t*     kernel_hndl,
                   md_t                   m,
                   md_t                   n,
                   md_t                   k,
                   void*                  A,
                   md_t                   rs_a,
                   md_t                   cs_a,
                   md_t                   ps_a,
                   void*                  B,
                   md_t                   rs_b,
                   md_t                   cs_b,
                   md_t                   n_sub_updated,
                   md_t                   jc_cur_loop_rem,
                   void*                  C,
                   md_t                   rs_c,
                   md_t                   cs_c,
                   void*                  alpha,
                   void*                  beta,
                   dlp_gemm_post_op*      post_ops_list,
                   dlp_gemm_post_op_attr* post_ops_attr);

DLP_END_EXTERN_C

#endif // CAPI_KERNEL_FRAME_WRAPPERS_H
