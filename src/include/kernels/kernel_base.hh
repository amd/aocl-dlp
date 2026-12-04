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

#include <array>
#include <cstdint>
#include <vector>

#include "bindings/c_wrappers/capi_kernel_frame_wrappers.h"
#include "classic/dlp_base_types.h"

#include "cpu_utils/cpu_feature_list.hh"
#include "kernel_frame/kernel_frame_base.hh"

namespace dlp::kernels {

enum class kernelError
{
    success = 0,
    error,
    badInputParams,
    badInputkernelOps
};

struct kernelParams
{};

constexpr int maxNumMasks = 7;

struct gemmParams : public kernelParams
{
    void* a;
    void* b;
    void* c;

    md_t m;
    md_t n;
    md_t k;

    md_t rsA;
    md_t csA;
    md_t psA;
    md_t rsB;
    md_t csB;
    md_t psB;
    md_t rsC;
    md_t csC;

    void* alpha;
    void* beta;

    md_t mIter;
    md_t mLeft;
    md_t nIter;
    md_t nLeft;
    md_t kIterBP;
    md_t kIterAP;
    md_t kIterAPLast; // full VNNI chunks in the trailing (partial) quant group
    md_t kLeft;
    // Generalised K-tail decomposition. kLeft holds the full residual K
    // count; kLeftIter and kLeftRem are derived host-side
    // (amdzen_generator.cc) and consumed by the .BCONSIDKLEFTITER /
    // .BCONSIDKLEFTREM JIT path. Both are zero whenever
    // K % (K_UNROLL * vnniGroupSize) == 0, so the two stages fall through
    // and behaviour is bit-identical to the prior single-stage tail.
    md_t     kLeftIter; // Full VNNI groups in K-tail (0..K_UNROLL-1)
    md_t     kLeftRem;  // K-element residual in K-tail (0..vnniGroupSize-1)
    uint16_t maskF32[maxNumMasks];
    uint8_t  maskF32_8[maxNumMasks];
    alignas(64) std::array<int32_t, 8> maskArray;

    // u8s8 masking fields (int32 accumulator based)
    uint16_t maskS32;   // AVX512 ZMM: 16 int32s
    uint16_t kLeftmask; // AVX512 XMM: 64 int8s

    // FP16 masking field (32 fp16 elements per ZMM register)
    uint32_t maskFP16; // AVX512 ZMM: 32 fp16 elements

    // Quantization scaling fields
    void* quantScale; // Per-tensor or per-channel scale factor

    dlp_gemm_post_op*       kernelOpsList;
    dlp_gemm_post_op_attr*  kernelOpsAttr;
    dlp_gemm_quant_op_attr* quantKernelOpsAttr;
    // WOQ / in-kernel nibble widen: scale+ZP tile state. Plain GEMM leaves
    // this zeroed; future in-kernel JIT reads it like classic packsclb.
    dlp_gemm_pre_op_attr* preKernelOpsAttr;

    gemmParams(void*                   A,
               void*                   B,
               void*                   C_acc,
               md_t                    _m,
               md_t                    _n,
               md_t                    _k,
               md_t                    rs_a,
               md_t                    cs_a,
               md_t                    ps_a,
               md_t                    rs_b,
               md_t                    cs_b,
               md_t                    ps_b,
               md_t                    rs_c,
               md_t                    cs_c,
               void*                   alpha_acc,
               void*                   beta_acc,
               dlp_gemm_post_op*       kernelOpsList,
               dlp_gemm_post_op_attr*  kernelOpsAttr,
               dlp_gemm_quant_op_attr* quantKernelOpsAttr = nullptr,
               dlp_gemm_pre_op_attr*   preKernelOpsAttr   = nullptr)
        : a(A)
        , b(B)
        , c(C_acc)
        , m(_m)
        , n(_n)
        , k(_k)
        , rsA(rs_a)
        , csA(cs_a)
        , psA(ps_a)
        , rsB(rs_b)
        , csB(cs_b)
        , psB(ps_b)
        , rsC(rs_c)
        , csC(cs_c)
        , alpha(alpha_acc)
        , beta(beta_acc)
        , mIter(0)
        , mLeft(0)
        , nIter(0)
        , nLeft(0)
        , kIterBP(0)
        , kIterAP(0)
        , kIterAPLast(0)
        , kLeft(0)
        , kLeftIter(0)
        , kLeftRem(0)
        , maskF32{ 0 }
        , maskF32_8{ 0 }
        , maskArray{ 0, 0, 0, 0, 0, 0, 0, 0 }
        , maskS32(0)
        , kLeftmask(0)
        , maskFP16(0)
        , quantScale(nullptr)
        , kernelOpsList(kernelOpsList)
        , kernelOpsAttr(kernelOpsAttr)
        , quantKernelOpsAttr(quantKernelOpsAttr)
        , preKernelOpsAttr(preKernelOpsAttr)
    {
    }

    gemmParams(const gemmParams& other)
        : a(other.a)
        , b(other.b)
        , c(other.c)
        , m(other.m)
        , n(other.n)
        , k(other.k)
        , rsA(other.rsA)
        , csA(other.csA)
        , psA(other.psA)
        , rsB(other.rsB)
        , csB(other.csB)
        , psB(other.psB)
        , rsC(other.rsC)
        , csC(other.csC)
        , alpha(other.alpha)
        , beta(other.beta)
        , mIter(other.mIter)
        , mLeft(other.mLeft)
        , nIter(other.nIter)
        , nLeft(other.nLeft)
        , kIterBP(other.kIterBP)
        , kIterAP(other.kIterAP)
        , kIterAPLast(other.kIterAPLast)
        , kLeft(other.kLeft)
        , kLeftIter(other.kLeftIter)
        , kLeftRem(other.kLeftRem)
        , maskS32(other.maskS32)
        , kLeftmask(other.kLeftmask)
        , maskFP16(other.maskFP16)
        , quantScale(other.quantScale)
        , kernelOpsList(other.kernelOpsList)
        , kernelOpsAttr(other.kernelOpsAttr)
        , quantKernelOpsAttr(other.quantKernelOpsAttr)
        , preKernelOpsAttr(other.preKernelOpsAttr)
    {
        std::copy(std::begin(other.maskF32), std::end(other.maskF32),
                  std::begin(maskF32));
        std::copy(std::begin(other.maskF32_8), std::end(other.maskF32_8),
                  std::begin(maskF32_8));
        std::copy(std::begin(other.maskArray), std::end(other.maskArray),
                  std::begin(maskArray));
    }

    gemmParams(gemmParams&& other)
        : a(other.a)
        , b(other.b)
        , c(other.c)
        , m(other.m)
        , n(other.n)
        , k(other.k)
        , rsA(other.rsA)
        , csA(other.csA)
        , psA(other.psA)
        , rsB(other.rsB)
        , csB(other.csB)
        , psB(other.psB)
        , rsC(other.rsC)
        , csC(other.csC)
        , alpha(other.alpha)
        , beta(other.beta)
        , mIter(other.mIter)
        , mLeft(other.mLeft)
        , nIter(other.nIter)
        , nLeft(other.nLeft)
        , kIterBP(other.kIterBP)
        , kIterAP(other.kIterAP)
        , kIterAPLast(other.kIterAPLast)
        , kLeft(other.kLeft)
        , kLeftIter(other.kLeftIter)
        , kLeftRem(other.kLeftRem)
        , maskF32{ 0 }
        , maskF32_8{ 0 }
        , maskS32(other.maskS32)
        , kLeftmask(other.kLeftmask)
        , maskFP16(other.maskFP16)
        , quantScale(other.quantScale)
        , kernelOpsList(other.kernelOpsList)
        , kernelOpsAttr(other.kernelOpsAttr)
        , quantKernelOpsAttr(other.quantKernelOpsAttr)
        , preKernelOpsAttr(other.preKernelOpsAttr)
    {
        std::copy(std::begin(other.maskF32), std::end(other.maskF32),
                  std::begin(maskF32));
        std::copy(std::begin(other.maskF32_8), std::end(other.maskF32_8),
                  std::begin(maskF32_8));
        maskArray.swap(other.maskArray);
    }

    gemmParams& operator=(const gemmParams& other)
    {
        a           = other.a;
        b           = other.b;
        c           = other.c;
        m           = other.m;
        n           = other.n;
        k           = other.k;
        rsA         = other.rsA;
        csA         = other.csA;
        psA         = other.psA;
        rsB         = other.rsB;
        csB         = other.csB;
        psB         = other.psB;
        rsC         = other.rsC;
        csC         = other.csC;
        alpha       = other.alpha;
        beta        = other.beta;
        mIter       = other.mIter;
        mLeft       = other.mLeft;
        nIter       = other.nIter;
        nLeft       = other.nLeft;
        kIterBP     = other.kIterBP;
        kIterAP     = other.kIterAP;
        kIterAPLast = other.kIterAPLast;
        kLeft       = other.kLeft;
        kLeftIter   = other.kLeftIter;
        kLeftRem    = other.kLeftRem;
        std::copy(std::begin(other.maskF32), std::end(other.maskF32),
                  std::begin(maskF32));
        std::copy(std::begin(other.maskF32_8), std::end(other.maskF32_8),
                  std::begin(maskF32_8));
        std::copy(std::begin(other.maskArray), std::end(other.maskArray),
                  std::begin(maskArray));
        maskS32            = other.maskS32;
        kLeftmask          = other.kLeftmask;
        maskFP16           = other.maskFP16;
        quantScale         = other.quantScale;
        kernelOpsList      = other.kernelOpsList;
        kernelOpsAttr      = other.kernelOpsAttr;
        quantKernelOpsAttr = other.quantKernelOpsAttr;
        preKernelOpsAttr   = other.preKernelOpsAttr;
        return *this;
    }

    gemmParams& operator=(gemmParams&& other)
    {
        *this = other;
        return *this;
    }

    ~gemmParams()
    {
        a                  = nullptr;
        b                  = nullptr;
        c                  = nullptr;
        alpha              = nullptr;
        beta               = nullptr;
        mIter              = 0;
        mLeft              = 0;
        nIter              = 0;
        nLeft              = 0;
        kIterBP            = 0;
        kIterAP            = 0;
        kIterAPLast        = 0;
        kLeft              = 0;
        kLeftIter          = 0;
        kLeftRem           = 0;
        maskS32            = 0;
        kLeftmask          = 0;
        quantScale         = nullptr;
        kernelOpsList      = nullptr;
        kernelOpsAttr      = nullptr;
        quantKernelOpsAttr = nullptr;
    }
};

struct packBParams : public kernelParams
{
    void* src;
    void* dst;
    md_t  n;
    md_t  k;
    md_t  rs_src;
    md_t  cs_src;
    md_t  rs_dst;
    md_t  cs_dst;

    md_t n_full_pieces_limit;
    md_t n_partial;

    // AVX-512 K-fringe mask (opmask bit pattern)
    uint32_t k_fringe_mask;

    // AVX2 K-fringe mask (per-lane sign-bit mask for vmaskmovps)
    alignas(32) std::array<int32_t, 8> kMaskArray;

    // Per-SIMD-block N-fringe masks (lt-NR kernel).
    // Row-major: one mask per block so each load uses a distinct register.
    // Column-major: only slot 0 is used (single tail mask).
    static constexpr int                         MAX_PACK_AVX512_BLOCKS = 7;
    static constexpr int                         MAX_PACK_AVX2_BLOCKS   = 8;
    std::array<uint32_t, MAX_PACK_AVX512_BLOCKS> nFringeMaskPerBlock{};
    alignas(32) std::array<std::array<int32_t, 8>,
                           MAX_PACK_AVX2_BLOCKS> nMaskPerBlock{};

    // S8-generated INT8 pack kernels require this pointer and add
    // 128 * sum_k B[k, n] into col_sum[n]. F32, BF16, and U8-generated
    // kernels leave it null and emit no column-sum instructions.
    int32_t* col_sum;

    packBParams()
        : src(nullptr)
        , dst(nullptr)
        , n(0)
        , k(0)
        , rs_src(0)
        , cs_src(0)
        , rs_dst(0)
        , cs_dst(0)
        , n_full_pieces_limit(0)
        , n_partial(0)
        , k_fringe_mask(0)
        , kMaskArray{ 0, 0, 0, 0, 0, 0, 0, 0 }
        , nFringeMaskPerBlock{}
        , nMaskPerBlock{}
        , col_sum(nullptr)
    {
    }

    packBParams(
        void* _src, void* _dst, md_t _n, md_t _k, md_t _rs_src, md_t _cs_src)
        : src(_src)
        , dst(_dst)
        , n(_n)
        , k(_k)
        , rs_src(_rs_src)
        , cs_src(_cs_src)
        , rs_dst(0)
        , cs_dst(0)
        , n_full_pieces_limit(0)
        , n_partial(0)
        , k_fringe_mask(0)
        , kMaskArray{ 0, 0, 0, 0, 0, 0, 0, 0 }
        , nFringeMaskPerBlock{}
        , nMaskPerBlock{}
        , col_sum(nullptr)
    {
    }

    packBParams(const packBParams& other)
        : src(other.src)
        , dst(other.dst)
        , n(other.n)
        , k(other.k)
        , rs_src(other.rs_src)
        , cs_src(other.cs_src)
        , rs_dst(other.rs_dst)
        , cs_dst(other.cs_dst)
        , n_full_pieces_limit(other.n_full_pieces_limit)
        , n_partial(other.n_partial)
        , k_fringe_mask(other.k_fringe_mask)
        , kMaskArray(other.kMaskArray)
        , nFringeMaskPerBlock(other.nFringeMaskPerBlock)
        , nMaskPerBlock(other.nMaskPerBlock)
        , col_sum(other.col_sum)
    {
    }

    packBParams(packBParams&& other)
        : src(other.src)
        , dst(other.dst)
        , n(other.n)
        , k(other.k)
        , rs_src(other.rs_src)
        , cs_src(other.cs_src)
        , rs_dst(other.rs_dst)
        , cs_dst(other.cs_dst)
        , n_full_pieces_limit(other.n_full_pieces_limit)
        , n_partial(other.n_partial)
        , k_fringe_mask(other.k_fringe_mask)
        , kMaskArray(other.kMaskArray)
        , nFringeMaskPerBlock(other.nFringeMaskPerBlock)
        , nMaskPerBlock(other.nMaskPerBlock)
        , col_sum(other.col_sum)
    {
        other.src     = nullptr;
        other.dst     = nullptr;
        other.col_sum = nullptr;
    }

    packBParams& operator=(const packBParams& other)
    {
        if (this != &other) {
            src                 = other.src;
            dst                 = other.dst;
            n                   = other.n;
            k                   = other.k;
            rs_src              = other.rs_src;
            cs_src              = other.cs_src;
            rs_dst              = other.rs_dst;
            cs_dst              = other.cs_dst;
            n_full_pieces_limit = other.n_full_pieces_limit;
            n_partial           = other.n_partial;
            k_fringe_mask       = other.k_fringe_mask;
            kMaskArray          = other.kMaskArray;
            nFringeMaskPerBlock = other.nFringeMaskPerBlock;
            nMaskPerBlock       = other.nMaskPerBlock;
            col_sum             = other.col_sum;
        }
        return *this;
    }

    packBParams& operator=(packBParams&& other)
    {
        if (this != &other) {
            src                 = other.src;
            dst                 = other.dst;
            n                   = other.n;
            k                   = other.k;
            rs_src              = other.rs_src;
            cs_src              = other.cs_src;
            rs_dst              = other.rs_dst;
            cs_dst              = other.cs_dst;
            n_full_pieces_limit = other.n_full_pieces_limit;
            n_partial           = other.n_partial;
            k_fringe_mask       = other.k_fringe_mask;
            kMaskArray          = other.kMaskArray;
            nFringeMaskPerBlock = other.nFringeMaskPerBlock;
            nMaskPerBlock       = other.nMaskPerBlock;
            col_sum             = other.col_sum;
            other.src           = nullptr;
            other.dst           = nullptr;
            other.col_sum       = nullptr;
        }
        return *this;
    }

    ~packBParams()
    {
        src     = nullptr;
        dst     = nullptr;
        col_sum = nullptr;
    }
};

// Runtime parameters for GEMV N1 kernel
struct gemvN1Params : public kernelParams
{
    void* a;      // Input matrix A
    void* x;      // Input vector x
    void* y;      // Output vector y
    md_t  m;      // Number of rows in A
    md_t  k;      // Number of columns in A
    md_t  rsA;    // Row stride for A
    md_t  csA;    // Column stride for A
    md_t  rsB;    // Row stride for B
    md_t  csB;    // Column stride for B
    md_t  rsC;    // Row stride for C
    md_t  csC;    // Column stride for C
    md_t  k_iter; // Number of full k iterations
    md_t  k_left; // Remaining k elements
    md_t  m_iter; // Number of full m iterations (m/MR)
    md_t  m_left; // Remaining m elements
    void* alpha;  // Scaling factor for A*x
    void* beta;   // Scaling factor for y

    // NOTE : For masks, we would have the k-loop blocksize to be exactly the
    // simd width of the ISA. Thus, we would need only one mask in the
    // k-direction for any ISA. For the m_mask, the idea is similar, except
    // for the fact that the MR value(based on AVX512 simd width) would enforce
    // the usage of two 8-bit masks(due to the usage of YMM registers). Thus,
    // we declare an array of uint8_t for the m_mask_avx2, of size 2.
    std::array<int32_t, 8> mmask_avx2;
    std::array<int32_t, 8> kmask_avx2;
    uint8_t                mmask_avx512_256;
    uint8_t                kmask_avx512_256;
    uint16_t               mmask_avx512;
    uint16_t               kmask_avx512;
    uint32_t               kmask_bf16_avx512;
    uint32_t               kmask_fp16_avx512;
    uint64_t               kmask_i8_avx512;
    dlp_gemm_post_op*      kernelOpsList; // List of post-ops
    dlp_gemm_post_op_attr* kernelOpsAttr; // Attributes for post-ops

    // Group-quantization state, consumed only by the quant GEMV kernels.
    // non-quant callers leave all three zeroed.
    md_t                    num_groups;  // K-groups covered by this call
    md_t                    group_start; // index of the first K-group
    dlp_gemm_quant_op_attr* quantKernelOpsAttr;
    // WOQ / in-kernel nibble widen pre-op state (see gemmParams).
    dlp_gemm_pre_op_attr* preKernelOpsAttr;

    // Constructor
    gemvN1Params(void*                   A,
                 void*                   X,
                 void*                   Y,
                 md_t                    M,
                 md_t                    K,
                 md_t                    rs_a,
                 md_t                    cs_a,
                 md_t                    rs_b,
                 md_t                    cs_b,
                 md_t                    rs_c,
                 md_t                    cs_c,
                 void*                   alpha_acc,
                 void*                   beta_acc,
                 dlp_gemm_post_op*       kernelOps,
                 dlp_gemm_post_op_attr*  kernelOpsAttr,
                 dlp_gemm_quant_op_attr* quantKernelOpsAttr = nullptr,
                 dlp_gemm_pre_op_attr*   preKernelOpsAttr   = nullptr)
        : a(A)
        , x(X)
        , y(Y)
        , m(M)
        , k(K)
        , rsA(rs_a)
        , csA(cs_a)
        , rsB(rs_b)
        , csB(cs_b)
        , rsC(rs_c)
        , csC(cs_c)
        , k_iter(0)
        , k_left(0)
        , m_iter(0)
        , m_left(0)
        , alpha(alpha_acc)
        , beta(beta_acc)
        , mmask_avx2{ 0, 0, 0, 0, 0, 0, 0, 0 }
        , kmask_avx2{ 0, 0, 0, 0, 0, 0, 0, 0 }
        , mmask_avx512_256{ 0 }
        , kmask_avx512_256{ 0 }
        , mmask_avx512{ 0 }
        , kmask_avx512{ 0 }
        , kmask_bf16_avx512{ 0 }
        , kmask_fp16_avx512{ 0 }
        , kmask_i8_avx512{ 0 }
        , kernelOpsList(kernelOps)
        , kernelOpsAttr(kernelOpsAttr)
        , num_groups(0)
        , group_start(0)
        , quantKernelOpsAttr(quantKernelOpsAttr)
        , preKernelOpsAttr(preKernelOpsAttr)
    {
    }

    // Copy constructor
    gemvN1Params(const gemvN1Params& other)
        : a(other.a)
        , x(other.x)
        , y(other.y)
        , m(other.m)
        , k(other.k)
        , rsA(other.rsA)
        , csA(other.csA)
        , rsB(other.rsB)
        , csB(other.csB)
        , rsC(other.rsC)
        , csC(other.csC)
        , k_iter(other.k_iter)
        , k_left(other.k_left)
        , m_iter(other.m_iter)
        , m_left(other.m_left)
        , alpha(other.alpha)
        , beta(other.beta)
        , mmask_avx2(other.mmask_avx2)
        , kmask_avx2(other.kmask_avx2)
        , mmask_avx512_256(other.mmask_avx512_256)
        , kmask_avx512_256(other.kmask_avx512_256)
        , mmask_avx512(other.mmask_avx512)
        , kmask_avx512(other.kmask_avx512)
        , kmask_bf16_avx512(other.kmask_bf16_avx512)
        , kmask_fp16_avx512(other.kmask_fp16_avx512)
        , kmask_i8_avx512(other.kmask_i8_avx512)
        , kernelOpsList(other.kernelOpsList)
        , kernelOpsAttr(other.kernelOpsAttr)
        , num_groups(other.num_groups)
        , group_start(other.group_start)
        , quantKernelOpsAttr(other.quantKernelOpsAttr)
        , preKernelOpsAttr(other.preKernelOpsAttr)
    {
    }

    // Move constructor
    gemvN1Params(gemvN1Params&& other)
        : a(other.a)
        , x(other.x)
        , y(other.y)
        , m(other.m)
        , k(other.k)
        , rsA(other.rsA)
        , csA(other.csA)
        , rsB(other.rsB)
        , csB(other.csB)
        , rsC(other.rsC)
        , csC(other.csC)
        , k_iter(other.k_iter)
        , k_left(other.k_left)
        , m_iter(other.m_iter)
        , m_left(other.m_left)
        , alpha(other.alpha)
        , beta(other.beta)
        , mmask_avx2(other.mmask_avx2)
        , kmask_avx2(other.kmask_avx2)
        , mmask_avx512_256(other.mmask_avx512_256)
        , kmask_avx512_256(other.kmask_avx512_256)
        , mmask_avx512(other.mmask_avx512)
        , kmask_avx512(other.kmask_avx512)
        , kmask_bf16_avx512(other.kmask_bf16_avx512)
        , kmask_fp16_avx512(other.kmask_fp16_avx512)
        , kmask_i8_avx512(other.kmask_i8_avx512)
        , kernelOpsList(other.kernelOpsList)
        , kernelOpsAttr(other.kernelOpsAttr)
        , num_groups(other.num_groups)
        , group_start(other.group_start)
        , quantKernelOpsAttr(other.quantKernelOpsAttr)
        , preKernelOpsAttr(other.preKernelOpsAttr)
    {
    }

    // Copy assignment operator
    gemvN1Params& operator=(const gemvN1Params& other)
    {
        a                  = other.a;
        x                  = other.x;
        y                  = other.y;
        m                  = other.m;
        k                  = other.k;
        rsA                = other.rsA;
        csA                = other.csA;
        rsB                = other.rsB;
        csB                = other.csB;
        rsC                = other.rsC;
        csC                = other.csC;
        k_iter             = other.k_iter;
        k_left             = other.k_left;
        m_iter             = other.m_iter;
        m_left             = other.m_left;
        alpha              = other.alpha;
        beta               = other.beta;
        mmask_avx2         = other.mmask_avx2;
        kmask_avx2         = other.kmask_avx2;
        mmask_avx512_256   = other.mmask_avx512_256;
        kmask_avx512_256   = other.kmask_avx512_256;
        mmask_avx512       = other.mmask_avx512;
        kmask_avx512       = other.kmask_avx512;
        kmask_bf16_avx512  = other.kmask_bf16_avx512;
        kmask_fp16_avx512  = other.kmask_fp16_avx512;
        kmask_i8_avx512    = other.kmask_i8_avx512;
        kernelOpsList      = other.kernelOpsList;
        kernelOpsAttr      = other.kernelOpsAttr;
        num_groups         = other.num_groups;
        group_start        = other.group_start;
        quantKernelOpsAttr = other.quantKernelOpsAttr;
        preKernelOpsAttr   = other.preKernelOpsAttr;
        return *this;
    }

    // Move assignment operator
    gemvN1Params& operator=(gemvN1Params&& other)
    {
        *this = other;
        return *this;
    }

    // Destructor
    ~gemvN1Params()
    {
        a                  = nullptr;
        x                  = nullptr;
        y                  = nullptr;
        alpha              = nullptr;
        beta               = nullptr;
        k_iter             = 0;
        k_left             = 0;
        m_iter             = 0;
        m_left             = 0;
        mmask_avx2         = { 0, 0, 0, 0, 0, 0, 0, 0 };
        kmask_avx2         = { 0, 0, 0, 0, 0, 0, 0, 0 };
        mmask_avx512_256   = { 0 };
        kmask_avx512_256   = { 0 };
        mmask_avx512       = { 0 };
        kmask_avx512       = { 0 };
        kmask_bf16_avx512  = { 0 };
        kmask_fp16_avx512  = { 0 };
        kmask_i8_avx512    = { 0 };
        kernelOpsList      = nullptr;
        num_groups         = 0;
        group_start        = 0;
        kernelOpsAttr      = nullptr;
        quantKernelOpsAttr = nullptr;
    }
};

// Runtime parameters for GEMV M=1 kernel
struct gemvM1Params : public kernelParams
{
    void* x;   // Input vector x
    void* b;   // Input matrix B
    void* y;   // Output scalar y (stored as single element)
    md_t  n;   // Number of columns in A (length of vector x)
    md_t  k;   // Number of elements to process (same as n for GEMV)
    md_t  rsX; // Row stride for x (should be 1 for unit stride)
    md_t  csX; // Column stride for x (element spacing, typically 1)
    md_t  rsB; // Row stride for B (should be 1 for row-major single row)
    md_t  csB; // Column stride for B (element spacing within the row)
    md_t  psB; // Panel stride for B
    md_t  rsY; // Row stride for y (should be 1 for scalar output)
    md_t  csY; // Column stride for y (should be 1 for scalar output)
    md_t  n_sub_updated;   // Number of updated n elements
    md_t  jc_cur_loop_rem; // Remaining jc elements in the current loop
    md_t  n_iter;          // Number of full n iterations (n/NR)
    md_t  n_left;          // Remaining n elements
    md_t n_left_16; // Remaining n elements in main (multiple of 16->(16,32,48))
    md_t n_left_lt16;     // Remaining n elements in fringe (less than 16)
    md_t k_iter;          // Number of full k iterations for vectorization
    md_t k_left;          // Remaining k elements
    md_t k_iter_sub_iter; // Number of full k iterations for sub-iteration
    md_t k_iter_sub_left; // Remaining k elements for sub-iteration
    md_t k_left_sub_iter; // Remaining k elements for sub-iteration
    md_t k_left_sub_left; // Remaining k elements for sub-iteration
    md_t is_k_odd;        // Flag to indicate if k is odd
    void* alpha;          // Scaling factor for A*x
    void* beta;           // Scaling factor for y

    // NOTE : The masks here are defined specific to NR being 64
    // TODO : Generalize the support for other NR values, similar to how
    //        it is done for GEMV(n=1).
    uint16_t nmask_avx512;
    uint32_t nmask_fp16_avx512;
    uint8_t  nmask_i8_avx512;
    uint8_t  nmask_avx512_256;
    uint16_t kLeftmask;
    uint16_t k1Mask_i8_avx512, k2Mask_i8_avx512, k3Mask_i8_avx512,
        k4Mask_i8_avx512; // Masks for handling b_sum_col_vec in s8 kernels

    std::array<int32_t, 8> nmask_avx2;

    dlp_gemm_post_op*      kernelOpsList; // List of post-ops
    dlp_gemm_post_op_attr* kernelOpsAttr; // Attributes for post-ops

    // Group-quantization state, consumed only by the quant GEMV kernels.
    // non-quant callers leave all of these zeroed.
    md_t num_groups;        // total K-groups covered by this call
    md_t group_start;       // index of the first K-group
    md_t groups_per_panel;  // K-groups in a full KC panel
    md_t groups_last_panel; // K-groups in the trailing partial KC panel
    dlp_gemm_quant_op_attr* quantKernelOpsAttr;
    // WOQ / in-kernel nibble widen pre-op state (see gemmParams).
    dlp_gemm_pre_op_attr* preKernelOpsAttr;

    // Constructor
    gemvM1Params(void*                   X,
                 void*                   B,
                 void*                   Y,
                 md_t                    N,
                 md_t                    K,
                 md_t                    rs_x,
                 md_t                    cs_x,
                 md_t                    rs_b,
                 md_t                    cs_b,
                 md_t                    rs_y,
                 md_t                    cs_y,
                 md_t                    n_sub_updated,
                 md_t                    jc_cur_loop_rem,
                 void*                   alpha_acc,
                 void*                   beta_acc,
                 dlp_gemm_post_op*       kernelOps,
                 dlp_gemm_post_op_attr*  kernelOpsAttr,
                 dlp_gemm_quant_op_attr* quantKernelOpsAttr = nullptr,
                 dlp_gemm_pre_op_attr*   preKernelOpsAttr   = nullptr)
        : x(X)
        , b(B)
        , y(Y)
        , n(N)
        , k(K)
        , rsX(rs_x)
        , csX(cs_x)
        , rsB(rs_b)
        , csB(cs_b)
        , psB(0)
        , rsY(rs_y)
        , csY(cs_y)
        , n_sub_updated(n_sub_updated)
        , jc_cur_loop_rem(jc_cur_loop_rem)
        , n_iter(0)
        , n_left(0)
        , n_left_16(0)
        , n_left_lt16(0)
        , k_iter(0)
        , k_left(0)
        , k_iter_sub_iter(0)
        , k_iter_sub_left(0)
        , k_left_sub_iter(0)
        , k_left_sub_left(0)
        , is_k_odd(0)
        , alpha(alpha_acc)
        , beta(beta_acc)
        , nmask_avx512(0)
        , nmask_fp16_avx512(0)
        , nmask_i8_avx512(0)
        , nmask_avx512_256(0)
        , kLeftmask(0)
        , nmask_avx2{ 0, 0, 0, 0, 0, 0, 0, 0 }
        , kernelOpsList(kernelOps)
        , kernelOpsAttr(kernelOpsAttr)
        , num_groups(0)
        , group_start(0)
        , groups_per_panel(0)
        , groups_last_panel(0)
        , quantKernelOpsAttr(quantKernelOpsAttr)
        , preKernelOpsAttr(preKernelOpsAttr)
    {
    }

    // Copy constructor
    gemvM1Params(const gemvM1Params& other)
        : x(other.x)
        , b(other.b)
        , y(other.y)
        , n(other.n)
        , k(other.k)
        , rsX(other.rsX)
        , csX(other.csX)
        , rsB(other.rsB)
        , csB(other.csB)
        , psB(other.psB)
        , rsY(other.rsY)
        , csY(other.csY)
        , n_sub_updated(other.n_sub_updated)
        , jc_cur_loop_rem(other.jc_cur_loop_rem)
        , n_iter(other.n_iter)
        , n_left(other.n_left)
        , n_left_16(other.n_left_16)
        , n_left_lt16(other.n_left_lt16)
        , k_iter(other.k_iter)
        , k_left(other.k_left)
        , k_iter_sub_iter(other.k_iter_sub_iter)
        , k_iter_sub_left(other.k_iter_sub_left)
        , k_left_sub_iter(other.k_left_sub_iter)
        , k_left_sub_left(other.k_left_sub_left)
        , is_k_odd(other.is_k_odd)
        , alpha(other.alpha)
        , beta(other.beta)
        , nmask_avx512(other.nmask_avx512)
        , nmask_fp16_avx512(other.nmask_fp16_avx512)
        , nmask_i8_avx512(other.nmask_i8_avx512)
        , nmask_avx512_256(other.nmask_avx512_256)
        , kLeftmask(other.kLeftmask)
        , nmask_avx2(other.nmask_avx2)
        , kernelOpsList(other.kernelOpsList)
        , kernelOpsAttr(other.kernelOpsAttr)
        , num_groups(other.num_groups)
        , group_start(other.group_start)
        , groups_per_panel(other.groups_per_panel)
        , groups_last_panel(other.groups_last_panel)
        , quantKernelOpsAttr(other.quantKernelOpsAttr)
        , preKernelOpsAttr(other.preKernelOpsAttr)
    {
    }

    // Move constructor
    gemvM1Params(gemvM1Params&& other)
        : x(other.x)
        , b(other.b)
        , y(other.y)
        , n(other.n)
        , k(other.k)
        , rsX(other.rsX)
        , csX(other.csX)
        , rsB(other.rsB)
        , csB(other.csB)
        , psB(other.psB)
        , rsY(other.rsY)
        , csY(other.csY)
        , n_sub_updated(other.n_sub_updated)
        , jc_cur_loop_rem(other.jc_cur_loop_rem)
        , n_iter(other.n_iter)
        , n_left(other.n_left)
        , n_left_16(other.n_left_16)
        , n_left_lt16(other.n_left_lt16)
        , k_iter(other.k_iter)
        , k_left(other.k_left)
        , k_iter_sub_iter(other.k_iter_sub_iter)
        , k_iter_sub_left(other.k_iter_sub_left)
        , k_left_sub_iter(other.k_left_sub_iter)
        , k_left_sub_left(other.k_left_sub_left)
        , is_k_odd(other.is_k_odd)
        , alpha(other.alpha)
        , beta(other.beta)
        , nmask_avx512(other.nmask_avx512)
        , nmask_fp16_avx512(other.nmask_fp16_avx512)
        , nmask_i8_avx512(other.nmask_i8_avx512)
        , nmask_avx512_256(other.nmask_avx512_256)
        , kLeftmask(other.kLeftmask)
        , nmask_avx2(other.nmask_avx2)
        , kernelOpsList(other.kernelOpsList)
        , kernelOpsAttr(other.kernelOpsAttr)
        , num_groups(other.num_groups)
        , group_start(other.group_start)
        , groups_per_panel(other.groups_per_panel)
        , groups_last_panel(other.groups_last_panel)
        , quantKernelOpsAttr(other.quantKernelOpsAttr)
        , preKernelOpsAttr(other.preKernelOpsAttr)
    {
    }

    // Copy assignment operator
    gemvM1Params& operator=(const gemvM1Params& other)
    {
        x                  = other.x;
        b                  = other.b;
        y                  = other.y;
        n                  = other.n;
        k                  = other.k;
        rsX                = other.rsX;
        csX                = other.csX;
        rsB                = other.rsB;
        csB                = other.csB;
        psB                = other.psB;
        rsY                = other.rsY;
        csY                = other.csY;
        n_sub_updated      = other.n_sub_updated;
        jc_cur_loop_rem    = other.jc_cur_loop_rem;
        n_iter             = other.n_iter;
        n_left             = other.n_left;
        n_left_16          = other.n_left_16;
        n_left_lt16        = other.n_left_lt16;
        k_iter             = other.k_iter;
        k_left             = other.k_left;
        k_iter_sub_iter    = other.k_iter_sub_iter;
        k_iter_sub_left    = other.k_iter_sub_left;
        k_left_sub_iter    = other.k_left_sub_iter;
        k_left_sub_left    = other.k_left_sub_left;
        is_k_odd           = other.is_k_odd;
        alpha              = other.alpha;
        beta               = other.beta;
        nmask_avx512       = other.nmask_avx512;
        nmask_fp16_avx512  = other.nmask_fp16_avx512;
        nmask_i8_avx512    = other.nmask_i8_avx512;
        nmask_avx512_256   = other.nmask_avx512_256;
        kLeftmask          = other.kLeftmask;
        nmask_avx2         = other.nmask_avx2;
        kernelOpsList      = other.kernelOpsList;
        kernelOpsAttr      = other.kernelOpsAttr;
        num_groups         = other.num_groups;
        group_start        = other.group_start;
        groups_per_panel   = other.groups_per_panel;
        groups_last_panel  = other.groups_last_panel;
        quantKernelOpsAttr = other.quantKernelOpsAttr;
        preKernelOpsAttr   = other.preKernelOpsAttr;
        return *this;
    }

    // Move assignment operator
    gemvM1Params& operator=(gemvM1Params&& other)
    {
        *this = other;
        return *this;
    }

    // Destructor
    ~gemvM1Params()
    {
        x                  = nullptr;
        b                  = nullptr;
        y                  = nullptr;
        alpha              = nullptr;
        beta               = nullptr;
        n_iter             = 0;
        n_left             = 0;
        n_left_16          = 0;
        n_left_lt16        = 0;
        k_iter             = 0;
        k_left             = 0;
        k_iter_sub_iter    = 0;
        k_iter_sub_left    = 0;
        k_left_sub_iter    = 0;
        k_left_sub_left    = 0;
        is_k_odd           = 0;
        nmask_avx512       = 0;
        nmask_fp16_avx512  = 0;
        nmask_i8_avx512    = 0;
        nmask_avx512_256   = 0;
        kLeftmask          = 0;
        nmask_avx2         = { 0, 0, 0, 0, 0, 0, 0, 0 };
        kernelOpsList      = nullptr;
        kernelOpsAttr      = nullptr;
        num_groups         = 0;
        group_start        = 0;
        groups_per_panel   = 0;
        groups_last_panel  = 0;
        quantKernelOpsAttr = nullptr;
    }
};

class kernelBase
{
  public:
    virtual ~kernelBase() {}

    virtual std::vector<cpu_utils::isaFeature>& getIsaFeaturesForKernel() = 0;
    virtual kernel_frame::kernelInfo*           getKernelInfo()           = 0;
    virtual kernel_frame::packKernelInfo*       getPackKernelInfo()
    {
        return nullptr;
    }
    virtual kernel_frame::quantKernelInfo* getGemmQuantKernelInfo()
    {
        return nullptr;
    }
    virtual std::vector<kernel_frame::kernelDatatype>& getKernelDatatypes() = 0;
    virtual kernels::kernelError operator()(kernels::kernelParams* kP)      = 0;

    // This is to handle empty kernel cases that will be generated if jit
    // kernel cannot be generated for a kernelInfo.
    bool isValid = true;
};

} // namespace dlp::kernels
