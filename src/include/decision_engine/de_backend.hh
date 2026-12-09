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

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>

#include "alias_detection_utils.hh"
#include "bindings/c_wrappers/capi_kernel_frame_wrappers.h"
#include "classic/dlp_macros.h"
#include "de_backend_utils.hh"
#include "de_input.hh"
#include "de_shape_model.hh"
#include "kernel_frame/kernel_frame_base.hh"
#include "optimizer/de_optimizer.hh"
#include "utils/float16_types.hh"

extern "C"
{
    bool dlp_gemm_post_op_list_has_jit_only_op(
        const dlp_gemm_post_op* post_op_list);
}

namespace dlp::de {

static const kernel_frame::kernelInfo INVALID_KERNEL_INFO{
    0,
    0,
    0,
    0,
    0,
    0,
    kernel_frame::scalingType::generic,
    kernel_frame::scalingType::generic,
    AOCL_DLP_MEMORY_TAG::UNPACKED,
    AOCL_DLP_MEMORY_TAG::UNPACKED,
    false,
    false,
    nullptr,
    0,
    false,
    kernel_frame::kernelInstrPreference::none,
    0,
    false
};

static const kernel_frame::quantKernelInfo INVALID_GEMM_QUANT_KERNEL_INFO{};

class iDEBackend : public optimizer::gemmOptimizer
{
  public:
    ~iDEBackend() override = default;

    virtual std::optional<dlp::kernel_frame::kernelInfo> getKernelInfoForInput(
        iDEInput* in) = 0;

    virtual dlp::kernel_frame::kernelInfo getGemmKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        md_t                              rs_a,
        md_t                              cs_a,
        md_t                              rs_b,
        md_t                              cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        dlp_gemm_thread_info_t*           thread_info,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask,
        bool                              rerouted_from_other_backend) = 0;

    virtual dlp::kernel_frame::kernelInfo getGemvKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        md_t                              rs_a,
        md_t                              cs_a,
        md_t                              rs_b,
        md_t                              cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask,
        bool                              rerouted_from_other_backend) = 0;

    // Pack-B kernel selection, and with it the packed panel width.
    //
    // This is where the width is decided on the Reorder path, so it consults
    // the same rule the GEMM path does over the same model input. It takes the
    // fields and builds that input itself, for the reason the GEMM path does:
    // the two ends agree on a width only by running one search over one object,
    // and an object assembled at the call site is an object that can drift from
    // the one the other end assembled.
    //
    // Inside a GEMM the kernel init has already marked the tile in
    // blksz_set_mask, which makes the model ineligible here and leaves nr_hint
    // standing.
    virtual dlp::kernel_frame::packKernelInfo getGemmPackBInfoForInputFastPath(
        [[maybe_unused]] md_t                           nc,
        [[maybe_unused]] md_t                           cs_src,
        [[maybe_unused]] md_t                           n,
        [[maybe_unused]] md_t                           k,
        [[maybe_unused]] md_t                           mr_hint,
        [[maybe_unused]] md_t                           nr_hint,
        [[maybe_unused]] md_t                           blksz_set_mask,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints)
    {
        return kernel_frame::INVALID_PACK_KERNEL_INFO;
    }
};

class iQuantDEBackend : public optimizer::gemmOptimizer
{
  public:
    virtual ~iQuantDEBackend() = default;

    virtual dlp::kernel_frame::quantKernelInfo
    getGemmQuantKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        md_t                              rs_a,
        md_t                              cs_a,
        md_t                              rs_b,
        md_t                              cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        dlp_quant_op_t*                   a_quant_op,
        dlp_quant_op_t*                   b_quant_op,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              mc_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        dlp_gemm_thread_info_t*           thread_info,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask) = 0;

    virtual dlp::kernel_frame::quantKernelInfo
    getGemvQuantKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        md_t                              rs_a,
        md_t                              cs_a,
        md_t                              rs_b,
        md_t                              cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        dlp_quant_op_t*                   a_quant_op,
        dlp_quant_op_t*                   b_quant_op,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              mc_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        dlp_gemm_thread_info_t*           thread_info,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask) = 0;
};

class gemmF32DEBackend final : public iDEBackend
{
    bool                                isAvx512;
    bool                                isAvx2;
    int32_t                             numRegisters;
    int32_t                             numVectorMaskRegisters;
    kernel_frame::kernelInstrPreference eKernelInstPref;
    bool                                canGenerateKernelInfo;
    bool                                canGeneratePackBKernelInfo;

  public:
    gemmF32DEBackend();
    ~gemmF32DEBackend()                                  = default;
    gemmF32DEBackend(const gemmF32DEBackend&)            = delete;
    gemmF32DEBackend(gemmF32DEBackend&&)                 = delete;
    gemmF32DEBackend& operator=(const gemmF32DEBackend&) = delete;
    gemmF32DEBackend& operator=(gemmF32DEBackend&&)      = delete;

    std::optional<dlp::kernel_frame::kernelInfo> getKernelInfoForInput(
        iDEInput* in) override;

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemvKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        md_t                                            m,
        md_t                                            n,
        md_t                                            k,
        md_t                                            rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t                           blksz_set_mask,
        bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        // BF16 operations don't support AVX512_YMM (256-bit) kernel variants.
        // When BF16 backend reroutes to F32 backend on AVX512 machines and
        // AOCL_DLP_ENABLE_INSTRUCTIONS is set to avx512_ymm, we must override
        // the preference to avx512_zmm_favour since AVX512_YMM kernels are
        // not available for the rerouted BF16->F32 operations.
        if (rerouted_from_other_backend
            && eKernelInstPref
                   == kernel_frame::kernelInstrPreference::avx512_ymm_favour) {
            eKernelInstPref =
                kernel_frame::kernelInstrPreference::avx512_zmm_favour;
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<float>(alpha, beta, k, kc_hint);

        md_t mr              = mr_hint;
        md_t nr              = nr_hint;
        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = 0; // Setting this to 0, until we use it.
        bool anyKOpsOrder    = false;

        // Set the kernel instruction preference based on the CPU features.
        // NOTE : This could be overridden by the user in future
        //        Ex : Wanting to run AVX2 kernels on Zen4, based on
        //             AOCL_DLP_ENABLE_INSTRUCTIONS
        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        // In case the environment variable was not set at all, resort to
        // setting it based on the native hardware support.
        if (kInstPref == kernel_frame::kernelInstrPreference::none) {
            if (isAvx512) {
                kInstPref =
                    kernel_frame::kernelInstrPreference::avx512_zmm_favour;
            } else if (isAvx2) {
                kInstPref =
                    kernel_frame::kernelInstrPreference::avx2_ymm_favour;
            } else {
                // This is an invalid case, disable jit kernel generation.
                return INVALID_KERNEL_INFO;
            }
        }

        if (n == 1) {
            if (isAvx2) {
                mr       = (kInstPref
                      == kernel_frame::kernelInstrPreference::avx2_ymm_favour)
                               ? 8
                               : 16;
                nr       = 1;
                k_unroll = 1; // k-unroll is 1 for GEMV N1
            } else if (isAvx512) {
                mr       = 16;
                nr       = 1;
                k_unroll = 1; // k-unroll is 1 for GEMV N1
            } else {
                return INVALID_KERNEL_INFO;
            }
        } else if (m == 1) {
            // The booleans isAvx2 and isAvx512 represent the configured
            // hardware Thus, on an AVX512 machine, if the env var is set to
            // avx2, isAvx2 would be set to true by the constructor.
            if (isAvx2) {
                mr = 1;
                // This setting is a follow-up of the hack we have defined in
                // the DE constructor. With this, we force the AVX512_256 path
                // even when the env var is set to AVX2.
                nr       = (kInstPref
                      == kernel_frame::kernelInstrPreference::avx2_ymm_favour)
                               ? 16
                               : 64;
                k_unroll = 2;
                kc       = 512; // This is hardcoded from ZEN3 context.
            } else if (isAvx512) {
                mr = 1;
                nr = 64;
                k_unroll =
                    (kInstPref
                     == kernel_frame::kernelInstrPreference::avx512_ymm_favour)
                        ? 2
                        : 4;
            } else {
                return INVALID_KERNEL_INFO;
            }
        } else {
            return INVALID_KERNEL_INFO;
        }

        // L1-cache aliasing mitigation for GEMV N=1 (MR=16 on Zen4/5).
        // When rsA (in bytes) is within +-ALIAS_GUARD_BYTES (16 B) of a
        // multiple of the L1D way size (4096 B), the kernel's MR rows
        // map to the same L1 set on each k-iteration and trigger
        // conflict misses. The GEMV N=1 generator consumes this flag
        // at codegen time and emits a two-pass MR/2 k-loop body (no
        // runtime check).
        //
        // Only applies to unpacked A: a packed/reordered A is laid out
        // in a packed panel format whose row stride no longer matches
        // the user-visible `rs_a`, so the predicate would spuriously
        // fire on `rs_a == 1` (1*sizeof(float) = 4 B < 16 B guard) and
        // force the slow two-pass kernel even though packed-A is not
        // alias-vulnerable.
        const bool aliasMrSplit =
            (n == 1 && mtag_a == AOCL_DLP_MEMORY_TAG::UNPACKED)
                ? alias_detection::shouldUseMrSplit(rs_a, sizeof(float), mr)
                : false;

        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata,
            /*skinnyN=*/false, aliasMrSplit);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemmKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        md_t                                            m,
        md_t                                            n,
        md_t                                            k,
        md_t                                            rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        md_t                                            cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        [[maybe_unused]] dlp_gemm_thread_info_t*        thread_info,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        md_t                                            blksz_set_mask,
        bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        if ((mr_hint <= 1) || (nr_hint <= 1)) {
            // Invalid MR/NR hints for GEMM, these hints should only be used
            // in GEMV path. The generators are hard set to only generate
            // GEMV kernels for MR/NR <= 1.
            return INVALID_KERNEL_INFO;
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<float>(alpha, beta, k, kc_hint);

        md_t mr       = mr_hint;
        md_t nr       = nr_hint;
        md_t k_unroll = 1;
        // if k == 1, send hint to generate a single kernel with IR loop outside
        // and JR loop inside within the microkernel.
        md_t kc = kc_hint;
        if ((k == 1) && (!rerouted_from_other_backend)) {
            kc = 1;
        }

        // BF16 operations don't support AVX512_YMM (256-bit) kernel variants.
        // When BF16 backend reroutes to F32 backend on AVX512 machines and
        // AOCL_DLP_ENABLE_INSTRUCTIONS is set to avx512_ymm, we must override
        // the preference to avx512_zmm_favour since AVX512_YMM kernels are
        // not available for the rerouted BF16->F32 operations.
        if (rerouted_from_other_backend
            && eKernelInstPref
                   == kernel_frame::kernelInstrPreference::avx512_ymm_favour) {
            eKernelInstPref =
                kernel_frame::kernelInstrPreference::avx512_zmm_favour;
        }

        md_t prefetch_c_dist = 0; // Setting this to 0, until we use it.
        bool anyKOpsOrder    = false;

        // Set the kernel instruction preference based on the CPU features.
        // NOTE : This could be overridden by the user in future
        //        Ex : Wanting to run AVX2 kernels on Zen4, based on
        //             AOCL_DLP_ENABLE_INSTRUCTIONS
        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        // In case the environment variable was not set at all, resort to
        // setting it based on the native hardware support.
        if (kInstPref == kernel_frame::kernelInstrPreference::none) {
            if (isAvx512) {
                kInstPref =
                    kernel_frame::kernelInstrPreference::avx512_zmm_favour;
            } else if (isAvx2) {
                kInstPref =
                    kernel_frame::kernelInstrPreference::avx2_ymm_favour;
            } else {
                // This is an invalid case, disable jit kernel generation.
                return INVALID_KERNEL_INFO;
            }
        }

        bool allLtFringeKernels = false;
        // For now masked lt fringes can only be enabled on avx512 machines
        // with zmm preferred instructions. Additionally to begin with,
        //  only enabling masked lt fringes when no post-ops are involved
        // for row-major C matrix.
        if (isAvx512
            && (kInstPref
                == kernel_frame::kernelInstrPreference::avx512_zmm_favour)) {
            md_t availableMasks = numVectorMaskRegisters;
            md_t requiredMasks  = nr / 16;
            // If masks required are more than available masks, we can't
            // generate all lt fringes. Also limit the mask usage to 4.
            if ((requiredMasks <= availableMasks) && (requiredMasks < 5)) {
                allLtFringeKernels = true;
            }
        }

        bool invokeRD = false;

        // The pack-conversion function from f32 to bf16 only supports
        // packing of matrices to row-major format. Hence Rd kernels can't
        // be used when bf16 API is rerouted to FP32.
        // using rerouted_from_other_backend to check if the DE is rerouted from
        // other backend.
        //
        // RD kernel threshold: RD avoids B packing (cost ~ n*k*sizeof(float)).
        // RD is beneficial when:
        // - k-dominated: k >= m*8 ensures packing cost outweighs compute
        // benefit
        // - Narrow B (n<=8) with sufficient k: B matrix width is small
        // - Tight fringe n: n % 16 in [1-8] causes RV vectorization
        // inefficiency
        //   (just above 16-boundary), bounded by n<=72 and k>=64
        // - Very small m (<=6): RD wins broadly for n<=72
        if (!(rerouted_from_other_backend)
            && ((k >= m * 8) || (n <= 8 && k >= 32)
                || (n % 16 != 0 && n % 16 <= 8 && n <= 72 && k >= 64
                    && (n <= 48 || m <= 32))
                || (m <= 6 && n <= 72))
            && (cs_b != 1) && (mtag_b == PACK) && (mtag_a == UNPACKED)) {
            invokeRD = true;
            k_unroll = 4;
        }

        // Increasing MR helps when n<=16 (mirrors the BF16 fix below).
        //
        // The default DE returns mr=6, nr=64. For shapes with n<=16 the
        // dispatcher only ever reaches the NR=16 family of kernels (the
        // lt16-mask kernel for n<16 and the NR=16 full kernel for n==16),
        // so most of the 32 ZMMs sit idle as C accumulators. Bumping mr
        // lets each cached B line be consumed by more rows of A.
        //
        // nr stays at nr_hint (=64) so the existing row-major NR=64
        // packed-B layout and the framework's N-direction blocking are
        // reused unchanged. The JIT generator below will see the bumped
        // MR and skip the wider NR variants whose register budget would
        // overflow at MR=16 (NR>=32 needs cReg>=32); those slots are
        // never reached at runtime for n<=16 anyway.
        //
        // Override only when:
        //  - n <= 16              (skinny-N: only NR=16 family reached)
        //  - !invokeRD            (RD path has its own internal MR)
        //  - kInstPref is ZMM     (32-ZMM budget is what the math relies on;
        //                          AVX2 path has 16 regs, MR=16 won't fit)
        //  - kc != 1              (the k=1 fused path is sized differently)
        //
        // For M < 16 we cap mr at m so the kernel uses an MR-partial
        // kernel sized exactly to the input row count. The skinnyN flag
        // tells the JIT which NR slots to emit; the MR bump is skipped when
        // the caller pinned MR through metadata.
        shape_model::gemmShapeModelInput mrPinCheck{};
        mrPinCheck.frozen = blksz_set_mask;
        const bool mrFixedByCaller =
            gemmShapeModelUtils::isMRFixedByCaller(mrPinCheck);

        const bool skinnyN =
            !invokeRD && n <= 16 && m > 0 && kc != 1
            && kInstPref
                   == kernel_frame::kernelInstrPreference::avx512_zmm_favour;
        if (skinnyN && !mrFixedByCaller) {
            mr = (m < 16) ? m : 16;
        }

        // L1-cache aliasing mitigation for the skinny-N GEMM bump.
        // When skinnyN raises MR to 16 (or to m, if m>=8) and the user
        // calls with an unpacked A whose row stride in bytes lands
        // within +-ALIAS_GUARD_BYTES (16 B) of a multiple of the L1D
        // way size (4096 B), every k-iteration suffers L1 conflict
        // misses, costing ~40% throughput. Cap MR at the alias-safe
        // associativity bound (8) so each k-iter's MR rows fit within
        // L1D associativity on every Zen variant. Skipped entirely
        // when A is packed (rsA = 1, no aliasing), and when MR was
        // pinned by the caller.
        if (skinnyN && !mrFixedByCaller
            && mtag_a == AOCL_DLP_MEMORY_TAG::UNPACKED
            && alias_detection::shouldUseMrSplit(rs_a, sizeof(float), mr)) {
            mr = std::min<md_t>(mr, alias_detection::getAliasSafeMrCap());
        }

        const bool jitSkinnyN = skinnyN && !mrFixedByCaller;

        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, allLtFringeKernels, invokeRD,
            anyKOpsOrder, kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata,
            jitSkinnyN);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::packKernelInfo getGemmPackBInfoForInputFastPath(
        [[maybe_unused]] md_t                           nc,
        md_t                                            cs_src,
        [[maybe_unused]] md_t                           n,
        [[maybe_unused]] md_t                           k,
        [[maybe_unused]] md_t                           mr_hint,
        md_t                                            nr_hint,
        [[maybe_unused]] md_t                           blksz_set_mask,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints)
        override final // Should we pass a pointer, so that it can be NULL for
                       // non-supported DEs?
    {
        if (!canGeneratePackBKernelInfo) {
            return kernel_frame::INVALID_PACK_KERNEL_INFO;
        }

        if (!isAvx512 && !isAvx2) {
            return kernel_frame::INVALID_PACK_KERNEL_INFO;
        }

        bool colMajor = (cs_src != 1);

        kernel_frame::kernelInstrPreference kInstPref =
            kernel_frame::kernelInstrPreference::none;

        if (isAvx512) {
            kInstPref = kernel_frame::kernelInstrPreference::avx512_zmm_favour;
        } else if (isAvx2) {
            kInstPref = kernel_frame::kernelInstrPreference::avx2_ymm_favour;
        }

        // No shape model on this backend, so the incoming NR stands.
        return dlp::kernel_frame::packKernelInfo(
            nr_hint, 1, kInstPref, kernel_frame::DataType::f32,
            kernel_frame::DataType::f32, colMajor);
    }
};

// final, and not as documentation. It lets the compiler devirtualise the
// optimizer's datatype hooks, adjustWays and costEval, which the per-candidate
// loop would otherwise have to reach through an indirect call.
class gemmBF16DEBackend final : public iDEBackend
{
  public:
    // This backend's half of the shape model: the tiles its JIT generator can
    // emit. That is a fact about this datatype on this microarchitecture, so it
    // is not the model's to know. proposeShape below hands the set to the
    // shared search in optimizer/de_optimizer.hh, which is why another datatype
    // contributes a different set rather than a different algorithm.
    //
    // Order is load-bearing: the sweep breaks ties toward the earliest entry,
    // so the context default is listed first. Every entry must fit the register
    // budget jitGEMMBF16::allocateReg() enforces.
    static constexpr shape_model::kernelDims candidateTiles[] = {
        { 6, 64 },
        { 8, 48 },
    };

    // The tile the streaming-B rule reaches for, kept out of the candidate set
    // above on purpose. All three tiles land 384 output elements on 24 ZMMs, so
    // the area objective the sweep minimises cannot separate them; listed as a
    // candidate, this one would win on shapes where B streaming does not apply.
    static constexpr shape_model::kernelDims streamingTile = { 12, 32 };

    // The n at or below which only the NR=16 kernel family is reachable, and
    // the MR raised to there. Named because the rule that applies them and the
    // flag that tells the JIT generator which NR variants it can skip both read
    // them. Where the 16 comes from is written down at the rule, in the
    // kernel-info fold.
    static constexpr md_t skinnyNThreshold = 16;
    static constexpr md_t skinnyNMr        = 16;

  private:
    bool                                isAvx512;
    bool                                isAvx2;
    bool                                isAvx512Bf16;
    kernel_frame::kernelInstrPreference eKernelInstPref;
    bool                                canGenerateKernelInfo;
    std::unique_ptr<gemmF32DEBackend>
        f32Backend; // For rerouting when AVX512BF16 is not supported

    // The tiles are tuned against the Zen5 cache hierarchy. The model is
    // fenced to Zen5 and Zen6. The fence itself is in de_gemm_backend.cc.
    bool isAnalyticalShapeModelArch;

    // Topology the streaming-B rule needs: how many cores share one last-level
    // cache, and how large it is. Read once in the constructor since CPUID is
    // too expensive per call. Zero means detection failed, which disables the
    // rule; guessing a capacity would move the comparison, not just blunt it.
    md_t coresPerCCD;
    md_t l3BytesPerCCD;

    // The whole screen: this architecture, a reordered B, and whether the
    // object describes a GEMM well enough to choose a tile for. See
    // gemmShapeModelUtils::isEligible for the last of those.
    //
    // Pack-on-the-fly is excluded. The cost model prices padded output area and
    // not the B packing such a call repeats, so a tile that lowers the modelled
    // cost can still lose on the call as a whole.
    //
    // Over a reordered B the object holds the hints, so an unstated pair fails
    // this and both ends fall to the context tile.
    //
    // This is the one predicate that decides the arm. The kernel-info fold asks
    // it again before publishing a split, and asking twice is the point: a
    // split may only be published by the arm that resolved one.
    DLP_ALWAYS_INLINE bool canUseAnalyticalShapeModel(
        const shape_model::gemmShapeModelInput& in) const
    {
        return isAnalyticalShapeModelArch && in.b_reordered
               && gemmShapeModelUtils::isEligible(in);
    }

    // The streaming-B rule: when one compute die's share of the packed panel
    // does not fit that die's L3, prefer the tile that re-reads it less often.
    //
    // Every clause below is an empirically driven guardrail, not a derivation.
    // The footprint is B / dies, the panel spread evenly over the dies the pool
    // spans. The column ways that actually divide the panel are left out
    // because computing them needs the partition, which needs the very tile
    // this is choosing; over the corpus the rule was fit on, both forms select
    // the same set.
    DLP_ALWAYS_INLINE bool isBStreamBound(
        const shape_model::gemmShapeModelInput& in) const
    {
        // Rows, both ends. The floor is exclusive: it is the largest m the
        // default tile spans in one MR block.
        constexpr md_t streamMinRows = 6;
        constexpr md_t streamMaxRows = 132;

        // Thread pool floor. Two full dies on a part with eight cores each.
        constexpr md_t streamMinThreads = 16;

        // The k multiple that makes a row-major bf16 A line-aligned.
        constexpr md_t streamKAlign = 32;

        if ((coresPerCCD <= 0) || (l3BytesPerCCD <= 0)) {
            return false;
        }

        // Asked first: a pinned dimension is the caller's answer, and this rule
        // may not overrule it any more than the sweep may.
        if (!gemmShapeModelUtils::isCandidateAdmissible(in, streamingTile)) {
            return false;
        }

        if ((in.m <= streamMinRows) || (in.m > streamMaxRows)) {
            return false;
        }

        if ((in.k % streamKAlign) != 0) {
            return false;
        }

        // The pool as offered; over a reordered B this is nt_hint, which
        // eligibility has already made positive.
        const md_t nThreads = in.num_threads;

        if ((nThreads < streamMinThreads) || ((nThreads % coresPerCCD) != 0)) {
            return false;
        }

        const md_t dies = nThreads / coresPerCCD;

        // Sized off n and k, which describe this GEMM on both arms: only m is a
        // hint over a reordered B. The packed panel is a bf16 image of B, so
        // its size is B's own. The element width is this datatype's, not the
        // rule's: shared with another datatype unparameterized, this would fire
        // at the wrong occupancy.
        const md_t bBytes = static_cast<md_t>(sizeof(uint16_t)) * in.n * in.k;

        return (bBytes / dies) > l3BytesPerCCD;
    }

    // The width a reordered B panel is packed at. Both the pack-B init of a
    // Reorder and the GEMV M=1 kernel over that buffer read it from here, and
    // they agree only because it is one search over one object.
    //
    // A Reorder is not a GEMM, so there is no call to answer for: no m, no
    // thread count and no ways, and nothing in a packed panel depends on any of
    // the three. The zeros say that rather than stand in for it.
    //
    // b_reordered is passed true because a packed panel is what this describes,
    // and the hints are the only extents on offer.
    //
    // Only the NR is taken. The MR and the split that come back describe the
    // GEMM the hints predict, and nothing in a packed B panel depends on
    // either. Resolving them anyway is the price of running the identical
    // search: a cost model ranks candidates by the split they would run under,
    // so a tile-only variant here would be free to disagree with the GEMM.
    DLP_ALWAYS_INLINE md_t
    reorderedPanelNR(md_t                           n,
                     md_t                           k,
                     md_t                           mr_hint,
                     md_t                           nr_hint,
                     md_t                           blksz_set_mask,
                     const dlp_gemm_kernel_hints_t* gemm_hints) const
    {
        const shape_model::gemmShapeModelInput in = shape_model::makeModelInput(
            /*m=*/0, n, k, mr_hint, nr_hint, blksz_set_mask,
            (gemm_hints != nullptr) ? gemm_hints->m_hint : 0,
            (gemm_hints != nullptr) ? gemm_hints->nt_hint : 0,
            /*num_threads=*/0, /*ic_ways=*/0, /*jc_ways=*/0,
            /*b_reordered=*/true);

        return canUseAnalyticalShapeModel(in)
                   ? gemmBF16DEBackend::proposeShape(in).nr
                   : in.nr;
    }

  protected:
    // What BF16 does to the seed partition. It matches
    // dlp_gemm_bf16bf16f32of32_get_threading, with the runtime and context
    // reads taken as arguments so a scoring loop can call it once per
    // candidate.
    //
    // These two rebalances are the whole of this datatype's divergence from
    // the shared skeleton in gemmThreadPartitioner, which is why the hook is
    // per-datatype: F32's classic factorizer works from MC, NC and KC and does
    // neither.
    //
    // always_inline for the same reason resolveGemmShape is, and it matters
    // more here: this runs once per candidate rather than once per call, so an
    // out-of-line copy would put a PLT call inside that loop.
    DLP_ALWAYS_INLINE void adjustWays(md_t  mr,
                                      md_t  nr,
                                      md_t  m,
                                      md_t  n,
                                      md_t& nThreads,
                                      md_t& icWays,
                                      md_t& jcWays) const override final
    {
        const md_t mrBlks = (m + mr - 1) / mr;

        // The following attempts to further redistribute the threads among the
        // ic and jc ways, in case the initial partitioning is not optimal.
        // This is done purely based on the total panels of work per thread,
        // and we attempt to mitigate the imbalance by increasing the ic ways
        // and decreasing the jc ways. We check if there is oversubsciption in
        // the ic direction, before calling it.
        if (mrBlks >= icWays) {
            thread_partition::adjustIcJcWays(mr, nr, m, n, nThreads, icWays,
                                             jcWays);
        }

        if (utils::math::isPrime(nThreads)) {
            thread_partition::adjustForPrimeThreadCount(mr, nr, m, n, nThreads,
                                                        icWays, jcWays);
        }
    }

  public:
    // This backend has a candidate set, so it runs the sweep instead of the
    // inherited baseline.
    //
    // The streaming rule short-circuits the sweep rather than competing inside
    // it: the sweep minimises padded output area, and the rule fires on a
    // traffic term with no area to contribute.
    //
    // It belongs here rather than in resolveGemmShape because this is the
    // function both ends of a reorder reach: pack-B init calls it directly for
    // the NR, kernel init reaches it through resolveGemmShape. One level up
    // would pack the panel at 64 and read it at 32.
    DLP_ALWAYS_INLINE shape_model::gemmShapeModelResult proposeShape(
        const shape_model::gemmShapeModelInput& in) const override final
    {
        if (isBStreamBound(in)) {
            return resolveShape(in, streamingTile);
        }

        return sweepCandidates(in, candidateTiles);
    }

    // final so the call devirtualises, and always_inline because final alone
    // is not enough. A virtual override is emitted as an interposable
    // definition, which the compiler will not inline through even once the
    // call binds statically. The sweep has to stay inlined here: measured out
    // of line, it costs a PLT call on the per-call path.
    //
    // An out-of-line copy is still emitted to fill the vtable slot, and that
    // is the one a caller holding an iDEBackend* reaches.
    DLP_ALWAYS_INLINE shape_model::gemmShapeModelResult resolveGemmShape(
        const shape_model::gemmShapeModelInput& in) const override final
    {
        return canUseAnalyticalShapeModel(in)
                   ? gemmBF16DEBackend::proposeShape(in)
                   : gemmBF16DEBackend::baselineShape(in);
    }

  private:
    DLP_ALWAYS_INLINE constexpr md_t getPrefetchDistance()
    {
        // Setting this to 40, which works for ZEN5. Should we set this in
        // the DE constructor, based on the underlying arch?
        constexpr md_t prefetch_c_dist = 40;
        return prefetch_c_dist;
    }

    const md_t k_pack_factor = 2; // BF16 packing: 2 x bf16 -> float

  public:
    gemmBF16DEBackend();
    ~gemmBF16DEBackend()                                   = default;
    gemmBF16DEBackend(const gemmBF16DEBackend&)            = delete;
    gemmBF16DEBackend(gemmBF16DEBackend&&)                 = delete;
    gemmBF16DEBackend& operator=(const gemmBF16DEBackend&) = delete;
    gemmBF16DEBackend& operator=(gemmBF16DEBackend&&)      = delete;
    std::optional<dlp::kernel_frame::kernelInfo> getKernelInfoForInput(
        iDEInput* in) override;

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemvKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        md_t                              rs_a,
        md_t                              cs_a,
        md_t                              rs_b,
        md_t                              cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        // This rerouting currently happens only on machines without AVX512BF16
        // and AVX512 support, that still have AVX2 support.
        if (f32Backend != nullptr) {
            return f32Backend->getGemvKernelInfoForInputFastPath(
                k_dtype, m, n, k, rs_a, cs_a, rs_b, cs_b, rs_c, cs_c, alpha,
                beta, mtag_a, mtag_b, metadata, mr_hint, nr_hint, kc_hint,
                c_downscale, gemm_hints, blksz_set_mask, true);
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<float>(alpha, beta, k, kc_hint);

        md_t mr              = mr_hint;
        md_t nr              = nr_hint;
        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = getPrefetchDistance();
        bool anyKOpsOrder    = false;

        // Set the kernel instruction preference based on the CPU features.
        // The DE constructor sets it to a safe value, based on the hardware
        // support.
        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        if (n == 1) {
            mr       = 16;
            nr       = 1;
            k_unroll = 1; // k-unroll is 1 for GEMV N1
        } else if (m == 1) {
            nr       = 64;
            mr       = 1;
            k_unroll = 4;
            kc = 4096; // Tuned M=1 KC; BF16 GEMV does not accept KC tunables.

            // A reordered B was packed at whatever width the Reorder resolved
            // from the hints, and the M=1 kernel walks B at its own NR, so it
            // has to be generated at that width rather than the fixed 64.
            if (mtag_b == AOCL_DLP_MEMORY_TAG::REORDERED) {
                nr = reorderedPanelNR(n, k, mr_hint, nr_hint, blksz_set_mask,
                                      gemm_hints);
            }
        }

        // L1-cache aliasing mitigation for BF16 GEMV N=1 (MR=16).
        // Same condition as F32; rsA in elements of A -> bytes via the size
        // A is stored at (BF16, or F32 for f32bf16f32of32). See
        // alias_detection_utils.hh. Restricted to unpacked A so
        // packed/reordered tags with rs_a==1 don't spuriously trigger the
        // two-pass kernel.
        const size_t aElemBytes =
            (k_dtype == kernel_frame::kernelDatatype::f32bf16f32of32)
                ? sizeof(float)
                : sizeof(uint16_t);
        const bool aliasMrSplit =
            (n == 1 && mtag_a == AOCL_DLP_MEMORY_TAG::UNPACKED)
                ? alias_detection::shouldUseMrSplit(rs_a, aElemBytes, mr)
                : false;

        md_t kc_rounded =
            ((kc + k_pack_factor - 1) / k_pack_factor) * k_pack_factor;
        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc_rounded, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata,
            /*skinnyN=*/false, aliasMrSplit);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemmKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        md_t                              rs_a,
        md_t                              cs_a,
        md_t                              rs_b,
        md_t                              cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        dlp_gemm_thread_info_t*           thread_info,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        // This rerouting currently happens only on machines without AVX512BF16
        // and AVX512 support, that still have AVX2 support.
        if (f32Backend != nullptr) {
            return f32Backend->getGemmKernelInfoForInputFastPath(
                k_dtype, m, n, k, rs_a, cs_a, rs_b, cs_b, rs_c, cs_c, alpha,
                beta, mtag_a, mtag_b, metadata, mr_hint, nr_hint, kc_hint,
                c_downscale, thread_info, gemm_hints, blksz_set_mask, true);
        }

        if ((mr_hint <= 1) || (nr_hint <= 1)) {
            // Invalid MR/NR hints for GEMM, these hints should only be used
            // in GEMV path. The generators are hard set to only generate
            // GEMV kernels for MR/NR <= 1.
            return INVALID_KERNEL_INFO;
        }

        // At this point, we know that the underlying architecture supports
        // AVX512-BF16.
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<float>(alpha, beta, k, kc_hint);

        md_t nr = nr_hint;

        // For n<=16 only the NR=16 kernel family is reachable (lt16-mask for
        // n<16, the full kernel at n==16), so the JIT generator can skip the
        // wider NR variants. This says which kernels exist for the shape, not
        // which tile was chosen, so it is read off the call on either arm.
        const bool skinnyN = (n <= skinnyNThreshold) && (m > 0);

        // A caller may not offer thread info at all, so read the pool through a
        // zeroed default rather than branching on the pointer at each use.
        static constexpr dlp_gemm_thread_info_t noThreadInfo{};
        const dlp_gemm_thread_info_t&           threads =
            (thread_info != nullptr) ? *thread_info : noThreadInfo;

        // The hints are read whole and handed over as they were stated. Whether
        // they describe anything is the tag's business, and makeModelInput
        // settles it in one place: only a reordered B has a packed panel whose
        // width has to be reproduced, and only there do the hints stand for the
        // GEMM being modelled. Under any other tag they are not read, stated or
        // not, so nothing upstream has to blank them.
        const md_t m_hint  = (gemm_hints != nullptr) ? gemm_hints->m_hint : 0;
        const md_t nt_hint = (gemm_hints != nullptr) ? gemm_hints->nt_hint : 0;

        const bool b_reordered = (mtag_b == AOCL_DLP_MEMORY_TAG::REORDERED);

        const shape_model::gemmShapeModelInput in = shape_model::makeModelInput(
            m, n, k, mr_hint, nr_hint, blksz_set_mask, m_hint, nt_hint,
            threads.num_threads, threads.ic_ways, threads.jc_ways, b_reordered);

        // Qualified so the call binds statically. Left unqualified it is a
        // virtual call the linker may interpose, which costs the inlining.
        const shape_model::gemmShapeModelResult shape =
            gemmBF16DEBackend::resolveGemmShape(in);

        md_t mr = shape.mr;

        nr = shape.nr;

        // Two register-block rules, applied to whichever tile came back.
        //
        // Both are facts about the call in hand, and the model answers for a
        // GEMM that may not be this call: its input holds the hinted extents
        // over a reordered B and carries no strides at all. Applying them here
        // is sound because a packed B panel records only NR, which neither rule
        // touches, so the two ends of a reorder still meet at the same width.
        //
        // The skinny-N bump. The default tile is 6x64, and at n<=16 only the
        // NR=16 kernel family is reachable, where six of the 32 ZMMs hold C
        // accumulators and roughly 25 sit idle. Raising MR to 16 feeds each
        // cached B line to 16 rows of A instead of 6 and cuts the M-loop from
        // ceil(m/6) to ceil(m/16), at cReg=16, aReg=15 and bReg=1, inside the
        // budget. NR stays put, so the row-major NR=64 packed-B layout and the
        // N-direction blocking are reused untouched.
        //
        // Below m=16 the cap is m itself, sizing the kernel to one full panel
        // with no fringe. MR cannot exceed the rows the caller brought, which
        // is the other half of why this reads m and not m_hint. Skipped when
        // the caller pinned MR through metadata.
        if (skinnyN && !gemmShapeModelUtils::isMRFixedByCaller(in)) {
            mr = std::min<md_t>(m, skinnyNMr);
        }

        // The L1 aliasing guard, which the bump above is what makes reachable.
        // The vulnerability needs an MR over the L1D associativity to exist at
        // all, so at the default 6 shouldUseMrSplit returns false and this
        // costs a compare. Where MR did reach 16 and A is unpacked with a row
        // stride landing within a hair of a multiple of the 4096 B L1D way
        // size, every k-iteration takes conflict misses instead, for about 40%
        // of throughput. Capping MR at the associativity bound puts each
        // k-iteration's rows back inside one set's worth of ways. Skipped when
        // the caller pinned MR through metadata.
        if (skinnyN && !gemmShapeModelUtils::isMRFixedByCaller(in)
            && (mtag_a == AOCL_DLP_MEMORY_TAG::UNPACKED)
            && alias_detection::shouldUseMrSplit(
                rs_a,
                (k_dtype == kernel_frame::kernelDatatype::f32bf16f32of32)
                    ? sizeof(float)
                    : sizeof(uint16_t),
                mr)) {
            mr = std::min<md_t>(mr, alias_detection::getAliasSafeMrCap());
        }

        // Publish the split, so the threading decorator takes it instead of
        // deriving its own. Both run the same heuristic over the same extents,
        // so the partition does not change; what changes is that the split a
        // candidate was costed against is the split that executes. Over a
        // reordered B those extents are the hinted GEMM, and the split goes out
        // all the same, because substituting another here would break the one
        // property publishing exists to hold.
        //
        // Two cases publish nothing, and both are decided here because only
        // this level can see them.
        //
        // The baseline arm resolves no split, so it has none to publish. Its
        // result echoes the input's ways, which over an unhinted reordered B
        // are zeros standing for a GEMM nobody described.
        //
        // A pinned runtime is already an answer. Over a reordered B the model
        // cannot even see the pin, since the ways go in zeroed so that both
        // ends rank alike, so a split from there would discard DLP_IC_NT /
        // DLP_JC_NT. Such a call is still served the tile both ends agree on:
        // that width came from nt_hint, which the entry point has already held
        // the pin's product to. Elsewhere the factorizer was handed the pin and
        // returns it unchanged, so withholding it costs nothing and says the
        // true thing, that the partition is the caller's.
        const bool publishSplit = canUseAnalyticalShapeModel(in)
                                  && (threads.ic_ways <= 0)
                                  && (threads.jc_ways <= 0);

        if ((thread_info != nullptr) && publishSplit) {
            thread_info->num_threads = shape.num_threads;
            thread_info->ic_ways     = shape.ic_ways;
            thread_info->jc_ways     = shape.jc_ways;
        }

        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = getPrefetchDistance();
        bool anyKOpsOrder    = false;

        // Set the kernel instruction preference based on the CPU features.
        // The DE constructor sets it to a safe value, based on the hardware
        // support.
        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        md_t kc_rounded =
            ((kc + k_pack_factor - 1) / k_pack_factor) * k_pack_factor;

        const bool jitSkinnyN =
            skinnyN && !gemmShapeModelUtils::isMRFixedByCaller(in);

        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc_rounded, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata, jitSkinnyN);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::packKernelInfo getGemmPackBInfoForInputFastPath(
        [[maybe_unused]] md_t          nc,
        md_t                           cs_src,
        md_t                           n,
        md_t                           k,
        md_t                           mr_hint,
        md_t                           nr_hint,
        md_t                           blksz_set_mask,
        const dlp_gemm_kernel_hints_t* gemm_hints) override final
    {
        // BF16 pack-B JIT is only valid on AVX-512-BF16. On a non-AVX-512-BF16
        // machine no JIT-based pack-B is taken at all: when the backend has
        // rerouted to F32 (no native BF16 path, or an AVX2/arch downgrade), the
        // dedicated BF16->F32 fallback 5-loop converts/unreorders B to F32 and
        // computes with the F32 micro-kernels. Report invalid here so the frame
        // skips JIT pack-B on that path.
        if (!isAvx512Bf16 || f32Backend != nullptr) {
            return kernel_frame::INVALID_PACK_KERNEL_INFO;
        }

        bool colMajor = (cs_src != 1);

        // BF16 fuses two consecutive K elements per lane (vdpbf16ps); the
        // packed panel is laid out in K-pairs, hence k_factor = 2. Both src and
        // dst of the packer are bf16 (the GEMM output type does not affect B
        // packing).
        constexpr md_t k_factor = 2;

        // The Reorder path is the one that decides the width, and it decides it
        // with the same call the GEMM path makes, so the two cannot drift.
        // Inside a GEMM the kernel init has already marked the tile in
        // blksz_set_mask, so this is ineligible and the NR that init settled
        // stands.
        const md_t nr = reorderedPanelNR(n, k, mr_hint, nr_hint, blksz_set_mask,
                                         gemm_hints);

        return dlp::kernel_frame::packKernelInfo(
            nr, k_factor, eKernelInstPref, kernel_frame::DataType::bf16,
            kernel_frame::DataType::bf16, colMajor);
    }
};

// Shape-model behavior shared by the two classic INT8 GEMM backends.
//
// U8S8 and S8S8 use the same classic s32 threading heuristic. The concrete
// backends still own their candidate sets so later profiling can qualify them
// independently (S8S8 also carries pack-B column-sum constraints).
class gemmInt8DEBackendBase : public iDEBackend
{
  protected:
    bool isAnalyticalShapeModelArch = false;

    DLP_ALWAYS_INLINE bool canUseAnalyticalShapeModel(
        const shape_model::gemmShapeModelInput& in) const
    {
        // Like BF16, the objective has no per-call B-packing term. Restrict it
        // to panels packed once by reorder, where that omission is sound.
        return isAnalyticalShapeModelArch && in.b_reordered
               && gemmShapeModelUtils::isEligible(in) && (in.m > 1)
               && (in.n > 1);
    }

    // The width a reordered B panel is packed at, read by both the pack-B init
    // of a Reorder and the GEMV M=1 kernel over that buffer. See the BF16
    // reorderedPanelNR for why the inputs are what they are. The search is the
    // concrete backend's own, so each of U8S8 and S8S8 agrees with itself.
    DLP_ALWAYS_INLINE md_t
    reorderedPanelNR(md_t                           n,
                     md_t                           k,
                     md_t                           mr_hint,
                     md_t                           nr_hint,
                     md_t                           blksz_set_mask,
                     const dlp_gemm_kernel_hints_t* gemm_hints) const
    {
        const shape_model::gemmShapeModelInput in = shape_model::makeModelInput(
            /*m=*/0, n, k, mr_hint, nr_hint, blksz_set_mask,
            (gemm_hints != nullptr) ? gemm_hints->m_hint : 0,
            (gemm_hints != nullptr) ? gemm_hints->nt_hint : 0,
            /*num_threads=*/0, /*ic_ways=*/0, /*jc_ways=*/0,
            /*b_reordered=*/true);

        return canUseAnalyticalShapeModel(in) ? proposeShape(in).nr : in.nr;
    }

    // Keep this faithful to dlp_gemm_s32o32_get_threading(): after the shared
    // seed partition, INT8 only applies the panel-work rebalance.
    DLP_ALWAYS_INLINE void adjustWays(md_t  mr,
                                      md_t  nr,
                                      md_t  m,
                                      md_t  n,
                                      md_t& nThreads,
                                      md_t& icWays,
                                      md_t& jcWays) const override final
    {
        const md_t mrBlks = (m + mr - 1) / mr;
        if (mrBlks >= icWays) {
            thread_partition::adjustIcJcWays(mr, nr, m, n, nThreads, icWays,
                                             jcWays);
        }
    }
};

class gemmU8S8DEBackend final : public gemmInt8DEBackendBase
{
  public:
    // The two equal-area tiles qualified for shipping on the Turin reordered-B
    // dashboard. As in BF16, the analytical model evaluates both under their
    // candidate-specific thread split and selects the lower busiest-thread
    // cost. This is not an inventory of every tile the JIT can encode.
    static constexpr shape_model::kernelDims candidateTiles[] = {
        { 6, 64 },
        { 8, 48 },
    };

    DLP_ALWAYS_INLINE shape_model::gemmShapeModelResult proposeShape(
        const shape_model::gemmShapeModelInput& in) const override final
    {
        return sweepCandidates(in, candidateTiles);
    }

    DLP_ALWAYS_INLINE shape_model::gemmShapeModelResult resolveGemmShape(
        const shape_model::gemmShapeModelInput& in) const override final
    {
        return canUseAnalyticalShapeModel(in)
                   ? gemmU8S8DEBackend::proposeShape(in)
                   : gemmU8S8DEBackend::baselineShape(in);
    }

  private:
    bool                                isAvx512;
    bool                                isAvx2;
    bool                                isAvx512Vnni;
    kernel_frame::kernelInstrPreference eKernelInstPref;
    bool                                canGenerateKernelInfo;

    DLP_ALWAYS_INLINE
    constexpr md_t getPrefetchDistance()
    {
        // Setting this to 0 for now, should be tuned based on arch
        constexpr md_t prefetch_c_dist = 0;
        return prefetch_c_dist;
    }

    const md_t k_pack_factor = 4; // U8/S8 packing: 4 x u8/s8 -> int32

  public:
    gemmU8S8DEBackend();
    ~gemmU8S8DEBackend()                                   = default;
    gemmU8S8DEBackend(const gemmU8S8DEBackend&)            = delete;
    gemmU8S8DEBackend(gemmU8S8DEBackend&&)                 = delete;
    gemmU8S8DEBackend& operator=(const gemmU8S8DEBackend&) = delete;
    gemmU8S8DEBackend& operator=(gemmU8S8DEBackend&&)      = delete;

    std::optional<dlp::kernel_frame::kernelInfo> getKernelInfoForInput(
        iDEInput* in) override;

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemvKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        [[maybe_unused]] md_t             m,
        md_t                              n,
        md_t                              k,
        [[maybe_unused]] md_t             rs_a,
        [[maybe_unused]] md_t             cs_a,
        [[maybe_unused]] md_t             rs_b,
        [[maybe_unused]] md_t             cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<int32_t>(alpha, beta, k,
                                                         kc_hint);

        md_t mr              = mr_hint;
        md_t nr              = nr_hint;
        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = getPrefetchDistance();
        bool anyKOpsOrder    = false;

        // Set the kernel instruction preference based on the CPU features.
        // The DE constructor sets it to a safe value, based on the hardware
        // support.
        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        // In case the environment variable was not set at all, resort to
        // setting it based on the native hardware support.
        if (kInstPref == kernel_frame::kernelInstrPreference::none) {
            if (isAvx512Vnni) {
                kInstPref =
                    kernel_frame::kernelInstrPreference::avx512_zmm_favour;
            } else {
                // This is an invalid case, disable jit kernel generation.
                return INVALID_KERNEL_INFO;
            }
        }

        if (n == 1) {
            mr       = 16;
            nr       = 1;
            k_unroll = 1; // k-unroll is 1 for GEMV N1
        } else {
            nr       = 64;
            mr       = 1;
            k_unroll = 4;

            // A reordered B was packed at whatever width the Reorder resolved
            // from the hints, and the M=1 kernel walks B at its own NR, so it
            // has to be generated at that width rather than the fixed 64.
            if (mtag_b == AOCL_DLP_MEMORY_TAG::REORDERED) {
                nr = reorderedPanelNR(n, k, mr_hint, nr_hint, blksz_set_mask,
                                      gemm_hints);
            }
        }

        md_t kc_rounded =
            ((kc + k_pack_factor - 1) / k_pack_factor) * k_pack_factor;
        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc_rounded, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemmKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        [[maybe_unused]] md_t             rs_a,
        [[maybe_unused]] md_t             cs_a,
        [[maybe_unused]] md_t             rs_b,
        [[maybe_unused]] md_t             cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        dlp_gemm_thread_info_t*           thread_info,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        if ((mr_hint <= 1) || (nr_hint <= 1)) {
            // Invalid MR/NR hints for GEMM, these hints should only be used
            // in GEMV path. The generators are hard set to only generate
            // GEMV kernels for MR/NR <= 1.
            return INVALID_KERNEL_INFO;
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<int32_t>(alpha, beta, k,
                                                         kc_hint);

        static constexpr dlp_gemm_thread_info_t noThreadInfo{};
        const dlp_gemm_thread_info_t&           threads =
            (thread_info != nullptr) ? *thread_info : noThreadInfo;

        const md_t m_hint  = (gemm_hints != nullptr) ? gemm_hints->m_hint : 0;
        const md_t nt_hint = (gemm_hints != nullptr) ? gemm_hints->nt_hint : 0;
        const bool b_reordered = (mtag_b == AOCL_DLP_MEMORY_TAG::REORDERED);

        const shape_model::gemmShapeModelInput in = shape_model::makeModelInput(
            m, n, k, mr_hint, nr_hint, blksz_set_mask, m_hint, nt_hint,
            threads.num_threads, threads.ic_ways, threads.jc_ways, b_reordered);
        const shape_model::gemmShapeModelResult shape =
            gemmU8S8DEBackend::resolveGemmShape(in);

        md_t mr = shape.mr;
        md_t nr = shape.nr;

        const bool publishSplit = canUseAnalyticalShapeModel(in)
                                  && (threads.ic_ways <= 0)
                                  && (threads.jc_ways <= 0);
        if ((thread_info != nullptr) && publishSplit) {
            thread_info->num_threads = shape.num_threads;
            thread_info->ic_ways     = shape.ic_ways;
            thread_info->jc_ways     = shape.jc_ways;
        }

        // k_unroll=2 emits two VNNI groups per outer-loop iteration. The
        // generalised K-tail in u8s8_gemm_generator.cc makes K_UNROLL=2
        // safe on any K, so divisibility is no longer required. A
        // short-K guard keeps K_UNROLL=1 below kUnroll2MinK, because
        // body-doubling does not amortise on very short K and small
        // shapes; K >= 256 is the measured clean region across both
        // u8s8 and s8s8 paths.
        constexpr md_t kUnroll2MinK    = 256;
        md_t           k_unroll        = (k >= kUnroll2MinK) ? 2 : 1;
        md_t           kc              = kc_hint;
        md_t           prefetch_c_dist = getPrefetchDistance();
        bool           anyKOpsOrder    = false;

        // Set the kernel instruction preference based on the CPU features.
        // The DE constructor sets it to a safe value, based on the hardware
        // support.
        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        // In case the environment variable was not set at all, resort to
        // setting it based on the native hardware support.
        if (kInstPref == kernel_frame::kernelInstrPreference::none) {
            if (isAvx512Vnni) {
                kInstPref =
                    kernel_frame::kernelInstrPreference::avx512_zmm_favour;
            } else {
                // This is an invalid case, disable jit kernel generation.
                return INVALID_KERNEL_INFO;
            }
        }

        md_t kc_rounded =
            ((kc + k_pack_factor - 1) / k_pack_factor) * k_pack_factor;
        // Currently only general GEMM is supported, specific GEMM optimizations
        // will be added later
        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc_rounded, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::packKernelInfo getGemmPackBInfoForInputFastPath(
        [[maybe_unused]] md_t          nc,
        md_t                           cs_src,
        md_t                           n,
        md_t                           k,
        md_t                           mr_hint,
        md_t                           nr_hint,
        md_t                           blksz_set_mask,
        const dlp_gemm_kernel_hints_t* gemm_hints) override final
    {
        // INT8 pack-B JIT is AVX-512-VNNI only. Without VNNI the frame keeps
        // the C packer (same VNNI-4 layout, NR from lcntx).
        if (!isAvx512Vnni) {
            return kernel_frame::INVALID_PACK_KERNEL_INFO;
        }

        bool colMajor = (cs_src != 1);

        // INT8 fuses four consecutive K elements per lane (vpdpbusd); the
        // packed panel is laid out in K-quads, hence k_factor = 4. B is s8
        // for both u8s8 and s8s8; do not pack as u8.
        constexpr md_t k_factor = 4;

        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;
        if (kInstPref == kernel_frame::kernelInstrPreference::none) {
            kInstPref = kernel_frame::kernelInstrPreference::avx512_zmm_favour;
        }

        const md_t nr = reorderedPanelNR(n, k, mr_hint, nr_hint, blksz_set_mask,
                                         gemm_hints);

        return dlp::kernel_frame::packKernelInfo(
            nr, k_factor, kInstPref, kernel_frame::DataType::s8,
            kernel_frame::DataType::s8, colMajor, /*accColSum=*/false);
    }
};

class gemmS8DEBackend final : public gemmInt8DEBackendBase
{
  public:
    // The same two shipping candidates and selection policy as U8S8. Both
    // remain below the S8 pack-B column-sum accumulator's hard NR=128 limit.
    static constexpr shape_model::kernelDims candidateTiles[] = {
        { 6, 64 },
        { 8, 48 },
    };

    DLP_ALWAYS_INLINE shape_model::gemmShapeModelResult proposeShape(
        const shape_model::gemmShapeModelInput& in) const override final
    {
        return sweepCandidates(in, candidateTiles);
    }

    DLP_ALWAYS_INLINE shape_model::gemmShapeModelResult resolveGemmShape(
        const shape_model::gemmShapeModelInput& in) const override final
    {
        return canUseAnalyticalShapeModel(in)
                   ? gemmS8DEBackend::proposeShape(in)
                   : gemmS8DEBackend::baselineShape(in);
    }

  private:
    bool                                isAvx512;
    bool                                isAvx2;
    bool                                isAvx512Vnni;
    kernel_frame::kernelInstrPreference eKernelInstPref;
    bool                                canGenerateKernelInfo;

    DLP_ALWAYS_INLINE constexpr md_t getPrefetchDistance()
    {
        // Setting this to 40, which works for ZEN5. Should we set this in
        // the DE constructor, based on the underlying arch?
        constexpr md_t prefetch_c_dist = 40;
        return prefetch_c_dist;
    }

    const md_t k_pack_factor = 4; // S8 packing: 4 x s8 -> int32

  public:
    gemmS8DEBackend();
    ~gemmS8DEBackend()                                 = default;
    gemmS8DEBackend(const gemmS8DEBackend&)            = delete;
    gemmS8DEBackend(gemmS8DEBackend&&)                 = delete;
    gemmS8DEBackend& operator=(const gemmS8DEBackend&) = delete;
    gemmS8DEBackend& operator=(gemmS8DEBackend&&)      = delete;

    std::optional<dlp::kernel_frame::kernelInfo> getKernelInfoForInput(
        iDEInput* in) override;

    DLP_ALWAYS_INLINE dlp::kernel_frame::kernelInfo
                      getGemvKernelInfoForInputFastPath(
                          dlp::kernel_frame::kernelDatatype k_dtype,
                          [[maybe_unused]] md_t             m,
                          md_t                              n,
                          md_t                              k,
                          [[maybe_unused]] md_t             rs_a,
                          [[maybe_unused]] md_t             cs_a,
                          [[maybe_unused]] md_t             rs_b,
                          [[maybe_unused]] md_t             cs_b,
                          md_t                              rs_c,
                          md_t                              cs_c,
                          void*                             alpha,
                          void*                             beta,
                          AOCL_DLP_MEMORY_TAG               mtag_a,
                          AOCL_DLP_MEMORY_TAG               mtag_b,
                          dlp_gemm_post_op*                 metadata,
                          md_t                              mr_hint,
                          md_t                              nr_hint,
                          md_t                              kc_hint,
                          md_t                              c_downscale,
                          const dlp_gemm_kernel_hints_t*    gemm_hints,
                          md_t                              blksz_set_mask,
                          [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        // At this point, we know that the underlying architecture supports
        // AVX512-VNNI.
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<int32_t>(alpha, beta, k,
                                                         kc_hint);

        md_t mr              = mr_hint;
        md_t nr              = nr_hint;
        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = getPrefetchDistance();
        bool anyKOpsOrder    = false;

        // Set the kernel instruction preference based on the CPU features.
        // The DE constructor sets it to a safe value, based on the hardware
        // support.
        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        // In case the environment variable was not set at all, resort to
        // setting it based on the native hardware support.
        if (kInstPref == kernel_frame::kernelInstrPreference::none) {
            if (isAvx512Vnni) {
                kInstPref =
                    kernel_frame::kernelInstrPreference::avx512_zmm_favour;
            } else {
                // This is an invalid case, disable jit kernel generation.
                return INVALID_KERNEL_INFO;
            }
        }

        if (n == 1) { // S8 GEMV N=1
            mr       = 16;
            nr       = 1;
            k_unroll = 1;
        } else { // S8 GEMV M=1
            nr       = 64;
            mr       = 1;
            k_unroll = 4;

            // See the U8S8 M=1 arm: over a reordered B the kernel has to walk
            // the panel at the width the Reorder packed it at.
            if (mtag_b == AOCL_DLP_MEMORY_TAG::REORDERED) {
                nr = reorderedPanelNR(n, k, mr_hint, nr_hint, blksz_set_mask,
                                      gemm_hints);
            }
        }

        md_t kc_rounded =
            ((kc + k_pack_factor - 1) / k_pack_factor) * k_pack_factor;
        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc_rounded, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemmKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        [[maybe_unused]] md_t             rs_a,
        [[maybe_unused]] md_t             cs_a,
        [[maybe_unused]] md_t             rs_b,
        [[maybe_unused]] md_t             cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        md_t                              mr_hint,
        md_t                              nr_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        dlp_gemm_thread_info_t*           thread_info,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        if ((mr_hint <= 1) || (nr_hint <= 1)) {
            // Invalid MR/NR hints for GEMM, these hints should only be used
            // in GEMV path. The generators are hard set to only generate
            // GEMV kernels for MR/NR <= 1.
            return INVALID_KERNEL_INFO;
        }

        // At this point, we know that the underlying architecture supports
        // AVX512-VNNI.
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<int32_t>(alpha, beta, k,
                                                         kc_hint);

        static constexpr dlp_gemm_thread_info_t noThreadInfo{};
        const dlp_gemm_thread_info_t&           threads =
            (thread_info != nullptr) ? *thread_info : noThreadInfo;

        const md_t m_hint  = (gemm_hints != nullptr) ? gemm_hints->m_hint : 0;
        const md_t nt_hint = (gemm_hints != nullptr) ? gemm_hints->nt_hint : 0;
        const bool b_reordered = (mtag_b == AOCL_DLP_MEMORY_TAG::REORDERED);

        const shape_model::gemmShapeModelInput in = shape_model::makeModelInput(
            m, n, k, mr_hint, nr_hint, blksz_set_mask, m_hint, nt_hint,
            threads.num_threads, threads.ic_ways, threads.jc_ways, b_reordered);
        const shape_model::gemmShapeModelResult shape =
            gemmS8DEBackend::resolveGemmShape(in);

        md_t mr = shape.mr;
        md_t nr = shape.nr;

        const bool publishSplit = canUseAnalyticalShapeModel(in)
                                  && (threads.ic_ways <= 0)
                                  && (threads.jc_ways <= 0);
        if ((thread_info != nullptr) && publishSplit) {
            thread_info->num_threads = shape.num_threads;
            thread_info->ic_ways     = shape.ic_ways;
            thread_info->jc_ways     = shape.jc_ways;
        }

        // k_unroll=2 emits two VNNI groups per outer-loop iteration. The
        // generalised K-tail in s8_gemm_generator.cc makes K_UNROLL=2
        // safe on any K, so divisibility is no longer required. The
        // +128/vpaddb pre-step on s8s8 operates per A-broadcast (not per
        // K-element) and is unaffected by the tail count. A short-K
        // guard keeps K_UNROLL=1 below kUnroll2MinK, because body-
        // doubling does not amortise on very short K and small shapes;
        // K >= 256 is the measured clean region.
        constexpr md_t kUnroll2MinK    = 256;
        md_t           k_unroll        = (k >= kUnroll2MinK) ? 2 : 1;
        md_t           kc              = kc_hint;
        md_t           prefetch_c_dist = getPrefetchDistance();
        bool           anyKOpsOrder    = false;

        // Set the kernel instruction preference based on the CPU features.
        // The DE constructor sets it to a safe value, based on the hardware
        // support.
        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        // In case the environment variable was not set at all, resort to
        // setting it based on the native hardware support.
        if (kInstPref == kernel_frame::kernelInstrPreference::none) {
            if (isAvx512Vnni) {
                kInstPref =
                    kernel_frame::kernelInstrPreference::avx512_zmm_favour;
            } else {
                // This is an invalid case, disable jit kernel generation.
                return INVALID_KERNEL_INFO;
            }
        }

        md_t kc_rounded =
            ((kc + k_pack_factor - 1) / k_pack_factor) * k_pack_factor;
        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc_rounded, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::packKernelInfo getGemmPackBInfoForInputFastPath(
        [[maybe_unused]] md_t          nc,
        md_t                           cs_src,
        md_t                           n,
        md_t                           k,
        md_t                           mr_hint,
        md_t                           nr_hint,
        md_t                           blksz_set_mask,
        const dlp_gemm_kernel_hints_t* gemm_hints) override final
    {
        // INT8 pack-B JIT is AVX-512-VNNI only. Without VNNI the frame keeps
        // the C packer (same VNNI-4 layout, NR from lcntx).
        if (!isAvx512Vnni) {
            return kernel_frame::INVALID_PACK_KERNEL_INFO;
        }

        bool colMajor = (cs_src != 1);

        // INT8 fuses four consecutive K elements per lane (vpdpbusd); the
        // packed panel is laid out in K-quads, hence k_factor = 4. B is s8
        // for both u8s8 and s8s8; do not pack as u8.
        constexpr md_t k_factor = 4;

        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;
        if (kInstPref == kernel_frame::kernelInstrPreference::none) {
            kInstPref = kernel_frame::kernelInstrPreference::avx512_zmm_favour;
        }

        const md_t nr = reorderedPanelNR(n, k, mr_hint, nr_hint, blksz_set_mask,
                                         gemm_hints);

        return dlp::kernel_frame::packKernelInfo(
            nr, k_factor, kInstPref, kernel_frame::DataType::s8,
            kernel_frame::DataType::s8, colMajor, /*accColSum=*/true);
    }
};

// Shared floor for the s8-family sym-quant DE frontends (s8xs8 and s8xs4).
//
// It holds only what is not a tuning decision: the ISA detection every s8
// quant kernel depends on, and the two checks that are contracts rather than
// choices. Everything either backend could want to tune differently -- MR, NR,
// k_unroll, KC -- stays in the derived classes, which is the point of the
// split.
class quantS8FamilyDEBackendBase : public iQuantDEBackend
{
  protected:
    bool                                isAvx512;
    bool                                isAvx2;
    bool                                isAvx512Bf16;
    bool                                isAvx512Vnni;
    kernel_frame::kernelInstrPreference eKernelInstPref;
    bool                                canGenerateKernelInfo;
    bool                                isAnalyticalShapeModelArch = false;

    DLP_ALWAYS_INLINE bool canUseAnalyticalShapeModel(
        const shape_model::gemmShapeModelInput& in) const
    {
        return isAnalyticalShapeModelArch && in.b_reordered
               && gemmShapeModelUtils::isEligible(in) && (in.m > 1)
               && (in.n > 1);
    }

    // Keep this faithful to dlp_gemm_s32o32_get_threading(): after the shared
    // seed partition, INT8 only applies the panel-work rebalance.
    DLP_ALWAYS_INLINE void adjustWays(md_t  mr,
                                      md_t  nr,
                                      md_t  m,
                                      md_t  n,
                                      md_t& nThreads,
                                      md_t& icWays,
                                      md_t& jcWays) const override final
    {
        const md_t mrBlks = (m + mr - 1) / mr;
        if (mrBlks >= icWays) {
            thread_partition::adjustIcJcWays(mr, nr, m, n, nThreads, icWays,
                                             jcWays);
        }
    }

    // The concrete instruction preference to generate against, or nullopt when
    // the ISA cannot host these kernels at all and generation must be refused.
    DLP_ALWAYS_INLINE
    std::optional<kernel_frame::kernelInstrPreference> resolveInstrPref() const
    {
        if (eKernelInstPref != kernel_frame::kernelInstrPreference::none) {
            return eKernelInstPref;
        }
        if (isAvx512) {
            return kernel_frame::kernelInstrPreference::avx512_zmm_favour;
        }
        return std::nullopt;
    }

    // Whether the frame will actually run a GEMV kernel for this call.
    //
    // A GEMV-shaped input does not by itself mean the frame dispatches to the
    // GEMV path: it does so only when B is reordered and the group size tiles
    // both K and KC evenly. The kernel handle carries one blocking, and mr/nr
    // is what selects the runtime parameter struct, so a GEMV key handed to the
    // GEMM 5-loop would feed GEMM machine code a GEMV parameter block. This
    // mirrors the frame's gate so the caller falls back to the GEMM key that
    // path actually needs.
    //
    // Shared rather than copied per backend because it tracks the frame, not
    // the kernel: the s8s8 and s8s4 5-loops apply the same gate, and two copies
    // drifting from it is silent corruption rather than a slow path.
    DLP_ALWAYS_INLINE
    bool gemvDispatchGateHolds(md_t                k,
                               md_t                kc_hint,
                               AOCL_DLP_MEMORY_TAG mtag_b,
                               dlp_quant_op_t*     a_quant_op,
                               dlp_quant_op_t*     b_quant_op,
                               md_t                c_downscale) const
    {
        // The sym-quant GEMV kernels dequantize into f32 accumulators and only
        // carry the f32 and bf16 store rails. Anything else must stay on the
        // GEMM path, which has the wider set.
        if ((c_downscale != DLP_F32) && (c_downscale != DLP_BF16)) {
            return false;
        }

        if (mtag_b != REORDERED) {
            return false;
        }

        // Callers reject a null quant op before this gate, and the
        // sym-quant API has already validated both. Same rule as
        // dlp_gemm_get_quant_group_size: group_size 0 is one group over K,
        // and the frame uses the smaller of the two.
        md_t a_group_size = a_quant_op->group_size;
        md_t b_group_size = b_quant_op->group_size;
        if (a_group_size == 0) {
            a_group_size = k;
        }
        if (b_group_size == 0) {
            b_group_size = k;
        }
        const md_t group_size = std::min(a_group_size, b_group_size);

        return ((group_size > 0) && ((k % group_size) == 0)
                && ((kc_hint % group_size) == 0));
    }

  public:
    quantS8FamilyDEBackendBase();
    ~quantS8FamilyDEBackendBase() override                        = default;
    quantS8FamilyDEBackendBase(const quantS8FamilyDEBackendBase&) = delete;
    quantS8FamilyDEBackendBase(quantS8FamilyDEBackendBase&&)      = delete;
    quantS8FamilyDEBackendBase& operator=(const quantS8FamilyDEBackendBase&) =
        delete;
    quantS8FamilyDEBackendBase& operator=(quantS8FamilyDEBackendBase&&) =
        delete;
};

class gemmQuantS8DEBackend : public quantS8FamilyDEBackendBase
{
  public:
    gemmQuantS8DEBackend()                                       = default;
    ~gemmQuantS8DEBackend() override                             = default;
    gemmQuantS8DEBackend(const gemmQuantS8DEBackend&)            = delete;
    gemmQuantS8DEBackend(gemmQuantS8DEBackend&&)                 = delete;
    gemmQuantS8DEBackend& operator=(const gemmQuantS8DEBackend&) = delete;
    gemmQuantS8DEBackend& operator=(gemmQuantS8DEBackend&&)      = delete;

    DLP_ALWAYS_INLINE shape_model::gemmShapeModelResult proposeShape(
        const shape_model::gemmShapeModelInput& in) const override final
    {
        return sweepCandidates(in, gemmS8DEBackend::candidateTiles);
    }

    DLP_ALWAYS_INLINE shape_model::gemmShapeModelResult resolveGemmShape(
        const shape_model::gemmShapeModelInput& in) const override final
    {
        return canUseAnalyticalShapeModel(in)
                   ? gemmQuantS8DEBackend::proposeShape(in)
                   : gemmQuantS8DEBackend::baselineShape(in);
    }

    DLP_ALWAYS_INLINE md_t
    reorderedPanelNR(md_t                           n,
                     md_t                           k,
                     md_t                           mr_hint,
                     md_t                           nr_hint,
                     md_t                           blksz_set_mask,
                     const dlp_gemm_kernel_hints_t* gemm_hints) const
    {
        const shape_model::gemmShapeModelInput in = shape_model::makeModelInput(
            /*m=*/0, n, k, mr_hint, nr_hint, blksz_set_mask,
            (gemm_hints != nullptr) ? gemm_hints->m_hint : 0,
            (gemm_hints != nullptr) ? gemm_hints->nt_hint : 0,
            /*num_threads=*/0, /*ic_ways=*/0, /*jc_ways=*/0,
            /*b_reordered=*/true);

        return canUseAnalyticalShapeModel(in) ? proposeShape(in).nr : in.nr;
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::quantKernelInfo getGemmQuantKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype k_dtype,
        md_t                              m,
        md_t                              n,
        md_t                              k,
        [[maybe_unused]] md_t             rs_a,
        [[maybe_unused]] md_t             cs_a,
        [[maybe_unused]] md_t             rs_b,
        [[maybe_unused]] md_t             cs_b,
        md_t                              rs_c,
        md_t                              cs_c,
        void*                             alpha,
        void*                             beta,
        AOCL_DLP_MEMORY_TAG               mtag_a,
        AOCL_DLP_MEMORY_TAG               mtag_b,
        dlp_gemm_post_op*                 metadata,
        dlp_quant_op_t*                   a_quant_op,
        dlp_quant_op_t*                   b_quant_op,
        md_t                              mr_hint,
        md_t                              nr_hint,
        [[maybe_unused]] md_t             mc_hint,
        md_t                              kc_hint,
        md_t                              c_downscale,
        dlp_gemm_thread_info_t*           thread_info,
        const dlp_gemm_kernel_hints_t*    gemm_hints,
        md_t                              blksz_set_mask) override final
    {
        if (!canGenerateKernelInfo || (a_quant_op == nullptr)
            || (b_quant_op == nullptr)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        if ((mr_hint <= 1) || (nr_hint <= 1)) {
            // Invalid MR/NR hints for GEMM, these hints should only be used
            // in GEMV path. The generators are hard set to only generate
            // GEMV kernels for MR/NR <= 1.
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<int32_t>(alpha, beta, k,
                                                         kc_hint);

        constexpr md_t kUnroll2MinK    = 256;
        md_t           k_unroll        = (k >= kUnroll2MinK) ? 2 : 1;
        md_t           kc              = kc_hint;
        md_t           prefetch_c_dist = 0;
        bool           anyKOpsOrder    = false;

        static constexpr dlp_gemm_thread_info_t noThreadInfo{};
        const dlp_gemm_thread_info_t&           threads =
            (thread_info != nullptr) ? *thread_info : noThreadInfo;

        const md_t m_hint  = (gemm_hints != nullptr) ? gemm_hints->m_hint : 0;
        const md_t nt_hint = (gemm_hints != nullptr) ? gemm_hints->nt_hint : 0;
        const bool b_reordered = (mtag_b == AOCL_DLP_MEMORY_TAG::REORDERED);

        const shape_model::gemmShapeModelInput in = shape_model::makeModelInput(
            m, n, k, mr_hint, nr_hint, blksz_set_mask, m_hint, nt_hint,
            threads.num_threads, threads.ic_ways, threads.jc_ways, b_reordered);
        const shape_model::gemmShapeModelResult shape =
            gemmQuantS8DEBackend::resolveGemmShape(in);

        md_t mr = shape.mr;
        md_t nr = shape.nr;

        const bool publishSplit = canUseAnalyticalShapeModel(in)
                                  && (threads.ic_ways <= 0)
                                  && (threads.jc_ways <= 0);

        if ((thread_info != nullptr) && publishSplit) {
            thread_info->num_threads = shape.num_threads;
            thread_info->ic_ways     = shape.ic_ways;
            thread_info->jc_ways     = shape.jc_ways;
        }

        // Invalid ISA, disable JIT kernel generation.
        auto kInstPref = resolveInstrPref();
        if (!kInstPref.has_value()) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        return gemmDEBackendUtils::checkPostOpsAndCreateQuantKernelInfo(
            mr, nr, 0, k_unroll, kc, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            *kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata, a_quant_op,
            b_quant_op);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::quantKernelInfo getGemvQuantKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype        k_dtype,
        [[maybe_unused]] md_t                    m,
        md_t                                     n,
        md_t                                     k,
        [[maybe_unused]] md_t                    rs_a,
        [[maybe_unused]] md_t                    cs_a,
        [[maybe_unused]] md_t                    rs_b,
        [[maybe_unused]] md_t                    cs_b,
        md_t                                     rs_c,
        md_t                                     cs_c,
        void*                                    alpha,
        void*                                    beta,
        AOCL_DLP_MEMORY_TAG                      mtag_a,
        AOCL_DLP_MEMORY_TAG                      mtag_b,
        dlp_gemm_post_op*                        metadata,
        dlp_quant_op_t*                          a_quant_op,
        dlp_quant_op_t*                          b_quant_op,
        md_t                                     mr_hint,
        md_t                                     nr_hint,
        [[maybe_unused]] md_t                    mc_hint,
        md_t                                     kc_hint,
        md_t                                     c_downscale,
        [[maybe_unused]] dlp_gemm_thread_info_t* thread_info,
        const dlp_gemm_kernel_hints_t*           gemm_hints,
        md_t                                     blksz_set_mask) override final
    {
        if (!canGenerateKernelInfo || (a_quant_op == nullptr)
            || (b_quant_op == nullptr)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        if (!gemvDispatchGateHolds(k, kc_hint, mtag_b, a_quant_op, b_quant_op,
                                   c_downscale)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        md_t mr;
        md_t nr;
        md_t k_unroll;

        if (n == 1) {
            // Matches the MR the n == 1 branch of the sym_quant 5-loop frame
            // hardcodes; the kernel reduces MR rows along K per group.
            mr       = 16;
            nr       = 1;
            k_unroll = 1;
        } else {
            // m == 1. The M=1 kernel bakes NR and KC into the generated code
            // and owns its own N-tile loop, so both must agree with what the
            // frame drives that loop with (lcntx->blksz.NR / .KC). The gate
            // at an upper level admits only a reordered B, so NR is the width
            // the reorder packed the panel at, recovered by re-running its
            // search.
            mr       = 1;
            nr       = reorderedPanelNR(n, k, mr_hint, nr_hint, blksz_set_mask,
                                        gemm_hints);
            k_unroll = 4;

            if ((nr <= 0) || ((nr % 16) != 0) || (nr > 64)) {
                return INVALID_GEMM_QUANT_KERNEL_INFO;
            }
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<int32_t>(alpha, beta, k,
                                                         kc_hint);

        // Invalid ISA, disable JIT kernel generation.
        auto kInstPref = resolveInstrPref();
        if (!kInstPref.has_value()) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        return gemmDEBackendUtils::checkPostOpsAndCreateQuantKernelInfo(
            mr, nr, 0, k_unroll, kc_hint, 0, alphaScalingType, betaScalingType,
            mtag_a, mtag_b, false, false, false, *kInstPref, c_downscale,
            k_dtype, rs_c, cs_c, metadata, a_quant_op, b_quant_op);
    }
};

// s8s4 sym-quant DE frontend, selected by the s8s4 sym-quant kernelDatatypes.
class gemmQuantS8S4DEBackend final : public quantS8FamilyDEBackendBase
{
  public:
    gemmQuantS8S4DEBackend();
    ~gemmQuantS8S4DEBackend() override                               = default;
    gemmQuantS8S4DEBackend(const gemmQuantS8S4DEBackend&)            = delete;
    gemmQuantS8S4DEBackend(gemmQuantS8S4DEBackend&&)                 = delete;
    gemmQuantS8S4DEBackend& operator=(const gemmQuantS8S4DEBackend&) = delete;
    gemmQuantS8S4DEBackend& operator=(gemmQuantS8S4DEBackend&&)      = delete;

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::quantKernelInfo getGemmQuantKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        md_t                                            m,
        md_t                                            n,
        md_t                                            k,
        [[maybe_unused]] md_t                           rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        dlp_quant_op_t*                                 a_quant_op,
        dlp_quant_op_t*                                 b_quant_op,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        [[maybe_unused]] md_t                           mc_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        dlp_gemm_thread_info_t*                         thread_info,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t blksz_set_mask) override final
    {
        if (!canGenerateKernelInfo || (a_quant_op == nullptr)
            || (b_quant_op == nullptr)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<int32_t>(alpha, beta, k,
                                                         kc_hint);

        md_t mr = mr_hint;
        md_t nr = nr_hint;
        md_t kc = kc_hint;

        // Two k-panels per unrolled body once K is long enough to amortise the
        // loop overhead. Same threshold the s8s8 path uses; whether s8s4 wants
        // it elsewhere is an open question, and this is the line that answers
        // it once the widen is being paid inside the kernel.
        constexpr md_t kUnroll2MinK = 256;
        md_t           k_unroll     = (k >= kUnroll2MinK) ? 2 : 1;

        md_t prefetch_c_dist = 0;
        bool anyKOpsOrder    = false;

        // Invalid ISA, disable JIT kernel generation.
        auto kInstPref = resolveInstrPref();
        if (!kInstPref.has_value()) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        auto qKI = gemmDEBackendUtils::checkPostOpsAndCreateQuantKernelInfo(
            mr, nr, 0, k_unroll, kc, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            *kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata, a_quant_op,
            b_quant_op);

        static constexpr dlp_gemm_thread_info_t noThreadInfo{};
        const dlp_gemm_thread_info_t&           threads =
            (thread_info != nullptr) ? *thread_info : noThreadInfo;

        md_t num_threads = threads.num_threads;
        md_t ic_ways     = threads.ic_ways;
        md_t jc_ways     = threads.jc_ways;

        resolveWays(mr, nr, m, n, num_threads, ic_ways, jc_ways);

        if (thread_info != nullptr) {
            thread_info->num_threads = num_threads;
            thread_info->ic_ways     = ic_ways;
            thread_info->jc_ways     = jc_ways;
        }

        // qKI.bQuant.mode is dequantInKernel from the shared fill, which is
        // the s8s8-sym B-load path: the frame/pack widens nibbles first.
        // Opt into nibble loads only for GEMM with reordered B when each IC
        // way fits in one micro-tile (otherwise B would be widened once per
        // M-tile). VBMI and GFNI are a hard requirement of this backend, so
        // they are not rechecked here. GEMV-shaped m==1 / n==1 stay on
        // dequantInKernel: the GEMV generators do not load nibbles, and n==1
        // reorder is already an s8 column.
        const md_t mr_blks  = (m + mr - 1) / mr;
        const md_t m_per_ic = ((mr_blks + ic_ways - 1) / ic_ways) * mr;
        const bool use_in_kernel =
            (mtag_b == REORDERED) && (m > 1) && (n > 1) && (m_per_ic <= mr);

        if (use_in_kernel) {
            qKI.bQuant.mode = kernel_frame::opQuantMode::widenDequantInKernel;
        }

        return qKI;
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::quantKernelInfo getGemvQuantKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        [[maybe_unused]] md_t                           m,
        md_t                                            n,
        md_t                                            k,
        [[maybe_unused]] md_t                           rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        dlp_quant_op_t*                                 a_quant_op,
        dlp_quant_op_t*                                 b_quant_op,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        [[maybe_unused]] md_t                           mc_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        [[maybe_unused]] dlp_gemm_thread_info_t*        thread_info,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t blksz_set_mask) override final
    {
        if (!canGenerateKernelInfo || (a_quant_op == nullptr)
            || (b_quant_op == nullptr)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        if (!gemvDispatchGateHolds(k, kc_hint, mtag_b, a_quant_op, b_quant_op,
                                   c_downscale)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        md_t mr;
        md_t nr;
        md_t k_unroll;

        if (n == 1) {
            // Matches the MR the n == 1 branch of the s8s4 5-loop frame
            // hardcodes; the kernel reduces MR rows along K per group. The
            // reorder emits a tight s8 column here, so this branch sees no
            // nibbles at all and the widening site does not arise.
            mr       = 16;
            nr       = 1;
            k_unroll = 1;
        } else {
            // m == 1. The M=1 kernel bakes NR and KC into the generated code
            // and owns its own N-tile loop, so both must agree with what the
            // frame drives that loop with (lcntx->blksz.NR / .KC). Deriving
            // them from the hints rather than hardcoding keeps that contract
            // even if the block-size table changes.
            mr       = 1;
            nr       = nr_hint;
            k_unroll = 4;

            if ((nr <= 0) || ((nr % 16) != 0) || (nr > 64)) {
                return INVALID_GEMM_QUANT_KERNEL_INFO;
            }
        }

        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<int32_t>(alpha, beta, k,
                                                         kc_hint);

        // Invalid ISA, disable JIT kernel generation.
        auto kInstPref = resolveInstrPref();
        if (!kInstPref.has_value()) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        return gemmDEBackendUtils::checkPostOpsAndCreateQuantKernelInfo(
            mr, nr, 0, k_unroll, kc_hint, 0, alphaScalingType, betaScalingType,
            mtag_a, mtag_b, false, false, false, *kInstPref, c_downscale,
            k_dtype, rs_c, cs_c, metadata, a_quant_op, b_quant_op);
    }
};

// Shared WOQ bf16×{s4,u4} quant DE (s8s4-style ownership): chooses widen site,
// publishes the IC/JC split, and builds qKI without calling gemmBF16DEBackend.
// Pre-widen GEMM keeps table MR/NR (no skinny-N bump); pre-widen GEMV applies
// the classic BF16 gemv tiles. Codegen is the bf16s4 quant JIT (BF16 under the
// hood) registered in the WOQ datatype bucket. Group-aligned kc_hint is always
// used. MC for the widen-site rule comes in as mc_hint (from the caller's
// cntx).
class gemmQuantBf16WoqDEBackend final : public iQuantDEBackend
{
    bool                                isAvx512;
    bool                                isAvx512Bf16;
    kernel_frame::kernelInstrPreference eKernelInstPref;
    bool                                canGenerateKernelInfo;

    // Match dlp_gemm_bf16bf16f32of32_get_threading / gemmBF16DEBackend so the
    // split published here is the one the OpenMP decorator will honour.
    DLP_ALWAYS_INLINE void adjustWays(md_t  mr,
                                      md_t  nr,
                                      md_t  m,
                                      md_t  n,
                                      md_t& nThreads,
                                      md_t& icWays,
                                      md_t& jcWays) const override final
    {
        const md_t mrBlks = (m + mr - 1) / mr;

        if (mrBlks >= icWays) {
            thread_partition::adjustIcJcWays(mr, nr, m, n, nThreads, icWays,
                                             jcWays);
        }

        if (utils::math::isPrime(nThreads)) {
            thread_partition::adjustForPrimeThreadCount(mr, nr, m, n, nThreads,
                                                        icWays, jcWays);
        }
    }

    DLP_ALWAYS_INLINE
    std::optional<kernel_frame::kernelInstrPreference> resolveInstrPref() const
    {
        if (eKernelInstPref != kernel_frame::kernelInstrPreference::none) {
            return eKernelInstPref;
        }
        if (isAvx512Bf16) {
            return kernel_frame::kernelInstrPreference::avx512_zmm_bf16_favour;
        }
        return std::nullopt;
    }

    DLP_ALWAYS_INLINE constexpr md_t getPrefetchDistance() const
    {
        // Same Zen5-tuned value as gemmBF16DEBackend.
        constexpr md_t prefetch_c_dist = 40;
        return prefetch_c_dist;
    }

    // Classic shape rule. MC from caller cntx hint.
    // u4 only: JIT-only ops (incl. GLU) force pre-widen — classic in-kernel
    // cannot serve them. s4 in-kernel JIT can, so it follows the shape rule.
    DLP_ALWAYS_INLINE bool choosePreWiden(
        kernel_frame::kernelDatatype k_dtype,
        md_t                         m,
        md_t                         n,
        md_t                         k,
        md_t                         mc,
        md_t                         icWays,
        md_t                         jcWays,
        const dlp_gemm_post_op*      metadata) const
    {
        const bool is_u4 =
            (k_dtype == kernel_frame::kernelDatatype::bf16u4f32of32)
            || (k_dtype == kernel_frame::kernelDatatype::bf16u4f32obf16);
        if (is_u4 && dlp_gemm_post_op_list_has_jit_only_op(metadata)) {
            return true;
        }

        const md_t MC   = mc;
        const md_t m_ic = m / icWays;
        const md_t n_jc = n / jcWays;

        if (m_ic < MC) {
            return false; // UNPACKED / in-kernel
        }

        constexpr md_t m_ic_panels  = 4;
        constexpr md_t n_jc_min     = 1024;
        constexpr md_t n_jc_max_mul = 10;
        constexpr md_t k_shallow    = 8;

        const bool fits_unpacked =
            (m_ic <= m_ic_panels * MC) && (n_jc >= n_jc_min)
            && (n_jc <= n_jc_max_mul * n_jc_min) && (k <= k_shallow);

        return !fits_unpacked; // PACK_KC / pre-widen when not fits_unpacked
    }

    DLP_ALWAYS_INLINE static void publishWays(
        dlp_gemm_thread_info_t* thread_info,
        md_t                    num_threads,
        md_t                    ic_ways,
        md_t                    jc_ways)
    {
        if (thread_info == nullptr) {
            return;
        }
        thread_info->num_threads = num_threads;
        thread_info->ic_ways     = ic_ways;
        thread_info->jc_ways     = jc_ways;
    }

    DLP_ALWAYS_INLINE kernel_frame::quantKernelInfo makePreWidenQKI(
        kernel_frame::kernelDatatype        k_dtype,
        md_t                                mr,
        md_t                                nr,
        md_t                                k_unroll,
        md_t                                kc_hint,
        md_t                                rs_c,
        md_t                                cs_c,
        void*                               alpha,
        void*                               beta,
        md_t                                k,
        AOCL_DLP_MEMORY_TAG                 mtag_a,
        AOCL_DLP_MEMORY_TAG                 mtag_b,
        dlp_gemm_post_op*                   metadata,
        dlp_quant_op_t*                     a_quant_op,
        dlp_quant_op_t*                     b_quant_op,
        md_t                                c_downscale,
        kernel_frame::kernelInstrPreference kInstPref,
        bool                                aliasMrSplit = false) const
    {
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<float>(alpha, beta, k, kc_hint);

        // Group-aligned kc_hint (pack/reorder layout); never BF16 GEMV's 4096.
        auto qKI = gemmDEBackendUtils::checkWoqAndCreateQuantKernelInfo(
            mr, nr, 0, k_unroll, kc_hint, getPrefetchDistance(),
            alphaScalingType, betaScalingType, mtag_a, mtag_b, false, false,
            false, kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata,
            a_quant_op, b_quant_op, /*skinnyN=*/false, aliasMrSplit);

        if ((qKI.base.mr <= 0) || (qKI.base.nr <= 0)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }
        qKI.bQuant.mode = kernel_frame::opQuantMode::ready;
        return qKI;
    }

    DLP_ALWAYS_INLINE kernel_frame::quantKernelInfo makeInKernelQKI(
        kernel_frame::kernelDatatype        k_dtype,
        md_t                                mr_hint,
        md_t                                nr_hint,
        md_t                                kc_hint,
        md_t                                rs_c,
        md_t                                cs_c,
        void*                               alpha,
        void*                               beta,
        md_t                                k,
        AOCL_DLP_MEMORY_TAG                 mtag_a,
        AOCL_DLP_MEMORY_TAG                 mtag_b,
        dlp_gemm_post_op*                   metadata,
        dlp_quant_op_t*                     a_quant_op,
        dlp_quant_op_t*                     b_quant_op,
        md_t                                c_downscale,
        kernel_frame::kernelInstrPreference kInstPref) const
    {
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<float>(alpha, beta, k, kc_hint);

        constexpr md_t k_unroll = 1;
        auto qKI = gemmDEBackendUtils::checkWoqAndCreateQuantKernelInfo(
            mr_hint, nr_hint, 0, k_unroll, kc_hint, 0, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, false, kInstPref,
            c_downscale, k_dtype, rs_c, cs_c, metadata, a_quant_op, b_quant_op);

        if ((qKI.base.mr <= 0) || (qKI.base.nr <= 0)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }
        qKI.bQuant.mode = kernel_frame::opQuantMode::widenDequantInKernel;
        return qKI;
    }

  public:
    gemmQuantBf16WoqDEBackend();
    ~gemmQuantBf16WoqDEBackend() override                       = default;
    gemmQuantBf16WoqDEBackend(const gemmQuantBf16WoqDEBackend&) = delete;
    gemmQuantBf16WoqDEBackend(gemmQuantBf16WoqDEBackend&&)      = delete;
    gemmQuantBf16WoqDEBackend& operator=(const gemmQuantBf16WoqDEBackend&) =
        delete;
    gemmQuantBf16WoqDEBackend& operator=(gemmQuantBf16WoqDEBackend&&) = delete;

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::quantKernelInfo getGemmQuantKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        md_t                                            m,
        md_t                                            n,
        md_t                                            k,
        [[maybe_unused]] md_t                           rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        dlp_quant_op_t*                                 a_quant_op,
        dlp_quant_op_t*                                 b_quant_op,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        md_t                                            mc_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        dlp_gemm_thread_info_t*                         thread_info,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t blksz_set_mask) override final
    {
        if (!canGenerateKernelInfo || (b_quant_op == nullptr)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        // No skinny-N MR bump: WOQ GEMM keeps the table tile (NR is also fixed
        // for REORDERED B without gemm_hints).
        const md_t mr = mr_hint;
        const md_t nr = nr_hint;

        static constexpr dlp_gemm_thread_info_t noThreadInfo{};
        const dlp_gemm_thread_info_t&           threads =
            (thread_info != nullptr) ? *thread_info : noThreadInfo;

        md_t num_threads = threads.num_threads;
        md_t ic_ways     = threads.ic_ways;
        md_t jc_ways     = threads.jc_ways;
        resolveWays(mr, nr, m, n, num_threads, ic_ways, jc_ways);
        publishWays(thread_info, num_threads, ic_ways, jc_ways);

        const bool pre_widen = choosePreWiden(k_dtype, m, n, k, mc_hint,
                                              ic_ways, jc_ways, metadata);

        auto kInstPref = resolveInstrPref();
        if (!kInstPref.has_value()) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        if (!pre_widen) {
            return makeInKernelQKI(k_dtype, mr_hint, nr_hint, kc_hint, rs_c,
                                   cs_c, alpha, beta, k, mtag_a, mtag_b,
                                   metadata, a_quant_op, b_quant_op,
                                   c_downscale, *kInstPref);
        }

        constexpr md_t k_unroll = 1;
        return makePreWidenQKI(k_dtype, mr, nr, k_unroll, kc_hint, rs_c, cs_c,
                               alpha, beta, k, mtag_a, mtag_b, metadata,
                               a_quant_op, b_quant_op, c_downscale, *kInstPref);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::quantKernelInfo getGemvQuantKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        md_t                                            m,
        md_t                                            n,
        md_t                                            k,
        md_t                                            rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        dlp_quant_op_t*                                 a_quant_op,
        dlp_quant_op_t*                                 b_quant_op,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        md_t                                            mc_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        dlp_gemm_thread_info_t*                         thread_info,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t blksz_set_mask) override final
    {
        if (!canGenerateKernelInfo || (b_quant_op == nullptr)) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        // Site choice first with table hints (same as GEMM). GEMV tiles apply
        // only if pre-widen is selected, matching pre-DE WOQ (no skinny GEMM).
        static constexpr dlp_gemm_thread_info_t noThreadInfo{};
        const dlp_gemm_thread_info_t&           threads =
            (thread_info != nullptr) ? *thread_info : noThreadInfo;

        md_t num_threads = threads.num_threads;
        md_t ic_ways     = threads.ic_ways;
        md_t jc_ways     = threads.jc_ways;
        resolveWays(mr_hint, nr_hint, m, n, num_threads, ic_ways, jc_ways);

        const bool pre_widen = choosePreWiden(k_dtype, m, n, k, mc_hint,
                                              ic_ways, jc_ways, metadata);

        auto kInstPref = resolveInstrPref();
        if (!kInstPref.has_value()) {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        if (!pre_widen) {
            publishWays(thread_info, num_threads, ic_ways, jc_ways);
            return makeInKernelQKI(k_dtype, mr_hint, nr_hint, kc_hint, rs_c,
                                   cs_c, alpha, beta, k, mtag_a, mtag_b,
                                   metadata, a_quant_op, b_quant_op,
                                   c_downscale, *kInstPref);
        }

        // Pre-widen GEMV tiles: match plain BF16 gemv (n==1 → 16x1; m==1 →
        // 1 x panel NR). Keep group-aligned kc_hint; do not take BF16's 4096.
        md_t mr           = mr_hint;
        md_t nr           = nr_hint;
        md_t k_unroll     = 1;
        bool aliasMrSplit = false;

        if (n == 1) {
            mr           = 16;
            nr           = 1;
            k_unroll     = 1;
            aliasMrSplit = (mtag_a == AOCL_DLP_MEMORY_TAG::UNPACKED)
                               ? alias_detection::shouldUseMrSplit(
                                     rs_a, sizeof(uint16_t), mr)
                               : false;
        } else if (m == 1) {
            mr       = 1;
            nr       = nr_hint; // reordered panel width (typically 64)
            k_unroll = 4;
        } else {
            return INVALID_GEMM_QUANT_KERNEL_INFO;
        }

        // Re-resolve and publish with the GEMV tile so decorator IC/JC and
        // blksz.MR (written from qKI) agree with the JIT.
        num_threads = threads.num_threads;
        ic_ways     = threads.ic_ways;
        jc_ways     = threads.jc_ways;
        resolveWays(mr, nr, m, n, num_threads, ic_ways, jc_ways);
        publishWays(thread_info, num_threads, ic_ways, jc_ways);

        return makePreWidenQKI(k_dtype, mr, nr, k_unroll, kc_hint, rs_c, cs_c,
                               alpha, beta, k, mtag_a, mtag_b, metadata,
                               a_quant_op, b_quant_op, c_downscale, *kInstPref,
                               aliasMrSplit);
    }
};

class gemmFP16DEBackend final : public iDEBackend
{
    bool                                isAvx512;
    bool                                isAvx512FP16;
    kernel_frame::kernelInstrPreference eKernelInstPref;
    bool                                canGenerateKernelInfo;

    DLP_ALWAYS_INLINE constexpr md_t getPrefetchDistance()
    {
        // Setting prefetch distance for FP16, can be tuned per architecture
        constexpr md_t prefetch_c_dist = 0;
        return prefetch_c_dist;
    }

  public:
    gemmFP16DEBackend();
    ~gemmFP16DEBackend()                                   = default;
    gemmFP16DEBackend(const gemmFP16DEBackend&)            = delete;
    gemmFP16DEBackend(gemmFP16DEBackend&&)                 = delete;
    gemmFP16DEBackend& operator=(const gemmFP16DEBackend&) = delete;
    gemmFP16DEBackend& operator=(gemmFP16DEBackend&&)      = delete;

    std::optional<dlp::kernel_frame::kernelInfo> getKernelInfoForInput(
        iDEInput* in) override;

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemvKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        md_t                                            m,
        md_t                                            n,
        md_t                                            k,
        [[maybe_unused]] md_t                           rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t                           blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        // FP16 uses float16 for alpha/beta scaling
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<dlp::float16>(alpha, beta, k,
                                                              kc_hint);

        md_t mr              = mr_hint;
        md_t nr              = nr_hint;
        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = getPrefetchDistance();
        bool anyKOpsOrder    = false;

        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        if (n == 1) {
            // GEMV N=1: y = A * x (M x K matrix * K x 1 vector)
            // MR = 16 for FP16 (16 rows processed at once)
            mr       = 16;
            nr       = 1;
            k_unroll = 1;
        } else if (m == 1) {
            // GEMV M=1: y = x * B (1 x K vector * K x N matrix)
            // NR = 128 for FP16 (4 ZMMs of 32 FP16 elements each)
            mr       = 1;
            nr       = 128;
            k_unroll = 4;
        } else {
            return INVALID_KERNEL_INFO;
        }

        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemmKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        [[maybe_unused]] md_t                           m,
        [[maybe_unused]] md_t                           n,
        md_t                                            k,
        [[maybe_unused]] md_t                           rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        [[maybe_unused]] dlp_gemm_thread_info_t*        thread_info,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t                           blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        if ((mr_hint <= 1) || (nr_hint <= 1)) {
            // Invalid MR/NR hints for GEMM, these hints should only be used
            // in GEMV path. The generators are hard set to only generate
            // GEMV kernels for MR/NR <= 1.
            return INVALID_KERNEL_INFO;
        }

        // FP16 uses float16 for alpha/beta scaling
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<dlp::float16>(alpha, beta, k,
                                                              kc_hint);

        md_t mr              = mr_hint;
        md_t nr              = nr_hint;
        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = getPrefetchDistance();
        bool anyKOpsOrder    = false;

        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata);
    }
};

/**
 * @brief Decision engine backend for F32×FP16→F32 mixed-precision GEMM
 *
 * Uses vcvtph2ps (F16C) for FP16→F32 conversion + vfmadd231ps for F32 FMA.
 * Requires AVX-512F + AVX-512BW only (NOT avx512fp16).
 * Alpha/beta are F32, accumulation is F32.
 */
class gemmF32FP16DEBackend final : public iDEBackend
{
    bool                                isAvx512;
    kernel_frame::kernelInstrPreference eKernelInstPref;
    bool                                canGenerateKernelInfo;

    DLP_ALWAYS_INLINE constexpr md_t getPrefetchDistance()
    {
        constexpr md_t prefetch_c_dist = 0;
        return prefetch_c_dist;
    }

  public:
    gemmF32FP16DEBackend();
    ~gemmF32FP16DEBackend()                                      = default;
    gemmF32FP16DEBackend(const gemmF32FP16DEBackend&)            = delete;
    gemmF32FP16DEBackend(gemmF32FP16DEBackend&&)                 = delete;
    gemmF32FP16DEBackend& operator=(const gemmF32FP16DEBackend&) = delete;
    gemmF32FP16DEBackend& operator=(gemmF32FP16DEBackend&&)      = delete;

    std::optional<dlp::kernel_frame::kernelInfo> getKernelInfoForInput(
        iDEInput* in) override;

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemvKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        md_t                                            m,
        md_t                                            n,
        md_t                                            k,
        [[maybe_unused]] md_t                           rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t                           blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        // F32×FP16 uses float for alpha/beta scaling
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<float>(alpha, beta, k, kc_hint);

        md_t mr              = mr_hint;
        md_t nr              = nr_hint;
        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = getPrefetchDistance();
        bool anyKOpsOrder    = false;

        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        if (n == 1) {
            // GEMV N=1: y = A * x (M×K F32 × K×1 FP16 = M×1 F32)
            // MR = 16 for F32×FP16 (16 rows processed at once)
            mr       = 16;
            nr       = 1;
            k_unroll = 1;
        } else if (m == 1) {
            // GEMV M=1: y = x * B (1×K F32 × K×N FP16 = 1×N F32)
            // NR = 64 for F32×FP16 (4 ZMMs of 16 F32 elements each)
            mr       = 1;
            nr       = 64;
            k_unroll = 4;
        } else {
            return INVALID_KERNEL_INFO;
        }

        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata);
    }

    DLP_ALWAYS_INLINE
    dlp::kernel_frame::kernelInfo getGemmKernelInfoForInputFastPath(
        dlp::kernel_frame::kernelDatatype               k_dtype,
        [[maybe_unused]] md_t                           m,
        [[maybe_unused]] md_t                           n,
        md_t                                            k,
        [[maybe_unused]] md_t                           rs_a,
        [[maybe_unused]] md_t                           cs_a,
        [[maybe_unused]] md_t                           rs_b,
        [[maybe_unused]] md_t                           cs_b,
        md_t                                            rs_c,
        md_t                                            cs_c,
        void*                                           alpha,
        void*                                           beta,
        AOCL_DLP_MEMORY_TAG                             mtag_a,
        AOCL_DLP_MEMORY_TAG                             mtag_b,
        dlp_gemm_post_op*                               metadata,
        md_t                                            mr_hint,
        md_t                                            nr_hint,
        md_t                                            kc_hint,
        md_t                                            c_downscale,
        [[maybe_unused]] dlp_gemm_thread_info_t*        thread_info,
        [[maybe_unused]] const dlp_gemm_kernel_hints_t* gemm_hints,
        [[maybe_unused]] md_t                           blksz_set_mask,
        [[maybe_unused]] bool rerouted_from_other_backend) override final
    {
        if (!canGenerateKernelInfo) {
            return INVALID_KERNEL_INFO;
        }

        if ((mr_hint <= 1) || (nr_hint <= 1)) {
            // Invalid MR/NR hints for GEMM, these hints should only be used
            // in GEMV path. The generators are hard set to only generate
            // GEMV kernels for MR/NR <= 1.
            return INVALID_KERNEL_INFO;
        }

        // F32×FP16 uses float for alpha/beta scaling
        kernel_frame::scalingType alphaScalingType;
        kernel_frame::scalingType betaScalingType;
        std::tie(alphaScalingType, betaScalingType) =
            gemmDEBackendUtils::getScalingTypes<float>(alpha, beta, k, kc_hint);

        md_t mr              = mr_hint;
        md_t nr              = nr_hint;
        md_t k_unroll        = 1;
        md_t kc              = kc_hint;
        md_t prefetch_c_dist = getPrefetchDistance();
        bool anyKOpsOrder    = false;

        kernel_frame::kernelInstrPreference kInstPref = eKernelInstPref;

        return gemmDEBackendUtils::checkPostOpsAndCreateKernelInfo(
            mr, nr, 0, k_unroll, kc, prefetch_c_dist, alphaScalingType,
            betaScalingType, mtag_a, mtag_b, false, false, anyKOpsOrder,
            kInstPref, c_downscale, k_dtype, rs_c, cs_c, metadata);
    }
};

} // namespace dlp::de
