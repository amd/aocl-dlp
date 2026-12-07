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

#include <cctype>
#include <memory>

#include "arch_utils/arch_config_manager.hh"
#include "cpu_utils/cpu_features.hh"
#include "decision_engine/de_backend.hh"
#include "env_utils/env_var_manager.hh"
#include "kernel_frame/kernel_frame_base.hh"
#include "utils/ctype_utils.hh"

namespace dlp::de {

gemmF32DEBackend::gemmF32DEBackend()
    : isAvx512(false)
    , isAvx2(false)
    , canGenerateKernelInfo(true)
    , canGeneratePackBKernelInfo(true)
{
    // Use this eKernelInstPref to generate kernelInfo for the 32 Ymm register
    // based f32 kernel generation.
    eKernelInstPref = dlp::env_utils::EnvironmentVariableManager::getInstance()
                          .getKernelInstructionPreferenceFromEnv(
                              "AOCL_DLP_ENABLE_INSTRUCTIONS");

    isAvx512 = arch_utils::archConfigManager::getInstance()
                   .isAvx512SupportedByConfiguredArch();
    bool isActualAvx512 =
        arch_utils::archConfigManager::getInstance().isAvx512SupportedByArch();

    // isAvx2 is only checked for and set to true if machine is guaranteed/
    // configured to not support Avx512 isa.
    if (!isAvx512) {
        isAvx2 = arch_utils::archConfigManager::getInstance()
                     .isAvx2Fma3SupportedByConfiguredArch();
    }

    // This needs to be downgraded if the actual cpu is avx512 but is
    // downgraded via using AOCL_DLP_ENABLE_INSTRUCTIONS.
    numRegisters = cpu_utils::cpuFeaturesInstance().getNumVectorRegisters();
    numVectorMaskRegisters =
        cpu_utils::cpuFeaturesInstance().getNumVectorMaskRegisters();

    // Checking if underlying architecture supports AVX512, and if thisArch
    // (configured architecture) demands a different ISA not as part of the
    // default codepath.
    if (!isAvx512) {
        if (isAvx2) {
            if (isActualAvx512) {
                // The underlying machine supports avx512, but the arch is
                // configured as avx2. In that case the previously queried
                // register details will be invalid since those would be based
                // on avx512 support. We need to downgrade the register
                // details to reflect the configured avx2 support.
                numRegisters           = numRegisters / 2;
                numVectorMaskRegisters = 0; // No mask registers in avx2
            }

            if ((eKernelInstPref
                 != dlp::kernel_frame::kernelInstrPreference::avx2_xmm_favour)
                && (eKernelInstPref
                    != dlp::kernel_frame::kernelInstrPreference::
                        avx2_ymm_favour)
                && (eKernelInstPref
                    != dlp::kernel_frame::kernelInstrPreference::none)) {
                eKernelInstPref =
                    dlp::kernel_frame::kernelInstrPreference::none;
            }
        } else {
            canGenerateKernelInfo      = false;
            canGeneratePackBKernelInfo = false;
        }
    }
}

std::optional<kernel_frame::kernelInfo>
gemmF32DEBackend::getKernelInfoForInput(iDEInput* in)
{
    auto gemmIn = static_cast<gemmDEInput*>(in);
    if (gemmIn == nullptr) {
        return std::nullopt;
    }

    if (!canGenerateKernelInfo) {
        return std::nullopt;
    }

    kernel_frame::kernelInfo kI;
    if (gemmIn->m == 1 || gemmIn->n == 1) {
        kI = getGemvKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->gemm_hints,
            gemmIn->blksz_set_mask, false);
    } else {
        kI = getGemmKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->thread_info,
            gemmIn->gemm_hints, gemmIn->blksz_set_mask, false);
    }

    if ((kI.mr <= 0) || (kI.nr <= 0)) {
        return std::nullopt;
    } else {
        return std::make_optional(kI);
    }
}

gemmBF16DEBackend::gemmBF16DEBackend()
    : isAvx512(false)
    , isAvx2(false)
    , isAvx512Bf16(false)
    , eKernelInstPref(kernel_frame::kernelInstrPreference::none)
    , canGenerateKernelInfo(true)
    , f32Backend(nullptr)
    , isAnalyticalShapeModelArch(false)
    , coresPerCCD(0)
    , l3BytesPerCCD(0)
{
    // Check for AVX512_BF16 support using the archConfigManager.
    // If it doesn't exist, we reroute to use the F32 JIT path.
    // Env variable standard :
    // On machines that support AVX512BF16, we use the BF16 path only
    // when the environment variable('AOCL_DLP_ENABLE_INSTRUCTIONS') is NOT
    // set to AVX2(or it's alternative, like ZEN3, ZEN2 or ZEN). This is the
    // standard that the legacy code enforces. NOTE : Downscaling support on F32
    // JIT exists on it's AVX2 code-path
    //        Thus, when rerouting, we have to reroute only on machines that
    //        supports AVX2 exclusively(without any AVX512 support).
    eKernelInstPref = dlp::env_utils::EnvironmentVariableManager::getInstance()
                          .getKernelInstructionPreferenceFromEnv(
                              "AOCL_DLP_ENABLE_INSTRUCTIONS");

    const auto& archMgr = arch_utils::archConfigManager::getInstance();

    isAvx512Bf16 = archMgr.isAvx512Bf16SupportedByConfiguredArch();
    isAvx512     = archMgr.isAvx512SupportedByConfiguredArch();
    isAvx2       = archMgr.isAvx2Fma3SupportedByConfiguredArch();

    if (!isAvx512Bf16) {
        // Instantiate the F32 DE Backend for rerouting to F32 JIT
        // for any machine without AVX512BF16 support
        // where kernel instruction would be set to avx512_zmm_favour
        f32Backend = std::make_unique<gemmF32DEBackend>();
    } else {
        // In this branch, the configured arch will support AVX512BF16
        // (machine has it and env did not downgrade below it), so we
        // generate AVX512BF16 JIT kernels.
        // kernel instruction preference is set avx512_zmm_bf16_favour when
        // underlying machine has avx512_bf16 support
        eKernelInstPref =
            kernel_frame::kernelInstrPreference::avx512_zmm_bf16_favour;
    }

    // The tiles are tuned for the Zen5 cache hierarchy and the AVX512-BF16
    // microkernels. The same model is enabled on Zen6. Resolved here to keep
    // the per-call check a boolean load.
    isAnalyticalShapeModelArch = isAvx512Bf16
                                 && (archMgr.isZen5SimilarConfiguredArch()
                                     || archMgr.isZen6SimilarConfiguredArch());

    // Topology for the streaming-B rule, read once because CPUID cannot sit on
    // a per-call path. The last level is asked for by number and as unified,
    // which is what an L3 is. getCacheSize reports one cache instance, so it
    // gives the capacity behind a single compute die, which is what pairs with
    // that die's core count. Both stay zero unless the whole chain succeeded,
    // and isBStreamBound treats a zero as "do not fire".
    auto&         cpuFeatures = dlp::cpu_utils::cpuFeatures::instance();
    const int32_t cacheLevels = cpuFeatures.getNumCacheLevels();
    const int32_t coresPerDie = cpuFeatures.getNumCoresPerComputeDie();

    if ((cacheLevels > 0) && (coresPerDie > 0)) {
        const int64_t llcBytes = cpuFeatures.getCacheSize(
            cacheLevels, dlp::cpu_utils::cacheType::unified);

        if (llcBytes > 0) {
            coresPerCCD   = static_cast<md_t>(coresPerDie);
            l3BytesPerCCD = static_cast<md_t>(llcBytes);
        }
    }
}

std::optional<kernel_frame::kernelInfo>
gemmBF16DEBackend::getKernelInfoForInput(iDEInput* in)
{
    auto gemmIn = static_cast<gemmDEInput*>(in);
    if (gemmIn == nullptr) {
        return std::nullopt;
    }

    if (!canGenerateKernelInfo) {
        return std::nullopt;
    }

    // Only gemv n=1 supported in BF16 JIT path for now.
    kernel_frame::kernelInfo kI;
    if (gemmIn->m == 1 || gemmIn->n == 1) {
        kI = getGemvKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->gemm_hints,
            gemmIn->blksz_set_mask, false);
    } else {
        kI = getGemmKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->thread_info,
            gemmIn->gemm_hints, gemmIn->blksz_set_mask, false);
    }

    if ((kI.mr <= 0) || (kI.nr <= 0)) {
        return std::nullopt;
    } else {
        return std::make_optional(kI);
    }
}

gemmU8S8DEBackend::gemmU8S8DEBackend()
    : isAvx512(false)
    , isAvx2(false)
    , isAvx512Vnni(false)
    , eKernelInstPref(kernel_frame::kernelInstrPreference::none)
    , canGenerateKernelInfo(true)
{
    // Use this eKernelInstPref to generate kernelInfo for kernel generation.
    eKernelInstPref = dlp::env_utils::EnvironmentVariableManager::getInstance()
                          .getKernelInstructionPreferenceFromEnv(
                              "AOCL_DLP_ENABLE_INSTRUCTIONS");

    isAvx512 =
        arch_utils::archConfigManager::getInstance().isAvx512SupportedByArch();

    // Check for VNNI support (required for u8s8 kernels)
    isAvx512Vnni = cpu_utils::cpuFeaturesInstance().hasFeature(
        cpu_utils::isaFeature::avx512vnni);

    // If VNNI is not supported, we cannot generate kernel info.
    if (!isAvx512Vnni) {
        canGenerateKernelInfo = false;
    }

    // The initial INT8 shape-model candidate is the shipped Zen5 tile. Keep
    // the architecture fence explicit so later candidate additions require
    // measurements before affecting another microarchitecture.
    isAnalyticalShapeModelArch = arch_utils::archConfigManager::getInstance()
                                     .isAvx512VnniSupportedByConfiguredArch()
                                 && arch_utils::archConfigManager::getInstance()
                                        .isZen5SimilarConfiguredArch();
}

std::optional<kernel_frame::kernelInfo>
gemmU8S8DEBackend::getKernelInfoForInput(iDEInput* in)
{
    auto gemmIn = static_cast<gemmDEInput*>(in);
    if (gemmIn == nullptr) {
        return std::nullopt;
    }

    if (!canGenerateKernelInfo) {
        return std::nullopt;
    }

    kernel_frame::kernelInfo kI;
    if (gemmIn->m == 1 || gemmIn->n == 1) {
        kI = getGemvKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->gemm_hints,
            gemmIn->blksz_set_mask, false);
    } else {
        kI = getGemmKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->thread_info,
            gemmIn->gemm_hints, gemmIn->blksz_set_mask, false);
    }

    if ((kI.mr <= 0) || (kI.nr <= 0)) {
        return std::nullopt;
    } else {
        return std::make_optional(kI);
    }
}

gemmS8DEBackend::gemmS8DEBackend()
    : isAvx512(false)
    , isAvx2(false)
    , isAvx512Vnni(false)
    , eKernelInstPref(kernel_frame::kernelInstrPreference::none)
    , canGenerateKernelInfo(true)
{
    // Use this eKernelInstPref to generate kernelInfo for kernel generation.
    eKernelInstPref = dlp::env_utils::EnvironmentVariableManager::getInstance()
                          .getKernelInstructionPreferenceFromEnv(
                              "AOCL_DLP_ENABLE_INSTRUCTIONS");

    // Check for AVX512 support
    isAvx512 =
        arch_utils::archConfigManager::getInstance().isAvx512SupportedByArch();

    // Check for VNNI support, required for all s8 kernels
    isAvx512Vnni = cpu_utils::cpuFeaturesInstance().hasFeature(
        cpu_utils::isaFeature::avx512vnni);

    // If VNNI is unsupported, kernel info cannot be generated.
    if (!isAvx512Vnni) {
        canGenerateKernelInfo = false;
    }

    // Keep S8S8 under the same measured architecture fence as U8S8. Its
    // eventual candidate set will be narrower because column-sum accumulation
    // consumes additional registers.
    isAnalyticalShapeModelArch = arch_utils::archConfigManager::getInstance()
                                     .isAvx512VnniSupportedByConfiguredArch()
                                 && arch_utils::archConfigManager::getInstance()
                                        .isZen5SimilarConfiguredArch();
}

std::optional<kernel_frame::kernelInfo>
gemmS8DEBackend::getKernelInfoForInput(iDEInput* in)
{
    auto gemmIn = static_cast<gemmDEInput*>(in);
    if (gemmIn == nullptr) {
        return std::nullopt;
    }

    if (!canGenerateKernelInfo) {
        return std::nullopt;
    }

    kernel_frame::kernelInfo kI;
    if (gemmIn->m == 1 || gemmIn->n == 1) {
        kI = getGemvKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->gemm_hints,
            gemmIn->blksz_set_mask, false);
    } else {
        kI = getGemmKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->thread_info,
            gemmIn->gemm_hints, gemmIn->blksz_set_mask, false);
    }

    if ((kI.mr <= 0) || (kI.nr <= 0)) {
        return std::nullopt;
    } else {
        return std::make_optional(kI);
    }
}

void
gemmDEBackendUtils::setKernelOps(
    kernel_frame::kernelOpsMetaData*              metaData,
    dlp_gemm_post_op*                             post_op,
    [[maybe_unused]] kernel_frame::kernelDatatype k_dtype)
{
    kernel_frame::kernelOps kOpsType = kernel_frame::kernelOps::invalid;
    switch (post_op->op_code) {
        case POST_OPS_BIAS: {
            metaData->type           = kernel_frame::kernelOps::bias;
            metaData->paramStorageDt = utils::getStorageDtFromAoclStorageType(
                static_cast<DLP_TYPE>(post_op->stor_type));
            char storFormatC =
                std::tolower(*(static_cast<char*>(post_op->op_args2)));
            metaData->cMatFormat = (storFormatC == 'c')
                                       ? kernel_frame::storageFormat::colMajor
                                       : kernel_frame::storageFormat::rowMajor;
            if (post_op->op_args3 != nullptr) {
                md_t bias_len     = *static_cast<md_t*>(post_op->op_args3);
                metaData->biasDim = (bias_len == 1)
                                        ? kernel_frame::ParamDim::Scalar
                                        : kernel_frame::ParamDim::PerN;
            }
            // Dequantization support for BIAS
            if (post_op->scale_factor != nullptr) {
                metaData->scaleFactorDt =
                    utils::getStorageDtFromAoclStorageType(
                        static_cast<DLP_TYPE>(post_op->sf_stor_type));
                metaData->sfDim = (post_op->scale_factor_len == 1)
                                      ? kernel_frame::ParamDim::Scalar
                                      : kernel_frame::ParamDim::PerN;
            }

            if (post_op->bias_zp != nullptr) {
                metaData->zeroPointDt = utils::getStorageDtFromAoclStorageType(
                    static_cast<DLP_TYPE>(post_op->zp_stor_type));
                metaData->zpDim = (post_op->bias_zp_len == 1)
                                      ? kernel_frame::ParamDim::Scalar
                                      : kernel_frame::ParamDim::PerN;
            }
            break;
        }
        case POST_OPS_RELU:
            metaData->type = kernel_frame::kernelOps::relu;
            break;
        case POST_OPS_RELU_SCALE:
            metaData->type           = kernel_frame::kernelOps::reluScale;
            metaData->paramStorageDt = utils::getStorageDtFromAoclStorageType(
                static_cast<DLP_TYPE>(post_op->stor_type));
            break;
        case POST_OPS_GELU_TANH:
            metaData->type = kernel_frame::kernelOps::geluTanh;
            break;
        case POST_OPS_GELU_ERF:
            metaData->type = kernel_frame::kernelOps::geluErf;
            break;
        case POST_OPS_CLIP:
            metaData->type           = kernel_frame::kernelOps::clip;
            metaData->paramStorageDt = utils::getStorageDtFromAoclStorageType(
                static_cast<DLP_TYPE>(post_op->stor_type));
            break;
        case POST_OPS_SWISH: {
            metaData->type           = kernel_frame::kernelOps::swish;
            metaData->paramStorageDt = utils::getStorageDtFromAoclStorageType(
                static_cast<DLP_TYPE>(post_op->stor_type));
            break;
        }
        case POST_OPS_TANH:
            metaData->type = kernel_frame::kernelOps::tanh;
            break;
        case POST_OPS_SIGMOID:
            metaData->type = kernel_frame::kernelOps::sigmoid;
            break;
        case POST_OPS_MISH:
            metaData->type = kernel_frame::kernelOps::mish;
            break;
        case POST_OPS_GATED_SWIGLU: {
            metaData->type = kernel_frame::kernelOps::gatedSwiglu;
            // Layout signal ('r'/'c') is carried in op_args2 (see
            // dlp_gemm_post_ops.c). Both layouts are supported: the JIT compute
            // de-interleaves gate/up along SIMD lanes for row-major C and
            // across accumulator rows for column-major C (m/n swapped
            // upstream). The decoded cMatFormat selects that path and keys the
            // kernel cache.
            char storFormatC =
                (post_op->op_args2 != nullptr)
                    ? std::tolower(*(static_cast<char*>(post_op->op_args2)))
                    : 'r';
            metaData->cMatFormat = (storFormatC == 'c')
                                       ? kernel_frame::storageFormat::colMajor
                                       : kernel_frame::storageFormat::rowMajor;
            break; /* No scalars; paramStorageDt left at default. */
        }
        case POST_OPS_GATED_SWIGLU_AND_MUL: {
            metaData->type = kernel_frame::kernelOps::gatedSwigluAndMul;
            char storFormatC =
                (post_op->op_args2 != nullptr)
                    ? std::tolower(*(static_cast<char*>(post_op->op_args2)))
                    : 'r';
            metaData->cMatFormat = (storFormatC == 'c')
                                       ? kernel_frame::storageFormat::colMajor
                                       : kernel_frame::storageFormat::rowMajor;
            break; /* OAI constants baked into the kernel; no runtime scalars.
                    */
        }
        case POST_OPS_DOWNSCALE: {
            metaData->type = kernel_frame::kernelOps::downscale;
            char storFormatC =
                std::tolower(*(static_cast<char*>(post_op->op_args2)));
            metaData->cMatFormat = (storFormatC == 'c')
                                       ? kernel_frame::storageFormat::colMajor
                                       : kernel_frame::storageFormat::rowMajor;
            if (post_op->scale_factor != nullptr) {
                metaData->scaleFactorDt =
                    utils::getStorageDtFromAoclStorageType(
                        static_cast<DLP_TYPE>(post_op->sf_stor_type));
                // SCALE validator enforces (dim, len) coherence; Default
                // arm leaves sfDim at Invalid so any post-validator leakage
                // fails with badKernelInfo downstream.
                switch (post_op->scale_factor_dim) {
                    case DLP_PARAM_DIM_PER_TENSOR:
                        metaData->sfDim = kernel_frame::ParamDim::Scalar;
                        break;
                    case DLP_PARAM_DIM_PER_TOKEN:
                        metaData->sfDim = kernel_frame::ParamDim::PerM;
                        break;
                    case DLP_PARAM_DIM_PER_CHANNEL:
                        metaData->sfDim = kernel_frame::ParamDim::PerN;
                        break;
                    case DLP_PARAM_DIM_INVALID:
                    default:
                        break;
                }
            }
            // op_args3 is &zero_zp_len (a static 0) when no ZP is present;
            // only activate zpDim when zp_len > 0 to avoid emitting ZP code
            // with DataType::invalid, which causes JIT generation to fail.
            if (post_op->op_args3 != nullptr) {
                metaData->zeroPointDt = utils::getStorageDtFromAoclStorageType(
                    static_cast<DLP_TYPE>(post_op->zp_stor_type));
                md_t zp_len = *(static_cast<md_t*>(post_op->op_args3));
                if (zp_len > 0) {
                    metaData->zpDim = (zp_len == 1)
                                          ? kernel_frame::ParamDim::Scalar
                                          : kernel_frame::ParamDim::PerN;
                }
            }
            break;
        }
        case POST_OPS_MATRIX_ADD: {
            metaData->type           = kernel_frame::kernelOps::matAdd;
            metaData->paramStorageDt = utils::getStorageDtFromAoclStorageType(
                static_cast<DLP_TYPE>(post_op->stor_type));
            char storFormatC =
                std::tolower(*(static_cast<char*>(post_op->op_args2)));
            metaData->cMatFormat = (storFormatC == 'c')
                                       ? kernel_frame::storageFormat::colMajor
                                       : kernel_frame::storageFormat::rowMajor;
            if (post_op->scale_factor != nullptr) {
                metaData->scaleFactorDt =
                    utils::getStorageDtFromAoclStorageType(
                        static_cast<DLP_TYPE>(post_op->sf_stor_type));
                metaData->sfDim = (post_op->scale_factor_len == 1)
                                      ? kernel_frame::ParamDim::Scalar
                                      : kernel_frame::ParamDim::PerN;
            }
            break;
        }
        case POST_OPS_MATRIX_MUL: {
            metaData->type           = kernel_frame::kernelOps::matMul;
            metaData->paramStorageDt = utils::getStorageDtFromAoclStorageType(
                static_cast<DLP_TYPE>(post_op->stor_type));
            char storFormatC =
                std::tolower(*(static_cast<char*>(post_op->op_args2)));
            metaData->cMatFormat = (storFormatC == 'c')
                                       ? kernel_frame::storageFormat::colMajor
                                       : kernel_frame::storageFormat::rowMajor;
            if (post_op->scale_factor != nullptr) {
                metaData->scaleFactorDt =
                    utils::getStorageDtFromAoclStorageType(
                        static_cast<DLP_TYPE>(post_op->sf_stor_type));
                metaData->sfDim = (post_op->scale_factor_len == 1)
                                      ? kernel_frame::ParamDim::Scalar
                                      : kernel_frame::ParamDim::PerN;
            }
            break;
        }
        case POST_OPS_ADQUANTIZE: {
            // A-matrix dequantization: result = round((acc + b_col_sum * zp_A)
            // * inv_scale_A) Converts S32 accumulator back to original scale
            // after quantized GEMM.
            metaData->type = kernel_frame::kernelOps::aDQuantize;

            // A-dequantization uses per-row parameters
            metaData->cMatFormat = kernel_frame::storageFormat::rowMajor;

            // Extract inverse scale factor data type
            metaData->scaleFactorDt = utils::getStorageDtFromAoclStorageType(
                static_cast<DLP_TYPE>(post_op->sf_stor_type));
            metaData->sfDim = (post_op->scale_factor_len == 1)
                                  ? kernel_frame::ParamDim::Scalar
                                  : kernel_frame::ParamDim::PerM;

            // Extract zero-point data type and dimension.
            // op_args3 points to zero_point_len (never NULL — a static 0 is
            // used when zp is absent), so guard on zp_len > 0 to distinguish
            // "no ZP" (len == 0, stor_type == INVALID) from a real ZP vector.
            metaData->zeroPointDt = utils::getStorageDtFromAoclStorageType(
                static_cast<DLP_TYPE>(post_op->zp_stor_type));
            if (post_op->op_args3 != nullptr) {
                md_t zp_len = *(static_cast<md_t*>(post_op->op_args3));
                if (zp_len > 0) {
                    metaData->zpDim = (zp_len == 1)
                                          ? kernel_frame::ParamDim::Scalar
                                          : kernel_frame::ParamDim::PerM;
                }
            }
            break;
        }
        case POST_OPS_DISABLE:
            metaData->type = kernel_frame::kernelOps::invalid;
            break;
        default:
            metaData->type = kernel_frame::kernelOps::invalid;
            break;
    }
}
gemmFP16DEBackend::gemmFP16DEBackend()
    : isAvx512(false)
    , isAvx512FP16(false)
    , eKernelInstPref(kernel_frame::kernelInstrPreference::none)
    , canGenerateKernelInfo(true)
{
    // Check for AVX512-FP16 support (required for FP16 JIT kernels)
    isAvx512FP16 = cpu_utils::cpuFeaturesInstance().hasFeature(
        cpu_utils::isaFeature::avx512fp16);

    isAvx512 =
        arch_utils::archConfigManager::getInstance().isAvx512SupportedByArch();

    // FP16 JIT requires AVX512-FP16 support
    if (!isAvx512 || !isAvx512FP16) {
        canGenerateKernelInfo = false;
    } else {
        // Set to AVX512 ZMM preference for FP16
        eKernelInstPref =
            kernel_frame::kernelInstrPreference::avx512_zmm_favour;
    }
}

std::optional<kernel_frame::kernelInfo>
gemmFP16DEBackend::getKernelInfoForInput(iDEInput* in)
{
    auto gemmIn = static_cast<gemmDEInput*>(in);
    if (gemmIn == nullptr) {
        return std::nullopt;
    }

    if (!canGenerateKernelInfo) {
        return std::nullopt;
    }

    kernel_frame::kernelInfo kI;
    if (gemmIn->m == 1 || gemmIn->n == 1) {
        kI = getGemvKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->gemm_hints,
            gemmIn->blksz_set_mask, false);
    } else {
        kI = getGemmKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->thread_info,
            gemmIn->gemm_hints, gemmIn->blksz_set_mask, false);
    }

    if ((kI.mr <= 0) || (kI.nr <= 0)) {
        return std::nullopt;
    } else {
        return std::make_optional(kI);
    }
}

gemmF32FP16DEBackend::gemmF32FP16DEBackend()
    : isAvx512(false)
    , eKernelInstPref(kernel_frame::kernelInstrPreference::none)
    , canGenerateKernelInfo(true)
{
    isAvx512 =
        arch_utils::archConfigManager::getInstance().isAvx512SupportedByArch();

    // F32×FP16 only requires AVX-512F + AVX-512BW (for vcvtph2ps zmm)
    // Does NOT require avx512fp16 (that's for native FP16 arithmetic)
    if (!isAvx512) {
        canGenerateKernelInfo = false;
    } else {
        eKernelInstPref =
            kernel_frame::kernelInstrPreference::avx512_zmm_favour;
    }
}

std::optional<kernel_frame::kernelInfo>
gemmF32FP16DEBackend::getKernelInfoForInput(iDEInput* in)
{
    auto gemmIn = static_cast<gemmDEInput*>(in);
    if (gemmIn == nullptr) {
        return std::nullopt;
    }

    if (!canGenerateKernelInfo) {
        return std::nullopt;
    }

    kernel_frame::kernelInfo kI;
    if (gemmIn->m == 1 || gemmIn->n == 1) {
        kI = getGemvKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->gemm_hints,
            gemmIn->blksz_set_mask, false);
    } else {
        kI = getGemmKernelInfoForInputFastPath(
            gemmIn->k_dtype, gemmIn->m, gemmIn->n, gemmIn->k, gemmIn->rs_a,
            gemmIn->cs_a, gemmIn->rs_b, gemmIn->cs_b, gemmIn->rs_c,
            gemmIn->cs_c, gemmIn->alpha, gemmIn->beta, gemmIn->mtag_a,
            gemmIn->mtag_b, gemmIn->metadata, gemmIn->mr_hint, gemmIn->nr_hint,
            gemmIn->kc_hint, gemmIn->c_downscale, gemmIn->thread_info,
            gemmIn->gemm_hints, gemmIn->blksz_set_mask, false);
    }

    if ((kI.mr <= 0) || (kI.nr <= 0)) {
        return std::nullopt;
    } else {
        return std::make_optional(kI);
    }
}

quantS8FamilyDEBackendBase::quantS8FamilyDEBackendBase()
    : isAvx512(false)
    , isAvx2(false)
    , isAvx512Bf16(false)
    , isAvx512Vnni(false)
    , eKernelInstPref(kernel_frame::kernelInstrPreference::none)
    , canGenerateKernelInfo(true)
{
    // Use this eKernelInstPref to generate kernelInfo for kernel generation.
    eKernelInstPref = dlp::env_utils::EnvironmentVariableManager::getInstance()
                          .getKernelInstructionPreferenceFromEnv(
                              "AOCL_DLP_ENABLE_INSTRUCTIONS");

    // Check for AVX512 support
    isAvx512 =
        arch_utils::archConfigManager::getInstance().isAvx512SupportedByArch();

    // Check for VNNI support, required for all s8 kernels
    isAvx512Vnni = cpu_utils::cpuFeaturesInstance().hasFeature(
        cpu_utils::isaFeature::avx512vnni);

    // If either of AVX512 or VNNI is unsupported, kernel info
    // cannot be generated.
    if (!isAvx512 || !isAvx512Vnni) {
        canGenerateKernelInfo = false;
    }

    isAnalyticalShapeModelArch = arch_utils::archConfigManager::getInstance()
                                     .isAvx512VnniSupportedByConfiguredArch()
                                 && arch_utils::archConfigManager::getInstance()
                                        .isZen5SimilarConfiguredArch();
}

gemmQuantS8S4DEBackend::gemmQuantS8S4DEBackend()
    : quantS8FamilyDEBackendBase()
{
    // s8s4 widening needs AVX512-VBMI for vpmultishiftqb and GFNI for the
    // in-kernel affine. Both are required to generate any s8s4 kernel; the
    // site choice itself stays a shape decision. s8s8 does not take this
    // gate: Cascade Lake and Cooper Lake have VNNI and neither extension.
    static const std::vector<cpu_utils::isaFeature> nibbleWidenIsa{
        cpu_utils::isaFeature::avx512vbmi, cpu_utils::isaFeature::gfni
    };
    if (!cpu_utils::cpuFeaturesInstance().hasFeatures(nibbleWidenIsa)) {
        canGenerateKernelInfo = false;
    }
}

gemmQuantBf16WoqDEBackend::gemmQuantBf16WoqDEBackend()
    : isAvx512(false)
    , isAvx512Bf16(false)
    , eKernelInstPref(kernel_frame::kernelInstrPreference::none)
    , canGenerateKernelInfo(true)
{
    eKernelInstPref = dlp::env_utils::EnvironmentVariableManager::getInstance()
                          .getKernelInstructionPreferenceFromEnv(
                              "AOCL_DLP_ENABLE_INSTRUCTIONS");

    const auto& archMgr = arch_utils::archConfigManager::getInstance();
    isAvx512Bf16        = archMgr.isAvx512Bf16SupportedByConfiguredArch();
    isAvx512            = archMgr.isAvx512SupportedByConfiguredArch();

    // Public APIs gate nibble ISA per path (bf16s4/u4: VBMI+VL; s8s4:
    // dlp_cpuid_is_nibble_widen_supported = VBMI+GFNI). This DE only requires
    // configured AVX512-BF16. No AVX2/F32 reroute.
    if (isAvx512Bf16) {
        eKernelInstPref =
            kernel_frame::kernelInstrPreference::avx512_zmm_bf16_favour;
    } else {
        canGenerateKernelInfo = false;
    }
}

} // namespace dlp::de
