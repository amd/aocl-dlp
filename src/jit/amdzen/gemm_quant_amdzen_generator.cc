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

#include "gemm_quant_amdzen_generator.hh"

#include "aocl_dlp_config.h"

#include "bf16s4_gemm_generator.hh"
#include "cpu_utils/cpu_features.hh"
#include "jit_register/jit_register.hh"
#include "s8_gemm_quant_generator.hh"
#include "s8_gemv_quant_generator.hh"
#include "traits.hh"

namespace amdzen::gen {

jitAmdZenGemmQuant::jitAmdZenGemmQuant()
    // The s8s4 sym-quant datatypes share this generator: the frame widens the
    // compact s4 B panel to s8 before execute, so the emitted code is the
    // s8xs8 one. They exist as distinct datatypes so the DE frontend and the
    // kernel cache bucket can be selected per path.
    : mKernelDatatypes(
          { dlp::kernel_frame::kernelDatatype::s8s8s32of32_sym_quant,
            dlp::kernel_frame::kernelDatatype::s8s8s32obf16_sym_quant,
            dlp::kernel_frame::kernelDatatype::s8s4s32of32_sym_quant,
            dlp::kernel_frame::kernelDatatype::s8s4s32obf16_sym_quant })
    , mIsaFeaturesRequired({ dlp::cpu_utils::isaFeature::avx512vnni })
    , kType(utils::kernelInstrType::none)
    , numElemsPerReg(1) // Initialise to 1 to avoid div-by-zero.
{
    mIsaFeaturesRequired.push_back(dlp::cpu_utils::isaFeature::avx512f);
    mIsaFeaturesRequired.push_back(dlp::cpu_utils::isaFeature::avx512bw);
}

jitAmdZenGemmQuant::~jitAmdZenGemmQuant()
{
    codeGenerators.clear();
    for (auto& block : kernelCodeBlocks) {
        block = nullptr;
    }
}

int
jitAmdZenGemmQuant::getProcessBlockSize() const
{
    switch (kType) {
        case utils::kernelInstrType::avx512_zmm_32_reg:
            return static_cast<int>(NR);
        default:
            return 0;
    }
}

void
jitAmdZenGemmQuant::setGeneratorKernelMetaInfo(
    dlp::kernel_frame::kernelInstrPreference kInstPref)
{
    kType = utils::kernelInstrType::none;
    switch (kInstPref) {
        case dlp::kernel_frame::kernelInstrPreference::avx512_zmm_favour: {
            kType = utils::kernelInstrType::avx512_zmm_32_reg;
            numElemsPerReg =
                traits::ArchitectureTraits<
                    utils::kernelInstrType::avx512_zmm_32_reg>::regBytes
                / VNNI_CONST; // 4 int8s per VNNI dword.
            break;
        }

        default:
            break;
    }
}

dlp::jit::jitGeneratorError
jitAmdZenGemmQuant::generateAllKernels(
    const dlp::jit::gemmQuantJitGeneratorContext& jI)
{
    dlp::jit::jitGeneratorError err = dlp::jit::jitGeneratorError::error;

    const dlp::kernel_frame::quantKernelInfo& qKI = jI.kI;

    MR              = qKI.base.mr;
    NR              = qKI.base.nr;
    KC              = qKI.base.kc;
    K_UNROLL        = qKI.base.k_unroll;
    PREFETCH_C_DIST = qKI.base.prefetch_c_dist;
    c_downscale     = qKI.base.c_downscale;
    a_scale_type    = qKI.aQuant.scale.storeDt;
    b_scale_type    = qKI.bQuant.scale.storeDt;
    bNibblesInKernel =
        (qKI.bQuant.mode
         == dlp::kernel_frame::opQuantMode::widenDequantInKernel);

    setGeneratorKernelMetaInfo(qKI.base.kInstPref);

    int processBlockSize = getProcessBlockSize();
    if (processBlockSize <= 0) {
        return dlp::jit::jitGeneratorError::notSupported;
    }

    // GEMV-shaped keys (mr == 1 or nr == 1) come from the decision engine's
    // GEMV fast path. Each shape has its own variant matrix, so the three
    // constructions share only the code-block bookkeeping and the cleanup path.
    if (MR == 1) { // Quant GEMV M=1 kernel generation
        // One kernel per n_left value, indexed directly by n_left.
        numKernelVariants = NR;
        kernelCodeBlocks.resize(numKernelVariants);

        utils::gemvM1GeneratorParams baseParams(
            static_cast<int>(c_downscale), static_cast<int>(NR), 0,
            static_cast<int>(KC), static_cast<int>(K_UNROLL), qKI.base.mtag_b,
            /*nloop=*/true, /*kloop=*/true, /*nfringe=*/false, /*kfringe=*/true,
            dlp::kernel_frame::storageFormat::rowMajor,
            qKI.base.alphaScalingType, qKI.base.betaScalingType, kType);

        for (std::size_t ii = 0; ii < qKI.base.kOpsArrSize; ++ii) {
            baseParams.kernelOps.push_back(qKI.base.kOpsArr[ii]);
        }

        for (iter_t i = 0; i < NR; ++i) {
            utils::quantGemvM1GeneratorParams params(baseParams);

            params.base.N_LEFT      = static_cast<int>(i);
            params.base.N_LEFT_16   = static_cast<int>((i / 16) * 16);
            params.base.N_LEFT_LT16 = static_cast<int>(i % 16);
            params.base.nfringe     = (i != 0);

            params.aQuant = qKI.aQuant;
            params.bQuant = qKI.bQuant;

            std::unique_ptr<Xbyak::CodeGenerator> gen;
            switch (kType) {
                case utils::kernelInstrType::avx512_zmm_32_reg: {
                    auto g = std::make_unique<jitGEMVQuantM1<
                        utils::kernelInstrType::avx512_zmm_32_reg>>(
                        utils::JIT_KERNEL_SIZE);
                    err = g->generateKernel(params);
                    gen = std::move(g);
                    break;
                }
                default:
                    err = dlp::jit::jitGeneratorError::error;
                    break;
            }
            if (err != dlp::jit::jitGeneratorError::success) {
                goto cleanup;
            }

            // Readjust jump/branch targets after any AutoGrow reallocation.
            gen->ready();
            kernelCodeBlocks[i] =
                const_cast<void*>(static_cast<const void*>(gen->getCode()));
            codeGenerators.push_back(std::move(gen));

            // Variant 0 is the no-fringe kernel, so report the full NR for it
            // rather than a zero n_left, as the non-quant orchestrator does.
            int n_left_suf = (i != 0) ? static_cast<int>(i) : params.base.NR;
            DLP_ENABLE_JIT_DUMP_AND_MONITOR(
                kernelCodeBlocks[i], utils::JIT_KERNEL_SIZE,
                "jit_s8_gemv_quant_m1_kernel", 1, n_left_suf, false,
                static_cast<int>(i));
        }
    } else if (NR == 1) { // Quant GEMV N=1 kernel generation
        // Four kernels per m_left, indexed by
        // m_left * 4 + is_col_stored * 2 + is_m_loop.
        numKernelVariants = MR * 4;
        kernelCodeBlocks.resize(numKernelVariants);

        utils::gemvN1GeneratorParams baseParams(
            static_cast<int>(MR), 0, static_cast<int>(c_downscale),
            /*mloop=*/true, /*kloop=*/true, /*mfringe=*/false, /*kfringe=*/true,
            dlp::kernel_frame::storageFormat::rowMajor,
            qKI.base.alphaScalingType, qKI.base.betaScalingType, kType);

        for (std::size_t ii = 0; ii < qKI.base.kOpsArrSize; ++ii) {
            baseParams.kernelOps.push_back(qKI.base.kOpsArr[ii]);
        }

        for (iter_t m_left = 0; m_left < MR; ++m_left) {
            for (iter_t j = 0; j < 4; ++j) {
                utils::quantGemvN1GeneratorParams params(baseParams);

                params.base.M_LEFT  = static_cast<int>(m_left);
                params.base.mfringe = (m_left != 0);
                params.base.mloop   = ((j == 1) || (j == 3));
                params.base.yFormat =
                    ((j / 2) == 0) ? dlp::kernel_frame::storageFormat::rowMajor
                                   : dlp::kernel_frame::storageFormat::colMajor;

                params.aQuant = qKI.aQuant;
                params.bQuant = qKI.bQuant;

                std::unique_ptr<Xbyak::CodeGenerator> gen;
                switch (kType) {
                    case utils::kernelInstrType::avx512_zmm_32_reg: {
                        auto g = std::make_unique<jitGEMVQuantN1<
                            utils::kernelInstrType::avx512_zmm_32_reg>>(
                            utils::JIT_KERNEL_SIZE);
                        err = g->generateKernel(params);
                        gen = std::move(g);
                        break;
                    }
                    default:
                        err = dlp::jit::jitGeneratorError::error;
                        break;
                }
                if (err != dlp::jit::jitGeneratorError::success) {
                    goto cleanup;
                }

                // Readjust jump/branch targets after any AutoGrow
                // reallocation.
                gen->ready();
                kernelCodeBlocks[m_left * 4 + j] =
                    const_cast<void*>(static_cast<const void*>(gen->getCode()));
                codeGenerators.push_back(std::move(gen));

                // Dump file name is idx<n>_<name>_<MR>x<j>.bin, where j
                // identifies which of the four m_left configurations this is.
                int m_left_suf = (m_left != 0) ? static_cast<int>(m_left)
                                               : params.base.MR;
                DLP_ENABLE_JIT_DUMP_AND_MONITOR(
                    kernelCodeBlocks[m_left * 4 + j], utils::JIT_KERNEL_SIZE,
                    "jit_s8_gemv_quant_n1_kernel", m_left_suf,
                    static_cast<int>(j), false,
                    static_cast<int>(m_left * 4 + j));
            }
        }
    } else { // Quant GEMM kernel generation
        numNRVariants     = (processBlockSize / numElemsPerReg) + 1;
        numMRVariants     = MR;
        numKernelVariants = numMRVariants * numNRVariants;

        kernelCodeBlocks.resize(numKernelVariants);

        // Seed generatorParams (vanilla microkernel) from the composed base.
        utils::generatorParams baseParams(
            0, 0, static_cast<int>(qKI.base.k_unroll),
            static_cast<int>(PREFETCH_C_DIST), c_downscale, 1, false, false,
            false, qKI.base.alphaScalingType, qKI.base.betaScalingType, kType);

        // Carry the post-full-K ops (base.kOpsArr)
        for (std::size_t ii = 0; ii < qKI.base.kOpsArrSize; ++ii) {
            baseParams.kernelOps.push_back(qKI.base.kOpsArr[ii]);
        }

        for (iter_t mr = 0; mr < numMRVariants; mr++) {
            for (iter_t nr = 0; nr < numNRVariants; nr++) {
                utils::quantGeneratorParams params(baseParams);

                params.base.MR    = (mr == 0) ? MR : mr;
                params.base.mLoop = (mr == 0);

                params.base.NR      = nr * numElemsPerReg;
                params.base.useMask = (nr == 0);

                params.base.numMaskRegs = (params.base.useMask) ? 1 : 0;

                params.aQuant = qKI.aQuant;
                params.bQuant = qKI.bQuant;

                std::unique_ptr<Xbyak::CodeGenerator> gen;
                switch (kType) {
                    case utils::kernelInstrType::avx512_zmm_32_reg: {
                        auto g =
                            std::make_unique<GEMMcodeGenerator::jitGEMMQuant<
                                utils::kernelInstrType::avx512_zmm_32_reg>>(
                                utils::JIT_KERNEL_SIZE);
                        err = g->generateKernel(params);
                        gen = std::move(g);
                        break;
                    }
                    default:
                        err = dlp::jit::jitGeneratorError::error;
                        break;
                }
                if (err != dlp::jit::jitGeneratorError::success) {
                    goto cleanup;
                }

                // Readjust jump/branch targets after any AutoGrow
                // reallocation.
                gen->ready();
                kernelCodeBlocks[mr * numNRVariants + nr] =
                    const_cast<void*>(static_cast<const void*>(gen->getCode()));
                codeGenerators.push_back(std::move(gen));

                DLP_ENABLE_JIT_DUMP_AND_MONITOR(
                    kernelCodeBlocks[mr * numNRVariants + nr],
                    utils::JIT_KERNEL_SIZE, "jit_s8_gemm_quant_kernel",
                    params.base.MR, params.base.NR, false,
                    static_cast<int>(mr * numNRVariants + nr));
            }
        }
    }

    return dlp::jit::jitGeneratorError::success;

cleanup:
    codeGenerators.clear();
    for (auto& block : kernelCodeBlocks) {
        block = nullptr;
    }
    return err;
}

dlp::kernels::kernelError
jitAmdZenGemmQuant::executeKernel(dlp::kernels::kernelParams* _params)
{
    if (MR == 1) { // Quant GEMV M=1 kernel execution
        auto params = static_cast<dlp::kernels::gemvM1Params*>(_params);
        dlp::utils::objStateRestoreGuard<dlp_gemm_post_op_attr>
            kernelOpsAttrGuard(params->kernelOpsAttr);
        dlp::utils::objStateRestoreGuard<dlp_gemm_quant_op_attr>
            quantKernelOpsAttrGuard(params->quantKernelOpsAttr);

        md_t group_size = params->quantKernelOpsAttr->group_size;
        if ((group_size == 0) || (group_size > params->k)) {
            group_size = params->k; // defensive; the frame already normalises
        }
        if ((group_size == 0) || (KC == 0)) {
            return dlp::kernels::kernelError::error;
        }

        // The dispatch gate guarantees group_size divides both K and KC, so
        // groups never straddle a KC panel boundary and every group is exactly
        // group_size elements long.
        params->num_groups = params->k / group_size;
        params->group_start =
            params->quantKernelOpsAttr->grp_post_op_k / group_size;

        params->k_iter = params->k / KC;
        params->k_left = params->k % KC;

        params->groups_per_panel  = KC / group_size;
        params->groups_last_panel = params->k_left / group_size;

        // Per-group K decomposition: whole K_SUB_ITER blocks, then whole VNNI
        // dwords, then a masked sub-4 tail. The tail only occurs for a single
        // full-K group whose K is not a multiple of 4.
        const md_t kBlock       = VNNI_CONST * K_UNROLL;
        params->k_iter_sub_iter = group_size / kBlock;
        params->k_iter_sub_left = (group_size % kBlock) / VNNI_CONST;

        const md_t kTail = group_size % VNNI_CONST;
        params->is_k_odd = (kTail != 0) ? 1 : 0;
        params->kLeftmask =
            (kTail == 0) ? 0xF
                         : static_cast<uint16_t>(0xF >> (VNNI_CONST - kTail));

        // Packed k-extent of the trailing partial panel.
        params->psB = (params->k_left + VNNI_CONST - 1) & ~(VNNI_CONST - 1);

        params->n_iter      = params->n / NR;
        params->n_left      = params->n % NR;
        params->n_left_16   = (params->n_left / 16) * 16;
        params->n_left_lt16 = params->n_left % 16;

        md_t partialElems = params->n_left % numElemsPerReg;
        params->nmask_avx512 =
            (partialElems == 0)
                ? 0
                : static_cast<uint16_t>(0xFFFF
                                        >> (numElemsPerReg - partialElems));

        md_t ker_idx = params->n_left;

        utils::jit_gemv_m1_kernel kernel =
            reinterpret_cast<utils::jit_gemv_m1_kernel>(
                kernelCodeBlocks[ker_idx]);

        DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
        kernel(params);
    } else if (NR == 1) { // Quant GEMV N=1 kernel execution
        auto params = static_cast<dlp::kernels::gemvN1Params*>(_params);
        dlp::utils::objStateRestoreGuard<dlp_gemm_post_op_attr>
            kernelOpsAttrGuard(params->kernelOpsAttr);
        dlp::utils::objStateRestoreGuard<dlp_gemm_quant_op_attr>
            quantKernelOpsAttrGuard(params->quantKernelOpsAttr);

        // 64 int8 K elements per ZMM: 16 int32 lanes x 4 bytes per VNNI dword.
        const md_t kBlock = static_cast<md_t>(numElemsPerReg) * VNNI_CONST;

        md_t group_size = params->quantKernelOpsAttr->group_size;
        if ((group_size == 0) || (group_size > params->k)) {
            group_size = params->k; // defensive; the frame already normalises
        }
        if (group_size == 0) {
            return dlp::kernels::kernelError::error;
        }

        // The dispatch gate guarantees group_size divides K, so every group has
        // exactly group_size elements and one k_iter/k_left pair describes them
        // all.
        params->num_groups = params->k / group_size;
        params->group_start =
            params->quantKernelOpsAttr->grp_post_op_k / group_size;

        params->k_iter = group_size / kBlock;
        params->k_left = group_size % kBlock;

        params->m_iter = params->m / MR;
        params->m_left = params->m % MR;

        params->mmask_avx512 =
            (params->m_left == 0)
                ? 0
                : static_cast<uint16_t>(0xFFFF >> (MR - params->m_left));

        // Shifting by the full width is undefined, so the no-remainder case is
        // spelled out.
        params->kmask_i8_avx512 =
            (params->k_left == 0)
                ? 0xFFFFFFFFFFFFFFFFULL
                : (0xFFFFFFFFFFFFFFFFULL >> (kBlock - params->k_left));

        int is_m_loop     = (params->m_iter != 0);
        int is_col_stored = ((params->rsC) == 1);
        int ker_idx = ((params->m_left * 4) + (is_col_stored * 2) + is_m_loop);

        utils::jit_gemv_n1_kernel kernel =
            reinterpret_cast<utils::jit_gemv_n1_kernel>(
                kernelCodeBlocks[ker_idx]);

        DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
        kernel(params);
    } else { // Quant GEMM kernel execution
        auto params = static_cast<dlp::kernels::gemmParams*>(_params);
        dlp::utils::objStateRestoreGuard<dlp_gemm_post_op_attr>
            kernelOpsAttrGuard(params->kernelOpsAttr);
        dlp::utils::objStateRestoreGuard<dlp_gemm_quant_op_attr>
            quantKernelOpsAttrGuard(params->quantKernelOpsAttr);

        int processBlockSize = getProcessBlockSize();
        if (processBlockSize <= 0) {
            return dlp::kernels::kernelError::error;
        }
        const md_t bByteDiv = bNibblesInKernel ? 2 : 1;

        md_t mFullPieces    = params->m / MR;
        md_t mPartialPieces = params->m % MR;

        params->kIterBP   = params->k / (K_UNROLL * VNNI_CONST);
        params->kLeft     = params->k % (K_UNROLL * VNNI_CONST);
        params->kLeftIter = params->kLeft / VNNI_CONST;
        params->kLeftRem  = params->kLeft % VNNI_CONST;
        params->kLeftmask = (1 << params->kLeftRem) - 1;

        // Precompute grouped-quant loop counts
        md_t group_size = params->quantKernelOpsAttr->group_size;
        if (group_size == 0) {
            group_size = params->k; // defensive; frame already normalizes
        }
        params->nIter = (params->k + group_size - 1) / group_size; // num_groups
        params->nLeft = params->quantKernelOpsAttr->grp_post_op_k / group_size;
        params->kIterAP = group_size / VNNI_CONST;

        // Trailing group may be a partial K-remainder group when group_size
        // does not divide this tile's K. Its full-VNNI count is
        // floor(lastGroupK / 4); lastGroupK % 4 == k % 4 == kLeftRem, so
        // kLeftmask already covers its sub-4 tail (group_size is a multiple of
        // 4 for VNNI packing).
        md_t lastGroupK     = params->k - (params->nIter - 1) * group_size;
        params->kIterAPLast = lastGroupK / VNNI_CONST;

        int32_t* cPtr = static_cast<int32_t*>(params->c);
        int32_t* c_jr = cPtr;

        md_t n = params->n;

        params->psA = MR * params->psA;

        md_t og_post_op_c_i   = (params->kernelOpsAttr)->post_op_c_i;
        md_t og_grp_post_op_i = (params->quantKernelOpsAttr)->grp_post_op_i;

        md_t fringe_row_offset = mFullPieces * MR;

        md_t nBlockSize  = (n >= processBlockSize) ? processBlockSize : n;
        md_t nFullpieces = nBlockSize / numElemsPerReg;
        md_t nRemainder  = nBlockSize % numElemsPerReg;

        int8_t* aPtr = static_cast<int8_t*>(params->a);

        if (nFullpieces > 0) {
            md_t elementsToProcess = nFullpieces * numElemsPerReg;
            // Packed INT8 B is consecutive 64-byte VNNI ZMMs per 16-n block.
            // After loading nFullpieces ZMMs, advance one K-quad by
            // nFullpieces * 16 n * VNNI_CONST bytes. The previous
            // (nFullpieces * rsB) / VNNI_CONST form equals that only when
            // rsB == NR * VNNI_CONST and NR == 64 (the classic packer).
            // bByteDiv halves it for nibble-packed B, whose k-quad is half as
            // wide; the product is a multiple of 64, so the division is exact.
            params->rsB = nFullpieces * numElemsPerReg * VNNI_CONST / bByteDiv;

            params->a = aPtr;
            params->c = c_jr;
            params->n = elementsToProcess;

            md_t kernel_n_idx = nFullpieces;
            if (params->m >= MR) {
                params->mIter             = mFullPieces;
                int               ker_idx = 0 * numNRVariants + kernel_n_idx;
                utils::jit_kernel kernel  = reinterpret_cast<utils::jit_kernel>(
                    kernelCodeBlocks[ker_idx]);

                DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
                kernel(params);
            }
            if (mPartialPieces) {
                (params->a) = (int8_t*)(params->a) + mFullPieces * params->psA;
                (params->c) = utils::offsetOrNull(
                    (int32_t*)(params->c), mFullPieces * MR * params->rsC);
                (params->quantKernelOpsAttr)->grp_post_op_i =
                    og_grp_post_op_i + fringe_row_offset;
                (params->kernelOpsAttr)->post_op_c_i =
                    og_post_op_c_i + fringe_row_offset;
                int ker_idx = mPartialPieces * numNRVariants + kernel_n_idx;
                utils::jit_kernel kernel = reinterpret_cast<utils::jit_kernel>(
                    kernelCodeBlocks[ker_idx]);

                DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
                kernel(params);
                (params->quantKernelOpsAttr)->grp_post_op_i = og_grp_post_op_i;
            }

            md_t k_updated =
                ((params->k + VNNI_CONST - 1) / VNNI_CONST) * VNNI_CONST;
            params->b =
                (int8_t*)(params->b) + elementsToProcess * k_updated / bByteDiv;

            c_jr = utils::offsetOrNull(c_jr, elementsToProcess);
            (params->kernelOpsAttr)->post_op_c_j += elementsToProcess;
            (params->kernelOpsAttr)->b_sum_offset += nFullpieces * 16;
            (params->kernelOpsAttr)->post_op_c_i = og_post_op_c_i;
            // grp_post_op_j is the column base the kernel adds to
            // b_scale_factor, so it advances with the tile split just like
            // post_op_c_j and b_sum_offset. Without this the masked remainder
            // below would re-read the B scales of this tile's leading columns.
            (params->quantKernelOpsAttr)->grp_post_op_j += elementsToProcess;

            n -= elementsToProcess;
        }

        if (nRemainder > 0) {
            params->a = aPtr;
            params->c = c_jr;
            params->n = nRemainder;

            params->rsB = numElemsPerReg * VNNI_CONST / bByteDiv;

            if (kType == utils::kernelInstrType::avx512_zmm_32_reg) {
                params->maskS32    = 0xFFFF >> (numElemsPerReg - nRemainder);
                params->maskF32[0] = params->maskS32;
            }

            int kernel_n_idx = 0; // mask kernel
            if (params->m >= MR) {
                params->mIter             = mFullPieces;
                int               ker_idx = 0 * numNRVariants + kernel_n_idx;
                utils::jit_kernel kernel  = reinterpret_cast<utils::jit_kernel>(
                    kernelCodeBlocks[ker_idx]);

                DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
                kernel(params);
            }
            if (mPartialPieces) {
                (params->a) = (int8_t*)(params->a) + mFullPieces * params->psA;
                (params->c) = utils::offsetOrNull(
                    (int32_t*)(params->c), mFullPieces * MR * params->rsC);
                (params->quantKernelOpsAttr)->grp_post_op_i =
                    og_grp_post_op_i + fringe_row_offset;
                (params->kernelOpsAttr)->post_op_c_i =
                    og_post_op_c_i + fringe_row_offset;
                int ker_idx = mPartialPieces * numNRVariants + kernel_n_idx;
                utils::jit_kernel kernel = reinterpret_cast<utils::jit_kernel>(
                    kernelCodeBlocks[ker_idx]);

                DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
                kernel(params);
                (params->quantKernelOpsAttr)->grp_post_op_i = og_grp_post_op_i;
                (params->kernelOpsAttr)->post_op_c_i        = og_post_op_c_i;
            }
        }
    }

    return dlp::kernels::kernelError::success;
}

std::vector<dlp::kernel_frame::kernelDatatype>&
jitAmdZenGemmQuant::getKernelDatatypes()
{
    return mKernelDatatypes;
}

std::vector<dlp::cpu_utils::isaFeature>&
jitAmdZenGemmQuant::getIsaFeaturesRequired()
{
    return mIsaFeaturesRequired;
}

std::unique_ptr<dlp::jit::gemmQuantJitGenerator>
jitAmdZenGemmQuant::clone()
{
    return std::make_unique<jitAmdZenGemmQuant>();
}

DLP_REGISTER_STATIC_GEMM_QUANT_JIT_GENERATOR(jitAmdZenGemmQuant,
                                             "dlp_amdzen_gemm_quant_jit");

// Advertise bf16×{s4,u4} WOQ datatypes. Shared ISA is AVX-512 BF16 + VBMI +
// VL (packsclb / reorder / classic EVEX-YMM / compact-s4 YMM fringe). s4
// packsclb and in-kernel use an F32 nibble LUT (no GFNI).
jitAmdZenBF16Woq::jitAmdZenBF16Woq()
    : mKernelDatatypes({ dlp::kernel_frame::kernelDatatype::bf16s4f32of32,
                         dlp::kernel_frame::kernelDatatype::bf16s4f32obf16,
                         dlp::kernel_frame::kernelDatatype::bf16u4f32of32,
                         dlp::kernel_frame::kernelDatatype::bf16u4f32obf16 })
    , mIsaFeaturesRequired({ dlp::cpu_utils::isaFeature::avx512bf16 })
    , kType(utils::kernelInstrType::none)
    , numElemsPerReg(1) // Initialise to 1 to avoid div-by-zero.
{
    mIsaFeaturesRequired.push_back(dlp::cpu_utils::isaFeature::avx512f);
    mIsaFeaturesRequired.push_back(dlp::cpu_utils::isaFeature::avx512bw);
    mIsaFeaturesRequired.push_back(dlp::cpu_utils::isaFeature::avx512vbmi);
    mIsaFeaturesRequired.push_back(dlp::cpu_utils::isaFeature::avx512vl);
}

// Drop owned Xbyak blobs; kernelCodeBlocks only alias those blobs.
jitAmdZenBF16Woq::~jitAmdZenBF16Woq()
{
    codeGenerators.clear();
    for (auto& block : kernelCodeBlocks) {
        block = nullptr;
    }
}

// Full-NR tile width used by execute to split N into full pieces + remainder.
int
jitAmdZenBF16Woq::getProcessBlockSize() const
{
    switch (kType) {
        case utils::kernelInstrType::avx512_zmm_32_reg:
            return static_cast<int>(NR);
        default:
            return 0;
    }
}

// Only avx512_zmm_bf16_favour is supported; other prefs leave kType as none.
void
jitAmdZenBF16Woq::setGeneratorKernelMetaInfo(
    dlp::kernel_frame::kernelInstrPreference kInstPref)
{
    kType = utils::kernelInstrType::none;
    switch (kInstPref) {
        case dlp::kernel_frame::kernelInstrPreference::avx512_zmm_bf16_favour: {
            kType = utils::kernelInstrType::avx512_zmm_32_reg;
            // NR is counted in F32 accumulator lanes (16 per ZMM).
            numElemsPerReg =
                traits::ArchitectureTraits<
                    utils::kernelInstrType::avx512_zmm_32_reg>::regBytes
                / static_cast<int>(sizeof(float));
            break;
        }

        default:
            break;
    }
}

// If B is pre-widened, construct jitAmdZenBF16 and generate vanilla BF16
// kernels. Otherwise emit an MR x NR grid of jitGEMMBF16S4 compact-s4 kernels.
// GEMV (MR==1 or NR==1) is not generated on the in-kernel path.
dlp::jit::jitGeneratorError
jitAmdZenBF16Woq::generateAllKernels(
    const dlp::jit::gemmQuantJitGeneratorContext& jI)
{
    dlp::jit::jitGeneratorError err = dlp::jit::jitGeneratorError::error;

    const dlp::kernel_frame::quantKernelInfo& qKI = jI.kI;

    MR              = qKI.base.mr;
    NR              = qKI.base.nr;
    KC              = qKI.base.kc;
    K_UNROLL        = qKI.base.k_unroll;
    PREFETCH_C_DIST = qKI.base.prefetch_c_dist;
    c_downscale     = qKI.base.c_downscale;
    a_scale_type    = qKI.aQuant.scale.storeDt;
    b_scale_type    = qKI.bQuant.scale.storeDt;
    bNibblesInKernel =
        (qKI.bQuant.mode
         == dlp::kernel_frame::opQuantMode::widenDequantInKernel);

    setGeneratorKernelMetaInfo(qKI.base.kInstPref);

    // Pre-widened B is ordinary packed BF16. Delegate generate (and later
    // execute) to the BF16 orchestrator so GEMM and GEMV stay in one place.
    if (!bNibblesInKernel) {
        mBf16Gen = std::make_unique<jitAmdZenBF16>();
        dlp::jit::gemmJitGeneratorContext bf16Ctx(qKI.base);
        return (*mBf16Gen)(bf16Ctx);
    }

    // In-kernel JIT is signed-s4 only. u4 keeps the classic intrinsic path.
    if (qKI.bQuant.src_type != dlp::kernel_frame::DataType::s4) {
        return dlp::jit::jitGeneratorError::notSupported;
    }

    int processBlockSize = getProcessBlockSize();
    if (processBlockSize <= 0) {
        return dlp::jit::jitGeneratorError::notSupported;
    }

    // In-kernel emits a compact-s4 GEMM grid only. Skinny m==1/n==1 use the
    // same choosePreWiden rule as GEMM: pre-widen → BF16 GEMV tiles; in-kernel
    // → table MR/NR (this path). Reject MR==1/NR==1 so a stray GEMV-tiled
    // in-kernel key fails closed instead of generating a broken grid.
    if ((MR == 1) || (NR == 1)) {
        return dlp::jit::jitGeneratorError::notSupported;
    }

    numNRVariants     = (processBlockSize / numElemsPerReg) + 1;
    numMRVariants     = MR;
    numKernelVariants = numMRVariants * numNRVariants;

    kernelCodeBlocks.resize(numKernelVariants);

    // Seed generatorParams (vanilla microkernel) from the composed base.
    utils::generatorParams baseParams(
        0, 0, static_cast<int>(qKI.base.k_unroll),
        static_cast<int>(PREFETCH_C_DIST), c_downscale, 1, false, false, false,
        qKI.base.alphaScalingType, qKI.base.betaScalingType, kType);

    // Carry the post-full-K ops (base.kOpsArr)
    for (std::size_t ii = 0; ii < qKI.base.kOpsArrSize; ++ii) {
        baseParams.kernelOps.push_back(qKI.base.kOpsArr[ii]);
        baseParams.storeHalfWidthResults |=
            dlp::kernel_frame::isShapeChangingOp(qKI.base.kOpsArr[ii].type);
    }

    for (iter_t mr = 0; mr < numMRVariants; mr++) {
        for (iter_t nr = 0; nr < numNRVariants; nr++) {
            [[maybe_unused]] utils::quantGeneratorParams params(baseParams);

            params.base.MR    = (mr == 0) ? MR : mr;
            params.base.mLoop = (mr == 0);

            params.base.NR      = nr * numElemsPerReg;
            params.base.useMask = (nr == 0);

            params.base.numMaskRegs = (params.base.useMask) ? 1 : 0;

            params.aQuant = qKI.aQuant;
            params.bQuant = qKI.bQuant;

            std::unique_ptr<Xbyak::CodeGenerator> gen;
            switch (kType) {
                case utils::kernelInstrType::avx512_zmm_32_reg: {
                    auto g = std::make_unique<GEMMcodeGenerator::jitGEMMBF16S4<
                        utils::kernelInstrType::avx512_zmm_32_reg>>(
                        utils::JIT_KERNEL_SIZE);
                    err = g->generateKernel(params);
                    gen = std::move(g);
                    break;
                }
                default:
                    err = dlp::jit::jitGeneratorError::error;
                    break;
            }
            if (err != dlp::jit::jitGeneratorError::success) {
                goto cleanup;
            }

            gen->ready();
            kernelCodeBlocks[mr * numNRVariants + nr] =
                const_cast<void*>(static_cast<const void*>(gen->getCode()));
            codeGenerators.push_back(std::move(gen));

            DLP_ENABLE_JIT_DUMP_AND_MONITOR(
                kernelCodeBlocks[mr * numNRVariants + nr],
                utils::JIT_KERNEL_SIZE, "jit_bf16s4_gemm_kernel",
                params.base.MR, params.base.NR, params.base.useMask,
                static_cast<int>(mr * numNRVariants + nr));
        }
    }

    return dlp::jit::jitGeneratorError::success;

cleanup:
    codeGenerators.clear();
    for (auto& block : kernelCodeBlocks) {
        block = nullptr;
    }
    return err;
}

// Compact-s4 GEMM execute. N is split here (full NR panels then a masked
// remainder), so the kernel never walks N with gemmParams::nIter/nLeft the
// way vanilla k=1 GEMM does. Those slots, plus kIterAP (vanilla BF16 "K after
// C-prefetch"), are therefore idle and are reused for the in-kernel group
// loop — same overlay as jitAmdZenGemmQuant:
//   nIter       = number of K-groups in this tile
//   nLeft       = starting group index (pre_op_b_i / group_size)
//   kIterAP     = K-pairs per full group (group_size / BF16_PACK)
//   kIterAPLast = K-pairs in the last (possibly short) group
// kIterBP/kLeft* still describe the single-group K unroll (group_size == k).
dlp::kernels::kernelError
jitAmdZenBF16Woq::executeWidenInKernel(dlp::kernels::gemmParams* params)
{
    dlp::utils::objStateRestoreGuard<dlp_gemm_post_op_attr> kernelOpsAttrGuard(
        params->kernelOpsAttr);
    dlp::utils::objStateRestoreGuard<dlp_gemm_pre_op_attr>
        preKernelOpsAttrGuard(params->preKernelOpsAttr);

    int processBlockSize = getProcessBlockSize();
    if (processBlockSize <= 0) {
        return dlp::kernels::kernelError::error;
    }
    // Packed s4 stores two nibbles per byte along K.
    constexpr md_t bByteDiv = 2;

    md_t mFullPieces    = params->m / MR;
    md_t mPartialPieces = params->m % MR;

    params->kIterBP   = params->k / (K_UNROLL * BF16_PACK);
    params->kLeft     = params->k % (K_UNROLL * BF16_PACK);
    params->kLeftIter = params->kLeft / BF16_PACK;
    params->kLeftRem  = params->kLeft % BF16_PACK;
    params->kLeftmask = (1 << params->kLeftRem) - 1;

    md_t group_size = (params->preKernelOpsAttr)->group_size;
    if (group_size == 0) {
        group_size = params->k;
    }
    params->nIter   = (params->k + group_size - 1) / group_size;
    params->nLeft   = (params->preKernelOpsAttr)->pre_op_b_i / group_size;
    params->kIterAP = group_size / BF16_PACK;

    md_t lastGroupK     = params->k - (params->nIter - 1) * group_size;
    params->kIterAPLast = lastGroupK / BF16_PACK;

    float* c_jr = static_cast<float*>(params->c);
    md_t   n    = params->n;

    params->psA = MR * params->psA;

    md_t og_post_op_c_i = (params->kernelOpsAttr)->post_op_c_i;
    md_t og_pre_op_b_j  = (params->preKernelOpsAttr)->pre_op_b_j;

    // Split N in C++: full register-width panels, then a masked remainder.
    // Kernel index = mr_variant * numNRVariants + nr_variant.
    md_t nBlockSize  = (n >= processBlockSize) ? processBlockSize : n;
    md_t nFullpieces = nBlockSize / numElemsPerReg;
    md_t nRemainder  = nBlockSize % numElemsPerReg;

    int16_t* aPtr = static_cast<int16_t*>(params->a);

    if (nFullpieces > 0) {
        md_t elementsToProcess = nFullpieces * numElemsPerReg;
        params->rsB = nFullpieces * numElemsPerReg * BF16_PACK / bByteDiv;

        params->a = aPtr;
        params->c = c_jr;
        params->n = elementsToProcess;

        md_t kernel_n_idx = nFullpieces;
        if (params->m >= MR) {
            params->mIter             = mFullPieces;
            int               ker_idx = 0 * numNRVariants + kernel_n_idx;
            utils::jit_kernel kernel =
                reinterpret_cast<utils::jit_kernel>(kernelCodeBlocks[ker_idx]);

            DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
            kernel(params);
        }
        if (mPartialPieces) {
            (params->a) = (int16_t*)(params->a) + mFullPieces * params->psA;
            (params->c) = utils::offsetOrNull((float*)(params->c),
                                              mFullPieces * MR * params->rsC);
            (params->kernelOpsAttr)->post_op_c_i =
                og_post_op_c_i + mFullPieces * MR;
            int ker_idx = mPartialPieces * numNRVariants + kernel_n_idx;
            utils::jit_kernel kernel =
                reinterpret_cast<utils::jit_kernel>(kernelCodeBlocks[ker_idx]);

            DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
            kernel(params);
        }

        md_t k_updated = ((params->k + BF16_PACK - 1) / BF16_PACK) * BF16_PACK;
        params->b =
            (int8_t*)(params->b) + elementsToProcess * k_updated / bByteDiv;

        c_jr = utils::offsetOrNull(c_jr, elementsToProcess);
        (params->kernelOpsAttr)->post_op_c_j += elementsToProcess;
        (params->kernelOpsAttr)->post_op_c_i = og_post_op_c_i;
        (params->preKernelOpsAttr)->pre_op_b_j =
            og_pre_op_b_j + elementsToProcess;

        n -= elementsToProcess;
    }

    if (nRemainder > 0) {
        params->a = aPtr;
        params->c = c_jr;
        params->n = nRemainder;

        params->rsB = numElemsPerReg * BF16_PACK / bByteDiv;

        if (kType == utils::kernelInstrType::avx512_zmm_32_reg) {
            params->maskS32    = 0xFFFF >> (numElemsPerReg - nRemainder);
            params->maskF32[0] = params->maskS32;
        }

        int kernel_n_idx = 0;
        if (params->m >= MR) {
            params->mIter             = mFullPieces;
            int               ker_idx = 0 * numNRVariants + kernel_n_idx;
            utils::jit_kernel kernel =
                reinterpret_cast<utils::jit_kernel>(kernelCodeBlocks[ker_idx]);

            DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
            kernel(params);
        }
        if (mPartialPieces) {
            (params->a) = (int16_t*)(params->a) + mFullPieces * params->psA;
            (params->c) = utils::offsetOrNull((float*)(params->c),
                                              mFullPieces * MR * params->rsC);
            (params->kernelOpsAttr)->post_op_c_i =
                og_post_op_c_i + mFullPieces * MR;
            int ker_idx = mPartialPieces * numNRVariants + kernel_n_idx;
            utils::jit_kernel kernel =
                reinterpret_cast<utils::jit_kernel>(kernelCodeBlocks[ker_idx]);

            DLP_JIT_DEBUG_HELPER_BREAK(reinterpret_cast<void*>(kernel));
            kernel(params);
            (params->kernelOpsAttr)->post_op_c_i = og_post_op_c_i;
        }
    }

    return dlp::kernels::kernelError::success;
}

// Dispatch: pre-widened B goes to jitAmdZenBF16; compact s4 GEMM goes to
// executeWidenInKernel. Compact-s4 GEMV is not implemented.
dlp::kernels::kernelError
jitAmdZenBF16Woq::executeKernel(dlp::kernels::kernelParams* _params)
{
    if (!bNibblesInKernel) {
        if (mBf16Gen == nullptr) {
            return dlp::kernels::kernelError::error;
        }
        return mBf16Gen->executeKernel(_params);
    }

    if ((MR == 1) || (NR == 1)) {
        return dlp::kernels::kernelError::error;
    }

    auto params = static_cast<dlp::kernels::gemmParams*>(_params);
    return executeWidenInKernel(params);
}

std::vector<dlp::kernel_frame::kernelDatatype>&
jitAmdZenBF16Woq::getKernelDatatypes()
{
    return mKernelDatatypes;
}

// avx512bf16 / f / bw / vbmi / vl, shared by every s4/u4 path; registration
// rejects the whole generator when any is absent. GFNI is not required.
std::vector<dlp::cpu_utils::isaFeature>&
jitAmdZenBF16Woq::getIsaFeaturesRequired()
{
    return mIsaFeaturesRequired;
}

// Fresh instance; generated kernels are not copied.
std::unique_ptr<dlp::jit::gemmQuantJitGenerator>
jitAmdZenBF16Woq::clone()
{
    return std::make_unique<jitAmdZenBF16Woq>();
}

DLP_REGISTER_STATIC_GEMM_QUANT_JIT_GENERATOR(
    jitAmdZenBF16Woq, "dlp_amdzen_gemm_quant_bf16woq_jit");

} // namespace amdzen::gen
