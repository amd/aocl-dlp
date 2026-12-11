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

#include "x86_kernel_ops_generator.hh"
#include "kernel_ops.hh"
#include "jit_generator_utils.hh"
#include "classic/dlp_macros.h"

#include <memory>
#include <vector>

namespace amdzen::x86gen {

using namespace dlp::kernel_frame;
using namespace dlp::jit;
using namespace Xbyak;

// ═══════════════════════════════════════════════════════════════════════════
// Base Class (Orchestrator) Implementation
// ═══════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
kernelOpsGeneratorX86<KType>::kernelOpsGeneratorX86(Xbyak::CodeGenerator* jitGen)
    : jit(jitGen)
    , regkernelOpsList(jitGen->rdx)
    , regkernelOpsAttr(jitGen->r8)
    , regTmp1(jitGen->r9)
    , regTmp2(jitGen->r10)
    , regTmp3(jitGen->r11)
    , regTmp4(jitGen->rax)
    , regTmp5(jitGen->rbx)
    , regTmp6(jitGen->rdi)
    , regTmp7(jitGen->rsi)
    , regcsC(jitGen->r12)
    , regTmp4Half(jitGen->eax)
    , regTmp5Half(jitGen->ebx)
    , vecPool(nullptr)
    , maskPool(nullptr)
    , maskOffset(-1)
    , numFringeMasks(0)
    , tableOwner(this)
{}


template<utils::kernelInstrType KType>
kernelOpsGeneratorX86<KType>::kernelOpsGeneratorX86(kernelOpsGeneratorX86& base)
    : jit(base.jit)
    , regkernelOpsList(base.regkernelOpsList)
    , regkernelOpsAttr(base.regkernelOpsAttr)
    , regTmp1(base.regTmp1)
    , regTmp2(base.regTmp2)
    , regTmp3(base.regTmp3)
    , regTmp4(base.regTmp4)
    , regTmp5(base.regTmp5)
    , regTmp6(base.regTmp6)
    , regTmp7(base.regTmp7)
    , regcsC(base.regcsC)
    , regTmp4Half(base.regTmp4Half)
    , regTmp5Half(base.regTmp5Half)
    , vecPool(base.vecPool)
    , maskPool(base.maskPool)
    , maskOffset(base.maskOffset)
    , numFringeMasks(base.numFringeMasks)
    , ymmMask(base.ymmMask)
    , algoType(base.algoType)
    , MR(base.MR)
    , NR(base.NR)
    , useMask(base.useMask)
    , numMaskRegs(base.numMaskRegs)
    , cRegStartIdx(base.cRegStartIdx)
    , cRegCount(base.cRegCount)
    , numRegsPerRow(base.numRegsPerRow)
    , numFullRegsPerRow(base.numFullRegsPerRow)
    , numMaskRegsPerRow(base.numMaskRegsPerRow)
    , tableOwner(base.tableOwner) // shared table labels
{
    for (int i = 0; i < numFringeMasks; i++) {
        fringeMaskIdx[i] = base.fringeMaskIdx[i];
    }
}


template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::generateKernelOps(
    std::vector<kernelOpsMetaData>& kernelOps,
    const Xbyak::Reg64& postOpsArgWrapperPtrReg,
    jitAlgoType algoType,
    int MRarg, int NRarg,
    bool useMaskarg, int numMaskRegsarg,
    int cRegStartIdxarg, int cRegCountarg,
    VecPoolType& vecPool,
    MaskPoolType& maskPool,
    int maskOffset)
{
    this->vecPool  = &vecPool;
    this->maskPool = &maskPool;

    this->algoType = algoType;
    this->maskOffset = maskOffset;
    RETURN_IF_ERROR(setPostOpsContext(MRarg, NRarg, useMaskarg,
                                    numMaskRegsarg, cRegStartIdxarg, cRegCountarg));

    requiredTables = TABLE_NONE;

    utils::registerGuard<Reg64> gprGuard{ jit };
    gprGuard.saveRegister(regkernelOpsList);
    gprGuard.saveRegister(regkernelOpsAttr);
    gprGuard.saveRegister(regcsC);
    gprGuard.saveRegister(regTmp1);
    gprGuard.saveRegister(regTmp2);
    gprGuard.saveRegister(regTmp3);
    gprGuard.saveRegister(regTmp4);
    gprGuard.saveRegister(regTmp5);
    gprGuard.saveRegister(regTmp6);
    gprGuard.saveRegister(regTmp7);

    utils::registerGuard<RegType> vecMaskGuard;
    std::vector<utils::registerGuard<Xbyak::Opmask>> fringeMaskGuards;
    RETURN_IF_ERROR(initializeFringeMasks(
        useMaskarg ? numMaskRegsarg : 0, maskOffset,
        postOpsArgWrapperPtrReg, fringeMaskGuards, vecMaskGuard));

    if (useMaskarg && numFringeMasks < numMaskRegsarg) {
        return jitGeneratorError::notSupported;
    }

    // 6. Load metadata pointers based on algorithm type.
    if (algoType == jitAlgoType::gemv_m1) {
        jit->mov(regkernelOpsList,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemvM1Params, kernelOpsList)]);
        jit->mov(regcsC,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemvM1Params, csY)]);
        // kernelOpsAttr is a pointer member: load its value (address of the
        // attr struct), do not take the address of the member itself.
        jit->mov(regkernelOpsAttr,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr)]);
    } else if (algoType == jitAlgoType::gemv_n1) {
        jit->mov(regkernelOpsList,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemvN1Params, kernelOpsList)]);
        jit->mov(regcsC,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemvN1Params, csC)]);
        jit->mov(regkernelOpsAttr,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr)]);
    } else {
        // GEMM case
        jit->mov(regkernelOpsList,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemmParams, kernelOpsList)]);
        jit->mov(regcsC,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemmParams, csC)]);
        jit->mov(regkernelOpsAttr,
                  jit->ptr[postOpsArgWrapperPtrReg
                           + offsetof(dlp::kernels::gemmParams, kernelOpsAttr)]);
    }

    // 7. Generate post-ops (creates impl on-demand, then destroys it)
    for (auto& op : kernelOps) {
        RETURN_IF_ERROR(generateKernelOp(*this, op));
        advancePostOpsPtr();
    }

    embedKernelOpsAttributes();

    return jitGeneratorError::success;
}


template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::setPostOpsContext(
    int MRval, int NRval, bool useMaskval,
    int numMaskRegsval, int cRegStartIdxval, int cRegCountval)
{
    MR = MRval;
    NR = NRval;
    useMask = useMaskval;
    numMaskRegs = numMaskRegsval;
    cRegStartIdx = cRegStartIdxval;
    cRegCount = cRegCountval;

    int numElemsPerReg = RegBytes / sizeof(float);
    numFullRegsPerRow = (algoType == jitAlgoType::gemv_n1)
                             ? (MR / numElemsPerReg)
                             : (NR / numElemsPerReg);
    numMaskRegsPerRow = (useMask) ? numMaskRegs : 0;
    numRegsPerRow = numFullRegsPerRow + numMaskRegsPerRow;

    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        // AVX2: Total registers = accumulators + scratch + mask
        int totalRegsNeeded = cRegCount + numRegsPerRow + (useMask ? 1 : 0);
        if (totalRegsNeeded > RegisterCount)
            return jitGeneratorError::badKernelInfo;
    } else {
        if (cRegCount + numRegsPerRow >= RegisterCount)
            return jitGeneratorError::badKernelInfo;

        bool configValid = false;
        switch (algoType) {
            case jitAlgoType::gemv_m1:
                configValid = (cRegCount == (NR + numElemsPerReg - 1) / numElemsPerReg);
                break;
            case jitAlgoType::gemv_n1:
                configValid = (cRegCount == (MR + numElemsPerReg - 1) / numElemsPerReg);
                break;
            case jitAlgoType::gemm:
                configValid = (MR * numRegsPerRow == cRegCount);
                break;
            default:
                return jitGeneratorError::badKernelInfo;
        }
        if (!configValid)
            return jitGeneratorError::badKernelInfo;
    }

    return jitGeneratorError::success;
}


template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::initializeFringeMasks(
    int numMasks, int maskOffset,
    const Xbyak::Reg64& stackPtr,
    std::vector<utils::registerGuard<Xbyak::Opmask>>& guards,
    utils::registerGuard<RegType>& vecMaskGuard)
{
    numFringeMasks = 0;

    bool hasMaskSource = (maskOffset >= 0) || utils::isMaskImmediate(maskOffset);

    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        if (numMasks > 0 && hasMaskSource) {
            RETURN_IF_ERROR(vecPool->acquireGuard(vecMaskGuard));
            ymmMask = Xbyak::Ymm(vecMaskGuard.idx());

            if (utils::isMaskImmediate(maskOffset)) {
                int imm = utils::decodeMaskImmediate(maskOffset);
                utils::registerGuard<RegType> tmpGuard;
                RETURN_IF_ERROR(vecPool->acquireGuard(tmpGuard));
                Xbyak::Ymm tmpYmm(tmpGuard.idx());
                jit->vxorps(tmpYmm, tmpYmm, tmpYmm);
                jit->vcmpeqps(tmpYmm, tmpYmm, tmpYmm);
                jit->vxorps(ymmMask, ymmMask, ymmMask);
                jit->vblendps(ymmMask, ymmMask, tmpYmm,
                              static_cast<uint8_t>(imm));
            } else {
                jit->vmovdqu(ymmMask, jit->ptr[stackPtr + maskOffset]);
            }
            numFringeMasks = numMasks;
        }
    } else {
        if (numMasks > 0 && hasMaskSource && maskPool) {
            for (int i = 0; i < numMasks; i++) {
                auto guard = maskPool->acquireGuard();
                if (!guard.isValid()) break;

                Xbyak::Opmask kReg(guard.idx());
                if (utils::isMaskImmediate(maskOffset)) {
                    int imm = utils::decodeMaskImmediate(maskOffset);
                    jit->mov(jit->r9d, imm);
                    if constexpr (KType == utils::kernelInstrType::avx512_zmm_32_reg) {
                        jit->kmovw(kReg, jit->r9d);
                    } else {
                        jit->kmovb(kReg, jit->r9d);
                    }
                } else if (maskOffset >= 0) {
                    if constexpr (KType == utils::kernelInstrType::avx512_zmm_32_reg) {
                        jit->kmovw(kReg,
                            jit->ptr[stackPtr + maskOffset + i * sizeof(uint16_t)]);
                    } else if constexpr (KType == utils::kernelInstrType::avx512_ymm_32_reg) {
                        jit->kmovb(kReg,
                            jit->ptr[stackPtr + maskOffset + i * sizeof(uint8_t)]);
                    }
                }

                fringeMaskIdx[i] = static_cast<uint8_t>(guard.idx());
                guards.push_back(std::move(guard));
                numFringeMasks++;
            }
        }
    }

    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::embedKernelOpsAttributes()
{
    if (tablesEmbedded) return;

    if (requiredTables == TABLE_NONE) return;

    jit->jmp(tableEnd, jit->T_NEAR);

    if (requiredTables & TABLE_GELU) {
        { size_t r = jit->getSize() % 64; if (r) jit->nop(64 - r); }
        jit->L(geluTable);
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::gelu_consts),
                 sizeof(gen::tables::gelu_consts));
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::gelu_macros),
                 sizeof(gen::tables::gelu_macros));
    }

    if (requiredTables & TABLE_EXP) {
        { size_t r = jit->getSize() % 64; if (r) jit->nop(64 - r); }
        jit->L(expTable);
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::dlp_gemm_exp),
                 sizeof(gen::tables::dlp_gemm_exp));
    }

    if (requiredTables & TABLE_ERF) {
        { size_t r = jit->getSize() % 64; if (r) jit->nop(64 - r); }
        jit->L(erfTable);
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::erf_consts),
                 sizeof(gen::tables::erf_consts));
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::dlp_gemm_erf),
                 sizeof(gen::tables::dlp_gemm_erf));
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::erf_f32_coeffs_hex),
                 sizeof(gen::tables::erf_f32_coeffs_hex));
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::erf_f32_constants_hex),
                 sizeof(gen::tables::erf_f32_constants_hex));
    }

    if (requiredTables & TABLE_GLU) {
        { size_t r = jit->getSize() % 64; if (r) jit->nop(64 - r); }
        jit->L(gluTable);
        // Emit only RegBytes per index vector so gluAddr(0)/gluAddr(RegBytes)
        // land on the even/odd arrays at the active register width.
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::glu_perm_even),
                 RegBytes);
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::glu_perm_odd),
                 RegBytes);
        // Baked GATED_SWIGLU_AND_MUL scalars, addressed via gluConstAddr() at
        // offset 2*RegBytes (just past the two perm-index vectors).
        jit->db(reinterpret_cast<const uint8_t*>(gen::tables::glu_consts),
                 sizeof(gen::tables::glu_consts));
    }

    jit->L(tableEnd);
    tablesEmbedded = true;
}


template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::advancePostOpsPtr()
{
    jit->mov(regkernelOpsList,
              jit->ptr[regkernelOpsList + offsetof(dlp_gemm_post_op, next)]);
}


// ═══════════════════════════════════════════════════════════════════════════
// Common Helper Methods
// ═══════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::loadVectorFloat32(
    const Xbyak::Address& addr, const RegType& dest,
    bool useMaskOp, const Xbyak::Opmask& mask)
{
    if (useMaskOp) {
        if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
            jit->vmaskmovps(dest, ymmMask, addr);
        } else {
            jit->vmovups(dest | mask | jit->T_z, addr);
        }
    } else {
        jit->vmovups(dest, addr);
    }
}


template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::loadVectorBF16andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest,
    bool useMaskOp, const Xbyak::Opmask& mask)
{
    utils::registerGuard<RegType> tmpGuard;
    RETURN_IF_ERROR(vecPool->acquireGuard(tmpGuard));
    int tmpRegIdx = tmpGuard.idx();

    if (useMaskOp) {
        if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
            jit->lea(regTmp5, addr);
            jit->vxorps(Xbyak::Xmm(tmpRegIdx), Xbyak::Xmm(tmpRegIdx), Xbyak::Xmm(tmpRegIdx));

            Xbyak::Reg32 regMaskBits = regTmp4Half;
            jit->vmovmskps(regMaskBits, ymmMask);

            for (int lane = 0; lane < 8; lane++) {
                jit->inLocalLabel();
                Xbyak::Label skipLane;
                jit->bt(regMaskBits, lane);
                jit->jnc(skipLane);
                jit->pinsrw(halfRegType(tmpRegIdx),
                            jit->word[regTmp5 + lane * sizeof(bfloat16)],
                            lane);
                jit->L(skipLane);
                jit->outLocalLabel();
            }
        } else {
            jit->vmovdqu16(halfRegType(tmpRegIdx) | mask | jit->T_z, addr);
        }
    } else {
        if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
            jit->vmovdqu(halfRegType(tmpRegIdx), addr);
        } else {
            jit->vmovdqu16(halfRegType(tmpRegIdx), addr);
        }
    }

    jit->vpmovsxwd(dest, halfRegType(tmpRegIdx));
    jit->vpslld(dest, dest, 16);
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::loadVectorFP16andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest,
    bool useMaskOp, const Xbyak::Opmask& mask)
{
    if (useMaskOp) {
        if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
            return jitGeneratorError::notSupported;
        } else {
            jit->vmovdqu16(halfRegType(dest.getIdx()) | mask | jit->T_z, addr);
        }
    } else {
        if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
            jit->vmovdqu(halfRegType(dest.getIdx()), addr);
        } else {
            jit->vmovdqu16(halfRegType(dest.getIdx()), addr);
        }
    }

    jit->vcvtph2ps(dest, halfRegType(dest.getIdx()));
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::loadVectorInt8andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest,
    bool useMaskOp, const Xbyak::Opmask& mask)
{
    utils::registerGuard<RegType> tmpGuard;
    RETURN_IF_ERROR(vecPool->acquireGuard(tmpGuard));
    int tmpRegIdx = tmpGuard.idx();

    if (useMaskOp) {
        if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
            jit->lea(regTmp5, addr);
            jit->vpxor(Xbyak::Xmm(tmpRegIdx), Xbyak::Xmm(tmpRegIdx), Xbyak::Xmm(tmpRegIdx));

            Xbyak::Reg32 regMaskBits = regTmp4Half;
            jit->vmovmskps(regMaskBits, ymmMask);

            for (int lane = 0; lane < 8; lane++) {
                jit->inLocalLabel();
                Xbyak::Label skipLane;
                jit->bt(regMaskBits, lane);
                jit->jnc(skipLane);
                jit->pinsrb(Xbyak::Xmm(tmpRegIdx),
                            jit->byte[regTmp5 + lane * sizeof(int8_t)],
                            lane);
                jit->L(skipLane);
                jit->outLocalLabel();
            }
        } else {
            jit->vmovdqu8(Xbyak::Xmm(tmpRegIdx) | mask | jit->T_z, addr);
        }
    } else {
        if constexpr (KType == utils::kernelInstrType::avx512_zmm_32_reg) {
            jit->vmovdqu8(Xbyak::Xmm(tmpRegIdx), addr);
        } else {
            jit->vmovq(Xbyak::Xmm(tmpRegIdx), addr);
        }
    }

    jit->vpmovsxbd(dest, Xbyak::Xmm(tmpRegIdx));
    jit->vcvtdq2ps(dest, dest);
    return jitGeneratorError::success;
}


template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::loadVectorUInt8andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest,
    bool useMaskOp, const Xbyak::Opmask& mask)
{
    utils::registerGuard<RegType> tmpGuard;
    RETURN_IF_ERROR(vecPool->acquireGuard(tmpGuard));
    int tmpRegIdx = tmpGuard.idx();

    if (useMaskOp) {
        if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
            jit->lea(regTmp5, addr);
            jit->vpxor(Xbyak::Xmm(tmpRegIdx), Xbyak::Xmm(tmpRegIdx), Xbyak::Xmm(tmpRegIdx));

            Xbyak::Reg32 regMaskBits = regTmp4Half;
            jit->vmovmskps(regMaskBits, ymmMask);

            for (int lane = 0; lane < 8; lane++) {
                jit->inLocalLabel();
                Xbyak::Label skipLane;
                jit->bt(regMaskBits, lane);
                jit->jnc(skipLane);
                jit->pinsrb(Xbyak::Xmm(tmpRegIdx),
                            jit->byte[regTmp5 + lane * sizeof(uint8_t)],
                            lane);
                jit->L(skipLane);
                jit->outLocalLabel();
            }
        } else {
            jit->vmovdqu8(Xbyak::Xmm(tmpRegIdx) | mask | jit->T_z, addr);
        }
    } else {
        if constexpr (KType == utils::kernelInstrType::avx512_zmm_32_reg) {
            jit->vmovdqu8(Xbyak::Xmm(tmpRegIdx), addr);
        } else {
            jit->vmovq(Xbyak::Xmm(tmpRegIdx), addr);
        }
    }

    jit->vpmovzxbd(dest, Xbyak::Xmm(tmpRegIdx));
    jit->vcvtdq2ps(dest, dest);
    return jitGeneratorError::success;
}


template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::broadcastScalarFloat32(
    const Xbyak::Address& addr, const RegType& dest)
{
    jit->vbroadcastss(dest, addr);
}


template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::broadcastScalarBF16andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest)
{
    utils::registerGuard<RegType> tmpGuard;
    RETURN_IF_ERROR(vecPool->acquireGuard(tmpGuard));
    int tmpRegIdx = tmpGuard.idx();

    jit->vpbroadcastw(RegType(tmpRegIdx), addr);
    jit->vpmovsxwd(dest, halfRegType(tmpRegIdx));
    jit->vpslld(dest, dest, 16);
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::broadcastScalarFP16andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest)
{
    utils::registerGuard<RegType> tmpGuard;
    RETURN_IF_ERROR(vecPool->acquireGuard(tmpGuard));
    int tmpRegIdx = tmpGuard.idx();

    jit->vpbroadcastw(RegType(tmpRegIdx), addr);
    jit->vcvtph2ps(dest, halfRegType(tmpRegIdx));
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::broadcastScalarInt8andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest)
{
    utils::registerGuard<RegType> tmpGuard;
    RETURN_IF_ERROR(vecPool->acquireGuard(tmpGuard));
    int tmpRegIdx = tmpGuard.idx();

    jit->vpbroadcastb(RegType(tmpRegIdx), addr);
    jit->vpmovsxbd(dest, halfRegType(tmpRegIdx));
    jit->vcvtdq2ps(dest, dest);
    return jitGeneratorError::success;
}


template<utils::kernelInstrType KType>
jitGeneratorError
kernelOpsGeneratorX86<KType>::broadcastScalarUInt8andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest)
{
    utils::registerGuard<RegType> tmpGuard;
    RETURN_IF_ERROR(vecPool->acquireGuard(tmpGuard));
    int tmpRegIdx = tmpGuard.idx();

    jit->vpbroadcastb(RegType(tmpRegIdx), addr);
    jit->vpmovzxbd(dest, halfRegType(tmpRegIdx));
    jit->vcvtdq2ps(dest, dest);
    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════
// Op: MatOps Implementation(MatrixAdd/MatrixMul)
// Matrix Add -- C[i][j] += sf * aux[i][j]
// ═══════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
jitGeneratorError
MatOps<KType>::generateImpl(kernelOpsMetaData& op)
{
    if (op.paramStorageDt == DataType::invalid
        || op.paramStorageDt == DataType::max_datatypes)
        return jitGeneratorError::badKernelInfo;

    bool     hasSF   = (op.sfDim != ParamDim::Invalid);
    DataType sfDtype = hasSF ? op.scaleFactorDt : DataType::f32;

    // When SF is in play, sfDim and scaleFactorDt must be coherent.
    if (hasSF
        && (op.scaleFactorDt == DataType::invalid
            || op.scaleFactorDt == DataType::max_datatypes))
        return jitGeneratorError::badKernelInfo;

    matOpType opType = (op.type == kernelOps::matAdd)
                       ? matOpType::matOpAdd
                       : matOpType::matOpMul;

    matOpScaleType sclType = matOpScaleType::scalar;
    if (hasSF && op.sfDim != ParamDim::Scalar) {
        sclType = (op.cMatFormat == storageFormat::rowMajor)
                  ? matOpScaleType::rowVector
                  : matOpScaleType::columnVector;
    }

    auto* jit = this->jit;
    const int sfElemSize = opBase::getElementSize(sfDtype);
    const int matElemSize = opBase::getElementSize(op.paramStorageDt);

    utils::registerGuard<RegType> matRegGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(matRegGuard));
    int matRegIdx = matRegGuard.idx();

    utils::registerGuard<RegType> sfRegGuard;
    int sfRegIdx = -1;
    if (hasSF) {
        RETURN_IF_ERROR(this->vecPool->acquireGuard(sfRegGuard));
        sfRegIdx = sfRegGuard.idx();
        jit->mov(this->regTmp1,
                 jit->ptr[this->regkernelOpsList + offsetof(dlp_gemm_post_op, scale_factor)]);
    }

    jit->mov(this->regTmp7, jit->ptr[this->regkernelOpsAttr
        + offsetof(dlp_gemm_post_op_attr, post_op_c_j)]);
    jit->mov(this->regTmp6, jit->ptr[this->regkernelOpsAttr
        + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);

    if (hasSF) {
        if (sclType == matOpScaleType::scalar) {
            RETURN_IF_ERROR(this->broadcastScalar(sfDtype, jit->ptr[this->regTmp1], RegType(sfRegIdx)));
        } else if (sclType == matOpScaleType::columnVector) {
            jit->lea(this->regTmp1, jit->ptr[this->regTmp1 + this->regTmp6 * sfElemSize]);
        } else {
            jit->lea(this->regTmp1, jit->ptr[this->regTmp1 + this->regTmp7 * sfElemSize]);
        }
    }

    jit->mov(this->regTmp2, jit->ptr[this->regkernelOpsList + offsetof(dlp_gemm_post_op, op_args1)]);

    // ldm in bytes. GEMV N=1 used to return before this load and then address
    // the auxiliary operand as mat + c_i * elemSize (ldm=1). Both paths need it.
    jit->mov(this->regTmp3, jit->ptr[this->regkernelOpsList + offsetof(dlp_gemm_post_op, op_args3)]);
    jit->mov(this->regTmp3, jit->ptr[this->regTmp3]);
    jit->lea(this->regTmp3, jit->ptr[this->regTmp3 * matElemSize]);

    if (this->isGEMVN1()) {
        // GEMV N=1 packs output rows into lanes. A PerN scale is one value.
        if (hasSF && sclType == matOpScaleType::rowVector) {
            RETURN_IF_ERROR(this->broadcastScalar(
                sfDtype, jit->ptr[this->regTmp1], RegType(sfRegIdx)));
        }
        // Aux layout is in op metadata, so dispatch at generate time the
        // same way GEMM names rowMajorPath / colMajorPath.
        if (op.cMatFormat == storageFormat::rowMajor) {
            return gemvN1RowMajorPath(opType, sclType, hasSF, sfDtype,
                                      op.paramStorageDt, matRegIdx, sfRegIdx);
        }
        return gemvN1ColMajorPath(opType, sclType, hasSF, sfDtype,
                                  op.paramStorageDt, matRegIdx, sfRegIdx);
    }

    jit->inLocalLabel();

    jit->cmp(this->regcsC, 1);
    jit->je(".rowMajor", jit->T_NEAR);

    RETURN_IF_ERROR(colMajorPath(opType, sclType, hasSF, sfDtype, op.paramStorageDt, matRegIdx, sfRegIdx));
    jit->jmp(".end", jit->T_NEAR);

    jit->L(".rowMajor");
    RETURN_IF_ERROR(rowMajorPath(opType, sclType, hasSF, sfDtype, op.paramStorageDt, matRegIdx, sfRegIdx));

    jit->L(".end");
    jit->outLocalLabel();

    return jitGeneratorError::success;
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::applyMatOp - Unified operation application (reduces duplication)
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
inline void MatOps<KType>::applyMatOp(
    matOpType opType, bool hasSF, bool isFringe,
    int accumIdx, int matRegIdx, int sfRegIdx,
    const Xbyak::Opmask& fringeMask)
{
    auto* jit = this->jit;

    // AVX2 fringe: blend-based masking
    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        if (isFringe) {
            if (hasSF) {
                jit->vmulps(RegType(matRegIdx), RegType(matRegIdx), RegType(sfRegIdx));
            }
            if (opType == matOpType::matOpAdd) {
                jit->vandps(RegType(matRegIdx), RegType(matRegIdx), this->ymmMask);
                jit->vaddps(RegType(accumIdx), RegType(accumIdx), RegType(matRegIdx));
            } else {
                jit->vmulps(RegType(matRegIdx), RegType(accumIdx), RegType(matRegIdx));
                jit->vblendvps(RegType(accumIdx), RegType(accumIdx),
                              RegType(matRegIdx), this->ymmMask);
            }
            return;
        }
    }

    // Full register or AVX-512 (with/without k-mask)
    if (hasSF && opType == matOpType::matOpAdd) {
        // FMA optimization: accum = accum + mat * sf
        if (isFringe) {
            jit->vfmadd231ps(RegType(accumIdx) | fringeMask,
                            RegType(matRegIdx), RegType(sfRegIdx));
        } else {
            jit->vfmadd231ps(RegType(accumIdx), RegType(matRegIdx), RegType(sfRegIdx));
        }
    } else if (hasSF) {
        jit->vmulps(RegType(matRegIdx), RegType(matRegIdx), RegType(sfRegIdx));
        if (isFringe) {
            jit->vmulps(RegType(accumIdx) | fringeMask, RegType(accumIdx), RegType(matRegIdx));
        } else {
            jit->vmulps(RegType(accumIdx), RegType(accumIdx), RegType(matRegIdx));
        }
    } else if (opType == matOpType::matOpAdd) {
        if (isFringe) {
            jit->vaddps(RegType(accumIdx) | fringeMask, RegType(accumIdx), RegType(matRegIdx));
        } else {
            jit->vaddps(RegType(accumIdx), RegType(accumIdx), RegType(matRegIdx));
        }
    } else {
        if (isFringe) {
            jit->vmulps(RegType(accumIdx) | fringeMask, RegType(accumIdx), RegType(matRegIdx));
        } else {
            jit->vmulps(RegType(accumIdx), RegType(accumIdx), RegType(matRegIdx));
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::convertGatheredAuxToF32 - widen a dword-gathered aux lane to f32
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
inline void MatOps<KType>::convertGatheredAuxToF32(DataType matOpDtype,
                                                   int      matRegIdx)
{
    auto* jit = this->jit;
    switch (matOpDtype) {
        case DataType::s8:
            jit->vpslld(RegType(matRegIdx), RegType(matRegIdx), 24);
            jit->vpsrad(RegType(matRegIdx), RegType(matRegIdx), 24);
            jit->vcvtdq2ps(RegType(matRegIdx), RegType(matRegIdx));
            break;
        case DataType::u8:
            jit->vpslld(RegType(matRegIdx), RegType(matRegIdx), 24);
            jit->vpsrld(RegType(matRegIdx), RegType(matRegIdx), 24);
            jit->vcvtdq2ps(RegType(matRegIdx), RegType(matRegIdx));
            break;
        case DataType::bf16:
            jit->vpslld(RegType(matRegIdx), RegType(matRegIdx), 16);
            break;
        case DataType::f16:
            jit->vpmovdw(halfRegType(matRegIdx), RegType(matRegIdx));
            jit->vcvtph2ps(RegType(matRegIdx), halfRegType(matRegIdx));
            break;
        case DataType::s32:
            jit->vcvtdq2ps(RegType(matRegIdx), RegType(matRegIdx));
            break;
        default:
            break;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::rowMajorPath - All KTypes (unified)
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
jitGeneratorError MatOps<KType>::rowMajorPath(
    matOpType opType, matOpScaleType sclType, bool hasSF,
    DataType sfDtype, DataType matOpDtype,
    int matRegIdx, int sfRegIdx)
{
    auto* jit = this->jit;
    const int sfElemSize = opBase::getElementSize(sfDtype);
    const int matElemSize = opBase::getElementSize(matOpDtype);
    const int sfLoadBytes = opBase::getLoadBytes(sfDtype);
    const int matLoadBytes = opBase::getLoadBytes(matOpDtype);

    jit->lea(this->regTmp7, jit->ptr[this->regTmp7 * matElemSize]);
    jit->imul(this->regTmp6, this->regTmp3);
    jit->add(this->regTmp7, this->regTmp6);
    jit->add(this->regTmp2, this->regTmp7);

    for (int i = 0; i < this->MR; i++) {
        if (hasSF && sclType == matOpScaleType::columnVector) {
            RETURN_IF_ERROR(this->broadcastScalar(sfDtype,
                jit->ptr[this->regTmp1 + i * sfElemSize], RegType(sfRegIdx)));
        }

        for (int j = 0; j < this->numRegsPerRow; j++) {
            bool isFringe = (j >= this->numFullRegsPerRow);
            int maskIdx = isFringe ? (j - this->numFullRegsPerRow) : 0;
            int accumIdx = this->cRegStartIdx + (i * this->numRegsPerRow) + j;
            Xbyak::Opmask fringeMask = this->getFringeMask(maskIdx);

            if (hasSF && sclType == matOpScaleType::rowVector) {
                RETURN_IF_ERROR(this->loadVector(sfDtype,
                    jit->ptr[this->regTmp1 + j * sfLoadBytes],
                    RegType(sfRegIdx), isFringe, fringeMask));
            }

            RETURN_IF_ERROR(this->loadVector(matOpDtype, jit->ptr[this->regTmp2 + j * matLoadBytes],
                            RegType(matRegIdx), isFringe, fringeMask));

            applyMatOp(opType, hasSF, isFringe, accumIdx, matRegIdx, sfRegIdx, fringeMask);
        }

        jit->add(this->regTmp2, this->regTmp3);
    }
    return jitGeneratorError::success;
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::colMajorPath - AVX-512 (gather-based)
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
jitGeneratorError MatOps<KType>::colMajorPath(
    matOpType opType, matOpScaleType sclType, bool hasSF,
    DataType sfDtype, DataType matOpDtype,
    int matRegIdx, int sfRegIdx)
{
    auto* jit = this->jit;
    const int sfElemSize = opBase::getElementSize(sfDtype);
    const int matElemSize = opBase::getElementSize(matOpDtype);
    const int sfLoadBytes = opBase::getLoadBytes(sfDtype);
    constexpr int elemsPerReg =
        Traits::regBytes / static_cast<int>(sizeof(float));
    // vpgatherdd loads 4 bytes per lane. Sub-32-bit aux would over-read.
    const bool useDwordGather =
        (matElemSize >= static_cast<int>(sizeof(int32_t)));
    const bool isFloat = (matOpDtype == DataType::f32);

    utils::registerGuard<RegType> off1Guard, off2Guard, scrReg2Guard;
    utils::registerGuard<RegType> dw1Guard, dw2Guard;
    int off1 = -1, off2 = -1, scrReg2 = -1, dw1 = -1, dw2 = -1;

    if (useDwordGather) {
        if (this->maskPool) {
            gatherMask0 = this->maskPool->acquireGuard();
            gatherMask1 = this->maskPool->acquireGuard();
        }
        if (!gatherMask0.isValid() || !gatherMask1.isValid())
            return jitGeneratorError::notSupported;

        Xbyak::Label offsets_label;
        int64_t offsets[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        jit->jmp(".offset_end", jit->T_NEAR);
        { size_t r = jit->getSize() % 64; if (r) jit->nop(64 - r); }
        jit->L(offsets_label);
        jit->db(reinterpret_cast<uint8_t*>(&offsets), sizeof(offsets));
        jit->L(".offset_end");

        RETURN_IF_ERROR(this->vecPool->acquireGuard(off1Guard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(off2Guard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(scrReg2Guard));

        off1 = off1Guard.idx();
        off2 = off2Guard.idx();
        scrReg2 = scrReg2Guard.idx();

        jit->vmovdqu32(RegType(off1), jit->ptr[jit->rip + offsets_label]);
        jit->vmovdqu32(RegType(off2), jit->ptr[jit->rip + offsets_label + opBase::RegBytes]);
        jit->vpbroadcastq(RegType(scrReg2), this->regTmp3);
        jit->vpmullq(RegType(off1), RegType(off1), RegType(scrReg2));
        jit->vpmullq(RegType(off2), RegType(off2), RegType(scrReg2));
    }

    // Column-major address: mat + c_j * ldm + c_i * elemSize
    jit->lea(this->regTmp6, jit->ptr[this->regTmp6 * matElemSize]);
    jit->imul(this->regTmp7, this->regTmp3);
    jit->add(this->regTmp7, this->regTmp6);
    jit->add(this->regTmp2, this->regTmp7);

    if (useDwordGather) {
        // x86 addressing only supports scales 1,2,4,8; use lea*8 then *2 for ZMM
        jit->lea(this->regTmp3, jit->ptr[this->regTmp3 * 8]);
        if constexpr (KType == utils::kernelInstrType::avx512_zmm_32_reg) {
            jit->lea(this->regTmp3, jit->ptr[this->regTmp3 * 2]);  // total: *16
        }

        if (!isFloat) {
            RETURN_IF_ERROR(this->vecPool->acquireGuard(dw1Guard));
            RETURN_IF_ERROR(this->vecPool->acquireGuard(dw2Guard));
            dw1 = dw1Guard.idx();
            dw2 = dw2Guard.idx();
        }
    }

    for (int i = 0; i < this->MR; i++) {
        if (hasSF && sclType == matOpScaleType::columnVector) {
            RETURN_IF_ERROR(this->broadcastScalar(sfDtype,
                jit->ptr[this->regTmp1 + i * sfElemSize], RegType(sfRegIdx)));
        }

        jit->mov(this->regTmp4, this->regTmp2);

        for (int j = 0; j < this->numRegsPerRow; j++) {
            bool isFringe = (j >= this->numFullRegsPerRow);
            int maskIdx = isFringe ? (j - this->numFullRegsPerRow) : 0;
            int accumIdx = this->cRegStartIdx + (i * this->numRegsPerRow) + j;

            if (hasSF && sclType == matOpScaleType::rowVector) {
                RETURN_IF_ERROR(this->loadVector(sfDtype, jit->ptr[this->regTmp1 + j * sfLoadBytes],
                                RegType(sfRegIdx), false));
            }

            if (useDwordGather) {
                resetGatherMasks(isFringe, maskIdx);

                if (isFloat) {
                    jit->vgatherqps(halfRegType(matRegIdx) | Xbyak::Opmask(gatherMask0.idx()),
                                   jit->ptr[this->regTmp4 + RegType(off1) * 1]);
                    jit->vgatherqps(halfRegType(scrReg2) | Xbyak::Opmask(gatherMask1.idx()),
                                   jit->ptr[this->regTmp4 + RegType(off2) * 1]);
                } else {
                    jit->vpmovqd(halfRegType(dw1), RegType(off1));
                    jit->vpmovqd(halfRegType(dw2), RegType(off2));
                    jit->vpgatherdd(halfRegType(matRegIdx) | Xbyak::Opmask(gatherMask0.idx()),
                                   jit->ptr[this->regTmp4 + halfRegType(dw1) * 1]);
                    jit->vpgatherdd(halfRegType(scrReg2) | Xbyak::Opmask(gatherMask1.idx()),
                                   jit->ptr[this->regTmp4 + halfRegType(dw2) * 1]);
                }

                if constexpr (KType == utils::kernelInstrType::avx512_zmm_32_reg) {
                    if (isFloat) {
                        jit->vinsertf32x8(RegType(matRegIdx), RegType(matRegIdx), halfRegType(scrReg2), 1);
                    } else {
                        jit->vinserti32x8(RegType(matRegIdx), RegType(matRegIdx), halfRegType(scrReg2), 1);
                    }
                } else {
                    if (isFloat) {
                        jit->vinsertf32x4(RegType(matRegIdx), RegType(matRegIdx), halfRegType(scrReg2), 1);
                    } else {
                        jit->vinserti32x4(RegType(matRegIdx), RegType(matRegIdx), halfRegType(scrReg2), 1);
                    }
                }

                convertGatheredAuxToF32(matOpDtype, matRegIdx);

                if (hasSF && opType == matOpType::matOpAdd) {
                    jit->vfmadd231ps(RegType(accumIdx), RegType(matRegIdx), RegType(sfRegIdx));
                } else if (hasSF) {
                    jit->vmulps(RegType(matRegIdx), RegType(matRegIdx), RegType(sfRegIdx));
                    jit->vmulps(RegType(accumIdx), RegType(accumIdx), RegType(matRegIdx));
                } else if (opType == matOpType::matOpAdd) {
                    jit->vaddps(RegType(accumIdx), RegType(accumIdx), RegType(matRegIdx));
                } else {
                    jit->vmulps(RegType(accumIdx), RegType(accumIdx), RegType(matRegIdx));
                }

                jit->add(this->regTmp4, this->regTmp3);
            } else {
                const int numElems =
                    isFringe ? (this->NR % elemsPerReg) : elemsPerReg;
                RETURN_IF_ERROR(this->loadStridedAlongM(
                    matOpDtype, matRegIdx, numElems));
                Xbyak::Opmask fringeMask = Xbyak::Opmask(0);
                if (isFringe) {
                    fringeMask = this->getFringeMask(maskIdx);
                }
                applyMatOp(opType, hasSF, isFringe, accumIdx, matRegIdx,
                           sfRegIdx, fringeMask);
            }
        }

        jit->add(this->regTmp2, matElemSize);
    }

    if (useDwordGather) {
        gatherMask1 = utils::registerGuard<Xbyak::Opmask>();
        gatherMask0 = utils::registerGuard<Xbyak::Opmask>();
    }
    return jitGeneratorError::success;
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::colMajorPath - AVX2 Specialization (scalar loads, no gather)
// ─────────────────────────────────────────────────────────────────────────────
template<>
inline jitGeneratorError MatOps<utils::kernelInstrType::avx2_ymm_16_reg>::colMajorPath(
    matOpType opType, matOpScaleType sclType, bool hasSF,
    DataType sfDtype, DataType matOpDtype,
    int matRegIdx, int sfRegIdx)
{
    using RegType = typename opBase::RegType;

    auto* jit = this->jit;

    const int sfElemSize = opBase::getElementSize(sfDtype);
    const int matElemSize = opBase::getElementSize(matOpDtype);
    const int sfLoadBytes = opBase::getLoadBytes(sfDtype);

    // Column-major address: mat + c_j * ldm + c_i * elemSize
    jit->lea(this->regTmp6, jit->ptr[this->regTmp6 * matElemSize]);
    jit->imul(this->regTmp7, this->regTmp3);
    jit->add(this->regTmp7, this->regTmp6);
    jit->add(this->regTmp2, this->regTmp7);

    constexpr int elemsPerReg = 8; // YMM = 8 floats

    for (int i = 0; i < this->MR; i++) {
        if (hasSF && sclType == matOpScaleType::columnVector) {
            RETURN_IF_ERROR(this->broadcastScalar(sfDtype,
                jit->ptr[this->regTmp1 + i * sfElemSize], RegType(sfRegIdx)));
        }

        jit->mov(this->regTmp4, this->regTmp2);

        for (int j = 0; j < this->numRegsPerRow; j++) {
            bool isFringe = (j >= this->numFullRegsPerRow);
            int accumIdx = this->cRegStartIdx + (i * this->numRegsPerRow) + j;
            int numElems = isFringe ? (this->NR % elemsPerReg) : elemsPerReg;

            if (hasSF && sclType == matOpScaleType::rowVector) {
                RETURN_IF_ERROR(this->loadVector(sfDtype, jit->ptr[this->regTmp1 + j * sfLoadBytes],
                                RegType(sfRegIdx), isFringe));
            }

            RETURN_IF_ERROR(this->loadStridedAlongM(
                matOpDtype, matRegIdx, numElems));

            applyMatOp(opType, hasSF, isFringe, accumIdx, matRegIdx, sfRegIdx, Xbyak::Opmask(0));
        }

        jit->add(this->regTmp2, matElemSize);
    }
    return jitGeneratorError::success;
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::loadStridedAlongM - element-sized insert of strided aux lanes
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
jitGeneratorError MatOps<KType>::loadStridedAlongM(
    DataType matOpDtype, int matRegIdx, int numElems)
{
    auto* jit = this->jit;

    utils::registerGuard<RegType> tmpGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(tmpGuard));
    int tmpRegIdx = tmpGuard.idx();

    // AVX-512 needs EVEX vblendmps: VBLENDPS is VEX-only (ymm0-15).
    utils::registerGuard<Xbyak::Opmask> laneMaskGuard;
    if constexpr (Traits::isAVX512) {
        if (numElems > 1) {
            if (this->maskPool) {
                laneMaskGuard = this->maskPool->acquireGuard();
            }
            if (!laneMaskGuard.isValid()) {
                return jitGeneratorError::notSupported;
            }
        }
    }

    for (int lane = 0; lane < numElems; lane++) {
        RETURN_IF_ERROR(this->broadcastScalar(
            matOpDtype, jit->ptr[this->regTmp4], RegType(tmpRegIdx)));

        if (lane == 0) {
            jit->vmovaps(RegType(matRegIdx), RegType(tmpRegIdx));
        } else if constexpr (Traits::isAVX512) {
            jit->mov(this->regTmp5Half, 1u << lane);
            jit->kmovw(Xbyak::Opmask(laneMaskGuard.idx()), this->regTmp5Half);
            jit->vblendmps(RegType(matRegIdx)
                               | Xbyak::Opmask(laneMaskGuard.idx()),
                           RegType(matRegIdx), RegType(tmpRegIdx));
        } else {
            jit->vblendps(RegType(matRegIdx), RegType(matRegIdx),
                          RegType(tmpRegIdx), 1 << lane);
        }

        jit->add(this->regTmp4, this->regTmp3);
    }

    return jitGeneratorError::success;
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::gemvN1LoadColumnVectorSf
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
jitGeneratorError MatOps<KType>::gemvN1LoadColumnVectorSf(
    matOpScaleType sclType, bool hasSF, DataType sfDtype, int sfRegIdx,
    bool isFringe, int j, const Xbyak::Opmask& fringeMask)
{
    if (!(hasSF && sclType == matOpScaleType::columnVector)) {
        return jitGeneratorError::success;
    }
    const int sfLoadBytes = opBase::getLoadBytes(sfDtype);
    return this->loadVector(sfDtype,
                            this->jit->ptr[this->regTmp1 + j * sfLoadBytes],
                            RegType(sfRegIdx), isFringe, fringeMask);
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::gemvN1EmitContiguousAlongM - vector load of compact-along-M aux
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
jitGeneratorError MatOps<KType>::gemvN1EmitContiguousAlongM(
    matOpType opType, matOpScaleType sclType, bool hasSF,
    DataType sfDtype, DataType matOpDtype, int matRegIdx, int sfRegIdx)
{
    const int matLoadBytes = opBase::getLoadBytes(matOpDtype);
    for (int j = 0; j < this->numRegsPerRow; j++) {
        bool isFringe = (j >= this->numFullRegsPerRow);
        int maskIdx = isFringe ? (j - this->numFullRegsPerRow) : 0;
        int accumIdx = this->cRegStartIdx + j;
        Xbyak::Opmask fringeMask = this->getFringeMask(maskIdx);

        RETURN_IF_ERROR(this->loadVector(
            matOpDtype, this->jit->ptr[this->regTmp2 + j * matLoadBytes],
            RegType(matRegIdx), isFringe, fringeMask));
        RETURN_IF_ERROR(this->gemvN1LoadColumnVectorSf(
            sclType, hasSF, sfDtype, sfRegIdx, isFringe, j, fringeMask));
        applyMatOp(opType, hasSF, isFringe, accumIdx, matRegIdx, sfRegIdx,
                   fringeMask);
    }
    return jitGeneratorError::success;
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::gemvN1RowMajorPath - GEMV N=1 row-major auxiliary
// Address: mat + c_i * ldm + c_j * elemSize. Compact ldm is a vector load;
// padded ldm is strided along M (scalar insert, or dword gather for f32/s32).
// Named labels (not inLocalLabel) so a generate-time error can still bind
// every forward reference.
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
jitGeneratorError MatOps<KType>::gemvN1RowMajorPath(
    matOpType opType, matOpScaleType sclType, bool hasSF,
    DataType sfDtype, DataType matOpDtype, int matRegIdx, int sfRegIdx)
{
    auto* jit = this->jit;
    const int matElemSize = opBase::getElementSize(matOpDtype);

    jit->mov(this->regTmp4, this->regTmp6);
    jit->imul(this->regTmp4, this->regTmp3);
    jit->lea(this->regTmp4,
             jit->ptr[this->regTmp4 + this->regTmp7 * matElemSize]);
    jit->add(this->regTmp2, this->regTmp4);

    Xbyak::Label stridedLabel, doneLabel;
    jitGeneratorError pathErr = jitGeneratorError::success;

    jit->cmp(this->regTmp3, matElemSize);
    jit->jne(stridedLabel, jit->T_NEAR);

    pathErr = this->gemvN1EmitContiguousAlongM(
        opType, sclType, hasSF, sfDtype, matOpDtype, matRegIdx, sfRegIdx);
    jit->jmp(doneLabel, jit->T_NEAR);

    jit->L(stridedLabel);
    if (pathErr == jitGeneratorError::success) {
        auto emitStridedScalar = [&]() -> jitGeneratorError {
            constexpr int elemsPerReg =
                Traits::regBytes / static_cast<int>(sizeof(float));
            jit->mov(this->regTmp4, this->regTmp2);
            for (int j = 0; j < this->numRegsPerRow; j++) {
                bool isFringe = (j >= this->numFullRegsPerRow);
                int maskIdx = isFringe ? (j - this->numFullRegsPerRow) : 0;
                int accumIdx = this->cRegStartIdx + j;
                const int numElems =
                    isFringe ? (this->MR % elemsPerReg) : elemsPerReg;
                Xbyak::Opmask fringeMask = Xbyak::Opmask(0);
                if constexpr (KType
                              != utils::kernelInstrType::avx2_ymm_16_reg) {
                    if (isFringe) {
                        fringeMask = this->getFringeMask(maskIdx);
                    }
                }

                RETURN_IF_ERROR(this->loadStridedAlongM(
                    matOpDtype, matRegIdx, numElems));
                RETURN_IF_ERROR(this->gemvN1LoadColumnVectorSf(
                    sclType, hasSF, sfDtype, sfRegIdx, isFringe, j,
                    fringeMask));
                applyMatOp(opType, hasSF, isFringe, accumIdx, matRegIdx,
                           sfRegIdx, fringeMask);
            }
            return jitGeneratorError::success;
        };

        if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
            pathErr = emitStridedScalar();
        } else if (matElemSize < static_cast<int>(sizeof(int32_t))) {
            pathErr = emitStridedScalar();
        } else {
            auto emitGatherStrided = [&]() -> jitGeneratorError {
                if (this->maskPool) {
                    gatherMask0 = this->maskPool->acquireGuard();
                    gatherMask1 = this->maskPool->acquireGuard();
                }
                if (!gatherMask0.isValid() || !gatherMask1.isValid()) {
                    return jitGeneratorError::notSupported;
                }

                Xbyak::Label offsetsLabel;
                Xbyak::Label offsetsEndLabel;
                int64_t offsets[16] = { 0, 1, 2, 3, 4, 5, 6, 7,
                                        8, 9, 10, 11, 12, 13, 14, 15 };
                jit->jmp(offsetsEndLabel, jit->T_NEAR);
                { size_t r = jit->getSize() % 64; if (r) jit->nop(64 - r); }
                jit->L(offsetsLabel);
                jit->db(reinterpret_cast<uint8_t*>(&offsets), sizeof(offsets));
                jit->L(offsetsEndLabel);

                utils::registerGuard<RegType> off1Guard;
                RETURN_IF_ERROR(this->vecPool->acquireGuard(off1Guard));
                utils::registerGuard<RegType> off2Guard;
                RETURN_IF_ERROR(this->vecPool->acquireGuard(off2Guard));
                utils::registerGuard<RegType> scrReg2Guard;
                RETURN_IF_ERROR(this->vecPool->acquireGuard(scrReg2Guard));

                int off1 = off1Guard.idx();
                int off2 = off2Guard.idx();
                int scrReg2 = scrReg2Guard.idx();

                jit->vmovdqu32(RegType(off1),
                               jit->ptr[jit->rip + offsetsLabel]);
                jit->vmovdqu32(
                    RegType(off2),
                    jit->ptr[jit->rip + offsetsLabel + opBase::RegBytes]);
                jit->vpbroadcastq(RegType(scrReg2), this->regTmp3);
                jit->vpmullq(RegType(off1), RegType(off1), RegType(scrReg2));
                jit->vpmullq(RegType(off2), RegType(off2), RegType(scrReg2));

                jit->lea(this->regTmp3, jit->ptr[this->regTmp3 * 8]);
                if constexpr (KType
                              == utils::kernelInstrType::avx512_zmm_32_reg) {
                    jit->lea(this->regTmp3, jit->ptr[this->regTmp3 * 2]);
                }
                jit->mov(this->regTmp4, this->regTmp2);

                utils::registerGuard<RegType> dw1Guard, dw2Guard;
                int dw1 = -1, dw2 = -1;
                bool isFloat = (matOpDtype == DataType::f32);
                if (!isFloat) {
                    RETURN_IF_ERROR(this->vecPool->acquireGuard(dw1Guard));
                    RETURN_IF_ERROR(this->vecPool->acquireGuard(dw2Guard));
                    dw1 = dw1Guard.idx();
                    dw2 = dw2Guard.idx();
                }

                for (int j = 0; j < this->numRegsPerRow; j++) {
                    bool isFringe = (j >= this->numFullRegsPerRow);
                    int maskIdx = isFringe ? (j - this->numFullRegsPerRow) : 0;
                    int accumIdx = this->cRegStartIdx + j;
                    Xbyak::Opmask fringeMask = this->getFringeMask(maskIdx);

                    resetGatherMasks(isFringe, maskIdx);

                    if (isFloat) {
                        jit->vgatherqps(
                            halfRegType(matRegIdx)
                                | Xbyak::Opmask(gatherMask0.idx()),
                            jit->ptr[this->regTmp4 + RegType(off1) * 1]);
                        jit->vgatherqps(
                            halfRegType(scrReg2)
                                | Xbyak::Opmask(gatherMask1.idx()),
                            jit->ptr[this->regTmp4 + RegType(off2) * 1]);
                    } else {
                        jit->vpmovqd(halfRegType(dw1), RegType(off1));
                        jit->vpmovqd(halfRegType(dw2), RegType(off2));
                        jit->vpgatherdd(
                            halfRegType(matRegIdx)
                                | Xbyak::Opmask(gatherMask0.idx()),
                            jit->ptr[this->regTmp4 + halfRegType(dw1) * 1]);
                        jit->vpgatherdd(
                            halfRegType(scrReg2)
                                | Xbyak::Opmask(gatherMask1.idx()),
                            jit->ptr[this->regTmp4 + halfRegType(dw2) * 1]);
                    }

                    if constexpr (KType
                                  == utils::kernelInstrType::avx512_zmm_32_reg) {
                        if (isFloat) {
                            jit->vinsertf32x8(RegType(matRegIdx),
                                              RegType(matRegIdx),
                                              halfRegType(scrReg2), 1);
                        } else {
                            jit->vinserti32x8(RegType(matRegIdx),
                                              RegType(matRegIdx),
                                              halfRegType(scrReg2), 1);
                        }
                    } else {
                        if (isFloat) {
                            jit->vinsertf32x4(RegType(matRegIdx),
                                              RegType(matRegIdx),
                                              halfRegType(scrReg2), 1);
                        } else {
                            jit->vinserti32x4(RegType(matRegIdx),
                                              RegType(matRegIdx),
                                              halfRegType(scrReg2), 1);
                        }
                    }

                    convertGatheredAuxToF32(matOpDtype, matRegIdx);
                    RETURN_IF_ERROR(this->gemvN1LoadColumnVectorSf(
                        sclType, hasSF, sfDtype, sfRegIdx, isFringe, j,
                        fringeMask));
                    applyMatOp(opType, hasSF, isFringe, accumIdx, matRegIdx,
                               sfRegIdx, fringeMask);
                    jit->add(this->regTmp4, this->regTmp3);
                }

                gatherMask1 = utils::registerGuard<Xbyak::Opmask>();
                gatherMask0 = utils::registerGuard<Xbyak::Opmask>();
                return jitGeneratorError::success;
            };
            pathErr = emitGatherStrided();
        }
    }
    jit->L(doneLabel);
    return pathErr;
}

// ─────────────────────────────────────────────────────────────────────────────
// MatOps::gemvN1ColMajorPath - GEMV N=1 col-major auxiliary
// True Mx1 col-major (csC != 1) is contiguous along M. Public aocl_gemm
// column-major GEMV induces a transpose first (csC == 1): user M=1 becomes
// N=1 and the 1xN aux uses the row-major formula, so that arm emits
// gemvN1RowMajorPath.
// ─────────────────────────────────────────────────────────────────────────────
template<utils::kernelInstrType KType>
jitGeneratorError MatOps<KType>::gemvN1ColMajorPath(
    matOpType opType, matOpScaleType sclType, bool hasSF,
    DataType sfDtype, DataType matOpDtype, int matRegIdx, int sfRegIdx)
{
    auto* jit = this->jit;
    const int matElemSize = opBase::getElementSize(matOpDtype);

    Xbyak::Label inducedLabel, allDoneLabel;
    jitGeneratorError pathErr = jitGeneratorError::success;

    jit->cmp(this->regcsC, 1);
    jit->je(inducedLabel, jit->T_NEAR);

    jit->mov(this->regTmp4, this->regTmp7);
    jit->imul(this->regTmp4, this->regTmp3);
    jit->lea(this->regTmp4,
             jit->ptr[this->regTmp4 + this->regTmp6 * matElemSize]);
    jit->add(this->regTmp2, this->regTmp4);

    pathErr = this->gemvN1EmitContiguousAlongM(
        opType, sclType, hasSF, sfDtype, matOpDtype, matRegIdx, sfRegIdx);
    jit->jmp(allDoneLabel, jit->T_NEAR);

    jit->L(inducedLabel);
    jitGeneratorError rowErr = this->gemvN1RowMajorPath(
        opType, sclType, hasSF, sfDtype, matOpDtype, matRegIdx, sfRegIdx);
    if (pathErr == jitGeneratorError::success) {
        pathErr = rowErr;
    }
    jit->L(allDoneLabel);
    return pathErr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Op: GeluErf -- 0.5 * x * (1 + erf(x / sqrt(2)))
// Bottom-up order: callees before callers so specializations are visible.
// ═══════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// GeluErf::polyEvalHorner16 -- Degree-16 Horner in double precision
// poly = (((c15*x + c14)*x + c13)*x + ... + c0) * x
// ─────────────────────────────────────────────────────────────────────────────

template<utils::kernelInstrType KType>
void
GeluErf<KType>::polyEvalHorner16(int r, int c1, int c2)
{
    auto* jit = this->jit;

    jit->vbroadcastsd(RegType(c1), this->erfAddr(dlpgemmErfOff + 15 * (int)sizeof(double)));
    jit->vbroadcastsd(RegType(c2), this->erfAddr(dlpgemmErfOff + 14 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c2), RegType(r), RegType(c1));

    jit->vbroadcastsd(RegType(c1), this->erfAddr(dlpgemmErfOff + 13 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c1), RegType(r), RegType(c2));

    jit->vbroadcastsd(RegType(c2), this->erfAddr(dlpgemmErfOff + 12 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c2), RegType(r), RegType(c1));

    jit->vbroadcastsd(RegType(c1), this->erfAddr(dlpgemmErfOff + 11 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c1), RegType(r), RegType(c2));

    jit->vbroadcastsd(RegType(c2), this->erfAddr(dlpgemmErfOff + 10 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c2), RegType(r), RegType(c1));

    jit->vbroadcastsd(RegType(c1), this->erfAddr(dlpgemmErfOff + 9 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c1), RegType(r), RegType(c2));

    jit->vbroadcastsd(RegType(c2), this->erfAddr(dlpgemmErfOff + 8 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c2), RegType(r), RegType(c1));

    jit->vbroadcastsd(RegType(c1), this->erfAddr(dlpgemmErfOff + 7 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c1), RegType(r), RegType(c2));

    jit->vbroadcastsd(RegType(c2), this->erfAddr(dlpgemmErfOff + 6 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c2), RegType(r), RegType(c1));

    jit->vbroadcastsd(RegType(c1), this->erfAddr(dlpgemmErfOff + 5 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c1), RegType(r), RegType(c2));

    jit->vbroadcastsd(RegType(c2), this->erfAddr(dlpgemmErfOff + 4 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c2), RegType(r), RegType(c1));

    jit->vbroadcastsd(RegType(c1), this->erfAddr(dlpgemmErfOff + 3 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c1), RegType(r), RegType(c2));

    jit->vbroadcastsd(RegType(c2), this->erfAddr(dlpgemmErfOff + 2 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c2), RegType(r), RegType(c1));

    jit->vbroadcastsd(RegType(c1), this->erfAddr(dlpgemmErfOff + 1 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c1), RegType(r), RegType(c2));

    jit->vbroadcastsd(RegType(c2), this->erfAddr(dlpgemmErfOff + 0 * (int)sizeof(double)));
    jit->vfmadd231pd(RegType(c2), RegType(r), RegType(c1));

    jit->vmulpd(RegType(r), RegType(c2), RegType(r));
}

// ─────────────────────────────────────────────────────────────────────────────
// GeluErf::erf -- AVX512-ZMM specialization (piecewise f32 polynomial)
// Uses VPERMT2PS to select coefficients from 24-region piecewise polynomial.
// ─────────────────────────────────────────────────────────────────────────────

template<>
inline void
GeluErf<utils::kernelInstrType::avx512_zmm_32_reg>::erf(
    int y, int r, int c1, int c2,
    int x, int r2, int z, int dn, int q)
{
    using ZmmReg = Xbyak::Zmm;

    // Absolute value and sign extraction
    jit->vpbroadcastd(ZmmReg(c2), this->erfAddr(erfF32ConstantsOff + 1 * (int)sizeof(uint32_t)));  // abs_mask
    jit->vpandd(ZmmReg(x), ZmmReg(r), ZmmReg(c2));

    jit->vpbroadcastd(ZmmReg(c1), this->erfAddr(erfF32ConstantsOff + 2 * (int)sizeof(uint32_t)));  // sign_mask
    jit->vpandd(ZmmReg(c1), ZmmReg(r), ZmmReg(c1));

    // Clamp to upper bound (7.0)
    jit->vbroadcastss(ZmmReg(c2), this->erfAddr(erfF32ConstantsOff + 3 * (int)sizeof(uint32_t)));  // rbound
    Xbyak::Opmask erfMask(erfCmpMaskIdx);
    jit->vcmpps(erfMask, ZmmReg(x), ZmmReg(c2), 0x1E);
    jit->vblendmps(ZmmReg(x) | erfMask, ZmmReg(x), ZmmReg(c2));

    // Compute region indices
    jit->vpbroadcastd(ZmmReg(r2), this->erfAddr(erfF32ConstantsOff + 0 * (int)sizeof(uint32_t)));  // erf_idx_bias
    jit->vpaddd(ZmmReg(r2), ZmmReg(x), ZmmReg(r2));
    jit->vpsrad(ZmmReg(r2), ZmmReg(r2), 21);

    // Clamp indices >= 0
    jit->vpxord(ZmmReg(c2), ZmmReg(c2), ZmmReg(c2));
    jit->vpmaxsd(ZmmReg(r2), ZmmReg(r2), ZmmReg(c2));

    // Horner's method with VPERMT2PS coefficient selection
    jit->vmovups(ZmmReg(z), this->erfAddr(erfF32CoeffsOff + 5 * 32 * (int)sizeof(uint32_t)));
    jit->vmovups(ZmmReg(dn), this->erfAddr(erfF32CoeffsOff + (5 * 32 + 16) * (int)sizeof(uint32_t)));
    jit->vmovdqa32(ZmmReg(c2), ZmmReg(r2));
    jit->vpermt2ps(ZmmReg(z), ZmmReg(c2), ZmmReg(dn));
    jit->vmovups(ZmmReg(q), ZmmReg(z));

    for (int deg = 4; deg >= 0; deg--) {
        jit->vmovups(ZmmReg(z), this->erfAddr(erfF32CoeffsOff + deg * 32 * (int)sizeof(uint32_t)));
        jit->vmovups(ZmmReg(dn), this->erfAddr(erfF32CoeffsOff + (deg * 32 + 16) * (int)sizeof(uint32_t)));
        jit->vmovdqa32(ZmmReg(c2), ZmmReg(r2));
        jit->vpermt2ps(ZmmReg(z), ZmmReg(c2), ZmmReg(dn));
        jit->vfmadd213ps(ZmmReg(q), ZmmReg(x), ZmmReg(z));
    }

    // Restore sign
    jit->vxorps(ZmmReg(y), ZmmReg(q), ZmmReg(c1));
}

// ─────────────────────────────────────────────────────────────────────────────
// GeluErf::erf -- Generic (AVX2 / AVX512-YMM): double-precision Horner
// ─────────────────────────────────────────────────────────────────────────────

template<utils::kernelInstrType KType>
void
GeluErf<KType>::erf(
    int y, int r, int c1, int c2,
    int x, int r2, [[maybe_unused]] int z, [[maybe_unused]] int dn, [[maybe_unused]] int q)
{
    auto* jit = this->jit;

    jit->mov(this->regTmp5Half, 0x7FFFFFFF);
    jit->vmovd(halfRegType(c2), this->regTmp5Half);
    jit->vpbroadcastd(RegType(c2), halfRegType(c2));
    jit->vandps(RegType(r2), RegType(r), RegType(c2));

    jit->vcvtps2pd(RegType(y), halfRegType(r2));
    // vextractf128 is VEX-only (regs 0-15); use vextractf32x4 for AVX-512
    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        jit->vextractf128(halfRegType(x), RegType(r2), 0x01);
    } else {
        jit->vextractf32x4(halfRegType(x), RegType(r2), 0x01);
    }
    jit->vcvtps2pd(RegType(x), halfRegType(x));

    polyEvalHorner16(y, c1, c2);
    polyEvalHorner16(x, c1, c2);

    // vinsertf128 is VEX-only; use vinsertf32x4 for AVX-512
    jit->vcvtpd2ps(halfRegType(y), RegType(y));
    jit->vcvtpd2ps(halfRegType(x), RegType(x));
    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        jit->vinsertf128(RegType(y), RegType(y), halfRegType(x), 0x01);
    } else {
        jit->vinsertf32x4(RegType(y), RegType(y), halfRegType(x), 0x01);
    }

    jit->mov(this->regTmp4Half, 0x407AD447);
    jit->vmovd(halfRegType(c2), this->regTmp4Half);
    jit->vpbroadcastd(RegType(c2), halfRegType(c2));

    // vcmpps(ymm)+vblendvps are VEX-only; AVX-512 uses kmask+vblendmps
    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        jit->vcmpps(RegType(c1), RegType(c2), RegType(r2), 0x01);

        jit->vbroadcastss(RegType(c2), this->erfAddr(1 * (int)sizeof(float)));  // 1.0
        jit->vblendvps(RegType(y), RegType(y), RegType(c2), RegType(c1));

        jit->vcmpps(RegType(c1), RegType(c2), RegType(y), 0x01);
        jit->vblendvps(RegType(y), RegType(y), RegType(c2), RegType(c1));
    } else {
        Xbyak::Opmask erfMask(erfCmpMaskIdx);
        jit->vcmpps(erfMask, RegType(c2), RegType(r2), 0x01);

        jit->vbroadcastss(RegType(c2), this->erfAddr(1 * (int)sizeof(float)));  // 1.0
        jit->vblendmps(RegType(y) | erfMask, RegType(y), RegType(c2));

        jit->vcmpps(erfMask, RegType(c2), RegType(y), 0x01);
        jit->vblendmps(RegType(y) | erfMask, RegType(y), RegType(c2));
    }

    // Restore sign
    jit->mov(this->regTmp4Half, 0x80000000);
    jit->vmovd(halfRegType(c2), this->regTmp4Half);
    jit->vpbroadcastd(RegType(c2), halfRegType(c2));
    jit->vandps(RegType(c1), RegType(r), RegType(c2));

    jit->vorps(RegType(y), RegType(c1), RegType(y));
}

// ─────────────────────────────────────────────────────────────────────────────
// GeluErf::geluErfF32 -- AVX512-ZMM specialization (no 1/sqrt2 pre-scaling)
// ERF coefficients approximate erf(x/sqrt(2)) directly.
// ─────────────────────────────────────────────────────────────────────────────

template<>
inline void
GeluErf<utils::kernelInstrType::avx512_zmm_32_reg>::geluErfF32(
    int reg, int xtanh, int c1, int c2,
    int x, [[maybe_unused]] int r, int r2, int z, int dn, int q)
{
    using ZmmReg = Xbyak::Zmm;

    jit->vxorps(ZmmReg(xtanh), ZmmReg(xtanh), ZmmReg(xtanh));

    erf(xtanh, reg, c1, c2, x, r2, z, dn, q);

    jit->vbroadcastss(ZmmReg(c2), this->erfAddr(1 * (int)sizeof(float)));  // 1.0
    jit->vaddps(ZmmReg(r2), ZmmReg(xtanh), ZmmReg(c2));

    jit->vmulps(ZmmReg(r2), ZmmReg(r2), ZmmReg(reg));
    jit->vbroadcastss(ZmmReg(c2), this->erfAddr(2 * (int)sizeof(float)));  // 0.5
    jit->vmulps(ZmmReg(reg), ZmmReg(r2), ZmmReg(c2));
}

// ─────────────────────────────────────────────────────────────────────────────
// GeluErf::geluErfF32 -- Generic (AVX2 / AVX512-YMM): pre-scale by 1/sqrt(2)
// ─────────────────────────────────────────────────────────────────────────────

template<utils::kernelInstrType KType>
void
GeluErf<KType>::geluErfF32(
    int reg, int xtanh, int c1, int c2,
    int x, int r, int r2, int z, int dn, int q)
{
    auto* jit = this->jit;

    jit->vbroadcastss(RegType(c1), this->erfAddr(0 * (int)sizeof(float)));  // 1/sqrt(2)
    jit->vmulps(RegType(r), RegType(reg), RegType(c1));

    jit->vxorps(RegType(xtanh), RegType(xtanh), RegType(xtanh));

    erf(xtanh, r, c1, c2, x, r2, z, dn, q);

    jit->vbroadcastss(RegType(c2), this->erfAddr(1 * (int)sizeof(float)));  // 1.0
    jit->vaddps(RegType(r2), RegType(xtanh), RegType(c2));

    jit->vmulps(RegType(r2), RegType(r2), RegType(reg));
    jit->vbroadcastss(RegType(c2), this->erfAddr(2 * (int)sizeof(float)));  // 0.5
    jit->vmulps(RegType(reg), RegType(r2), RegType(c2));
}

// ─────────────────────────────────────────────────────────────────────────────
// GeluErf::generateImpl() -- Entry point
// ─────────────────────────────────────────────────────────────────────────────

template<utils::kernelInstrType KType>
jitGeneratorError
GeluErf<KType>::generateImpl([[maybe_unused]] kernelOpsMetaData& op)
{
    if constexpr (Traits::hasMaskSupport) {
        if (erfCmpMaskIdx < 0)
            return jitGeneratorError::notSupported;
    }

    this->requestTable(this->TABLE_ERF);

    RETURN_IF_ERROR(this->vecPool->applyOp(NUM_SCRATCH_NEEDED, nullptr,
        [this](int reg, const int* s, int) {
            int x_tanh = s[0], c1 = s[1], c2 = s[2], x = s[3];
            int r = s[4], r2 = s[5], z = s[6], dn = s[7], q = s[8];
            geluErfF32(reg, x_tanh, c1, c2, x, r, r2, z, dn, q);
        }));

    return jitGeneratorError::success;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Shared Elementwise Utilities (expF, polyEval6, tanhF)
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::polyEval6(
    int const1, int const2, int r, int r2, int z, int q)
{
    jit->vmulps(RegType(r2), RegType(r), RegType(r));

    jit->vbroadcastss(RegType(const1), expAddr(3 * (int)sizeof(float)));
    jit->vbroadcastss(RegType(const2), expAddr(2 * (int)sizeof(float)));

    jit->vmovups(RegType(q), RegType(const2));
    jit->vfmadd231ps(RegType(q), RegType(const1), RegType(r));

    jit->vbroadcastss(RegType(const1), expAddr(1 * (int)sizeof(float)));
    jit->vbroadcastss(RegType(const2), expAddr(0 * (int)sizeof(float)));

    jit->vmovups(RegType(z), RegType(const2));
    jit->vfmadd231ps(RegType(z), RegType(const1), RegType(r));

    jit->vfmadd231ps(RegType(z), RegType(r2), RegType(q));

    jit->vmulps(RegType(r2), RegType(r2), RegType(r2));

    jit->vbroadcastss(RegType(const1), expAddr(5 * (int)sizeof(float)));
    jit->vbroadcastss(RegType(const2), expAddr(4 * (int)sizeof(float)));

    jit->vfmadd231ps(RegType(const2), RegType(const1), RegType(r));

    jit->vfmadd231ps(RegType(z), RegType(const2), RegType(r2));
    jit->vmovups(RegType(r), RegType(z));
}


template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::expF(
    int x, int const1, int const2, int r, int r2, int z, int dn, int q,
    int expCmpMaskIdx)
{
    jit->vbroadcastss(RegType(const1),
                      geluAddr(geluMacrosOff + 0 * (int)sizeof(float)));

    jit->vmulps(RegType(z), RegType(x), RegType(const1));

    jit->vbroadcastss(RegType(const2),
                      geluAddr(geluMacrosOff + 1 * (int)sizeof(float)));

    jit->vaddps(RegType(dn), RegType(z), RegType(const2));

    jit->vsubps(RegType(r), RegType(dn), RegType(const2));
    jit->vsubps(RegType(r), RegType(z), RegType(r));

    polyEval6(const1, const2, r, r2, z, q);

    jit->vpslld(RegType(dn), RegType(dn), 0x17);

    jit->vpaddd(RegType(q), RegType(r), RegType(dn));

    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        jit->vpbroadcastd(RegType(const1),
                          geluAddr(geluMacrosOff + 3 * (int)sizeof(float)));

        jit->vcmpps(RegType(const1), RegType(const1), RegType(x), 0x01);

        jit->vbroadcastss(RegType(const2),
                          geluAddr(geluMacrosOff + 4 * (int)sizeof(float)));

        jit->vblendvps(RegType(q), RegType(q), RegType(const2), RegType(const1));

        jit->vbroadcastss(RegType(const1),
                          geluAddr(geluMacrosOff + 2 * (int)sizeof(float)));

        jit->vcmpps(RegType(const1), RegType(x), RegType(const1), 0x01);

        jit->vxorps(RegType(const2), RegType(const2), RegType(const2));

        jit->vblendvps(RegType(q), RegType(q), RegType(const2), RegType(const1));
    } else {
        Xbyak::Opmask expMask(expCmpMaskIdx);

        jit->vpxorq(RegType(const2), RegType(const2), RegType(const2));

        jit->vpbroadcastd(RegType(const1),
                          geluAddr(geluMacrosOff + 2 * (int)sizeof(float)));

        jit->vcmpps(expMask, RegType(const1), RegType(x), 0x06);

        jit->vpandd(RegType(q) | expMask, RegType(q), RegType(const2));

        jit->vbroadcastss(RegType(const1),
                          geluAddr(geluMacrosOff + 3 * (int)sizeof(float)));

        jit->vcmpps(expMask, RegType(const1), RegType(x), 0x06);

        jit->vbroadcastss(RegType(x),
                          geluAddr(geluMacrosOff + 4 * (int)sizeof(float)));

        jit->vpxord(RegType(x) | expMask, RegType(q), RegType(const2));
        jit->vmovups(RegType(q), RegType(x));
    }
}


template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::tanhF(
    int x_tanh, int x, int const1, int const2,
    int r, int r2, int z, int dn, int q,
    int expCmpMaskIdx)
{
    jit->vbroadcastss(RegType(const1), geluAddr(2 * (int)sizeof(float)));

    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        jit->vbroadcastss(RegType(const2), geluAddr(7 * (int)sizeof(float)));
        jit->vandnps(RegType(x), RegType(const2), RegType(x_tanh));
    } else {
        jit->mov(regTmp5Half, 0x7FFFFFFF);
        jit->vpbroadcastd(RegType(const2), regTmp5Half);
        jit->vpandd(RegType(x), RegType(x_tanh), RegType(const2));
    }

    jit->vmulps(RegType(x), RegType(x), RegType(const1));

    expF(x, const1, const2, r, r2, z, dn, q, expCmpMaskIdx);

    jit->mov(regTmp4Half, -1);
    jit->vbroadcastss(RegType(const1), geluAddr(4 * (int)sizeof(float)));

    jit->vaddps(RegType(z), RegType(q), RegType(const1));

    jit->vbroadcastss(RegType(const2), geluAddr(5 * (int)sizeof(float)));

    jit->vaddps(RegType(r), RegType(z), RegType(const2));

    jit->vdivps(RegType(z), RegType(z), RegType(r));

    jit->vmulps(RegType(z), RegType(z), RegType(const1));

    // expF's polynomial can undershoot 1.0 near zero, making the magnitude
    // slightly negative. Clamp it before applying the input sign so tanh
    // remains odd and monotonic around zero. Keep z as the second vmaxps
    // operand so NaNs propagate instead of being replaced by zero.
    jit->vxorps(RegType(const2), RegType(const2), RegType(const2));
    jit->vmaxps(RegType(z), RegType(const2), RegType(z));

    if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
        jit->mov(regTmp4Half, -2147483648);
        jit->movd(Xbyak::Xmm(const1), regTmp4Half);
        jit->vpbroadcastd(RegType(const1), Xbyak::Xmm(const1));
        jit->vandps(RegType(q), RegType(x_tanh), RegType(const1));
    } else {
        jit->mov(regTmp4Half, -2147483648);
        jit->vpbroadcastd(RegType(const1), regTmp4Half);
        jit->vpandd(RegType(q), RegType(x_tanh), RegType(const1));
    }

    jit->vxorps(RegType(x_tanh), RegType(q), RegType(z));
}


template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::broadcastScalarInt32andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest)
{
    jit->vpbroadcastd(dest, addr);
    jit->vcvtdq2ps(dest, dest);
}


template<utils::kernelInstrType KType>
void
kernelOpsGeneratorX86<KType>::loadVectorInt32andConvertToF32(
    const Xbyak::Address& addr, const RegType& dest,
    bool useMaskOp, const Xbyak::Opmask& mask)
{
    loadVectorFloat32(addr, dest, useMaskOp, mask);
    jit->vcvtdq2ps(dest, dest);
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: Relu -- max(0, x)
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
jitGeneratorError
Relu<KType>::generateImpl([[maybe_unused]] kernelOpsMetaData& op)
{
    utils::registerGuard<RegType> zeroGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(zeroGuard));

    RegType zeroReg(zeroGuard.idx());
    this->jit->vxorps(zeroReg, zeroReg, zeroReg);

    for (int i = 0; i < this->cRegCount; i++) {
        RegType acc(this->cRegStartIdx + i);
        this->jit->vmaxps(acc, acc, zeroReg);
    }
    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: Swish -- x * sigmoid(alpha * x)
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
void
Swish<KType>::swishF32(
    int reg, int x_tanh, int x, int const1, int const2,
    int r, int r2, int z, int dn, int q)
{
    auto* jit = this->jit;

    jit->vxorps(RegType(x), RegType(x), RegType(x));
    jit->vfnmadd231ps(RegType(x), RegType(reg), RegType(x_tanh));

    this->expF(x, const1, const2, r, r2, z, dn, q, expCmpMaskIdx);

    jit->vbroadcastss(RegType(const1), this->geluAddr(6 * (int)sizeof(float)));
    jit->vaddps(RegType(q), RegType(q), RegType(const1));
    jit->vdivps(RegType(reg), RegType(reg), RegType(q));
}

template<utils::kernelInstrType KType>
jitGeneratorError
Swish<KType>::generateImpl(kernelOpsMetaData& op)
{
    if constexpr (Traits::hasMaskSupport) {
        if (expCmpMaskIdx < 0)
            return jitGeneratorError::notSupported;
    }

    this->requestTable(this->TABLE_GELU | this->TABLE_EXP);

    this->jit->mov(this->regTmp1,
                   this->jit->ptr[this->regkernelOpsList
                                  + offsetof(dlp_gemm_post_op, op_args2)]);

    utils::registerGuard<RegType> alphaGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(alphaGuard));
    int alphaIdx = alphaGuard.idx();
    RETURN_IF_ERROR(this->broadcastScalar(op.paramStorageDt,
                          this->jit->ptr[this->regTmp1], RegType(alphaIdx)));

    RETURN_IF_ERROR(this->vecPool->applyOp(NUM_SCRATCH_NEEDED - 1,
        nullptr,
        [this, alphaIdx](int reg, const int* s, int) {
            int x = s[0], c1 = s[1], c2 = s[2];
            int r = s[3], r2 = s[4], z = s[5], dn = s[6], q = s[7];
            swishF32(reg, alphaIdx, x, c1, c2, r, r2, z, dn, q);
        }));

    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: GatedSwiglu -- fused GLU: out[j] = silu(gate[j]) * up[j]
//   gate[j] = acc[2j] (even lanes), up[j] = acc[2j+1] (odd lanes).
//
// The compute de-interleaves each accumulator's (gate, up) lane pairs, applies
// SiLU (= swish with alpha=1) to the gate lanes, and multiplies by the up
// lanes -- leaving the half-width result packed in the low lanes of each
// accumulator. The per-dtype generator's storeHalfWidthResult() writes the low
// half out (selected via params.storeHalfWidthResults).
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
jitGeneratorError
GatedSwiglu<KType>::generateImpl(kernelOpsMetaData& op)
{
    // De-interleaving the (gate, up) lane pairs needs vpermps, which requires a
    // 256-/512-bit vector. Narrower configs are not supported.
    if constexpr (Traits::regBytes < 32) {
        return jitGeneratorError::notSupported;
    } else {
        // swishF32() reuses the GELU + EXP tables; the de-interleave indices
        // live in TABLE_GLU.
        this->requestTable(this->TABLE_GELU | this->TABLE_EXP
                           | this->TABLE_GLU);

        // Compose the f32 swish kernel. The local Swish shares this generator's
        // jit pointer and register pools (copied by the strategy ctor) and owns
        // its own exp-compare mask.
        Swish<KType> sw(*this);
        if constexpr (Traits::hasMaskSupport) {
            if (sw.expCmpMaskIdx < 0)
                return jitGeneratorError::notSupported;
        }

        // Column-major (m/n swapped -> C^T): gate/up land across accumulator
        // ROWS (gate=even, up=odd), not lanes. Pass 1 SiLUs gate rows; Pass 2
        // compacts (gate 2i)*(up 2i+1) into row i; storeHalfWidthResultAlongM
        // writes the low MR/2 rows. GEMM-only: GEMV N1 reduces each row to a
        // scalar packed into LANES, so there the vpermps de-interleave applies.
        if (op.cMatFormat == storageFormat::colMajor && !this->isGEMVN1()) {
            const int base = this->cRegStartIdx;
            const int nrpr = this->numRegsPerRow;
            const int rows = this->MR;

            // SiLU scale alpha = 1.0, taken from the GLU-owned constant table
            // (glu_consts[3]) so it does not depend on the gelu pool layout.
            utils::registerGuard<RegType> alphaGuard;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(alphaGuard));
            const int alpha = alphaGuard.idx();
            this->jit->vbroadcastss(RegType(alpha), this->gluConstAddr(3));

            // Pass 1: SiLU the even (gate) rows in place; odd (up) rows survive
            // intact (applyOp's rotation preserves every row across spill).
            RETURN_IF_ERROR(this->vecPool->applyOp(
                Swish<KType>::NUM_SCRATCH_NEEDED - 1, nullptr,
                [&sw, alpha, base, nrpr](int reg, const int* s, int) {
                    if ((((reg - base) / nrpr) & 1) == 0) {
                        int x = s[0], c1 = s[1], c2 = s[2];
                        int r = s[3], r2 = s[4], z = s[5], dn = s[6], q = s[7];
                        sw.swishF32(reg, alpha, x, c1, c2, r, r2, z, dn, q);
                    }
                }));

            // Pass 2: out[i] = silu(gate[2i]) * up[2i+1] into the low MR/2 rows.
            // Writing row i (< MR/2) never clobbers an unread source row.
            for (int i = 0; i < rows / 2; ++i) {
                for (int j = 0; j < nrpr; ++j) {
                    int gate = base + (2 * i) * nrpr + j;
                    int up   = base + (2 * i + 1) * nrpr + j;
                    int out  = base + i * nrpr + j;
                    this->jit->vmulps(RegType(out), RegType(gate),
                                      RegType(up));
                }
            }
            return jitGeneratorError::success;
        }

        const int regBytes = Traits::regBytes;

        // Loop-invariant registers, acquired outside applyOp so swishF32's
        // scratch budget stays separate: the even/odd de-interleave indices,
        // the SiLU alpha (= 1.0), and a scratch holding the `up` lane group.
        utils::registerGuard<RegType> evenGuard, oddGuard, alphaGuard, upGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(evenGuard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(oddGuard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(alphaGuard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(upGuard));
        const int evenIdx = evenGuard.idx();
        const int oddIdx  = oddGuard.idx();
        const int alpha   = alphaGuard.idx();
        const int up      = upGuard.idx();

        // even -> gate lanes packed low; odd -> up lanes packed low.
        this->jit->vmovups(RegType(evenIdx), this->gluAddr(0));
        this->jit->vmovups(RegType(oddIdx), this->gluAddr(regBytes));
        // SiLU == swish with alpha = 1.0, taken from the GLU-owned constant
        // table (glu_consts[3]) so it does not depend on the gelu pool
        // layout.
        this->jit->vbroadcastss(RegType(alpha), this->gluConstAddr(3));

        RETURN_IF_ERROR(this->vecPool->applyOp(
            Swish<KType>::NUM_SCRATCH_NEEDED - 1, nullptr,
            [this, &sw, evenIdx, oddIdx, alpha, up](int reg, const int* s, int) {
                int x = s[0], c1 = s[1], c2 = s[2];
                int r = s[3], r2 = s[4], z = s[5], dn = s[6], q = s[7];
                // De-interleave: up = acc[odd]; gate overwrites acc = acc[even].
                this->jit->vpermps(RegType(up), RegType(oddIdx), RegType(reg));
                this->jit->vpermps(RegType(reg), RegType(evenIdx), RegType(reg));
                // SiLU(gate) then gate * up -> low half-width lanes. The
                // de-interleave leaves a duplicate of the result in the upper
                // half (and garbage in masked-tail lanes), but only the valid
                // low lanes are ever read back: storeHalfWidthResult() writes
                // exactly the low N/2 lanes for full registers and the r/2
                // masked lanes for the fringe, so the invalid lanes need no
                // cleanup here.
                sw.swishF32(reg, alpha, x, c1, c2, r, r2, z, dn, q);
                this->jit->vmulps(RegType(reg), RegType(reg), RegType(up));
            }));

        return jitGeneratorError::success;
    }
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: GatedSwigluAndMul -- gpt-oss / OpenAI clamped GLU (vLLM swigluoai_and_mul):
//   out[j] = (clip(up[j], -limit, +limit) + 1)
//            * clip(gate[j], max=limit) * sigmoid(alpha * clip(gate[j], max=limit))
//   gate[j] = acc[2j] (even lanes), up[j] = acc[2j+1] (odd lanes).
//
// Mirrors GatedSwiglu (same de-interleave + SiLU(gate)*up skeleton) with three
// additions: clamp gate (max=limit), clamp up ([-limit, +limit]) then (up+1),
// and the OAI SiLU scale alpha=1.702 instead of 1.0. The gpt-oss constants
// (alpha, limit, +1 bias) are fixed by spec, so they are baked into the kernel
// (gen::tables::glu_consts) rather than read from runtime post-op args. One
// extra loop-invariant register (`limit`) over GatedSwiglu; the per-iteration
// -limit and 1.0 reuse the Swish scratch.
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
jitGeneratorError
GatedSwigluAndMul<KType>::generateImpl(kernelOpsMetaData& op)
{
    // De-interleaving the (gate, up) lane pairs needs vpermps, which requires a
    // 256-/512-bit vector. Narrower configs are not supported.
    if constexpr (Traits::regBytes < 32) {
        return jitGeneratorError::notSupported;
    } else {
        // swishF32() reuses the GELU + EXP tables; the de-interleave indices
        // and the baked OAI scalars live in TABLE_GLU.
        this->requestTable(this->TABLE_GELU | this->TABLE_EXP
                           | this->TABLE_GLU);

        Swish<KType> sw(*this);
        if constexpr (Traits::hasMaskSupport) {
            if (sw.expCmpMaskIdx < 0)
                return jitGeneratorError::notSupported;
        }

        // Column-major (m/n swapped -> C^T): gate/up land across accumulator
        // ROWS (gate=even, up=odd), not lanes. Pass 1 clamps+SiLUs gate rows,
        // clamps+biases up rows; Pass 2 compacts (gate 2i)*(up 2i+1) into row i;
        // storeHalfWidthResultAlongM writes the low MR/2 rows. OAI consts
        // (glu_consts): [0]=limit 7, [1]=-limit, [2]=1.702, [3]=+1.
        // GEMM-only: GEMV N1 packs rows into LANES, so the vpermps path applies.
        if (op.cMatFormat == storageFormat::colMajor && !this->isGEMVN1()) {
            const int base = this->cRegStartIdx;
            const int nrpr = this->numRegsPerRow;
            const int rows = this->MR;

            utils::registerGuard<RegType> alphaGuard, limitGuard;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(alphaGuard));
            RETURN_IF_ERROR(this->vecPool->acquireGuard(limitGuard));
            const int alpha = alphaGuard.idx();
            const int limit = limitGuard.idx();
            this->jit->vbroadcastss(RegType(alpha), this->gluConstAddr(2));
            this->jit->vbroadcastss(RegType(limit), this->gluConstAddr(0));

            RETURN_IF_ERROR(this->vecPool->applyOp(
                Swish<KType>::NUM_SCRATCH_NEEDED - 1, nullptr,
                [this, &sw, alpha, limit, base, nrpr](int reg, const int* s,
                                                      int) {
                    if ((((reg - base) / nrpr) & 1) == 0) {
                        // gate: clamp(max = limit) then SiLU(gate, alpha).
                        this->jit->vminps(RegType(reg), RegType(reg),
                                          RegType(limit));
                        int x = s[0], c1 = s[1], c2 = s[2];
                        int r = s[3], r2 = s[4], z = s[5], dn = s[6], q = s[7];
                        sw.swishF32(reg, alpha, x, c1, c2, r, r2, z, dn, q);
                    } else {
                        // up: clamp([-limit, +limit]) then (up + 1). s[0] is a
                        // transient (the up rows skip swishF32, so the full
                        // scratch set is free here).
                        this->jit->vminps(RegType(reg), RegType(reg),
                                          RegType(limit));
                        this->jit->vbroadcastss(RegType(s[0]),
                                                this->gluConstAddr(1));
                        this->jit->vmaxps(RegType(reg), RegType(reg),
                                          RegType(s[0]));
                        this->jit->vbroadcastss(RegType(s[0]),
                                                this->gluConstAddr(3));
                        this->jit->vaddps(RegType(reg), RegType(reg),
                                          RegType(s[0]));
                    }
                }));

            for (int i = 0; i < rows / 2; ++i) {
                for (int j = 0; j < nrpr; ++j) {
                    int gate = base + (2 * i) * nrpr + j;
                    int up   = base + (2 * i + 1) * nrpr + j;
                    int out  = base + i * nrpr + j;
                    this->jit->vmulps(RegType(out), RegType(gate),
                                      RegType(up));
                }
            }
            return jitGeneratorError::success;
        }

        const int regBytes = Traits::regBytes;

        // Loop-invariant registers: even/odd de-interleave indices, the SiLU
        // scale alpha, the `up` lane group, and the clamp limit.
        utils::registerGuard<RegType> evenGuard, oddGuard, alphaGuard, upGuard,
            limitGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(evenGuard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(oddGuard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(alphaGuard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(upGuard));
        RETURN_IF_ERROR(this->vecPool->acquireGuard(limitGuard));
        const int evenIdx = evenGuard.idx();
        const int oddIdx  = oddGuard.idx();
        const int alpha   = alphaGuard.idx();
        const int up      = upGuard.idx();
        const int limit   = limitGuard.idx();

        // even -> gate lanes packed low; odd -> up lanes packed low.
        this->jit->vmovups(RegType(evenIdx), this->gluAddr(0));
        this->jit->vmovups(RegType(oddIdx), this->gluAddr(regBytes));

        // Baked gpt-oss / OAI constants (gen::tables::glu_consts):
        //   [0] = limit (7.0f), [1] = -limit (-7.0f), [2] = alpha (1.702f).
        this->jit->vbroadcastss(RegType(alpha), this->gluConstAddr(2));
        this->jit->vbroadcastss(RegType(limit), this->gluConstAddr(0));

        RETURN_IF_ERROR(this->vecPool->applyOp(
            Swish<KType>::NUM_SCRATCH_NEEDED - 1, nullptr,
            [this, &sw, evenIdx, oddIdx, alpha, up, limit](int reg, const int* s,
                                                           int) {
                int x = s[0], c1 = s[1], c2 = s[2];
                int r = s[3], r2 = s[4], z = s[5], dn = s[6], q = s[7];
                // De-interleave: up = acc[odd]; gate overwrites acc = acc[even].
                this->jit->vpermps(RegType(up), RegType(oddIdx), RegType(reg));
                this->jit->vpermps(RegType(reg), RegType(evenIdx),
                                   RegType(reg));

                // gate.clamp(max = limit)
                this->jit->vminps(RegType(reg), RegType(reg), RegType(limit));

                // up.clamp(min = -limit, max = +limit), then (up + 1). c1 holds
                // -limit then the +1 bias (both baked in glu_consts);
                // consumed before swishF32 clobbers the scratch. `up` is
                // invariant, surviving the swish.
                this->jit->vminps(RegType(up), RegType(up), RegType(limit));
                this->jit->vbroadcastss(RegType(c1), this->gluConstAddr(1));
                this->jit->vmaxps(RegType(up), RegType(up), RegType(c1));
                this->jit->vbroadcastss(RegType(c1), this->gluConstAddr(3));
                this->jit->vaddps(RegType(up), RegType(up), RegType(c1));

                // SiLU(clamped gate) = swish(gate, alpha); then * (up + 1). The
                // de-interleave leaves a duplicate in the upper half (and
                // garbage in masked-tail lanes); storeHalfWidthResult() reads
                // only the valid low lanes, so no cleanup is needed here.
                sw.swishF32(reg, alpha, x, c1, c2, r, r2, z, dn, q);
                this->jit->vmulps(RegType(reg), RegType(reg), RegType(up));
            }));

        return jitGeneratorError::success;
    }
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: GeluTanh -- 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
void
GeluTanh<KType>::geluTanhF32(
    int reg, int x_tanh, int x, int const1, int const2,
    int r, int r2, int z, int dn, int q)
{
    auto* jit = this->jit;

    jit->vmulps(RegType(r2), RegType(reg), RegType(reg));
    jit->vmulps(RegType(r2), RegType(r2), RegType(reg));

    jit->vbroadcastss(RegType(const1), this->geluAddr(0 * (int)sizeof(float)));
    jit->vmovups(RegType(r), RegType(reg));
    jit->vfmadd231ps(RegType(r), RegType(r2), RegType(const1));

    jit->vbroadcastss(RegType(const2), this->geluAddr(1 * (int)sizeof(float)));
    jit->vmulps(RegType(x_tanh), RegType(r), RegType(const2));

    this->tanhF(x_tanh, x, const1, const2, r, r2, z, dn, q, expCmpMaskIdx);

    jit->vbroadcastss(RegType(const2), this->geluAddr(6 * (int)sizeof(float)));
    jit->vaddps(RegType(x_tanh), RegType(x_tanh), RegType(const2));
    jit->vmulps(RegType(x_tanh), RegType(x_tanh), RegType(reg));

    jit->vbroadcastss(RegType(const1), this->geluAddr(3 * (int)sizeof(float)));
    jit->vmulps(RegType(reg), RegType(x_tanh), RegType(const1));
}

template<utils::kernelInstrType KType>
jitGeneratorError
GeluTanh<KType>::generateImpl([[maybe_unused]] kernelOpsMetaData& op)
{
    if constexpr (Traits::hasMaskSupport) {
        if (expCmpMaskIdx < 0)
            return jitGeneratorError::notSupported;
    }

    this->requestTable(this->TABLE_GELU | this->TABLE_EXP);

    RETURN_IF_ERROR(this->vecPool->applyOp(NUM_SCRATCH_NEEDED, nullptr,
        [this](int reg, const int* s, int) {
            int x_tanh = s[0], c1 = s[1], c2 = s[2], x = s[3];
            int r = s[4], r2 = s[5], z = s[6], dn = s[7], q = s[8];
            geluTanhF32(reg, x_tanh, c1, c2, x, r, r2, z, dn, q);
        }));

    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: Mish -- x * tanh(softplus(x))
//
// Derivation. With y = softplus(x) = ln(1+e^x), the identity
// tanh(y) = (e^(2y) - 1) / (e^(2y) + 1) and e^(2y) = (1+e^x)² collapse
// Mish to a rational in e^x. Substituting u = exp(-|x|) ∈ (0, 1] then
// splits the factor by sign:
//     x >= 0:  factor = (2u + 1)  / (2u² + 2u + 1)
//     x <  0:  factor = (u² + 2u) / (u² + 2u + 2)
// Both share N₀ = u²+2u, D₀ = N₀+2 and differ only by δ = 1 - u²:
//     (N_pos, D_pos) = (N₀+δ, D₀-δ),   (N_neg, D_neg) = (N₀, D₀).
// A masked add/sub picks the correct branch per lane; mish = x * N/D
// restores the sign through the original operand.
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
void
Mish<KType>::mishF32(
    int reg, int const1, int const2, int x,
    int r, int r2, int z, int dn, int q)
{
    auto* jit = this->jit;

    // Absolute value and negation: x = -|reg|, reg preserved
    jit->vbroadcastss(RegType(const2),
                      this->geluAddr(7 * (int)sizeof(float)));   // -0.0f
    jit->vorps(RegType(x), RegType(reg), RegType(const2));

    // Bounded exponential: q = u = exp(-|reg|) ∈ (0, 1]
    this->expF(x, const1, const2, r, r2, z, dn, q, expCmpMaskIdx);

    // Shared rational pair: r2 = N₀ = u² + 2u, z = D₀ = N₀ + 2
    jit->vbroadcastss(RegType(const1),
                      this->geluAddr(5 * (int)sizeof(float))); // 2.0f
    jit->vmulps(RegType(r),   RegType(q),  RegType(q));        // r  = u²
    jit->vmovups(RegType(r2), RegType(r));                     // r2 = u²
    jit->vfmadd231ps(RegType(r2), RegType(q), RegType(const1)); // r2 = u² + 2u (N₀)
    jit->vaddps(RegType(z),  RegType(r2), RegType(const1));    // z  = N₀ + 2  (D₀)

    // Bridge term: dn = δ = 1 - u²
    jit->vbroadcastss(RegType(const2),
                      this->geluAddr(6 * (int)sizeof(float))); // 1.0f
    jit->vsubps(RegType(dn), RegType(const2), RegType(r));     // dn = 1 - u² (δ)

    // Positive-domain fold: where reg >= 0, N += δ and D -= δ
    if constexpr (Traits::hasMaskSupport) {
        Xbyak::Opmask posMask(expCmpMaskIdx);
        jit->vxorps(RegType(const1), RegType(const1), RegType(const1));
        jit->vcmpps(posMask, RegType(reg), RegType(const1), 0x0D); // GE_OQ
        jit->vaddps(RegType(r2) | posMask, RegType(r2), RegType(dn));
        jit->vsubps(RegType(z)  | posMask, RegType(z),  RegType(dn));
    } else {
        // AVX2: vector-mask + blendvps in place of opmask
        jit->vxorps(RegType(const1), RegType(const1), RegType(const1));
        jit->vcmpps(RegType(const2), RegType(reg), RegType(const1), 0x0D);
        jit->vaddps(RegType(const1), RegType(r2), RegType(dn));
        jit->vblendvps(RegType(r2), RegType(r2), RegType(const1), RegType(const2));
        jit->vsubps(RegType(const1), RegType(z), RegType(dn));
        jit->vblendvps(RegType(z),  RegType(z),  RegType(const1), RegType(const2));
    }

    // Apply factor: mish = reg * (N / D)
    jit->vdivps(RegType(z),   RegType(r2),  RegType(z));
    jit->vmulps(RegType(reg), RegType(reg), RegType(z));
}

template<utils::kernelInstrType KType>
jitGeneratorError
Mish<KType>::generateImpl([[maybe_unused]] kernelOpsMetaData& op)
{
    if constexpr (Traits::hasMaskSupport) {
        if (expCmpMaskIdx < 0)
            return jitGeneratorError::notSupported;
    }

    this->requestTable(this->TABLE_GELU | this->TABLE_EXP);

    RETURN_IF_ERROR(this->vecPool->applyOp(NUM_SCRATCH_NEEDED, nullptr,
        [this](int reg, const int* s, int) {
            int c1 = s[0], c2 = s[1], x = s[2];
            int r  = s[3], r2 = s[4], z = s[5], dn = s[6], q = s[7];
            mishF32(reg, c1, c2, x, r, r2, z, dn, q);
        }));

    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: Tanh -- tanh(x) via expF
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
void
Tanh<KType>::tanhDef(
    int reg, int x_tanh, int x, int const1, int const2,
    int r, int r2, int z, int dn, int q)
{
    auto* jit = this->jit;

    jit->vxorps(RegType(x), RegType(x), RegType(x));
    jit->vmovups(RegType(x_tanh), RegType(reg));

    this->tanhF(x_tanh, x, const1, const2, r, r2, z, dn, q, expCmpMaskIdx);

    jit->vmovups(RegType(reg), RegType(x_tanh));
}

template<utils::kernelInstrType KType>
jitGeneratorError
Tanh<KType>::generateImpl([[maybe_unused]] kernelOpsMetaData& op)
{
    if constexpr (Traits::hasMaskSupport) {
        if (expCmpMaskIdx < 0)
            return jitGeneratorError::notSupported;
    }

    this->requestTable(this->TABLE_GELU | this->TABLE_EXP);

    RETURN_IF_ERROR(this->vecPool->applyOp(NUM_SCRATCH_NEEDED, nullptr,
        [this](int reg, const int* s, int) {
            int x_tanh = s[0], c1 = s[1], c2 = s[2], x = s[3];
            int r = s[4], r2 = s[5], z = s[6], dn = s[7], q = s[8];
            tanhDef(reg, x_tanh, c1, c2, x, r, r2, z, dn, q);
        }));

    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: Sigmoid -- 1 / (1 + exp(-x))
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
void
Sigmoid<KType>::sigmoidDef(
    int reg, int x, int const1, int const2,
    int r, int r2, int z, int dn, int q)
{
    auto* jit = this->jit;

    jit->vbroadcastss(RegType(const1), this->geluAddr(4 * (int)sizeof(float)));
    jit->vmulps(RegType(x), RegType(const1), RegType(reg));

    this->expF(x, const1, const2, r, r2, z, dn, q, expCmpMaskIdx);

    jit->vbroadcastss(RegType(const1), this->geluAddr(6 * (int)sizeof(float)));
    jit->vaddps(RegType(q), RegType(q), RegType(const1));
    jit->vdivps(RegType(reg), RegType(const1), RegType(q));
}

template<utils::kernelInstrType KType>
jitGeneratorError
Sigmoid<KType>::generateImpl([[maybe_unused]] kernelOpsMetaData& op)
{
    if constexpr (Traits::hasMaskSupport) {
        if (expCmpMaskIdx < 0)
            return jitGeneratorError::notSupported;
    }

    this->requestTable(this->TABLE_GELU | this->TABLE_EXP);

    RETURN_IF_ERROR(this->vecPool->applyOp(NUM_SCRATCH_NEEDED, nullptr,
        [this](int reg, const int* s, int) {
            int x = s[0], const1 = s[1], const2 = s[2];
            int r = s[3], r2 = s[4], z = s[5], dn = s[6], q = s[7];
            sigmoidDef(reg, x, const1, const2, r, r2, z, dn, q);
        }));

    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: Clip -- clamp(x, min, max)
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
jitGeneratorError
Clip<KType>::generateImpl(kernelOpsMetaData& op)
{
    this->jit->mov(this->regTmp1,
                   this->jit->ptr[this->regkernelOpsList
                                  + offsetof(dlp_gemm_post_op, op_args2)]);
    this->jit->mov(this->regTmp2,
                   this->jit->ptr[this->regkernelOpsList
                                  + offsetof(dlp_gemm_post_op, op_args3)]);

    utils::registerGuard<RegType> minGuard, maxGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(minGuard));
    RETURN_IF_ERROR(this->vecPool->acquireGuard(maxGuard));

    RegType minReg(minGuard.idx()), maxReg(maxGuard.idx());
    RETURN_IF_ERROR(this->broadcastScalar(op.paramStorageDt,
                          this->jit->ptr[this->regTmp1], minReg));
    RETURN_IF_ERROR(this->broadcastScalar(op.paramStorageDt,
                          this->jit->ptr[this->regTmp2], maxReg));

    for (int i = 0; i < this->cRegCount; i++) {
        RegType acc(this->cRegStartIdx + i);
        this->jit->vmaxps(acc, acc, minReg);
        this->jit->vminps(acc, acc, maxReg);
    }
    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════════
// Op: ReluScale -- max(0,x) + alpha * min(0,x)
// ═══════════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
jitGeneratorError
ReluScale<KType>::generateImpl(kernelOpsMetaData& op)
{
    if constexpr (Traits::hasMaskSupport) {
        if (cmpMaskIdx < 0)
            return jitGeneratorError::notSupported;
    }

    this->jit->mov(this->regTmp1,
                   this->jit->ptr[this->regkernelOpsList
                                  + offsetof(dlp_gemm_post_op, op_args2)]);

    utils::registerGuard<RegType> scaleGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(scaleGuard));
    int scaleIdx = scaleGuard.idx();
    RETURN_IF_ERROR(this->broadcastScalar(op.paramStorageDt,
                          this->jit->ptr[this->regTmp1], RegType(scaleIdx)));

    // Both branches select alpha*x where the ordered compare x <= 0 holds
    // (0x02 = LE_OS), so +/-0 is multiplied (sign and NaN/Inf slopes match)
    // and a NaN x is left unchanged. Splitting x into max(x,0) and
    // alpha*min(x,0) and OR-ing the halves is wrong for alpha < 0, and a
    // sign-bit select skips +0.
    RETURN_IF_ERROR(this->vecPool->applyOp(NUM_SCRATCH_NEEDED - 1,
        [this](const int* s, int) -> jitGeneratorError {
            RegType zeroReg(s[0]);
            this->jit->vxorps(zeroReg, zeroReg, zeroReg);
            return jitGeneratorError::success;
        },
        [this, scaleIdx](int reg, const int* s, int) {
            RegType zeroReg(s[0]), scaleReg(scaleIdx);
            if constexpr (Traits::hasMaskSupport) {
                Xbyak::Opmask cmpMask(cmpMaskIdx);
                this->jit->vcmpps(cmpMask, RegType(reg), zeroReg, 0x02);
                this->jit->vmulps(RegType(reg) | cmpMask,
                                  RegType(reg), scaleReg);
            } else {
                RegType maskReg(s[1]), prodReg(s[2]);
                this->jit->vcmpps(maskReg, RegType(reg), zeroReg, 0x02);
                this->jit->vmulps(prodReg, RegType(reg), scaleReg);
                this->jit->vblendvps(RegType(reg), RegType(reg), prodReg,
                                     maskReg);
            }
        }));

    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════
// Op: Downscale Implementation
// C[i][j] = C[i][j] * scale_factor + zero_point
// ═══════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
typename Downscale<KType>::LoadMode
Downscale<KType>::getLoadMode(ParamDim      dim,
                              storageFormat fmt) const
{
    // Precondition: callers guard with hasSF/hasZP, so Invalid never reaches here.
    if (dim == ParamDim::Scalar)
        return LoadMode::Scalar;

    // PerM and PerN are duals: col-major swaps which load mode is used.
    //
    // PerN (N values, by output column):
    //   row-major → PerCol (vector load of NR, offset c_j)
    //   col-major → PerRow (scalar broadcast per row, offset c_i)
    //
    // PerM (M values, by output row) — symmetric transpose of PerN:
    //   row-major → PerRow (scalar broadcast per row, offset c_i)
    //   col-major → PerCol (vector load of NR, offset c_j)
    //
    // GEMV-N1 exception: the accumulator layout packs MR distinct M-rows
    // into the lanes of each ZMM register (each accumulator holds up to
    // numElemsPerReg different rows). For row-major C, broadcasting a single
    // SF scalar across all lanes would apply the same factor to every row,
    // so PerM uses a vector load (PerCol path) with the SF base offset by
    // post_op_c_i. This mirrors ADQuantize's GEMV-N1 row-major handling.
    //
    // For col-major C the m/n swap makes the kernel's lanes walk the
    // caller's N axis while the caller's M axis collapses to the single
    // kernel column, so the PerM vector holds exactly one value and must be
    // broadcast (dual of PerN row-major below).

    if (dim == ParamDim::PerM) {
        if (this->isGEMVN1()) {
            if (fmt == storageFormat::rowMajor)
                return LoadMode::PerCol;
            return LoadMode::Scalar;
        }
        if (fmt == storageFormat::rowMajor) return LoadMode::PerRow;
        return LoadMode::PerCol;
    }

    // PerN: existing logic unchanged.
    if (this->isGEMVN1()) {
        if (fmt == storageFormat::rowMajor)
            return LoadMode::Scalar;
        return LoadMode::PerCol;
    }
    if (fmt == storageFormat::rowMajor) return LoadMode::PerCol;
    return LoadMode::PerRow;
}

// Apply C *= SF for the given sfMode.
template<utils::kernelInstrType KType>
jitGeneratorError
Downscale<KType>::applyScaleFactor(int                 effectiveMR,
                                   LoadMode            sfMode,
                                   DataType            sfDt,
                                   const Xbyak::Reg64& sfBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit       = this->jit;
    int sfElemSize  = opBase::getElementSize(sfDt);
    int sfLoadBytes = opBase::getLoadBytes(sfDt);

    // ── Scalar SF: broadcast once, multiply across all C accumulators ──
    if (sfMode == LoadMode::Scalar) {
        VecGuard sfG;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(sfG));
        RETURN_IF_ERROR(this->broadcastScalar(sfDt, jit->ptr[sfBase],
                              RegType(sfG.idx())));

        for (int i = 0; i < effectiveMR * this->numRegsPerRow; i++) {
            jit->vmulps(RegType(this->cRegStartIdx + i),
                        RegType(this->cRegStartIdx + i),
                        RegType(sfG.idx()));
        }
        return jitGeneratorError::success;
    }

    // ── PerRow SF: broadcast scalar per row, multiply across that row ──
    if (sfMode == LoadMode::PerRow) {
        for (int row = 0; row < effectiveMR; row++) {
            VecGuard sfG;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(sfG));
            RETURN_IF_ERROR(this->broadcastScalar(sfDt,
                jit->ptr[sfBase + row * sfElemSize],
                RegType(sfG.idx())));

            for (int col = 0; col < this->numRegsPerRow; col++) {
                jit->vmulps(RegType(this->cRegStartIdx
                                    + row * this->numRegsPerRow + col),
                            RegType(this->cRegStartIdx
                                    + row * this->numRegsPerRow + col),
                            RegType(sfG.idx()));
            }
        }
        return jitGeneratorError::success;
    }

    // ── PerCol SF: vector-load per column tile, multiply across rows ──
    VecGuard fringeBlendG;
    if constexpr (!Traits::hasMaskSupport) {
        if (this->useMask)
            RETURN_IF_ERROR(this->vecPool->acquireGuard(fringeBlendG));
    }

    for (int j = 0; j < this->numRegsPerRow; j++) {
        bool isFringe = this->useMask && (j >= this->numFullRegsPerRow);
        Xbyak::Opmask fMask;
        if (isFringe)
            fMask = this->getFringeMask(j - this->numFullRegsPerRow);

        VecGuard sfG;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(sfG));
        RETURN_IF_ERROR(this->loadVector(sfDt,
            jit->ptr[sfBase + j * sfLoadBytes],
            RegType(sfG.idx()), isFringe, fMask));

        for (int row = 0; row < effectiveMR; row++) {
            RegType cReg(this->cRegStartIdx
                         + row * this->numRegsPerRow + j);
            if (isFringe) {
                if constexpr (Traits::hasMaskSupport) {
                    jit->vmulps(cReg | fMask, cReg, RegType(sfG.idx()));
                } else {
                    // AVX2: multiply into scratch then blend so fringe
                    // lanes outside ymmMask remain unchanged.
                    RegType scratch(fringeBlendG.idx());
                    jit->vmulps(scratch, cReg, RegType(sfG.idx()));
                    jit->vblendvps(cReg, cReg, scratch, this->ymmMask);
                }
            } else {
                jit->vmulps(cReg, cReg, RegType(sfG.idx()));
            }
        }
    }
    return jitGeneratorError::success;
}

// Apply C += ZP for the given zpMode. Independent of any scale-factor
// handling — the caller emits this pass after applyScaleFactor.
template<utils::kernelInstrType KType>
jitGeneratorError
Downscale<KType>::applyZeroPoint(int                 effectiveMR,
                                 LoadMode            zpMode,
                                 DataType            zpDt,
                                 const Xbyak::Reg64& zpBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit       = this->jit;
    int zpElemSize  = opBase::getElementSize(zpDt);
    int zpLoadBytes = opBase::getLoadBytes(zpDt);

    // ── Scalar ZP: broadcast once, add to all C accumulators ──
    if (zpMode == LoadMode::Scalar) {
        VecGuard zpG;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(zpG));
        RETURN_IF_ERROR(this->broadcastScalar(zpDt, jit->ptr[zpBase],
                              RegType(zpG.idx())));

        for (int i = 0; i < effectiveMR * this->numRegsPerRow; i++) {
            jit->vaddps(RegType(this->cRegStartIdx + i),
                        RegType(this->cRegStartIdx + i),
                        RegType(zpG.idx()));
        }
        return jitGeneratorError::success;
    }

    // ── PerRow ZP: broadcast scalar per row, add across that row ──
    if (zpMode == LoadMode::PerRow) {
        for (int row = 0; row < effectiveMR; row++) {
            VecGuard zpG;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(zpG));
            RETURN_IF_ERROR(this->broadcastScalar(zpDt,
                jit->ptr[zpBase + row * zpElemSize],
                RegType(zpG.idx())));

            for (int col = 0; col < this->numRegsPerRow; col++) {
                jit->vaddps(RegType(this->cRegStartIdx
                                    + row * this->numRegsPerRow + col),
                            RegType(this->cRegStartIdx
                                    + row * this->numRegsPerRow + col),
                            RegType(zpG.idx()));
            }
        }
        return jitGeneratorError::success;
    }

    // ── PerCol ZP: vector-load per column tile, add across rows ──
    VecGuard fringeBlendG;
    if constexpr (!Traits::hasMaskSupport) {
        if (this->useMask)
            RETURN_IF_ERROR(this->vecPool->acquireGuard(fringeBlendG));
    }

    for (int j = 0; j < this->numRegsPerRow; j++) {
        bool isFringe = this->useMask && (j >= this->numFullRegsPerRow);
        Xbyak::Opmask fMask;
        if (isFringe)
            fMask = this->getFringeMask(j - this->numFullRegsPerRow);

        VecGuard zpG;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(zpG));
        RETURN_IF_ERROR(this->loadVector(zpDt,
            jit->ptr[zpBase + j * zpLoadBytes],
            RegType(zpG.idx()), isFringe, fMask));

        for (int row = 0; row < effectiveMR; row++) {
            RegType cReg(this->cRegStartIdx
                         + row * this->numRegsPerRow + j);
            if (isFringe) {
                if constexpr (Traits::hasMaskSupport) {
                    jit->vaddps(cReg | fMask, cReg, RegType(zpG.idx()));
                } else {
                    // AVX2: zero out ZP lanes outside ymmMask so the add
                    // contributes nothing in the fringe portion.
                    RegType scratch(fringeBlendG.idx());
                    jit->vandps(scratch, RegType(zpG.idx()), this->ymmMask);
                    jit->vaddps(cReg, cReg, scratch);
                }
            } else {
                jit->vaddps(cReg, cReg, RegType(zpG.idx()));
            }
        }
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
Downscale<KType>::generateImpl(kernelOpsMetaData& op)
{
    auto* jit = this->jit;

    bool hasSF = (op.sfDim != ParamDim::Invalid);
    bool hasZP = (op.zpDim != ParamDim::Invalid);

    if (!hasSF && !hasZP)
        return jitGeneratorError::badKernelInfo;

    // Reject any enabled feature (SF or ZP) whose datatype is unset.
    // The decision engine writes `dim` and `Dt` together, so reaching this
    // check with an Invalid Dt means upstream metadata is inconsistent.
    if (hasSF
        && (op.scaleFactorDt == DataType::invalid
            || op.scaleFactorDt == DataType::max_datatypes))
        return jitGeneratorError::badKernelInfo;
    if (hasZP
        && (op.zeroPointDt == DataType::invalid
            || op.zeroPointDt == DataType::max_datatypes))
        return jitGeneratorError::badKernelInfo;

    DataType sfDt = hasSF ? op.scaleFactorDt : DataType::f32;
    DataType zpDt = hasZP ? op.zeroPointDt   : DataType::f32;

    LoadMode sfMode = hasSF ? getLoadMode(op.sfDim, op.cMatFormat)
                            : LoadMode::Scalar;
    LoadMode zpMode = hasZP ? getLoadMode(op.zpDim, op.cMatFormat)
                            : LoadMode::Scalar;

    int effectiveMR = this->isGEMVN1() ? 1 : this->MR;
    int sfElemSize  = hasSF ? opBase::getElementSize(sfDt) : 0;
    int zpElemSize  = hasZP ? opBase::getElementSize(zpDt) : 0;

    // Load SF pointer + apply position offset
    if (hasSF) {
        jit->mov(this->regTmp1,
                 jit->ptr[this->regkernelOpsList
                          + offsetof(dlp_gemm_post_op, scale_factor)]);

        if (sfMode == LoadMode::PerCol) {
            if (!this->isGEMVN1()) {
                jit->mov(this->regTmp7,
                         jit->ptr[this->regkernelOpsAttr
                                  + offsetof(dlp_gemm_post_op_attr, post_op_c_j)]);
                jit->lea(this->regTmp1,
                         jit->ptr[this->regTmp1 + this->regTmp7 * sfElemSize]);
            } else {
                jit->mov(this->regTmp6,
                         jit->ptr[this->regkernelOpsAttr
                                  + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
                jit->lea(this->regTmp1,
                         jit->ptr[this->regTmp1 + this->regTmp6 * sfElemSize]);
            }
        } else if (sfMode == LoadMode::PerRow) {
            jit->mov(this->regTmp6,
                     jit->ptr[this->regkernelOpsAttr
                              + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
            jit->lea(this->regTmp1,
                     jit->ptr[this->regTmp1 + this->regTmp6 * sfElemSize]);
        }
    }

    // Load ZP pointer + apply position offset
    if (hasZP) {
        jit->mov(this->regTmp2,
                 jit->ptr[this->regkernelOpsList
                          + offsetof(dlp_gemm_post_op, op_args1)]);

        if (zpMode == LoadMode::PerCol) {
            if (!this->isGEMVN1()) {
                jit->mov(this->regTmp7,
                         jit->ptr[this->regkernelOpsAttr
                                  + offsetof(dlp_gemm_post_op_attr, post_op_c_j)]);
                jit->lea(this->regTmp2,
                         jit->ptr[this->regTmp2 + this->regTmp7 * zpElemSize]);
            } else {
                jit->mov(this->regTmp6,
                         jit->ptr[this->regkernelOpsAttr
                                  + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
                jit->lea(this->regTmp2,
                         jit->ptr[this->regTmp2 + this->regTmp6 * zpElemSize]);
            }
        } else if (zpMode == LoadMode::PerRow) {
            jit->mov(this->regTmp6,
                     jit->ptr[this->regkernelOpsAttr
                              + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
            jit->lea(this->regTmp2,
                     jit->ptr[this->regTmp2 + this->regTmp6 * zpElemSize]);
        }
    }

    // Two independent passes: SF first (C *= SF), ZP second (C += ZP).
    // Each pass dispatches on its own LoadMode, so any combination
    // including mixed PerRow/PerCol is supported.
    if (hasSF)
        RETURN_IF_ERROR(applyScaleFactor(effectiveMR, sfMode, sfDt,
                                         this->regTmp1));
    if (hasZP)
        RETURN_IF_ERROR(applyZeroPoint(effectiveMR, zpMode, zpDt,
                                       this->regTmp2));
    return jitGeneratorError::success;
}


// ═══════════════════════════════════════════════════════════════════════════
// Bias Implementation
// ═══════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
jitGeneratorError
Bias<KType>::legacyBiasVector(DataType biasDt, int effectiveMR,
                              const Xbyak::Reg64& biasBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;
    int loadBytes = opBase::getLoadBytes(biasDt);

    for (int j = 0; j < this->numRegsPerRow; j++) {
        bool isFringe = this->useMask && (j >= this->numFullRegsPerRow);

        VecGuard biasGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(biasGuard));
        RegType biasReg(biasGuard.idx());

        if (isFringe) {
            Xbyak::Opmask mask = this->getFringeMask(j - this->numFullRegsPerRow);
            RETURN_IF_ERROR(this->loadVector(biasDt, jit->ptr[biasBase + j * loadBytes],
                             biasReg, true, mask));
        } else {
            RETURN_IF_ERROR(this->loadVector(biasDt, jit->ptr[biasBase + j * loadBytes],
                             biasReg, false));
        }

        for (int row = 0; row < effectiveMR; row++)
            jit->vaddps(
                RegType(this->cRegStartIdx + row * this->numRegsPerRow + j),
                RegType(this->cRegStartIdx + row * this->numRegsPerRow + j),
                biasReg);
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
Bias<KType>::legacyBiasBroadcast(DataType biasDt, int effectiveMR,
                                 const Xbyak::Reg64& biasBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;
    int elemSize = opBase::getElementSize(biasDt);

    for (int row = 0; row < effectiveMR; row++) {
        VecGuard biasGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(biasGuard));
        RegType biasReg(biasGuard.idx());

        RETURN_IF_ERROR(this->broadcastScalar(biasDt,
                              jit->ptr[biasBase + row * elemSize],
                              biasReg));

        for (int j = 0; j < this->numRegsPerRow; j++)
            jit->vaddps(
                RegType(this->cRegStartIdx + row * this->numRegsPerRow + j),
                RegType(this->cRegStartIdx + row * this->numRegsPerRow + j),
                biasReg);
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
Bias<KType>::scalarBiasBroadcast(DataType biasDt, int effectiveMR,
                                 const Xbyak::Reg64& biasBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    VecGuard biasGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(biasGuard));
    RegType biasReg(biasGuard.idx());

    RETURN_IF_ERROR(this->broadcastScalar(biasDt, jit->ptr[biasBase], biasReg));

    int totalRegs = effectiveMR * this->numRegsPerRow;
    for (int i = 0; i < totalRegs; i++)
        jit->vaddps(RegType(this->cRegStartIdx + i),
                    RegType(this->cRegStartIdx + i),
                    biasReg);
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
Bias<KType>::biasDeQuantPerCol(int effectiveMR, bool biasIsBroadcast,
                               DataType biasDt, DataType sfDt, DataType zpDt,
                               bool hasSF, bool hasZP,
                               bool sfIsScalar, bool zpIsScalar,
                               const Xbyak::Reg64& biasBase,
                               const Xbyak::Reg64& sfBase,
                               const Xbyak::Reg64& zpBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    int biasLoadBytes = opBase::getLoadBytes(biasDt);
    int sfLoadBytes   = hasSF ? opBase::getLoadBytes(sfDt) : 0;
    int zpLoadBytes   = hasZP ? opBase::getLoadBytes(zpDt) : 0;

    for (int j = 0; j < this->numRegsPerRow; j++) {
        bool isFringe = this->useMask && (j >= this->numFullRegsPerRow);
        Xbyak::Opmask fringeMask;
        if (isFringe)
            fringeMask = this->getFringeMask(j - this->numFullRegsPerRow);

        VecGuard biasGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(biasGuard));
        RegType biasReg(biasGuard.idx());

        if (biasIsBroadcast) {
            RETURN_IF_ERROR(this->broadcastScalar(biasDt, jit->ptr[biasBase], biasReg));
        } else if (isFringe) {
            RETURN_IF_ERROR(this->loadVector(biasDt, jit->ptr[biasBase + j * biasLoadBytes],
                             biasReg, true, fringeMask));
        } else {
            RETURN_IF_ERROR(this->loadVector(biasDt, jit->ptr[biasBase + j * biasLoadBytes],
                             biasReg, false));
        }

        if (hasZP) {
            VecGuard zpGuard;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(zpGuard));
            RegType zpReg(zpGuard.idx());

            if (zpIsScalar) {
                RETURN_IF_ERROR(this->broadcastScalar(zpDt, jit->ptr[zpBase], zpReg));
            } else if (isFringe) {
                RETURN_IF_ERROR(this->loadVector(zpDt, jit->ptr[zpBase + j * zpLoadBytes],
                                 zpReg, true, fringeMask));
            } else {
                RETURN_IF_ERROR(this->loadVector(zpDt, jit->ptr[zpBase + j * zpLoadBytes],
                                 zpReg, false));
            }

            jit->vsubps(biasReg, biasReg, zpReg);
        }

        if (hasSF) {
            VecGuard sfGuard;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(sfGuard));
            RegType sfReg(sfGuard.idx());

            if (sfIsScalar) {
                RETURN_IF_ERROR(this->broadcastScalar(sfDt, jit->ptr[sfBase], sfReg));
            } else if (isFringe) {
                RETURN_IF_ERROR(this->loadVector(sfDt, jit->ptr[sfBase + j * sfLoadBytes],
                                 sfReg, true, fringeMask));
            } else {
                RETURN_IF_ERROR(this->loadVector(sfDt, jit->ptr[sfBase + j * sfLoadBytes],
                                 sfReg, false));
            }

            jit->vmulps(biasReg, biasReg, sfReg);
        }

        for (int row = 0; row < effectiveMR; row++)
            jit->vaddps(
                RegType(this->cRegStartIdx + row * this->numRegsPerRow + j),
                RegType(this->cRegStartIdx + row * this->numRegsPerRow + j),
                biasReg);
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
Bias<KType>::biasDeQuantPerRow(int effectiveMR, bool biasIsBroadcast,
                               DataType biasDt, DataType sfDt, DataType zpDt,
                               bool hasSF, bool hasZP,
                               bool sfIsScalar, bool zpIsScalar,
                               const Xbyak::Reg64& biasBase,
                               const Xbyak::Reg64& sfBase,
                               const Xbyak::Reg64& zpBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    int biasElemSize = opBase::getElementSize(biasDt);
    int sfElemSize   = hasSF ? opBase::getElementSize(sfDt) : 0;
    int zpElemSize   = hasZP ? opBase::getElementSize(zpDt) : 0;

    for (int row = 0; row < effectiveMR; row++) {

        VecGuard biasGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(biasGuard));
        RegType biasReg(biasGuard.idx());

        int biasOffset = biasIsBroadcast ? 0 : row * biasElemSize;
        RETURN_IF_ERROR(this->broadcastScalar(biasDt,
                              jit->ptr[biasBase + biasOffset],
                              biasReg));

        if (hasZP) {
            VecGuard zpGuard;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(zpGuard));
            RegType zpReg(zpGuard.idx());

            int zpOffset = zpIsScalar ? 0 : row * zpElemSize;
            RETURN_IF_ERROR(this->broadcastScalar(zpDt, jit->ptr[zpBase + zpOffset], zpReg));

            jit->vsubps(biasReg, biasReg, zpReg);
        }

        if (hasSF) {
            VecGuard sfGuard;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(sfGuard));
            RegType sfReg(sfGuard.idx());

            int sfOffset = sfIsScalar ? 0 : row * sfElemSize;
            RETURN_IF_ERROR(this->broadcastScalar(sfDt, jit->ptr[sfBase + sfOffset], sfReg));

            jit->vmulps(biasReg, biasReg, sfReg);
        }

        for (int j = 0; j < this->numRegsPerRow; j++)
            jit->vaddps(
                RegType(this->cRegStartIdx + row * this->numRegsPerRow + j),
                RegType(this->cRegStartIdx + row * this->numRegsPerRow + j),
                biasReg);
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
Bias<KType>::generateImpl(kernelOpsMetaData& op)
{
    using namespace dlp::kernel_frame;
    auto* jit = this->jit;

    if (op.biasDim == ParamDim::Invalid
        || op.paramStorageDt == DataType::invalid
        || op.paramStorageDt == DataType::max_datatypes)
        return jitGeneratorError::badKernelInfo;

    bool hasSF = (op.sfDim != ParamDim::Invalid);
    bool hasZP = (op.zpDim != ParamDim::Invalid);
    bool hasDequant = hasSF || hasZP;

    // When a feature is in play, its dim and DT must be coherent.
    if (hasSF
        && (op.scaleFactorDt == DataType::invalid
            || op.scaleFactorDt == DataType::max_datatypes))
        return jitGeneratorError::badKernelInfo;
    if (hasZP
        && (op.zeroPointDt == DataType::invalid
            || op.zeroPointDt == DataType::max_datatypes))
        return jitGeneratorError::badKernelInfo;

    DataType biasDt = op.paramStorageDt;
    bool isRowMajor = (op.cMatFormat == storageFormat::rowMajor);
    bool isGEMVN1   = this->isGEMVN1();
    int  effectiveMR = isGEMVN1 ? 1 : this->MR;
    int  biasElemSize = opBase::getElementSize(biasDt);

    bool isScalar = (op.biasDim == ParamDim::Scalar);

    jit->mov(this->regTmp1,
             jit->ptr[this->regkernelOpsList
                      + offsetof(dlp_gemm_post_op, op_args1)]);

    if (isScalar && !hasDequant) {
        return scalarBiasBroadcast(biasDt, effectiveMR, this->regTmp1);
    }

    if (!isScalar) {
        if (isRowMajor) {
            jit->mov(this->regTmp7,
                     jit->ptr[this->regkernelOpsAttr
                              + offsetof(dlp_gemm_post_op_attr, post_op_c_j)]);
            jit->lea(this->regTmp1,
                     jit->ptr[this->regTmp1 + this->regTmp7 * biasElemSize]);
        } else {
            jit->mov(this->regTmp6,
                     jit->ptr[this->regkernelOpsAttr
                              + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
            jit->lea(this->regTmp1,
                     jit->ptr[this->regTmp1 + this->regTmp6 * biasElemSize]);
        }
    }

    if (!hasDequant) {
        if (isRowMajor != isGEMVN1)
            return legacyBiasVector(biasDt, effectiveMR, this->regTmp1);
        else
            return legacyBiasBroadcast(biasDt, effectiveMR, this->regTmp1);
    }

    DataType sfDt = hasSF ? op.scaleFactorDt : DataType::f32;
    DataType zpDt = hasZP ? op.zeroPointDt   : DataType::f32;
    bool sfIsScalar = (op.sfDim == ParamDim::Scalar);
    bool zpIsScalar = (op.zpDim == ParamDim::Scalar);

    int sfElemSize = hasSF ? opBase::getElementSize(sfDt) : 0;
    int zpElemSize = hasZP ? opBase::getElementSize(zpDt) : 0;

    if (hasSF) {
        jit->mov(this->regTmp2,
                 jit->ptr[this->regkernelOpsList
                          + offsetof(dlp_gemm_post_op, scale_factor)]);

        if (!sfIsScalar) {
            if (!isGEMVN1 && isRowMajor) {
                jit->mov(this->regTmp7,
                         jit->ptr[this->regkernelOpsAttr
                                  + offsetof(dlp_gemm_post_op_attr, post_op_c_j)]);
                jit->lea(this->regTmp2,
                         jit->ptr[this->regTmp2 + this->regTmp7 * sfElemSize]);
            } else {
                jit->mov(this->regTmp6,
                         jit->ptr[this->regkernelOpsAttr
                                  + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
                jit->lea(this->regTmp2,
                         jit->ptr[this->regTmp2 + this->regTmp6 * sfElemSize]);
            }
        }
    }

    if (hasZP) {
        jit->mov(this->regTmp3,
                 jit->ptr[this->regkernelOpsList
                          + offsetof(dlp_gemm_post_op, bias_zp)]);

        if (!zpIsScalar) {
            if (!isGEMVN1 && isRowMajor) {
                jit->mov(this->regTmp7,
                         jit->ptr[this->regkernelOpsAttr
                                  + offsetof(dlp_gemm_post_op_attr, post_op_c_j)]);
                jit->lea(this->regTmp3,
                         jit->ptr[this->regTmp3 + this->regTmp7 * zpElemSize]);
            } else {
                jit->mov(this->regTmp6,
                         jit->ptr[this->regkernelOpsAttr
                                  + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
                jit->lea(this->regTmp3,
                         jit->ptr[this->regTmp3 + this->regTmp6 * zpElemSize]);
            }
        }
    }

    if (isGEMVN1 || isRowMajor) {
        return biasDeQuantPerCol(effectiveMR,
                          /*biasIsBroadcast=*/isScalar || (isGEMVN1 && isRowMajor),
                          biasDt, sfDt, zpDt,
                          hasSF, hasZP,
                          sfIsScalar, zpIsScalar,
                          this->regTmp1, this->regTmp2, this->regTmp3);
    } else {
        return biasDeQuantPerRow(effectiveMR,
                          /*biasIsBroadcast=*/isScalar,
                          biasDt, sfDt, zpDt,
                          hasSF, hasZP,
                          sfIsScalar, zpIsScalar,
                          this->regTmp1, this->regTmp2, this->regTmp3);
    }
}


// ═══════════════════════════════════════════════════════════════════════════
// Op: ADQuantize Implementation
// A-matrix dequantization: result = (acc + b_col_sum * a_zp) * a_sf
// ═══════════════════════════════════════════════════════════════════════════

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantScaleFactorScalarImpl(DataType sfDt, const Xbyak::Reg64& sfBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    VecGuard sfGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(sfGuard));
    RETURN_IF_ERROR(this->broadcastScalar(sfDt, jit->ptr[sfBase], RegType(sfGuard.idx())));

    for (int i = 0; i < this->MR * this->numRegsPerRow; i++) {
        jit->vmulps(RegType(this->cRegStartIdx + i),
                    RegType(this->cRegStartIdx + i),
                    RegType(sfGuard.idx()));
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantScaleFactorScalarImplGEMVN1(DataType sfDt, const Xbyak::Reg64& sfBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    VecGuard sfGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(sfGuard));
    RETURN_IF_ERROR(this->broadcastScalar(sfDt, jit->ptr[sfBase], RegType(sfGuard.idx())));

    for (int i = 0; i < this->numRegsPerRow; i++) {
        jit->vmulps(RegType(this->cRegStartIdx + i),
                    RegType(this->cRegStartIdx + i),
                    RegType(sfGuard.idx()));
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantScaleFactorRowMajorImpl(DataType sfDt, const Xbyak::Reg64& sfBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    int sfElemSize = opBase::getElementSize(sfDt);

    jit->mov(this->regTmp2,
             jit->ptr[this->regkernelOpsAttr
                      + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
    jit->lea(this->regTmp2, jit->ptr[this->regTmp2 * sfElemSize]);
    jit->lea(this->regTmp3, jit->ptr[sfBase]);
    jit->add(this->regTmp3, this->regTmp2);

    for (int i = 0; i < this->MR; i++) {
        VecGuard sfGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(sfGuard));
        RETURN_IF_ERROR(this->broadcastScalar(sfDt,
                              jit->ptr[this->regTmp3 + i * sfElemSize],
                              RegType(sfGuard.idx())));

        for (int j = 0; j < this->numRegsPerRow; j++) {
            jit->vmulps(
                RegType(this->cRegStartIdx + i * this->numRegsPerRow + j),
                RegType(this->cRegStartIdx + i * this->numRegsPerRow + j),
                RegType(sfGuard.idx()));
        }
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantScaleFactorRowMajorImplGEMVN1(DataType sfDt,
                                                        [[maybe_unused]] const Xbyak::Reg64& sfBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    int sfElemSize = opBase::getElementSize(sfDt);

    jit->lea(this->regTmp2, jit->ptr[this->regTmp2 * sfElemSize]);
    jit->add(this->regTmp1, this->regTmp2);

    int sfLoadBytes = opBase::getLoadBytes(sfDt);

    for (int j = 0; j < this->numRegsPerRow; j++) {
        bool isFringe = this->useMask && (j >= this->numFullRegsPerRow);
        Xbyak::Opmask fMask;
        if (isFringe)
            fMask = this->getFringeMask(j - this->numFullRegsPerRow);

        VecGuard sfGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(sfGuard));
        RETURN_IF_ERROR(this->loadVector(sfDt,
            jit->ptr[this->regTmp1 + j * sfLoadBytes],
            RegType(sfGuard.idx()), isFringe, fMask));

        jit->vmulps(RegType(this->cRegStartIdx + j),
                    RegType(this->cRegStartIdx + j),
                    RegType(sfGuard.idx()));
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantScaleFactorImpl(kernelOpsMetaData& op)
{
    auto* jit = this->jit;

    jit->mov(this->regTmp1,
             jit->ptr[this->regkernelOpsList
                      + offsetof(dlp_gemm_post_op, scale_factor)]);

    if (this->isGEMVN1()) {
        if (op.sfDim == ParamDim::Scalar) {
            return aDQuantScaleFactorScalarImplGEMVN1(op.scaleFactorDt, this->regTmp1);
        } else if (op.cMatFormat == storageFormat::rowMajor) {
            jit->mov(this->regTmp2,
                     jit->ptr[this->regkernelOpsAttr
                              + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
            return aDQuantScaleFactorRowMajorImplGEMVN1(op.scaleFactorDt, this->regTmp1);
        } else {
            return jitGeneratorError::notSupported;
        }
    } else {
        if (op.sfDim == ParamDim::Scalar) {
            return aDQuantScaleFactorScalarImpl(op.scaleFactorDt, this->regTmp1);
        } else if (op.cMatFormat == storageFormat::rowMajor) {
            return aDQuantScaleFactorRowMajorImpl(op.scaleFactorDt, this->regTmp1);
        } else {
            return jitGeneratorError::notSupported;
        }
    }
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantZeroPointScalarImpl(DataType zpDt, const Xbyak::Reg64& zpBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    jit->mov(this->regTmp2,
             jit->ptr[this->regkernelOpsAttr
                      + offsetof(dlp_gemm_post_op_attr, b_col_sum_vec)]);
    jit->mov(this->regTmp3,
             jit->ptr[this->regkernelOpsAttr
                      + offsetof(dlp_gemm_post_op_attr, b_sum_offset)]);
    jit->lea(this->regTmp2,
             jit->ptr[this->regTmp2 + this->regTmp3 * sizeof(int32_t)]);

    VecGuard zpGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(zpGuard));
    RETURN_IF_ERROR(this->broadcastScalar(zpDt, jit->ptr[zpBase], RegType(zpGuard.idx())));

    std::vector<VecGuard> bColSumGuards;
    for (int i = 0; i < this->numRegsPerRow; i++) {
        bColSumGuards.emplace_back();
        RETURN_IF_ERROR(this->vecPool->acquireGuard(bColSumGuards.back()));
    }

    for (int i = 0; i < this->numRegsPerRow; i++) {
        jit->vmovdqu32(RegType(bColSumGuards[i].idx()),
                       jit->ptr[this->regTmp2 + i * this->RegBytes]);
        jit->vpsrad(RegType(bColSumGuards[i].idx()),
                    RegType(bColSumGuards[i].idx()), 7);
        jit->vcvtdq2ps(RegType(bColSumGuards[i].idx()),
                       RegType(bColSumGuards[i].idx()));

        VecGuard tempGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(tempGuard));
        jit->vmulps(RegType(tempGuard.idx()),
                    RegType(bColSumGuards[i].idx()),
                    RegType(zpGuard.idx()));
        for (int j = 0; j < this->MR; j++) {
            jit->vaddps(
                RegType(this->cRegStartIdx + j * this->numRegsPerRow + i),
                RegType(this->cRegStartIdx + j * this->numRegsPerRow + i),
                RegType(tempGuard.idx()));
        }
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantZeroPointScalarImplGEMVN1(DataType zpDt,
                                                    const Xbyak::Reg64& zpBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    VecGuard zpGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(zpGuard));
    RETURN_IF_ERROR(this->broadcastScalar(zpDt, jit->ptr[zpBase], RegType(zpGuard.idx())));

    jit->mov(this->regTmp2,
             jit->ptr[this->regkernelOpsAttr
                      + offsetof(dlp_gemm_post_op_attr, b_col_sum_vec)]);

    VecGuard bColSumGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(bColSumGuard));
    jit->vpbroadcastd(RegType(bColSumGuard.idx()), jit->ptr[this->regTmp2]);
    jit->vpsrad(RegType(bColSumGuard.idx()),
                RegType(bColSumGuard.idx()), 7);
    jit->vcvtdq2ps(RegType(bColSumGuard.idx()),
                   RegType(bColSumGuard.idx()));
    jit->vmulps(RegType(bColSumGuard.idx()),
                RegType(bColSumGuard.idx()),
                RegType(zpGuard.idx()));

    for (int i = 0; i < this->numRegsPerRow; i++) {
        jit->vaddps(RegType(this->cRegStartIdx + i),
                    RegType(this->cRegStartIdx + i),
                    RegType(bColSumGuard.idx()));
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantZeroPointRowMajorImpl(DataType zpDt, const Xbyak::Reg64& zpBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    int zpElemSize = opBase::getElementSize(zpDt);

    jit->mov(this->regTmp2,
             jit->ptr[this->regkernelOpsAttr
                      + offsetof(dlp_gemm_post_op_attr, b_col_sum_vec)]);
    jit->mov(this->regTmp3,
             jit->ptr[this->regkernelOpsAttr
                      + offsetof(dlp_gemm_post_op_attr, b_sum_offset)]);
    jit->lea(this->regTmp2,
             jit->ptr[this->regTmp2 + this->regTmp3 * sizeof(int32_t)]);

    jit->mov(this->regTmp4,
             jit->ptr[this->regkernelOpsAttr
                      + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
    jit->lea(this->regTmp4, jit->ptr[this->regTmp4 * zpElemSize]);
    jit->lea(this->regTmp3, jit->ptr[zpBase]);
    jit->add(this->regTmp3, this->regTmp4);

    std::vector<VecGuard> bColSumGuards;
    for (int i = 0; i < this->numRegsPerRow; i++) {
        bColSumGuards.emplace_back();
        RETURN_IF_ERROR(this->vecPool->acquireGuard(bColSumGuards.back()));
    }

    for (int i = 0; i < this->numRegsPerRow; i++) {
        jit->vmovdqu32(RegType(bColSumGuards[i].idx()),
                       jit->ptr[this->regTmp2 + i * this->RegBytes]);
        jit->vpsrad(RegType(bColSumGuards[i].idx()),
                    RegType(bColSumGuards[i].idx()), 7);
        jit->vcvtdq2ps(RegType(bColSumGuards[i].idx()),
                       RegType(bColSumGuards[i].idx()));
    }

    for (int j = 0; j < this->MR; j++) {
        VecGuard zpGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(zpGuard));
        RETURN_IF_ERROR(this->broadcastScalar(zpDt,
                              jit->ptr[this->regTmp3 + j * zpElemSize],
                              RegType(zpGuard.idx())));

        for (int i = 0; i < this->numRegsPerRow; i++) {
            VecGuard tempGuard;
            RETURN_IF_ERROR(this->vecPool->acquireGuard(tempGuard));
            jit->vmulps(RegType(tempGuard.idx()),
                        RegType(bColSumGuards[i].idx()),
                        RegType(zpGuard.idx()));
            jit->vaddps(
                RegType(this->cRegStartIdx + j * this->numRegsPerRow + i),
                RegType(this->cRegStartIdx + j * this->numRegsPerRow + i),
                RegType(tempGuard.idx()));
        }
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantZeroPointRowMajorImplGEMVN1(DataType zpDt,
                                                      [[maybe_unused]] const Xbyak::Reg64& zpBase)
{
    using VecGuard = utils::registerGuard<RegType>;
    auto* jit = this->jit;

    int zpElemSize = opBase::getElementSize(zpDt);

    jit->lea(this->regTmp2, jit->ptr[this->regTmp2 * zpElemSize]);
    jit->add(this->regTmp1, this->regTmp2);

    int zpLoadBytes = opBase::getLoadBytes(zpDt);

    jit->mov(this->regTmp3,
             jit->ptr[this->regkernelOpsAttr
                      + offsetof(dlp_gemm_post_op_attr, b_col_sum_vec)]);
    VecGuard bColSumGuard;
    RETURN_IF_ERROR(this->vecPool->acquireGuard(bColSumGuard));
    jit->vpbroadcastd(RegType(bColSumGuard.idx()), jit->ptr[this->regTmp3]);
    jit->vpsrad(RegType(bColSumGuard.idx()),
                RegType(bColSumGuard.idx()), 7);
    jit->vcvtdq2ps(RegType(bColSumGuard.idx()),
                   RegType(bColSumGuard.idx()));

    for (int j = 0; j < this->numRegsPerRow; j++) {
        bool isFringe = this->useMask && (j >= this->numFullRegsPerRow);
        Xbyak::Opmask fMask;
        if (isFringe)
            fMask = this->getFringeMask(j - this->numFullRegsPerRow);

        VecGuard zpGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(zpGuard));
        RETURN_IF_ERROR(this->loadVector(zpDt,
            jit->ptr[this->regTmp1 + j * zpLoadBytes],
            RegType(zpGuard.idx()), isFringe, fMask));

        VecGuard tempGuard;
        RETURN_IF_ERROR(this->vecPool->acquireGuard(tempGuard));
        jit->vmulps(RegType(tempGuard.idx()),
                    RegType(bColSumGuard.idx()),
                    RegType(zpGuard.idx()));
        jit->vaddps(RegType(this->cRegStartIdx + j),
                    RegType(this->cRegStartIdx + j),
                    RegType(tempGuard.idx()));
    }
    return jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::aDQuantZeroPointImpl(kernelOpsMetaData& op)
{
    if (op.zpDim == ParamDim::Invalid)
        return jitGeneratorError::success;

    auto* jit = this->jit;

    jit->mov(this->regTmp1,
             jit->ptr[this->regkernelOpsList
                      + offsetof(dlp_gemm_post_op, op_args1)]);

    if (this->isGEMVN1()) {
        if (op.zpDim == ParamDim::Scalar) {
            return aDQuantZeroPointScalarImplGEMVN1(op.zeroPointDt, this->regTmp1);
        } else if (op.cMatFormat == storageFormat::rowMajor) {
            jit->mov(this->regTmp2,
                     jit->ptr[this->regkernelOpsAttr
                              + offsetof(dlp_gemm_post_op_attr, post_op_c_i)]);
            return aDQuantZeroPointRowMajorImplGEMVN1(op.zeroPointDt, this->regTmp1);
        } else {
            return jitGeneratorError::notSupported;
        }
    } else {
        if (op.zpDim == ParamDim::Scalar) {
            return aDQuantZeroPointScalarImpl(op.zeroPointDt, this->regTmp1);
        } else if (op.cMatFormat == storageFormat::rowMajor) {
            return aDQuantZeroPointRowMajorImpl(op.zeroPointDt, this->regTmp1);
        } else {
            return jitGeneratorError::notSupported;
        }
    }
}

template<utils::kernelInstrType KType>
jitGeneratorError
ADQuantize<KType>::generateImpl(kernelOpsMetaData& op)
{
    RETURN_IF_ERROR(aDQuantZeroPointImpl(op));
    RETURN_IF_ERROR(aDQuantScaleFactorImpl(op));
    return jitGeneratorError::success;
}

} // namespace amdzen::x86gen
