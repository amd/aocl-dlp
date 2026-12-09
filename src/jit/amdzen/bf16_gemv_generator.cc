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

#include <array>
#include <functional>
#include <memory>

#include "alias_mitigation_utils.hh"
#include "bf16_gemv_generator.hh"
#include "jit_register/jit_register.hh"
#include "store/store_emit.hh"

namespace amdzen::codegen {

template<utils::kernelInstrType KType>
jitBF16GEMVN1<KType>::jitBF16GEMVN1(size_t maxSize)
    : Xbyak::CodeGenerator(maxSize, Xbyak::AutoGrow)
{
}

template<utils::kernelInstrType KType>
void
jitBF16GEMVN1<KType>::initializeStackFrame(Xbyak::util::StackFrame& frame)
{
    stackPtr   = frame.p[0];
    regAptr    = frame.t[0];
    regTmpAptr = frame.t[1];
    regXptr    = frame.t[2];
    regYptr    = frame.t[3];
    regTmpYptr = frame.t[4];
    regRsA     = frame.t[5];
    regCsA     = frame.t[6];
    regRsC     = frame.t[7];
    regMIter   = frame.t[8];
    regKIter   = frame.t[9];
    regTmp1    = frame.t[10];
    regTmp2    = frame.t[11];
}

template<utils::kernelInstrType KType>
void
jitBF16GEMVN1<KType>::initializeParameters(
    const utils::gemvN1GeneratorParams& params)
{
    // Set dimensions from params
    MR                    = params.MR; // Number of rows to process
    M_LEFT                = params.M_LEFT;
    c_downscale           = params.c_downscale;
    storeHalfWidthResults = params.storeHalfWidthResults;
    yFormat               = params.yFormat; // Storage format of C matrix
    aIsF32                = params.aIsF32;
    aElemBytes            = aIsF32 ? sizeof(float) : sizeof(bfloat16);
    alphaScalingType      = params.alphaScalingType; // Type of alpha scaling
    betaScalingType       = params.betaScalingType;  // Type of beta scaling

    RegBytes = Traits::regBytes;
    numRegs  = Traits::numRegs;

    // For BF16 GEMV, output is F32, so calculate simdWidthF32 based on output
    // data type
    simdWidthF32 = RegBytes / sizeof(float); // For F32 output (16 for AVX512)
    simdWidthBF16 =
        RegBytes / sizeof(bfloat16); // For BF16 input (32 for AVX512)

    // Load pointers and strides from the stack
    // gemvn1params variable created is loaded to stack via execute kernel at
    // runtime like any other function parameter loaded on its stack

    // BF16->F32 shift-by-16 constant is broadcast from eax at the beta-scale
    // use site (no StackFrame local / winAbi rsp dependency).

    mov(regRsA, ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, rsA)]);
    mov(regCsA, ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, csA)]);
    mov(regRsC, ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, rsC)]);

    // Scale strides by data type size
    lea(regRsA, ptr[regRsA * aElemBytes]);
    lea(regCsA, ptr[regCsA * aElemBytes]);
    lea(regRsC, ptr[regRsC * sizeof(float)]);
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::allocateRegisters()
{
    // Allocate registers according to the rules:
    // maskReg = 0; // Set this only when AVX512 codepath is disabled.

    // 1. Accumulation registers : MR registers for partial dot products
    // bf16 gemv mr = 16, 16 rows of A(containing 32 bf16 elements each) will be
    // multiplied with 1 vector x(32 bf16 elements) to produce 16 outputs in y
    // which would need 16 zmm registers for accumulation
    accumReg     = MR;
    accumBaseIdx = numRegs - accumReg; // Start from the end

    // Calculate y registers needed for F32 output (16/16 = 1 register for
    // AVX512)
    yReg     = MR / simdWidthF32; // Ceiling division for safety
    yBaseIdx = numRegs - yReg;    // Place before accumulation registers

    // NOTE : Before loading from y, we would be using MR registers from the end
    //        for accumulating alpha*A*B. This would then be reduced to MR/16
    //        registers, starting from accumBaseIdx. We would still have
    //        15*MR/16 registers left, which we would use for storing the
    //        result, indexed from yBaseIdx(which would be the last MR/16
    //        registers).

    // Ex : If MR is 16 for AVX512
    //      accumReg = 16
    //      accumBaseIdx = 32 - 16 = 16
    //      yReg = 16 / (64 / 4) = 1
    //      yBaseIdx = 31
    //      tmpReg = 4
    //      tmpBaseIdx = 0
    //      xReg = 31 - 16 - 4 = 11
    //      xBaseIdx = 11

    // Temporary registers (tmpReg): Use remaining registers for reduction
    tmpReg     = 4;
    tmpBaseIdx = 0; // To make sure we index YMM greater than 16

    // X registers (xReg): Use remaining registers for vector x
    // We need to only consider accumReg, tmpReg and xReg for total register
    // count.
    xReg     = 1;
    xBaseIdx = tmpReg;

    maskBaseIdx = xBaseIdx;

    // Conversion registers (cvtReg): an F32 A row load is two registers of
    // F32, and the upper one is loaded into a register of its own before
    // both are rounded to BF16 into the A load register. One per A load
    // register, so the unrolled row loads do not share one; taken right
    // after x.
    cvtReg     = aIsF32 ? tmpReg : 0;
    cvtBaseIdx = xBaseIdx + xReg;
    if ((cvtBaseIdx + cvtReg) > accumBaseIdx) {
        return dlp::jit::jitGeneratorError::badKernelInfo;
    }

    // Check if we have enough registers
    if (maskBaseIdx >= accumBaseIdx) {
        return dlp::jit::jitGeneratorError::badKernelInfo;
    }
    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::loadMasks()
{
    // Ensuring mapping only from mask_regs[0] to k7(to avoid k0 usage
    // internally)
    for (iter_t i = 0; i < utils::NUM_USABLE_MASKS; i++) {
        mask_regs[i] = Xbyak::Opmask(utils::MASK_START_IDX + i);
    }

    // Loading the 32 bit k mask(bf16), 16 bit m mask(f32)
    kmovd(mask_regs[0],
          ptr[stackPtr
              + offsetof(dlp::kernels::gemvN1Params, kmask_bf16_avx512)]);
    kmovw(mask_regs[1],
          ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, mmask_avx512)]);

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
void
jitBF16GEMVN1<KType>::regInit(int baseIdx, int numRegs)
{
    // Zero out vector registers
    vxorps(RegType(baseIdx), RegType(baseIdx), RegType(baseIdx));
    for (iter_t i = 1; i < numRegs; i++) {
        vmovaps(RegType(baseIdx + i), RegType(baseIdx));
    }
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::loadXValues(bool isFringe)
{
    if (isFringe) {
        // Use zero-masking (T_z) to zero unmasked elements instead of
        // preserving garbage from previous kernel executions
        vmovdqu16(RegType(xBaseIdx) | mask_regs[0] | T_z, ptr[regXptr]);
    } else {
        vmovdqu16(RegType(xBaseIdx), ptr[regXptr]);
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::loadAValues(int aRegIdx, bool isFringe)
{
    if (aIsF32) {
        // One register of BF16 is two registers of F32: the upper 16 F32 are
        // loaded into a conversion register, and a single VCVTNE2PS2BF16
        // rounds both halves to BF16 (round-to-nearest-even), taking the
        // lower 16 F32 as its second source, which fills the lower half of
        // the result.
        Xbyak::Zmm dst(tmpBaseIdx + aRegIdx);
        Xbyak::Zmm hi(cvtBaseIdx + aRegIdx);
        if (isFringe) {
            // VCVTNE2PS2BF16 does not suppress faults on a masked memory
            // operand, so both halves are brought in with zero-masked loads
            // (which do) and nothing past k is touched. mask_regs[2] holds
            // the upper half of the k-mask (see processMRBlock).
            vmovups(dst | mask_regs[0] | T_z, ptr[regTmpAptr + regTmp1]);
            vmovups(hi | mask_regs[2] | T_z,
                    ptr[regTmpAptr + regTmp1 + RegBytes]);
            vcvtne2ps2bf16(dst, hi, dst);
        } else {
            vmovups(hi, ptr[regTmpAptr + regTmp1 + RegBytes]);
            vcvtne2ps2bf16(dst, hi, ptr[regTmpAptr + regTmp1]);
        }
    } else if (isFringe) {
        // Use zero-masking (T_z) to zero unmasked elements instead of
        // preserving garbage from previous kernel executions
        vmovdqu16(RegType(tmpBaseIdx + aRegIdx) | mask_regs[0] | T_z,
                  ptr[regTmpAptr + regTmp1]);
    } else {
        vmovdqu16(RegType(tmpBaseIdx + aRegIdx), ptr[regTmpAptr + regTmp1]);
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::computeDP(int aRegIdx, int accumRegIdx)
{
    vdpbf16ps(RegType(accumBaseIdx + accumRegIdx), RegType(xBaseIdx),
              RegType(tmpBaseIdx + aRegIdx));

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::processMRBlock(int mSize, bool isFringe)
{
    // Perform the compute over the MR rows
    int mLeft = mSize % 4;
    xor_(regTmp1, regTmp1);
    regInit(tmpBaseIdx, tmpReg);

    // An F32 A is loaded half a register (16 elements) at a time, so the
    // 32-bit k-mask is split: mask_regs[0] serves the lower half as is, and
    // its upper 16 bits are moved down for the upper half.
    if (isFringe && aIsF32) {
        kshiftrd(mask_regs[2], mask_regs[0], simdWidthF32);
    }

    // compute by unrolling loadA and DP in blocks of 4 rows at a time
    for (iter_t i = 0; i < mSize / 4; i++) {
        for (iter_t j = 0; j < 4; j++) {
            RETURN_IF_ERROR((loadAValues(j, isFringe)));
            RETURN_IF_ERROR((computeDP(j, i * 4 + j)));

            add(regTmp1, regRsA);
        }
    }

    // compute by unrolling loadA and DP with left rows
    // this will used in M fringe case where mSize < MR
    for (iter_t j = 0; j < mLeft; j++) {
        RETURN_IF_ERROR((loadAValues(j, isFringe)));
        RETURN_IF_ERROR((computeDP(j, (mSize / 4) * 4 + j)));
        add(regTmp1, regRsA);
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::reduceToXmm(int startIdx, int tmpIdx, int blockSize)
{
    // Function only handles blocks of 4 or fewer ZMMs
    if (blockSize > 4) {
        return dlp::jit::jitGeneratorError::badKernelInfo;
    }

    // Zero out the temporary registers we'll need
    for (iter_t i = 0; i < 4; i++) {
        vxorps(Xbyak::Ymm(tmpIdx + i), Xbyak::Ymm(tmpIdx + i),
               Xbyak::Ymm(tmpIdx + i));
    }

    // Extract upper 256-bits and add to lower 256-bits for valid inputs
    // This extact + add logic is specific to AVX512 ISA, when using ZMM
    // registers. In case of using YMM registers, just move it onto temporary
    // registers.
    for (iter_t i = 0; i < blockSize; i++) {
        if constexpr (KType == utils::kernelInstrType::avx512_zmm_32_reg) {
            // Extract upper 256-bits to temp YMM
            vextractf32x8(Xbyak::Ymm(tmpIdx + i), Xbyak::Zmm(startIdx + i), 1);
            // Add to lower 256-bits of input ZMM, storing in original ZMM's YMM
            // part
            vaddps(Xbyak::Ymm(tmpIdx + i), Xbyak::Ymm(tmpIdx + i),
                   Xbyak::Ymm(startIdx + i));
        } else {
            vmovups(Xbyak::Ymm(tmpIdx + i), Xbyak::Ymm(startIdx + i));
        }
    }

    // First round of horizontal adds
    vhaddps(Xbyak::Ymm(tmpIdx), Xbyak::Ymm(tmpIdx),
            Xbyak::Ymm(tmpIdx + 1)); // First pair (with zero if blockSize=1)

    // Second round of horizontal adds
    vhaddps(Xbyak::Ymm(tmpIdx + 2), Xbyak::Ymm(tmpIdx + 2),
            Xbyak::Ymm(tmpIdx + 3));

    // Third round of horizontal adds
    vhaddps(Xbyak::Ymm(tmpIdx), Xbyak::Ymm(tmpIdx), Xbyak::Ymm(tmpIdx + 2));

    // Final reduction from YMM to XMM
    vextractf128(Xbyak::Xmm(tmpIdx + 1), Xbyak::Ymm(tmpIdx),
                 1); // Extract upper 128-bits
    vaddps(Xbyak::Xmm(tmpIdx), Xbyak::Xmm(tmpIdx + 1),
           Xbyak::Xmm(tmpIdx)); // Add to lower 128-bits

    // Result is now in the XMM portion of startIdx
    // - For blockSize=1: Only first float is valid
    // - For blockSize=2: First two floats are valid
    // - For blockSize=3: First three floats are valid
    // - For blockSize=4: All four floats are valid
    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::reduceAccumulation(int mSize)
{
    // Process mSize registers in blocks of the simdWidthF32
    for (iter_t i = 0; i < mSize; i += simdWidthF32) {
        // Number of registers to process in this ZMM block
        int blockSize = (mSize - i) < simdWidthF32 ? (mSize - i) : simdWidthF32;

        // Process this block in groups of 4 registers
        for (iter_t j = 0; j < blockSize; j += 4) {
            int subBlockSize = (blockSize - j) < 4 ? (blockSize - j) : 4;

            // Reduce 4 (or fewer) ZMMs to one XMM
            RETURN_IF_ERROR(
                (reduceToXmm(accumBaseIdx + i + j, tmpBaseIdx, subBlockSize)));

            // Insert the resulting XMM
            // into the appropriate
            // position in destination
            // ZMM
            vinsertf32x4(RegType(accumBaseIdx + i / simdWidthF32),
                         RegType(accumBaseIdx + i / simdWidthF32),
                         Xbyak::Xmm(tmpBaseIdx), j / 4);
        }
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::scaleAccumulationWithAlpha(int mSize)
{
    mov(regKIter, ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, alpha)]);
    vbroadcastss(RegType(tmpBaseIdx), ptr[regKIter]);
    for (iter_t i = 0; i < (mSize + simdWidthF32 - 1) / simdWidthF32; i += 1) {
        vmulps(RegType(accumBaseIdx + i), RegType(accumBaseIdx + i),
               RegType(tmpBaseIdx));
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::scaleYWithBetaRowStored(int mSize, bool betaOne)
{
    if (!betaOne) {
        mov(regKIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, beta)]);
        vbroadcastss(RegType(xBaseIdx), ptr[regKIter]);
    }

    inLocalLabel();
    Xbyak::Label label_betaop_row, label_betaop_row_end;

    // Check for BF16 downscaling path
    if (c_downscale < DLP_F32) {
        // Check for is_first_k
        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, is_first_k));
        test(regTmp2, regTmp2);
        je(label_betaop_row, T_NEAR);

        utils::loadAttrField(
            *this, regTmpYptr, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, buf_downscale));

        // NULL check
        cmp(regTmpYptr, 0);
        je(label_betaop_row, T_NEAR);

        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, post_op_c_j));
        lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

        add(regTmpYptr, regTmp2);

        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, rs_c_downscale));
        lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]); // BF16 stride

        utils::loadAttrField(
            *this, regKIter, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, post_op_c_i));

        imul(regKIter, regTmp2);
        add(regTmpYptr, regKIter);

        // regTmp2 now contains BF16 stride, regTmpYptr points to downscale
        // buffer
        lea(regTmp1, ptr[regTmp2 + 2 * regTmp2]); // regTmp1 = stride + 2*stride

        for (iter_t i = 0; i < (mSize + simdWidthF32 - 1) / simdWidthF32;
             i += 1) {
            int blockSize  = ((mSize - i * simdWidthF32) < simdWidthF32)
                                 ? (mSize - i * simdWidthF32)
                                 : simdWidthF32;
            int num_blocks = blockSize / 4;
            int rem_block  = blockSize % 4;
            regInit(tmpBaseIdx, tmpReg);

            for (iter_t j = 0; j < num_blocks; j += 1) {
                // Load 4 BF16 values and convert to F32 by placing in upper 16
                // bits
                vxorps(Xbyak::Xmm(tmpBaseIdx), Xbyak::Xmm(tmpBaseIdx),
                       Xbyak::Xmm(tmpBaseIdx));
                vpinsrw(Xbyak::Xmm(tmpBaseIdx), Xbyak::Xmm(tmpBaseIdx),
                        ptr[regTmpYptr], 1); // position 1 = bits 16-31
                vbroadcastss(RegType(tmpBaseIdx), Xbyak::Xmm(tmpBaseIdx));

                vxorps(Xbyak::Xmm(tmpBaseIdx + 1), Xbyak::Xmm(tmpBaseIdx + 1),
                       Xbyak::Xmm(tmpBaseIdx + 1));
                vpinsrw(Xbyak::Xmm(tmpBaseIdx + 1), Xbyak::Xmm(tmpBaseIdx + 1),
                        ptr[regTmpYptr + regTmp2], 1);
                vbroadcastss(RegType(tmpBaseIdx + 1),
                             Xbyak::Xmm(tmpBaseIdx + 1));

                vxorps(Xbyak::Xmm(tmpBaseIdx + 2), Xbyak::Xmm(tmpBaseIdx + 2),
                       Xbyak::Xmm(tmpBaseIdx + 2));
                vpinsrw(Xbyak::Xmm(tmpBaseIdx + 2), Xbyak::Xmm(tmpBaseIdx + 2),
                        ptr[regTmpYptr + 2 * regTmp2], 1);
                vbroadcastss(RegType(tmpBaseIdx + 2),
                             Xbyak::Xmm(tmpBaseIdx + 2));

                vxorps(Xbyak::Xmm(tmpBaseIdx + 3), Xbyak::Xmm(tmpBaseIdx + 3),
                       Xbyak::Xmm(tmpBaseIdx + 3));
                vpinsrw(Xbyak::Xmm(tmpBaseIdx + 3), Xbyak::Xmm(tmpBaseIdx + 3),
                        ptr[regTmpYptr + regTmp1], 1);
                vbroadcastss(RegType(tmpBaseIdx + 3),
                             Xbyak::Xmm(tmpBaseIdx + 3));

                // Now continue with EXACT same logic as F32 path
                vunpcklps(RegType(tmpBaseIdx), RegType(tmpBaseIdx),
                          RegType(tmpBaseIdx + 1));
                vunpcklps(RegType(tmpBaseIdx + 2), RegType(tmpBaseIdx + 2),
                          RegType(tmpBaseIdx + 3));
                vshufps(RegType(tmpBaseIdx), RegType(tmpBaseIdx),
                        RegType(tmpBaseIdx + 2), 0x44);

                vinsertf32x4(RegType(yBaseIdx + i), RegType(yBaseIdx + i),
                             Xbyak::Xmm(tmpBaseIdx), j);
                lea(regTmpYptr, ptr[regTmpYptr + regTmp2 * 4]);
            }

            if (rem_block) {
                // Handle remaining elements with same pattern
                switch (rem_block) {
                    case 3:
                        vxorps(Xbyak::Xmm(tmpBaseIdx + 2),
                               Xbyak::Xmm(tmpBaseIdx + 2),
                               Xbyak::Xmm(tmpBaseIdx + 2));
                        vpinsrw(Xbyak::Xmm(tmpBaseIdx + 2),
                                Xbyak::Xmm(tmpBaseIdx + 2),
                                ptr[regTmpYptr + regTmp2 * 2], 1);
                        vbroadcastss(RegType(tmpBaseIdx + 2),
                                     Xbyak::Xmm(tmpBaseIdx + 2));
                        [[fallthrough]];
                    case 2:
                        vxorps(Xbyak::Xmm(tmpBaseIdx + 1),
                               Xbyak::Xmm(tmpBaseIdx + 1),
                               Xbyak::Xmm(tmpBaseIdx + 1));
                        vpinsrw(Xbyak::Xmm(tmpBaseIdx + 1),
                                Xbyak::Xmm(tmpBaseIdx + 1),
                                ptr[regTmpYptr + regTmp2], 1);
                        vbroadcastss(RegType(tmpBaseIdx + 1),
                                     Xbyak::Xmm(tmpBaseIdx + 1));
                        [[fallthrough]];
                    case 1:
                        vxorps(Xbyak::Xmm(tmpBaseIdx), Xbyak::Xmm(tmpBaseIdx),
                               Xbyak::Xmm(tmpBaseIdx));
                        vpinsrw(Xbyak::Xmm(tmpBaseIdx), Xbyak::Xmm(tmpBaseIdx),
                                ptr[regTmpYptr], 1);
                        vbroadcastss(RegType(tmpBaseIdx),
                                     Xbyak::Xmm(tmpBaseIdx));
                        [[fallthrough]];
                    case 0:
                        break;
                }

                // Same unpack/shuffle logic as F32
                vunpcklps(RegType(tmpBaseIdx), RegType(tmpBaseIdx),
                          RegType(tmpBaseIdx + 1));
                vunpcklps(RegType(tmpBaseIdx + 2), RegType(tmpBaseIdx + 2),
                          RegType(tmpBaseIdx + 3));
                vshufps(RegType(tmpBaseIdx), RegType(tmpBaseIdx),
                        RegType(tmpBaseIdx + 2), 0x44);

                vinsertf32x4(RegType(yBaseIdx + i), RegType(yBaseIdx + i),
                             Xbyak::Xmm(tmpBaseIdx), num_blocks);
            }

            if (betaOne) {
                vaddps(RegType(accumBaseIdx + i), RegType(accumBaseIdx + i),
                       RegType(yBaseIdx + i));
            } else {
                vmulps(RegType(tmpBaseIdx), RegType(xBaseIdx),
                       RegType(yBaseIdx + i));
                vaddps(RegType(accumBaseIdx + i), RegType(accumBaseIdx + i),
                       RegType(tmpBaseIdx));
            }
        }

        jmp(label_betaop_row_end, T_NEAR);
        L(label_betaop_row);
    }

    // F32 path (original code)
    // Store offsets for Y, using it's row-stride
    lea(regTmp1, ptr[regRsC + 2 * regRsC]); // regTmp1 = rsC + 2*rsC
    for (iter_t i = 0; i < (mSize + simdWidthF32 - 1) / simdWidthF32; i += 1) {
        int blockSize  = ((mSize - i * simdWidthF32) < simdWidthF32)
                             ? (mSize - i * simdWidthF32)
                             : simdWidthF32;
        int num_blocks = blockSize / 4;
        int rem_block  = blockSize % 4;
        regInit(tmpBaseIdx, tmpReg);
        for (iter_t j = 0; j < num_blocks; j += 1) {
            vbroadcastss(RegType(tmpBaseIdx), ptr[regTmpYptr]);
            vbroadcastss(RegType(tmpBaseIdx + 1), ptr[regTmpYptr + regRsC]);
            vbroadcastss(RegType(tmpBaseIdx + 2), ptr[regTmpYptr + 2 * regRsC]);
            vbroadcastss(RegType(tmpBaseIdx + 3), ptr[regTmpYptr + regTmp1]);
            vunpcklps(RegType(tmpBaseIdx), RegType(tmpBaseIdx),
                      RegType(tmpBaseIdx + 1));
            vunpcklps(RegType(tmpBaseIdx + 2), RegType(tmpBaseIdx + 2),
                      RegType(tmpBaseIdx + 3));
            vshufps(RegType(tmpBaseIdx), RegType(tmpBaseIdx),
                    RegType(tmpBaseIdx + 2), 0x44);

            if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
                vinsertf128(Xbyak::Ymm(yBaseIdx + i), Xbyak::Ymm(yBaseIdx + i),
                            Xbyak::Xmm(tmpBaseIdx), j);
            } else {
                vinsertf32x4(RegType(yBaseIdx + i), RegType(yBaseIdx + i),
                             Xbyak::Xmm(tmpBaseIdx), j);
            }
            lea(regTmpYptr, ptr[regTmpYptr + regRsC * 4]);
        }
        if (rem_block) {
            switch (rem_block) {
                case 3:
                    vbroadcastss(RegType(tmpBaseIdx + 2),
                                 ptr[regTmpYptr + regRsC * 2]);
                    [[fallthrough]];
                case 2:
                    vbroadcastss(RegType(tmpBaseIdx + 1),
                                 ptr[regTmpYptr + regRsC]);
                    [[fallthrough]];
                case 1:
                    vbroadcastss(RegType(tmpBaseIdx), ptr[regTmpYptr]);
                    [[fallthrough]];
                case 0:
                    break;
            }
            vunpcklps(RegType(tmpBaseIdx), RegType(tmpBaseIdx),
                      RegType(tmpBaseIdx + 1));
            vunpcklps(RegType(tmpBaseIdx + 2), RegType(tmpBaseIdx + 2),
                      RegType(tmpBaseIdx + 3));
            vshufps(RegType(tmpBaseIdx), RegType(tmpBaseIdx),
                    RegType(tmpBaseIdx + 2), 0x44);
            if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
                vinsertf128(Xbyak::Ymm(yBaseIdx + i), Xbyak::Ymm(yBaseIdx + i),
                            Xbyak::Xmm(tmpBaseIdx), num_blocks);
            } else {
                vinsertf32x4(RegType(yBaseIdx + i), RegType(yBaseIdx + i),
                             Xbyak::Xmm(tmpBaseIdx), num_blocks);
            }
        }

        if (betaOne) {
            vaddps(RegType(accumBaseIdx + i), RegType(accumBaseIdx + i),
                   RegType(yBaseIdx + i));
        } else {
            // Todo: change it to fma later along with reference using fma,
            // or else gives accuracy diff
            vmulps(RegType(tmpBaseIdx), RegType(xBaseIdx),
                   RegType(yBaseIdx + i));
            vaddps(RegType(accumBaseIdx + i), RegType(accumBaseIdx + i),
                   RegType(tmpBaseIdx));
        }
    }

    L(label_betaop_row_end);
    outLocalLabel();
    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::scaleYWithBetaColStored(int mSize, bool betaOne)
{
    inLocalLabel();
    Xbyak::Label label_betaop_col, label_betaop_col_end;
    if (!betaOne) {
        mov(regKIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, beta)]);
        vbroadcastss(RegType(xBaseIdx), ptr[regKIter]);
    }
    int mLeft = mSize % simdWidthF32;

    if (c_downscale < DLP_F32) {
        // Check for is_first_k
        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, is_first_k));
        test(regTmp2, regTmp2);
        je(label_betaop_col, T_NEAR);

        utils::loadAttrField(
            *this, regTmpYptr, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, buf_downscale));

        // NULL check
        cmp(regTmpYptr, 0);
        je(label_betaop_col, T_NEAR);

        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, post_op_c_j));
        lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

        add(regTmpYptr, regTmp2);

        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, rs_c_downscale));
        lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]); // BF16 stride

        utils::loadAttrField(
            *this, regKIter, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, post_op_c_i));

        imul(regKIter, regTmp2);
        add(regTmpYptr, regKIter);

        // Broadcast shift-by-16 from eax (not a StackFrame temp) — immune to
        // winAbi rsp layout. Do not reintroduce a [rsp+0] spill; on Windows
        // that corrupted the caller's saved xmm6.
        mov(eax, 0x10);
        vpbroadcastd(Xbyak::Zmm(tmpBaseIdx), eax);

        // Store complete SIMD-width chunks
        for (iter_t i = 0; i < mSize / simdWidthF32; i += 1) {
            vmovdqu16(Xbyak::Ymm(tmpBaseIdx + 1), ptr[regTmpYptr]);
            vpmovsxwd(Xbyak::Zmm(tmpBaseIdx + 1), Xbyak::Ymm(tmpBaseIdx + 1));
            vpsllvd(Xbyak::Zmm(tmpBaseIdx + 1), Xbyak::Zmm(tmpBaseIdx + 1),
                    Xbyak::Zmm(tmpBaseIdx));
            vmulps(Xbyak::Zmm(tmpBaseIdx + 2), Xbyak::Zmm(xBaseIdx),
                   Xbyak::Zmm(tmpBaseIdx + 1));
            vaddps(Xbyak::Zmm(accumBaseIdx + i), Xbyak::Zmm(accumBaseIdx + i),
                   Xbyak::Zmm(tmpBaseIdx + 2));
            lea(regTmpYptr, ptr[regTmpYptr + simdWidthF32 * sizeof(bfloat16)]);
        }
        if (mLeft) {
            vmovdqu16(Xbyak::Ymm(tmpBaseIdx + 1) | mask_regs[1] | T_z,
                      ptr[regTmpYptr]);
            vpmovsxwd(Xbyak::Zmm(tmpBaseIdx + 1), Xbyak::Ymm(tmpBaseIdx + 1));
            vpsllvd(Xbyak::Zmm(tmpBaseIdx + 1), Xbyak::Zmm(tmpBaseIdx + 1),
                    Xbyak::Zmm(tmpBaseIdx));
            vmulps(Xbyak::Zmm(tmpBaseIdx + 2), Xbyak::Zmm(xBaseIdx),
                   Xbyak::Zmm(tmpBaseIdx + 1));
            vaddps(Xbyak::Zmm(accumBaseIdx + (mSize / simdWidthF32)),
                   Xbyak::Zmm(accumBaseIdx + (mSize / simdWidthF32)),
                   Xbyak::Zmm(tmpBaseIdx + 2));
        }

        jmp(label_betaop_col_end, T_NEAR);
        L(label_betaop_col);
    }

    for (iter_t i = 0; i < mSize / simdWidthF32; i += 1) {
        if (betaOne) {
            vaddps(RegType(accumBaseIdx + i), RegType(accumBaseIdx + i),
                   ptr[regTmpYptr]);
        } else {
            // Todo: change it to fma later along with reference using fma,
            // or else gives accuracy diff
            vmulps(RegType(tmpBaseIdx), RegType(xBaseIdx), ptr[regTmpYptr]);
            vaddps(RegType(accumBaseIdx + i), RegType(accumBaseIdx + i),
                   RegType(tmpBaseIdx));
        }
        lea(regTmpYptr, ptr[regTmpYptr + simdWidthF32 * sizeof(float)]);
    }
    if (mLeft) {
        if (betaOne) {
            vaddps(RegType(accumBaseIdx + (mSize / simdWidthF32))
                       | mask_regs[1],
                   RegType(accumBaseIdx + (mSize / simdWidthF32)),
                   ptr[regTmpYptr]);
        } else {
            // Todo: change it to fma later along with reference using fma,
            // or else gives accuracy diff
            // Use zero-masking (T_z) to zero unmasked elements on temp register
            vmulps(RegType(tmpBaseIdx) | mask_regs[1] | T_z, RegType(xBaseIdx),
                   ptr[regTmpYptr]);
            vaddps(RegType(accumBaseIdx + (mSize / simdWidthF32)),
                   RegType(accumBaseIdx + (mSize / simdWidthF32)),
                   RegType(tmpBaseIdx));
        }
    }

    L(label_betaop_col_end);
    outLocalLabel();
    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::scaleYWithBeta(int mSize)
{
    bool is_beta_one = (betaScalingType == dlp::kernel_frame::scalingType::one);

    // NOTE: The Decision Engine will pass betaScalingType as generic for
    // k > KC even when beta = 0. Hence, broadcasting beta and checking if
    // it is actually zero during run-time. This conforms to the standard of
    // avoiding accesses to C when beta = 0.
    // vucomiss sets ZF for unordered too; jp so NaN beta still scales Y.
    Xbyak::Label l_skip_beta_scale;
    Xbyak::Label l_beta_nonzero;
    int          betaRegIdx    = xBaseIdx;
    int          scratchRegIdx = tmpBaseIdx;
    mov(regKIter, ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, beta)]);
    vbroadcastss(RegType(betaRegIdx), ptr[regKIter]);
    vxorps(RegType(scratchRegIdx), RegType(scratchRegIdx),
           RegType(scratchRegIdx));
    vucomiss(Xbyak::Xmm(betaRegIdx), Xbyak::Xmm(scratchRegIdx));
    jp(l_beta_nonzero, T_NEAR);
    je(l_skip_beta_scale, T_NEAR);
    L(l_beta_nonzero);

    if (betaScalingType != dlp::kernel_frame::scalingType::zero) {
        mov(regTmpYptr, regYptr);
        // yFormat is set to colMajor as part of runtime params when rsC = 1
        if (yFormat == dlp::kernel_frame::storageFormat::colMajor) {
            RETURN_IF_ERROR((scaleYWithBetaColStored(mSize, is_beta_one)));
        } else {
            RETURN_IF_ERROR((scaleYWithBetaRowStored(mSize, is_beta_one)));
        }
    }

    L(l_skip_beta_scale);

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::storeYValuesColStored(int mSize)
{
    inLocalLabel();
    Xbyak::Label label_storeop_col, label_storeop_col_end;

    if (c_downscale < DLP_F32) {
        // Check for is_last_k
        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, is_last_k));
        test(regTmp2, regTmp2);
        je(label_storeop_col, T_NEAR);

        utils::loadAttrField(
            *this, regTmpYptr, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, buf_downscale));

        // NULL check
        cmp(regTmpYptr, 0);
        je(label_storeop_col, T_NEAR);

        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, post_op_c_j));
        lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

        add(regTmpYptr, regTmp2);

        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, rs_c_downscale));
        lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]); // BF16 stride

        utils::loadAttrField(
            *this, regKIter, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, post_op_c_i));

        imul(regKIter, regTmp2);
        add(regTmpYptr, regKIter);

        RETURN_IF_ERROR(
            emitN1ContiguousStore(mSize, dlp::kernel_frame::DataType::bf16));

        jmp(label_storeop_col_end, T_NEAR);
        L(label_storeop_col);
    }

    RETURN_IF_ERROR(
        emitN1ContiguousStore(mSize, dlp::kernel_frame::DataType::f32));

    L(label_storeop_col_end);
    outLocalLabel();
    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::emitN1ContiguousStore(
    int mSize, dlp::kernel_frame::DataType destinationType)
{
    const int mLeft     = mSize % simdWidthF32;
    auto      storeMask = store::StoreMask::none();
    if (mLeft) {
        storeMask = store::StoreMask::opmask(mask_regs[1]);
    }
    const auto convert =
        destinationType == dlp::kernel_frame::DataType::bf16
            ? store::StoreSpec::nativeBf16(dlp::kernel_frame::DataType::f32)
            : store::StoreSpec::convert(dlp::kernel_frame::DataType::f32,
                                        dlp::kernel_frame::DataType::f32);
    const store::GemvN1StoreRequest request{
        store::GemvN1Source::packedLanes(
            store::RegSpan{ accumBaseIdx, store::SourceRegWidth::zmm, mSize }),
        store::GemvN1Destination::contiguousAdvanceComplete(regTmpYptr, regTmp1,
                                                            storeMask),
        convert, store::StoreTemps::none()
    };
    return store::emit<KType>(*this, request);
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::storeYValuesRowStored(int mSize)
{
    // Store all reduced results - after reduction, results are in
    // RegType(accumBaseIdx + 0) For MR=16, we need to store 16 float values
    // from 1 ZMM register vmovups(ptr[regTmpYptr], RegType(accumBaseIdx + 0));

    inLocalLabel();
    for (iter_t i = 0; i < (mSize + simdWidthF32 - 1) / simdWidthF32; i++) {
        Xbyak::Label label_storeop_row, label_storeop_row_end;
        int          elements_in_reg =
            (i < mSize / simdWidthF32) ? simdWidthF32 : (mSize % simdWidthF32);
        if (elements_in_reg == 0)
            break;

        // Extract once before the runtime destination branch.
        for (iter_t j = 0; j < elements_in_reg; j += 4) {
            if constexpr (KType == utils::kernelInstrType::avx2_ymm_16_reg) {
                vextractf128(Xbyak::Xmm(tmpBaseIdx + j / 4),
                             RegType(accumBaseIdx + i), j / 4);
            } else {
                vextractf32x4(Xbyak::Xmm(tmpBaseIdx + j / 4),
                              RegType(accumBaseIdx + i), j / 4);
            }
        }

        if (c_downscale < DLP_F32) {
            utils::loadAttrField(
                *this, regTmp2, stackPtr,
                offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, is_last_k));
            test(regTmp2, regTmp2);
            je(label_storeop_row, T_NEAR);

            utils::loadAttrField(
                *this, regTmpYptr, stackPtr,
                offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, buf_downscale));

            // NULL check
            cmp(regTmpYptr, 0);
            je(label_storeop_row, T_NEAR);

            utils::loadAttrField(
                *this, regTmp2, stackPtr,
                offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, post_op_c_j));
            lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

            add(regTmpYptr, regTmp2);

            utils::loadAttrField(
                *this, regTmp2, stackPtr,
                offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, rs_c_downscale));
            lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]); // BF16 stride

            utils::loadAttrField(
                *this, regKIter, stackPtr,
                offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, post_op_c_i));

            imul(regKIter, regTmp2);
            add(regTmpYptr, regKIter);

            RETURN_IF_ERROR(emitN1ScalarStore(
                i, 1, simdWidthF32, elements_in_reg,
                dlp::kernel_frame::DataType::bf16, regTmp2, false));

            jmp(label_storeop_row_end, T_NEAR);
            L(label_storeop_row);
        }

        RETURN_IF_ERROR(emitN1ScalarStore(i, 1, simdWidthF32, elements_in_reg,
                                          dlp::kernel_frame::DataType::f32,
                                          regRsC, false));

        L(label_storeop_row_end);
    }
    outLocalLabel();

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::storeHalfWidthResult(int mSize)
{
    // Terminal shape-changing GLU (column-major m=1, swapped into this N1
    // kernel): the lane-wise de-interleave has packed the mSize/2 GLU results
    // into the low lanes of each accumulator (gate = even rows, up = odd rows).
    // The fold halves along the kernel's M dimension, so the compacted results
    // are written to the caller's D buffer in D's column-major storage order:
    // element (post_op_c_j, p) lives at buf_d + post_op_c_j*elt + p*ld_d*elt,
    // so consecutive results (global index p = post_op_c_i/2 + local) are ld_d
    // apart -- a strided scatter, correct for any ld_d >= m (padded D
    // included). Earlier K-blocks keep the 2I partials in C via the full-width
    // store; on the last block only D is written. Called only on is_last_k
    // (storeYValues already branched).
    if (mSize == 1) {
        return dlp::jit::jitGeneratorError::success;
    }

    const int regs     = (mSize + simdWidthF32 - 1) / simdWidthF32;
    const int eltBytes = (c_downscale < DLP_F32) ? (int)sizeof(bfloat16)
                                                 : (int)sizeof(float);

    // base = buf_d + post_op_c_j*elt + (post_op_c_i/2)*ld_d*elt. regTmp2 keeps
    // the per-result byte stride (ld_d*elt) live across the scatter loop.
    utils::loadAttrField(*this, regTmpYptr, stackPtr,
                         offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, buf_d));
    utils::loadAttrField(*this, regKIter, stackPtr,
                         offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, post_op_c_j));
    lea(regKIter, ptr[regKIter * eltBytes]);
    add(regTmpYptr, regKIter);

    utils::loadAttrField(*this, regTmp2, stackPtr,
                         offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, ld_d));
    lea(regTmp2, ptr[regTmp2 * eltBytes]); // per-result byte stride (ld_d*elt)

    utils::loadAttrField(*this, regKIter, stackPtr,
                         offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, post_op_c_i));
    shr(regKIter, 1);
    imul(regKIter, regTmp2);
    add(regTmpYptr, regKIter); // base += (post_op_c_i/2)*ld_d*elt

    const int  rowsInLastReg   = mSize % simdWidthF32 ? mSize % simdWidthF32
                                                      : simdWidthF32;
    const auto destinationType = c_downscale < DLP_F32
                                     ? dlp::kernel_frame::DataType::bf16
                                     : dlp::kernel_frame::DataType::f32;
    const int  compactLanes    = rowsInLastReg / 2;
    const int  compactRegs     = regs - (compactLanes == 0 ? 1 : 0);
    const int  lanesInLastReg  = compactLanes == 0 ? simdWidthF32 / 2
                                                   : compactLanes;
    return emitN1ScalarStore(0, compactRegs, simdWidthF32 / 2, lanesInLastReg,
                             destinationType, regTmp2, true);
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::emitN1ScalarStore(
    int                         regOffset,
    int                         regCount,
    int                         lanesPerReg,
    int                         lanesInLastReg,
    dlp::kernel_frame::DataType destinationType,
    const Xbyak::Reg64&         regRsC,
    bool                        compact)
{
    const std::size_t scratchCount =
        compact && destinationType == dlp::kernel_frame::DataType::bf16 ? 1
        : compact ? static_cast<std::size_t>((lanesPerReg + 3) / 4)
                  : static_cast<std::size_t>((lanesInLastReg + 3) / 4);
    std::array<int, 4> scratchRegisters{};
    for (std::size_t i = 0; i < scratchCount; ++i) {
        scratchRegisters[i] = tmpBaseIdx + static_cast<int>(i);
    }
    const auto convert =
        destinationType == dlp::kernel_frame::DataType::bf16
            ? store::StoreSpec::nativeBf16(dlp::kernel_frame::DataType::f32)
            : store::StoreSpec::convert(dlp::kernel_frame::DataType::f32,
                                        dlp::kernel_frame::DataType::f32);

    const auto source =
        compact ? store::GemvN1Source::packedLanes(store::RegSpan{
                      accumBaseIdx + regOffset, store::SourceRegWidth::ymm,
                      regCount == 0
                          ? 0
                          : (regCount - 1) * lanesPerReg + lanesInLastReg })
                : store::GemvN1Source::extractedXmm(
                      scratchRegisters.data(), scratchCount, lanesInLastReg);
    const auto                      scratch = compact
                                                  ? store::StoreTemps::withZmm(scratchRegisters[0])
                                                  : store::StoreTemps::none();
    const store::GemvN1StoreRequest request{
        source, store::GemvN1Destination::scalarStrided(regTmpYptr, regRsC),
        convert, scratch
    };
    return store::emit<KType>(*this, request);
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::storeYValues(int mSize)
{
    inLocalLabel();
    Xbyak::Label label_store_end;

    if (storeHalfWidthResults) {
        // Terminal shape-changing GLU: on the last K-block the accumulators
        // hold the de-interleaved I results and are stored half-width; earlier
        // K-blocks store the full-width 2I partials so the next block can
        // accumulate on top. The same kernel runs for every K-block, so branch
        // at runtime on is_last_k.
        Xbyak::Label label_full_width;
        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, is_last_k));
        test(regTmp2, regTmp2);
        je(label_full_width, T_NEAR);
        RETURN_IF_ERROR((storeHalfWidthResult(mSize)));
        jmp(label_store_end, T_NEAR);
        L(label_full_width);
    }

    // Store values from Y
    mov(regTmpYptr, regYptr);
    if (yFormat == dlp::kernel_frame::storageFormat::colMajor) {
        RETURN_IF_ERROR((storeYValuesColStored(mSize)));
    } else {
        RETURN_IF_ERROR((storeYValuesRowStored(mSize)));
    }

    L(label_store_end);
    outLocalLabel();
    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVN1<KType>::generateKernel(utils::gemvN1GeneratorParams& params)
{
    RETURN_IF_ERROR(utils::jitGeneratorUtils::checkValidGemvN1Params(params));
    // No StackFrame locals: BF16 beta shift broadcasts from eax.
    Xbyak::util::StackFrame frame(this, 1,
                                  12 | Xbyak::util::UseRBPAsFramePointer, 0);
    initializeStackFrame(frame);

    // Preserve callee-saved xmm6-15 across the kernel call on Windows x64
    // (no-op on Linux/SysV). See utils::winAbiVectorGuard.
    utils::winAbiVectorGuard winAbiGuard(this);

    // Initializes generator params
    initializeParameters(params);
    // initialize register allocation params based on ISA
    RETURN_IF_ERROR((allocateRegisters()));

    // Acquire the addresses of A and Y
    mov(regAptr, ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, a)]);
    mov(regYptr, ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, y)]);

    inLocalLabel();

    loadMasks();

    // Create kernel ops handler once for the entire kernel
    std::unique_ptr<gen::kernelOpsHandler<KType>> kernelOpsHandlerPtr;
    if (!params.kernelOps.empty()) {
        kernelOpsHandlerPtr =
            std::make_unique<gen::kernelOpsHandler<KType>>(this);
    }

    // Set the for-loop sequence for m-dimension
    if (params.mloop) {
        mov(regMIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, m_iter)]);
        test(regMIter, regMIter);
        jz(label_m_loop_end, T_NEAR);
        L(label_m_loop_start);
        // }

        // Zero out accumulator registers for this m iteration
        regInit(accumBaseIdx, MR);

        // Y prefetch, before the k-loop
        if (betaScalingType != dlp::kernel_frame::scalingType::zero) {
            prefetcht0(ptr[regYptr]);
        }

        // K-loop is not needed if alpha is zero
        if (params.alphaScalingType != dlp::kernel_frame::scalingType::zero) {
            // Acquire the pointers for A
            // One is used in the m-loop, while other in the k-loop
            mov(regTmpAptr, regAptr);
            mov(regTmpYptr, regAptr);

            // Acquire the address of X
            mov(regXptr,
                ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, x)]);

            // Set the for-loop sequence for k-dimension
            if (params.kloop) {
                // L1-cache aliasing mitigation: when the DE has flagged
                // this shape as alias-prone (rsA near a multiple of the
                // L1D way size and MR > L1D associativity), emit a
                // two-pass MR/2 k-loop body so each pass stays within
                // the L1D associativity budget. Otherwise emit the
                // standard single-pass MR body. The decision is made
                // at codegen time from `params.aliasMrSplit` -- no
                // runtime stride check is emitted in the kernel.
                if (!params.aliasMrSplit) {
                    // --- Single-pass MR body (non-aliasing strides) ---
                    mov(regKIter,
                        ptr[stackPtr
                            + offsetof(dlp::kernels::gemvN1Params, k_iter)]);
                    test(regKIter, regKIter);
                    jz(label_m_loop_k_loop_end, T_NEAR);
                    L(label_m_loop_k_loop_start);

                    RETURN_IF_ERROR((loadXValues()));
                    RETURN_IF_ERROR((processMRBlock(MR)));

                    add(regTmpYptr, simdWidthBF16 * aElemBytes);
                    mov(regTmpAptr, regTmpYptr);
                    add(regXptr, RegBytes);

                    sub(regKIter, 1);
                    jnz(label_m_loop_k_loop_start, T_NEAR);
                } else {
                    // --- Two-pass MR/2 body (alias-prone strides) ---
                    // Pass 1: rows 0..MR/2-1
                    {
                        Xbyak::Label lp1_start, lp1_end;
                        mov(regKIter, ptr[stackPtr
                                          + offsetof(dlp::kernels::gemvN1Params,
                                                     k_iter)]);
                        test(regKIter, regKIter);
                        jz(lp1_end, T_NEAR);
                        L(lp1_start);

                        RETURN_IF_ERROR((loadXValues()));
                        RETURN_IF_ERROR((processMRBlock(MR / 2)));

                        add(regTmpYptr, simdWidthBF16 * aElemBytes);
                        mov(regTmpAptr, regTmpYptr);
                        add(regXptr, RegBytes);

                        sub(regKIter, 1);
                        jnz(lp1_start, T_NEAR);
                        L(lp1_end);
                    }

                    // Save end-of-pass-1 column position for use as
                    // the k-fringe starting column.
                    mov(regTmp2, regTmpYptr);

                    // Advance A base by MR/2 rows for pass 2.
                    mov(regTmpYptr, regAptr);
                    alias_mitigation::emitAdvanceRows(this, MR / 2, regTmpYptr,
                                                      regRsA, regTmp1);
                    mov(regTmpAptr, regTmpYptr);

                    // Reset X pointer for pass 2.
                    mov(regXptr,
                        ptr[stackPtr
                            + offsetof(dlp::kernels::gemvN1Params, x)]);

                    // Pass 2: rows MR/2..MR-1 (accumulators shifted by
                    // MR/2 so the upper-half ZMMs get populated).
                    {
                        const int savedAccumBase = accumBaseIdx;
                        accumBaseIdx += MR / 2;

                        Xbyak::Label lp2_start, lp2_end;
                        mov(regKIter, ptr[stackPtr
                                          + offsetof(dlp::kernels::gemvN1Params,
                                                     k_iter)]);
                        test(regKIter, regKIter);
                        jz(lp2_end, T_NEAR);
                        L(lp2_start);

                        RETURN_IF_ERROR((loadXValues()));
                        RETURN_IF_ERROR((processMRBlock(MR / 2)));

                        add(regTmpYptr, simdWidthBF16 * aElemBytes);
                        mov(regTmpAptr, regTmpYptr);
                        add(regXptr, RegBytes);

                        sub(regKIter, 1);
                        jnz(lp2_start, T_NEAR);
                        L(lp2_end);

                        accumBaseIdx = savedAccumBase;
                    }

                    // Restore A column position for the shared k-fringe.
                    mov(regTmpYptr, regTmp2);
                    mov(regTmpAptr, regTmpYptr);
                }
            }
            L(label_m_loop_k_loop_end);

            if (params.kfringe) {
                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvN1Params, k_left)]);
                test(regKIter, regKIter);
                jz(label_m_loop_k_fringe_end, T_NEAR);
                L(label_m_loop_k_fringe_start);

                RETURN_IF_ERROR((loadXValues(true)));
                RETURN_IF_ERROR((processMRBlock(MR, true)));
            }

            L(label_m_loop_k_fringe_end);

            // Reduce the accumulation registers to XMMs, and put it in
            // ZMMs
            reduceAccumulation(MR);

            // Alpha scaling
            if (params.alphaScalingType
                != dlp::kernel_frame::scalingType::one) {
                scaleAccumulationWithAlpha(MR);
            }
        }

        // Working good for element-wise loads/stores for C.
        scaleYWithBeta(MR);

        if (kernelOpsHandlerPtr) {
            // Gate post-ops on is_last_k: WoQ (bf16s4/u4) frames reuse this
            // kernel chunked over K and would otherwise re-apply per chunk.
            Xbyak::Label label_skip_kernel_ops;
            utils::loadAttrField(
                *this, regTmp1, stackPtr,
                offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, is_last_k));
            test(regTmp1, regTmp1);
            je(label_skip_kernel_ops, T_NEAR);

            using VecPoolType =
                utils::registerPool<typename Traits::RegType, Traits::numRegs>;
            using MaskPoolType =
                utils::registerPool<Xbyak::Opmask, Traits::numMaskRegs>;

            VecPoolType vecPool;
            vecPool.setAccumulators(accumBaseIdx, yReg);
            RETURN_IF_ERROR(vecPool.init(this, Traits::regBytes));

            MaskPoolType maskPool;
            maskPool.addPreserve(utils::MASK_START_IDX, 2);
            RETURN_IF_ERROR(maskPool.init(this, utils::maskSaveWidth<KType>(),
                                          Traits::reservedMaskBits));

            int maskOffset = offsetof(dlp::kernels::gemvN1Params, mmask_avx512);

            RETURN_IF_ERROR((kernelOpsHandlerPtr->generateKernelOps(
                params.kernelOps, stackPtr, dlp::jit::jitAlgoType::gemv_n1,
                params.MR, 1, false, 1, accumBaseIdx, yReg, vecPool, maskPool,
                maskOffset)));

            L(label_skip_kernel_ops);
        }

        RETURN_IF_ERROR(storeYValues(MR));

        // if (params.mloop) {
        // Update pointers for next m iteration(for A and y)
        mov(regTmp2, MR);
        imul(regTmp2, regRsA);
        add(regAptr, regTmp2);
        mov(regTmp1, MR);
        imul(regTmp1, regRsC);
        add(regYptr, regTmp1);

        if (c_downscale < DLP_F32 || !params.kernelOps.empty()) {
            mov(regTmp2, MR);
            utils::addAttrField(
                *this, regKIter, stackPtr,
                offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, post_op_c_i), regTmp2);
        }

        sub(regMIter, 1);
        jnz(label_m_loop_start, T_NEAR);
    }

    L(label_m_loop_end);
    if (params.mfringe) {
        mov(regMIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, m_left)]);
        test(regMIter, regMIter);
        jz(label_m_fringe_end, T_NEAR);
        L(label_m_fringe_start);

        regInit(accumBaseIdx, M_LEFT);

        // K-loop is not needed if alpha is zero
        if (params.alphaScalingType != dlp::kernel_frame::scalingType::zero) {
            // Acquire the pointers for A
            mov(regTmpAptr, regAptr);
            mov(regTmpYptr, regAptr);

            // Acquire the address of X
            mov(regXptr,
                ptr[stackPtr + offsetof(dlp::kernels::gemvN1Params, x)]);

            // Set the for-loop sequence for k-dimension
            if (params.kloop) {
                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvN1Params, k_iter)]);
                test(regKIter, regKIter);
                jz(label_m_fringe_k_loop_end, T_NEAR);
                L(label_m_fringe_k_loop_start);

                // Load the X vector
                RETURN_IF_ERROR((loadXValues()));

                // Process all rows including fringe
                RETURN_IF_ERROR((processMRBlock(M_LEFT)));

                // Save current A pointer and update pointers for next k
                // iteration
                add(regTmpYptr, simdWidthBF16 * aElemBytes);
                mov(regTmpAptr, regTmpYptr);
                add(regXptr, RegBytes); // Since X will be unit-strided (64
                                        // bytes for ZMM)

                sub(regKIter, 1);
                jnz(label_m_fringe_k_loop_start, T_NEAR);
            }
            L(label_m_fringe_k_loop_end);
            if (params.kfringe) {
                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvN1Params, k_left)]);
                test(regKIter, regKIter);
                jz(label_m_fringe_k_fringe_end, T_NEAR);
                L(label_m_fringe_k_fringe_start);

                RETURN_IF_ERROR((loadXValues(true)));

                RETURN_IF_ERROR((processMRBlock(M_LEFT, true)));
            }
            L(label_m_fringe_k_fringe_end);

            // Reduce the accumulation registers to XMMs, and put it in
            // ZMMs
            reduceAccumulation(M_LEFT);
            // Alpha scaling
            if (params.alphaScalingType
                != dlp::kernel_frame::scalingType::one) {
                scaleAccumulationWithAlpha(M_LEFT);
            }
        }

        scaleYWithBeta(M_LEFT);

        if (kernelOpsHandlerPtr) {
            // Gate post-ops on is_last_k: WoQ (bf16s4/u4) frames reuse this
            // kernel chunked over K and would otherwise re-apply per chunk.
            Xbyak::Label label_skip_kernel_ops;
            utils::loadAttrField(
                *this, regTmp1, stackPtr,
                offsetof(dlp::kernels::gemvN1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, is_last_k));
            test(regTmp1, regTmp1);
            je(label_skip_kernel_ops, T_NEAR);

            using VecPoolType =
                utils::registerPool<typename Traits::RegType, Traits::numRegs>;
            using MaskPoolType =
                utils::registerPool<Xbyak::Opmask, Traits::numMaskRegs>;

            int fringeRegs = (M_LEFT + simdWidthF32 - 1) / simdWidthF32;

            VecPoolType vecPool;
            vecPool.setAccumulators(accumBaseIdx, fringeRegs);
            RETURN_IF_ERROR(vecPool.init(this, Traits::regBytes));

            MaskPoolType maskPool;
            maskPool.addPreserve(utils::MASK_START_IDX, 2);
            RETURN_IF_ERROR(maskPool.init(this, utils::maskSaveWidth<KType>(),
                                          Traits::reservedMaskBits));

            int maskOffset = offsetof(dlp::kernels::gemvN1Params, mmask_avx512);

            RETURN_IF_ERROR((kernelOpsHandlerPtr->generateKernelOps(
                params.kernelOps, stackPtr, dlp::jit::jitAlgoType::gemv_n1,
                params.M_LEFT, 1, true, 1, accumBaseIdx, fringeRegs, vecPool,
                maskPool, maskOffset)));

            L(label_skip_kernel_ops);
        }

        RETURN_IF_ERROR(storeYValues(M_LEFT));
    }
    L(label_m_fringe_end);
    outLocalLabel();

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
jitBF16GEMVM1<KType>::jitBF16GEMVM1(size_t maxSize)
    : Xbyak::CodeGenerator(maxSize, Xbyak::AutoGrow)
{
}

template<utils::kernelInstrType KType>
void
jitBF16GEMVM1<KType>::initializeStackFrame(Xbyak::util::StackFrame& frame)
{
    stackPtr    = frame.p[0];
    regBptr     = frame.t[0];
    regXptr     = frame.t[1];
    regYptr     = frame.t[2];
    regTmpYptr  = frame.t[3];
    regNIter    = frame.t[4];
    regKIter    = frame.t[5];
    regKSubIter = frame.t[6];
    regRsB      = frame.t[7];
    regPsB      = frame.t[8];
    regTmp1     = frame.t[9];
    regTmp2     = frame.t[10];
    regIncN     = frame.t[11];
    // regIncK spilled to stack at [rsp + kIncKOffset] since frame
    // pointer mode reserves RBP, leaving only 12 temp registers.
}

template<utils::kernelInstrType KType>
void
jitBF16GEMVM1<KType>::initializeParameters(utils::gemvM1GeneratorParams& params)
{
    NR               = params.NR;
    N_LEFT           = params.N_LEFT;
    RS_B_N_LEFT_16   = params.RS_B_N_LEFT_16;
    RS_B_N_LEFT_LT16 = params.RS_B_N_LEFT_LT16;
    KC               = params.KC;
    K_SUB_ITER       = params.K_SUB_ITER;
    yFormat          = params.yFormat;
    alphaScalingType = params.alphaScalingType;
    betaScalingType  = params.betaScalingType;
    mtag_b           = params.mtag_b;
    aIsF32           = params.aIsF32;
    xElemBytes       = aIsF32 ? sizeof(float) : sizeof(bfloat16);

    c_downscale           = params.c_downscale;
    storeHalfWidthResults = params.storeHalfWidthResults;

    RegBytes = Traits::regBytes;
    numRegs  = Traits::numRegs;

    simdWidth = RegBytes / sizeof(float); // For f32
    mov(regRsB, NR);
    lea(regRsB, ptr[regRsB * 2]);                // rsB = NR * 2
    lea(regRsB, ptr[regRsB * sizeof(bfloat16)]); // rsB = NR * sizeof(bfloat16)
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::checkValidBF16GemvM1NLeftParams(
    const utils::gemvM1GeneratorParams& params)
{
    // Common GEMV-M1 validation
    RETURN_IF_ERROR(utils::jitGeneratorUtils::checkValidGemvM1Params(params));

    // BF16-specific: validate N_LEFT sub-decomposition fields
    if (params.N_LEFT_LT16 < 0 || params.N_LEFT_LT16 >= 16
        || (params.N_LEFT_16 % 16 != 0) || params.N_LEFT_16 < 0
        || params.N_LEFT_16 > params.NR) {
        return dlp::jit::jitGeneratorError::badKernelInfo;
    }
    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::allocateRegisters()
{
    // Allocate registers according to the following rules:
    // x Registers : K_SUB_ITER(hardset to 4 for now)
    // y Registers : NR/simdWidth
    // Accumulation registers : (NR/simdWidth) * K_SUB_ITER

    // NOTE : For now, the generator only supports NR being a multiple of
    // simdWidth. This makes sense from a performance perspective.
    yReg     = NR / simdWidth;
    xReg     = K_SUB_ITER;
    bReg     = NR / simdWidth;
    accumReg = (NR / simdWidth) * K_SUB_ITER;
    tmpReg   = NR / simdWidth;
    maskReg  = 0; // Set this only when AVX512 codepath is disabled.

    // Direct addressing mode on FMA instructions are avoided here, since
    // we could initiate loads eariler with explicit loads.
    // Thus, both x and B loads are done into registers.
    accumBaseIdx = numRegs - accumReg;
    xBaseIdx     = accumBaseIdx - xReg;
    bBaseIdx     = xBaseIdx - bReg;
    yBaseIdx     = numRegs - yReg;
    maskBaseIdx  = bBaseIdx; // Set this only when AVX512 codepath is disabled.

    if (!Traits::hasMaskSupport) { // Native mask register-file is not supported
                                   // by the architecture.
        maskReg     = 1;
        maskBaseIdx = bBaseIdx - maskReg;
    }

    if (maskBaseIdx < 0) {
        return dlp::jit::jitGeneratorError::badKernelInfo;
    }

    tmpBaseIdx = 0;
    return dlp::jit::jitGeneratorError::success;
}

// zeros out the mentioned number of registers
template<utils::kernelInstrType KType>
void
jitBF16GEMVM1<KType>::regInit(int baseIdx, int numRegs)
{
    for (iter_t i = 0; i < numRegs; i++) {
        vxorps(RegType(baseIdx + i), RegType(baseIdx + i),
               RegType(baseIdx + i));
    }
}

// Calculates the address by breaking it into powers of 2
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::offsetBPtr(int temp)
{
    // Offset register, to be added with base in the caller method.
    xor_(regTmp1, regTmp1);
    int power = 1;
    while (temp > 0) {
        if (temp & 1) {
            lea(regTmp1, ptr[regTmp1 + power * regRsB]);
        }
        temp >>= 1;
        power <<= 1;
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::loadMasks()
{
    // Ensuring mapping only from k1 to k7(to avoid k0 usage internally)
    for (iter_t i = 0; i < utils::NUM_USABLE_MASKS; i++) {
        mask_regs[i] = Xbyak::Opmask(utils::MASK_START_IDX + i);
    }

    // Load the masks
    kmovw(mask_regs[0],
          ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, nmask_avx512)]);

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::maskLoadB(int regIdx, int maskIdx)
{
    vmovups(RegType(bBaseIdx + regIdx) | mask_regs[maskIdx] | T_z,
            ptr[regTmp2 + regIdx * simdWidth * sizeof(float)]);

    return dlp::jit::jitGeneratorError::success;
}

// Broadcasts a k-pair of x (a single element when isSingle, for an odd k)
// across the register. x is BF16, or F32 that is rounded to BF16 here: only
// the elements used are loaded, so nothing is read past the end of x.
template<utils::kernelInstrType KType>
void
jitBF16GEMVM1<KType>::broadcastX(int regIdx, int pairIdx, bool isSingle)
{
    const Xbyak::Address src = ptr[regXptr + 2 * pairIdx * xElemBytes];
    if (aIsF32) {
        Xbyak::Zmm xZmm(regIdx);
        if (isSingle) {
            // Broadcast the one F32, round the 16 copies to BF16 in the lower
            // half, and zero-extend each to 32 bits so that it is paired with
            // a zero.
            Xbyak::Ymm xYmm(regIdx);
            vbroadcastss(xZmm, src);
            vcvtneps2bf16(xYmm, xZmm);
            vpmovzxwd(xZmm, xYmm);
        } else {
            // Broadcast the pair (2 F32, exactly 8 bytes) across the register
            // and round it to BF16 with the register as both sources: each
            // source yields 8 BF16 pairs, one in the lower half and one in
            // the upper, i.e. the pair broadcast 16 times.
            vbroadcastsd(xZmm, src);
            vcvtne2ps2bf16(xZmm, xZmm, xZmm);
        }
    } else if (isSingle) {
        vpbroadcastw(RegType(regIdx), src);
    } else {
        vpbroadcastd(RegType(regIdx), src);
    }
}

// Broadcasts K_SUB_ITER consecutive k-pairs of x, one per x register.
template<utils::kernelInstrType KType>
void
jitBF16GEMVM1<KType>::broadcastXBlock()
{
    if (aIsF32 && (K_SUB_ITER == 4)) {
        // The four pairs are eight F32 elements (exactly 32 bytes). Broadcast
        // them to both halves of the register and round to BF16 with the
        // register as both sources: every 128-bit lane then holds the four
        // BF16 pairs, and one pair per register is picked within the lanes.
        // One conversion serves all four registers. The first register is
        // both the source and the last one written.
        Xbyak::Zmm src(xBaseIdx);
        vbroadcastf64x4(src, yword[regXptr]);
        vcvtne2ps2bf16(src, src, src);
        for (iter_t j = K_SUB_ITER - 1; j >= 0; j--) {
            vpshufd(Xbyak::Zmm(xBaseIdx + j), src, 0x55 * j);
        }
        return;
    }
    // Any other unroll (or a BF16 x): one pair at a time.
    for (iter_t j = 0; j < K_SUB_ITER; j++) {
        broadcastX(xBaseIdx + j, j, false);
    }
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::computeKxnfringe()
{
    broadcastXBlock();

    int n_iter = N_LEFT / simdWidth;
    int n_left = N_LEFT % simdWidth;
    for (iter_t j = 0; j < K_SUB_ITER; j++) {
        for (iter_t i = 0; i < n_iter; i++) {
            // load 32 elements of B
            vmovdqu16(RegType(bBaseIdx + i),
                      ptr[regTmp2 + i * simdWidth * sizeof(float)]);
            vdpbf16ps(RegType(accumBaseIdx + K_SUB_ITER * i + j),
                      RegType(xBaseIdx + j), RegType(bBaseIdx + i));
        }
        if (n_left) {
            maskLoadB(n_iter, 0);
            vdpbf16ps(RegType(accumBaseIdx + K_SUB_ITER * n_iter + j),
                      RegType(xBaseIdx + j), RegType(bBaseIdx + n_iter));
        }
        add(regTmp2, regRsB);
    }
    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::computeKxNR(bool nMask)
{
    mov(regTmp2, regBptr);
    if (!nMask) {
        // broadcast two values of x every time
        // so 4 zmms are used broadcast 8 elements of Xptr(A)
        broadcastXBlock();
        for (iter_t j = 0; j < K_SUB_ITER; j += 1) {
            for (iter_t i = 0; i < NR / simdWidth; i += 1) {
                // load 32 elements of B
                vmovdqu16(RegType(bBaseIdx + i),
                          ptr[regTmp2 + i * simdWidth * sizeof(float)]);
                vdpbf16ps(RegType(accumBaseIdx + K_SUB_ITER * i + j),
                          RegType(xBaseIdx + j), RegType(bBaseIdx + i));
            }
            add(regTmp2, regRsB);
        }
    } else {
        computeKxnfringe();
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::compute1xnfringe(bool kIsOdd)
{
    broadcastX(xBaseIdx, 0, kIsOdd);

    int n_iter = N_LEFT / simdWidth;
    int n_left = N_LEFT % simdWidth;
    for (iter_t i = 0; i < n_iter; i++) {
        xor_(regTmp1, regTmp1);
        lea(regTmp1, ptr[regTmp1 + i * simdWidth * sizeof(float)]);
        vmovdqu16(RegType(bBaseIdx + i), ptr[regTmp2 + regTmp1]);
        vdpbf16ps(RegType(accumBaseIdx + K_SUB_ITER * i), RegType(xBaseIdx),
                  RegType(bBaseIdx + i));
    }
    if (n_left) {
        maskLoadB(n_iter, 0);
        vdpbf16ps(RegType(accumBaseIdx + K_SUB_ITER * n_iter),
                  RegType(xBaseIdx), RegType(bBaseIdx + n_iter));
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::compute1xNR(bool kIsOdd, bool nMask)
{
    mov(regTmp2, regBptr);

    if (!nMask) {

        broadcastX(xBaseIdx, 0, kIsOdd);

        for (iter_t i = 0; i < NR / simdWidth; i += 1) {
            vmovdqu16(RegType(bBaseIdx + i),
                      ptr[regTmp2 + i * simdWidth * sizeof(float)]);
            vdpbf16ps(RegType(accumBaseIdx + K_SUB_ITER * i), RegType(xBaseIdx),
                      RegType(bBaseIdx + i));
        }
    } else {
        compute1xnfringe(kIsOdd);
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::loopKSubIter(bool kfringe, bool nfringe)
{
    // Defining labels locally to avoid redifinition issues
    Xbyak::Label sub_loop_kc_main_loop_start;
    Xbyak::Label sub_loop_kc_main_loop_end;
    Xbyak::Label sub_loop_kc_fringe_loop_start;
    Xbyak::Label sub_loop_kc_fringe_loop_end;
    Xbyak::Label sub_loop_kf_main_loop_start;
    Xbyak::Label sub_loop_kf_main_loop_end;
    Xbyak::Label sub_loop_kf_fringe_loop_start;
    Xbyak::Label sub_loop_kf_fringe_loop_end;
    Xbyak::Label label_k_is_odd_start;
    Xbyak::Label label_k_is_odd_end;

    // We would receive a k-value, representing the blocksize inside
    // the k-loop. If it is possible to iterate over this in blocks of 4,
    // we do it

    // Pointers to be used : x and B.
    if (!kfringe) {
        mov(regKSubIter,
            ptr[stackPtr
                + offsetof(dlp::kernels::gemvM1Params, k_iter_sub_iter)]);
        test(regKSubIter, regKSubIter);
        jz(sub_loop_kc_main_loop_end, T_NEAR);
        L(sub_loop_kc_main_loop_start);

        computeKxNR(nfringe);

        // Update the pointers for next k iteration
        // A moved by k*2 bf16 elemnents
        lea(regXptr, ptr[regXptr + K_SUB_ITER * 2 * xElemBytes]);
        // B moved by 8 rows
        lea(regBptr, ptr[regBptr + regRsB * K_SUB_ITER]);

        sub(regKSubIter, 1);
        jnz(sub_loop_kc_main_loop_start, T_NEAR);

        L(sub_loop_kc_main_loop_end);

        mov(regKSubIter,
            ptr[stackPtr
                + offsetof(dlp::kernels::gemvM1Params, k_iter_sub_left)]);
        test(regKSubIter, regKSubIter);
        jz(sub_loop_kc_fringe_loop_end, T_NEAR);
        L(sub_loop_kc_fringe_loop_start);

        compute1xNR(false, nfringe);

        // Update the pointers for next k iteration
        // A moved by 2 bf16 elemnents
        lea(regXptr, ptr[regXptr + 2 * xElemBytes]);
        // B moved by 2 rows
        lea(regBptr, ptr[regBptr + regRsB]);

        sub(regKSubIter, 1);
        jnz(sub_loop_kc_fringe_loop_start, T_NEAR);

        L(sub_loop_kc_fringe_loop_end);

        if (KC & 1) {
            compute1xNR(true, nfringe);
        }

    } else {
        mov(regKSubIter,
            ptr[stackPtr
                + offsetof(dlp::kernels::gemvM1Params, k_left_sub_iter)]);
        test(regKSubIter, regKSubIter);
        jz(sub_loop_kf_main_loop_end, T_NEAR);
        L(sub_loop_kf_main_loop_start);

        computeKxNR(nfringe);

        // Update the pointers for next k iteration
        lea(regXptr, ptr[regXptr + K_SUB_ITER * 2 * xElemBytes]);
        lea(regBptr, ptr[regBptr + regRsB * K_SUB_ITER]);

        sub(regKSubIter, 1);
        jnz(sub_loop_kf_main_loop_start, T_NEAR);

        L(sub_loop_kf_main_loop_end);

        mov(regKSubIter,
            ptr[stackPtr
                + offsetof(dlp::kernels::gemvM1Params, k_left_sub_left)]);
        test(regKSubIter, regKSubIter);
        jz(sub_loop_kf_fringe_loop_end, T_NEAR);
        L(sub_loop_kf_fringe_loop_start);

        compute1xNR(false, nfringe);

        // Update the pointers for next k iteration
        lea(regXptr, ptr[regXptr + 2 * xElemBytes]);
        lea(regBptr, ptr[regBptr + regRsB]);

        sub(regKSubIter, 1);
        jnz(sub_loop_kf_fringe_loop_start, T_NEAR);

        L(sub_loop_kf_fringe_loop_end);

        // add kc0 & 0x1 compute
        mov(regKSubIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, is_k_odd)]);
        test(regKSubIter, regKSubIter);
        jz(label_k_is_odd_end, T_NEAR);
        L(label_k_is_odd_start);

        compute1xNR(true, nfringe);

        L(label_k_is_odd_end);
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::finalAccumulate()
{
    for (iter_t i = 0; i < NR / simdWidth; i += 1) {
        for (iter_t j = 1; j < K_SUB_ITER; j += 1) {
            vaddps(RegType(accumBaseIdx + K_SUB_ITER * i),
                   RegType(accumBaseIdx + K_SUB_ITER * i),
                   RegType(accumBaseIdx + K_SUB_ITER * i + j));
        }
        vmovaps(RegType(accumBaseIdx + i),
                RegType(accumBaseIdx + K_SUB_ITER * i));
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::scaleWithAlpha()
{
    if (alphaScalingType != dlp::kernel_frame::scalingType::one) {
        mov(regKSubIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, alpha)]);
        vbroadcastss(RegType(xBaseIdx), ptr[regKSubIter]);
        for (iter_t i = 0; i < NR / simdWidth; i += 1) {
            vmulps(RegType(accumBaseIdx + i), RegType(xBaseIdx),
                   RegType(accumBaseIdx + i));
        }
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::scaleYWithBeta(int n_size)
{
    inLocalLabel();
    // label_beta_scale is the F32-workspace entry for BF16-output kernels
    // below; use a distinct label for the NaN/nonzero fallthrough after
    // vucomiss so Xbyak does not see ERR_LABEL_IS_REDEFINED.
    Xbyak::Label label_beta_nonzero, label_beta_scale, label_beta_scale_end;

    bool isBetaZero = (betaScalingType == dlp::kernel_frame::scalingType::zero);
    bool isBetaOne  = (betaScalingType == dlp::kernel_frame::scalingType::one);

    int n_iter = n_size / simdWidth;
    int n_left = n_size % simdWidth;

    if (!isBetaZero) {
        // NOTE: The Decision Engine will pass betaScalingType as generic for
        // k > KC even when beta = 0. Hence, broadcasting beta and checking if
        // it is actually zero during run-time. This conforms to the standard of
        // avoiding accesses to C when beta = 0.
        // vucomiss sets ZF for unordered too; jp so NaN beta still scales Y.
        int betaRegIdx    = xBaseIdx;
        int scratchRegIdx = tmpBaseIdx;
        mov(regKIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, beta)]);
        vbroadcastss(RegType(betaRegIdx), ptr[regKIter]);
        vxorps(RegType(scratchRegIdx), RegType(scratchRegIdx),
               RegType(scratchRegIdx));
        vucomiss(Xbyak::Xmm(betaRegIdx), Xbyak::Xmm(scratchRegIdx));
        jp(label_beta_nonzero, T_NEAR);
        je(label_beta_scale_end, T_NEAR);
        L(label_beta_nonzero);

        // broadcast beta
        if (!isBetaOne) {
            mov(regKSubIter,
                ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, beta)]);
            vbroadcastss(RegType(xBaseIdx), ptr[regKSubIter]);
        }

        // Handle downscaling of Y and scale beta
        if (c_downscale < DLP_F32) {
            // Check for is_first_k
            utils::loadAttrField(
                *this, regTmp2, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, is_first_k));
            test(regTmp2, regTmp2);
            je(label_beta_scale, T_NEAR);

            // Get the downscale buffer pointer
            utils::loadAttrField(
                *this, regTmpYptr, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, buf_downscale));

            // NULL check
            cmp(regTmpYptr, 0);
            je(label_beta_scale, T_NEAR);

            utils::loadAttrField(
                *this, regTmp2, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, post_op_c_j));
            lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

            add(regTmpYptr, regTmp2);

            utils::loadAttrField(
                *this, regTmp2, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, rs_c_downscale));
            lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]); // BF16 stride

            utils::loadAttrField(
                *this, regKIter, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, post_op_c_i));

            imul(regKIter, regTmp2);
            add(regTmpYptr, regKIter);

            // Store complete SIMD-width chunks
            // Store complete SIMD-width chunks
            for (iter_t i = 0; i < n_iter; i += 1) {
                vmovdqu16(Xbyak::Ymm(tmpBaseIdx), ptr[regTmpYptr]);
                vpmovsxwd(Xbyak::Zmm(tmpBaseIdx), Xbyak::Ymm(tmpBaseIdx));
                vpslld(Xbyak::Zmm(tmpBaseIdx), Xbyak::Zmm(tmpBaseIdx), 16);
                vfmadd231ps(Xbyak::Zmm(accumBaseIdx + i), Xbyak::Zmm(xBaseIdx),
                            Xbyak::Zmm(tmpBaseIdx));
                lea(regTmpYptr, ptr[regTmpYptr + simdWidth * sizeof(bfloat16)]);
            }
            if (n_left) {
                // Use zero-masking (T_z) to zero unmasked elements
                vmovdqu16(Xbyak::Ymm(tmpBaseIdx) | mask_regs[0] | T_z,
                          ptr[regTmpYptr]);
                vpmovsxwd(Xbyak::Zmm(tmpBaseIdx), Xbyak::Ymm(tmpBaseIdx));
                vpslld(Xbyak::Zmm(tmpBaseIdx), Xbyak::Zmm(tmpBaseIdx), 16);
                vfmadd231ps(Xbyak::Zmm(accumBaseIdx + n_iter),
                            Xbyak::Zmm(xBaseIdx), Xbyak::Zmm(tmpBaseIdx));
            }

            jmp(label_beta_scale_end, T_NEAR);
            L(label_beta_scale);
        }

        mov(regTmpYptr, regYptr);

        if (!isBetaOne) {
            for (iter_t i = 0; i < n_iter; i++) {
                vfmadd231ps(RegType(accumBaseIdx + i), RegType(xBaseIdx),
                            ptr[regTmpYptr + i * simdWidth * sizeof(float)]);
            }
            if (n_left) {
                vfmadd231ps(
                    RegType(accumBaseIdx + n_iter) | mask_regs[0],
                    RegType(xBaseIdx),
                    ptr[regTmpYptr + n_iter * simdWidth * sizeof(float)]);
            }
        } else {
            for (iter_t i = 0; i < n_iter; i++) {
                vaddps(RegType(accumBaseIdx + i), RegType(accumBaseIdx + i),
                       ptr[regTmpYptr + i * simdWidth * sizeof(float)]);
            }
            if (n_left) {
                vaddps(RegType(accumBaseIdx + n_iter) | mask_regs[0],
                       RegType(accumBaseIdx + n_iter),
                       ptr[regTmpYptr + n_iter * simdWidth * sizeof(float)]);
            }
        }

        L(label_beta_scale_end);
        outLocalLabel();
    }

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::storeYValues(int n_size)
{

    inLocalLabel();
    Xbyak::Label label_store, label_store_end;

    if (storeHalfWidthResults) {
        // Terminal shape-changing GLU: on the last K-block the accumulators
        // hold the de-interleaved I results (packed low by the lane-wise
        // de-interleave) and are stored half-width; earlier K-blocks store the
        // full-width 2I partials so the next block can accumulate on top. The
        // same kernel runs for every K-block, so branch at runtime on
        // is_last_k.
        Xbyak::Label label_full_width;
        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, is_last_k));
        test(regTmp2, regTmp2);
        je(label_full_width, T_NEAR);
        RETURN_IF_ERROR(storeHalfWidthResult(n_size));
        jmp(label_store_end, T_NEAR);
        L(label_full_width);
    }

    if (c_downscale < DLP_F32) {
        // Check for is_last_k
        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, is_last_k));
        test(regTmp2, regTmp2);
        je(label_store, T_NEAR);

        utils::loadAttrField(
            *this, regTmpYptr, stackPtr,
            offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, buf_downscale));

        // NULL check
        cmp(regTmpYptr, 0);
        je(label_store, T_NEAR);

        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, post_op_c_j));
        lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

        add(regTmpYptr, regTmp2);

        utils::loadAttrField(
            *this, regTmp2, stackPtr,
            offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, rs_c_downscale));
        lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]); // BF16 stride

        utils::loadAttrField(
            *this, regKIter, stackPtr,
            offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
            offsetof(dlp_gemm_post_op_attr, post_op_c_i));

        imul(regKIter, regTmp2);
        add(regTmpYptr, regKIter);

        RETURN_IF_ERROR(
            emitM1Store(n_size, dlp::kernel_frame::DataType::bf16, false));

        jmp(label_store_end, T_NEAR);
        L(label_store);
    }

    mov(regTmpYptr, regYptr);

    RETURN_IF_ERROR(
        emitM1Store(n_size, dlp::kernel_frame::DataType::f32, false));

    L(label_store_end);
    outLocalLabel();

    return dlp::jit::jitGeneratorError::success;
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::storeHalfWidthResult(int n_size)
{
    // GLU compacts the 2I-wide accumulator to I results; the lane-wise
    // de-interleave leaves them in the low simdWidth/2 lanes of each register.
    // M1 is row-major (single row), so this writes each accumulator's low half
    // contiguously into the caller's compacted D buffer at the home column
    // post_op_c_j/2 (row post_op_c_i, m==1 so 0), output-typed (bf16 or f32).
    // Earlier K-blocks keep the 2I partials in C via the full-width store; on
    // the last block only D is written. Called only on is_last_k. n_size is
    // compile-time.
    const int n_left   = n_size % simdWidth;
    const int halfLeft = n_left / 2; // de-interleaved fringe result count
    const int eltBytes = (c_downscale < DLP_F32) ? (int)sizeof(bfloat16)
                                                 : (int)sizeof(float);

    // Half-width fringe mask: the de-interleave packs halfLeft results low.
    if (n_left) {
        mov(regTmp2.cvt32(), (1 << halfLeft) - 1);
        kmovw(mask_regs[1], regTmp2.cvt32());
    }

    // base = buf_d + (post_op_c_j/2)*elt + post_op_c_i*ld_d*elt.
    utils::loadAttrField(*this, regTmpYptr, stackPtr,
                         offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, buf_d));
    utils::loadAttrField(*this, regTmp2, stackPtr,
                         offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, post_op_c_j));
    shr(regTmp2, 1);
    lea(regTmp2, ptr[regTmp2 * eltBytes]);
    add(regTmpYptr, regTmp2);

    utils::loadAttrField(*this, regTmp2, stackPtr,
                         offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, ld_d));
    lea(regTmp2, ptr[regTmp2 * eltBytes]);
    utils::loadAttrField(*this, regKIter, stackPtr,
                         offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, post_op_c_i));
    imul(regKIter, regTmp2);
    add(regTmpYptr, regKIter);

    const auto destinationType = c_downscale < DLP_F32
                                     ? dlp::kernel_frame::DataType::bf16
                                     : dlp::kernel_frame::DataType::f32;
    return emitM1Store(n_size, destinationType, true);
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::emitM1Store(int                         nSize,
                                  dlp::kernel_frame::DataType destinationType,
                                  bool                        compact)
{
    if (compact && nSize == 1) {
        return dlp::jit::jitGeneratorError::success;
    }
    const int  nIter              = nSize / simdWidth;
    const int  nLeft              = nSize % simdWidth;
    const bool emptyCompactFringe = compact && nLeft == 1;
    const int  regCount       = nIter + (nLeft && !emptyCompactFringe ? 1 : 0);
    const int  lanesPerReg    = compact ? simdWidth / 2 : simdWidth;
    const int  lanesInLastReg = nLeft && !emptyCompactFringe
                                    ? (compact ? nLeft / 2 : nLeft)
                                    : lanesPerReg;
    auto       finalMask      = store::StoreMask::none();
    if (nLeft && !emptyCompactFringe) {
        finalMask =
            store::StoreMask::opmask(compact ? mask_regs[1] : mask_regs[0]);
    }

    const auto convert =
        destinationType == dlp::kernel_frame::DataType::bf16
            ? store::StoreSpec::nativeBf16(dlp::kernel_frame::DataType::f32)
            : store::StoreSpec::convert(dlp::kernel_frame::DataType::f32,
                                        dlp::kernel_frame::DataType::f32);
    const store::GemvM1StoreRequest request{
        store::RegSpan{
            accumBaseIdx,
            compact ? store::SourceRegWidth::ymm : store::SourceRegWidth::zmm,
            regCount == 0 ? 0 : (regCount - 1) * lanesPerReg + lanesInLastReg },
        { regTmpYptr, finalMask },
        convert,
        store::StoreTemps::none()
    };
    return store::emit<KType>(*this, request);
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitBF16GEMVM1<KType>::generateKernel(utils::gemvM1GeneratorParams& params)
{
    RETURN_IF_ERROR(checkValidBF16GemvM1NLeftParams(params));
    // Using Xbyak's utility for managing the stack frame
    Xbyak::util::StackFrame frame(this, 1,
                                  12 | Xbyak::util::UseRBPAsFramePointer, 8);
    initializeStackFrame(frame);

    // Preserve callee-saved xmm6-15 across the kernel call on Windows x64
    // (no-op on Linux/SysV). See utils::winAbiVectorGuard.
    utils::winAbiVectorGuard winAbiGuard(this);

    // Initializing the parameters
    initializeParameters(params);

    // Allocating valid ranges for register usage
    RETURN_IF_ERROR(allocateRegisters());

    inLocalLabel();

    // Create kernel ops handler once for the entire kernel
    std::unique_ptr<gen::kernelOpsHandler<KType>> kernelOpsHandlerPtr;
    if (!params.kernelOps.empty()) {
        kernelOpsHandlerPtr =
            std::make_unique<gen::kernelOpsHandler<KType>>(this);
    }

    mov(regYptr, ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, y)]);
    xor_(regIncN, regIncN); // regIncN is used to increment the
    // pointer for N dimension(zeroed before the nloop)

    if (params.nloop) {
        mov(regNIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, n_iter)]);
        test(regNIter, regNIter);
        jz(label_n_loop_end, T_NEAR);
        L(label_n_loop_start);

        // Y prefetch, before the k-loop
        // might change if Y is of type bf16
        if (betaScalingType != dlp::kernel_frame::scalingType::zero) {
            for (iter_t i = 0; i < NR / simdWidth; i++) {
                prefetcht0(ptr[regYptr + i * simdWidth * sizeof(float)]);
            }
        }

        // Zero out accumulator registers for this n iteration
        regInit(accumBaseIdx, accumReg);
        mov(qword[rsp + kIncKOffset],
            0); // K-pointer offset (zeroed before the kloop)

        // K-loop is not needed if alpha is zero
        if (params.alphaScalingType != dlp::kernel_frame::scalingType::zero) {
            // Vector x
            mov(regXptr,
                ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, x)]);

            lea(regTmp1, ptr[regRsB + regRsB * 2]); // 3*rsB

            if (params.kloop) {

                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_iter)]);
                test(regKIter, regKIter);
                jz(label_n_loop_k_loop_end, T_NEAR);

                L(label_n_loop_k_loop_start);
                mov(regBptr,
                    ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, b)]);

                // The base pointer to B is should be updated based on
                // whether the matrix is packed/reordered or not This logic
                // is ported from the static kernels, which requires us to
                // update it inside the k-loop.
                mov(regPsB, KC);
                lea(regPsB,
                    ptr[regPsB * sizeof(bfloat16)]); // kc is in terms of
                                                     // bfloat16 elements
                mov(regTmpYptr, ptr[stackPtr
                                    + offsetof(dlp::kernels::gemvM1Params,
                                               jc_cur_loop_rem)]);
                imul(regTmpYptr, regPsB);
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, n_sub_updated)]);
                imul(regTmp2,
                     qword[rsp + kIncKOffset]); //(kc loop iter)pc*n_sub_updated
                lea(regTmp2,
                    ptr[regTmp2 * sizeof(bfloat16)]); // multiply by 2 bytes

                lea(regBptr,
                    ptr[regBptr + regTmpYptr]); // b = b + kc*jc_cur_loop_rem
                lea(regBptr, ptr[regBptr + regTmp2]); // b = b +
                                                      // pc*n_sub_updated

                // Set the base pointer for the iteration
                mov(regTmp2, regIncN);
                imul(regTmp2, regPsB); // b = b + jr*kc

                add(regBptr, regTmp2);

                prefetcht0(ptr[regBptr + K_SUB_ITER * regRsB]);

                // This is a sub-loop over the k-dimension
                // This is intended to utlize more registers(it is not just
                // a code-unroll). The block size is KC(since it is the main
                // loop). The booleans indicate which runtime parameter we
                // have to use for iteration. The pointer to x is
                // automatically updated inside.
                loopKSubIter(false, false);

                // Decrement the k-loop iterator
                // Also, increment the pointer offset
                mov(regTmp2, KC);
                add(qword[rsp + kIncKOffset], regTmp2);
                sub(regKIter, 1);
                jnz(label_n_loop_k_loop_start, T_NEAR);
            }

            L(label_n_loop_k_loop_end);

            if (params.kfringe) {

                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_left)]);
                test(regKIter, regKIter);
                jz(label_n_loop_k_fringe_end, T_NEAR);

                L(label_n_loop_k_fringe_start);
                mov(regBptr,
                    ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, b)]);

                mov(regPsB,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_left)]);

                // kc needs to be a multiple of 2 so that it can be
                // used with dpbf16_ps instruction. Padding is added in
                // cases this condition is not satisfied, and therefore
                // the kc offsets used for packed/reordered buffers
                // needs to be updated.
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, is_k_odd)]);
                add(regPsB, regTmp2);     // k_left = k_left + is_k_odd
                lea(regPsB, ptr[regPsB]); // kc0_updated should be used
                lea(regPsB, ptr[regPsB * sizeof(bfloat16)]);
                mov(regTmpYptr, ptr[stackPtr
                                    + offsetof(dlp::kernels::gemvM1Params,
                                               jc_cur_loop_rem)]);
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, n_sub_updated)]);
                imul(regTmpYptr, regPsB);
                imul(regTmp2, qword[rsp + kIncKOffset]);
                lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

                lea(regBptr,
                    ptr[regBptr + regTmpYptr]); // b = b + kc*jc_cur_loop_rem
                lea(regBptr, ptr[regBptr + regTmp2]); // b = b +
                                                      // pc*n_sub_updated

                mov(regTmp2, regIncN);
                imul(regTmp2, regPsB);

                add(regBptr, regTmp2);

                prefetcht0(ptr[regBptr + K_SUB_ITER * regRsB]);

                // This is a sub-loop over the k-dimension
                // This is intended to utlize more registers(it is not just
                // a code-unroll) The block size is K_LEFT(since it is the
                // fringe loop) The boolean indicates which runtime
                // parameter we have to use for iteration. The pointers are
                // updated as part of the loopKSubIter function.
                loopKSubIter(true, false);
            }

            L(label_n_loop_k_fringe_end);

            // Final accumulattion of the result
            finalAccumulate();

            // Scale with alpha
            scaleWithAlpha();
        }

        // Scale the result by beta, and store it accordingly
        scaleYWithBeta(NR);

        if (kernelOpsHandlerPtr) {
            // Gate post-ops on is_last_k: WoQ (bf16s4/u4) frames reuse this
            // kernel chunked over K and would otherwise re-apply per chunk.
            Xbyak::Label label_skip_kernel_ops;
            utils::loadAttrField(
                *this, regTmp1, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, is_last_k));
            test(regTmp1, regTmp1);
            je(label_skip_kernel_ops, T_NEAR);

            using VecPoolType =
                utils::registerPool<typename Traits::RegType, Traits::numRegs>;
            using MaskPoolType =
                utils::registerPool<Xbyak::Opmask, Traits::numMaskRegs>;

            int numCRegs = NR / simdWidth;

            VecPoolType vecPool;
            vecPool.setAccumulators(accumBaseIdx, numCRegs);
            RETURN_IF_ERROR(vecPool.init(this, Traits::regBytes));

            MaskPoolType maskPool;
            maskPool.addPreserve(utils::MASK_START_IDX, 1);
            RETURN_IF_ERROR(maskPool.init(this, utils::maskSaveWidth<KType>(),
                                          Traits::reservedMaskBits));

            int maskOffset = offsetof(dlp::kernels::gemvM1Params, nmask_avx512);

            RETURN_IF_ERROR((kernelOpsHandlerPtr->generateKernelOps(
                params.kernelOps, stackPtr, dlp::jit::jitAlgoType::gemv_m1, 1,
                params.NR, false, 1, accumBaseIdx, numCRegs, vecPool, maskPool,
                maskOffset)));

            L(label_skip_kernel_ops);
        }

        RETURN_IF_ERROR(storeYValues(NR));

        // Update the pointers for next n iteration(NOTE : B pointer is set
        // inside the kloop, owing to the implementation in static kernels)
        mov(regTmp2, NR);
        add(regIncN, regTmp2);
        lea(regYptr, ptr[regYptr + regTmp2 * sizeof(float)]);

        // Update post_op_c_j for the next n-iteration (similar to GEMM pattern)
        // This ensures each iteration uses the correct offset for post-ops
        if (c_downscale < DLP_F32 || !params.kernelOps.empty()) {
            utils::addAttrField(
                *this, regTmp1, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, post_op_c_j), NR);
        }

        sub(regNIter, 1);
        jnz(label_n_loop_start, T_NEAR);
    }
    L(label_n_loop_end);

    if (params.nfringe_main) {

        N_LEFT = params.N_LEFT_16;

        mov(regNIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, n_left_16)]);
        test(regNIter, regNIter);
        jz(label_n_fringe_main_end, T_NEAR);
        L(label_n_fringe_main_start);

        // Zero out accumulator registers for this n iteration
        regInit(accumBaseIdx, accumReg);
        mov(qword[rsp + kIncKOffset], 0);

        // B matrix is packed by default for bf16, row stride varies based on
        // n_left
        mov(regRsB, RS_B_N_LEFT_16);
        lea(regRsB,
            ptr[regRsB * sizeof(bfloat16)]); // rsB = NR * sizeof(bfloat16)

        // K-loop is not needed if alpha is zero
        if (params.alphaScalingType != dlp::kernel_frame::scalingType::zero) {
            // Vector x
            mov(regXptr,
                ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, x)]);

            lea(regTmp1, ptr[regRsB + regRsB * 2]); // 3*rsB

            if (params.kloop) {

                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_iter)]);
                test(regKIter, regKIter);
                jz(label_n_fringe_main_k_loop_end, T_NEAR);

                L(label_n_fringe_main_k_loop_start);
                mov(regBptr,
                    ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, b)]);

                mov(regPsB, KC);
                lea(regPsB, ptr[regPsB * sizeof(bfloat16)]);
                mov(regTmpYptr, ptr[stackPtr
                                    + offsetof(dlp::kernels::gemvM1Params,
                                               jc_cur_loop_rem)]);
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, n_sub_updated)]);
                imul(regTmpYptr, regPsB);
                imul(regTmp2, qword[rsp + kIncKOffset]);
                lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

                lea(regBptr, ptr[regBptr + regTmpYptr]);
                lea(regBptr, ptr[regBptr + regTmp2]);

                mov(regTmp2, regIncN);
                imul(regTmp2, regPsB);

                add(regBptr, regTmp2);

                prefetcht0(ptr[regBptr + K_SUB_ITER * regRsB]);

                loopKSubIter(false, true);

                // Decrement the k-loop iterator
                // Also, increment the pointer offset
                mov(regTmp2, KC);
                add(qword[rsp + kIncKOffset], regTmp2);
                sub(regKIter, 1);
                jnz(label_n_fringe_main_k_loop_start, T_NEAR);
            }

            L(label_n_fringe_main_k_loop_end);

            if (params.kfringe) {

                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_left)]);
                test(regKIter, regKIter);
                jz(label_n_fringe_main_k_fringe_end, T_NEAR);

                L(label_n_fringe_main_k_fringe_start);
                mov(regBptr,
                    ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, b)]);

                mov(regPsB,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_left)]);

                // kc needs to be a multiple of 2 so that it can be
                // used with dpbf16_ps instruction. Padding is added in
                // cases this condition is not satisfied, and therefore
                // the kc offsets used for packed/reordered buffers
                // needs to be updated.
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, is_k_odd)]);
                add(regPsB, regTmp2);     // k_left = k_left + is_k_odd
                lea(regPsB, ptr[regPsB]); // kc0_updated should be used
                lea(regPsB, ptr[regPsB * sizeof(bfloat16)]);
                mov(regTmpYptr, ptr[stackPtr
                                    + offsetof(dlp::kernels::gemvM1Params,
                                               jc_cur_loop_rem)]);
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, n_sub_updated)]);
                imul(regTmpYptr, regPsB);
                imul(regTmp2, qword[rsp + kIncKOffset]);
                lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

                lea(regBptr, ptr[regBptr + regTmpYptr]);
                lea(regBptr, ptr[regBptr + regTmp2]);

                mov(regTmp2, regIncN);
                imul(regTmp2, regPsB);

                add(regBptr, regTmp2);

                prefetcht0(ptr[regBptr + K_SUB_ITER * regRsB]);

                loopKSubIter(true, true);
            }

            L(label_n_fringe_main_k_fringe_end);

            // Final accumulattion of the result
            finalAccumulate();

            // Scale with alpha
            scaleWithAlpha();
        }

        // Scale the result by beta, and store it accordingly
        scaleYWithBeta(N_LEFT);

        if (kernelOpsHandlerPtr) {
            // Gate post-ops on is_last_k: WoQ (bf16s4/u4) frames reuse this
            // kernel chunked over K and would otherwise re-apply per chunk.
            Xbyak::Label label_skip_kernel_ops;
            utils::loadAttrField(
                *this, regTmp1, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, is_last_k));
            test(regTmp1, regTmp1);
            je(label_skip_kernel_ops, T_NEAR);

            using VecPoolType =
                utils::registerPool<typename Traits::RegType, Traits::numRegs>;
            using MaskPoolType =
                utils::registerPool<Xbyak::Opmask, Traits::numMaskRegs>;

            int fringeRegs = (N_LEFT + simdWidth - 1) / simdWidth;

            VecPoolType vecPool;
            vecPool.setAccumulators(accumBaseIdx, fringeRegs);
            RETURN_IF_ERROR(vecPool.init(this, Traits::regBytes));

            MaskPoolType maskPool;
            maskPool.addPreserve(utils::MASK_START_IDX, 1);
            RETURN_IF_ERROR(maskPool.init(this, utils::maskSaveWidth<KType>(),
                                          Traits::reservedMaskBits));

            int maskOffset = offsetof(dlp::kernels::gemvM1Params, nmask_avx512);

            RETURN_IF_ERROR((kernelOpsHandlerPtr->generateKernelOps(
                params.kernelOps, stackPtr, dlp::jit::jitAlgoType::gemv_m1, 1,
                N_LEFT, true, 1, accumBaseIdx, fringeRegs, vecPool, maskPool,
                maskOffset)));

            L(label_skip_kernel_ops);
        }

        RETURN_IF_ERROR(storeYValues(N_LEFT));

        mov(regTmp2, N_LEFT);
        add(regIncN, regTmp2);
        lea(regYptr, ptr[regYptr + regTmp2 * sizeof(float)]);

        // Update post_op_c_j for the next n-iteration (similar to GEMM pattern)
        // This ensures each iteration uses the correct offset for post-ops
        if (c_downscale < DLP_F32 || !params.kernelOps.empty()) {
            utils::addAttrField(
                *this, regTmp1, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, post_op_c_j), N_LEFT);
        }
    }

    L(label_n_fringe_main_end);

    if (params.nfringe_left) {
        loadMasks();
        N_LEFT = params.N_LEFT_LT16;

        mov(regNIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, n_left_lt16)]);
        test(regNIter, regNIter);
        jz(label_n_fringe_left_end, T_NEAR);
        L(label_n_fringe_left_start);

        // Zero out accumulator registers for this n iteration
        regInit(accumBaseIdx, accumReg);
        mov(qword[rsp + kIncKOffset], 0);

        // B matrix is packed by default for bf16,
        //  packing is done in a way, that row stride varies based on n_left
        mov(regRsB, RS_B_N_LEFT_LT16); // rsB is calculated based on n_left
        lea(regRsB,
            ptr[regRsB * sizeof(bfloat16)]); // rsB = NR * sizeof(bfloat16)

        // K-loop is not needed if alpha is zero
        if (params.alphaScalingType != dlp::kernel_frame::scalingType::zero) {
            // Vector x
            mov(regXptr,
                ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, x)]);

            lea(regTmp1, ptr[regRsB + regRsB * 2]); // 3*rsB

            if (params.kloop) {

                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_iter)]);
                test(regKIter, regKIter);
                jz(label_n_fringe_left_k_loop_end, T_NEAR);

                L(label_n_fringe_left_k_loop_start);
                mov(regBptr,
                    ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, b)]);

                mov(regPsB, KC);
                lea(regPsB, ptr[regPsB * sizeof(bfloat16)]);
                mov(regTmpYptr, ptr[stackPtr
                                    + offsetof(dlp::kernels::gemvM1Params,
                                               jc_cur_loop_rem)]);
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, n_sub_updated)]);
                imul(regTmpYptr, regPsB);
                imul(regTmp2, qword[rsp + kIncKOffset]);
                lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

                lea(regBptr, ptr[regBptr + regTmpYptr]);
                lea(regBptr, ptr[regBptr + regTmp2]);

                mov(regTmp2, regIncN);
                imul(regTmp2, regPsB);

                add(regBptr, regTmp2);

                prefetcht0(ptr[regBptr + K_SUB_ITER * regRsB]);

                loopKSubIter(false, true);

                // Decrement the k-loop iterator
                // Also, increment the pointer offset
                mov(regTmp2, KC);
                add(qword[rsp + kIncKOffset], regTmp2);
                sub(regKIter, 1);
                jnz(label_n_fringe_left_k_loop_start, T_NEAR);
            }

            L(label_n_fringe_left_k_loop_end);

            if (params.kfringe) {

                mov(regKIter,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_left)]);
                test(regKIter, regKIter);
                jz(label_n_fringe_left_k_fringe_end, T_NEAR);

                L(label_n_fringe_left_k_fringe_start);

                // Loading B ptr address
                mov(regBptr,
                    ptr[stackPtr + offsetof(dlp::kernels::gemvM1Params, b)]);

                // updating B pointer based on packing params
                mov(regPsB,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, k_left)]);

                // kc needs to be a multiple of 2 so that it can be
                // used with dpbf16_ps instruction. Padding is added in
                // cases this condition is not satisfied, and therefore
                // the kc offsets used for packed/reordered buffers
                // needs to be updated.
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, is_k_odd)]);

                add(regPsB, regTmp2); // k_left = k_left + is_k_odd
                lea(regPsB, ptr[regPsB]);
                lea(regPsB, ptr[regPsB * sizeof(bfloat16)]);
                mov(regTmpYptr, ptr[stackPtr
                                    + offsetof(dlp::kernels::gemvM1Params,
                                               jc_cur_loop_rem)]);
                mov(regTmp2,
                    ptr[stackPtr
                        + offsetof(dlp::kernels::gemvM1Params, n_sub_updated)]);
                imul(regTmpYptr, regPsB);
                imul(regTmp2, qword[rsp + kIncKOffset]);
                lea(regTmp2, ptr[regTmp2 * sizeof(bfloat16)]);

                lea(regBptr, ptr[regBptr + regTmpYptr]);
                lea(regBptr, ptr[regBptr + regTmp2]);

                mov(regTmp2, regIncN);
                imul(regTmp2, regPsB);

                add(regBptr, regTmp2);

                prefetcht0(ptr[regBptr + K_SUB_ITER * regRsB]);

                loopKSubIter(true, true);
            }

            L(label_n_fringe_left_k_fringe_end);

            // Final accumulattion of the result
            finalAccumulate();

            // Scale with alpha
            scaleWithAlpha();
        }

        // Scale the result by beta, and store it accordingly
        scaleYWithBeta(N_LEFT);

        if (kernelOpsHandlerPtr) {
            // Gate post-ops on is_last_k: WoQ (bf16s4/u4) frames reuse this
            // kernel chunked over K and would otherwise re-apply per chunk.
            Xbyak::Label label_skip_kernel_ops;
            utils::loadAttrField(
                *this, regTmp1, stackPtr,
                offsetof(dlp::kernels::gemvM1Params, kernelOpsAttr),
                offsetof(dlp_gemm_post_op_attr, is_last_k));
            test(regTmp1, regTmp1);
            je(label_skip_kernel_ops, T_NEAR);

            using VecPoolType =
                utils::registerPool<typename Traits::RegType, Traits::numRegs>;
            using MaskPoolType =
                utils::registerPool<Xbyak::Opmask, Traits::numMaskRegs>;

            int fringeRegs = (N_LEFT + simdWidth - 1) / simdWidth;

            VecPoolType vecPool;
            vecPool.setAccumulators(accumBaseIdx, fringeRegs);
            RETURN_IF_ERROR(vecPool.init(this, Traits::regBytes));

            MaskPoolType maskPool;
            maskPool.addPreserve(utils::MASK_START_IDX, 1);
            RETURN_IF_ERROR(maskPool.init(this, utils::maskSaveWidth<KType>(),
                                          Traits::reservedMaskBits));

            int maskOffset = offsetof(dlp::kernels::gemvM1Params, nmask_avx512);

            RETURN_IF_ERROR((kernelOpsHandlerPtr->generateKernelOps(
                params.kernelOps, stackPtr, dlp::jit::jitAlgoType::gemv_m1, 1,
                N_LEFT, true, 1, accumBaseIdx, fringeRegs, vecPool, maskPool,
                maskOffset)));

            L(label_skip_kernel_ops);
        }

        RETURN_IF_ERROR(storeYValues(N_LEFT));
    }

    L(label_n_fringe_left_end);
    outLocalLabel();

    return dlp::jit::jitGeneratorError::success;
}

// Explicit template instantiations
template class jitBF16GEMVN1<utils::kernelInstrType::avx512_zmm_32_reg>;
template class jitBF16GEMVM1<utils::kernelInstrType::avx512_zmm_32_reg>;

} // namespace amdzen::codegen
