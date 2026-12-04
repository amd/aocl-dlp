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
#include <cstring>
#include <functional>
#include <memory>

#include "aocl_dlp_config.h"

#include "bf16s4_gemm_generator.hh"
#include "jit_register/jit_register.hh"
#include "store/store_emit.hh"

namespace amdzen::GEMMcodeGenerator {

using namespace Xbyak;

#define PRE_ATTR_FLD(field) offsetof(dlp_gemm_pre_op_attr, field)

// Buffer is AutoGrow so the RIP-relative widen/scale pool can be appended
// after the kernel body (and StackFrame epilogue) without a size guess.
template<utils::kernelInstrType KType>
jitGEMMBF16S4<KType>::jitGEMMBF16S4(size_t maxSize)
    : Xbyak::CodeGenerator(maxSize, Xbyak::AutoGrow)
{
}

// C at the top of the ZMM file; B then conversion scratch below. A broadcasts
// reuse the conversion scratch after loadBValuesBF16().
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::allocateReg()
{
    // Keep C pinned at the top of the register file. The low registers hold
    // the final BF16 B vectors followed by four registers shared by the s4
    // widening/conversion sequence. Once conversion is complete, A broadcasts
    // reuse that four-register workspace.
    //
    // Layout (6x64 AVX-512 example):
    //   zmm0-3   B (BF16, live across the A broadcasts)
    //   zmm4-7   conversion scratch, then A broadcasts
    //   zmm8-31  C (F32 accumulators, MR * bReg)
    bFullReg = (2 * NR) / nBF16ElemsPerReg;
    bMaskReg = (useMask ? 1 : 0);
    bReg     = bFullReg + bMaskReg;
    cReg     = MR * bReg;
    cRegIdx  = numRegs - cReg;
    bRegIdx  = 0;

    constexpr int conversionRegs = 4;
    if ((bReg < 1) || ((bReg + conversionRegs) > cRegIdx)) {
        return dlp::jit::jitGeneratorError::badKernelInfo;
    }

    widenCtlRegIdx  = bRegIdx + bReg;
    widenS8RegIdx   = widenCtlRegIdx + 1;
    widenTmp0RegIdx = widenCtlRegIdx + 2;
    widenTmp1RegIdx = widenCtlRegIdx + 3;

    aRegIdx = widenCtlRegIdx;
    aReg    = cRegIdx - aRegIdx;
    if ((aReg < 1) || ((c_downscale < DLP_F32) && (aReg < 2))) {
        return dlp::jit::jitGeneratorError::badKernelInfo;
    }
    return dlp::jit::jitGeneratorError::success;
}

// Load gemmParams pointers/strides. When addIrLoop is set this is the
// full-MR variant: keep A/C bases and mIter so the M loop can advance them.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::initializeParameters(bool addIrLoop)
{
    if (addIrLoop) {
        mov(regAPtr, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, a)]);
        mov(regMiter,
            ptr[stackPtr + offsetof(dlp::kernels::gemmParams, mIter)]);
    } else {
        mov(regTmpAptr, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, a)]);
    }
    // post_op_c_i is reloaded from memory at each use site rather than
    // being held in a dedicated register, since UseRBPAsFramePointer
    // limits us to 12 temp registers.
    //
    // BF16→F32 shift (0x10) is broadcast from eax at the beta use site — do
    // not spill it to [rsp+0]; on Windows that overlaps winAbiVectorGuard's
    // xmm6 save (see bf16_gemm_generator.cc).

    mov(regCPtr, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, c)]);
    mov(regRsA, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, rsA)]);
    mov(regCsA, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, csA)]);
    mov(regRsB, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, rsB)]);
    mov(regRsC, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, rsC)]);

    // A/C strides are in elements. executeWidenInKernel supplies rsB directly
    // in bytes for the compact-s4 row (two K values per nibble-packed row).
    lea(regRsA, ptr[regRsA * sizeof(int16_t)]); // BF16 stride
    lea(regCsA, ptr[regCsA * sizeof(int16_t)]); // BF16 stride
    lea(regRsC, ptr[regRsC * sizeof(float)]);   // F32 stride

    mov(regTmpCptr, regCPtr);

    if (useMask) {
        loadMask();
    }
}

// RIP-relative accessors into the pool emitted by embedWidenConstantPool().
template<utils::kernelInstrType KType>
Xbyak::Address
jitGEMMBF16S4<KType>::widenPoolQword(int off)
{
    return Xbyak::util::qword[Xbyak::util::rip + widenConstPool + off];
}

template<utils::kernelInstrType KType>
Xbyak::Address
jitGEMMBF16S4<KType>::widenPoolVector(int off)
{
    return Xbyak::util::zword[Xbyak::util::rip + widenConstPool + off];
}

template<utils::kernelInstrType KType>
int
jitGEMMBF16S4<KType>::bScaleElemBytes() const
{
    return (bScaleType == dlp::kernel_frame::DataType::bf16) ? 2 : 4;
}

// Point regBsclPtr at the first scale used by this tile.
// Scalar: the pointer is already the scale. PerN: offset by column
// (pre_op_b_j). PerGroup: nLeft is the starting group index (overlay from
// executeWidenInKernel), so address = scale_factor + (nLeft * pre_op_ld +
// pre_op_b_j) * elem_bytes.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::initializeScalePointer()
{
    // regBsclPtr holds the pre attr pointer while pre_op_ld / pre_op_b_j are
    // read through it, then is overwritten with scale_factor.
    utils::loadAttrPtr(*this, regBsclPtr, stackPtr,
                       offsetof(dlp::kernels::gemmParams, preKernelOpsAttr));

    if (bScaleOuterDim == dlp::kernel_frame::ParamDim::PerN) {
        mov(regTmp1, ptr[regBsclPtr + PRE_ATTR_FLD(pre_op_b_j)]);
        mov(regBsclPtr, ptr[regBsclPtr + PRE_ATTR_FLD(scale_factor)]);
        lea(regBsclPtr, ptr[regBsclPtr + regTmp1 * bScaleElemBytes()]);
    } else if (bScaleOuterDim == dlp::kernel_frame::ParamDim::PerGroup) {
        mov(regTmp1, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, nLeft)]);
        imul(regTmp1, ptr[regBsclPtr + PRE_ATTR_FLD(pre_op_ld)]);
        add(regTmp1, ptr[regBsclPtr + PRE_ATTR_FLD(pre_op_b_j)]);
        mov(regBsclPtr, ptr[regBsclPtr + PRE_ATTR_FLD(scale_factor)]);
        lea(regBsclPtr, ptr[regBsclPtr + regTmp1 * bScaleElemBytes()]);
    } else {
        mov(regBsclPtr, ptr[regBsclPtr + PRE_ATTR_FLD(scale_factor)]);
    }
}

// Materialize NR scales into the local stack bank as 8 F32 vectors (for 64
// columns: two duplicated-scale vectors per 16-channel B register). Conversion
// then vmulps from memory so the 8 scale ZMMs do not stay live next to C/B.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::loadScaleBank()
{
    const Xbyak::Zmm src(widenTmp0RegIdx);
    const Xbyak::Zmm perm(widenTmp1RegIdx);

    // One scalar scale: broadcast, convert bf16->f32 if needed, replicate.
    if (bScaleOuterDim == dlp::kernel_frame::ParamDim::Scalar) {
        if (bScaleType == dlp::kernel_frame::DataType::f32) {
            vbroadcastss(src, ptr[regBsclPtr]);
        } else {
            vpbroadcastw(src, ptr[regBsclPtr]);
            vpmovsxwd(src, Xbyak::Ymm(widenTmp0RegIdx));
            vpslld(src, src, 16);
        }

        for (int i = 0; i < 2 * bReg; ++i) {
            vmovups(ptr[rsp + kScaleBankOff + i * RegBytes], src);
        }
        return;
    }

    // One 16-channel vector becomes two vectors with each scale duplicated:
    // [s0,s0,...,s7,s7] and [s8,s8,...,s15,s15]. This is the layout consumed
    // by the two 16-byte s8 lanes packed into one BF16 B register.
    for (int j = 0; j < bReg; ++j) {
        const int sourceDisp = j * nF32ElemsPerReg * bScaleElemBytes();
        if (bScaleType == dlp::kernel_frame::DataType::f32) {
            if (useMask) {
                vmovups(src | mask_regs[0] | T_z, ptr[regBsclPtr + sourceDisp]);
            } else {
                vmovups(src, ptr[regBsclPtr + sourceDisp]);
            }
        } else {
            if (useMask) {
                vmovdqu16(Xbyak::Ymm(widenTmp0RegIdx) | mask_regs[0] | T_z,
                          ptr[regBsclPtr + sourceDisp]);
            } else {
                vmovdqu16(Xbyak::Ymm(widenTmp0RegIdx),
                          ptr[regBsclPtr + sourceDisp]);
            }
            vpmovsxwd(src, Xbyak::Ymm(widenTmp0RegIdx));
            vpslld(src, src, 16);
        }

        vmovdqu32(perm, widenPoolVector(kScalePermLoOff));
        vpermps(perm, perm, src);
        vmovups(ptr[rsp + kScaleBankOff + (2 * j) * RegBytes], perm);

        vmovdqu32(perm, widenPoolVector(kScalePermHiOff));
        vpermps(perm, perm, src);
        vmovups(ptr[rsp + kScaleBankOff + (2 * j + 1) * RegBytes], perm);
    }
}

// Per-group scales are stored with leading dimension pre_op_ld. Advance one
// group after each group iteration. Scalar and PerN scales do not move with K.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::advanceScalePointer()
{
    if (bScaleOuterDim == dlp::kernel_frame::ParamDim::PerGroup) {
        utils::loadAttrField(
            *this, regTmp1, stackPtr,
            offsetof(dlp::kernels::gemmParams, preKernelOpsAttr),
            offsetof(dlp_gemm_pre_op_attr, pre_op_ld));
        lea(regBsclPtr, ptr[regBsclPtr + regTmp1 * bScaleElemBytes()]);
    }
}

// Unpack two K-rows of compact s4 into bytes in widenS8RegIdx.
// vpmultishiftqb places each nibble in bits 0..3 of a byte (bits 4..7 hold
// the next nibble). The F32 LUT path leaves raw nibbles for vpermps (which
// indexes with bits [3:0]); no GFNI sign-extend.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::widenS4Pair(const Xbyak::Reg64& base,
                                  int                 disp,
                                  bool                fullWidth)
{
    if (fullWidth) {
        // 32 packed bytes -> 64 byte values (one nibble each in bits 0..3).
        const Xbyak::Zmm dst(widenS8RegIdx);
        vpmovzxdq(dst, Xbyak::util::yword[base + disp]);
        vpmultishiftqb(dst, Xbyak::Zmm(widenCtlRegIdx), dst);
    } else {
        // The final odd B vector needs only 16 packed bytes -> 32 values.
        // Use YMM width so the fringe path does not over-read B.
        // YMM EVEX forms need AVX512-VL, a jitAmdZenBF16Woq registration
        // requirement.
        const Xbyak::Ymm dstY(widenS8RegIdx);
        vpmovzxdq(dstY, Xbyak::util::xword[base + disp]);
        vpmultishiftqb(dstY, Xbyak::Ymm(widenCtlRegIdx), dstY);
    }
}

// Copy the RIP-pool s4→F32 LUT onto the stack once per tile so the K-loop
// can reload it into the freed ctl ZMM without touching the constant pool.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::spillF32NibbleTableToStack()
{
    vmovups(Xbyak::Zmm(widenTmp0RegIdx), widenPoolVector(kF32TableOff));
    vmovups(ptr[rsp + kF32TableStackOff], Xbyak::Zmm(widenTmp0RegIdx));
}

// F32-table path: two consecutive 16-byte nibble lanes → BF16 ZMM.
// Zero-extend bytes to dword indices, vpermps through the table held in
// widenCtlRegIdx (bits [3:0] select; junk in bits 4..7 is ignored), scale,
// then vcvtne2ps2bf16. lo/hi are K0/K1 for the same 16 columns; the convert
// interleaves them so each dword is (k0, k1) for one column.
// Caller must load the stack-spilled LUT into widenCtlRegIdx first.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::convertNibbleLanesToBF16(int dstIdx,
                                               int firstLane,
                                               int scaleBankIdx)
{
    const Xbyak::Zmm nib(widenS8RegIdx);
    const Xbyak::Zmm lo(widenTmp0RegIdx);
    const Xbyak::Zmm hi(widenTmp1RegIdx);
    const Xbyak::Zmm table(widenCtlRegIdx);

    if (firstLane == 0) {
        vpmovzxbd(lo, Xbyak::Xmm(widenS8RegIdx));
    } else {
        vextracti32x4(Xbyak::Xmm(widenTmp0RegIdx), nib, firstLane);
        vpmovzxbd(lo, Xbyak::Xmm(widenTmp0RegIdx));
    }
    vextracti32x4(Xbyak::Xmm(widenTmp1RegIdx), nib, firstLane + 1);
    vpmovzxbd(hi, Xbyak::Xmm(widenTmp1RegIdx));

    vpermps(lo, lo, table);
    vpermps(hi, hi, table);

    vmulps(lo, lo, ptr[rsp + kScaleBankOff + scaleBankIdx * RegBytes]);
    vmulps(hi, hi, ptr[rsp + kScaleBankOff + (scaleBankIdx + 1) * RegBytes]);

    // Match _mm512_cvtne2ps_pbh(hi, lo): interleave so low 16 BF16s are
    // columns 0-7 (k0,k1 pairs) and high 16 are columns 8-15.
    vcvtne2ps2bf16(Xbyak::Zmm(dstIdx), hi, lo);
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::loadBValuesBF16()
{
    // One 32-byte compact-s4 load yields two BF16 B vectors. Convert pairs in
    // sequence; completed B vectors remain live while the four scratch
    // registers are reused by the next pair.
    //
    // ctl is rematerialized before each widenS4Pair, then overwritten with
    // the stack LUT for register vpermps.
    for (int j = 0; j < bReg; j += 2) {
        vpbroadcastq(Xbyak::Zmm(widenCtlRegIdx), widenPoolQword(kWidenCtlOff));
        const bool hasSecond = (j + 1) < bReg;
        widenS4Pair(regBptr, j * 16, hasSecond);
        // ctl free after multishift — reload LUT for register vpermps.
        vmovups(Xbyak::Zmm(widenCtlRegIdx), ptr[rsp + kF32TableStackOff]);
        convertNibbleLanesToBF16(bRegIdx + j, 0, 2 * j);
        if (hasSecond) {
            convertNibbleLanesToBF16(bRegIdx + j + 1, 2, 2 * (j + 1));
        }
    }

    return dlp::jit::jitGeneratorError::success;
}

// Embed after the kernel ret so RIP-relative loads stay in range. Layout:
//   +0   qword  vpmultishiftqb control
//   +64  16×f32 s4 LUT (nibble 0..15 → 0..7, -8..-1)
//   +128/+192 scale-dup perms
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::embedWidenConstantPool()
{
    if (const size_t remain = getSize() % 64; remain != 0) {
        nop(64 - remain);
    }

    L(widenConstPool);
    dq(kNibbleMultishiftCtl);
    // +8..+63 unused; F32 LUT at +64.
    nop(kF32TableOff - 8);
    for (int i = 0; i < 16; ++i) {
        const int   value = (i < 8) ? i : (i - 16);
        const float f     = static_cast<float>(value);
        uint32_t    bits  = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        dd(bits);
    }
    for (int i = 0; i < 8; ++i) {
        dd(static_cast<uint32_t>(i));
        dd(static_cast<uint32_t>(i));
    }
    for (int i = 8; i < 16; ++i) {
        dd(static_cast<uint32_t>(i));
        dd(static_cast<uint32_t>(i));
    }
}

// For each of MR rows: broadcast one A K-pair (or a single BF16 on the K
// remainder) and vdpbf16ps against every live B register.
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::BroadcastABF16withB(bool isRemainder)
{
    for (iter_t i = 0; i < MR; i++) {
        if (isRemainder) {
            vpbroadcastw(RegType(aRegIdx), ptr[regTmpAptr]);
        } else {
            vpbroadcastd(RegType(aRegIdx), ptr[regTmpAptr]);
        }
        add(regTmpAptr, regRsA);
        for (iter_t j = 0; j < bReg; j++) {
            vdpbf16ps(RegType(cRegIdx + i * bReg + j), RegType(bRegIdx + j),
                      RegType(aRegIdx));
        }
    }
    return dlp::jit::jitGeneratorError::success;
}

// One unrolled K-step: widen a compact-s4 row-pair into BF16 B, then
// broadcast A and accumulate. isRemainder uses a 1-element A broadcast.
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::kLoopCompute(bool isRemainder, int kUnroll)
{
    dlp::jit::jitGeneratorError err = dlp::jit::jitGeneratorError::error;

    for (iter_t i = 0; i < kUnroll; i++) {
        mov(regTmp1, regTmpAptr);

        RETURN_IF_ERROR(loadBValuesBF16());
        add(regBptr, regRsB);

        RETURN_IF_ERROR(BroadcastABF16withB(isRemainder));

        lea(regTmpAptr, ptr[regTmp1 + regCsA]);
    }

    return dlp::jit::jitGeneratorError::success;
}

// Bind StackFrame slots. t[11] is the last GPR; C-scale post_op_c_i is
// reloaded from memory rather than occupying another register.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::initializeStackFrame(Xbyak::util::StackFrame& stackFrame)
{
    // StackFrame gives us 1 param register (p[0]) and 12 temp registers
    // (t[0]–t[11]).  With UseRBPAsFramePointer, rbp is reserved so 12
    // is the maximum.
    //
    // post_op_c_i is not held in a dedicated register; it is reloaded
    // from memory (gemmParams::kernelOpsAttr.post_op_c_i) at each use
    // site and written back after updates.
    stackPtr = stackFrame.p[0];

    regTmpAptr = stackFrame.t[0];
    regBptr    = stackFrame.t[1];
    regTmpCptr = stackFrame.t[2];
    regRsA     = stackFrame.t[3];
    regCsA     = stackFrame.t[4];
    regRsB     = stackFrame.t[5];
    regRsC     = stackFrame.t[6];
    regKIter   = stackFrame.t[7];
    regMiter   = stackFrame.t[8];
    regCPtr    = stackFrame.t[9];
    regAPtr    = stackFrame.t[10];
    regTmp1    = stackFrame.t[11];

    // regTmpCptr is unused while the K/group loop is active. Alias it to the
    // running B-scale pointer and rematerialize C temporaries after the loop.
    regBsclPtr = regTmpCptr;
}

// Zero the F32 C tile. B/A registers are scratch and are not initialized.
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::regInit()
{
    vxorps(RegType(cRegIdx), RegType(cRegIdx), RegType(cRegIdx));
    for (iter_t i = 1; i < cReg; i++) {
        vmovaps(RegType(cRegIdx + i), RegType(cRegIdx));
    }
}

// Advance C by MR * rsC using a binary decomposition of MR (lea scale 1/2/4/8).
template<utils::kernelInstrType KType>
void
jitGEMMBF16S4<KType>::moveCPtr()
{
    int m_val       = MR;
    int power2scale = 1;
    while (m_val > 0) {
        if (m_val & 1) {
            // lea() only supports scale factors of 1, 2, 4, and 8.
            // For larger powers of 2, shift a temporary register and add it.
            if (power2scale <= 8) {
                lea(regCPtr, ptr[regCPtr + power2scale * regRsC]);
            } else {
                mov(regTmp1, regRsC);
                int shift_amount = 0;
                int temp_scale   = power2scale;
                while (temp_scale > 1) {
                    shift_amount++;
                    temp_scale >>= 1;
                }
                shl(regTmp1, shift_amount);
                add(regCPtr, regTmp1);
            }
        }
        m_val >>= 1;
        power2scale <<= 1;
    }
}

// C *= alpha. The broadcast uses an A-scratch ZMM (conversion workspace is
// free after the K loop).
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::scaleAlpha()
{
    int alphaRegIdx = aRegIdx;
    mov(regTmp1, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, alpha)]);
    vbroadcastss(RegType(alphaRegIdx), ptr[regTmp1]);
    for (iter_t i = 0; i < cReg; i++) {
        vmulps(RegType(cRegIdx + i), RegType(cRegIdx + i),
               RegType(alphaRegIdx));
    }
    return dlp::jit::jitGeneratorError::success;
}

// C += beta * C_mem, skipping the load when beta is 0 at runtime. Downscaled
// (bf16) C is expanded to F32 before the FMA.
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::scaleBeta()
{
    int betaRegIdx = aRegIdx;
    mov(regTmp1, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, beta)]);
    vbroadcastss(RegType(betaRegIdx), ptr[regTmp1]);

    // NOTE: The Decision Engine will pass betaScalingType as generic for
    // k > KC even when beta = 0. Hence, broadcasting beta and checking if
    // it is actually zero during run-time. This conforms to the standard of
    // avoiding accesses to C when beta = 0.
    // vucomiss sets ZF for unordered as well as equality, so a bare je would
    // treat NaN beta as zero and drop beta*C (finite alpha*A*B). jp filters
    // unordered; only ordered equality to zero skips the load — matching the
    // classic intrinsic beta != 0 test.
    int scratchRegIdx = aRegIdx + 1;
    vxorps(RegType(scratchRegIdx), RegType(scratchRegIdx),
           RegType(scratchRegIdx));
    vucomiss(Xbyak::Xmm(betaRegIdx), Xbyak::Xmm(scratchRegIdx));
    jp("BETAOP_SCALE", T_NEAR);
    je("BETAOP_END", T_NEAR);
    L("BETAOP_SCALE");

    // Restore the working C pointer after the beta==0 early-out setup.
    mov(regTmpCptr, regCPtr);
    if (c_downscale < DLP_F32) {
        // On is_first_k with a downscale buffer, beta-scale the packed bf16
        // panel instead of the F32 C workspace.
        utils::loadAttrField(*this, regTmp1, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, is_first_k));
        test(regTmp1, regTmp1);
        je("BETAOP", T_NEAR);

        utils::loadAttrField(*this, regTmpCptr, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, buf_downscale));

        // NULL check
        cmp(regTmpCptr, 0);
        je("BETAOP", T_NEAR);

        utils::loadAttrField(*this, regTmp1, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, post_op_c_j));
        lea(regTmp1, ptr[regTmp1 * sizeof(int16_t)]);

        add(regTmpCptr, regTmp1);

        utils::loadAttrField(*this, regTmp1, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, rs_c_downscale));
        lea(regTmp1, ptr[regTmp1 * sizeof(int16_t)]); // BF16 stride

        utils::loadAttrField(*this, regKIter, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, post_op_c_i));
        imul(regKIter, regTmp1);
        add(regTmpCptr, regKIter);

        // BF16→F32 via sign-extend + left-shift by 16. Broadcast from eax
        // (not a StackFrame temp) so this never depends on winAbi rsp layout.
        mov(eax, 0x10);
        vpbroadcastd(Xbyak::Zmm(aRegIdx + 1), eax);

        for (iter_t i = 0; i < MR; i++) {
            for (iter_t j = 0; j < bFullReg; j++) {
                vmovdqu16(Xbyak::Ymm(bRegIdx + j), ptr[regTmpCptr + j * 32]);
                vpmovsxwd(Xbyak::Zmm(bRegIdx + j), Xbyak::Ymm(bRegIdx + j));
                vpsllvd(Xbyak::Zmm(bRegIdx + j), Xbyak::Zmm(bRegIdx + j),
                        Xbyak::Zmm(aRegIdx + 1));
                // vcvtdq2ps(Xbyak::Zmm(bRegIdx + j), Xbyak::Zmm(bRegIdx + j));
                vfmadd231ps(Xbyak::Zmm(cRegIdx + i * bReg + j),
                            Xbyak::Zmm(betaRegIdx), Xbyak::Zmm(bRegIdx + j));
            }
            if (bMaskReg > 0) {
                // Use zero-masking (T_z) to zero unmasked elements
                vmovdqu16(Xbyak::Ymm(bRegIdx + bFullReg) | mask_regs[0] | T_z,
                          ptr[regTmpCptr + bFullReg * halfRegBytes]);
                vpmovsxwd(Xbyak::Zmm(bRegIdx + bFullReg),
                          Xbyak::Ymm(bRegIdx + bFullReg));
                vpsllvd(Xbyak::Zmm(bRegIdx + bFullReg),
                        Xbyak::Zmm(bRegIdx + bFullReg),
                        Xbyak::Zmm(aRegIdx + 1));
                vfmadd231ps(Xbyak::Zmm(cRegIdx + i * bReg + bFullReg),
                            Xbyak::Zmm(betaRegIdx),
                            Xbyak::Zmm(bRegIdx + bFullReg));
            }
            add(regTmpCptr, regTmp1);
        }

        jmp("BETAOP_END", T_NEAR);
        L("BETAOP");
        mov(regTmpCptr, regCPtr);
    }
    // F32 C panel: load, FMA with beta, no conversion.
    for (iter_t i = 0; i < MR; i++) {
        for (iter_t j = 0; j < bFullReg; j++) {
            vmovups(RegType(bRegIdx + j), ptr[regTmpCptr + j * RegBytes]);
            vfmadd231ps(RegType(cRegIdx + i * bReg + j), RegType(betaRegIdx),
                        RegType(bRegIdx + j));
        }
        if (bMaskReg > 0) {
            // Use zero-masking (T_z) to zero unmasked elements
            vmovups(RegType(bRegIdx + bFullReg) | mask_regs[0] | T_z,
                    ptr[regTmpCptr + bFullReg * RegBytes]);
            vfmadd231ps(RegType(cRegIdx + i * bReg + bFullReg),
                        RegType(betaRegIdx), RegType(bRegIdx + bFullReg));
        }
        add(regTmpCptr, regRsC);
    }
    L("BETAOP_END");
    return dlp::jit::jitGeneratorError::success;
}

// Write C. Last-K + downscale store native bf16 into buf_downscale; otherwise
// store F32.
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::storeResult()
{
    inLocalLabel();
    mov(regTmpCptr, regCPtr);
    if (c_downscale < DLP_F32) {
        // Routing remains caller-owned; only the physical store is extracted.
        utils::loadAttrField(*this, regTmp1, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, is_last_k));
        test(regTmp1, regTmp1);
        je(".STOREOP", T_NEAR);

        utils::loadAttrField(*this, regTmpCptr, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, buf_downscale));
        cmp(regTmpCptr, 0);
        je(".STOREOP", T_NEAR);

        utils::loadAttrField(*this, regTmp1, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, post_op_c_j));
        lea(regTmp1, ptr[regTmp1 * sizeof(int16_t)]);
        add(regTmpCptr, regTmp1);

        utils::loadAttrField(*this, regTmp1, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, rs_c_downscale));
        lea(regTmp1, ptr[regTmp1 * sizeof(int16_t)]);

        utils::loadAttrField(*this, regKIter, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, post_op_c_i));
        imul(regKIter, regTmp1);
        add(regTmpCptr, regKIter);

        RETURN_IF_ERROR(emitNativeBf16Store());

        jmp(".STOREOP_END", T_NEAR);
        L(".STOREOP");
        mov(regTmpCptr, regCPtr);
    }
    RETURN_IF_ERROR(emitF32CStore());
    L(".STOREOP_END");
    outLocalLabel();
    return dlp::jit::jitGeneratorError::success;
}

// Store the F32 C tile through the shared store helper (handles NR fringe).
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::emitF32CStore()
{
    auto finalMask = store::StoreMask::none();
    if (bMaskReg > 0) {
        finalMask = store::StoreMask::opmask(mask_regs[0]);
    }
    const store::GemmStoreRequest request{
        { cRegIdx, MR, bReg, store::SourceRegWidth::zmm },
        { regTmpCptr, regRsC, finalMask },
        store::StoreSpec::convert(dlp::kernel_frame::DataType::f32,
                                  dlp::kernel_frame::DataType::f32),
        store::StoreTemps::none()
    };
    return store::emit<KType>(*this, request);
}

// Convert F32 accumulators to native BF16 and store to buf_downscale.
// B registers are scratch for the conversion temps.
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::emitNativeBf16Store()
{

    auto finalMask = store::StoreMask::none();
    if (bMaskReg > 0) {
        finalMask = store::StoreMask::opmask(mask_regs[0]);
    }

    const auto                    scratch = store::StoreTemps::withZmm(bRegIdx);
    const store::GemmStoreRequest request{
        { cRegIdx, MR, bReg, store::SourceRegWidth::zmm },
        { regTmpCptr, regTmp1, finalMask },
        store::StoreSpec::nativeBf16(dlp::kernel_frame::DataType::f32),
        scratch
    };
    return store::emit<KType>(*this, request);
}

template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::emitHalfWidthResult(bool colMajor)
{
    // Halve the 2I tile to I outputs into the caller's D buffer (buf_d) at this
    // tile's disjoint home, only on is_last_k; C is not written then. Always
    // a row-major store; the axis differs by output layout:
    //   colMajor==false (row-major): MR rows, low I lanes; fringe mask_regs[1].
    //   colMajor==true  (col-major): MR/2 rows, full NR lanes; fringe
    //   mask_regs[0].
    // base = buf_d + og_col*elt + og_row*(ld_d*elt), storeTile advances
    // ld_d*elt per row (row-major: ld_d=I, og_col=c_j/2, og_row=c_i; col-major:
    // ld_d=m, og_col=c_j, og_row=c_i/2).
    const int eltBytes = (c_downscale < DLP_F32) ? (int)sizeof(int16_t)
                                                 : (int)sizeof(float);

    // Row-major halves the lanes: derive the half-width fringe mask
    // (mask_regs[1]) as (1 << (popcnt(mask_regs[0])/2)) - 1. Column-major keeps
    // full lanes and reuses mask_regs[0].
    if (!colMajor && bMaskReg > 0) {
        kmovw(regTmp1.cvt32(), mask_regs[0]);
        popcnt(regKIter.cvt32(), regTmp1.cvt32());
        shr(regKIter.cvt32(), 1);
        mov(regTmp1.cvt32(), 0xFFFF);
        bzhi(regTmp1.cvt32(), regTmp1.cvt32(), regKIter.cvt32());
        kmovw(mask_regs[1], regTmp1.cvt32());
    }
    const Xbyak::Opmask& fringeMask = colMajor ? mask_regs[0] : mask_regs[1];

    // base = buf_d + og_col*elt + og_row*(ld_d*elt). Row-major halves the
    // column (c_j/2), column-major halves the row (c_i/2).
    utils::loadAttrField(*this, regTmpCptr, stackPtr,
                         offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, buf_d));

    // og_col = post_op_c_j (halved for row-major); base += og_col * elt.
    utils::loadAttrField(*this, regTmp1, stackPtr,
                         offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, post_op_c_j));
    if (!colMajor)
        shr(regTmp1, 1);
    lea(regTmp1, ptr[regTmp1 * eltBytes]);
    add(regTmpCptr, regTmp1);

    utils::loadAttrField(*this, regKIter, stackPtr,
                         offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, ld_d));
    lea(regKIter, ptr[regKIter * eltBytes]); // row stride bytes

    // og_row = post_op_c_i (halved for column-major); base += og_row * stride.
    utils::loadAttrField(*this, regTmp1, stackPtr,
                         offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, post_op_c_i));
    if (colMajor)
        shr(regTmp1, 1);
    imul(regTmp1, regKIter);
    add(regTmpCptr, regTmp1);
    return emitGluStore(colMajor, fringeMask, regKIter);
}

// Shared GLU store: row-major uses YMM (low I lanes); col-major uses ZMM
// (MR/2 rows). Scratch ZMMs are needed only for a bf16 destination.
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::emitGluStore(bool                 colMajor,
                                   const Xbyak::Opmask& fringeMask,
                                   const Xbyak::Reg64&  regRsC)
{
    const int rows = colMajor ? MR / 2 : MR;
    if (rows == 0) {
        // The variant table includes MR=1 even though a column-major GLU folds
        // rows in pairs, so this unreachable variant emits no store.
        return dlp::jit::jitGeneratorError::success;
    }

    auto finalMask = store::StoreMask::none();
    if (bMaskReg > 0) {
        finalMask = store::StoreMask::opmask(fringeMask);
    }

    const auto scratch = c_downscale < DLP_F32
                             ? store::StoreTemps::withZmm(bRegIdx)
                             : store::StoreTemps::none();

    const auto                    destinationType = c_downscale < DLP_F32
                                                        ? dlp::kernel_frame::DataType::bf16
                                                        : dlp::kernel_frame::DataType::f32;
    const store::GemmStoreRequest request{
        { cRegIdx, rows, bReg,
          colMajor ? store::SourceRegWidth::zmm : store::SourceRegWidth::ymm },
        { regTmpCptr, regRsC, finalMask },
        destinationType == dlp::kernel_frame::DataType::bf16
            ? store::StoreSpec::nativeBf16(dlp::kernel_frame::DataType::f32)
            : store::StoreSpec::convert(dlp::kernel_frame::DataType::f32,
                                        destinationType),
        scratch
    };
    return store::emit<KType>(*this, request);
}

// Row-major GLU half-width store: halve along the lanes (MR rows, low I lanes).
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::storeHalfWidthResult()
{
    return emitHalfWidthResult(/*colMajor=*/false);
}

// Column-major GLU half-width store: halve along M (MR/2 full-width rows).
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::storeHalfWidthResultAlongM()
{
    return emitHalfWidthResult(/*colMajor=*/true);
}

// Prefetch the C panel that beta-scale will touch. PREFETCH_C_DIST only
// gates whether this is emitted; vanilla BF16's kIterAP split is unused here.
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::prefetchC()
{
    mov(regTmpCptr, regCPtr);
    if ((PREFETCH_C_DIST > 0)) {
        for (iter_t i = 0; i < MR; i++) {
            for (iter_t j = 0; j < bFullReg; j++) {
                prefetcht0(ptr[regTmpCptr + j * RegBytes]);
            }
            add(regTmpCptr, regRsC);
        }
    }
    return dlp::jit::jitGeneratorError::success;
}

// Inner-row kernel: zero C, run K (single-group or per-group), then alpha,
// beta, post-ops, and store. gemmParams overlay (filled by
// executeWidenInKernel):
//   nIter       = number of K-groups
//   nLeft       = starting group index (used in initializeScalePointer)
//   kIterAP     = K-pairs per full group
//   kIterAPLast = K-pairs in the last group
//   kIterBP / kLeft* = single-group K unroll (when nIter == 1)
// Zero-alpha skips the group/K accumulation (IEEE 0*NaN/Inf would otherwise
// poison the tile); accumulators stay zero and beta + post-ops still run.
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::generateWoqIrLoop(utils::quantGeneratorParams& qParams)
{
    utils::generatorParams& params = qParams.base;
    inLocalLabel();

    if (params.mLoop) {
        L(".WLOOPI");
        mov(regTmpAptr, regAPtr);
    }
    mov(regBptr, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, b)]);

    // No K/group accumulation when alpha is zero: the result is independent of
    // A*B, and running the dp would turn NaN/Inf inputs into NaN after *0.
    if (params.alphaScalingType != dlp::kernel_frame::scalingType::zero) {
        initializeScalePointer();
        // One-time RIP→stack copy of the s4→F32 LUT; K-loop reloads into ctl.
        spillF32NibbleTableToStack();

        // nIter==1 is the group_size==0 or group_size==k fast path.
        mov(regTmp1, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, nIter)]);
        cmp(regTmp1, 1);
        jne(".WMULTIGROUP", T_NEAR);

        // Scales are constant for the whole K; load the stack bank once.
        loadScaleBank();
        regInit();
        mov(regKIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemmParams, kIterBP)]);
        test(regKIter, regKIter);
        je(".WCONSIDKLEFT", T_NEAR);

        L(".WLOOPKITER");
        RETURN_IF_ERROR(kLoopCompute(false, params.K_UNROLL));
        sub(regKIter, 1);
        jne(".WLOOPKITER", T_NEAR);

        if (params.betaScalingType != dlp::kernel_frame::scalingType::zero) {
            RETURN_IF_ERROR(prefetchC());
        }

        L(".WCONSIDKLEFT");
        if (params.K_UNROLL == 1) {
            mov(regKIter,
                ptr[stackPtr + offsetof(dlp::kernels::gemmParams, kLeft)]);
            test(regKIter, regKIter);
            je(".WPOSTACCUM", T_NEAR);
            RETURN_IF_ERROR(kLoopCompute(true, 1));
        } else {
            mov(regKIter,
                ptr[stackPtr + offsetof(dlp::kernels::gemmParams, kLeftIter)]);
            test(regKIter, regKIter);
            je(".WCONSIDKLEFTREM", T_NEAR);

            L(".WLOOPKLEFTITER");
            RETURN_IF_ERROR(kLoopCompute(false, 1));
            sub(regKIter, 1);
            jne(".WLOOPKLEFTITER", T_NEAR);

            L(".WCONSIDKLEFTREM");
            mov(regKIter,
                ptr[stackPtr + offsetof(dlp::kernels::gemmParams, kLeftRem)]);
            test(regKIter, regKIter);
            je(".WPOSTACCUM", T_NEAR);
            RETURN_IF_ERROR(kLoopCompute(true, 1));
        }
        jmp(".WPOSTACCUM", T_NEAR);

        // Multi-group: keep F32 C live across groups. Scales change per
        // group, so reload the stack bank; conversion applies them before
        // vdpbf16ps.
        L(".WMULTIGROUP");
        regInit();
        mov(ptr[rsp + kMiterSpillOff], regMiter);
        mov(regMiter,
            ptr[stackPtr + offsetof(dlp::kernels::gemmParams, nIter)]);

        L(".WGROUPLOOP");
        loadScaleBank();
        cmp(regMiter, 1);
        je(".WGROUPLAST", T_NEAR);

        mov(regKIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemmParams, kIterAP)]);
        test(regKIter, regKIter);
        je(".WGROUPDONE", T_NEAR);
        L(".WGROUPK");
        RETURN_IF_ERROR(kLoopCompute(false, 1));
        sub(regKIter, 1);
        jne(".WGROUPK", T_NEAR);
        jmp(".WGROUPDONE", T_NEAR);

        L(".WGROUPLAST");
        mov(regKIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemmParams, kIterAPLast)]);
        test(regKIter, regKIter);
        je(".WGROUPLASTREM", T_NEAR);
        L(".WGROUPKLAST");
        RETURN_IF_ERROR(kLoopCompute(false, 1));
        sub(regKIter, 1);
        jne(".WGROUPKLAST", T_NEAR);

        L(".WGROUPLASTREM");
        mov(regKIter,
            ptr[stackPtr + offsetof(dlp::kernels::gemmParams, kLeftRem)]);
        test(regKIter, regKIter);
        je(".WGROUPDONE", T_NEAR);
        RETURN_IF_ERROR(kLoopCompute(true, 1));

        L(".WGROUPDONE");
        advanceScalePointer();
        sub(regMiter, 1);
        jne(".WGROUPLOOP", T_NEAR);
        mov(regMiter, ptr[rsp + kMiterSpillOff]);

        L(".WPOSTACCUM");
        if (params.alphaScalingType != dlp::kernel_frame::scalingType::one) {
            RETURN_IF_ERROR(scaleAlpha());
        }
    } else {
        regInit();
    }

    if (params.betaScalingType != dlp::kernel_frame::scalingType::zero) {
        RETURN_IF_ERROR(scaleBeta());
    }

    // Post-ops run only on is_last_k. Intermediate K panels skip them and
    // store the raw F32 tile so the next KC panel can accumulate.
    utils::loadAttrField(*this, regTmp1, stackPtr,
                         offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                         offsetof(dlp_gemm_post_op_attr, is_last_k));
    test(regTmp1, regTmp1);
    je(label_store_result, T_NEAR);

    // Scratch ZMMs below C are offered to the post-op emitter; the NR fringe
    // mask is preserved so relu/gelu/etc. respect the same N remainder.
    std::unique_ptr<gen::kernelOpsHandler<KType>> kernelOpsHandlerPtr;
    if (!params.kernelOps.empty()) {
        kernelOpsHandlerPtr =
            std::make_unique<gen::kernelOpsHandler<KType>>(this);
    }

    if (kernelOpsHandlerPtr) {
        using VecPoolType =
            utils::registerPool<typename Traits::RegType, Traits::numRegs>;
        using MaskPoolType =
            utils::registerPool<Xbyak::Opmask, Traits::numMaskRegs>;

        VecPoolType vecPool;
        vecPool.setAccumulators(cRegIdx, cReg);
        RETURN_IF_ERROR(vecPool.init(this, Traits::regBytes));

        MaskPoolType maskPool;
        maskPool.addPreserve(utils::MASK_START_IDX, params.useMask ? 1 : 0);
        RETURN_IF_ERROR(maskPool.init(this, utils::maskSaveWidth<KType>(),
                                      Traits::reservedMaskBits));

        int maskOffset =
            params.useMask ? static_cast<int>(
                                 offsetof(dlp::kernels::gemmParams, maskF32[0]))
                           : -1;

        RETURN_IF_ERROR((kernelOpsHandlerPtr->generateKernelOps(
            params.kernelOps, stackPtr, dlp::jit::jitAlgoType::gemm, params.MR,
            params.NR, params.useMask, params.numMaskRegs, cRegIdx, cReg,
            vecPool, maskPool, maskOffset)));
    }

    L(label_store_result);
    if (params.storeHalfWidthResults) {
        // GLU: last-K writes the halved D tile; earlier K panels store full C.
        utils::loadAttrField(*this, regTmp1, stackPtr,
                             offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                             offsetof(dlp_gemm_post_op_attr, is_last_k));
        test(regTmp1, regTmp1);
        je(".WHW_FULL", T_NEAR);

        bool colMajor = false;
        for (const auto& kop : params.kernelOps) {
            if (dlp::kernel_frame::isShapeChangingOp(kop.type)) {
                colMajor = (kop.cMatFormat
                            == dlp::kernel_frame::storageFormat::colMajor);
            }
        }
        if (colMajor) {
            RETURN_IF_ERROR(storeHalfWidthResultAlongM());
        } else {
            RETURN_IF_ERROR(storeHalfWidthResult());
        }
        jmp(".WHW_DONE", T_NEAR);
        L(".WHW_FULL");
        RETURN_IF_ERROR(storeResult());
        L(".WHW_DONE");
    } else {
        RETURN_IF_ERROR(storeResult());
    }

    if (params.mLoop) {
        // Full-MR variant: advance A by psA (executeWidenInKernel pre-scales
        // it to MR rows), post_op_c_i by MR, C by MR*rsC.
        mov(regTmp1, ptr[stackPtr + offsetof(dlp::kernels::gemmParams, psA)]);
        lea(regAPtr, ptr[regAPtr + regTmp1 * sizeof(int16_t)]);

        utils::addAttrField(*this, regTmp1, stackPtr,
                            offsetof(dlp::kernels::gemmParams, kernelOpsAttr),
                            offsetof(dlp_gemm_post_op_attr, post_op_c_i), MR);

        moveCPtr();
        sub(regMiter, 1);
        jne(".WLOOPI", T_NEAR);
    }

    vzeroupper();
    outLocalLabel();
    return dlp::jit::jitGeneratorError::success;
}

// NR-fringe mask from gemmParams::maskF32[0] (filled by executeWidenInKernel).
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::loadMask()
{
    for (iter_t i = 0; i < utils::NUM_USABLE_MASKS; i++) {
        mask_regs[i] = Xbyak::Opmask(utils::MASK_START_IDX + i);
    }

    kmovw(mask_regs[0],
          ptr[stackPtr + offsetof(dlp::kernels::gemmParams, maskF32[0])]);

    return dlp::jit::jitGeneratorError::success;
}

// Emit one compact-s4 microkernel variant (fixed MR/NR/mask/scale layout).
template<utils::kernelInstrType KType>
dlp::jit::jitGeneratorError
jitGEMMBF16S4<KType>::generateKernel(utils::quantGeneratorParams& qParams)
{
    utils::generatorParams& params = qParams.base;

    RETURN_IF_ERROR(utils::jitGeneratorUtils::checkValidGemmParams(params));
    MR              = params.MR;
    NR              = params.NR;
    K_UNROLL        = params.K_UNROLL;
    PREFETCH_C_DIST = params.PREFETCH_C_DIST;
    useMask         = params.useMask;
    c_downscale     = params.c_downscale;
    bScaleType      = qParams.bQuant.scale.storeDt;
    bScaleOuterDim  = qParams.bQuant.scale.outerDim;

    // Zero-point is not generated yet. Scales are F32 or BF16, Scalar / PerN /
    // PerGroup (PerGroup uses nLeft as the starting group index).
    if ((bScaleType != dlp::kernel_frame::DataType::f32
         && bScaleType != dlp::kernel_frame::DataType::bf16)
        || (bScaleOuterDim != dlp::kernel_frame::ParamDim::Scalar
            && bScaleOuterDim != dlp::kernel_frame::ParamDim::PerN
            && bScaleOuterDim != dlp::kernel_frame::ParamDim::PerGroup)) {
        return dlp::jit::jitGeneratorError::notSupported;
    }

    RETURN_IF_ERROR(allocateReg());

    // Scope the frame so its epilogue and ret precede the RIP-relative
    // constant pool.
    {
        Xbyak::util::StackFrame stackFrame(
            this, 1, 12 | Xbyak::util::UseRBPAsFramePointer, kLocalStackBytes);
        initializeStackFrame(stackFrame);

        // Preserve callee-saved xmm6-15 across the kernel call on Windows x64
        // (no-op on Linux/SysV). See utils::winAbiVectorGuard.
        utils::winAbiVectorGuard winAbiGuard(this);

        initializeParameters(params.mLoop);

        RETURN_IF_ERROR(generateWoqIrLoop(qParams));
    }

    embedWidenConstantPool();

    return dlp::jit::jitGeneratorError::success;
}

} // namespace amdzen::GEMMcodeGenerator

// Explicit template instantiations for BF16 VNNI-capable instruction sets
template class amdzen::GEMMcodeGenerator::jitGEMMBF16S4<
    amdzen::utils::kernelInstrType::avx512_zmm_32_reg>;
