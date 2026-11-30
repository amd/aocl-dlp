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

#include <cstdint>
#include <vector>

#include "jit/jit_generator_base.hh"
#include "jit_generator_utils.hh"
#include "kernel_ops_handler.hh"
#include "kernels/kernel_base.hh"
#include "traits.hh"
#include "xbyak/xbyak.h"

namespace amdzen::GEMMcodeGenerator {

template<utils::kernelInstrType KType>
class jitGEMMBF16S4 : public Xbyak::CodeGenerator
{
  public:
    // Compact-s4 in-kernel WOQ: S4 → F32 via 16-entry LUT → scale → BF16,
    // then vdpbf16ps. No GFNI affine in this convert path.
    explicit jitGEMMBF16S4(size_t maxSize);
    ~jitGEMMBF16S4()                          = default;
    jitGEMMBF16S4(jitGEMMBF16S4&)             = delete;
    jitGEMMBF16S4& operator=(jitGEMMBF16S4&)  = delete;
    jitGEMMBF16S4(jitGEMMBF16S4&&)            = delete;
    jitGEMMBF16S4& operator=(jitGEMMBF16S4&&) = delete;

    // Emit one compact-s4 GEMM variant (MR/NR/mask/scale layout baked in).
    dlp::jit::jitGeneratorError generateKernel(
        utils::quantGeneratorParams& params);

  private:
    using Traits      = amdzen::traits::ArchitectureTraits<KType>;
    using RegType     = typename Traits::RegType;
    using halfRegType = typename Traits::halfRegType;

    // Configuration and state
    int numRegs          = Traits::numRegs;
    int RegSize          = Traits::regSize;
    int RegBytes         = Traits::regBytes;
    int halfRegBytes     = RegBytes / 2;
    int nF32ElemsPerReg  = RegBytes / sizeof(float);
    int nBF16ElemsPerReg = RegBytes / sizeof(int16_t);
    int aReg, bReg, bFullReg, bMaskReg, cReg;
    int aRegIdx, bRegIdx, cRegIdx;
    // Four conversion scratch regs:
    //   ctl (multishift control, then LUT), packed-nibble bytes, tmp0, tmp1.
    // After widenS4Pair, ctl is overwritten with the 16-entry LUT reloaded
    // from the stack spill for register-register vpermps (6x64 has no spare
    // ZMM to keep the table live across B/C).
    int widenCtlRegIdx, widenS8RegIdx, widenTmp0RegIdx, widenTmp1RegIdx;
    int MR, NR, K_UNROLL, PREFETCH_C_DIST;
    int c_downscale;
    dlp::kernel_frame::DataType bScaleType =
        dlp::kernel_frame::DataType::invalid;
    dlp::kernel_frame::ParamDim bScaleOuterDim =
        dlp::kernel_frame::ParamDim::Invalid;

    // Register allocations
    Xbyak::Reg64 regTmpAptr, regBptr, regTmpCptr, regRsA, regCsA, regRsB,
        regRsC, regKIter;
    Xbyak::Reg64 regMiter;
    Xbyak::Reg64 regTmp1;
    Xbyak::Reg64 regCPtr, regAPtr;
    Xbyak::Reg64 regBsclPtr;
    Xbyak::Reg64 stackPtr;

    Xbyak::Opmask mask_regs[utils::NUM_USABLE_MASKS];

    bool useMask =
        false; // Flag to indicate if masked instructions are generated

    Xbyak::Label label_store_result;
    Xbyak::Label widenConstPool;

    // vpmultishiftqb control: bit starts 0,4,8,...,28 inside each dword.
    static constexpr uint64_t kNibbleMultishiftCtl = 0x1C1814100C080400ULL;

    // Constant pool (64-byte aligned after ret):
    //   +0 ctl, +64 16×f32 s4 LUT, +128/+192 scale-dup perms
    static constexpr int kWidenCtlOff    = 0;
    static constexpr int kF32TableOff    = 64;
    static constexpr int kScalePermLoOff = 128;
    static constexpr int kScalePermHiOff = 192;
    // StackFrame locals after winAbiVectorGuard (Windows: +160). Frame layout
    // before the guard: [8] regMiter spill, [16..) scale bank, then 16×f32
    // nibble table. The BF16→F32 shift constant is broadcast from a GPR (not
    // spilled) — same as bf16_gemm_generator.cc — so it never lands in an
    // xmm6-15 save slot.
    static constexpr int kMiterSpillOff = utils::winAbiStackLocalOffset(8);
    static constexpr int kScaleBankOff  = utils::winAbiStackLocalOffset(16);
    static constexpr int kScaleBankRegs = 8;
    // After the scale bank: hot copy of the s4→F32 LUT for register vpermps.
    static constexpr int kF32TableStackOff =
        kScaleBankOff + kScaleBankRegs * 64;
    static constexpr int kLocalStackBytes =
        16 + kScaleBankRegs * 64 + 64; // +64 for F32 table slot

    // Compact-s4 in-kernel WOQ only. Pre-widened B is emitted by jitAmdZenBF16
    // via jitAmdZenBF16Woq; this class is not used on that path.
    dlp::jit::jitGeneratorError allocateReg();
    void                        initializeParameters(bool addIrLoop);
    // M/K/group IR. nIter/nLeft/kIterAP are group fields from
    // executeWidenInKernel.
    dlp::jit::jitGeneratorError generateWoqIrLoop(
        utils::quantGeneratorParams& params);

    Xbyak::Address widenPoolQword(int off);
    Xbyak::Address widenPoolVector(int off);
    int            bScaleElemBytes() const;
    void           initializeScalePointer();
    void           loadScaleBank();
    void           spillF32NibbleTableToStack();
    void           advanceScalePointer();
    void widenS4Pair(const Xbyak::Reg64& base, int disp, bool fullWidth);
    void convertNibbleLanesToBF16(int dstIdx, int firstLane, int scaleBankIdx);
    void embedWidenConstantPool();
    dlp::jit::jitGeneratorError loadBValuesBF16();

    dlp::jit::jitGeneratorError BroadcastABF16withB(bool isRemainder);
    dlp::jit::jitGeneratorError kLoopCompute(bool isRemainder, int kUnroll);

    void initializeStackFrame(Xbyak::util::StackFrame& stackFrame);
    void regInit();
    void moveCPtr();

    dlp::jit::jitGeneratorError scaleAlpha();
    dlp::jit::jitGeneratorError scaleBeta();

    dlp::jit::jitGeneratorError storeResult();
    dlp::jit::jitGeneratorError emitF32CStore();
    dlp::jit::jitGeneratorError emitNativeBf16Store();

    // GLU half-width store into the compacted D buffer; axis encoded in the
    // name:
    //   storeHalfWidthResult()       -- row-major: MR rows, low I lanes.
    //   storeHalfWidthResultAlongM() -- column-major: MR/2 full-width rows.
    // Both delegate to emitHalfWidthResult(colMajor).
    dlp::jit::jitGeneratorError storeHalfWidthResult();
    dlp::jit::jitGeneratorError storeHalfWidthResultAlongM();
    dlp::jit::jitGeneratorError emitHalfWidthResult(bool colMajor);
    dlp::jit::jitGeneratorError emitGluStore(bool                 colMajor,
                                             const Xbyak::Opmask& fringeMask,
                                             const Xbyak::Reg64&  regRsC);

    dlp::jit::jitGeneratorError loadMask();

    // dlp::jit::jitGeneratorError prefetchB();

    dlp::jit::jitGeneratorError prefetchC();
};

} // namespace amdzen::GEMMcodeGenerator
