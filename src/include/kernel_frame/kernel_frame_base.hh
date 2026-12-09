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
#include <memory>
#include <vector>

#include "bindings/c_wrappers/capi_kernel_frame_wrappers.h"
#include "classic/aocl_bf16_type.h"
#include "classic/dlp_base_types.h"
#include "utils/type_utils.hh"

namespace dlp::kernel_frame {

enum class kernelFrameError
{
    success,
    failure
};

enum class kernelRoutineType : uint8_t
{
    gemm = 0,
    reorder,
    pack_a,
    pack_b,
    gemm_quant, // for Quantized GEMM
    max_kernel_routines
};

enum class kernelDatatype : uint8_t
{
    invalid = 0,
    u8s8s32os32,
    u8s8s32of32,
    u8s8s32of16,
    u8s8s32obf16,
    u8s8s32ou8,
    u8s8s32os8,
    s8s8s32ou8,
    s8s8s32os8,
    s8s8s32obf16,
    s8s8s32of32,
    s8s8s32of16,
    s8s8s32os32,
    bf16bf16f32obf16,
    bf16bf16f32of32,
    f32f32f32of32,
    f16f16f16of16, // FP16×FP16 → FP16 (with native FP16 accumulator)
    f16f16f16of32, // FP16×FP16 → F32  (native FP16 accumulator, F32 output)
    f32f16f32of32, // F32×FP16 → F32 (mixed-precision, B stored as FP16)
    // F32×BF16 → F32. A is rounded to BF16 inside the BF16 microkernel, so
    // the product inputs are those of bf16bf16f32of32 on a pre-rounded A.
    f32bf16f32of32,
    // Symmetric group-quantized (GroupScale) quant kernel datatypes.
    s8s8s32of32_sym_quant,
    s8s8s32obf16_sym_quant,
    s8s4s32of32_sym_quant,
    s8s4s32obf16_sym_quant,
    // WOQ bf16×{s4,u4}: frame dequants nibble→BF16; microkernel is BF16 JIT
    // under a dedicated quant bucket so reorder KC/NR stay owned by this path.
    bf16s4f32of32,
    bf16s4f32obf16,
    bf16u4f32of32,
    bf16u4f32obf16,
    max_kernel_datatypes
};

// Enum for individual datatypes (similar to DLP_TYPE)
enum class DataType : uint8_t
{
    invalid = 0,
    s4,   // int4_t
    u4,   // uint4_t
    f4,   // float4_t
    s8,   // int8_t
    u8,   // uint8_t
    s16,  // int16_t
    u16,  // uint16_t
    f16,  // float16
    bf16, // bfloat16
    s32,  // int32_t
    u32,  // uint32_t
    f32,  // float
    max_datatypes
};

enum class kernelOps : uint16_t
{
    invalid = 0,
    bias,
    geluTanh,
    geluErf,
    relu,
    reluScale,
    clip,
    downscale,
    matAdd,
    matMul,
    swish,
    tanh,
    sigmoid,
    aDQuantize,
    mish,
    gatedSwiglu, // Fused GLU: SiLU(gate) * up     (shape-changing, terminal)
    gatedSwigluAndMul, // Fused GLU: clamp+SiLU(gate)*up (shape-changing,
                       // terminal)
    max_kernel_ops
};

// True for terminal GLU ops that consume an interleaved 2I-wide gate/up tile
// and emit width I (the JIT OR-folds this into generatorParams
// .storeHalfWidthResults to pick a half-width store). Derived from the op type
// so there is no separate flag to keep in sync.
inline bool
isShapeChangingOp(kernelOps op)
{
    return (op == kernelOps::gatedSwiglu)
           || (op == kernelOps::gatedSwigluAndMul);
}

// This enum is only applicable for jit generated kernels and is consumed
// only by the jit generator. This gives info to the jit generator as to
// what types of instructions or kernel is to be generated irrespective of
// the underlying machine ISA.
enum class kernelInstrPreference : uint8_t
{
    none = 0,

    // x86_64 specific hints.
    avx2_xmm_favour,
    avx2_ymm_favour,
    avx512_xmm_favour,
    avx512_ymm_favour,
    avx512_zmm_favour,
    avx512_zmm_bf16_favour, // For machines with AVX512-BF16 support

    // ARM specific hints.
    // ...

    max_kernel_instr_preferences
};

// Enum for matrix storage format
enum class storageFormat : uint8_t
{
    rowMajor = 0, // Row-major layout (C/C++ style)
    colMajor = 1  // Column-major layout (Fortran style)
};

// Granularity of a quantization parameter (SF, ZP, or bias) relative to the
// GEMM output matrix logical dimensions.
// Invalid = parameter absent OR metadata not validly described. Default
//           value of a freshly-constructed kernelOpsMetaData. Code-gen
//           treats this as "no usable parameter here" and, if the
//           accompanying data type / pointer says one was expected, must
//           fail with jitGeneratorError::badKernelInfo rather than
//           silently skipping the parameter path.
// Scalar  = single value broadcast to all elements.
// PerN    = N values — one per output column (M x N output matrix).
// PerM    = M values — one per output row  (M x N output matrix).
// PerGroup= values indexed by K-group; used only by the grouped-quant path
//           (quantParamLayout::outerDim), never by post-op kernelOpsMetaData.
//           The post-op generators compare against Scalar / PerM / PerN and
//           treat everything else as the non-scalar vector case, so they are
//           unaffected by this enumerator.
enum class ParamDim : uint8_t
{
    Invalid  = 0,
    Scalar   = 1,
    PerN     = 2,
    PerM     = 3,
    PerGroup = 4
};

// Enum for alpha/beta scaling type
enum class scalingType : uint8_t
{
    zero    = 0,
    one     = 1,
    generic = 2 // Generic scaling (not zero or one)
};

struct kernelOpsMetaData
{
    kernelOps type;
    DataType  scaleFactorDt;      // Data type of the scale factor
    ParamDim  sfDim;              // SF granularity (Invalid/Scalar/PerN/PerM)
    DataType  zeroPointDt;        // Data type of the zero point
    ParamDim  zpDim;              // ZP granularity (Invalid/Scalar/PerN/PerM
                                  //  — PerM only used by ADQuantize)
    DataType      paramStorageDt; // Data type of the parameter storage
    storageFormat cMatFormat;     // Storage format of the C matrix
    ParamDim      biasDim;        // Bias granularity (Invalid/Scalar/PerN)

    kernelOpsMetaData()
        : type(kernelOps::max_kernel_ops)
        , scaleFactorDt(DataType::max_datatypes)
        , sfDim(ParamDim::Invalid)
        , zeroPointDt(DataType::max_datatypes)
        , zpDim(ParamDim::Invalid)
        , paramStorageDt(DataType::max_datatypes)
        , cMatFormat(storageFormat::rowMajor)
        , biasDim(ParamDim::Invalid)
    {
    }

    kernelOpsMetaData(kernelOps     type,
                      DataType      _scaleFactorDt,
                      ParamDim      _sfDim,
                      DataType      _zeroPointDt,
                      ParamDim      _zpDim,
                      DataType      _paramStorageDt,
                      storageFormat _CFormat,
                      ParamDim      _biasDim = ParamDim::Invalid)
        : type(type)
        , scaleFactorDt(_scaleFactorDt)
        , sfDim(_sfDim)
        , zeroPointDt(_zeroPointDt)
        , zpDim(_zpDim)
        , paramStorageDt(_paramStorageDt)
        , cMatFormat(_CFormat)
        , biasDim(_biasDim)
    {
    }

    kernelOpsMetaData(const kernelOpsMetaData& other)
        : type(other.type)
        , scaleFactorDt(other.scaleFactorDt)
        , sfDim(other.sfDim)
        , zeroPointDt(other.zeroPointDt)
        , zpDim(other.zpDim)
        , paramStorageDt(other.paramStorageDt)
        , cMatFormat(other.cMatFormat)
        , biasDim(other.biasDim)
    {
    }

    kernelOpsMetaData(kernelOpsMetaData&& other)
        : type(other.type)
        , scaleFactorDt(other.scaleFactorDt)
        , sfDim(other.sfDim)
        , zeroPointDt(other.zeroPointDt)
        , zpDim(other.zpDim)
        , paramStorageDt(other.paramStorageDt)
        , cMatFormat(other.cMatFormat)
        , biasDim(other.biasDim)
    {
    }

    kernelOpsMetaData& operator=(const kernelOpsMetaData& other)
    {
        if (this != std::addressof(other)) {
            this->type           = other.type;
            this->scaleFactorDt  = other.scaleFactorDt;
            this->sfDim          = other.sfDim;
            this->zeroPointDt    = other.zeroPointDt;
            this->zpDim          = other.zpDim;
            this->paramStorageDt = other.paramStorageDt;
            this->cMatFormat     = other.cMatFormat;
            this->biasDim        = other.biasDim;
        }
        return *this;
    }

    kernelOpsMetaData& operator=(kernelOpsMetaData&& other)
    {
        if (this != std::addressof(other)) {
            *this = other;
        }
        return *this;
    }

    bool operator==(const kernelOpsMetaData& rhs) const
    {
        return ((this->type == rhs.type)
                && (this->scaleFactorDt == rhs.scaleFactorDt)
                && (this->sfDim == rhs.sfDim)
                && (this->zeroPointDt == rhs.zeroPointDt)
                && (this->zpDim == rhs.zpDim)
                && (this->paramStorageDt == rhs.paramStorageDt)
                && (this->cMatFormat == rhs.cMatFormat)
                && (this->biasDim == rhs.biasDim));
    }

    bool operator!=(const kernelOpsMetaData& rhs) const
    {
        return !(*this == rhs);
    }
};

struct kernelInfo
{
    md_t                mr;
    md_t                nr;
    md_t                term_fringe_nr;
    md_t                k_unroll;
    md_t                kc;
    md_t                prefetch_c_dist;
    scalingType         alphaScalingType;
    scalingType         betaScalingType;
    AOCL_DLP_MEMORY_TAG mtag_a;
    AOCL_DLP_MEMORY_TAG mtag_b;
    bool                genLtKrnlForAvailFullKrnl;
    bool                invokeRD;

    // Not using std::vector for kOpsArr due to slight overhead compared
    // to raw pointers.
    kernelOpsMetaData*    kOpsArr;
    std::size_t           kOpsArrSize;
    bool                  anyKOpsOrder;
    kernelInstrPreference kInstPref;
    md_t                  c_downscale;
    // True when the DE has applied the skinny-N (n<=16) override that
    // bumps MR above the default. Signals to the JIT generator that
    // only the lt16 (nr=0) and full-16 (nr=1) N-direction variants will
    // ever be invoked at runtime, so the wider lt32/32/lt48/48/lt64/64
    // slots can be skipped during generation.
    bool skinnyN;

    // True when the DE has detected an L1-cache aliasing case for this
    // shape (row stride of A in bytes within +-ALIAS_GUARD_BYTES (16 B)
    // of a multiple of the L1D way size 4096 B, with MR exceeding the
    // L1D set associativity for the configured arch). See
    // decision_engine/alias_detection_utils.hh for the predicate. For
    // GEMV N=1 generators (F32, BF16), this signals the kernel to emit
    // a two-pass MR/2 k-loop body instead of the single-pass MR body,
    // eliminating L1 conflict misses without any runtime stride check
    // in the emitted kernel.
    bool aliasMrSplit;

    // Empty constructor to create dummy kernelInfo.
    kernelInfo()
        : mr(0)
        , nr(0)
        , term_fringe_nr(0)
        , k_unroll(0)
        , kc(0)
        , prefetch_c_dist(0)
        , alphaScalingType(kernel_frame::scalingType::generic)
        , betaScalingType(kernel_frame::scalingType::generic)
        , mtag_a(AOCL_DLP_MEMORY_TAG::UNPACKED)
        , mtag_b(AOCL_DLP_MEMORY_TAG::UNPACKED)
        , genLtKrnlForAvailFullKrnl(false)
        , kOpsArr(nullptr)
        , kOpsArrSize(0)
        , anyKOpsOrder(false)
        , kInstPref(kernel_frame::kernelInstrPreference::none)
        , c_downscale(0)
        , skinnyN(false)
        , aliasMrSplit(false)
    {
    }

    kernelInfo(md_t                               mr,
               md_t                               nr,
               md_t                               _term_fringe_nr,
               md_t                               k_unroll,
               md_t                               kc,
               md_t                               _prefetch_c_dist,
               scalingType                        _alphaScalingType,
               scalingType                        _betaScalingType,
               AOCL_DLP_MEMORY_TAG                mtag_a,
               AOCL_DLP_MEMORY_TAG                mtag_b,
               bool                               _genLtKrnlForAvailFullKrnl,
               bool                               _invokeRD,
               std::unique_ptr<kernelOpsMetaData> kOpsArr,
               std::size_t                        kOpsArrSize,
               bool                               anyKOpsOrder,
               kernelInstrPreference              instPref,
               md_t                               c_downscale,
               bool                               _skinnyN      = false,
               bool                               _aliasMrSplit = false)
        : mr(mr)
        , nr(nr)
        , term_fringe_nr(_term_fringe_nr)
        , k_unroll(k_unroll)
        , kc(kc)
        , prefetch_c_dist(_prefetch_c_dist)
        , alphaScalingType(_alphaScalingType)
        , betaScalingType(_betaScalingType)
        , mtag_a(mtag_a)
        , mtag_b(mtag_b)
        , genLtKrnlForAvailFullKrnl(_genLtKrnlForAvailFullKrnl)
        , invokeRD(_invokeRD)
        , kOpsArr(((kOpsArr != nullptr) && (kOpsArrSize > 0))
                      ? kOpsArr.release()
                      : nullptr)
        , kOpsArrSize(((kOpsArr != nullptr) && (kOpsArrSize > 0)) ? kOpsArrSize
                                                                  : 0)
        , anyKOpsOrder(anyKOpsOrder)
        , kInstPref(instPref)
        , c_downscale(c_downscale)
        , skinnyN(_skinnyN)
        , aliasMrSplit(_aliasMrSplit)
    {
    }

    kernelInfo(const kernelInfo& other)
        : mr(other.mr)
        , nr(other.nr)
        , term_fringe_nr(other.term_fringe_nr)
        , k_unroll(other.k_unroll)
        , kc(other.kc)
        , prefetch_c_dist(other.prefetch_c_dist)
        , alphaScalingType(other.alphaScalingType)
        , betaScalingType(other.betaScalingType)
        , mtag_a(other.mtag_a)
        , mtag_b(other.mtag_b)
        , genLtKrnlForAvailFullKrnl(other.genLtKrnlForAvailFullKrnl)
        , invokeRD(other.invokeRD)
        , kOpsArr(nullptr)
        , kOpsArrSize(((other.kOpsArr != nullptr) && (other.kOpsArrSize > 0))
                          ? other.kOpsArrSize
                          : 0)
        , anyKOpsOrder(other.anyKOpsOrder)
        , kInstPref(other.kInstPref)
        , c_downscale(other.c_downscale)
        , skinnyN(other.skinnyN)
        , aliasMrSplit(other.aliasMrSplit)
    {
        if ((other.kOpsArr != nullptr) && (other.kOpsArrSize > 0)) {
            this->kOpsArr =
                kernelInfo::allocateKernelOpsArray(other.kOpsArrSize);
            for (std::size_t i = 0; i < other.kOpsArrSize; i++) {
                this->kOpsArr[i] = other.kOpsArr[i];
            }
        }
    }

    // Unsafe constructor, used purely for internal and performance reasons.
    kernelInfo(kernelInfo* other)
        : mr(other->mr)
        , nr(other->nr)
        , term_fringe_nr(other->term_fringe_nr)
        , k_unroll(other->k_unroll)
        , kc(other->kc)
        , prefetch_c_dist(other->prefetch_c_dist)
        , alphaScalingType(other->alphaScalingType)
        , betaScalingType(other->betaScalingType)
        , mtag_a(other->mtag_a)
        , mtag_b(other->mtag_b)
        , genLtKrnlForAvailFullKrnl(other->genLtKrnlForAvailFullKrnl)
        , invokeRD(other->invokeRD)
        , kOpsArr(((other->kOpsArr != nullptr) && (other->kOpsArrSize > 0))
                      ? other->kOpsArr
                      : nullptr)
        , kOpsArrSize(((other->kOpsArr != nullptr) && (other->kOpsArrSize > 0))
                          ? other->kOpsArrSize
                          : 0)
        , anyKOpsOrder(other->anyKOpsOrder)
        , kInstPref(other->kInstPref)
        , c_downscale(other->c_downscale)
        , skinnyN(other->skinnyN)
        , aliasMrSplit(other->aliasMrSplit)
    {
        if ((other->kOpsArr != nullptr) && (other->kOpsArrSize > 0)) {
            other->kOpsArr     = nullptr;
            other->kOpsArrSize = 0;
        }
    }

    kernelInfo(kernelInfo&& other)
        : mr(other.mr)
        , nr(other.nr)
        , term_fringe_nr(other.term_fringe_nr)
        , k_unroll(other.k_unroll)
        , kc(other.kc)
        , prefetch_c_dist(other.prefetch_c_dist)
        , alphaScalingType(other.alphaScalingType)
        , betaScalingType(other.betaScalingType)
        , mtag_a(other.mtag_a)
        , mtag_b(other.mtag_b)
        , genLtKrnlForAvailFullKrnl(other.genLtKrnlForAvailFullKrnl)
        , invokeRD(other.invokeRD)
        , kOpsArr(((other.kOpsArr != nullptr) && (other.kOpsArrSize > 0))
                      ? other.kOpsArr
                      : nullptr)
        , kOpsArrSize(((other.kOpsArr != nullptr) && (other.kOpsArrSize > 0))
                          ? other.kOpsArrSize
                          : 0)
        , anyKOpsOrder(other.anyKOpsOrder)
        , kInstPref(other.kInstPref)
        , c_downscale(other.c_downscale)
        , skinnyN(other.skinnyN)
        , aliasMrSplit(other.aliasMrSplit)
    {
        if ((other.kOpsArr != nullptr) && (other.kOpsArrSize > 0)) {
            other.kOpsArr     = nullptr;
            other.kOpsArrSize = 0;
        }
    }

    kernelInfo& operator=(const kernelInfo& other)
    {
        if (this != std::addressof(other)) {
            this->mr                        = other.mr;
            this->nr                        = other.nr;
            this->term_fringe_nr            = other.term_fringe_nr;
            this->k_unroll                  = other.k_unroll;
            this->kc                        = other.kc;
            this->prefetch_c_dist           = other.prefetch_c_dist;
            this->alphaScalingType          = other.alphaScalingType;
            this->betaScalingType           = other.betaScalingType;
            this->mtag_a                    = other.mtag_a;
            this->mtag_b                    = other.mtag_b;
            this->genLtKrnlForAvailFullKrnl = other.genLtKrnlForAvailFullKrnl;
            this->invokeRD                  = other.invokeRD;
            if (this->kOpsArr != nullptr) {
                delete[] this->kOpsArr;
                this->kOpsArr = nullptr;
            }
            if ((other.kOpsArr != nullptr) && (other.kOpsArrSize > 0)) {
                this->kOpsArr =
                    kernelInfo::allocateKernelOpsArray(other.kOpsArrSize);
                for (std::size_t i = 0; i < other.kOpsArrSize; i++) {
                    this->kOpsArr[i] = other.kOpsArr[i];
                }
                this->kOpsArrSize = other.kOpsArrSize;
            }
            this->anyKOpsOrder = other.anyKOpsOrder;
            this->kInstPref    = other.kInstPref;
            this->c_downscale  = other.c_downscale;
            this->skinnyN      = other.skinnyN;
            this->aliasMrSplit = other.aliasMrSplit;
        }
        return *this;
    }

    kernelInfo& operator=(kernelInfo&& other)
    {
        if (this != std::addressof(other)) {
            this->mr                        = other.mr;
            this->nr                        = other.nr;
            this->term_fringe_nr            = other.term_fringe_nr;
            this->k_unroll                  = other.k_unroll;
            this->kc                        = other.kc;
            this->prefetch_c_dist           = other.prefetch_c_dist;
            this->alphaScalingType          = other.alphaScalingType;
            this->betaScalingType           = other.betaScalingType;
            this->mtag_a                    = other.mtag_a;
            this->mtag_b                    = other.mtag_b;
            this->genLtKrnlForAvailFullKrnl = other.genLtKrnlForAvailFullKrnl;
            this->invokeRD                  = other.invokeRD;
            if (this->kOpsArr != nullptr) {
                delete[] this->kOpsArr;
                this->kOpsArr = nullptr;
            }
            if ((other.kOpsArr != nullptr) && (other.kOpsArrSize > 0)) {
                this->kOpsArr     = other.kOpsArr;
                this->kOpsArrSize = other.kOpsArrSize;
                other.kOpsArr     = nullptr;
                other.kOpsArrSize = 0;
            }
            this->anyKOpsOrder = other.anyKOpsOrder;
            this->kInstPref    = other.kInstPref;
            this->c_downscale  = other.c_downscale;
            this->skinnyN      = other.skinnyN;
            this->aliasMrSplit = other.aliasMrSplit;
        }
        return *this;
    }

    ~kernelInfo() { kernelInfo::deallocateKernelOpsArray(this->kOpsArr); }

    bool operator==(const kernelInfo& rhs) const
    {
        bool isKOpsArrEqual = true;
        if ((this->kOpsArr != nullptr) && (rhs.kOpsArr != nullptr)) {
            if (this->kOpsArrSize == rhs.kOpsArrSize) {
                for (std::size_t i = 0; i < this->kOpsArrSize; i++) {
                    if (this->kOpsArr[i] != rhs.kOpsArr[i]) {
                        isKOpsArrEqual = false;
                        break;
                    }
                }
            } else {
                isKOpsArrEqual = false;
            }
        }

        return ((this->mr == rhs.mr) && (this->nr == rhs.nr)
                && (this->term_fringe_nr == rhs.term_fringe_nr)
                && (this->k_unroll == rhs.k_unroll) && (this->kc == rhs.kc)
                && (this->prefetch_c_dist == rhs.prefetch_c_dist)
                && (this->alphaScalingType == rhs.alphaScalingType)
                && (this->betaScalingType == rhs.betaScalingType)
                && (this->mtag_a == rhs.mtag_a) && (this->mtag_b == rhs.mtag_b)
                && (this->genLtKrnlForAvailFullKrnl
                    == rhs.genLtKrnlForAvailFullKrnl)
                && (this->invokeRD == rhs.invokeRD)
                && (this->kOpsArrSize == rhs.kOpsArrSize) && isKOpsArrEqual
                && (this->anyKOpsOrder == rhs.anyKOpsOrder)
                && (this->kInstPref == rhs.kInstPref)
                && (this->c_downscale == rhs.c_downscale)
                && (this->skinnyN == rhs.skinnyN)
                && (this->aliasMrSplit == rhs.aliasMrSplit));
    }

    // TODO: Need to implement a subset function for kernelInfo

    static kernelOpsMetaData* allocateKernelOpsArray(std::size_t numKernelOps)
    {
        std::size_t        numElems = (numKernelOps > 0) ? numKernelOps : 1;
        kernelOpsMetaData* kOpsArr  = nullptr;
        kOpsArr                     = new kernelOpsMetaData[numElems];
        return kOpsArr;
    }

    static void deallocateKernelOpsArray(kernelOpsMetaData* kOpsArr)
    {
        if (kOpsArr != nullptr) {
            delete[] kOpsArr;
            kOpsArr = nullptr;
        }
    }
};

struct packKernelInfo
{
    md_t                  panel_dim;
    md_t                  k_factor;
    kernelInstrPreference kInstPref;
    DataType              src_type;
    DataType              dst_type;
    bool                  isColMajor;
    bool                  accColSum;

    packKernelInfo()
        : panel_dim(0)
        , k_factor(0)
        , kInstPref(kernelInstrPreference::none)
        , src_type(DataType::invalid)
        , dst_type(DataType::invalid)
        , isColMajor(false)
        , accColSum(false)
    {
    }

    packKernelInfo(md_t                  _panel_dim,
                   md_t                  _k_factor,
                   kernelInstrPreference _kInstPref,
                   DataType              _src_type   = DataType::invalid,
                   DataType              _dst_type   = DataType::invalid,
                   bool                  _isColMajor = false,
                   bool                  _accColSum  = false)
        : panel_dim(_panel_dim)
        , k_factor(_k_factor)
        , kInstPref(_kInstPref)
        , src_type(_src_type)
        , dst_type(_dst_type)
        , isColMajor(_isColMajor)
        , accColSum(_accColSum)
    {
    }

    ~packKernelInfo()                                    = default;
    packKernelInfo(const packKernelInfo&)                = default;
    packKernelInfo(packKernelInfo&&) noexcept            = default;
    packKernelInfo& operator=(const packKernelInfo&)     = default;
    packKernelInfo& operator=(packKernelInfo&&) noexcept = default;

    bool operator==(const packKernelInfo& rhs) const
    {
        return (panel_dim == rhs.panel_dim) && (k_factor == rhs.k_factor)
               && (kInstPref == rhs.kInstPref) && (src_type == rhs.src_type)
               && (dst_type == rhs.dst_type) && (isColMajor == rhs.isColMajor)
               && (accColSum == rhs.accColSum);
    }

    bool operator!=(const packKernelInfo& rhs) const { return !(*this == rhs); }
};

inline const packKernelInfo INVALID_PACK_KERNEL_INFO{};

// Quantized-GEMM Kernel Info
struct quantParamLayout
{
    ParamDim outerDim  = ParamDim::Invalid; // Scalar | PerM (A) | PerN (B)
    bool     perGroupK = false;             // ng values over K vs single value
    DataType storeDt =
        DataType::invalid; // f32|bf16 (sf); s8|s32 (zp); invalid => unused

    bool operator==(const quantParamLayout& r) const
    {
        return (outerDim == r.outerDim) && (perGroupK == r.perGroupK)
               && (storeDt == r.storeDt);
    }
    bool operator!=(const quantParamLayout& r) const { return !(*this == r); }
};

enum class opQuantMode : uint8_t
{
    ready, // consumed as-is (q/dq already done in prep, or none needed)
    dequantInKernel, // kernel dequantizes / applies group scales
    quantInKernel,   // kernel quantizes the operand
    // Kernel loads nibble-packed s4 and widens to s8 in-register before
    // dequantizing. Pre-kernel widening stays dequantInKernel, since there the
    // frame hands the kernel real s8.
    widenDequantInKernel,
};

struct opQuantInfo
{
    DataType src_type = DataType::invalid; // element type handed to the kernel
    DataType dst_type = DataType::invalid; // ACCUMULATOR type
    opQuantMode      mode = opQuantMode::ready;
    quantParamLayout scale;     // sf layout
    quantParamLayout zeroPoint; // zp layout (absent => symmetric)

    bool operator==(const opQuantInfo& r) const
    {
        return (src_type == r.src_type) && (dst_type == r.dst_type)
               && (mode == r.mode) && (scale == r.scale)
               && (zeroPoint == r.zeroPoint);
    }
    bool operator!=(const opQuantInfo& r) const { return !(*this == r); }
};

struct quantKernelInfo
{
    kernelInfo  base;   // Composition
    opQuantInfo aQuant; // A operand quant metadata
    opQuantInfo bQuant; // B operand quant metadata
    // NOTE: post-full-K ops stay in base.kOpsArr (NOT a separate list).

    quantKernelInfo()                                  = default;
    quantKernelInfo(const quantKernelInfo&)            = default;
    quantKernelInfo(quantKernelInfo&&)                 = default;
    quantKernelInfo& operator=(const quantKernelInfo&) = default;
    quantKernelInfo& operator=(quantKernelInfo&&)      = default;
    ~quantKernelInfo()                                 = default;

    bool operator==(const quantKernelInfo& r) const
    {
        return (base == r.base) && (aQuant == r.aQuant) && (bQuant == r.bQuant);
    }
    bool operator!=(const quantKernelInfo& r) const { return !(*this == r); }
};

} // namespace dlp::kernel_frame
