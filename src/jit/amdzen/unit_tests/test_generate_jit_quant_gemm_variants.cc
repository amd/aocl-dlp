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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <sstream>
#include <string>
#include <vector>

#include "cpu_utils/cpu_features.hh"
#include "jit/amdzen/bf16s4_gemm_generator.hh"
#include "jit/amdzen/s8_gemm_quant_generator.hh"
#include "jit_generator_tests_utils.hh"

using namespace amdzen::utils;
using namespace dlp::kernel_frame;
using amdzen::GEMMcodeGenerator::jitGEMMBF16S4;
using amdzen::GEMMcodeGenerator::jitGEMMQuant;

namespace {

// The variant grid the orchestrator actually generates, from the GEMM branch of
// gemm_quant_amdzen_generator.cc: MR walks 1..6 (mr==0 meaning the full MR=6
// kernel with mLoop), and NR walks nr*16 for nr in 0..4, where NR==0 is the
// masked fringe kernel. Keeping the grid identical to production is the point
// -- these are exactly the shapes that must survive any register-budget change.
constexpr int kMaxMR       = 6;
constexpr int kNRVariants  = 5; // NR in {0, 16, 32, 48, 64}
constexpr int kElemsPerReg = 16;

struct GeneratedCode
{
    dlp::jit::jitGeneratorError err  = dlp::jit::jitGeneratorError::error;
    std::size_t                 size = 0;
    std::vector<uint8_t>        bytes;
};

// Mirrors the s8s4 symmetric group-quant metadata that
// gemmQuantDEBackendUtils fills in: both operands retain s8 compute metadata,
// while bQuant.mode distinguishes compact nibble loads from pre-widened B.
// In-kernel bf16s4 widening uses the F32 nibble LUT (no GFNI). Neither
// operand carries a zero point, which reserves the +128 vec128 register.
quantGeneratorParams
makeS8S4Params(int MR, int nrIdx, opQuantMode bMode)
{
    generatorParams base(/*MR*/ 0, /*NR*/ 0, /*K_UNROLL*/ 4,
                         /*PREFETCH_C_DIST*/ 8, /*c_downscale*/ DLP_F32,
                         /*numMaskRegs*/ 1, /*useMask*/ false, /*mLoop*/ false,
                         /*is_k1*/ false, scalingType::generic,
                         scalingType::generic,
                         kernelInstrType::avx512_zmm_32_reg);

    quantGeneratorParams params(base);

    params.base.MR          = MR;
    params.base.mLoop       = (MR == kMaxMR);
    params.base.NR          = nrIdx * kElemsPerReg;
    params.base.useMask     = (nrIdx == 0);
    params.base.numMaskRegs = params.base.useMask ? 1 : 0;

    params.aQuant.src_type        = DataType::s8;
    params.aQuant.dst_type        = DataType::s32;
    params.aQuant.mode            = opQuantMode::dequantInKernel;
    params.aQuant.scale.storeDt   = DataType::f32;
    params.aQuant.scale.outerDim  = ParamDim::PerM;
    params.aQuant.scale.perGroupK = true;

    params.bQuant.src_type        = DataType::s8;
    params.bQuant.dst_type        = DataType::s32;
    params.bQuant.mode            = bMode;
    params.bQuant.scale.storeDt   = DataType::f32;
    params.bQuant.scale.outerDim  = ParamDim::PerGroup;
    params.bQuant.scale.perGroupK = true;

    return params;
}

GeneratedCode
generate(quantGeneratorParams& params)
{
    GeneratedCode out;

    jitGEMMQuant<kernelInstrType::avx512_zmm_32_reg> gen(JIT_KERNEL_SIZE);
    out.err = gen.generateKernel(params);
    if (out.err != dlp::jit::jitGeneratorError::success) {
        return out;
    }

    // AutoGrow may have relocated the buffer; ready() applies the pending
    // jump/branch fixups so getSize() matches what the orchestrator would run.
    gen.ready();
    out.size         = gen.getSize();
    const auto* code = gen.getCode();
    out.bytes.assign(code, code + out.size);
    return out;
}

// EVEX form of vgf2p8affineqb: 0x62, opcode map 0F3A in P0[2:0], opcode 0xCE.
// The legacy 0F 3A bytes are not present; the map lives in the prefix.
bool
containsGfniAffine(const std::vector<uint8_t>& bytes)
{
    if (bytes.size() < 5) {
        return false;
    }
    for (std::size_t i = 0; i + 5 <= bytes.size(); ++i) {
        if (bytes[i] == 0x62 && ((bytes[i + 1] & 0x07) == 0x03)
            && bytes[i + 4] == 0xCE) {
            return true;
        }
    }
    return false;
}

std::string
shapeName(int MR, int nrIdx)
{
    std::ostringstream os;
    os << "MR" << MR << "_NR" << (nrIdx * kElemsPerReg);
    if (nrIdx == 0) {
        os << "_masked";
    }
    return os.str();
}

class JitQuantGemmVariantsTest : public ::testing::Test
{
  protected:
    // Walks the production variant grid and asserts every shape generates.
    // generateKernel only encodes bytes, so this does not require a VNNI host.
    void sweepGrid(const std::string& label, opQuantMode bMode)
    {
        for (int MR = 1; MR <= kMaxMR; ++MR) {
            for (int nrIdx = 0; nrIdx < kNRVariants; ++nrIdx) {
                auto params = makeS8S4Params(MR, nrIdx, bMode);
                auto code   = generate(params);

                const std::string name = shapeName(MR, nrIdx);
                ASSERT_EQ(code.err, dlp::jit::jitGeneratorError::success)
                    << name << " failed to generate under " << label;
                EXPECT_GT(code.size, 0u) << name << " emitted no code";
            }
        }
    }
};

// The path in production today. Every shape must generate.
TEST_F(JitQuantGemmVariantsTest, AllShapesGenerateDequantInKernel)
{
    sweepGrid("bQuant.mode = dequantInKernel", opQuantMode::dequantInKernel);
}

// Reserving the vpmultishiftqb control costs one slot out of the A pool.
// This sweep proves every production shape still resolves.
TEST_F(JitQuantGemmVariantsTest, AllShapesGenerateWidenDequantInKernel)
{
    sweepGrid("bQuant.mode = widenDequantInKernel",
              opQuantMode::widenDequantInKernel);
}

// Widen mode replaces each plain B load with the GFNI placement sequence and
// appends the two-qword constant pool. Every shape must actually emit the
// affine.
TEST_F(JitQuantGemmVariantsTest, WidenModeEmitsGfniAffine)
{
    for (int MR = 1; MR <= kMaxMR; ++MR) {
        for (int nrIdx = 0; nrIdx < kNRVariants; ++nrIdx) {
            auto baseParams =
                makeS8S4Params(MR, nrIdx, opQuantMode::dequantInKernel);
            auto widenParams =
                makeS8S4Params(MR, nrIdx, opQuantMode::widenDequantInKernel);

            auto baseCode  = generate(baseParams);
            auto widenCode = generate(widenParams);

            const std::string name = shapeName(MR, nrIdx);
            ASSERT_EQ(baseCode.err, dlp::jit::jitGeneratorError::success)
                << name;
            ASSERT_EQ(widenCode.err, dlp::jit::jitGeneratorError::success)
                << name;
            EXPECT_GT(widenCode.size, baseCode.size)
                << name << " widen kernel is not larger than the plain B load";
            EXPECT_TRUE(containsGfniAffine(widenCode.bytes))
                << name << " widen kernel did not emit vgf2p8affineqb";
        }
    }
}

quantGeneratorParams
makeBf16S4Params(int MR, int nrIdx)
{
    auto params = makeS8S4Params(MR, nrIdx, opQuantMode::widenDequantInKernel);
    params.aQuant.src_type = DataType::bf16;
    params.aQuant.dst_type = DataType::bf16;
    params.aQuant.mode     = opQuantMode::ready;
    params.bQuant.src_type = DataType::s4;
    params.bQuant.dst_type = DataType::bf16;
    return params;
}

bfloat16
toBf16(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<bfloat16>(bits >> 16);
}

template<typename Gen>
class Bf16S4GeneratorTest : public ::testing::Test
{};

using Bf16S4Generators =
    ::testing::Types<jitGEMMBF16S4<kernelInstrType::avx512_zmm_32_reg>>;
TYPED_TEST_SUITE(Bf16S4GeneratorTest, Bf16S4Generators);

TYPED_TEST(Bf16S4GeneratorTest, InKernelWidenShapesGenerate)
{
    for (int MR = 1; MR <= kMaxMR; ++MR) {
        for (int nrIdx = 0; nrIdx < kNRVariants; ++nrIdx) {
            auto params = makeBf16S4Params(MR, nrIdx);

            TypeParam gen(JIT_KERNEL_SIZE);
            ASSERT_EQ(gen.generateKernel(params),
                      dlp::jit::jitGeneratorError::success)
                << shapeName(MR, nrIdx);
            gen.ready();
            EXPECT_GT(gen.getSize(), 0u) << shapeName(MR, nrIdx);
        }
    }
}

TYPED_TEST(Bf16S4GeneratorTest, InKernelWidenConvertsSignedNibbles)
{
    if (!dlp::cpu_utils::cpuFeaturesInstance().hasFeatures(
            { dlp::cpu_utils::isaFeature::avx512bf16,
              dlp::cpu_utils::isaFeature::avx512vbmi,
              dlp::cpu_utils::isaFeature::avx512vl })) {
        GTEST_SKIP() << "AVX512-BF16/VBMI/VL are required for compact-s4";
    }

    auto params = makeS8S4Params(
        /*MR=*/6, /*nrIdx=*/4, opQuantMode::widenDequantInKernel);
    params.base.K_UNROLL         = 1;
    params.base.PREFETCH_C_DIST  = 0;
    params.base.alphaScalingType = scalingType::one;
    params.base.betaScalingType  = scalingType::zero;
    params.base.mLoop            = false;
    params.aQuant.src_type       = DataType::bf16;
    params.aQuant.dst_type       = DataType::bf16;
    params.aQuant.mode           = opQuantMode::ready;
    params.bQuant.src_type       = DataType::s4;
    params.bQuant.dst_type       = DataType::bf16;

    TypeParam gen(JIT_KERNEL_SIZE);
    ASSERT_EQ(gen.generateKernel(params), dlp::jit::jitGeneratorError::success);
    gen.ready();
    {
        std::vector<uint8_t> bytes(gen.getCode(),
                                   gen.getCode() + gen.getSize());
        EXPECT_FALSE(containsGfniAffine(bytes))
            << "F32-table path must not emit vgf2p8affineqb";
    }

    // Exact BF16 encodings for 2.0f and 3.0f.
    std::array<bfloat16, 12>  a{};
    std::array<int8_t, 64>    b{};
    std::array<float, 6 * 64> c{};
    std::array<float, 64>     scales{};
    for (int i = 0; i < 6; ++i) {
        a[2 * i]     = 0x4000;
        a[2 * i + 1] = 0x4040;
    }

    // Reordered compact B stores each K-pair for one output column in one
    // byte: low nibble is k0, high nibble is k1.
    std::array<int8_t, 64> b0{};
    std::array<int8_t, 64> b1{};
    for (int j = 0; j < 64; ++j) {
        b0[j]     = static_cast<int8_t>((j % 16) - 8);
        b1[j]     = static_cast<int8_t>(7 - (j % 16));
        scales[j] = static_cast<float>(1 + (j % 4));
        b[j] =
            static_cast<int8_t>((static_cast<uint8_t>(b0[j]) & 0x0F)
                                | ((static_cast<uint8_t>(b1[j]) & 0x0F) << 4));
    }

    dlp_gemm_post_op_attr postOpsAttr{};
    dlp_gemm_pre_op_attr  preOpsAttr{};
    preOpsAttr.scale_factor      = scales.data();
    preOpsAttr.scale_factor_len  = scales.size();
    preOpsAttr.scale_factor_type = DLP_F32;
    preOpsAttr.group_size        = 2;
    preOpsAttr.pre_op_ld         = 64;

    float                    alpha = 1.0f;
    float                    beta  = 0.0f;
    dlp::kernels::gemmParams kernelParams(
        a.data(), b.data(), c.data(), /*m=*/6, /*n=*/64, /*k=*/2,
        /*rs_a=*/2, /*cs_a=*/2, /*ps_a=*/2,
        /*rs_b=*/64, /*cs_b=*/1, /*ps_b=*/0,
        /*rs_c=*/64, /*cs_c=*/1, &alpha, &beta, nullptr, &postOpsAttr, nullptr,
        &preOpsAttr);
    kernelParams.nIter   = 1;
    kernelParams.kIterBP = 1;

    auto kernel = reinterpret_cast<jit_kernel>(
        const_cast<void*>(static_cast<const void*>(gen.getCode())));
    kernel(&kernelParams);

    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 64; ++j) {
            EXPECT_FLOAT_EQ(c[i * 64 + j],
                            scales[j]
                                * (2.0f * static_cast<float>(b0[j])
                                   + 3.0f * static_cast<float>(b1[j])))
                << "row " << i << ", column " << j;
        }
    }

    // Repeat the same vector-scale case with BF16 scale storage.
    const std::array<bfloat16, 4> scaleBits{ 0x3F80, 0x4000, 0x4040, 0x4080 };
    std::array<bfloat16, 64>      bf16Scales{};
    for (int j = 0; j < 64; ++j) {
        bf16Scales[j] = scaleBits[j % scaleBits.size()];
    }

    auto bf16Params                 = params;
    bf16Params.bQuant.scale.storeDt = DataType::bf16;
    TypeParam bf16Gen(JIT_KERNEL_SIZE);
    ASSERT_EQ(bf16Gen.generateKernel(bf16Params),
              dlp::jit::jitGeneratorError::success);
    bf16Gen.ready();

    std::fill(c.begin(), c.end(), 0.0f);
    preOpsAttr.scale_factor      = bf16Scales.data();
    preOpsAttr.scale_factor_type = DLP_BF16;
    dlp::kernels::gemmParams bf16KernelParams(
        a.data(), b.data(), c.data(), /*m=*/6, /*n=*/64, /*k=*/2,
        /*rs_a=*/2, /*cs_a=*/2, /*ps_a=*/2,
        /*rs_b=*/64, /*cs_b=*/1, /*ps_b=*/0,
        /*rs_c=*/64, /*cs_c=*/1, &alpha, &beta, nullptr, &postOpsAttr, nullptr,
        &preOpsAttr);
    bf16KernelParams.nIter   = 1;
    bf16KernelParams.kIterBP = 1;

    auto bf16Kernel = reinterpret_cast<jit_kernel>(
        const_cast<void*>(static_cast<const void*>(bf16Gen.getCode())));
    bf16Kernel(&bf16KernelParams);

    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 64; ++j) {
            EXPECT_FLOAT_EQ(c[i * 64 + j],
                            scales[j]
                                * (2.0f * static_cast<float>(b0[j])
                                   + 3.0f * static_cast<float>(b1[j])))
                << "BF16 scale, row " << i << ", column " << j;
        }
    }
}

TYPED_TEST(Bf16S4GeneratorTest, InKernelWidenAdvancesGroupScales)
{
    if (!dlp::cpu_utils::cpuFeaturesInstance().hasFeatures(
            { dlp::cpu_utils::isaFeature::avx512bf16,
              dlp::cpu_utils::isaFeature::avx512vbmi,
              dlp::cpu_utils::isaFeature::avx512vl })) {
        GTEST_SKIP() << "AVX512-BF16/VBMI/VL are required for compact-s4";
    }

    auto params = makeS8S4Params(
        /*MR=*/1, /*nrIdx=*/1, opQuantMode::widenDequantInKernel);
    params.base.K_UNROLL         = 1;
    params.base.PREFETCH_C_DIST  = 0;
    params.base.alphaScalingType = scalingType::one;
    params.base.betaScalingType  = scalingType::zero;
    params.base.mLoop            = false;
    params.aQuant.src_type       = DataType::bf16;
    params.aQuant.dst_type       = DataType::bf16;
    params.aQuant.mode           = opQuantMode::ready;
    params.bQuant.src_type       = DataType::s4;
    params.bQuant.dst_type       = DataType::bf16;

    TypeParam gen(JIT_KERNEL_SIZE);
    ASSERT_EQ(gen.generateKernel(params), dlp::jit::jitGeneratorError::success);
    gen.ready();

    // A = [2, 3, 4, 5], split into two K-groups of size two.
    std::array<bfloat16, 4> a{ 0x4000, 0x4040, 0x4080, 0x40A0 };
    std::array<int8_t, 32>  b{};
    std::array<float, 16>   c{};
    std::array<float, 32>   scales{};
    std::array<int8_t, 16>  b0{}, b1{}, b2{}, b3{};

    for (int j = 0; j < 16; ++j) {
        b0[j] = static_cast<int8_t>((j % 8) - 4);
        b1[j] = static_cast<int8_t>(3 - (j % 8));
        b2[j] = static_cast<int8_t>((j % 6) - 3);
        b3[j] = static_cast<int8_t>(2 - (j % 6));
        b[j] =
            static_cast<int8_t>((static_cast<uint8_t>(b0[j]) & 0x0F)
                                | ((static_cast<uint8_t>(b1[j]) & 0x0F) << 4));
        b[16 + j] =
            static_cast<int8_t>((static_cast<uint8_t>(b2[j]) & 0x0F)
                                | ((static_cast<uint8_t>(b3[j]) & 0x0F) << 4));
        scales[j]      = 2.0f;
        scales[16 + j] = 4.0f;
    }

    dlp_gemm_post_op_attr postOpsAttr{};
    dlp_gemm_pre_op_attr  preOpsAttr{};
    preOpsAttr.scale_factor      = scales.data();
    preOpsAttr.scale_factor_len  = scales.size();
    preOpsAttr.scale_factor_type = DLP_F32;
    preOpsAttr.group_size        = 2;
    preOpsAttr.pre_op_ld         = 16;

    float                    alpha = 1.0f;
    float                    beta  = 0.0f;
    dlp::kernels::gemmParams kernelParams(
        a.data(), b.data(), c.data(), /*m=*/1, /*n=*/16, /*k=*/4,
        /*rs_a=*/4, /*cs_a=*/2, /*ps_a=*/4,
        /*rs_b=*/16, /*cs_b=*/1, /*ps_b=*/0,
        /*rs_c=*/16, /*cs_c=*/1, &alpha, &beta, nullptr, &postOpsAttr, nullptr,
        &preOpsAttr);
    kernelParams.nIter       = 2;
    kernelParams.kIterAP     = 1;
    kernelParams.kIterAPLast = 1;

    auto kernel = reinterpret_cast<jit_kernel>(
        const_cast<void*>(static_cast<const void*>(gen.getCode())));
    kernel(&kernelParams);

    for (int j = 0; j < 16; ++j) {
        const float expected = 2.0f * (2.0f * b0[j] + 3.0f * b1[j])
                               + 4.0f * (4.0f * b2[j] + 5.0f * b3[j]);
        EXPECT_FLOAT_EQ(c[j], expected) << "column " << j;
    }
}

TYPED_TEST(Bf16S4GeneratorTest, ScaleOuterDimensions)
{
    if (!dlp::cpu_utils::cpuFeaturesInstance().hasFeatures(
            { dlp::cpu_utils::isaFeature::avx512bf16,
              dlp::cpu_utils::isaFeature::avx512vbmi,
              dlp::cpu_utils::isaFeature::avx512vl })) {
        GTEST_SKIP() << "AVX512-BF16/VBMI/VL are required for compact-s4";
    }

    std::array<bfloat16, 2> a{ 0x4000, 0x4040 };
    std::array<int8_t, 16>  b{};
    std::array<int8_t, 16>  b0{}, b1{};
    for (int j = 0; j < 16; ++j) {
        b0[j] = static_cast<int8_t>((j % 8) - 4);
        b1[j] = static_cast<int8_t>(3 - (j % 8));
        b[j] =
            static_cast<int8_t>((static_cast<uint8_t>(b0[j]) & 0x0F)
                                | ((static_cast<uint8_t>(b1[j]) & 0x0F) << 4));
    }

    auto run = [&](ParamDim outerDim, DataType scaleType, void* scaleData,
                   DLP_TYPE runtimeScaleType, md_t scaleLen, md_t columnOffset,
                   const std::array<float, 16>& expectedScales) {
        auto params = makeS8S4Params(
            /*MR=*/1, /*nrIdx=*/1, opQuantMode::widenDequantInKernel);
        params.base.K_UNROLL         = 1;
        params.base.PREFETCH_C_DIST  = 0;
        params.base.alphaScalingType = scalingType::one;
        params.base.betaScalingType  = scalingType::zero;
        params.base.mLoop            = false;
        params.aQuant.src_type       = DataType::bf16;
        params.aQuant.dst_type       = DataType::bf16;
        params.aQuant.mode           = opQuantMode::ready;
        params.bQuant.src_type       = DataType::s4;
        params.bQuant.dst_type       = DataType::bf16;
        params.bQuant.scale.outerDim = outerDim;
        params.bQuant.scale.storeDt  = scaleType;

        TypeParam gen(JIT_KERNEL_SIZE);
        ASSERT_EQ(gen.generateKernel(params),
                  dlp::jit::jitGeneratorError::success);
        gen.ready();

        std::array<float, 16> c{};
        dlp_gemm_post_op_attr postOpsAttr{};
        dlp_gemm_pre_op_attr  preOpsAttr{};
        preOpsAttr.scale_factor      = scaleData;
        preOpsAttr.scale_factor_len  = scaleLen;
        preOpsAttr.scale_factor_type = runtimeScaleType;
        preOpsAttr.pre_op_b_j        = columnOffset;
        preOpsAttr.group_size        = 2;
        preOpsAttr.pre_op_ld         = scaleLen;

        float                    alpha = 1.0f;
        float                    beta  = 0.0f;
        dlp::kernels::gemmParams kernelParams(
            a.data(), b.data(), c.data(), /*m=*/1, /*n=*/16, /*k=*/2,
            /*rs_a=*/2, /*cs_a=*/2, /*ps_a=*/2,
            /*rs_b=*/16, /*cs_b=*/1, /*ps_b=*/0,
            /*rs_c=*/16, /*cs_c=*/1, &alpha, &beta, nullptr, &postOpsAttr,
            nullptr, &preOpsAttr);
        kernelParams.nIter   = 1;
        kernelParams.kIterBP = 1;

        auto kernel = reinterpret_cast<jit_kernel>(
            const_cast<void*>(static_cast<const void*>(gen.getCode())));
        kernel(&kernelParams);

        for (int j = 0; j < 16; ++j) {
            EXPECT_FLOAT_EQ(c[j], expectedScales[j]
                                      * (2.0f * static_cast<float>(b0[j])
                                         + 3.0f * static_cast<float>(b1[j])))
                << "column " << j;
        }
    };

    bfloat16              scalarScale = 0x4000; // 2.0f
    std::array<float, 16> scalarExpected{};
    scalarExpected.fill(2.0f);
    run(ParamDim::Scalar, DataType::bf16, &scalarScale, DLP_BF16, 1, 0,
        scalarExpected);

    std::array<float, 19> perNScales{};
    std::array<float, 16> perNExpected{};
    for (int j = 0; j < 19; ++j) {
        perNScales[j] = static_cast<float>(1 + (j % 4));
    }
    std::copy_n(perNScales.begin() + 3, 16, perNExpected.begin());
    run(ParamDim::PerN, DataType::f32, perNScales.data(), DLP_F32,
        perNScales.size(), 3, perNExpected);
}

// A full 6x64 tile keeps the per-group bank on the stack in the lookup-table
// kernel. k = 5 with group size 2 gives three groups, the last holding only
// the odd K element, so this covers the short last group and the remainder.
TYPED_TEST(Bf16S4GeneratorTest, MultiGroupFullTileOddK)
{
    if (!dlp::cpu_utils::cpuFeaturesInstance().hasFeatures(
            { dlp::cpu_utils::isaFeature::avx512bf16,
              dlp::cpu_utils::isaFeature::avx512vbmi,
              dlp::cpu_utils::isaFeature::avx512vl })) {
        GTEST_SKIP() << "AVX512-BF16/VBMI/VL are required for compact-s4";
    }

    constexpr int M = 6, N = 64, K = 5, G = 3;

    auto params                  = makeBf16S4Params(/*MR=*/M, /*nrIdx=*/4);
    params.base.K_UNROLL         = 1;
    params.base.PREFETCH_C_DIST  = 0;
    params.base.alphaScalingType = scalingType::one;
    params.base.betaScalingType  = scalingType::zero;
    params.base.mLoop            = false;

    TypeParam gen(JIT_KERNEL_SIZE);
    ASSERT_EQ(gen.generateKernel(params), dlp::jit::jitGeneratorError::success);
    gen.ready();

    std::array<bfloat16, M * K>         a{};
    std::array<int8_t, N * K>           q{};
    std::array<int8_t, N*((K + 1) / 2)> b{};
    std::array<float, G * N>            scales{};
    std::array<float, M * N>            c{};

    for (int i = 0; i < M; ++i) {
        for (int l = 0; l < K; ++l) {
            a[i * K + l] = toBf16(static_cast<float>(((i + 2 * l) % 7) - 3));
        }
    }
    for (int l = 0; l < K; ++l) {
        for (int j = 0; j < N; ++j) {
            q[l * N + j] = static_cast<int8_t>(((3 * j + 5 * l) % 16) - 8);
        }
    }
    // One byte per column per K-pair: low nibble k0, high nibble k1. The odd
    // last K leaves the high nibble at 0, as the reorder pads it.
    for (int p = 0; p < (K + 1) / 2; ++p) {
        for (int j = 0; j < N; ++j) {
            const uint8_t lo = static_cast<uint8_t>(q[(2 * p) * N + j]) & 0x0F;
            const uint8_t hi =
                (2 * p + 1 < K)
                    ? (static_cast<uint8_t>(q[(2 * p + 1) * N + j]) & 0x0F)
                    : 0;
            b[p * N + j] = static_cast<int8_t>(lo | (hi << 4));
        }
    }
    for (int g = 0; g < G; ++g) {
        for (int j = 0; j < N; ++j) {
            scales[g * N + j] =
                static_cast<float>(1 + ((j + g) % 4)) * (g == 1 ? 0.5f : 1.0f);
        }
    }

    dlp_gemm_post_op_attr postOpsAttr{};
    dlp_gemm_pre_op_attr  preOpsAttr{};
    preOpsAttr.scale_factor      = scales.data();
    preOpsAttr.scale_factor_len  = scales.size();
    preOpsAttr.scale_factor_type = DLP_F32;
    preOpsAttr.group_size        = 2;
    preOpsAttr.pre_op_ld         = N;

    float                    alpha = 1.0f;
    float                    beta  = 0.0f;
    dlp::kernels::gemmParams kernelParams(
        a.data(), b.data(), c.data(), /*m=*/M, /*n=*/N, /*k=*/K,
        /*rs_a=*/K, /*cs_a=*/2, /*ps_a=*/M * K,
        /*rs_b=*/N, /*cs_b=*/1, /*ps_b=*/0,
        /*rs_c=*/N, /*cs_c=*/1, &alpha, &beta, nullptr, &postOpsAttr, nullptr,
        &preOpsAttr);
    kernelParams.nIter       = G;
    kernelParams.nLeft       = 0;
    kernelParams.kIterAP     = 1;
    kernelParams.kIterAPLast = 0;
    kernelParams.kLeftRem    = 1;

    auto kernel = reinterpret_cast<jit_kernel>(
        const_cast<void*>(static_cast<const void*>(gen.getCode())));
    kernel(&kernelParams);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float expected = 0.0f;
            for (int l = 0; l < K; ++l) {
                const float av = static_cast<float>(((i + 2 * l) % 7) - 3);
                expected += av * q[l * N + j] * scales[(l / 2) * N + j];
            }
            EXPECT_FLOAT_EQ(c[i * N + j], expected)
                << "row " << i << ", column " << j;
        }
    }
}

// The lookup-table kernel accepts every scale layout on the full production
// grid, including the per-group bank in registers or on the stack.

} // namespace
