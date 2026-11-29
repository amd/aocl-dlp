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

// ============================================================================
// INCLUDES AND DEPENDENCIES
// ============================================================================

#include "adaptors/dlp/ual_dlp.hh"
#include "adaptors/dlp/ual_plan_dlp.hh"
#include "classic/aocl_bf16_type.h"
#include "framework/allocator.hh"
#include "framework/operation.hh"
#include "framework/ual.hh"
#include "framework/ual_factory.hh"
#include "framework/ual_plan.hh"
#include "framework/utils/arg_parser.hh"
#include "framework/utils/yaml_parser.hh"
#include "test_config.hh"
#include "utils/conversion_utils.hh"
#include "utils/matrix_conversion_utils.hh"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace dlp::testing::utils;
using namespace dlp::testing::framework;
using namespace dlp::testing::framework::postops;
using dlp::testing::classic::DlpUalPlan;
using dlp::testing::classic::UalDlp;

constexpr size_t MAX_CONFIGS_PER_TEST_SET = 50000;
constexpr size_t MAX_MISMATCHES           = 10;

bool
isExpectedTuningRejection(dlp_clsc_err_t error_code)
{
    return error_code == DLP_CLSC_INVALID_BLOCK_PARAMS
           || error_code == DLP_CLSC_INVALID_SUP_THRESHOLDS
           || error_code == DLP_CLSC_INVALID_JIT_KERNEL
           || error_code == DLP_CLSC_INVALID_KERNEL;
}

// ============================================================================
// GLOBAL TEST CONFIGURATION
// ============================================================================

/**
 * @brief Global test configuration for UAL backend selection
 *
 * This structure holds the UAL types to be used for testing throughout
 * the entire test run. It's initialized once in main() from command-line
 * arguments and remains constant for all tests.
 */
struct TestGlobalConfig
{
    UALType ual_test_type = UALType::DLP; ///< UAL implementation under test
    UALType ual_ref_type  = UALType::REF; ///< UAL reference implementation

    void print() const
    {
        std::cout << "Test Configuration:\n";
        std::cout << "  UAL Under Test: "
                  << IUal::UALTypeToString(ual_test_type) << "\n";
        std::cout << "  UAL Reference:  " << IUal::UALTypeToString(ual_ref_type)
                  << "\n";
    }

    /// Convert UALType to string
    static std::string toString(UALType type)
    {
        return IUal::UALTypeToString(type);
    }
};

// Global instance (initialized in main())
static TestGlobalConfig g_test_config;

// Global verbosity level (initialized in main() from command-line arguments)
static VerbosityLevel g_verbosity_level = VerbosityLevel::SILENT;

// ============================================================================
// GLOBAL CONFIGURATION VARIABLES
// ============================================================================

// Global variable to store configurable YAML file paths
// These can be set via command line arguments (one or more -f/--file flags)
// or default to the single built-in config file.
static std::vector<std::string> g_yaml_config_files = {
    TEST_CONFIG_DIR "/gemm_test_config.yaml"
};

// Helper to derive a sanitized, GoogleTest-safe identifier from a YAML file
// path (uses the file stem, replacing any non-alphanumeric characters with
// underscores). Used to keep test names unique across multiple YAML files.
static std::string
sanitizeFileStem(const std::string& yaml_file)
{
    std::string stem = std::filesystem::path(yaml_file).stem().string();
    for (char& c : stem) {
        if (!std::isalnum(static_cast<unsigned char>(c))) {
            c = '_';
        }
    }
    if (stem.empty()) {
        stem = "file";
    }
    return stem;
}

// ============================================================================
// CONFIGURATION STRUCTURES AND TYPES
// ============================================================================

// Configuration structure for YAML-driven tests
struct GemmTestConfig
{
    std::string name   = "";
    MatrixType  a_type = MatrixType::f32, b_type = MatrixType::f32,
               c_type = MatrixType::f32, acc_type = MatrixType::f32;
    MatrixLayout storage_format = MatrixLayout::ROW_MAJOR;
    md_t         m = 0, n = 0, k = 0;
    md_t         lda = 0, ldb = 0, ldc = 0;
    double       alpha = 1.0, beta = 0.0;
    bool         transA = false, transB = false;
    bool         reorderA = false, reorderB = false;
    bool         packA = false, packB = false;
    std::shared_ptr<std::vector<std::unique_ptr<IOperationParam>>>
                                     post_op_params;
    std::shared_ptr<AQuantParam>     a_quant_param;
    std::shared_ptr<WOQParam>        woq_param;
    std::shared_ptr<GroupScaleParam> group_scale_param;
    bool                             has_postops = false;

    // Optional fill_value configuration
    bool        has_fill_value         = false;
    double      fill_lb                = -5.0;
    double      fill_ub                = 5.0;
    std::string fill_dist              = "uniform";
    bool        force_int_distribution = true;

    // Optional fill_pattern configuration
    bool                           has_fill_pattern = false;
    std::vector<MatrixFillPattern> fill_patterns;

    // Optional tolerance configuration
    bool   has_tolerances     = false;
    double tolerance_relative = -1.0; // -1 means use default
    double tolerance_absolute = -1.0; // -1 means use default

    // Optional NaN-equality opt-in for deliberate NaN-propagation tests.
    // Default (false) treats a NaN in the output as a mismatch.
    bool treat_nan_equal = false;

    // Optional blocking tuning knobs (0 = library default). Fed to both the
    // reorder path and the DLP GEMM so they agree on block sizes.
    bool has_blocking = false;
    md_t blk_MR = 0, blk_NR = 0, blk_MC = 0, blk_NC = 0, blk_KC = 0;

    // Optional SUP thresholds (-1 = library default).
    bool has_sup_thresholds = false;
    md_t sup_MT = -1, sup_NT = -1, sup_KT = -1;

    // Optional GEMM hints (0 = no hint).
    bool has_gemm_hints = false;
    md_t m_hint = 0, nt_hint = 0;

    // Default constructor (required by GoogleTest)
    GemmTestConfig() = default;

    // Constructor for easy initialization
    GemmTestConfig(
        const std::string& test_name,
        MatrixType         a_type_,
        MatrixType         b_type_,
        MatrixType         c_type_,
        MatrixType         acc_type_,
        MatrixLayout       storage_format_,
        md_t               m_,
        md_t               n_,
        md_t               k_,
        md_t               lda_,
        md_t               ldb_,
        md_t               ldc_,
        double             alpha_,
        double             beta_,
        bool               transA_,
        bool               transB_,
        bool               reorderA_,
        bool               reorderB_,
        bool               packA_,
        bool               packB_,
        std::shared_ptr<std::vector<std::unique_ptr<IOperationParam>>>
                                         post_op_params_    = nullptr,
        std::shared_ptr<AQuantParam>     a_quant_param_     = nullptr,
        std::shared_ptr<WOQParam>        woq_param_         = nullptr,
        std::shared_ptr<GroupScaleParam> group_scale_param_ = nullptr)
        : name(test_name)
        , a_type(a_type_)
        , b_type(b_type_)
        , c_type(c_type_)
        , acc_type(acc_type_)
        , storage_format(storage_format_)
        , m(m_)
        , n(n_)
        , k(k_)
        , lda(lda_)
        , ldb(ldb_)
        , ldc(ldc_)
        , alpha(alpha_)
        , beta(beta_)
        , transA(transA_)
        , transB(transB_)
        , reorderA(reorderA_)
        , reorderB(reorderB_)
        , packA(packA_)
        , packB(packB_)
        , post_op_params(std::move(post_op_params_))
        , a_quant_param(std::move(a_quant_param_))
        , woq_param(std::move(woq_param_))
        , group_scale_param(std::move(group_scale_param_))
        , has_postops(false) //
    {
        // Check if post-ops actually contain operations (not just non-null
        // pointers) This handles the cartesian product case where empty
        // post-ops are created
        has_postops = post_op_params && !post_op_params->empty();
    }

    // Equality operator for Google Test
    bool operator==(const GemmTestConfig& other) const
    {
        return name == other.name && m == other.m && n == other.n
               && k == other.k && lda == other.lda && ldb == other.ldb
               && ldc == other.ldc && alpha == other.alpha && beta == other.beta
               && transA == other.transA && transB == other.transB
               && reorderA == other.reorderA && reorderB == other.reorderB
               && packA == other.packA && packB == other.packB
               && has_postops == other.has_postops
               && post_op_params == other.post_op_params;
    }
};

// ============================================================================
// HELPER FUNCTIONS - VALIDATION
// ============================================================================

bool
check_valid_params(const GemmTestConfig& config)
{
    // This function follows the exact logic from AOCL_DLP_GEMM_CHECK macro in
    // aocl_dlp_gemm_check.h with additional handling for reordered matrices
    // (which have custom memory layouts)
    bool col_stored = (config.storage_format == MatrixLayout::COLUMN_MAJOR);
    bool row_stored = (config.storage_format == MatrixLayout::ROW_MAJOR);

    bool nota = !config.transA; // not transposed A
    bool notb = !config.transB; // not transposed B
    bool ta   = config.transA;  // transposed A
    bool tb   = config.transB;  // transposed B

    md_t m = config.m;
    md_t n = config.n;
    md_t k = config.k;

    // Check basic dimensions - must be positive (same as macro: m <= 0, n <= 0,
    // k <= 0)
    if (m <= 0) {
        return false; // info = 4 in macro
    }
    if (n <= 0) {
        return false; // info = 5 in macro
    }
    if (k <= 0) {
        return false; // info = 6 in macro
    }

    // Column Major API support checks
    if (col_stored) {
        switch (config.a_type) {
            // u8 api does not support column major
            case MatrixType::u8:
                return false;

            // s8s8 api supports column major without post-ops
            case MatrixType::s8:
                if (config.has_postops)
                    return false;
                break;

            case MatrixType::f32:
            case MatrixType::bf16:
                break;

            // Add cases for other data types as needed
            default:
                break;
        }
    }

    // Physical matrix dimensions
    md_t a_rows = ta ? k : m;
    md_t a_cols = ta ? m : k;
    md_t b_rows = tb ? n : k;
    md_t b_cols = tb ? k : n;
    // LD = -1 means not specified in YAML; compute from dimensions.
    // Row-major: LD = cols, Col-major: LD = rows.
    md_t lda = config.lda;
    md_t ldb = config.ldb;
    md_t ldc = config.ldc;

    if (lda == -1) {
        lda = row_stored ? a_cols : a_rows;
    }
    if (ldb == -1) {
        ldb = row_stored ? b_cols : b_rows;
    }
    if (ldc == -1) {
        ldc = row_stored ? n : m;
    }

    // Validate leading dimensions

    // Leading dimension checks for matrix A (info = 9 in macro)
    // Skip leading dimension checks for reordered matrices as they have custom
    // layouts
    if (!config.reorderA) {
        if (row_stored && ((nota && (lda < k)) || (ta && (lda < m)))) {
            return false;
        }
        if (col_stored && ((nota && (lda < m)) || (ta && (lda < k)))) {
            return false;
        }
    } else {
        return false;
    }

    // Leading dimension checks for matrix B (info = 12 in macro)
    // Skip leading dimension checks for reordered matrices as they have custom
    // layouts
    if (!config.reorderB) {
        if (row_stored && ((notb && (ldb < n)) || (tb && (ldb < k)))) {
            return false;
        }
        if (col_stored && ((notb && (ldb < k)) || (tb && (ldb < n)))) {
            return false;
        }
    } else {
        if (row_stored) {
            if (notb && (ldb < n)) {
                return false;
            }
            if (tb && (ldb < k)) {
                return false;
            }
        } else {
            return false;
        }
    }

    // Leading dimension checks for matrix C (info = 16 in macro)
    // Matrix C is never reordered, so always check
    if (row_stored && (ldc < n)) {
        return false;
    }
    if (col_stored && (ldc < m)) {
        return false;
    }

    // group_size conditions:
    // 1. group_size must be less than or equal to k.
    // 2. group_size = 0 is valid and implies one group over full k.
    // 3. group_size < 0 (-ve) is invalid.
    if (config.group_scale_param) {
        md_t gs = config.group_scale_param->getGroupSize();
        if ((gs > k) || (gs < 0)) {
            return false;
        }
    }
    if (config.woq_param) {
        md_t gs = config.woq_param->getGroupSize();
        if ((gs > k) || (gs < 0)) {
            return false;
        }
        // API requires even group_size unless it is 0 (full K) or equals K.
        if ((gs != 0) && (gs != k) && (gs % 2 != 0)) {
            return false;
        }
    }

    return true;
}

// ============================================================================
// HELPER FUNCTIONS - PRINTING AND OUTPUT
// ============================================================================

// Helper function to print detailed configuration parameters
std::string
printConfigDetails(const GemmTestConfig& config)
{
    std::ostringstream details;
    details << "\n=== GEMM Test Configuration Details ===\n";
    details << "Test Name: " << config.name << "\n";
    details << "Matrix Dimensions: M=" << config.m << ", N=" << config.n
            << ", K=" << config.k << "\n";
    details << "Data Types: A=" << config.a_type << ", B=" << config.b_type
            << ", C=" << config.c_type << ", ACC=" << config.acc_type << "\n";
    details << "Storage Format: " << config.storage_format << "\n";
    details << "Transposition: transA=" << (config.transA ? "true" : "false")
            << ", transB=" << (config.transB ? "true" : "false") << "\n";
    details << "Leading Dimensions: lda=" << config.lda
            << ", ldb=" << config.ldb << ", ldc=" << config.ldc << "\n";
    details << "Alpha/Beta: alpha=" << config.alpha << ", beta=" << config.beta
            << "\n";
    details << "Reordering: reorderA=" << (config.reorderA ? "true" : "false")
            << ", reorderB=" << (config.reorderB ? "true" : "false") << "\n";
    details << "Packing: packA=" << (config.packA ? "true" : "false")
            << ", packB=" << (config.packB ? "true" : "false") << "\n";
    details << "PostOps: has_postops="
            << (config.has_postops ? "true" : "false");
    if (config.has_postops && config.post_op_params) {
        details << ", PostOp count=" << config.post_op_params->size();
    }
    details << "\n";

    // Calculate effective matrix dimensions after transposition
    md_t a_rows = config.transA ? config.k : config.m;
    md_t a_cols = config.transA ? config.m : config.k;
    md_t b_rows = config.transB ? config.n : config.k;
    md_t b_cols = config.transB ? config.k : config.n;

    details << "Effective Matrix Sizes:\n";
    details << "  Matrix A: " << a_rows << "x" << a_cols
            << (config.transA ? " (transposed)" : " (not transposed)") << "\n";
    details << "  Matrix B: " << b_rows << "x" << b_cols
            << (config.transB ? " (transposed)" : " (not transposed)") << "\n";
    details << "  Matrix C: " << config.m << "x" << config.n
            << " (never transposed)\n";
    details << "========================================\n";

    return details.str();
}

// Custom printer for better test output
void
PrintTo(const GemmTestConfig& config, std::ostream* os)
{
    *os << config.name << "_(" << config.m << "x" << config.n << "x"
        << config.k;
    if (config.transA || config.transB) {
        *os << "_trans" << (config.transA ? "A" : "")
            << (config.transB ? "B" : "");
    }
    if (config.storage_format == MatrixLayout::COLUMN_MAJOR) {
        *os << "_colMajor";
    } else {
        *os << "_rowMajor";
    }
    if (config.reorderA || config.reorderB) {
        *os << "_reorder" << (config.reorderA ? "A" : "")
            << (config.reorderB ? "B" : "");
    }
    if (config.has_postops) {
        *os << "_withPostOps";
    }
    *os << ")";
}

// Custom Google Test printer for Matrix class - delegates to
// Matrix::printToStream
void
PrintTo(const Matrix& matrix, std::ostream* os)
{
    // Delegate to the unified Matrix printing implementation
    // Use BASIC verbosity level for GoogleTest (shows metadata + small
    // matrices)
    matrix.printToStream(*os, VerbosityLevel::BASIC);
}

// ============================================================================
// HELPER FUNCTIONS - POSTOPS UTILITIES
// ============================================================================

// Helper function to extract operation names from PostOps
std::string
extractPostOpsDescription(
    const std::vector<std::unique_ptr<IOperationParam>>& params)
{
    if (params.empty()) {
        return "";
    }

    std::ostringstream       postops_desc;
    std::vector<std::string> op_names;

    for (const auto& param : params) {
        switch (param->getType()) {
            case OperationType::ElementWise: {
                const auto& ew_param =
                    static_cast<const ElementWiseParam&>(*param);
                std::string op_name;
                switch (ew_param.getOperation()) {
                    case ElementWiseOperation::Relu:
                        op_name = "Relu";
                        break;
                    case ElementWiseOperation::Prelu:
                        op_name = "Prelu";
                        break;
                    case ElementWiseOperation::Gelu_Tanh:
                        op_name = "GeluTanh";
                        break;
                    case ElementWiseOperation::Gelu_Erf:
                        op_name = "GeluErf";
                        break;
                    case ElementWiseOperation::Clip:
                        op_name = "Clip";
                        break;
                    case ElementWiseOperation::Swish:
                        op_name = "Swish";
                        break;
                    case ElementWiseOperation::Tanh:
                        op_name = "Tanh";
                        break;
                    case ElementWiseOperation::Sigmoid:
                        op_name = "Sigmoid";
                        break;
                    case ElementWiseOperation::Mish:
                        op_name = "Mish";
                        break;
                    default:
                        op_name = "UnknownEltwise";
                        break;
                }
                op_names.push_back(op_name);
                break;
            }
            case OperationType::Bias:
                op_names.push_back("Bias");
                break;
            case OperationType::MatAdd:
                op_names.push_back("MatAdd");
                break;
            case OperationType::MatMul:
                op_names.push_back("MatMul");
                break;
            case OperationType::Scale:
                op_names.push_back("Scale");
                break;
            case OperationType::GLU: {
                const auto& glu_param = static_cast<const GluParam&>(*param);
                std::string op_name;
                switch (glu_param.getOperation()) {
                    case GluOperation::GatedSwiglu:
                        op_name = "GLU_GATED_SWIGLU";
                        break;
                    case GluOperation::GatedSwigluAndMul:
                        op_name = "GLU_GATED_SWIGLU_AND_MUL";
                        break;
                    default:
                        op_name = "UnknownGlu";
                        break;
                }
                op_names.push_back(op_name);
                break;
            }
            case OperationType::A_Quant:
                op_names.push_back("A_Quant");
                break;
            case OperationType::WOQ:
                op_names.push_back("WOQ");
                break;
            case OperationType::GroupScale:
                op_names.push_back("GroupScale");
                break;
            default:
                op_names.push_back("UnknownOp");
                break;
        }
    }

    if (!op_names.empty()) {
        postops_desc << "_PostOps";
        for (std::size_t i = 0; i < op_names.size(); ++i) {
            postops_desc << "_" << op_names[i];
        }
    }

    return postops_desc.str();
}

// ============================================================================
// HELPER FUNCTIONS - TEST CONFIGURATION GENERATION
// ============================================================================

// Helper function to generate meaningful test names
//
// filePrefix disambiguates test names across multiple YAML files so that
// GoogleTest does not encounter duplicate parameterized test names when more
// than one config file is supplied. It is empty for the single-file case
// (preserving the original naming).
std::string
generateTestName(const MicroTest&   microTest,
                 const std::string& testSetName,
                 size_t             testSetIndex,
                 size_t             configIndex,
                 const std::string& filePrefix = "")
{
    std::ostringstream name;

    // Prefix with the (sanitized) source file identifier when provided.
    if (!filePrefix.empty()) {
        name << filePrefix << "_";
    }

    // Start with testset name and base information
    name << "yaml_" << testSetIndex << "_" << testSetName << "_M"
         << microTest.getM() << "_N" << microTest.getN() << "_K"
         << microTest.getK();

    // Add data type information if not default f32
    if (microTest.getAType() != MatrixType::f32
        || microTest.getBType() != MatrixType::f32
        || microTest.getCType() != MatrixType::f32) {
        name << "_" << microTest.getAType() << microTest.getBType()
             << microTest.getCType();
    }

    // Add storage format if not row-major (which is typically default)
    if (microTest.getStorageFormat() == MatrixLayout::COLUMN_MAJOR) {
        name << "_ColMajor";
    }

    // Add transposition information
    if (microTest.getTransA())
        name << "_transA";
    if (microTest.getTransB())
        name << "_transB";

    // Add reordering information
    if (microTest.getReorderA())
        name << "_reorderA";
    if (microTest.getReorderB())
        name << "_reorderB";

    // Add packing information
    if (microTest.getPackA())
        name << "_packA";
    if (microTest.getPackB())
        name << "_packB";

    // Add alpha/beta information if non-standard values
    if (microTest.getAlpha() != 1.0) {
        // Convert decimal to GoogleTest-friendly format (replace . with p)
        std::ostringstream alpha_stream;
        alpha_stream << std::fixed << std::setprecision(1)
                     << microTest.getAlpha();
        std::string alpha_str = alpha_stream.str();
        std::replace(alpha_str.begin(), alpha_str.end(), '.', 'p');
        std::replace(alpha_str.begin(), alpha_str.end(), '-',
                     'n'); // negative sign
        name << "_alpha" << alpha_str;
    }
    if (microTest.getBeta() != 0.0) {
        // Convert decimal to GoogleTest-friendly format (replace . with p)
        std::ostringstream beta_stream;
        beta_stream << std::fixed << std::setprecision(1)
                    << microTest.getBeta();
        std::string beta_str = beta_stream.str();
        std::replace(beta_str.begin(), beta_str.end(), '.', 'p');
        std::replace(beta_str.begin(), beta_str.end(), '-',
                     'n'); // negative sign
        name << "_beta" << beta_str;
    }

    auto postop_params = microTest.getPostOpParams();

    std::string postops_desc;
    if (!postop_params.empty()) {
        postops_desc = extractPostOpsDescription(postop_params);
    }

    if (!postops_desc.empty()) {
        name << postops_desc;
    }

    if (auto group_scale = microTest.getGroupScaleParam()) {
        const char* a_gran_str =
            (group_scale->getAScaleGranularity() == AQuantGranularity::PerToken)
                ? "AToken"
                : "AGroup";
        const char* b_gran_str = "BGroup";
        if (group_scale->getBScaleGranularity()
            == BQuantGranularity::PerChannel)
            b_gran_str = "BChannel";
        else if (group_scale->getBScaleGranularity()
                 == BQuantGranularity::PerTensor)
            b_gran_str = "BTensor";
        name << "_GroupScale" << group_scale->getGroupSize() << "_"
             << a_gran_str << "_" << b_gran_str;
    }

    if (auto woq = microTest.getWOQParam()) {
        name << "_WOQgs" << woq->getGroupSize() << "_sf"
             << bQuantGranularityName(woq->getBScaleGranularity());
        if (woq->hasB_ZeroPoint()) {
            name << "_zp" << bQuantGranularityName(woq->getBZpGranularity());
        }
    }

    // Add config index for uniqueness
    name << "_" << configIndex;

    return name.str();
}

// ============================================================================
// HELPER FUNCTIONS - CONFIGURATION LOADING
// ============================================================================

// Function to load test configurations from a single YAML file.
//
// filePrefix (optional) is prepended to every generated test name to keep
// names unique when loading multiple YAML files in one run. Pass an empty
// string for single-file usage to preserve the original naming scheme.
std::vector<GemmTestConfig>
loadTestConfigurations(const std::string& yaml_file,
                       const std::string& filePrefix = "")
{
    std::vector<GemmTestConfig> configs;

    try {
        YamlParser parser(yaml_file, "gemm_tests");
        parser.setYieldType(YieldType::CARTESIAN_PRODUCT);

        size_t microTestCount = parser.getMicroTestCount();

        for (std::size_t i = 0; i < microTestCount; ++i) {
            MicroTest& microTest          = parser.getMicroTest();
            size_t     total_combinations = microTest.getSize();
            size_t     test_count =
                std::min(total_combinations, MAX_CONFIGS_PER_TEST_SET);

            std::cout << "Test set " << i << ": Using " << test_count
                      << " out of " << total_combinations
                      << " total combinations" << std::endl;

            for (std::size_t j = 0; j < test_count; ++j) {
                // Get the current test set name from YAML (e.g.,
                // "bf16_mr_variants")
                std::string currentTestName = parser.getCurrentTestName();

                // Generate meaningful test name (with per-file prefix so
                // names stay unique across multiple YAML files).
                std::string testName = generateTestName(
                    microTest, currentTestName, i, j, filePrefix);

                // Extract PostOps params from MicroTest
                auto post_op_params_vec = std::make_shared<
                    std::vector<std::unique_ptr<IOperationParam>>>(
                    microTest.getPostOpParams());
                auto a_quant = microTest.getAQuantParam();
                auto woq     = microTest.getWOQParam();
                auto a_quant_shared =
                    a_quant ? std::make_shared<AQuantParam>(*a_quant) : nullptr;
                auto woq_shared      = woq ? std::make_shared<WOQParam>(*woq)
                                           : nullptr;
                auto group_scale_val = microTest.getGroupScaleParam();
                auto group_scale_shared =
                    group_scale_val
                        ? std::make_shared<GroupScaleParam>(*group_scale_val)
                        : nullptr;

                // Extract configuration from parser
                GemmTestConfig config(
                    testName,                     // name
                    microTest.getAType(),         // a_type
                    microTest.getBType(),         // b_type
                    microTest.getCType(),         // c_type
                    microTest.getAccType(),       // acc_type
                    microTest.getStorageFormat(), // storage_format
                    microTest.getM(),             // m
                    microTest.getN(),             // n
                    microTest.getK(),             // k
                    microTest.getLDA(),           // lda
                    microTest.getLDB(),           // ldb
                    microTest.getLDC(),           // ldc
                    microTest.getAlpha(),         // alpha
                    microTest.getBeta(),          // beta
                    microTest.getTransA(),        // transA
                    microTest.getTransB(),        // transB
                    microTest.getReorderA(),      // reorderA
                    microTest.getReorderB(),      // reorderB
                    microTest.getPackA(),         // packA
                    microTest.getPackB(),         // packB
                    post_op_params_vec,           // post_op_params
                    a_quant_shared,               // a_quant_param
                    woq_shared,                   // woq_param
                    group_scale_shared            // group_scale_param
                );

                // Extract fill_value if present
                if (microTest.hasFillValue()) {
                    config.has_fill_value = true;
                    const auto& fill_val  = microTest.getFillValue();
                    config.fill_lb        = fill_val.lb;
                    config.fill_ub        = fill_val.ub;
                    config.fill_dist      = fill_val.dist;
                    config.force_int_distribution =
                        fill_val.force_int_distribution;
                }

                // Extract fill_pattern if present
                if (microTest.hasFillPattern()) {
                    config.has_fill_pattern = true;
                    config.fill_patterns    = microTest.getFillPatterns();
                }

                // Extract tolerances if present
                if (microTest.hasTolerances()) {
                    config.has_tolerances     = true;
                    const auto& tol           = microTest.getTolerances();
                    config.tolerance_relative = tol.relative;
                    config.tolerance_absolute = tol.absolute;
                }

                config.treat_nan_equal = microTest.getTreatNaNEqual();

                // Extract blocking tuning knobs if present (MR/NR/MC/NC/KC).
                if (microTest.hasBlocking()) {
                    config.has_blocking = true;
                    config.blk_MR       = microTest.getMR();
                    config.blk_NR       = microTest.getNR();
                    config.blk_MC       = microTest.getMC();
                    config.blk_NC       = microTest.getNC();
                    config.blk_KC       = microTest.getKC();
                }

                // Extract SUP thresholds if present (MT/NT/KT).
                if (microTest.hasSupThresholds()) {
                    config.has_sup_thresholds = true;
                    config.sup_MT             = microTest.getMT();
                    config.sup_NT             = microTest.getNT();
                    config.sup_KT             = microTest.getKT();
                }

                // Extract GEMM hints if present.
                if (microTest.hasGemmHints()) {
                    config.has_gemm_hints = true;
                    config.m_hint         = microTest.getMHint();
                    config.nt_hint        = microTest.getNTHint();
                }

                configs.push_back(config);

                if (j < test_count - 1) {
                    microTest.next();
                }
            }
            // Move to next test configuration
            if (i < microTestCount - 1) {
                parser.next();
            }
        }

        std::cout << "Loaded " << configs.size() << " test configurations from "
                  << yaml_file << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error loading YAML configuration: " << e.what()
                  << std::endl;
        // Use Google Test's failure mechanism instead of silent failure
        ADD_FAILURE() << "Failed to load YAML configuration: " << e.what();
        return configs; // Return empty vector but with explicit test failure
    }

    return configs;
}

// Function to create additional test configurations programmatically
std::vector<GemmTestConfig>
createAdditionalTestConfigs()
{
    std::vector<GemmTestConfig> configs;

    // Add some programmatically generated test cases
    configs.emplace_back("small_square",          // name
                         MatrixType::f32,         // a_type
                         MatrixType::f32,         // b_type
                         MatrixType::f32,         // c_type
                         MatrixType::f32,         // acc_type
                         MatrixLayout::ROW_MAJOR, // storage_format
                         16, 16, 16,              // m, n, k
                         16, 16, 16,              // lda, ldb, ldc
                         1.0, 0.0,                // alpha, beta
                         false, false,            // transA, transB
                         false, false,            // reorderA, reorderB
                         false, false,            // packA, packB
                         nullptr, nullptr,
                         nullptr // post_op_params, a_quant, woq
    );

    configs.emplace_back("rectangular_1",         // name
                         MatrixType::f32,         // a_type
                         MatrixType::f32,         // b_type
                         MatrixType::f32,         // c_type
                         MatrixType::f32,         // acc_type
                         MatrixLayout::ROW_MAJOR, // storage_format
                         32, 16, 24,              // m, n, k
                         24, 16, 16,              // lda, ldb, ldc
                         1.5, 0.5,                // alpha, beta
                         false, false,            // transA, transB
                         false, false,            // reorderA, reorderB
                         false, false,            // packA, packB
                         nullptr, nullptr,
                         nullptr // post_op_params, a_quant, woq
    );

    configs.emplace_back("transposed_A",          // name
                         MatrixType::f32,         // a_type
                         MatrixType::f32,         // b_type
                         MatrixType::f32,         // c_type
                         MatrixType::f32,         // acc_type
                         MatrixLayout::ROW_MAJOR, // storage_format
                         20, 20, 20,              // m, n, k
                         20, 20, 20,              // lda, ldb, ldc
                         2.0, 1.0,                // alpha, beta
                         false, false,            // transA, transB
                         false, false,            // reorderA, reorderB
                         false, false,            // packA, packB
                         nullptr, nullptr,
                         nullptr // post_op_params, a_quant, woq
    );

    configs.emplace_back("edge_case_1x1",         // name
                         MatrixType::f32,         // a_type
                         MatrixType::f32,         // b_type
                         MatrixType::f32,         // c_type
                         MatrixType::f32,         // acc_type
                         MatrixLayout::ROW_MAJOR, // storage_format
                         1, 1, 1,                 // m, n, k
                         1, 1, 1,                 // lda, ldb, ldc
                         1.0, 0.0,                // alpha, beta
                         false, false,            // transA, transB
                         false, false,            // reorderA, reorderB
                         false, false,            // packA, packB
                         nullptr, nullptr,
                         nullptr // post_op_params, a_quant, woq
    );

    configs.emplace_back("edge_case_100x100_transposedB_reorderedB", // name
                         MatrixType::f32,                            // a_type
                         MatrixType::f32,                            // b_type
                         MatrixType::f32,                            // c_type
                         MatrixType::f32,                            // acc_type
                         MatrixLayout::ROW_MAJOR, // storage_format
                         100, 100, 100,           // m, n, k
                         100, 100, 100,           // lda, ldb, ldc
                         1.0, 0.0,                // alpha, beta
                         false, true,             // transA, transB
                         false, true,             // reorderA, reorderB
                         false, false,            // packA, packB
                         nullptr, nullptr,
                         nullptr // post_op_params, a_quant, woq
    );

    return configs;
}

// ============================================================================
// GLOBAL INITIALIZATION
// ============================================================================

// Static initialization of test configurations
// This runs before main() and loads all configurations for parameterized tests
static std::vector<GemmTestConfig>
initializeTestConfigurations()
{
    std::vector<GemmTestConfig> all_configs;

    // Load YAML configurations from every specified file. When multiple files
    // are provided, a per-file prefix is applied to generated test names to
    // keep them globally unique. The prefix combines a file index with the
    // sanitized file stem ("f<idx>_<stem>_") so that even files that share the
    // same filename (in different directories) never produce duplicate test
    // names. For a single file, the prefix is left empty to preserve the
    // original naming scheme.
    const bool multiple_files = g_yaml_config_files.size() > 1;
    for (size_t fi = 0; fi < g_yaml_config_files.size(); ++fi) {
        const std::string& yaml_file = g_yaml_config_files[fi];
        std::string        prefix =
            multiple_files
                       ? ("f" + std::to_string(fi) + "_" + sanitizeFileStem(yaml_file))
                       : "";
        auto yaml_configs = loadTestConfigurations(yaml_file, prefix);
        // Reserve to avoid repeated reallocations across files (each file can
        // contribute up to MAX_CONFIGS_PER_TEST_SET configs per test set).
        all_configs.reserve(all_configs.size() + yaml_configs.size());
        all_configs.insert(all_configs.end(),
                           std::make_move_iterator(yaml_configs.begin()),
                           std::make_move_iterator(yaml_configs.end()));
    }

    // Load programmatic configurations
    auto prog_configs = createAdditionalTestConfigs();

    all_configs.reserve(all_configs.size() + prog_configs.size());
    all_configs.insert(all_configs.end(),
                       std::make_move_iterator(prog_configs.begin()),
                       std::make_move_iterator(prog_configs.end()));

    std::cout << "Total test configurations initialized: " << all_configs.size()
              << std::endl;

    return all_configs;
}

// Function to get test configurations (initialized on first call).
//
// IMPORTANT (multi-file -f/--file support):
// The configurations are built lazily via a function-local static, so the
// vector is populated the FIRST time this function is invoked -- NOT at
// static-initialization time. GoogleTest evaluates the ValuesIn(...) parameter
// generator during test registration (inside InitGoogleTest / RUN_ALL_TESTS),
// which runs from main() AFTER command-line arguments have been parsed and
// g_yaml_config_files has been updated from -f/--file. Therefore the -f/--file
// selection (including multiple files) DOES affect which tests are
// instantiated. Do not convert this to a namespace-scope global initializer,
// which would run before main() and freeze the default config.
static const std::vector<GemmTestConfig>&
getTestConfigurations()
{
    static std::vector<GemmTestConfig> all_test_configs =
        initializeTestConfigurations();
    return all_test_configs;
}

// ============================================================================
// TEST FIXTURE CLASSES
// ============================================================================

// PARAMETERIZED TEST FIXTURE WITH STATIC UAL INSTANCES
class GemmParameterizedTest : public ::testing::TestWithParam<GemmTestConfig>
{
  protected:
    // Static UAL instances shared across all tests in this suite
    static std::shared_ptr<IUal> ual_test_;
    static std::shared_ptr<IUal> ual_ref_;

    // Called ONCE before first test in suite
    static void SetUpTestSuite()
    {
        std::cout << "Setting up UAL instances for test suite...\n";

        try {
            ual_test_ = UalFactory::createUal(g_test_config.ual_test_type);
            ual_ref_  = UalFactory::createUal(g_test_config.ual_ref_type);

            if (!ual_test_) {
                throw std::runtime_error("Failed to create UAL under test");
            }
            if (!ual_ref_) {
                throw std::runtime_error("Failed to create UAL reference");
            }

            std::cout << "UAL instances created successfully\n";
        } catch (const std::exception& e) {
            std::cerr << "ERROR: Failed to create UAL instances: " << e.what()
                      << "\n";
            throw;
        }
    }

    // Called ONCE after last test in suite
    static void TearDownTestSuite()
    {
        std::cout << "Tearing down UAL instances...\n";
        ual_test_.reset();
        ual_ref_.reset();
    }

    // Per-test setup
    void SetUp() override
    {
        config_ = GetParam();

        // Verify UALs are available
        ASSERT_TRUE(ual_test_ != nullptr) << "UAL under test not initialized";
        ASSERT_TRUE(ual_ref_ != nullptr) << "UAL reference not initialized";
    }

    void TearDown() override
    {
        // Optional cleanup per test
    }

    // Helper method to run the actual GEMM test
    void RunGemmTest()
    {
        // Create test matrices
        MatrixLayout layout = config_.storage_format;

        // Determine effective dimensions considering transposition
        md_t a_rows = config_.transA ? config_.k : config_.m;
        md_t a_cols = config_.transA ? config_.m : config_.k;
        md_t b_rows = config_.transB ? config_.n : config_.k;
        md_t b_cols = config_.transB ? config_.k : config_.n;

        Matrix A(a_rows, a_cols, config_.a_type, layout, config_.lda,
                 config_.transA);
        Matrix B(b_rows, b_cols, config_.b_type, layout, config_.ldb,
                 config_.transB);
        Matrix C(config_.m, config_.n, config_.c_type, layout, config_.ldc,
                 false);
        Matrix A_ref(a_rows, a_cols, config_.a_type, layout, config_.lda,
                     config_.transA);
        Matrix B_ref(b_rows, b_cols, config_.b_type, layout, config_.ldb,
                     config_.transB);
        Matrix C_ref(config_.m, config_.n, config_.c_type, layout, config_.ldc,
                     false);

        // A terminal (shape-changing) GLU folds the 2I-wide accumulator to
        // width I and writes the compacted (m x I) result into a separate,
        // caller-owned D buffer (C is only 2I workspace). The harness owns
        // D / D_ref, binds them to the DLP / REF plans (setGluOutput), and
        // compares them directly. D's leading dim follows the layout (I for
        // row-major, m for column-major) via the auto (-1) leading dim.
        const bool gluTerminal =
            config_.has_postops && config_.post_op_params
            && !config_.post_op_params->empty()
            && isTerminalPostOp(config_.post_op_params->back()->getType());

        // A terminal (shape-changing) GLU folds an interleaved gate/up
        // accumulator of width n = 2I down to width I, so n must be even. An
        // odd n (e.g. the GEMV N=1 case) has no gate/up pairing -- a known
        // non-existent configuration. It is validated (and skipped) after the
        // DLP plan runs, once we can confirm the framework rejected it.
        const bool gluOddWidth = gluTerminal && (config_.n % 2 != 0);

        Matrix D, D_ref;
        if (gluTerminal) {
            const md_t I = config_.n / 2;
            D     = Matrix(config_.m, I, config_.c_type, layout, -1, false);
            D_ref = Matrix(config_.m, I, config_.c_type, layout, -1, false);
        }

        // =====================================================================
        // MATRIX INITIALIZATION STRATEGY (IMPORTANT FOR
        // DEBUGGING/REPRODUCIBILITY)
        // =====================================================================
        // NOTE TO DEVELOPERS:
        //   - You MUST use ONE of the following initialization blocks.
        //   - For PRODUCTION TESTING, use the "Random Fill" block (default
        //   below).
        //   - For DEBUGGING or when investigating mismatches, it is HIGHLY
        //   RECOMMENDED
        //     to use the "Constant Fill" block (see below) for easier
        //     reproducibility.
        //   - DO NOT comment out both blocks; always initialize matrices
        //   deterministically.

        /* --- PATTERN FILL (Highest priority) --- */
        // Initialize matrices with pattern if specified
        if (config_.has_fill_pattern) {
            // Warn if both fill_pattern and fill_value are specified
            if (config_.has_fill_value) {
                std::cerr
                    << "WARNING: Both fill_pattern and fill_value "
                       "specified in configuration"
                    << (config_.name.empty() ? "" : " '" + config_.name + "'")
                    << ". Using fill_pattern (fill_value will be ignored)."
                    << std::endl;
            }

            // Apply each pattern to its specified matrices
            for (const auto& matrix_pattern : config_.fill_patterns) {
                auto pattern_values = matrix_pattern.pattern.generatePattern();
                if (matrix_pattern.apply_to_A) {
                    A.fillPattern(pattern_values);
                }
                if (matrix_pattern.apply_to_B) {
                    B.fillPattern(pattern_values);
                }
                if (matrix_pattern.apply_to_C) {
                    C.fillPattern(pattern_values);
                }
            }
        }
        /* --- RANDOM FILL (Recommended for production) --- */
        // Initialize matrices with deterministic random values
        else if (config_.has_fill_value) {
            A.fillRandom(42 + config_.m, config_.fill_lb, config_.fill_ub,
                         config_.fill_dist, config_.force_int_distribution);
            B.fillRandom(43 + config_.n, config_.fill_lb, config_.fill_ub,
                         config_.fill_dist, config_.force_int_distribution);
            C.fillRandom(44 + config_.k, config_.fill_lb, config_.fill_ub,
                         config_.fill_dist, config_.force_int_distribution);
        } else {
            A.fillRandom(42 + config_.m); // Use configuration to vary seed
            B.fillRandom(43 + config_.n);
            C.fillRandom(44 + config_.k);
        }

        /* --- CONSTANT FILL (Recommended for debugging) --- */
        // To enable constant fill for easier debugging, comment out the random
        // fill block above and uncomment the following lines:
        // A.fillValue(10);
        // B.fillValue(-5);
        // C.fillValue(20);
        // A_ref.fillValue(10);
        // B_ref.fillValue(-5);
        // C_ref.fillValue(20);

        A_ref = A;
        B_ref = B;
        C_ref = C;
        // Reset packing state after all matrix copies
        A_ref.setPacked(false);
        B_ref.setPacked(false);
        C_ref.setPacked(false);

        // Print matrices if verbosity level is PARTIAL_MATRIX or higher
        if (g_verbosity_level >= VerbosityLevel::PARTIAL_MATRIX) {
            A.printMatrix("Matrix A ", g_verbosity_level);
            B.printMatrix("Matrix B ", g_verbosity_level);
            C.printMatrix("Matrix C ", g_verbosity_level);
        }

        // TODO: The current UAL interface doesn't support alpha/beta parameters
        // Future enhancement: Add alpha/beta support to the GEMM interface
        // For now, alpha/beta values are stored in config but not used in
        // computation

        // Use static UAL instances (created once for entire test suite)
        // No need to create new instances - use ual_test_ and ual_ref_

        // Apply reordering if specified
        if (config_.reorderA) {
            A.setReordered(true);
            A_ref.setReordered(true);
        }
        bool     params_valid       = check_valid_params(config_);
        UALError dlp_reorder_status = UALError::UAL_SUCCESS;
        UALError ref_reorder_status = UALError::UAL_SUCCESS;

        // Feed tuning knobs (blocking params / SUP thresholds) to the DLP UAL
        // BEFORE reorder so the buffer-size query and packing use the same
        // block sizes as the GEMM (the "set before reorder" use case). The
        // reference UAL ignores these (blocking-agnostic oracle). We always
        // clear them for non-tuned cases since ual_test_ is shared across the
        // whole suite and must not leak knobs between tests.
        if (config_.has_blocking || config_.has_sup_thresholds
            || config_.has_gemm_hints) {
            ual_test_->setTuningKnobs(
                config_.blk_MR, config_.blk_NR, config_.blk_MC, config_.blk_NC,
                config_.blk_KC, config_.sup_MT, config_.sup_NT, config_.sup_KT,
                config_.has_blocking, config_.has_sup_thresholds,
                config_.m_hint, config_.nt_hint, config_.has_gemm_hints);
        } else {
            ual_test_->clearTuningKnobs();
        }

        if (config_.reorderB) {
            // Create reordered matrix with custom allocation size in bytes
            Matrix B_reordered;
            Matrix B_ref_reordered;

            dlp_reorder_status = ual_test_->reorder(
                B, B_reordered, config_.a_type, config_.b_type, config_.c_type,
                config_.acc_type, config_.m, config_.transA,
                config_.group_scale_param.get(), config_.woq_param.get());
            const auto* dlp_ual = dynamic_cast<const UalDlp*>(ual_test_.get());
            const dlp_clsc_err_t dlp_reorder_error =
                dlp_ual ? dlp_ual->lastErrorCode() : DLP_CLSC_FAILURE;

            // Skip test if reorder is not supported by UAL under test
            if (dlp_reorder_status == UALError::UAL_NOT_SUPPORTED) {
                GTEST_SKIP()
                    << "UAL under test ("
                    << g_test_config.toString(g_test_config.ual_test_type)
                    << ") reorder not supported for this configuration";
            }

            if ((config_.has_blocking || config_.has_sup_thresholds
                 || config_.has_gemm_hints)
                && isExpectedTuningRejection(dlp_reorder_error)) {
                GTEST_SKIP()
                    << "DLP rejected invalid tuning parameters (native error="
                    << dlp_reorder_error << ").";
            }

            if (dlp_reorder_status == UALError::UAL_SUCCESS) {
                B = B_reordered;
            }

            // Also apply reordering to reference matrix to ensure both have
            // same parameters
            // Use static ual_ref_ instead of creating new instance

            // Check if the config is valid then reorder
            if (params_valid) {
                ref_reorder_status = ual_ref_->reorder(
                    B_ref, B_ref_reordered, config_.a_type, config_.b_type,
                    config_.c_type, config_.acc_type, config_.m, config_.transA,
                    config_.group_scale_param.get(), config_.woq_param.get());

                // --ual-ref can select a reference backend other than REF
                // (e.g. ONEDNN), and that backend may legitimately reject a
                // reorder for a config DLP supports (oneDNN's reorder has no
                // native mapping for every WOQ/GLU/quant combination -- see
                // the UAL_NOT_SUPPORTED guards throughout ual_onednn.cc).
                // Mirror the under-test reorder skip above instead of
                // falling through: leaving this unhandled would silently
                // keep B_ref unreordered and later surface as a correctness
                // *failure* in the reference GEMM execution/comparison
                // below, rather than the SKIP this actually warrants.
                // s4/u4 B is exempt: REF always declines to reorder it and
                // computes from the original B (see below), so its
                // NOT_SUPPORTED here is expected rather than a reason to skip.
                const bool ref_uses_original_b =
                    config_.b_type == MatrixType::s4
                    || config_.b_type == MatrixType::u4;
                if (ref_reorder_status == UALError::UAL_NOT_SUPPORTED
                    && !ref_uses_original_b) {
                    GTEST_SKIP()
                        << "UAL reference ("
                        << g_test_config.toString(g_test_config.ual_ref_type)
                        << ") reorder not supported for this configuration";
                }

                if (ref_reorder_status == UALError::UAL_SUCCESS) {
                    // For bf16×s4 and bf16×u4, the reference uses row-major B
                    // (original layout); keep B_ref as original so ref sees
                    // non-reordered B.
                    if (config_.b_type != MatrixType::s4
                        && config_.b_type != MatrixType::u4) {
                        B_ref = B_ref_reordered;
                        // Reset packing state after reordering assignment
                        B_ref.setPacked(false);
                    }
                }
            } else {
                ref_reorder_status = UALError::UAL_FAILURE;
            }
        }

        // Apply packing if specified
        // Note: Pack parameters are DLP optimization and are handled
        // via mem_format parameters in the DLP GEMM call.
        // Reference implementation ignores pack parameters completely as
        // pack is an on-the-fly optimization that doesn't change mathematical
        // results.
        if (config_.packA) {
            A.setPacked(true);
            // Reference implementation: pack is no-op, A_ref remains unchanged
        }
        if (config_.packB) {
            B.setPacked(true);
            // Reference implementation: pack is no-op, B_ref remains unchanged
        }

        // UAL instances are already verified in SetUp(), no need to assert
        // again Perform GEMM with test UAL implementation using plan API
        auto test_plan = ual_test_->createPlan();
        test_plan->configureFrom(A, B, C, config_.acc_type, config_.alpha,
                                 config_.beta);
        if (config_.post_op_params) {
            for (const auto& p : *config_.post_op_params)
                test_plan->addPostOp(p->clone());
        }
        if (config_.a_quant_param)
            test_plan->setAQuant(
                std::make_unique<AQuantParam>(*config_.a_quant_param));
        if (config_.woq_param)
            test_plan->setWOQ(std::make_unique<WOQParam>(*config_.woq_param));
        if (config_.group_scale_param) {
            test_plan->setGroupScale(
                std::make_unique<GroupScaleParam>(*config_.group_scale_param));
        }
        // Feed the SAME tuning knobs to the GEMM path so the kernel uses the
        // same block sizes as the reorder above. Only the DLP plan honors
        // these; the reference plan ignores them (blocking-agnostic oracle).
        if (config_.has_blocking) {
            test_plan->setBlocking(config_.blk_MR, config_.blk_NR,
                                   config_.blk_MC, config_.blk_NC,
                                   config_.blk_KC);
        }
        if (config_.has_sup_thresholds) {
            test_plan->setSupThresholds(config_.sup_MT, config_.sup_NT,
                                        config_.sup_KT);
        }
        if (config_.has_gemm_hints) {
            test_plan->setGemmHints(config_.m_hint, config_.nt_hint);
        }
        if (gluTerminal)
            test_plan->setGluOutput(&D);
        test_plan->prepare();
        UALError    test_status = test_plan->executeWith(A, B, C);
        const auto* dlp_plan = dynamic_cast<const DlpUalPlan*>(test_plan.get());
        const dlp_clsc_err_t dlp_execute_error =
            dlp_plan ? dlp_plan->lastErrorCode() : DLP_CLSC_FAILURE;
        if (test_status == UALError::UAL_NO_MATCHING_API) {
            GTEST_SKIP() << "No classic aocl_gemm_* API for this (a,b,c,acc) "
                            "combination:"
                         << printConfigDetails(config_);
        }
        if (test_status == UALError::UAL_NOT_SUPPORTED) {
            GTEST_SKIP()
                << "UAL under test GEMM not supported for this configuration "
                   "(implementation rejected an existing API, e.g. ISA):"
                << printConfigDetails(config_);
        }

        bool test_result = (test_status == UALError::UAL_SUCCESS);

        if ((config_.has_blocking || config_.has_sup_thresholds
             || config_.has_gemm_hints)
            && isExpectedTuningRejection(dlp_execute_error)) {
            GTEST_SKIP()
                << "DLP rejected invalid tuning parameters (native error="
                << dlp_execute_error << ").";
        }

        // Odd interleaved width for a terminal GLU is a known non-existent
        // shape. Confirm the GEMM framework rejected it with an early-return
        // failure (not a silent success), then skip: the reference may
        // trivially "succeed" with I = 0, so there is nothing to compare.
        if (gluOddWidth) {
            EXPECT_FALSE(test_result)
                << "Terminal GLU with odd interleaved width n=" << config_.n
                << " must be rejected by the GEMM framework (early return), "
                   "not silently succeed:"
                << printConfigDetails(config_);
            GTEST_SKIP()
                << "Terminal GLU requires an even interleaved width (n = 2I); "
                   "odd n="
                << config_.n
                << " is a known non-existent GEMV/odd-n config (framework "
                   "rejection validated above).";
        }

        // Perform GEMM with reference UAL implementation using plan API
        auto ref_plan = ual_ref_->createPlan();
        ref_plan->configureFrom(A_ref, B_ref, C_ref, config_.acc_type,
                                config_.alpha, config_.beta);
        if (config_.post_op_params) {
            for (const auto& p : *config_.post_op_params)
                ref_plan->addPostOp(p->clone());
        }
        if (config_.a_quant_param)
            ref_plan->setAQuant(
                std::make_unique<AQuantParam>(*config_.a_quant_param));
        if (config_.woq_param)
            ref_plan->setWOQ(std::make_unique<WOQParam>(*config_.woq_param));
        if (config_.group_scale_param) {
            ref_plan->setGroupScale(
                std::make_unique<GroupScaleParam>(*config_.group_scale_param));
        }
        if (gluTerminal)
            ref_plan->setGluOutput(&D_ref);
        ref_plan->prepare();
        UALError ref_status = ref_plan->executeWith(A_ref, B_ref, C_ref);

        // Mirror the under-test NOT_SUPPORTED skip above: with --ual-ref
        // ONEDNN, a DLP-supported config (e.g. WOQ or GLU) that has no
        // native oneDNN mapping returns UAL_NOT_SUPPORTED here. Without this
        // check, ref_result below becomes false and the EXPECT_TRUE(
        // ref_result) further down for a valid config reports it as a
        // correctness FAILURE, when it should just be SKIPPED -- there is
        // no reference result to compare against test_result in that case.
        if (ref_status == UALError::UAL_NOT_SUPPORTED) {
            // Validate the under-test success/failure contract BEFORE
            // skipping the unavailable reference comparison. Without this,
            // an unsupported reference op (e.g. GLU with --ual-ref ONEDNN)
            // would unconditionally GTEST_SKIP() here and hide a genuine
            // DLP execution failure/regression on an otherwise valid (or
            // invalid) configuration -- the skip would fire before the
            // params_valid branch's EXPECT_TRUE(test_result)/EXPECT_FALSE
            // checks further down ever ran. Use ASSERT_ (fatal) rather than
            // EXPECT_ so a contract violation reports as a FAILURE here and
            // returns immediately, instead of also reaching the SKIP below.
            if (params_valid) {
                ASSERT_TRUE(test_result)
                    << "UAL under test GEMM should succeed with valid "
                       "parameters:"
                    << printConfigDetails(config_);
            } else {
                // Mirrors the existing invalid-parameters contract check
                // further down (params_valid == false branch).
                ASSERT_FALSE(test_result
                             && dlp_reorder_status == UALError::UAL_SUCCESS)
                    << "UAL under test GEMM should fail gracefully with "
                       "invalid parameters:"
                    << printConfigDetails(config_);
            }
            GTEST_SKIP() << "UAL reference ("
                         << g_test_config.toString(g_test_config.ual_ref_type)
                         << ") GEMM not supported for this configuration "
                            "(implementation rejected an existing API, e.g. "
                            "ISA):"
                         << printConfigDetails(config_);
        }

        bool ref_result = (ref_status == UALError::UAL_SUCCESS);

        // Check if parameters are valid

        if (params_valid) {
            // For valid parameters, both implementations should succeed
            EXPECT_TRUE(test_result)
                << "UAL under test GEMM should succeed with valid parameters:"
                << printConfigDetails(config_);
            EXPECT_TRUE(ref_result)
                << "UAL reference GEMM should succeed with valid parameters:"
                << printConfigDetails(config_);

            // And produce the same results
            C.setK(config_.k);
            // Ensure both result matrices have the same packing state for
            // comparison Since packing is an optimization hint that shouldn't
            // affect results
            C_ref.setPacked(C.isPacked());

            // Set up comparison options with custom tolerance if specified
            MatrixCompareOptions compare_opts = MatrixCompareOptions::Fast();
            if (g_verbosity_level >= VerbosityLevel::BASIC) {
                compare_opts = MatrixCompareOptions::Verbose(MAX_MISMATCHES);
            }

            if (config_.has_tolerances) {
                compare_opts.relToleranceMultiplier =
                    config_.tolerance_relative;
                compare_opts.absToleranceMultiplier =
                    config_.tolerance_absolute;
            }

            compare_opts.treatNaNEqual = config_.treat_nan_equal;

            // For mixed-precision tests (e.g., bf16×bf16→f32), use input
            // precision for epsilon calculation. The error accumulation comes
            // from the input precision, not the output precision.
            if ((config_.a_type == MatrixType::bf16
                 || config_.b_type == MatrixType::bf16)
                && config_.c_type == MatrixType::f32) {
                // BF16 inputs with F32 output: use bf16 epsilon
                compare_opts.useInputPrecision  = true;
                compare_opts.inputPrecisionType = MatrixType::bf16;
            } else if ((config_.a_type == MatrixType::fp16
                        || config_.b_type == MatrixType::fp16)
                       && config_.c_type == MatrixType::f32) {
                // FP16 inputs with F32 output: use fp16 epsilon
                compare_opts.useInputPrecision  = true;
                compare_opts.inputPrecisionType = MatrixType::fp16;
            }

            if (config_.has_postops
                && (config_.c_type == MatrixType::s32
                    || config_.c_type == MatrixType::s8
                    || config_.c_type == MatrixType::u8)) {
                compare_opts.intTolerance = 1;
            }

            // Terminal GLU: the YAML tolerances are multipliers, and with bf16
            // inputs they cannot fail same-sign values. Use explicit bounds for
            // D. f32 error grows with K, so the f32 absolute bound scales
            // with K * eps * |alpha| * max|A| * max|B|, with a floor.
            if (gluTerminal) {
                const double k       = static_cast<double>(config_.k);
                const double f32_eps = std::numeric_limits<float>::epsilon();
                const double amax    = std::max(std::fabs(config_.fill_lb),
                                                std::fabs(config_.fill_ub));
                double       rel_tol = 1e-2;
                double       abs_tol = 1e-2;
                if (config_.c_type == MatrixType::f32) {
                    rel_tol = std::max(1e-4, 4.0 * k * f32_eps);
                    abs_tol = std::max(1e-3, 4.0 * k * f32_eps
                                                 * std::fabs(config_.alpha)
                                                 * amax * amax);
                } else if (config_.c_type == MatrixType::fp16) {
                    rel_tol = 4e-3;
                    abs_tol = 4e-3;
                }
                compare_opts.relToleranceOverride = rel_tol;
                compare_opts.absToleranceOverride = abs_tol;
            }

            // Terminal GLU writes its result only to D; C is workspace whose
            // contents are unspecified on return, so it is not compared.
            if (!gluTerminal) {
                auto c_result = C.compare(C_ref, compare_opts);
                if (!c_result.equal) {
                    std::ostringstream c_error;
                    c_error << "UAL under test and Reference C results "
                               "mismatch for valid parameters:\n"
                            << printConfigDetails(config_) << "\n";
                    if (g_verbosity_level >= VerbosityLevel::BASIC) {
                        c_error << FormatCompareResult(c_result, C, C_ref);
                    }
                    ADD_FAILURE() << c_error.str();
                }
            } else {
                auto d_result = D.compare(D_ref, compare_opts);
                if (!d_result.equal) {
                    std::ostringstream d_error;
                    d_error << "UAL under test and Reference GLU output (D) "
                               "mismatch for valid parameters:\n"
                            << printConfigDetails(config_) << "\n";
                    if (g_verbosity_level >= VerbosityLevel::BASIC) {
                        d_error << FormatCompareResult(d_result, D, D_ref);
                    }
                    FAIL() << d_error.str();
                }
            }
        } else {
            // For invalid parameters, both implementations should fail
            // gracefully
            EXPECT_FALSE(test_result
                         && (dlp_reorder_status == UALError::UAL_SUCCESS))
                << "UAL under test GEMM should fail gracefully with invalid "
                   "parameters:"
                << printConfigDetails(config_);
            EXPECT_FALSE(ref_result
                         && (ref_reorder_status == UALError::UAL_SUCCESS))
                << "UAL reference GEMM should fail gracefully "
                   "with invalid parameters:"
                << printConfigDetails(config_);

            // No need to compare results when both operations failed
            std::cout << "Test passed: Both implementations correctly rejected "
                         "invalid parameters"
                      << std::endl;
        }
    }

  protected:
    GemmTestConfig config_;
};

// Static member initialization
std::shared_ptr<IUal> GemmParameterizedTest::ual_test_ = nullptr;
std::shared_ptr<IUal> GemmParameterizedTest::ual_ref_  = nullptr;

// ============================================================================
// GUARD-PAGE EXECUTION WRAPPER
// ============================================================================

// Runs a single test-case body with guard-page-aware fault isolation.
//
// In guard-page mode (DLP_TEST_GUARD_PAGE=1) a genuine out-of-bounds access
// faults with SIGSEGV against the trailing PROT_NONE page. If that happened in
// the test process it would abort the ENTIRE suite, so every case after the
// first offender would go unexercised. To capture ALL offending cases in a
// single run, the body is executed inside a forked child: the child runs the
// case and the parent inspects how it terminated:
//   - normal exit 0        -> pass
//   - normal exit 2        -> resource/allocation skip (bad_alloc)
//   - normal exit 1        -> the child recorded a gtest failure
//   - killed by SIGSEGV/BUS -> genuine guard-page OOB in this case
// Because the fault occurs in the child, the parent's address space stays
// intact and the suite continues to the next case.
//
// In the default (non-guard) mode there is no fork; the body runs directly and
// a std::bad_alloc is converted into a graceful skip (a resource/VMA limit is
// an environment condition, not a correctness failure).
//
// NOTE: Guard-page mode should be run with OMP_NUM_THREADS=1 (as the guard
// sweeps already do) so the child is effectively single-threaded across fork.
static void
runGemmCaseGuarded(const std::function<void()>& body)
{
#if defined(__linux__)
    if (guard_page_enabled()) {
        pid_t pid = fork();
        if (pid < 0) {
            // Fork failed: fall back to direct execution.
            try {
                body();
            } catch (const std::bad_alloc&) {
                GTEST_SKIP() << "Skipping: allocation failed (resource/VMA "
                                "limit), not a correctness failure";
            }
            return;
        }
        if (pid == 0) {
            // Child: run the case and translate the outcome into an exit code.
            //   0 -> pass, 1 -> gtest failure, 2 -> bad_alloc (resource skip),
            //   3 -> the case called GTEST_SKIP() (preserve skip semantics).
            int code = 0;
            try {
                body();
                if (::testing::Test::IsSkipped()) {
                    code = 3;
                } else if (::testing::Test::HasFailure()) {
                    code = 1;
                }
            } catch (const std::bad_alloc&) {
                code = 2; // resource exhaustion -> skip in parent
            } catch (...) {
                code = 1;
            }
            std::cout.flush();
            std::cerr.flush();
            // Hard-exit so the child does not run shared atexit/global
            // destructors (it shares the parent's gtest state and fds).
            _exit(code);
        }
        // Parent: wait for the child and translate its termination status.
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFEXITED(status)) {
            const int code = WEXITSTATUS(status);
            if (code == 0) {
                return; // pass
            }
            if (code == 2) {
                GTEST_SKIP() << "Skipping: allocation failed (resource/VMA "
                                "limit) in guard-mode child";
            }
            if (code == 3) {
                // The case invoked GTEST_SKIP() in the child; preserve it.
                GTEST_SKIP() << "Case was skipped (propagated from guard-mode "
                                "child)";
            }
            FAIL() << "Guard-mode child reported a test failure (exit code "
                   << code << ")";
        } else if (WIFSIGNALED(status)) {
            const int sig = WTERMSIG(status);
            if (sig == SIGSEGV || sig == SIGBUS) {
                FAIL() << "Guard-page OOB detected: child terminated by signal "
                       << sig << " (" << strsignal(sig)
                       << ") — genuine out-of-bounds access in this case";
            }
            FAIL() << "Guard-mode child terminated by signal " << sig << " ("
                   << strsignal(sig) << ")";
        } else {
            FAIL() << "Guard-mode child did not terminate normally";
        }
        return;
    }
#endif // __linux__

    // Default (non-guard) path: run directly, converting an allocation failure
    // into a graceful skip rather than aborting.
    try {
        body();
    } catch (const std::bad_alloc&) {
        GTEST_SKIP() << "Skipping: allocation failed (resource/VMA limit), not "
                        "a correctness failure";
    }
}

// ============================================================================
// PARAMETERIZED TESTS
// ============================================================================

// The actual parameterized test - each configuration becomes a separate test
// case
TEST_P(GemmParameterizedTest, CompareImplementations)
{
    runGemmCaseGuarded([this]() { RunGemmTest(); });
}

// Register all configurations as individual test cases
INSTANTIATE_TEST_SUITE_P(
    YamlConfigurations,
    GemmParameterizedTest,
    ::testing::ValuesIn(getTestConfigurations()),
    [](const ::testing::TestParamInfo<GemmTestConfig>& info) {
        return info.param.name;
    });

// ============================================================================
// BASIC TESTS
// ============================================================================

// Original basic test - kept as an example
TEST(GEMMTest, Basic)
{
    // Test setup
    md_t m = 2;
    md_t n = 3;
    md_t k = 4;

    // Create matrices
    Matrix A(m, k, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix B(k, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C_ref(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices with random values
    A.fillRandom(42); // Using fixed seed for reproducibility
    B.fillRandom(43);
    C.fillRandom(44);
    // Make a copy of C for reference
    C_ref = C;

    // Perform GEMM using plan API
    std::unique_ptr<IUal> ual  = UalFactory::createUal(UALType::DLP);
    auto                  plan = ual->createPlan();
    plan->configureFrom(A, B, C, MatrixType::f32);
    plan->prepare();
    UALError dlp_status = plan->executeWith(A, B, C);
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS);

    // Perform GEMM with reference implementation using plan API
    ual           = UalFactory::createUal(UALType::REF);
    auto ref_plan = ual->createPlan();
    ref_plan->configureFrom(A, B, C_ref, MatrixType::f32);
    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A, B, C_ref);
    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS);

    // To compare with reference, we need to set the k dimension for tolerance
    C.setK(k);

    EXPECT_EQ(C, C_ref);
}

// ============================================================================
// EDGE CASE TESTS
// ============================================================================

// Separate test for matrix creation edge cases
TEST(GEMMTest, EdgeCases)
{
    // Test 1x1 matrices - use explicit constructor with layout parameter to
    // avoid ambiguity
    Matrix A_small(1u, 1u, MatrixType::f32, MatrixLayout::ROW_MAJOR);
    Matrix B_small(1u, 1u, MatrixType::f32, MatrixLayout::ROW_MAJOR);
    Matrix C_small(1u, 1u, MatrixType::f32, MatrixLayout::ROW_MAJOR);
    Matrix C_small_ref(1u, 1u, MatrixType::f32, MatrixLayout::ROW_MAJOR);

    A_small.fillRandom(1);
    B_small.fillRandom(2);
    C_small.fillRandom(3);
    C_small_ref = C_small;

    std::unique_ptr<IUal> ual  = UalFactory::createUal(UALType::DLP);
    auto                  plan = ual->createPlan();
    plan->configureFrom(A_small, B_small, C_small, MatrixType::f32);
    plan->prepare();
    UALError dlp_status = plan->executeWith(A_small, B_small, C_small);
    ASSERT_EQ(dlp_status, UALError::UAL_SUCCESS);

    ual           = UalFactory::createUal(UALType::REF);
    auto ref_plan = ual->createPlan();
    ref_plan->configureFrom(A_small, B_small, C_small_ref, MatrixType::f32);
    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A_small, B_small, C_small_ref);
    ASSERT_EQ(ref_status, UALError::UAL_SUCCESS);

    // To compare with reference, we need to set the k dimension for tolerance
    C_small.setK(1);

    EXPECT_EQ(C_small, C_small_ref);
}

// ============================================================================
// DEBUG TESTS
// ============================================================================

// Test for debugging double-free issue
TEST(GEMMTest, DebugDoubleFree)
{
    // Recreate the problematic sequence
    MatrixLayout layout = MatrixLayout::ROW_MAJOR;

    // Create matrices with invalid parameters (similar to the failing test)
    Matrix B(320, 512, MatrixType::f32, layout, 256,
             true); // transB=true, invalid ldb

    // Create default-constructed matrix for reordering
    Matrix B_reordered;

    // Try reordering
    // M=256 (typical test value), transA=false
    std::unique_ptr<IUal> ual_dlp = UalFactory::createUal(UALType::DLP);
    UALError              reorder_result =
        ual_dlp->reorder(B, B_reordered, MatrixType::f32, MatrixType::f32,
                         MatrixType::f32, MatrixType::f32, 256, false);

    // Reordering should fail and ldb is lower than min needed ldb.
    EXPECT_TRUE(reorder_result == UALError::UAL_FAILURE
                || reorder_result == UALError::UAL_NOT_SUPPORTED)
        << "Reordering should fail with invalid parameters";
}

// ============================================================================
// POSTOPS TESTS
// ============================================================================

// Test for PostOps integration
TEST(GEMMTest, PostOpsIntegration)
{
    // Test setup
    md_t m = 4;
    md_t n = 4;
    md_t k = 4;

    // Create matrices
    Matrix A(m, k, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix B(k, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C_ref(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices with simple values for easier verification
    A.fillValue(0.5f);
    B.fillValue(0.2f);
    C.fillValue(0.0f);
    C_ref = C;

    // Create PostOps using the builder pattern and plan API
    std::unique_ptr<IUal> ual_dlp  = UalFactory::createUal(UALType::DLP);
    auto                  dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A, B, C, MatrixType::f32);

    // Add a ReLU operation
    dlp_plan->addPostOp(createRelu().build());

    // Add a bias operation
    auto bias_dlp =
        Matrix::fromVector(std::vector<float>{ 1.0f, 2.0f, 3.0f, 4.0f });
    dlp_plan->addPostOp(createBias().setBias(bias_dlp).build());

    // Prepare and execute
    dlp_plan->prepare();
    UALError dlp_status = dlp_plan->executeWith(A, B, C);

    // For now, just verify that the operation doesn't crash
    // In a real implementation, we would verify the actual results
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with PostOps should succeed";

    // Test with reference implementation
    std::unique_ptr<IUal> ual_ref  = UalFactory::createUal(UALType::REF);
    auto                  ref_plan = ual_ref->createPlan();
    ref_plan->configureFrom(A, B, C_ref, MatrixType::f32);

    // Add same operations to reference plan
    ref_plan->addPostOp(createRelu().build());
    auto bias_ref =
        Matrix::fromVector(std::vector<float>{ 1.0f, 2.0f, 3.0f, 4.0f });
    ref_plan->addPostOp(createBias().setBias(bias_ref).build());

    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A, B, C_ref);

    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS)
        << "Reference GEMM with PostOps should succeed";

    // Compare the results
    C_ref.setK(k);
    EXPECT_EQ(C_ref, C);

    // Test with no PostOps (should behave like original gemm)
    Matrix C_no_postops(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1,
                        false);
    C_no_postops.fillValue(0.0f);

    auto no_postops_plan = ual_dlp->createPlan();
    no_postops_plan->configureFrom(A, B, C_no_postops, MatrixType::f32);
    no_postops_plan->prepare();
    UALError no_postops_status =
        no_postops_plan->executeWith(A, B, C_no_postops);
    EXPECT_EQ(no_postops_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with no PostOps should succeed";
}

// Test for PostOps Builder Pattern
TEST(GEMMTest, PostOpsBuilderPattern)
{
    // Test the builder pattern for different operations

    // Test ReLU builder
    auto relu = createRelu().build();
    EXPECT_EQ(relu->getType(), OperationType::ElementWise);

    // Test Bias builder
    auto bias   = Matrix::fromVector(std::vector<float>{ 1.0f, 2.0f, 3.0f });
    auto biasOp = createBias().setBias(bias).build();
    EXPECT_EQ(biasOp->getType(), OperationType::Bias);

    // Test Scale builder
    auto scale   = Matrix::scalar(2.0f);
    auto scaleOp = createScale().setScaleFactor(scale).build();
    EXPECT_EQ(scaleOp->getType(), OperationType::Scale);

    // Test Matrix Add builder
    auto matrix = Matrix::fromData(
        std::vector<std::vector<float>>{ { 1.0f, 2.0f }, { 3.0f, 4.0f } });
    auto matAddOp = createMatrixAdd().setMatrix(matrix).build();
    EXPECT_EQ(matAddOp->getType(), OperationType::MatAdd);

    // Test plan creation for different UAL types
    auto ual_dlp  = UalFactory::createUal(UALType::DLP);
    auto dlp_plan = ual_dlp->createPlan();
    EXPECT_NE(dlp_plan, nullptr);

    auto ual_ref  = UalFactory::createUal(UALType::REF);
    auto ref_plan = ual_ref->createPlan();
    EXPECT_NE(ref_plan, nullptr);
}

// Test for multiple PostOps of the same type
TEST(GEMMTest, MultiplePostOpsOfSameType)
{
    // Test setup
    md_t m = 4;
    md_t n = 4;
    md_t k = 4;

    // Create matrices
    Matrix A(m, k, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix B(k, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices with simple values
    A.fillValue(0.5f);
    B.fillValue(0.2f);
    C.fillValue(0.0f);

    // Create plan with multiple operations of the same type
    std::unique_ptr<IUal> ual_dlp = UalFactory::createUal(UALType::DLP);
    auto                  plan    = ual_dlp->createPlan();
    plan->configureFrom(A, B, C, MatrixType::f32);

    // Add multiple RELU operations
    plan->addPostOp(createRelu().build());
    plan->addPostOp(createRelu().build());

    // Add multiple BIAS operations
    auto bias1 =
        Matrix::fromVector(std::vector<float>{ 1.0f, 2.0f, 3.0f, 4.0f });
    plan->addPostOp(createBias().setBias(bias1).build());

    auto bias2 =
        Matrix::fromVector(std::vector<float>{ 0.5f, 1.0f, 1.5f, 2.0f });
    plan->addPostOp(createBias().setBias(bias2).build());

    // Add multiple SCALE operations (scalar SF -> per-tensor)
    auto scale1 = Matrix::fromVector(std::vector<float>{ 1.5f });
    plan->addPostOp(createScale()
                        .setScaleFactor(scale1)
                        .setScaleFactorDim(ParamDim::PerTensor)
                        .build());

    auto scale2 = Matrix::fromVector(std::vector<float>{ 2.0f });
    plan->addPostOp(createScale()
                        .setScaleFactor(scale2)
                        .setScaleFactorDim(ParamDim::PerTensor)
                        .build());

    // Prepare and execute
    plan->prepare();
    UALError dlp_status = plan->executeWith(A, B, C);

    // Verify that the operation doesn't crash and handles multiple ops
    // correctly
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with multiple PostOps of same type should succeed";

    std::cout << "Multiple PostOps of same type test completed successfully!"
              << std::endl;
    std::cout
        << "Operation sequence: RELU -> RELU -> BIAS -> BIAS -> SCALE -> SCALE"
        << std::endl;
}

// Simple test for debugging multiple operations
TEST(GEMMTest, DebugMultipleOps)
{
    // Test setup
    md_t m = 2;
    md_t n = 2;
    md_t k = 2;

    // Create matrices
    Matrix A(m, k, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix B(k, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices with simple values
    A.fillValue(1.0f);
    B.fillValue(1.0f);
    C.fillValue(0.0f);

    // Create plan with just two RELU operations
    std::cout << "Creating UAL and plan..." << std::endl;
    std::unique_ptr<IUal> ual_dlp = UalFactory::createUal(UALType::DLP);
    auto                  plan    = ual_dlp->createPlan();
    plan->configureFrom(A, B, C, MatrixType::f32);

    std::cout << "Adding first RELU operation..." << std::endl;
    plan->addPostOp(createRelu().build());

    std::cout << "Adding second RELU operation..." << std::endl;
    plan->addPostOp(createRelu().build());

    std::cout << "Preparing plan..." << std::endl;
    plan->prepare();

    std::cout << "Executing plan..." << std::endl;
    UALError dlp_status = plan->executeWith(A, B, C);

    std::cout << "GEMM result: "
              << (dlp_status == UALError::UAL_SUCCESS ? "SUCCESS" : "FAILED")
              << std::endl;

    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with two RELU operations should succeed";
}

// Test to isolate the segmentation fault issue
TEST(GEMMTest, IsolateSegFault)
{
    // Test setup
    md_t m = 2;
    md_t n = 2;
    md_t k = 2;

    // Create matrices
    Matrix A(m, k, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix B(k, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices
    A.fillValue(1.0f);
    B.fillValue(1.0f);
    C.fillValue(0.0f);

    std::cout << "Testing BIAS operations..." << std::endl;

    // Test 1: Just BIAS operations
    {
        try {
            std::cout << "Creating UAL and plan..." << std::endl;
            std::unique_ptr<IUal> ual_dlp = UalFactory::createUal(UALType::DLP);
            auto                  plan    = ual_dlp->createPlan();
            plan->configureFrom(A, B, C, MatrixType::f32);

            std::cout << "Creating bias matrix..." << std::endl;
            auto bias1 = Matrix::fromVector(std::vector<float>{ 1.0f, 2.0f });
            std::cout << "Adding bias operation..." << std::endl;
            plan->addPostOp(createBias().setBias(bias1).build());

            std::cout << "Preparing plan..." << std::endl;
            plan->prepare();

            std::cout << "Executing plan with BIAS..." << std::endl;
            UALError status = plan->executeWith(A, B, C);

            std::cout << "BIAS test result: "
                      << (status == UALError::UAL_SUCCESS ? "SUCCESS"
                                                          : "FAILED")
                      << std::endl;
            EXPECT_EQ(status, UALError::UAL_SUCCESS);
        } catch (const std::exception& e) {
            std::cout << "Exception in BIAS test: " << e.what() << std::endl;
            FAIL() << "Exception in BIAS test: " << e.what();
        }
    }

    std::cout << "Testing SCALE operations..." << std::endl;

    // Test 2: SCALE operations with scale factor
    {
        try {
            std::cout << "Creating UAL and plan..." << std::endl;
            std::unique_ptr<IUal> ual_dlp = UalFactory::createUal(UALType::DLP);
            auto                  plan    = ual_dlp->createPlan();
            plan->configureFrom(A, B, C, MatrixType::f32);

            std::cout << "Creating scale operation with scale factor..."
                      << std::endl;
            auto scale = Matrix::fromVector(std::vector<float>{ 1.5f });
            std::cout << "Adding scale operation..." << std::endl;
            plan->addPostOp(createScale()
                                .setScaleFactor(scale)
                                .setScaleFactorDim(ParamDim::PerTensor)
                                .build());

            std::cout << "Preparing plan..." << std::endl;
            plan->prepare();

            std::cout << "Executing plan with SCALE..." << std::endl;
            UALError status = plan->executeWith(A, B, C);

            std::cout << "Scale test result: "
                      << (status == UALError::UAL_SUCCESS ? "SUCCESS"
                                                          : "FAILED")
                      << std::endl;
            EXPECT_EQ(status, UALError::UAL_SUCCESS);
        } catch (const std::exception& e) {
            std::cout << "Exception in Scale test: " << e.what() << std::endl;
            FAIL() << "Exception in Scale test: " << e.what();
        }
    }
}

// Comprehensive PostOps comparison test
TEST(GEMMTest, PostOpsComprehensiveComparison)
{
    // Test setup with consistent initialization
    md_t m = 4;
    md_t n = 4;
    md_t k = 4;

    // Create matrices for DLP
    Matrix A_dlp(m, k, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix B_dlp(k, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C_dlp(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);

    // Create matrices for REF (identical to DLP)
    Matrix A_ref(m, k, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix B_ref(k, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C_ref(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices with consistent values
    A_dlp.fillValue(0.5f);
    B_dlp.fillValue(0.2f);
    C_dlp.fillValue(0.0f);

    A_ref.fillValue(0.5f);
    B_ref.fillValue(0.2f);
    C_ref.fillValue(0.0f);

    // Test DLP implementation with plan API
    std::unique_ptr<IUal> ual_dlp = UalFactory::createUal(UALType::DLP);
    ASSERT_TRUE(ual_dlp != nullptr) << "Failed to create DLP UAL";
    auto dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A_dlp, B_dlp, C_dlp, MatrixType::f32);

    // Add ReLU and bias operations to DLP plan
    dlp_plan->addPostOp(createRelu().build());
    auto bias_dlp =
        Matrix::fromVector(std::vector<float>{ 1.0f, 2.0f, 3.0f, 4.0f });
    dlp_plan->addPostOp(createBias().setBias(bias_dlp).build());

    dlp_plan->prepare();
    UALError dlp_status = dlp_plan->executeWith(A_dlp, B_dlp, C_dlp);
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with PostOps should succeed";

    // Test REF implementation with plan API
    std::unique_ptr<IUal> ual_ref = UalFactory::createUal(UALType::REF);
    ASSERT_TRUE(ual_ref != nullptr) << "Failed to create REF UAL";
    auto ref_plan = ual_ref->createPlan();
    ref_plan->configureFrom(A_ref, B_ref, C_ref, MatrixType::f32);

    // Add identical operations to REF plan
    ref_plan->addPostOp(createRelu().build());
    auto bias_ref =
        Matrix::fromVector(std::vector<float>{ 1.0f, 2.0f, 3.0f, 4.0f });
    ref_plan->addPostOp(createBias().setBias(bias_ref).build());

    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A_ref, B_ref, C_ref);
    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS)
        << "REF GEMM with PostOps should succeed";

    // Compare results (both should have applied the same PostOps)
    C_dlp.setK(k);
    C_ref.setK(k);
    EXPECT_EQ(C_dlp, C_ref)
        << "DLP and REF should produce identical results with same PostOps";

    std::cout << "Comprehensive PostOps comparison test completed!"
              << std::endl;
}

// Test for UAL type validation with plan API
TEST(GEMMTest, PostOpsUALTypeValidation)
{
    // Test setup
    md_t m = 2;
    md_t n = 2;
    md_t k = 2;

    Matrix A(m, k, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix B(k, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C_dlp(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C_ref(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);

    A.fillValue(1.0f);
    B.fillValue(1.0f);
    C_dlp.fillValue(0.0f);
    C_ref.fillValue(0.0f);

    // Test: DLP UAL plan with PostOps (should succeed)
    std::unique_ptr<IUal> ual_dlp  = UalFactory::createUal(UALType::DLP);
    auto                  dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A, B, C_dlp, MatrixType::f32);
    dlp_plan->addPostOp(createRelu().build());
    dlp_plan->prepare();
    UALError dlp_status = dlp_plan->executeWith(A, B, C_dlp);
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP UAL plan with PostOps should succeed";

    // Test: REF UAL plan with PostOps (should succeed)
    std::unique_ptr<IUal> ual_ref  = UalFactory::createUal(UALType::REF);
    auto                  ref_plan = ual_ref->createPlan();
    ref_plan->configureFrom(A, B, C_ref, MatrixType::f32);
    ref_plan->addPostOp(createRelu().build());
    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A, B, C_ref);
    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS)
        << "REF UAL plan with PostOps should succeed";

    std::cout << "UAL type validation test completed!" << std::endl;
}

// ============================================================================
// EMPTY POSTOPS TESTS
// ============================================================================

/**
 * @brief Unit tests for empty post-ops handling in S8 GEMM with column-major
 * layout
 *
 * This test validates the fix for the issue where cartesian product generation
 * creates empty post-ops objects (non-null pointers with zero operations).
 * The test ensures that:
 * 1. Empty post-ops are treated as "no post-ops"
 * 2. S8 + column-major + empty post-ops is allowed (not rejected)
 * 3. S8 + column-major + actual post-ops is correctly rejected
 */

class EmptyPostOpsTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        ual_dlp = UalFactory::createUal(UALType::DLP);
        ual_ref = UalFactory::createUal(UALType::REF);
        ASSERT_NE(ual_dlp, nullptr);
        ASSERT_NE(ual_ref, nullptr);
    }

    std::shared_ptr<IUal> ual_dlp;
    std::shared_ptr<IUal> ual_ref;
};

/**
 * @brief Test S8 GEMM with column-major layout and empty post-ops
 *
 * This test verifies that when post-ops objects are non-null but contain
 * zero operations (as generated by cartesian product), they are treated
 * as "no post-ops" and the GEMM operation succeeds.
 */
TEST_F(EmptyPostOpsTest, S8_ColumnMajor_EmptyPostOps_ShouldSucceed)
{
    // Create matrices with S8 type and column-major layout
    const md_t m = 4, n = 4, k = 4;
    Matrix     A(m, k, MatrixType::s8, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix     B(k, n, MatrixType::s8, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix C_dlp(m, n, MatrixType::s32, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix C_ref(m, n, MatrixType::s32, MatrixLayout::COLUMN_MAJOR, -1, false);

    // Initialize matrices with simple values
    A.fillValue(2);
    B.fillValue(3);
    C_dlp.fillValue(0);
    C_ref.fillValue(0);

    // Execute GEMM with empty post-ops (plan with no post-ops added)
    auto dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A, B, C_dlp, MatrixType::s32);
    dlp_plan->prepare();
    UALError dlp_status = dlp_plan->executeWith(A, B, C_dlp);

    auto ref_plan = ual_ref->createPlan();
    ref_plan->configureFrom(A, B, C_ref, MatrixType::s32);
    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A, B, C_ref);

    // Skip test if DLP GEMM is not supported (e.g., AVX512_VNNI for INT8)
    if (dlp_status == UALError::UAL_NOT_SUPPORTED) {
        GTEST_SKIP() << "DLP GEMM not supported for S8 on this processor";
    }

    // Both implementations should succeed
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with empty post-ops should succeed for S8 + column-major";
    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS)
        << "REF GEMM with empty post-ops should succeed for S8 + column-major";

    // Results should match
    if (dlp_status == UALError::UAL_SUCCESS
        && ref_status == UALError::UAL_SUCCESS) {
        auto compare_result = C_dlp.compare(C_ref);
        EXPECT_TRUE(compare_result.equal)
            << "DLP and REF results should match for empty post-ops";
    }
}

/**
 * @brief Test S8 GEMM with column-major layout and no post-ops (nullptr)
 *
 * This test verifies the baseline case where no post-ops are provided at all.
 */
TEST_F(EmptyPostOpsTest, S8_ColumnMajor_NoPostOps_ShouldSucceed)
{
    // Create matrices with S8 type and column-major layout
    const md_t m = 4, n = 4, k = 4;
    Matrix     A(m, k, MatrixType::s8, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix     B(k, n, MatrixType::s8, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix C_dlp(m, n, MatrixType::s32, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix C_ref(m, n, MatrixType::s32, MatrixLayout::COLUMN_MAJOR, -1, false);

    // Initialize matrices
    A.fillValue(2);
    B.fillValue(3);
    C_dlp.fillValue(0);
    C_ref.fillValue(0);

    // Execute GEMM with no post-ops (plan-based) - should succeed
    auto dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A, B, C_dlp, MatrixType::s32);
    dlp_plan->prepare();
    UALError dlp_status = dlp_plan->executeWith(A, B, C_dlp);

    auto ref_plan = ual_ref->createPlan();
    ref_plan->configureFrom(A, B, C_ref, MatrixType::s32);
    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A, B, C_ref);

    // Skip test if DLP GEMM is not supported (e.g., AVX512_VNNI for INT8)
    if (dlp_status == UALError::UAL_NOT_SUPPORTED) {
        GTEST_SKIP() << "DLP GEMM not supported for S8 on this processor";
    }

    // Both implementations should succeed
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with no post-ops should succeed for S8 + column-major";
    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS)
        << "REF GEMM with no post-ops should succeed for S8 + column-major";

    // Results should match
    if (dlp_status == UALError::UAL_SUCCESS
        && ref_status == UALError::UAL_SUCCESS) {
        auto compare_result = C_dlp.compare(C_ref);
        EXPECT_TRUE(compare_result.equal)
            << "DLP and REF results should match for no post-ops";
    }
}

/**
 * @brief Test S8 GEMM with column-major layout and actual post-ops
 *
 * This test verifies that when post-ops contain actual operations,
 * the S8 + column-major combination is correctly rejected.
 */
TEST_F(EmptyPostOpsTest, S8_ColumnMajor_ActualPostOps_ShouldFail)
{
    // Create matrices with S8 type and column-major layout
    const md_t m = 4, n = 4, k = 4;
    Matrix     A(m, k, MatrixType::s8, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix     B(k, n, MatrixType::s8, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix C_dlp(m, n, MatrixType::s32, MatrixLayout::COLUMN_MAJOR, -1, false);

    // Initialize matrices
    A.fillValue(2);
    B.fillValue(3);
    C_dlp.fillValue(0);

    // Create plan with actual post-ops (Relu)
    auto dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A, B, C_dlp, MatrixType::s32);
    dlp_plan->addPostOp(createRelu().build());
    dlp_plan->prepare();

    // Execute GEMM with actual post-ops - should be not supported
    UALError dlp_status = dlp_plan->executeWith(A, B, C_dlp);

    // DLP should return NOT_SUPPORTED for S8 + column-major + post-ops
    // (either because ISA not supported, or because post-ops not supported for
    // S8+column-major)
    EXPECT_EQ(dlp_status, UALError::UAL_NOT_SUPPORTED)
        << "DLP GEMM with actual post-ops should fail for S8 + column-major";
}

/**
 * @brief Test that empty and nullptr post-ops produce identical results
 *
 * This test ensures that empty post-ops and nullptr post-ops are truly
 * equivalent in behavior.
 */
TEST_F(EmptyPostOpsTest, EmptyPostOps_EquivalentTo_NullptrPostOps)
{
    // Create matrices
    const md_t m = 8, n = 8, k = 8;
    Matrix     A(m, k, MatrixType::s8, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix     B(k, n, MatrixType::s8, MatrixLayout::COLUMN_MAJOR, -1, false);
    Matrix     C_empty(m, n, MatrixType::s32, MatrixLayout::COLUMN_MAJOR, -1,
                       false);
    Matrix C_null(m, n, MatrixType::s32, MatrixLayout::COLUMN_MAJOR, -1, false);

    // Initialize with deterministic values
    A.fillRandom(42);
    B.fillRandom(43);
    C_empty.fillValue(0);
    C_null.fillValue(0);

    // Execute GEMM with empty plan (no post-ops) and another empty plan
    auto plan_empty = ual_dlp->createPlan();
    plan_empty->configureFrom(A, B, C_empty, MatrixType::s32);
    plan_empty->prepare();
    UALError status_empty = plan_empty->executeWith(A, B, C_empty);

    auto plan_null = ual_dlp->createPlan();
    plan_null->configureFrom(A, B, C_null, MatrixType::s32);
    plan_null->prepare();
    UALError status_null = plan_null->executeWith(A, B, C_null);

    // Skip test if DLP GEMM is not supported (e.g., AVX512_VNNI for INT8)
    if (status_empty == UALError::UAL_NOT_SUPPORTED
        || status_null == UALError::UAL_NOT_SUPPORTED) {
        GTEST_SKIP() << "DLP GEMM not supported for S8 on this processor";
    }

    // Both should succeed
    ASSERT_EQ(status_empty, UALError::UAL_SUCCESS);
    ASSERT_EQ(status_null, UALError::UAL_SUCCESS);

    // Results should be identical
    auto compare_result = C_empty.compare(C_null);
    EXPECT_TRUE(compare_result.equal)
        << "Empty post-ops and no post-ops should produce identical results";
}

/**
 * @brief Test S8 GEMM with row-major layout and empty post-ops
 *
 * This test verifies that empty post-ops work correctly with row-major layout.
 * Unlike column-major, S8 + row-major supports post-ops, so this tests that
 * empty post-ops are handled correctly in that context.
 */
TEST_F(EmptyPostOpsTest, S8_RowMajor_EmptyPostOps_ShouldSucceed)
{
    // Create matrices with S8 type and row-major layout
    const md_t m = 4, n = 4, k = 4;
    Matrix     A(m, k, MatrixType::s8, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     B(k, n, MatrixType::s8, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     C_dlp(m, n, MatrixType::s32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     C_ref(m, n, MatrixType::s32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices with simple values
    A.fillValue(2);
    B.fillValue(3);
    C_dlp.fillValue(0);
    C_ref.fillValue(0);

    // Execute GEMM with empty post-ops (plan with no post-ops added)
    auto dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A, B, C_dlp, MatrixType::s32);
    dlp_plan->prepare();
    UALError dlp_status = dlp_plan->executeWith(A, B, C_dlp);

    auto ref_plan = ual_ref->createPlan();
    ref_plan->configureFrom(A, B, C_ref, MatrixType::s32);
    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A, B, C_ref);

    // Skip test if DLP GEMM is not supported (e.g., AVX512_VNNI for INT8)
    if (dlp_status == UALError::UAL_NOT_SUPPORTED) {
        GTEST_SKIP() << "DLP GEMM not supported for S8 on this processor";
    }

    // Both implementations should succeed
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with empty post-ops should succeed for S8 + row-major";
    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS)
        << "REF GEMM with empty post-ops should succeed for S8 + row-major";

    // Results should match
    if (dlp_status == UALError::UAL_SUCCESS
        && ref_status == UALError::UAL_SUCCESS) {
        auto compare_result = C_dlp.compare(C_ref);
        EXPECT_TRUE(compare_result.equal)
            << "DLP and REF results should match for empty post-ops";
    }
}

/**
 * @brief Test S8 GEMM with row-major layout and no post-ops (nullptr)
 *
 * This test verifies the baseline case for row-major layout where no post-ops
 * are provided at all.
 */
TEST_F(EmptyPostOpsTest, S8_RowMajor_NoPostOps_ShouldSucceed)
{
    // Create matrices with S8 type and row-major layout
    const md_t m = 4, n = 4, k = 4;
    Matrix     A(m, k, MatrixType::s8, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     B(k, n, MatrixType::s8, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     C_dlp(m, n, MatrixType::s32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     C_ref(m, n, MatrixType::s32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices
    A.fillValue(2);
    B.fillValue(3);
    C_dlp.fillValue(0);
    C_ref.fillValue(0);

    // Execute GEMM with no post-ops using plan API - should succeed
    auto dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A, B, C_dlp, MatrixType::s32);
    dlp_plan->prepare();
    UALError dlp_status = dlp_plan->executeWith(A, B, C_dlp);

    auto ref_plan = ual_ref->createPlan();
    ref_plan->configureFrom(A, B, C_ref, MatrixType::s32);
    ref_plan->prepare();
    UALError ref_status = ref_plan->executeWith(A, B, C_ref);

    // Skip test if DLP GEMM is not supported (e.g., AVX512_VNNI for INT8)
    if (dlp_status == UALError::UAL_NOT_SUPPORTED) {
        GTEST_SKIP() << "DLP GEMM not supported for S8 on this processor";
    }

    // Both implementations should succeed
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with no post-ops should succeed for S8 + row-major";
    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS)
        << "REF GEMM with no post-ops should succeed for S8 + row-major";

    // Results should match
    if (dlp_status == UALError::UAL_SUCCESS
        && ref_status == UALError::UAL_SUCCESS) {
        auto compare_result = C_dlp.compare(C_ref);
        EXPECT_TRUE(compare_result.equal)
            << "DLP and REF results should match for no post-ops";
    }
}

/**
 * @brief Test S8 GEMM with row-major layout and actual post-ops
 *
 * This test verifies that S8 + row-major supports actual post-ops (unlike
 * column-major which doesn't). This ensures our empty post-ops fix doesn't
 * break the legitimate use case.
 */
TEST_F(EmptyPostOpsTest, S8_RowMajor_ActualPostOps_ShouldSucceed)
{
    // Create matrices with S8 type and row-major layout
    const md_t m = 4, n = 4, k = 4;
    Matrix     A(m, k, MatrixType::s8, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     B(k, n, MatrixType::s8, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     C_dlp(m, n, MatrixType::s32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     C_ref(m, n, MatrixType::s32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize matrices
    A.fillValue(2);
    B.fillValue(3);
    C_dlp.fillValue(0);
    C_ref.fillValue(0);

    // Create plans with actual post-ops (Relu)
    auto dlp_plan = ual_dlp->createPlan();
    dlp_plan->configureFrom(A, B, C_dlp, MatrixType::s32);
    dlp_plan->addPostOp(createRelu().build());
    dlp_plan->prepare();

    auto ref_plan = ual_ref->createPlan();
    ref_plan->configureFrom(A, B, C_ref, MatrixType::s32);
    ref_plan->addPostOp(createRelu().build());
    ref_plan->prepare();

    // Execute GEMM with actual post-ops - should succeed for row-major
    UALError dlp_status = dlp_plan->executeWith(A, B, C_dlp);
    UALError ref_status = ref_plan->executeWith(A, B, C_ref);

    // Skip test if DLP GEMM is not supported (e.g., AVX512_VNNI for INT8)
    if (dlp_status == UALError::UAL_NOT_SUPPORTED) {
        GTEST_SKIP() << "DLP GEMM not supported for S8 on this processor";
    }

    // Both should succeed (S8 + row-major + post-ops is supported)
    EXPECT_EQ(dlp_status, UALError::UAL_SUCCESS)
        << "DLP GEMM with actual post-ops should succeed for S8 + row-major";
    EXPECT_EQ(ref_status, UALError::UAL_SUCCESS)
        << "REF GEMM with actual post-ops should succeed for S8 + row-major";

    // Results should match
    if (dlp_status == UALError::UAL_SUCCESS
        && ref_status == UALError::UAL_SUCCESS) {
        auto compare_result = C_dlp.compare(C_ref);
        EXPECT_TRUE(compare_result.equal)
            << "DLP and REF results should match for actual post-ops";
    }
}

/**
 * @brief Test that empty and nullptr post-ops produce identical results for
 * row-major
 *
 * This test ensures consistency between empty post-ops and nullptr post-ops
 * for row-major layout.
 */
TEST_F(EmptyPostOpsTest, RowMajor_EmptyPostOps_EquivalentTo_NullptrPostOps)
{
    // Create matrices with row-major layout
    const md_t m = 8, n = 8, k = 8;
    Matrix     A(m, k, MatrixType::s8, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix     B(k, n, MatrixType::s8, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C_empty(m, n, MatrixType::s32, MatrixLayout::ROW_MAJOR, -1, false);
    Matrix C_null(m, n, MatrixType::s32, MatrixLayout::ROW_MAJOR, -1, false);

    // Initialize with deterministic values
    A.fillRandom(42);
    B.fillRandom(43);
    C_empty.fillValue(0);
    C_null.fillValue(0);

    // Execute GEMM with two separate plans (both with no post-ops)
    auto plan_empty = ual_dlp->createPlan();
    plan_empty->configureFrom(A, B, C_empty, MatrixType::s32);
    plan_empty->prepare();
    UALError status_empty = plan_empty->executeWith(A, B, C_empty);

    auto plan_null = ual_dlp->createPlan();
    plan_null->configureFrom(A, B, C_null, MatrixType::s32);
    plan_null->prepare();
    UALError status_null = plan_null->executeWith(A, B, C_null);

    // Skip test if DLP GEMM is not supported (e.g., AVX512_VNNI for INT8)
    if (status_empty == UALError::UAL_NOT_SUPPORTED
        || status_null == UALError::UAL_NOT_SUPPORTED) {
        GTEST_SKIP() << "DLP GEMM not supported for S8 on this processor";
    }

    // Both should succeed
    ASSERT_EQ(status_empty, UALError::UAL_SUCCESS);
    ASSERT_EQ(status_null, UALError::UAL_SUCCESS);

    // Results should be identical
    auto compare_result = C_empty.compare(C_null);
    EXPECT_TRUE(compare_result.equal)
        << "Two plans with no post-ops should produce identical results for "
           "row-major";
}

// Test for TANH post-op sign preservation and monotonicity near zero.
// Regression test for CPUPL-8765: the polynomial/exp path used by the JIT
// TANH implementation can produce a slightly negative "magnitude" near zero,
// which can invert sign and break oddness/monotonicity.
TEST(TanhPostOp, PreservesSignAndMonotonicityNearZero)
{
    constexpr md_t n = 9;
    constexpr md_t m = 4;
    constexpr md_t k = 4;

    constexpr std::array<float, n> inputs = {
        -1.0e-6f, -1.0e-7f, -1.0e-8f, -1.0e-9f, 0.0f,
        1.0e-9f,  1.0e-8f,  1.0e-7f,  1.0e-6f,
    };

    // A is chosen so that each output row equals the raw `inputs` vector,
    // i.e. A(i, 0) = 1 and all other entries are 0, while B's first row
    // holds `inputs` and all other rows are 0.
    std::vector<std::vector<float>> aData(m, std::vector<float>(k, 0.0f));
    for (md_t i = 0; i < m; ++i) {
        aData[i][0] = 1.0f;
    }
    std::vector<std::vector<float>> bData(k, std::vector<float>(n, 0.0f));
    bData[0].assign(inputs.begin(), inputs.end());

    Matrix A = Matrix::fromData<float>(aData, MatrixType::f32);
    Matrix B = Matrix::fromData<float>(bData, MatrixType::f32);

    for (const bool withBias : { false, true }) {
        SCOPED_TRACE(withBias ? "BIAS(0) -> TANH" : "TANH");

        Matrix C(m, n, MatrixType::f32, MatrixLayout::ROW_MAJOR, -1, false);
        C.fillValue(0.0f);

        std::unique_ptr<IUal> ual_dlp = UalFactory::createUal(UALType::DLP);
        auto                  plan    = ual_dlp->createPlan();
        plan->configureFrom(A, B, C, MatrixType::f32);

        if (withBias) {
            Matrix bias = Matrix::vector(std::vector<float>(n, 0.0f));
            plan->addPostOp(createBias().setBias(bias).build());
        }
        plan->addPostOp(createTanh().build());

        plan->prepare();
        UALError status = plan->executeWith(A, B, C);
        if (status == UALError::UAL_NOT_SUPPORTED) {
            GTEST_SKIP()
                << "DLP GEMM with TANH post-op not supported on this processor";
        }
        ASSERT_EQ(status, UALError::UAL_SUCCESS);

        const float* output = reinterpret_cast<const float*>(C.getData());

        // A replicates the same TANH input across every row, so all rows of
        // the output must be identical to row 0.
        for (md_t row = 1; row < m; ++row) {
            for (md_t col = 0; col < n; ++col) {
                EXPECT_FLOAT_EQ(output[(size_t)row * n + col], output[col]);
            }
        }

        for (md_t col = 0; col < n; ++col) {
            EXPECT_EQ(std::signbit(output[col]), std::signbit(inputs[col]));
        }
        EXPECT_FLOAT_EQ(output[n / 2], 0.0f);

        for (md_t col = 1; col < n; ++col) {
            EXPECT_LE(output[col - 1], output[col]);
        }
        for (md_t col = 0; col < n / 2; ++col) {
            EXPECT_FLOAT_EQ(output[col], -output[n - 1 - col]);
        }
    }
}

// ============================================================================
// MAIN FUNCTION WITH ARGUMENT PARSING
// ============================================================================

int
main(int argc, char** argv)
{
    // Guard-page mode forks a child process per test case so a genuine OOB
    // SIGSEGV in one case cannot abort the whole suite. Force single-threaded
    // execution in that mode: forking a multithreaded (OpenMP) process is both
    // slow (every child re-creates the thread pool) and unsafe (only the
    // forking thread survives in the child). Pinning to one thread here —
    // before any UAL / OpenMP initialization — makes DLP_TEST_GUARD_PAGE=1 fast
    // and fork-safe regardless of the caller's environment. Default (non-guard)
    // runs are untouched and keep full multithreading.
#if defined(__linux__)
    // setenv + fork-based guard isolation are POSIX-only; guard mode itself is
    // Linux-only (see allocator.cc / runGemmCaseGuarded), so this block is
    // compiled out on Windows/MSVC where setenv() does not exist.
    if (dlp::testing::framework::guard_page_enabled()) {
        setenv("OMP_NUM_THREADS", "1", /*overwrite=*/1);
    }
#endif

    // A config that exercises single-thread-only leaves declares it. Refuse
    // to run on a wider thread team rather than pass on the framework path.
    if (std::getenv("DLP_REQUIRE_SINGLE_THREAD") != nullptr) {
#ifdef _OPENMP
        const int threads = omp_get_max_threads();
#else
        const int threads = 1;
#endif
        if (threads != 1) {
            std::cerr << "DLP_REQUIRE_SINGLE_THREAD set, but the team has "
                      << threads << " threads\n";
            return 2;
        }
        // DLP_NUM_THREADS and the inherited way counts outrank OpenMP, so a
        // single OpenMP team is not on its own enough to keep one thread.
        for (const char* var :
             { "DLP_NUM_THREADS", "DLP_IC_NT", "DLP_JC_NT" }) {
            const char* const value = std::getenv(var);
            if ((value != nullptr) && (std::string(value) != "1")) {
                std::cerr << "DLP_REQUIRE_SINGLE_THREAD set, but " << var
                          << " is " << value << "\n";
                return 2;
            }
        }
    }

    // Parse custom arguments before GoogleTest processes them
    auto parser = dlp::testing::utils::ArgParser::parseTestArgs(argc, argv);

    // Handle help request - show our custom help first, then let GoogleTest
    // show its help
    if (parser.helpRequested()) {
        parser.printUsage(argv[0]);
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "GoogleTest Help:" << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        // Don't return here - let GoogleTest handle --help naturally below
    }

    // Initialize global UAL configuration from command-line arguments
    try {
        std::string ual_test_str = parser.getUalTest("DLP"); // Default: DLP
        std::string ual_ref_str  = parser.getUalRef("REF");  // Default: REF

        g_test_config.ual_test_type = ArgParser::parseUALType(ual_test_str);
        g_test_config.ual_ref_type  = ArgParser::parseUALType(ual_ref_str);

        // Print configuration
        std::cout << std::string(60, '=') << "\n";
        g_test_config.print();
        std::cout << std::string(60, '=') << "\n";

    } catch (const std::invalid_argument& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        std::cerr << "Valid UAL types: DLP, REF, MKL, ONEDNN\n";
        std::cerr << "Use --help for usage information\n";
        return 1;
    }

    // Set verbosity level from command-line arguments
    g_verbosity_level = parser.getVerbosityLevel();
    if (g_verbosity_level > VerbosityLevel::SILENT) {
        std::cout << "Verbosity level: " << g_verbosity_level << std::endl;
    }

    // Resolve the YAML configuration file paths. Multiple files may be provided
    // via repeated -f/--file flags and/or comma-separated values. The built-in
    // default (g_yaml_config_files) is threaded through getYamlFiles() so it is
    // only used when no -f/--file flag was given. Non-existent files passed via
    // -f are skipped with a warning.
    const std::string default_yaml =
        g_yaml_config_files.empty() ? std::string() : g_yaml_config_files[0];
    std::vector<std::string> yaml_files = parser.getYamlFiles(default_yaml);

    if (yaml_files.empty()) {
        // Reaching here means either the user explicitly passed -f but every
        // supplied path was invalid, or the default itself is missing. In
        // either case fail loudly rather than silently running a different
        // suite (e.g. a mistyped -f path in CI must not pass by running the
        // default configuration).
        std::cerr << "Error: No valid YAML configuration file(s) provided!"
                  << std::endl;
        if (parser.hasYamlFileArg()) {
            std::cerr << "All paths given via -f/--file were invalid."
                      << std::endl;
        }
        std::cerr << "Please check the file path(s) or run with -h for usage "
                     "information."
                  << std::endl;
        return 1;
    }

    g_yaml_config_files = yaml_files;
    if (parser.hasYamlFileArg()) {
        std::cout << "Using YAML configuration file(s):" << std::endl;
    } else {
        std::cout << "Using default YAML configuration file(s):" << std::endl;
    }
    for (const auto& f : g_yaml_config_files) {
        std::cout << "  - " << f << std::endl;
    }

    // Initialize GoogleTest with remaining arguments
    ::testing::InitGoogleTest(&argc, argv);

    // If help was requested, GoogleTest has already shown its help, so we can
    // exit
    if (parser.helpRequested()) {
        return 0;
    }

    // Run all tests
    return RUN_ALL_TESTS();
}
