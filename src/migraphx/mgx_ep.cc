// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#endif

#include <gsl/span>
#include <gsl/util>

#include <migraphx/migraphx.hpp>
#include <migraphx/version.h>

#include "common/constants.h"
#include "common/enumerate.h"
#include "common/env_var.h"
#include "common/murmurhash3.h"
#include "common/ort_graph_to_proto.h"
#include "common/telemetry.h"

#include "hip/allocator.h"
#include "hip/stream_support.h"

#include "mgx_dynamic_batch.h"
#include "mgx_ep.h"
#include "mgx_ep_ctx.h"
#include "mgx_hip_graph.h"
#include "mgx_info.h"
#include "mgx_mlss_heuristics.h"
#include "mgx_precompile.h"
#include "mgx_program_ops.h"
#include "mgx_utils.h"

namespace mgx_ep {

const char* ExecutionProvider::GetName() const noexcept {
    return ep_name_.c_str();
}

namespace {

enum class EpContextEmbedMode : std::int64_t {
    File = 0,
    Embedded = 1,
};

fs::path CreateTemporaryDirectory() {
    static std::atomic_size_t sequence{};
    const auto timestamp{std::chrono::steady_clock::now().time_since_epoch().count()};
    constexpr std::size_t max_attempts{100};
    for (std::size_t attempt{}; attempt < max_attempts; ++attempt) {
        const auto path{fs::temp_directory_path() /
            ("migraphx_ep_" + std::to_string(timestamp) + "_" + std::to_string(sequence++))};
        if (fs::create_directory(path)) {
            return path;
        }
    }
    throw std::runtime_error{"failed to create a unique temporary directory after " +
                             std::to_string(max_attempts) + " attempts"};
}

// HIP's current device is a per-thread setting.  ORT/Triton can run Compile()
// and the compute functions on pool threads that never hit the constructor's
// hipSetDevice (so they default to device 0), which then loads code objects /
// launches kernels on the wrong GPU on a non-zero-device instance -- surfacing
// as "no kernel image is available" / "invalid resource handle".  This RAII
// guard pins the calling thread to the EP's device for the enclosing scope and
// restores the previous device on exit, so the device is set once per call (and
// only when it actually differs) instead of unconditionally on every branch.
// Mirrors the built-in EP's HipDeviceGuard.
struct HipDeviceGuard {
    int prev_{0};
    explicit HipDeviceGuard(int dev) {
        HIP_CALL_THROW(hipGetDevice(&prev_));
        if (dev != prev_) {
            HIP_CALL_THROW(hipSetDevice(dev));
        }
    }
    ~HipDeviceGuard() {
        (void)hipSetDevice(prev_);  // best-effort restore; never throw from a dtor
    }
    HipDeviceGuard(const HipDeviceGuard&) = delete;
    HipDeviceGuard& operator=(const HipDeviceGuard&) = delete;
};

// Stream-ordered device storage for outputs whose extent is only known after the run.
struct DynamicOutputScratch {
    hipStream_t stream{};
    std::vector<void*> buffers{};

    void* Allocate(std::size_t bytes) {
        if (bytes == 0) {
            return nullptr;
        }
        buffers.reserve(buffers.size() + 1);
        void* buffer{nullptr};
        HIP_CALL_THROW(hipMallocAsync(&buffer, bytes, stream));
        buffers.push_back(buffer);
        return buffer;
    }

    ~DynamicOutputScratch() {
        // Stream-ordered: each free runs after the program and the copy-out that use the buffer.
        for (auto* buffer : buffers) {
            (void)hipFreeAsync(buffer, stream);
        }
    }
};
struct arch_graph_mlss_exception {
    std::string_view arch_prefix;
    std::string_view graph_id;
};
constexpr std::array<arch_graph_mlss_exception, 18> kMlssGraphExceptions{{
    {"gfx1150", "3a0532e672db5cf"},
    {"gfx1151", "3a0532e672db5cf"},
    {"gfx1152", "3a0532e672db5cf"},
    {"gfx1153", "3a0532e672db5cf"},
    {"gfx1200", "3a0532e672db5cf"},
    {"gfx1201", "3a0532e672db5cf"},
    {"gfx1150", "c4c5e56652ffbf28"},
    {"gfx1151", "c4c5e56652ffbf28"},
    {"gfx1152", "c4c5e56652ffbf28"},
    {"gfx1153", "c4c5e56652ffbf28"},
    {"gfx1200", "c4c5e56652ffbf28"},
    {"gfx1201", "c4c5e56652ffbf28"},
    {"gfx1151", "67df030d9ebfa160"},
    {"gfx1151", "aa9a41a6ddb96490"},
    {"gfx1151", "978a900bc57a94bc"},
    {"gfx1151", "bc101f5eec4be31a"},
    {"gfx1151", "4810903a8d51b9f3"},
    {"gfx1151", "5a4ab77616ae4199"},
}};

bool GraphIdListContains(std::string_view list, std::string_view graph_id) {
    while (!list.empty()) {
        const auto pos{list.find(',')};
        auto entry{list.substr(0, pos)};
        while (!entry.empty() && std::isspace(static_cast<unsigned char>(entry.front()))) {
            entry.remove_prefix(1);
        }
        while (!entry.empty() && std::isspace(static_cast<unsigned char>(entry.back()))) {
            entry.remove_suffix(1);
        }
        if (!entry.empty() && entry == graph_id) {
            return true;
        }
        if (pos == std::string_view::npos) {
            break;
        }
        list.remove_prefix(pos + 1);
    }
    return false;
}

bool MlssExcludedForGraph(std::string_view gfx, std::string_view graph_id, std::string_view extra_ids) {
    if (GraphIdListContains(extra_ids, graph_id)) {
        return true;
    }
    for (const auto& row : kMlssGraphExceptions) {
        if (row.graph_id == graph_id && gfx.substr(0, row.arch_prefix.size()) == row.arch_prefix) {
            return true;
        }
    }
    return false;
}

// TEMPORARY A/B gate (env ORT_MIGRAPHX_LEGACY_COMPUTE_SYNC). When true, Compute
// keeps the legacy unconditional per-fused-node hipStreamSynchronize. When false
// (default), the hot path stays async and correctness comes from stream-ordered
// copies (DataTransfer issues on the compute stream ORT hands us) plus the single
// per-Run SyncStream::OnSessionRunEnd drain -- matching the built-in EP, which
// never drained per-Compute. Cached once; remove this gate (and the legacy branch)
// once the pipelined path is confirmed. See mgx_ep.h env_var::kLegacyComputeSync.
bool LegacyComputeSyncEnabled() {
    static const bool enabled{
        ParseEnvironmentVariableWithDefault<bool>(env_var::kLegacyComputeSync, false)};
    return enabled;
}

// Post-Compute synchronization for a fused subgraph. With a real compute stream
// (the common Triton path), skip the drain and let the stream-ordered D2H fetch
// plus the per-Run OnSessionRunEnd sync serialize the read; only drain when either
// the legacy gate is on or ORT gave us no stream (null == default stream), where a
// later null-stream copy would not order against a non-blocking producer.
[[nodiscard]] Ort::Status FinishComputeStream(hipStream_t hip_stream) {
    if (LegacyComputeSyncEnabled() || hip_stream == nullptr) {
        HIP_RETURN_IF_ERROR(hipStreamSynchronize(hip_stream));
    }
    return STATUS_OK;
}

ONNXTensorElementDataType GetElementType(const Ort::ConstTypeInfo& type_info) {
    switch (type_info.GetONNXType()) {
    case ONNX_TYPE_TENSOR:
    case ONNX_TYPE_SPARSETENSOR:
        return type_info.GetTensorTypeAndShapeInfo().GetElementType();
    case ONNX_TYPE_SEQUENCE:
        return GetElementType(Ort::ConstTypeInfo{type_info.GetSequenceTypeInfo().GetSequenceElementType()});
    case ONNX_TYPE_MAP:
        return GetElementType(Ort::ConstTypeInfo{type_info.GetMapTypeInfo().GetMapValueType()});
    case ONNX_TYPE_OPTIONAL:
        return GetElementType(Ort::ConstTypeInfo{type_info.GetOptionalTypeInfo().GetOptionalElementType()});
    case ONNX_TYPE_OPAQUE:
    case ONNX_TYPE_UNKNOWN:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    }
    THROW("invalid ONNX type");
}

bool IsTypeSupported(const Ort::ConstValueInfo& value_info) {
    switch (GetElementType(value_info.TypeInfo())) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        return true;
    default:
        return false;
    }
}

bool GetMIGraphXType(ONNXTensorElementDataType type, migraphx_shape_datatype_t& mgx_type) {
    mgx_type = migraphx_shape_float_type;
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        mgx_type = migraphx_shape_half_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
        mgx_type = migraphx_shape_bf16_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        mgx_type = migraphx_shape_float_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
        mgx_type = migraphx_shape_double_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ:
        mgx_type = migraphx_shape_fp8e4m3fnuz_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:
        mgx_type = migraphx_shape_fp8e4m3fn_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2:
        mgx_type = migraphx_shape_fp8e5m2_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ:
        mgx_type = migraphx_shape_fp8e5m2fnuz_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1:
        mgx_type = migraphx_shape_fp4x2_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        mgx_type = migraphx_shape_int8_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
        mgx_type = migraphx_shape_int16_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        mgx_type = migraphx_shape_int32_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        mgx_type = migraphx_shape_int64_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        mgx_type = migraphx_shape_uint8_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
        mgx_type = migraphx_shape_uint16_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
        mgx_type = migraphx_shape_uint32_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
        mgx_type = migraphx_shape_uint64_type;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        mgx_type = migraphx_shape_bool_type;
        break;
    default:
    /*    LOG(WARNING) << "unsupported data type " << type
                     << ", fallback to CPU implementation"; */
        return false;
    }
    return true;
}

bool IsAllOnesInitializer(const Ort::ConstValueInfo& value_info) {
    if (!value_info.IsConstantInitializer()) {
        return false;
    }
    Ort::ConstValue value;
    if (!value_info.GetInitializer(value).IsOK()) {
        return false;
    }
    const auto info{value.GetTensorTypeAndShapeInfo()};
    const auto count{info.GetElementCount()};
    const auto is_one{[](auto v) { return v == 1; }};
    switch (info.GetElementType()) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
        const auto* data{value.GetTensorData<int64_t>()};
        return std::all_of(data, data + count, is_one);
    }
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: {
        const auto* data{value.GetTensorData<int32_t>()};
        return std::all_of(data, data + count, is_one);
    }
    default:
        return false;
    }
}

bool IsUnsupportedOpMode(const Ort::ConstGraph& graph, const Ort::ConstNode& node) {
    const auto op_type{node.GetOperatorType()};
    const auto inputs{GetValueInfos(node.GetInputs())};
    if (op_type == "ArgMax" || op_type == "ArgMin") {
        // we do not support select_last_index = 1 for now
        Ort::ConstOpAttr attr;
        const Ort::Status status{node.GetAttributeByName("select_last_index", attr)};
        if (status.IsOK() && attr) {
            if (int64_t value; !attr.GetValue(value).IsOK() || value != 0) {
                return true;
            }
        }
    } else if (op_type == "ConstantOfShape") {
        if (!CanEvalNodeArgument(graph, node, {0})) {
            return true;
        }
    } else if (op_type == "ConvInteger") {
        // only support int8 and uint8 type
        if (inputs.empty()) {
            return true;
        }
        for (const auto& input : inputs) {
            if (!IsInt8Tensor(input) && !IsUint8Tensor(input)) {
                return true;
            }
        }
    } else if (op_type == "Expand") {
        // only supports constant shape input values
        if (!CanEvalNodeArgument(graph, node, {1})) {
            return true;
        }
    } else if (op_type == "MaxPool") {
        // MaxPool "indices" output is not currently supported
        if (GetValueInfos(node.GetOutputs()).size() > 1) {
            return true;
        }
        // ceil_mode and dilations attrs are not supported
        Ort::ConstOpAttr attr;
        Ort::Status status{node.GetAttributeByName("dilations", attr)};
        if (status.IsOK() && attr) {
            std::vector<int64_t> dilations;
            if (!attr.GetValueArray(dilations).IsOK()) {
                return true;
            }
            if (!ranges::all_of(dilations,
                [](int64_t dilation) { return dilation == 1; })) {
                return true;
            }
        }
        // storage order 1 (column major format) is not supported
        status = node.GetAttributeByName("storage_order", attr);
        if (status.IsOK() && attr) {
            if (int64_t value; !attr.GetValue(value).IsOK() || value != 0) {
                return true;
            }
        }
    } else if (op_type == "MatMulInteger") {
        if (inputs.empty()) {
            return true;
        }
        // only support int8 and uint8 type
        for (const auto& input : inputs) {
            if (!IsInt8Tensor(input) && !IsUint8Tensor(input)) {
                return true;
            }
        }
    } else if (op_type == "OneHot") {
        if (!CanEvalNodeArgument(graph, node, {1})) {
            return true;
        }
    } else if (op_type == "Pad") {
        // if pad size is not constant, migraphx cannot support
        if (inputs.size() >= 2) {
            if (!CanEvalNodeArgument(graph, node, {1})) {
                return true;
            }
        }
        static const std::set<std::string_view> allowed_modes{
            "constant", "reflect", "edge"
        };
        Ort::ConstOpAttr attr;
        Ort::Status status{node.GetAttributeByName("mode", attr)};
        if (status.IsOK() && attr) {
            if (std::string mode; !attr.GetValue(mode).IsOK() || allowed_modes.count(mode) == 0) {
                return true;
            }
        }
    } else if (op_type == "Range") {
        std::vector<std::size_t> v(inputs.size());
        std::iota(v.begin(), v.end(), 0);
        if (!CanEvalNodeArgument(graph, node, v)) {
            return true;
        }
    } else if (op_type == "Reshape") {
        if (inputs.size() == 2) {
            if (CanEvalNodeArgument(graph, node, {1})) {
                return false;
            }
        }
    } else if (op_type == "Resize" || op_type == "Upsample") {
        Ort::ConstOpAttr attr;
        Ort::Status status{node.GetAttributeByName("coordinate_transformation_mode", attr)};
        if (status.IsOK() && attr) {
            if (std::string value; !attr.GetValue(value).IsOK() || value == "tf_crop_and_resize") {
                return true;
            }
        }
        status = node.GetAttributeByName("mode", attr);
        if (status.IsOK() && attr) {
            if (std::string value; !attr.GetValue(value).IsOK() || value == "cubic") {
                return true;
            }
        }
    } else if (op_type == "ReduceSum") {
        if (inputs.size() == 2) {
            return !CanEvalNodeArgument(graph, node, {1});
        }
    } else if (op_type == "Slice") {
        // MIGraphX takes runtime starts/ends/axes only when steps are absent or all ones;
        // GetInputs() keeps omitted optional inputs as null, so index 4 is always steps.
        const auto raw_inputs{node.GetInputs()};
        // MIGraphX's slice op cannot combine run-time axes with other bound inputs.
        if (raw_inputs.size() > 3 && raw_inputs[3] != nullptr &&
            !CanEvalNodeArgument(graph, node, {3})) {
            return true;
        }
        const bool unit_steps{raw_inputs.size() < 5 || raw_inputs[4] == nullptr ||
            IsAllOnesInitializer(raw_inputs[4])};
        if (!unit_steps) {
            std::vector<std::size_t> v(inputs.size());
            std::iota(v.begin(), v.end(), 0);
            v.erase(v.begin());
            if (!CanEvalNodeArgument(graph, node, v)) {
                return true;
            }
        }
        Ort::ConstOpAttr s_attr;
        Ort::Status s_status{node.GetAttributeByName("starts", s_attr)};
        Ort::ConstOpAttr e_attr;
        Ort::Status e_status{node.GetAttributeByName("ends", e_attr)};
        if (s_status.IsOK() && s_attr &&e_status.IsOK() && e_attr) {
            std::vector<int64_t> starts;
            if (!s_attr.GetValueArray(starts).IsOK()) {
                return true;
            }
            std::vector<int64_t> ends;
            if (!e_attr.GetValueArray(ends).IsOK()) {
                return true;
            }
            for (const auto& [s, e]: zip(starts, ends)) {
                if (s > e) { return true; }
            }
        }
    } else if (op_type == "Split") {
        // cannot process input dim of 0 size
        for (const auto& input : inputs) {
            const auto shape{input.TypeInfo().GetTensorTypeAndShapeInfo().GetShape()};
            if (!shape.empty() && shape == std::vector<int64_t>{0}) {
                return true;
            }
        }
        if (inputs.size() == 2) {
            return !CanEvalNodeArgument(graph, node, {1});
        }
    } else if (op_type == "Tile") {
        if (!CanEvalNodeArgument(graph, node, {1})) {
            return true;
        }
    } else if (op_type == "TopK") {
        // Run-time K over data with an unknown dim needs ROCm/AMDMIGraphX#5569; drop this once it merges.
        if (!CanEvalNodeArgument(graph, node, {1})) {
            const auto data_shape{GetTensorShape(inputs[0])};
            if (!data_shape.has_value() || data_shape->empty() ||
                !ranges::all_of(*data_shape, [](int64_t dim) { return dim >= 0; })) {
                return true;
            }
        }
    } else if (op_type == "Unsqueeze" || op_type == "Squeeze") {
        if (inputs.size() == 2) {
            return !CanEvalNodeArgument(graph, node, {1});
        }
    }
    // Op doesn't fall into known any of unsupported modes.
    return false;
}

std::unordered_set<size_t> CollectCpuControlFlowBoundaryNodes(
    const std::vector<Ort::ConstNode>& sorted_nodes)
{
    // If/Loop/Scan on CPU. Greater/Cast too so the bool condition is CPU-resident
    std::unordered_set<size_t> boundary_nodes;
    for (const auto& node : sorted_nodes) {
        const auto op_type{node.GetOperatorType()};
        if (op_type == "If" || op_type == "Loop" || op_type == "Scan" ||
            op_type == "Greater" || op_type == "Cast") {
            boundary_nodes.insert(node.GetId());
        }
    }
    return boundary_nodes;
}

std::vector<std::vector<Ort::ConstNode>> GetPartitionedSubgraphs(const std::vector<Ort::ConstNode>& nodes,
    const std::vector<Ort::ConstNode>& unsupported_nodes)
{
    std::vector<std::vector<Ort::ConstNode>> subgraphs;
    auto begin{nodes.begin()};
    for (const auto& unsupported_node : unsupported_nodes) {
        auto it{std::find_if(begin, nodes.end(),
            [&unsupported_node](const Ort::ConstNode& node) {
                return node.GetId() == unsupported_node.GetId();
            })};
        std::vector<Ort::ConstNode> subgraph{begin, it};
        if (!subgraph.empty()) {
            subgraphs.emplace_back(subgraph);
        }
        begin = ++it;
    }
    std::vector<Ort::ConstNode> subgraph{begin, nodes.end()};
    if (!subgraph.empty()) {
        subgraphs.emplace_back(subgraph);
    }
    return subgraphs;
}

Map<size_t> BuildInputNameIndices(const Ort::ConstGraph& graph, const Ort::ConstNode& fused_node) {
    Map<size_t> input_name_indices;
    size_t input_index{};
    const auto add_input = [&](const Ort::ConstValueInfo& input) {
        if (input == nullptr || input.IsConstantInitializer()) {
            return;
        }
        if (input_name_indices.count(input.GetName()) != 0) {
            return;
        }
        input_name_indices.emplace(input.GetName(), input_index++);
    };
    // KernelContext indices: fused boundary inputs, then graph inputs (branch feeds).
    for (const auto& input : GetValueInfos(fused_node.GetInputs())) {
        add_input(input);
    }
    for (const auto& input : GetValueInfos(graph.GetInputs())) {
        add_input(input);
    }
    for (const auto& input : GetValueInfos(fused_node.GetImplicitInputs())) {
        add_input(input);
    }
    return input_name_indices;
}

void* GetGpuInputData(ComputeState& cs, const Ort::KernelContext& ctx, const std::string& name,
    size_t index, const migraphx::shape& prog_shape, hipStream_t stream)
{
    const auto input_tensor{ctx.GetInput(index)};
    const auto mem{input_tensor.GetTensorMemoryInfo()};
    if (mem.GetDeviceType() != OrtMemoryInfoDeviceType_CPU) {
        return const_cast<void*>(input_tensor.GetTensorRawData());
    }

    const std::size_t bytes{prog_shape.bytes()};
    auto& buf{cs.cpu_input_upload_bufs[name]};
    if (buf.data == nullptr || buf.size_bytes < bytes) {
        if (buf.data != nullptr) {
            (void)hipFree(buf.data);
        }
        void* ptr{nullptr};
        HIP_CALL_THROW(hipMalloc(&ptr, bytes));
        buf.data = ptr;
        buf.size_bytes = bytes;
        buf.shape = prog_shape;
    }

    const void* src{input_tensor.GetTensorRawData()};
    if (bytes > 0) {
        if (stream != nullptr) {
            HIP_CALL_THROW(hipMemcpyAsync(buf.data, src, bytes, hipMemcpyHostToDevice, stream));
        } else {
            HIP_CALL_THROW(hipMemcpy(buf.data, src, bytes, hipMemcpyHostToDevice));
        }
    }
    return buf.data;
}

// Populate the direct-bind binding cache for the current compiled shape.  Walks
// the program parameters once, recording each input's (name, ORT index, shape),
// each output's (name, ORT index, shape), and whether a "scratch" parameter is
// present (plus its shape) so the hot path can rebind and allocate scratch without
// per-call name lookups or a scratch scan.  Any parameter that is not an input,
// output, or "scratch" is simply skipped, as in the built-in EP -- the direct path
// is taken whenever it is configured (no per-shape eligibility gate).  Inputs are
// recorded straight from the program's parameter shapes (name, ORT index,
// mgx_shape) with no ORT tensor introspection: under Triton's GPU-first io-binding
// they are device-resident and their dtype matches the compiled program by
// construction, mirroring the built-in EP's populate-once design.
void PopulateDirectCaches(DirectBindCache& dbc,
    const migraphx::program_parameter_shapes& param_shapes,
    const Map<std::size_t>& input_name_indices,
    const std::vector<std::size_t>& mgx_to_ort)
{
    dbc.inputs.clear();
    dbc.outputs.clear();
    dbc.inputs.reserve(input_name_indices.size());
    dbc.has_scratch = false;

    for (std::string name : param_shapes.names()) {
        if (const auto it{input_name_indices.find(name)}; it != input_name_indices.end()) {
            const auto prog_shape{param_shapes[name.c_str()]};
            dbc.inputs.push_back(CachedDirectInput{std::move(name), it->second, prog_shape});
        } else if (std::string_view{name} == "scratch") {
            // Bound separately each call (pointer-stable EP-owned buffer).  Record
            // its presence + shape once so the hot path allocates/zeros scratch
            // without re-scanning all parameter names for it every call (#4).
            dbc.has_scratch = true;
            dbc.scratch_shape = param_shapes[name.c_str()];
        } else if (const auto oi{ComputeOutputIndex(name)}; oi != -1) {
            const auto mgx_index{static_cast<std::size_t>(oi)};
            const auto prog_shape{param_shapes[name.c_str()]};
            const auto lens{prog_shape.lengths()};
            std::vector<std::int64_t> ort_shape{lens.begin(), lens.end()};
            dbc.outputs.push_back(CachedDirectOutput{std::move(name), mgx_index,
                OrtIndexForMgxOutput(mgx_to_ort, mgx_index), prog_shape, std::move(ort_shape)});
        }
    }
}

// mgx_output_names lists the program outputs in #output_N order.  Equal counts plus
// no unknown names and no slot claimed twice make the table a bijection, so every ORT
// output is written exactly once.  An identity result is returned empty so
// OrtIndexForMgxOutput stays on its fast path.
Ort::Status BuildMgxOutputToOrt(const std::vector<std::string>& mgx_output_names,
    const Map<std::size_t>& output_name_indices, std::vector<std::size_t>& mgx_to_ort)
{
    mgx_to_ort.clear();
    if (mgx_output_names.size() != output_name_indices.size()) {
        return Ort::Status{MakeString("MIGraphX program has ", mgx_output_names.size(),
            " outputs but the fused node has ", output_name_indices.size()).c_str(), ORT_EP_FAIL};
    }
    mgx_to_ort.resize(mgx_output_names.size());
    std::vector<bool> taken(mgx_output_names.size());
    bool identity{true};
    for (std::size_t i{0}; i < mgx_output_names.size(); ++i) {
        const auto it{output_name_indices.find(mgx_output_names[i])};
        if (it == output_name_indices.end()) {
            mgx_to_ort.clear();
            return Ort::Status{MakeString("MIGraphX output has no ORT fused-node slot: ",
                mgx_output_names[i]).c_str(), ORT_EP_FAIL};
        }
        const auto ort_i{it->second};
        if (ort_i >= taken.size() || taken[ort_i]) {
            mgx_to_ort.clear();
            return Ort::Status{MakeString("ORT output slot ", ort_i,
                " is claimed by more than one MIGraphX output (", mgx_output_names[i], ")").c_str(),
                ORT_EP_FAIL};
        }
        taken[ort_i] = true;
        mgx_to_ort[i] = ort_i;
        identity = identity && ort_i == i;
    }
    if (identity) {
        mgx_to_ort.clear();
    }
    return STATUS_OK;
}

}  // namespace

#define PARSE_ENV_VAR(__name__, __value__)                                               \
    const auto __value__##env{ParseEnvironmentVariable<decltype(__value__)>(__name__)};  \
    if (__value__##env.has_value()) {                                                    \
        __value__ = __value__##env.value();                                              \
    }

ExecutionProvider::ExecutionProvider(const ProviderFactory& factory, std::string_view ep_name, Ort::ConstSessionOptions session_options, const Ort::Logger& logger)
    : OrtEp{NegotiatedOrtApiVersion()}, ApiPtrs{factory.ort_api, factory.ep_api, factory.model_editor_api}, factory_{factory}, logger_{logger}, ep_name_{ep_name}
{
    OrtEp::GetName = [](const OrtEp* this_) noexcept {
        API_CALL_T(const ExecutionProvider, this_, GetName, "invalid object pointer");
    };
    OrtEp::GetCapability = [](OrtEp* this_, const OrtGraph* graph,
                              OrtEpGraphSupportInfo* graph_support_info) noexcept {
        API_CALL_S(ExecutionProvider, this_, GetCapability, Ort::ConstGraph{graph}, graph_support_info);
    };
    OrtEp::Compile = [](OrtEp* this_, const OrtGraph** graphs, const OrtNode** fused_nodes,
                        size_t count, OrtNodeComputeInfo** node_compute_infos, OrtNode** ep_context_nodes) noexcept {
        API_CALL_S(ExecutionProvider, this_, Compile, {graphs, graphs + count},
                   {fused_nodes, fused_nodes + count}, {node_compute_infos, count}, {ep_context_nodes, count});
    };
    OrtEp::ReleaseNodeComputeInfos = [](OrtEp* this_, OrtNodeComputeInfo** node_compute_infos,
                                        size_t num_node_compute_info) noexcept {
        API_CALL_V(ExecutionProvider, this_, ReleaseNodeComputeInfos, {node_compute_infos, num_node_compute_info});
    };
    // OrtEp::SetDynamicOptions = [](OrtEp* this_, const char* const* option_keys, const char* const* option_values,
    //         size_t num_options) noexcept {
    //     API_CALL_S(ExecutionProvider, this_, SetDynamicOptions, option_keys, option_values, num_options);
    // };
    // OrtEp::OnRunStart = [](OrtEp* this_, const OrtRunOptions* run_options) noexcept {
    //     API_CALL_S(ExecutionProvider, this_, OnRunStart, run_options);
    // };
    OrtEp::OnRunEnd = [](OrtEp* this_, const OrtRunOptions* run_options, bool sync_stream) noexcept {
        API_CALL_S(ExecutionProvider, this_, OnRunEnd, run_options, sync_stream);
    };
    OrtEp::CreateSyncStreamForDevice = [](OrtEp* this_, const OrtMemoryDevice* memory_device,
                                          OrtSyncStreamImpl** stream) noexcept {
        API_CALL_S(ExecutionProvider, this_, CreateSyncStreamForDevice, memory_device, stream);
    };
    // OrtEp::GetCompiledModelCompatibilityInfo = [](OrtEp* this_, const OrtGraph* graph) noexcept {
    //     API_CALL_T(ExecutionProvider, this_, GetCompiledModelCompatibilityInfo, "invalid object pointer", graph);
    // };
    OrtEp::GetKernelRegistry = [](OrtEp* this_, const OrtKernelRegistry** kernel_registry) noexcept {
        API_CALL_S(ExecutionProvider, this_, GetKernelRegistry, kernel_registry);
    };

    std::string lowercase{ep_name_};
    std::transform(lowercase.begin(), lowercase.end(), lowercase.begin(), ::tolower);

    OrtKeyValuePairs* ort_key_value_pairs;
    THROW_IF_ERROR(ort_api.GetSessionOptionsConfigEntries(session_options, &ort_key_value_pairs));

    const Ort::KeyValuePairs key_value_pairs{ort_key_value_pairs};
    const std::string ep_prefix{"ep." + lowercase + "."};

    ProviderOptions provider_options;
    for (const auto& [key, value] : key_value_pairs.GetKeyValuePairs()) {
        if (key.rfind(ep_prefix, 0) == 0) {
            provider_options.emplace(key.substr(ep_prefix.length()), value);
        } else if (key.rfind("ep.directml.", 0) == 0) {
            // Keys namespaced to the DirectML sibling backend (e.g. ep.directml.enable_host_accessible)
            // are not ours. The umbrella forwards every ep.* entry to whichever backend it selects, so
            // a DirectML-targeted key can reach the migraphx backend when the umbrella routes to migraphx
            // (e.g. OGA's trivial init session, backend=Auto). Skip it — ProviderInfo would otherwise
            // reject it as an unknown provider option and fail EP creation.
            continue;
        } else if (key.rfind("ep.", 0) == 0) {
            provider_options.emplace(key, value);
        }
    }

    const ProviderInfo info{provider_options};

    device_id_ = info.device_id;
    enable_fp16_ = info.enable_fp16;
    enable_bf16_ = info.enable_bf16;
    enable_fp8_ = info.enable_fp8;
    enable_int8_ = info.enable_int8;
    exhaustive_tune_ = info.exhaustive_tune;
    hiprtc_disable_processes_ = info.hiprtc_disable_processes;
    mlss_use_specific_ops_ = info.mlss_use_specific_ops;
    model_arch_ = info.model_arch;
    cache_dir_ = info.cache_dir;
    int8_use_native_calibration_table_ = info.int8_use_native_calibration_table;
    int8_calibration_table_name_ = info.int8_calibration_table_name;
    dump_subgraphs_ = info.dump_subgraphs;
    compute_mode_ = info.compute_mode;
    disable_compiled_model_caching_ = info.disable_caching;
    force_recompile_ = info.force_recompile;
    context_embed_mode_ = info.context_embed_mode;
    context_enable_ = info.context_enable;
    external_initializers_file_name_ = info.external_initializers_file_name;
    context_file_path_ = info.context_file_path;
    context_node_name_prefix_ = info.context_node_name_prefix;
    hip_graph_enable_ = info.hip_graph_enable;
    coresident_programs_ = info.coresident_programs;
    max_resident_programs_ = info.max_resident_programs;
    max_dynamic_batch_ = info.max_dynamic_batch;
    compile_batches_ = info.compile_batches;
    precompile_at_load_ = info.precompile_at_load;
    coalesce_io_enable_ = info.coalesce_io;
    cpu_control_flow_enable_ = info.cpu_control_flow;
    static_pad_seq_ = info.static_pad_seq;
    static_pad_seq_len_ = info.static_pad_seq_len;
    static_pad_inputs_ = info.static_pad_inputs;
    static_pad_outputs_ = info.static_pad_outputs;
    has_user_compute_stream_ = info.has_user_compute_stream;
    user_compute_stream_ = info.user_compute_stream;

    HIP_CALL_THROW(hipSetDevice(device_id_));
    HIP_CALL_THROW(hipGetDeviceProperties(&device_prop_, device_id_));

    compute_capability_ = device_prop_.gcnArchName;

    PARSE_ENV_VAR(env_var::kFP16Enable, enable_fp16_);
    PARSE_ENV_VAR(env_var::kBF16Enable, enable_bf16_);
    PARSE_ENV_VAR(env_var::kFP8Enable, enable_fp8_);
    PARSE_ENV_VAR(env_var::kINT8Enable, enable_int8_);
    PARSE_ENV_VAR(env_var::kDisableCompiledModelCaching, disable_compiled_model_caching_);
    PARSE_ENV_VAR(env_var::kForceRecompile, force_recompile_);
    PARSE_ENV_VAR(env_var::kINT8CalibrationTableName, int8_calibration_table_name_);
    PARSE_ENV_VAR(env_var::kINT8UseNativeCalibrationTable, int8_use_native_calibration_table_);
    PARSE_ENV_VAR(env_var::kCacheDir, cache_dir_);
    PARSE_ENV_VAR(env_var::kDumpSubgraphs, dump_subgraphs_);
    PARSE_ENV_VAR(env_var::kDumpEpContextModel, context_enable_);
    PARSE_ENV_VAR(env_var::kExhaustiveTune, exhaustive_tune_);
    PARSE_ENV_VAR(env_var::kHipGraphEnable, hip_graph_enable_);
    PARSE_ENV_VAR(env_var::kCoresidentPrograms, coresident_programs_);
    PARSE_ENV_VAR(env_var::kMaxResidentPrograms, max_resident_programs_);
    PARSE_ENV_VAR(env_var::kMaxDynamicBatch, max_dynamic_batch_);
    PARSE_ENV_VAR(env_var::kCompileBatches, compile_batches_);
    PARSE_ENV_VAR(env_var::kPrecompileAtLoad, precompile_at_load_);
    PARSE_ENV_VAR(env_var::kCoalesceIO, coalesce_io_enable_);
    PARSE_ENV_VAR(env_var::kPrewarmStaging, prewarm_staging_);
    PARSE_ENV_VAR(env_var::kPrivateCaptureStream, private_capture_stream_);
    PARSE_ENV_VAR(env_var::kStaticPadSeq, static_pad_seq_);
    // Not PARSE_ENV_VAR: we need to know whether the value was given, not just what it is.
    if (const auto pad_len_env{ParseEnvironmentVariable<std::size_t>(env_var::kStaticPadSeqLen)};
        pad_len_env.has_value()) {
        static_pad_seq_len_ = pad_len_env.value();
        static_pad_seq_len_from_env_ = true;
    }
    PARSE_ENV_VAR(env_var::kStaticPadInputs, static_pad_inputs_);
    PARSE_ENV_VAR(env_var::kStaticPadOutputs, static_pad_outputs_);
    PARSE_ENV_VAR(env_var::kMlssUseSpecificOps, mlss_use_specific_ops_);
    PARSE_ENV_VAR(env_var::kCpuControlFlow, cpu_control_flow_enable_);
    PARSE_ENV_VAR(env_var::kModelArch, model_arch_);

    // Per-architecture ops to force onto AMDMLSS.
    // Add a row here to enable specific ops on additional architectures.
    struct arch_mlss_ops {
        std::string_view arch;
        std::string_view ops;  // comma-separated op names
    };
    static constexpr std::array<arch_mlss_ops, 2> kArchMlssOps{{
        {"gfx1200", "conv"},
        {"gfx1201", "conv"},
    }};

    mlss_requested_explicitly_ = !mlss_use_specific_ops_.empty();
    PARSE_ENV_VAR(env_var::kMlssExcludeGraphIds, mlss_exclude_graph_ids_);

    for (const auto& [arch, ops] : kArchMlssOps) {
        if (compute_capability_.rfind(arch, 0) == 0) {
            if (!mlss_use_specific_ops_.empty()) {
                mlss_use_specific_ops_ += ",";
            }
            mlss_use_specific_ops_ += ops;
        }
    }

    // Runs after compute_mode_ is taken from the provider options above, so the
    // environment variable wins over the provider option.
    if (const auto compute_mode_env{platform::GetEnvironmentVar(env_var::kComputeMode)};
        !compute_mode_env.empty()) {
        if (const auto parsed{ParseComputeMode(compute_mode_env)}; parsed.has_value()) {
            compute_mode_ = *parsed;
        } else {
            ORT_CXX_LOG_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_WARNING,
                MakeString("Ignoring ", env_var::kComputeMode, "='", compute_mode_env,
                    "': unknown compute mode, expected eager|balanced|maximum. "
                    "Leaving the compute mode unchanged.").c_str());
        }
    }

    if (cpu_control_flow_enable_ && hip_graph_enable_) {
        hip_graph_enable_ = false;
    }

    if (enable_fp16_ && enable_bf16_) {
        enable_fp16_ = enable_bf16_ = false;
        /* TODO: log fp16 and bf16 are mutually exclusive - ignore both flags. */
    }

    if (enable_fp8_ && enable_int8_) {
        enable_fp8_ = enable_int8_ = false;
        /* TODO: log fp8 and int8 are mutually exclusive - ignore both flags. */
    }

    // hipGraph capture requires single-stream MIGraphX execution and a capturable
    // (non-default, non-tracing) stream.  Disable it when the environment forces
    // configurations that are incompatible with capture.
    if (hip_graph_enable_) {
        const auto nstreams{ParseEnvironmentVariableWithDefault<int>("MIGRAPHX_NSTREAMS", 1)};
        const auto trace_eval{ParseEnvironmentVariableWithDefault<int>("MIGRAPHX_TRACE_EVAL", 0)};
        const auto null_stream{ParseEnvironmentVariableWithDefault<int>("MIGRAPHX_ENABLE_NULL_STREAM", 0)};
        if (nstreams > 1 || trace_eval != 0 || null_stream != 0) {
            // MIGRAPHX_NSTREAMS>1: multi-stream execution cannot be captured.
            // MIGRAPHX_TRACE_EVAL: inserts per-instruction hipStreamSynchronize.
            // MIGRAPHX_ENABLE_NULL_STREAM: default stream is illegal during capture.
            hip_graph_enable_ = false;
            /* TODO: log that hipGraph was disabled due to incompatible MIGraphX env. */
        }
    }

    // Coalesced input H2D rides on the staging path, which only runs when hipGraph
    // (or dynamic batching) is active.  Without one of those the flag has no effect.
    if (coalesce_io_enable_ && !hip_graph_enable_ && max_dynamic_batch_ == 0) {
        /* TODO: log warning that ORT_MIGRAPHX_COALESCE_IO requires hipGraph or
           dynamic batching (the staging path) to take effect. */
    }

    // If compile_batches is set but the model declared no max_dynamic_batch, derive it
    // from the spec's max value.  Only in that direction: the bucket list is usually
    // set once globally (one env var, several models), and letting it raise a
    // per-model max_dynamic_batch would compile buckets above the batch the frontend
    // can ever send and size the staging buffers for them.  GenerateCompiledBatchSizes
    // clamps the list to max_dynamic_batch for the models that do declare one.
    if (!compile_batches_.empty() && max_dynamic_batch_ == 0) {
        if (const auto explicit_sizes{ParseCompileBatches(compile_batches_)}; !explicit_sizes.empty()) {
            max_dynamic_batch_ = explicit_sizes.back();
        }
    }

    int8_calibration_cache_available_ =
        (enable_int8_ || enable_fp8_) && !int8_calibration_table_name_.empty();

    if (int8_calibration_cache_available_)
        try {
            if (const auto int8_calibration_cache_path{cache_dir_ / int8_calibration_table_name_};
                !ReadDynamicRange(int8_calibration_cache_path, int8_use_native_calibration_table_, dynamic_ranges_)) {
                throw std::runtime_error{"failed to read INT8 calibration table"};
            }
        }
        catch (const std::exception& e) {
            enable_int8_ = false;
            /* TODO: log error reading calibration table */
        }

    /* TODO: print configured options for the session */

    // Discover the read-only problem cache; paths are delivered to MIGraphX via the compile API.
    setup_problem_cache_paths();

    // Register only after construction succeeds so the factory count is balanced
    // by the destructor.
    if (cpu_control_flow_enable_) {
        factory_.EnableCpuControlFlow();
    }
}

#ifdef _WIN32
// Directory of this EP module (independent of the host process's exe or cwd).
static std::optional<fs::path> get_current_module_dir() {
    static const char kAnchor{'\0'};  // address anchor in this module for GetModuleHandleEx
    HMODULE module{nullptr};
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           &kAnchor, &module) == 0) {
        return std::nullopt;
    }

    // GetModuleFileNameW never reports how much room it needs: on overflow it fills the
    // buffer, truncates, sets ERROR_INSUFFICIENT_BUFFER and returns nSize itself. So the
    // only way to detect success is a return strictly less than the buffer size, and the
    // only way to recover is to grow (by MAX_PATH) and retry. MAX_PATH is just the first
    // guess; long paths run to ~32767 wchars, which max_resizes bounds so a module whose
    // path never fits cannot spin forever.
    constexpr int max_resizes{16};
    int current_resize{0};
    HRESULT result{E_FAIL};
    std::vector<wchar_t> buffer;
    while ((current_resize < max_resizes) && (result != S_OK)) {
        buffer.resize(buffer.size() + MAX_PATH);
        const auto written{GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()))};
        if (written == 0) {
            return std::nullopt;  // genuine failure; a bigger buffer cannot help
        }
        result = (written < buffer.size()) ? S_OK : HRESULT_FROM_WIN32(GetLastError());
        ++current_resize;
    }
    if (result != S_OK) {
        return std::nullopt;
    }
    return fs::path{buffer.data()}.parent_path();
}
#endif

// JSON-escape backslashes and double-quotes so a file path survives the relaxed-JSON
// backend-options parser as a quoted string.
static std::string json_escape(const std::string& s) {
    static const std::regex escape_chars{R"([\\"])"};
    return std::regex_replace(s, escape_chars, R"(\$&)");  // $& = the matched backslash or quote
}

void ExecutionProvider::setup_problem_cache_paths() {
    // Ordered read-only search list (highest priority first), delivered to MIGraphX via the
    // compile API (set_advance_backend_option), not the MIGRAPHX_PROBLEM_CACHE env var. Paths
    // are JSON-escaped once here so the delivery builder can drop them straight into the JSON.
    problem_cache_paths_.clear();

    // 1. App-provided override (ORT_MIGRAPHX_PROBLEM_CACHE), if set.
    if (auto ep_override{platform::GetEnvironmentVar(env_var::kProblemCachePath)}; !ep_override.empty()) {
        problem_cache_paths_.push_back(json_escape(ep_override));
    }

#ifdef _WIN32
    // 2. Read-only problem_cache.json shipped in this EP module's own install directory
    //    (deployed there by the MIGRAPHX_EP_PROBLEM_CACHE CMake option).
    if (const auto module_dir{get_current_module_dir()}) {
        const fs::path cache_path{*module_dir / "problem_cache.json"};
        if (fs::exists(cache_path)) {
            problem_cache_paths_.push_back(json_escape(cache_path.string()));
        }
    }
#endif
}

ExecutionProvider::~ExecutionProvider() {
    // Best-effort teardown of EP-owned device memory and captured graphs.  Errors
    // are ignored because the HIP context may already be torn down at process exit.
    (void)hipSetDevice(device_id_);
    for (auto& [name, cs] : compute_states_) {
        const auto destroy_captured{[](std::unordered_map<ShapeKey, CapturedHipGraph>& cache) {
            for (auto& [hash, entry] : cache) {
                if (entry.exec != nullptr) {
                    (void)hipGraphExecDestroy(entry.exec);
                    entry.exec = nullptr;
                }
                if (entry.graph != nullptr) {
                    (void)hipGraphDestroy(entry.graph);
                    entry.graph = nullptr;
                }
                entry.captured = false;
            }
        }};
        destroy_captured(cs.hip_graph_cache);
        destroy_captured(cs.hip_graph_cache_direct);
        if (cs.capture_stream != nullptr) {
            (void)hipStreamSynchronize(cs.capture_stream);
            (void)hipStreamDestroy(cs.capture_stream);
            cs.capture_stream = nullptr;
        }
        for (auto* ev : {&cs.capture_in, &cs.capture_out}) {
            if (*ev != nullptr) {
                (void)hipEventDestroy(*ev);
                *ev = nullptr;
            }
        }
        // Staging inputs/outputs and the coalesce arenas come from hipMallocAsync, so
        // they are released with hipFreeAsync.  Best-effort teardown: the free is
        // queued on the default stream and reclaimed with the context at exit.
        for (auto& [param_name, buf] : cs.staging_inputs) {
            if (buf.data != nullptr) {
                (void)hipFreeAsync(buf.data, nullptr);
            }
            buf.data = nullptr;
        }
        for (auto& [key, arena] : cs.coalesce_arenas) {
            if (arena.dev != nullptr) {
                (void)hipFreeAsync(arena.dev, nullptr);
                arena.dev = nullptr;
            }
        }
        cs.coalesce_arenas.clear();
        if (cs.in_staging_host != nullptr) {
            (void)hipHostFree(cs.in_staging_host);
            cs.in_staging_host = nullptr;
        }
        for (auto& [param_name, buf] : cs.staging_outputs) {
            if (buf.data != nullptr) {
                // Drop from the allocator's borrowed registry before releasing.
                hip::ReleaseBorrowedOutput(buf.data);
                (void)hipFreeAsync(buf.data, nullptr);
                buf.data = nullptr;
            }
        }
        for (auto& [hash, buf] : cs.scratch_bufs) {
            if (buf.data != nullptr) {
                (void)hipFree(buf.data);
                buf.data = nullptr;
            }
        }
        for (auto& [param_name, buf] : cs.cpu_input_upload_bufs) {
            if (buf.data != nullptr) {
                (void)hipFree(buf.data);
                buf.data = nullptr;
            }
        }
        for (auto& [param_name, sb] : cs.dynamic_output_scratch) {
            if (sb.data != nullptr) {
                (void)hipFree(sb.data);
                sb.data = nullptr;
            }
        }
    }

    if (cpu_control_flow_enable_) {
        factory_.DisableCpuControlFlow();
    }
}

Ort::Status ExecutionProvider::GetCapability(const Ort::ConstGraph& graph,
                                             OrtEpGraphSupportInfo* graph_support_info) const noexcept
try {
    if (graph.GetNodes().empty()) {
        return STATUS_OK;
    }

    // With cpu_control_flow, compile If/Loop/Scan branch bodies; ops in
    // CollectCpuControlFlowBoundaryNodes stay on CPU.
    const auto parent_node = graph.GetParentNode();
    const bool in_control_flow_subgraph = parent_node &&
        (parent_node.GetOperatorType() == "If" ||
         parent_node.GetOperatorType() == "Loop" ||
         parent_node.GetOperatorType() == "Scan");

    if (!cpu_control_flow_enable_ && in_control_flow_subgraph) {
        return STATUS_OK;
    }

    // Check if this graph contains EPContext nodes intended for this EP.
    if (EpContextNodeReader::GraphHasContextNode(graph)) {
        std::vector<Ort::ConstNode> ep_context_nodes;
        for (const auto& node : graph.GetNodes()) {
            if (node.GetOperatorType() != "EPContext") {
                continue;
            }
            Ort::ConstOpAttr source_attr;
            Ort::Status status{node.GetAttributeByName("source", source_attr)};
            if (status.IsOK() && source_attr) {
                std::string source;
                if (source_attr.GetValue(source).IsOK() && source != kEpContextSource) {
                    continue;
                }
            }
            ep_context_nodes.push_back(node);
        }
        if (!ep_context_nodes.empty()) {
            // EPContext nodes must be fused (not added as single nodes) so that
            // ORT routes them through Compile() instead of looking for a kernel
            OrtNodeFusionOptions node_fusion_options{NegotiatedOrtApiVersion(), true};
            RETURN_IF_STATUS(ep_api.EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
                reinterpret_cast<const OrtNode* const*>(ep_context_nodes.data()),
                ep_context_nodes.size(), &node_fusion_options));
            return STATUS_OK;
        }
    }

    static const auto supported_op_types{
        []() -> std::set<std::string> {
            const auto v{migraphx::get_onnx_operators()}; return {v.begin(), v.end()};
        }()
    };
    std::vector<Ort::ConstNode> supported_nodes, unsupported_nodes;

    const auto sorted_nodes{GetKahnsVariantTopologicalSortedNodes(graph)};
    const std::unordered_set<size_t> cpu_boundary_nodes{
        cpu_control_flow_enable_ && !in_control_flow_subgraph
            ? CollectCpuControlFlowBoundaryNodes(sorted_nodes)
            : std::unordered_set<size_t>{}};

    for (const auto& node : sorted_nodes) {
        if (cpu_control_flow_enable_ && !in_control_flow_subgraph &&
            cpu_boundary_nodes.count(node.GetId()) != 0) {
            unsupported_nodes.push_back(node);
            continue;
        }

        bool are_types_supported{true};
        for (const auto& output : GetValueInfos(node.GetOutputs())) {
            are_types_supported &= IsTypeSupported(output);
        }
        for (const auto& input : GetValueInfos(node.GetInputs())) {
            are_types_supported &= IsTypeSupported(input);
        }

        if (!are_types_supported || supported_op_types.count(node.GetOperatorType()) == 0 ||
            (node.GetDomain() == kOnnxDomain && IsUnsupportedOpMode(graph, node)))
        {
            const auto op_type{node.GetOperatorType()};
            unsupported_nodes.push_back(node);
            continue;
        }
        supported_nodes.emplace_back(node);
    }
    if (unsupported_nodes.empty()) {
        OrtNodeFusionOptions node_fusion_options{NegotiatedOrtApiVersion(), true};
        RETURN_IF_STATUS(ep_api.EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
            reinterpret_cast<const OrtNode* const*>(supported_nodes.data()), supported_nodes.size(),
            &node_fusion_options));
    } else {
        const auto subgraphs{GetPartitionedSubgraphs(sorted_nodes, unsupported_nodes)};
        /* TODO: log unsupported nodes */
        for (const auto& subgraph : subgraphs) {
            OrtNodeFusionOptions node_fusion_options{NegotiatedOrtApiVersion(), true};
            RETURN_IF_STATUS(ep_api.EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
                reinterpret_cast<const OrtNode* const*>(subgraph.data()), subgraph.size(),
                &node_fusion_options));
        }
    }
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

namespace {

constexpr std::uint64_t MIGraphX_Version =
    (MIGRAPHX_VERSION_MAJOR << 16) | (MIGRAPHX_VERSION_MINOR << 8) | MIGRAPHX_VERSION_PATCH;

bool get_input_output_names(const Ort::Graph& graph, std::vector<std::string>& input_names, std::vector<std::string>& output_names) {
    output_names.clear();
    ranges::for_each(graph.GetOutputs(),
        [&](const auto& output) {
            if (output != nullptr) {
                if (const auto name{output.GetName()}; !name.empty()) {
                    output_names.emplace_back(name);
                }
            }
        });
    const auto inputs{graph.GetInputs()};
    input_names.clear();
    if (inputs.empty()) {
        return false;
    }
    ranges::for_each(inputs,
        [&](const auto& input) {
            if (input != nullptr) {
                input_names.emplace_back(input.GetName());
            }
        });
    return ranges::all_of(inputs,
        [](const auto& input) {
            if (input == nullptr) {
                return true;
            }
            const auto shape{input.TypeInfo().GetTensorTypeAndShapeInfo().GetShape()};
            if (shape.empty()) {
                return false;
            }
            return ranges::all_of(shape,
                [](const auto& dim) {
                    return dim != -1;
                });
        });
}

}  // namespace

void ExecutionProvider::CollectTelemetry(telemetry::BackendData& out) const noexcept {
    out = backend_telemetry_;
}

// Load-time hipGraph prewarm.  Runs once per fused node at Compile time (after the
// bucket programs are in memory).  For every compiled bucket it binds the EP-owned
// staging buffers + scratch and captures the staging-path hipGraph into the staging map
// hip_graph_cache[shape_key] (and caches the bind in staging_bind_cache), so the first
// inference of each bucket REPLAYS a ready graph instead of paying the one-time
// warmup+capture (tens-to-100+ ms for large buckets) on a live request.
//
// Only the staging path is prewarmable: it binds pointer-stable, EP-owned buffers that
// exist at load, whereas the direct-bind path bakes in per-request ORT tensor pointers
// that do not exist until Compute runs.  So prewarm also forces the staging path
// (disables use_direct_hip_graph); otherwise an exact-bucket call would skip the
// prewarmed graph and re-capture a direct-bind graph over it.  This matches the built-in
// MIGraphX EP, which runs the staging path under coalesce_io (use_direct_hip_graph =
// hip_graph && !coalesce).
//
// force_staging=false (coalesce_io off, ORT_MIGRAPHX_PREWARM_STAGING) keeps direct-bind
// for exact-bucket calls and only prewarms the staging graphs that padded calls use:
// the per-input staging buffers are allocated and those graphs captured here, before
// any traffic, instead of on the first padded call of each bucket.
//
// Best-effort / no-throw: on any failure the affected buckets simply fall back to the
// normal lazy capture path (a capture failure disables hipGraph on the state exactly as
// the lazy path would on the same failure).
void ExecutionProvider::PrewarmHipGraphs(ComputeState& cs, bool force_staging) noexcept
try {
    if (cs.cached_programs.empty()) {
        return;
    }
    const HipDeviceGuard dev_guard{cs.device_id};

    if (force_staging) {
        // The prewarmed graphs are staging-bound; route every hipGraph call through the
        // (prewarmed) staging path so nothing captures on the hot path.
        cs.use_direct_hip_graph = false;
        cs.hybrid_output_enable = false;
    }

    // Dedicated init stream: Compute has no ORT compute stream yet.  Capture runs here;
    // the instantiated hipGraphExec replays later on the per-run stream (exec is not
    // bound to the capture stream).  Staging buffers are hipMallocAsync'd on this stream
    // but pool-owned, so they remain valid after it is destroyed (we synchronize first).
    hipStream_t stream{nullptr};
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess || stream == nullptr) {
        ORT_CXX_LOG_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_WARNING,
            "[mgx-prewarm] failed to create init stream; skipping hipGraph prewarm");
        return;
    }

    // Representative input's axis-0 (batch) extent for a compiled program.
    const auto prog_batch{[&](const migraphx::program& p) -> std::size_t {
        const auto ps{p.get_parameter_shapes()};
        for (const auto& name : ps.names()) {
            if (cs.input_name_indices.count(std::string{name}) > 0) {
                const auto lens{ps[name].lengths()};
                if (!lens.empty() && lens.front() > 0) {
                    return lens.front();
                }
            }
        }
        return 0;
    }};

    // Size the staging buffers once, for the largest bucket, so every smaller bucket
    // binds a prefix (mirrors AllocateStaging's max_dynamic_batch sizing).  Under
    // coalesce_io this is what sizes the shared pinned gather buffer to the largest
    // arena up front; the per-bucket arenas themselves are created by the
    // BindStagingParams loop below, so no bucket has to grow the buffer mid-session.
    // NOTE: "largest" here means largest BATCH, which only orders dynamic-batch buckets.
    // Do not reuse this to pick a max across co-resident LLM programs -- prefill and
    // decode are both batch 1, so the tie is broken by unordered_map order and could
    // pick decode, sizing the buffers under a prefill capture (a write overrun, not a
    // clamp).  A max over StagingBytesFor per parameter would be the right rule there.
    const migraphx::program* largest{nullptr};
    std::size_t largest_batch{0};
    ShapeKey largest_key{};
    for (auto& [key, prog] : cs.cached_programs) {
        // A symbolic-batch program has dynamic inputs; its batch is the bucket's.
        const std::size_t sym_batch{SymbolicBatchFor(cs, key)};
        if (const auto b{sym_batch > 0 ? sym_batch : prog_batch(prog)};
            largest == nullptr || b > largest_batch) {
            largest_batch = b;
            largest = &prog;
            largest_key = key;
        }
    }
    if (largest != nullptr) {
        DynamicBatchContext dyn_max{};
        dyn_max.active = largest_batch > 0;
        dyn_max.requested_batch = largest_batch;
        dyn_max.target_batch = largest_batch;
        // First allocation of the session (staging_allocated is false here), so this
        // sizes rather than checks; largest_key is only the memo's initial value.
        AllocateStaging(cs, largest->get_parameter_shapes(), stream, dyn_max, largest_key);
    }

    // Capture the staging graph for each compiled bucket, caching the per-shape param
    // shapes and staging bind so the hot path reuses them (no per-call rebuild/rebind).
    std::size_t prewarmed{0};
    std::size_t prewarmed_symbolic{0};
    for (auto& [shape_key, prog] : cs.cached_programs) {
        // Dynamic-output programs run eagerly, so there is no graph or staging to prewarm.  The
        // exception is a symbolic-batch program's bucket: it runs on the staging path at the
        // bucket's batch, so each bucket gets its own graph of the shared program.
        const bool symbolic{SymbolicBatchFor(cs, shape_key) > 0};
        if (program_has_dynamic_outputs(prog) && !symbolic) {
            continue;
        }
        auto ps_it{cs.cached_param_shapes.find(shape_key)};
        if (ps_it == cs.cached_param_shapes.end()) {
            ps_it = cs.cached_param_shapes.emplace(shape_key, prog.get_parameter_shapes()).first;
        }
        const auto& param_shapes{ps_it->second};

        auto bind_it{cs.staging_bind_cache.find(shape_key)};
        if (bind_it == cs.staging_bind_cache.end()) {
            bind_it = cs.staging_bind_cache.emplace(
                shape_key, BindStagingParams(cs, param_shapes, shape_key, stream)).first;
        }
        auto& bind{bind_it->second};

        // Populates the staging map hip_graph_cache[shape_key]; on failure it disables
        // hipGraph on the state (same as the lazy path), so stop and let Compute run eager.
        if (!WarmupAndCaptureHipGraph(cs, stream, prog, bind.params,
                bind.prog_output_indices, shape_key)) {
            ORT_CXX_LOG_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_WARNING,
                "[mgx-prewarm] hipGraph capture failed for a bucket; stopping prewarm "
                "(remaining buckets fall back to eager)");
            break;
        }
        ++prewarmed;
        if (symbolic) {
            ++prewarmed_symbolic;
        }
    }

    (void)hipStreamSynchronize(stream);
    (void)hipStreamDestroy(stream);

    ORT_CXX_LOGF_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_INFO,
        "[mgx-prewarm] captured %zu/%zu compiled hipGraph bucket(s) at load, %zu symbolic-batch (%s)",
        prewarmed, cs.cached_programs.size(), prewarmed_symbolic,
        force_staging ? "staging path forced: direct/hybrid disabled"
                      : "staging graphs only: direct-bind kept for exact buckets");
} catch (const std::exception& e) {
    ORT_CXX_LOGF_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_WARNING,
        "[mgx-prewarm] exception during hipGraph prewarm: %s", e.what());
} catch (...) {
    ORT_CXX_LOG_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_WARNING,
        "[mgx-prewarm] unknown exception during hipGraph prewarm");
}

Ort::Status ExecutionProvider::CreateNodeComputeInfoFromGraph(const Ort::ConstGraph& graph,
    const Ort::ConstNode& fused_node, const Map<size_t>& input_name_indices, const Map<size_t>& output_name_indices,
    const std::string& mxr_prefix, OrtNodeComputeInfo*& node_compute_info, OrtNode*& ep_context_node)
{
    bool loaded_from_cache = false;
    fs::path temporary_cache_dir;
    fs::path embedded_mxr_path;
    const auto remove_embedded_mxr = gsl::finally([&] {
        std::error_code ec;
        if (!embedded_mxr_path.empty()) {
            fs::remove(embedded_mxr_path, ec);
        }
        if (!temporary_cache_dir.empty()) {
            fs::remove_all(temporary_cache_dir, ec);
        }
    });
    const auto sorted_nodes{GetKahnsVariantTopologicalSortedNodes(graph)};
    Ort::Graph sorted_graph{graph.GetGraphView(sorted_nodes)};
    ONNX_NAMESPACE::ModelProto model_proto{};
    InMemoryInitializers in_memory_initializers;
    RETURN_IF_ERROR(GraphToProto(sorted_graph, model_proto, in_memory_initializers.Collector()));
    if (!in_memory_initializers.TooLargeToInline()) {
        in_memory_initializers = {};
        model_proto.Clear();
        RETURN_IF_ERROR(GraphToProto(sorted_graph, model_proto));
    }
    const auto mlss_graph_features{AnalyzeMlssGraph(model_proto)};
    const auto graph_id{GenerateGraphId(graph)};
    std::string effective_mlss_use_specific_ops{
        !mlss_use_specific_ops_.empty()
            ? mlss_use_specific_ops_
            : (ShouldAutoForceMlssConv(compute_capability_, mlss_graph_features) ? "conv" : "")};
    if (!mlss_requested_explicitly_ && !effective_mlss_use_specific_ops.empty() &&
        MlssExcludedForGraph(compute_capability_, graph_id, mlss_exclude_graph_ids_)) {
        ORT_CXX_LOGF_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_INFO,
            "[mgx-mlss] graph %s is opted out of automatic AMDMLSS ('%s') on %s",
            graph_id.c_str(), effective_mlss_use_specific_ops.c_str(), compute_capability_.c_str());
        effective_mlss_use_specific_ops.clear();
    }
    const std::string effective_mxr_prefix{
        mxr_prefix + hash::ToHex(std::string_view{effective_mlss_use_specific_ops}) + "-"};
    std::string onnx_string;
    if (!model_proto.SerializeToString(&onnx_string) || onnx_string.empty()) {
        return Ort::Status{"Serializing a model proto to string failed!", ORT_EP_FAIL};
    }

    auto subgraph_name{fused_node.GetName()};
    if (dump_subgraphs_) {
        std::ofstream ofs{subgraph_name + ".onnx", std::ios::binary | std::ios::trunc};
        std::ignore = model_proto.SerializeToOstream(&ofs);
    }

    std::vector<std::string> input_names, output_names;
    const auto has_input_shape{get_input_output_names(sorted_graph, input_names, output_names)};

    // #output_N follows GraphToProto graph.output order after the Kahn sort; ORT
    // GetOutput(N) follows fused-node order. Map by ONNX name so the compiled
    // tensor is bound to the matching fused-node slot.
    std::vector<std::string> mgx_output_names;
    mgx_output_names.reserve(static_cast<std::size_t>(model_proto.graph().output_size()));
    for (const auto& out : model_proto.graph().output()) {
        mgx_output_names.push_back(out.name());
    }
    std::vector<std::size_t> mgx_output_to_ort;
    RETURN_IF_ERROR(BuildMgxOutputToOrt(mgx_output_names, output_name_indices, mgx_output_to_ort));

    fs::path model_path{graph.GetModelPath()};

    // A non-embedded context retains its MXR in the resolved cache directory. An embedded
    // context without a filesystem-backed model uses a temporary directory removed on return.
    fs::path effective_cache_dir{cache_dir_};
    if (context_enable_ && effective_cache_dir.empty()) {
        if (!context_file_path_.empty()) {
            effective_cache_dir = context_file_path_.parent_path();
        } else if (!model_path.empty()) {
            effective_cache_dir = model_path.parent_path();
        }
        if (context_embed_mode_ == static_cast<std::int64_t>(EpContextEmbedMode::Embedded)
            && effective_cache_dir.empty()) {
            temporary_cache_dir = CreateTemporaryDirectory();
            effective_cache_dir = temporary_cache_dir;
        }
    }

    RETURN_IF(context_enable_ && !has_input_shape,
        "ep.context_enable is set but the graph has dynamic input shapes at compile time; "
        "EPContext currently supports one statically compiled MXR per partition and cannot be "
        "used with dynamic batching. Provide static input shapes before session creation. To use "
        "dynamic batching instead, disable ep.context_enable and configure "
        "ORT_MIGRAPHX_MAX_DYNAMIC_BATCH and, optionally, ORT_MIGRAPHX_COMPILE_BATCHES.");

    migraphx::program program;
    migraphx::onnx_options onnx_options;

    const PrecompilePlan pre_plan = (!static_pad_seq_ && !context_enable_) ?
        BuildPrecompilePlan(graph, fused_node, input_name_indices, max_dynamic_batch_, compile_batches_) :
        PrecompilePlan{false, false, {}, {}};
    const auto& [pre_eligible, pre_bucketed, pre_batch_sizes, pre_shapes_by_name] = pre_plan;
    const bool use_plan_cache{pre_eligible && !effective_cache_dir.empty()};

    std::string input_shapes_hash_hex;
    if (has_input_shape) {
        hash::Value input_shapes_hash{};
        for (const auto& input : GetValueInfos(sorted_graph.GetInputs())) {
            const auto shape{input.TypeInfo().GetTensorTypeAndShapeInfo().GetShape()};
            hash::Hash(input_shapes_hash, shape);
        }
        input_shapes_hash_hex = hash::ToHex(input_shapes_hash);

        if (!use_plan_cache) {
        fs::path mxr_path;
        if (!effective_cache_dir.empty()) {
            mxr_path = effective_cache_dir / (effective_mxr_prefix + input_shapes_hash_hex + ".mxr");
        }
        loaded_from_cache = !force_recompile_ && load_compiled_program(program, mxr_path);
        backend_telemetry_.loaded_from_cache = loaded_from_cache;
        if (!loaded_from_cache) {
            const auto external_data_dir{external_data_dir_.empty() ?
                model_path.parent_path() : external_data_dir_};
            onnx_options.set_external_data_path(external_data_dir.string());
            in_memory_initializers.Register(onnx_options);
            program = migraphx::parse_onnx_buffer(onnx_string, onnx_options);
            migraphx::program_parameters params;
            calibrate_and_quantize(program, t_, params, enable_fp16_, enable_bf16_, enable_int8_,
                enable_fp8_, int8_calibration_cache_available_, dynamic_ranges_);
            compile_program(program, t_, exhaustive_tune_, effective_mlss_use_specific_ops, compute_mode_,
                problem_cache_paths_, hiprtc_disable_processes_);
            // context_enable needs this file on disk even if caching is otherwise disabled.
            if (!disable_compiled_model_caching_ || context_enable_) {
                if (std::string error; !save_compiled_program(program, mxr_path, &error) && !mxr_path.empty()) {
                    if (context_enable_) {
                        // The EPContext node will reference this file, so here it is not optional.
                        return Ort::Status{("Writing " + mxr_path.string() + " failed: " + error).c_str(),
                            ORT_EP_FAIL};
                    }
                    ORT_CXX_LOGF_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_WARNING,
                        "[mgx-cache] could not write %s (%s); continuing without the compiled-model cache",
                        mxr_path.string().c_str(), error.c_str());
                }
            }
        }
        const auto output_shapes{program.get_output_shapes()};
        for (const auto& [n, s] : zip(output_names, output_shapes)) {
            // A dynamic output has no fixed lengths to pin; it is sized at run time.
            if (!s.dynamic()) {
                onnx_options.set_input_parameter_shape(n, s.lengths());
            }
        }
        }
    }
    in_memory_initializers.Retain();

    if (context_enable_) {
        // input_shapes_hash_hex is non-empty here: the RETURN_IF above requires has_input_shape.
        const fs::path ep_context_mxr_path{effective_mxr_prefix + input_shapes_hash_hex + ".mxr"};
        if (context_embed_mode_ == static_cast<std::int64_t>(EpContextEmbedMode::Embedded)
            && cache_dir_.empty()) {
            embedded_mxr_path = effective_cache_dir / ep_context_mxr_path;
        }

        EpContextNodeHelper ep_context_helper{*this, sorted_graph, fused_node};
        RETURN_IF_ERROR(ep_context_helper.CreateEpContextNode(ep_context_mxr_path, effective_cache_dir,
            context_embed_mode_, compute_capability_, model_path, context_node_name_prefix_,
            ep_context_node));
    }

    auto [state_it, inserted] = compute_states_.emplace(subgraph_name,
        ComputeState{
            mutex_,
            device_id_,
            t_,
            onnx_options,
            program,
            enable_fp16_,
            enable_bf16_,
            enable_fp8_,
            enable_int8_,
            int8_calibration_cache_available_,
            has_input_shape,
            dump_subgraphs_,
            exhaustive_tune_,
            hiprtc_disable_processes_,
            effective_mlss_use_specific_ops,
            dynamic_ranges_,
            input_name_indices,
            output_name_indices,
            onnx_string,
            compute_mode_,
            model_path,
            effective_cache_dir,
            disable_compiled_model_caching_,
            force_recompile_,
            external_data_dir_,
            effective_mxr_prefix,
            problem_cache_paths_,
        });

    // Propagate hipGraph / dynamic-batch configuration onto the compute state.
    auto& compute_state{state_it->second};
    compute_state.mgx_output_to_ort = std::move(mgx_output_to_ort);
    compute_state.in_memory_initializers = std::move(in_memory_initializers);
    compute_state.hip_graph_enable = hip_graph_enable_;
    // Co-residency and dynamic batching both own the program cache's population
    // policy; dynamic batching already retains every compiled bucket, so the flag
    // is only meaningful on the unbounded-shape path.
    compute_state.coresident_programs = coresident_programs_ && max_dynamic_batch_ == 0;
    if (coresident_programs_ && max_dynamic_batch_ != 0) {
        ORT_CXX_LOGF_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_INFO,
            "[mgx] %s ignored: dynamic batching (max_dynamic_batch=%zu) already retains "
            "every compiled bucket.",
            env_var::kCoresidentPrograms.data(), max_dynamic_batch_);
    }
    compute_state.max_resident_programs = max_resident_programs_;
    compute_state.max_dynamic_batch = max_dynamic_batch_;
    compute_state.compile_batches = compile_batches_;
    compute_state.coalesce_io = coalesce_io_enable_;
    compute_state.private_capture_stream = private_capture_stream_;
    // Direct-bind zero-copy hipGraph is the default when hipGraph is enabled and
    // coalesce_io is off; coalesce_io routes inputs through the pinned staging
    // arena and is therefore mutually exclusive with the direct-bind path.
    compute_state.use_direct_hip_graph = hip_graph_enable_ && !coalesce_io_enable_;
    compute_state.hybrid_output_enable = hip_graph_enable_ && coalesce_io_enable_;
    compute_state.static_pad_seq = static_pad_seq_;
    compute_state.static_pad_seq_len = static_pad_seq_len_;
    compute_state.static_pad_seq_len_from_env = static_pad_seq_len_from_env_;
    if (static_pad_seq_) {
        // static-pad and dynamic batching both rewrite shapes; combined, the staging copies
        // collide. Unsupported together.
        if (max_dynamic_batch_ > 0) {
            return Ort::Status{"static seq-padding is not supported with dynamic batching "
                "(max_dynamic_batch > 0); disable one", ORT_EP_FAIL};
        }
        compute_state.static_pad_input_axes = ParseNameAxisSpec(static_pad_inputs_);
        // Outputs: MIGraphX program params are named "#output_N", not their ONNX
        // names, so resolve the user's "logits:1" spec to (ORT output index -> axis)
        // via output_name_indices; the runtime slice matches on index.
        compute_state.static_pad_output_axes_by_index.clear();
        for (const auto& [oname, axis] : ParseNameAxisSpec(static_pad_outputs_)) {
            if (const auto it{output_name_indices.find(oname)}; it != output_name_indices.end()) {
                compute_state.static_pad_output_axes_by_index.emplace(it->second, axis);
            }
        }
        // No named inputs -> nothing to pad; keep the feature inert.
        if (compute_state.static_pad_input_axes.empty()) {
            compute_state.static_pad_seq = false;
        }
    }

    if (max_dynamic_batch_ > 0 || !compile_batches_.empty()) {
        compute_state.has_dynamic_batch = max_dynamic_batch_ > 0;
        compute_state.compiled_batch_sizes = GenerateCompiledBatchSizes(
            max_dynamic_batch_, compile_batches_);
    }

    compute_state.defer_compilation = true;
    if (use_plan_cache) {
        RETURN_IF_ERROR(PreloadMxrPrograms(pre_plan, input_name_indices, compute_state.cached_programs,
            force_recompile_, effective_cache_dir, effective_mxr_prefix));
        if (precompile_at_load_) {
            RETURN_IF_ERROR(CompileMissingPrograms(pre_plan, input_name_indices, onnx_string,
                compute_state.in_memory_initializers, compute_state.cached_programs, t_,
                enable_fp16_, enable_bf16_, enable_int8_, enable_fp8_,
                int8_calibration_cache_available_, dynamic_ranges_, exhaustive_tune_,
                effective_mlss_use_specific_ops, compute_mode_, problem_cache_paths_, hiprtc_disable_processes_,
                disable_compiled_model_caching_, model_path, external_data_dir_, effective_cache_dir,
                effective_mxr_prefix));
        }
        if (!compute_state.cached_programs.empty()) {
            compute_state.program = SelectDefaultProgram(compute_state.cached_programs, pre_bucketed,
                pre_batch_sizes, pre_shapes_by_name, input_name_indices);
            if (pre_bucketed) {
                compute_state.compiled_batch_sizes = pre_batch_sizes;
                compute_state.has_dynamic_batch = true;
                // A symbolic-batch program is registered under every bucket key.  Record each
                // key's batch so that with hipGraph or coalesce_io it runs on the staging path
                // at that batch, like a per-bucket program.
                for (const auto& [key, batch] : SymbolicBucketTargets(pre_plan, input_name_indices)) {
                    if (const auto it{compute_state.cached_programs.find(key)};
                        it != compute_state.cached_programs.end() && program_has_dynamic_outputs(it->second)) {
                        compute_state.symbolic_bucket_batch.emplace(key, batch);
                    }
                }
                if (!compute_state.symbolic_bucket_batch.empty()) {
                    compute_state.symbolic_base_shapes = pre_shapes_by_name;
                    const auto output_shapes{compute_state.program.get_output_shapes()};
                    compute_state.symbolic_output_batched.clear();
                    for (const auto& s : output_shapes) {
                        compute_state.symbolic_output_batched.push_back(s.dynamic());
                    }
                    ORT_CXX_LOGF_NOEXCEPT(logger_, ORT_LOGGING_LEVEL_INFO,
                        "[mgx-symbolic] symbolic-batch program registered for %zu bucket(s); %s",
                        compute_state.symbolic_bucket_batch.size(),
                        (hip_graph_enable_ || coalesce_io_enable_)
                            ? "runs on the staging path at its bucket's batch"
                            : "runs eagerly at the request's batch");
                }
            } else {
                compute_state.has_input_shapes = true;
                const auto output_shapes{compute_state.program.get_output_shapes()};
                for (const auto& [n, s] : zip(output_names, output_shapes)) {
                    // A dynamic output has no fixed lengths to pin; it is sized at run time.
                    if (!s.dynamic()) {
                        compute_state.onnx_options.set_input_parameter_shape(n, s.lengths());
                    }
                }
            }
            backend_telemetry_.loaded_from_cache = true;
        } else {
            // Nothing was loaded and nothing was precompiled, so compute_state.program is
            // still the default-constructed (empty) program: the parse/compile above is
            // skipped whenever use_plan_cache is set.  Clearing has_input_shapes routes the
            // first Compute() call through its first-call path, which sets the parameter
            // shapes from the actual input tensors and then compiles and saves the MXR.
            compute_state.has_input_shapes = false;
        }
        compute_state.defer_compilation = AnyPlannedTargetMissing(pre_plan, input_name_indices,
            compute_state.cached_programs);
    } else if (has_input_shape && program.get_parameter_shapes().size() > 0) {
        compute_state.defer_compilation = false;
    }

    // Move the per-bucket hipGraph warmup+capture off the hot path: capture every compiled
    // bucket now so the first inference of each bucket replays instead of paying the
    // (tens-to-100+ ms) cold capture.  Always runs when hipGraph is on and the (prewarmable)
    // staging path is primary -- i.e. under coalesce_io; with coalesce_io off the primary
    // path is direct-bind, which bakes in per-request ORT pointers and cannot be prewarmed
    // (forcing staging there would be a steady-state regression).  No-op unless the bucket
    // programs are already in memory (preloaded from .mxr or precompiled at load).
    if (compute_state.hip_graph_enable && compute_state.coalesce_io &&
        !compute_state.cached_programs.empty()) {
        PrewarmHipGraphs(compute_state, /*force_staging=*/true);
    } else if (compute_state.hip_graph_enable && !compute_state.coalesce_io && prewarm_staging_ &&
               !compute_state.cached_programs.empty()) {
        // coalesce_io off: direct-bind graphs cannot be prewarmed (they bake in per-request
        // ORT pointers), but the staging graphs used by padded calls can.
        PrewarmHipGraphs(compute_state, /*force_staging=*/false);
    }

    node_compute_info = std::make_unique<NodeComputeInfo>(*this).release();
    return STATUS_OK;
}

Ort::Status ExecutionProvider::CreateNodeComputeInfoFromCache(const Ort::ConstGraph& graph,
    const Ort::ConstNode& fused_node, const Map<size_t>& input_name_indices, const Map<size_t>& output_name_indices,
    OrtNodeComputeInfo*& node_compute_info)
{
    std::string name{fused_node.GetName()};

    fs::path ctx_cache_dir{cache_dir_};
    if (ctx_cache_dir.empty()) {
        if (!context_file_path_.empty()) {
            ctx_cache_dir = context_file_path_.parent_path();
        } else {
            const auto model_path{graph.GetModelPath()};
            if (!model_path.empty()) {
                ctx_cache_dir = fs::path{model_path}.parent_path();
            }
        }
    }

    const auto current_sdk_version{
        std::to_string(MIGRAPHX_VERSION_MAJOR) + "." +
        std::to_string(MIGRAPHX_VERSION_MINOR) + "." +
        std::to_string(MIGRAPHX_VERSION_PATCH)};

    try {
        EpContextNodeReader ep_ctx_reader{*this, graph, logger_, ctx_cache_dir,
            compute_capability_, current_sdk_version};
        auto program{ep_ctx_reader.GetProgram()};
        if (!program_outputs_are_standard(program)) {
            throw std::runtime_error{
                "EPContext contains a non-standard MIGraphX output; regenerate it"};
        }
        std::vector<std::size_t> mgx_output_to_ort;
        RETURN_IF_ERROR(BuildMgxOutputToOrt(ep_ctx_reader.OutputNames(), output_name_indices,
            mgx_output_to_ort));

        ep_context_compute_states_.emplace(name,
            EpContextComputeState{
                mutex_,
                device_id_,
                t_,
                std::move(program),
                input_name_indices,
                output_name_indices,
                std::move(mgx_output_to_ort),
            });
    } catch (const std::exception& e) {
        return Ort::Status{e.what(), ORT_INVALID_GRAPH};
    }

    node_compute_info = std::make_unique<EpContextNodeComputeInfo>(*this).release();
    return STATUS_OK;
}

Ort::Status ExecutionProvider::Compile(const std::vector<Ort::ConstGraph>& graphs,
    const std::vector<Ort::ConstNode>& fused_nodes, gsl::span<OrtNodeComputeInfo*> node_compute_infos,
    gsl::span<OrtNode*> ep_context_nodes) noexcept
try {
    // Reset the backend-specific telemetry gathered for this compile. Generic
    // fields (model, version, ...) are collected by the wrapper; here we only
    // record what is specific to MIGraphX (gfx arch and MXR cache state).
    backend_telemetry_.backend = telemetry::Backend::MIGraphX;
    backend_telemetry_.has_gfx_arch = !compute_capability_.empty();
    std::snprintf(backend_telemetry_.gfx_arch, sizeof(backend_telemetry_.gfx_arch),
        "%s", compute_capability_.c_str());
    backend_telemetry_.has_loaded_from_cache = true;
    backend_telemetry_.loaded_from_cache = false;

    for (const auto& [graph, fused_node, node_compute_info, ep_context_node] : zip(graphs, fused_nodes, node_compute_infos, ep_context_nodes)) {
        const auto input_name_indices{BuildInputNameIndices(graph, fused_node)};
        const auto outputs{GetValueInfos(fused_node.GetOutputs())};
        std::unordered_map<std::string, size_t> output_name_indices;
        output_name_indices.reserve(outputs.size());
        for (const auto& [i, output] : enumerate(outputs)) {
            output_name_indices.emplace(output.GetName(), i);
        }

        if (EpContextNodeReader::GraphHasContextNode(graph)) {
            backend_telemetry_.loaded_from_cache = true;
            RETURN_IF_ERROR(CreateNodeComputeInfoFromCache(graph, fused_node, input_name_indices,
                output_name_indices, node_compute_info));
        } else {
            // The compute mode is part of the key: two modes produce different
            // binaries from the same graph, and without this an A/B between
            // modes silently replays the other mode's cached program.
            const auto mxr_prefix{hash::ToHex(MIGraphX_Version) + "-" + GenerateGraphId(graph) + "-" +
                hash::ToHex(std::string_view{device_prop_.gcnArchName}) + "-" +
                hash::ToHex(static_cast<std::uint64_t>(compute_mode_)) + "-"};

            RETURN_IF_ERROR(CreateNodeComputeInfoFromGraph(graph, fused_node, input_name_indices,
                output_name_indices, mxr_prefix, node_compute_info, ep_context_node));
        }
    }
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

Ort::Status ExecutionProvider::ReleaseNodeComputeInfos(const gsl::span<OrtNodeComputeInfo*> node_compute_info) noexcept
try {
    for (const auto& info : node_compute_info) {
        delete info;
    }
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

Ort::Status ExecutionProvider::OnRunEnd(const OrtRunOptions* /* run_options */, bool /* sync_stream */) noexcept
try {
    HIP_RETURN_IF_ERROR(hipSetDevice(device_id_));
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

Ort::Status ExecutionProvider::CreateSyncStreamForDevice(const OrtMemoryDevice* memory_device, OrtSyncStreamImpl** stream)
try {
    // Adopt the application-owned stream when one was supplied via provider
    // options (mirrors the built-in EP); otherwise SyncStream creates+owns its own.
    const auto external_stream{has_user_compute_stream_
        ? static_cast<hipStream_t>(user_compute_stream_)
        : static_cast<hipStream_t>(nullptr)};
    *stream = std::make_unique<hip::SyncStream>(*this, device_id_, external_stream).release();
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

Ort::Status ExecutionProvider::GetKernelRegistry(const OrtKernelRegistry** kernel_registry) const
try {
    return factory_.GetKernelRegistry(ep_name_, *kernel_registry);
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

Ort::Status NodeComputeInfo::CreateState(OrtNodeComputeContext* compute_context, void*& compute_state) noexcept
try {
    const auto fused_node_name{ep_.ep_api.NodeComputeContext_NodeName(compute_context)};
    auto& cs{ep_.GetComputeState(fused_node_name)};
    compute_state = &cs;
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

namespace {

// Resolved once per Compute call and threaded to each mechanism path so the
// direct / staging / eager branches never re-read shapes or re-derive the batch.
struct ComputeIOInfo {
    DynamicBatchContext dyn{};
    StaticSeqContext seq{};
    ShapeKey shape_key{};
    bool needs_padding{false};
    bool shapes_known_unchanged{false};  // trace: batch-unchanged steady-state fast path hit
    const migraphx::program_parameter_shapes* param_shapes{nullptr};
    hipStream_t     hip_stream{nullptr};  // ORT compute stream, resolved once per call
};

// Map an actual input shape to the shape the program is compiled for, in place: a
// batched input (axis-0 extent == requested batch) is bucketed up to the target
// batch, and a named seq input has its token axis padded up to the static target
// length.  Single source of truth for the transform applied by both the shape hash
// and the parse-time parameter shapes, so the two can never drift.
void ApplyEffectiveShape(std::vector<std::int64_t>& shape, const std::string& name,
    const DynamicBatchContext& dyn, const StaticSeqContext& seq) {
    if (dyn.active && !shape.empty() &&
        static_cast<std::size_t>(shape.front()) == dyn.requested_batch) {
        shape.front() = static_cast<std::int64_t>(dyn.target_batch);
    }
    if (seq.active && seq.input_axes != nullptr) {
        if (const auto it{seq.input_axes->find(name)}; it != seq.input_axes->end()) {
            const int axis{it->second};
            if (axis >= 0 && static_cast<std::size_t>(axis) < shape.size() &&
                static_cast<std::size_t>(shape[axis]) == seq.real_len) {
                shape[axis] = static_cast<std::int64_t>(seq.target_len);
            }
        }
    }
}

// Resolve static seq-padding for this call (inert when disabled).  A named input is
// padded on its token axis to the fixed target length, only for prefill: the axis
// extent must be in (1, target).  decode (extent == 1) and already-max prompts are
// left alone.  Returns an inactive context when static_pad_seq_len == 0.
StaticSeqContext ResolveSeqPadding(ComputeState& compute_state,
    const Ort::KernelContext& kernel_context) {
    StaticSeqContext seq{};
    if (!compute_state.static_pad_seq) {
        return seq;
    }
    const auto& input_name_indices{compute_state.input_name_indices};
        // Take the target from the attention mask (axis 1; axis 0 is batch, scaled by num_beams).
        // It carries the length the caller is really generating with, and is the same length it
        // sized its KV cache to.  The configured value cannot be trusted here: for OGA it is
        // config.search.max_length, read while the session is created, so a caller that sets
        // max_length on GeneratorParams sets it too late for us and we would pad to the model's
        // full context.  An explicit env value still wins; models with no mask keep the
        // configured length.
        static const std::string kAttentionMaskInput{"attention_mask"};
        std::size_t target{compute_state.static_pad_seq_len};
        if (not compute_state.static_pad_seq_len_from_env) {
            if (const auto mask_it{input_name_indices.find(kAttentionMaskInput)};
                mask_it != input_name_indices.end()) {
                const auto mask_shape{
                    kernel_context.GetInput(mask_it->second).GetTensorTypeAndShapeInfo().GetShape()};
                if (mask_shape.size() > 1 && mask_shape[1] > 0) {
                    target = static_cast<std::size_t>(mask_shape[1]);
                }
            }
        }
        for (const auto& [name, axis] : compute_state.static_pad_input_axes) {
            if (target == 0) {
                break;  // nothing usable to pad to -> leave shapes untouched (inert, as before)
            }
            const auto it{input_name_indices.find(name)};
            if (it == input_name_indices.end()) {
                continue;
            }
            const auto shape{kernel_context.GetInput(it->second).GetTensorTypeAndShapeInfo().GetShape()};
            if (axis < 0 || static_cast<size_t>(axis) >= shape.size()) {
                continue;
            }
            const auto extent{static_cast<size_t>(shape[axis])};
            if (extent > 1 && extent < target) {
                seq.active = true;
                seq.real_len = extent;
                seq.target_len = target;
                seq.input_axes = &compute_state.static_pad_input_axes;
                break;  // all named inputs share the same token length this call
            }
        }
    return seq;
}

// Single pass over the model inputs: gather the raw dims (flattened), record each input's
// rank and raw data ptr, and resolve the dynamic-batch bucket from the lowest-index input's
// axis-0.  Fills `current_input_shapes` (a caller-owned reusable buffer -- item 3) so the
// caller can compare/hash without a per-call alloc.
//
// Fast path: under dynamic batching with seq padding inactive, only the batch changes
// call-to-call, so read just the representative (lowest-index) input's axis-0.  If it
// matches the previous call every input shape is unchanged: refresh only the data pointers,
// reuse the cached template, and set `shapes_known_unchanged` so the caller skips the
// compare/rehash.  A batch change, seq activity, first call, or non-batching model falls
// through to the full scan.
void GatherInputShapesAndBatch(ComputeState& compute_state,
    const Ort::KernelContext& kernel_context, DynamicBatchContext& dyn,
    std::vector<std::int64_t>& current_input_shapes, bool seq_active,
    hipStream_t hip_stream, bool& shapes_known_unchanged) {
    shapes_known_unchanged = false;
    compute_state.inputs_coalesced_this_call = false;
    const auto& input_name_indices{compute_state.input_name_indices};

    // Build the flat scan order once, mirroring the map's iteration order so the flattened
    // shape layout (and the hashes derived from it) is unchanged while the hot loops read a
    // contiguous vector.
    if (compute_state.input_scan_order.size() != input_name_indices.size()) {
        compute_state.input_scan_order.clear();
        compute_state.input_scan_order.reserve(input_name_indices.size());
        for (const auto& [name, index] : input_name_indices) {
            compute_state.input_scan_order.push_back(InputScanEntry{name, index});
        }
    }
    const auto& scan_order{compute_state.input_scan_order};
    const bool track_batch{compute_state.max_dynamic_batch > 0};

    // ── Steady-state fast path: read only the representative input's batch ──
    if (track_batch && !seq_active && !compute_state.last_seq_active &&
        compute_state.has_last_input_shapes && compute_state.last_dyn_active &&
        compute_state.has_batch_repr &&
        compute_state.cur_input_data.size() == input_name_indices.size() &&
        compute_state.batch_repr_index < compute_state.cur_input_data.size()) {
        const auto repr_value{kernel_context.GetInput(compute_state.batch_repr_index)};
        const auto repr_info{repr_value.GetTensorTypeAndShapeInfo()};
        const OrtTensorTypeAndShapeInfo* repr_handle{repr_info};
        const std::size_t repr_rank{repr_info.GetDimensionsCount()};
        if (repr_rank > 0) {
            thread_local std::vector<std::int64_t> repr_dims;
            repr_dims.resize(repr_rank);
            Ort::ThrowOnError(Ort::GetApi().GetDimensions(repr_handle, repr_dims.data(), repr_rank));
            const auto requested_batch{static_cast<std::size_t>(repr_dims.front())};
            if (requested_batch == compute_state.last_dyn_requested_batch) {
                // Batch unchanged -> every input shape is unchanged; reuse the cached
                // ranks / axis0 / dims template.  Fuse the coalesced gather into this
                // pass when the arena is active; otherwise just refresh the data pointers
                // for the copy that follows.
                dyn.requested_batch = requested_batch;
                dyn.target_batch = compute_state.last_dyn_target_batch;
                dyn.active = true;
                const ShapeKey fast_key{hash::ShapeKeyOf(compute_state.last_input_shapes_hash)};
                if (!TryFusedCoalesceGather(compute_state, kernel_context, dyn, fast_key,
                        hip_stream)) {
                    for (const auto& entry : scan_order) {
                        if (entry.ort_index < compute_state.cur_input_data.size()) {
                            compute_state.cur_input_data[entry.ort_index] =
                                kernel_context.GetInput(entry.ort_index).GetTensorRawData();
                        }
                    }
                }
                shapes_known_unchanged = true;
                return;
            }
        }
    }

    // ── Full scan (first call, batch changed, seq active, or non-batching) ─────
    current_input_shapes.clear();
    current_input_shapes.reserve(scan_order.size() * 4);
    // Raw input data ptrs (by ORT index), reused by the coalesced copy; nullptr for
    // any index the scan skips.
    compute_state.cur_input_data.assign(input_name_indices.size(), nullptr);
    // Per-input axis-0 extent (by ORT index), reused by the batch-pad copy to confirm
    // an input is actually batched without a second per-call shape read.
    compute_state.cur_input_axis0.assign(input_name_indices.size(), -1);
    // Per-input dim counts, so the shape-changed rehash slices current_input_shapes by
    // offset instead of re-fetching shapes.
    compute_state.cur_input_ranks.clear();
    compute_state.cur_input_ranks.reserve(scan_order.size());
    // Reused per input: dims read via the C API to avoid a GetShape() vector alloc each.
    std::vector<std::int64_t> dims;
    bool have_batch_min{false};
    std::size_t batch_min_index{0};
    std::size_t requested_batch{0};
    for (const auto& entry : scan_order) {
        const auto index{entry.ort_index};
        const auto input_value{kernel_context.GetInput(index)};
        const auto info{input_value.GetTensorTypeAndShapeInfo()};
        const OrtTensorTypeAndShapeInfo* info_handle{info};
        const std::size_t rank{info.GetDimensionsCount()};
        dims.resize(rank);
        if (rank > 0) {
            Ort::ThrowOnError(Ort::GetApi().GetDimensions(info_handle, dims.data(), rank));
        }
        current_input_shapes.insert(current_input_shapes.end(), dims.begin(), dims.end());
        compute_state.cur_input_ranks.push_back(static_cast<std::uint32_t>(rank));
        if (index < compute_state.cur_input_data.size()) {
            compute_state.cur_input_data[index] = input_value.GetTensorRawData();
        }
        if (index < compute_state.cur_input_axis0.size() && rank > 0) {
            compute_state.cur_input_axis0[index] = dims.front();
        }
        if (track_batch && rank > 0 && (!have_batch_min || index < batch_min_index)) {
            have_batch_min = true;
            batch_min_index = index;
            requested_batch = static_cast<std::size_t>(dims.front());
        }
    }
    // Remember the representative input so the next call's fast path reads only it.
    compute_state.has_batch_repr = have_batch_min;
    compute_state.batch_repr_index = batch_min_index;
    if (track_batch && requested_batch > 0) {
        if (compute_state.compiled_batch_sizes.empty()) {
            compute_state.compiled_batch_sizes = GenerateCompiledBatchSizes(
                compute_state.max_dynamic_batch, compute_state.compile_batches);
        }
        const auto bucket{FindNearestCompiledBatchSize(requested_batch, compute_state.compiled_batch_sizes)};
        dyn.requested_batch = requested_batch;
        dyn.target_batch = bucket > 0 ? bucket : requested_batch;
        dyn.active = true;
    }
}

// Hash every input's effective (batch/seq-transformed) shape, reusing the dims already
// gathered in current_input_shapes + cur_input_ranks (no GetShape() re-fetch).  Used
// for both the first-call seed and the shape-changed rehash so there is a single
// hashing code path -- the two can never produce divergent keys for identical inputs.
hash::Value HashEffectiveInputShapes(const ComputeState& compute_state,
    const std::vector<std::int64_t>& current_input_shapes,
    const DynamicBatchContext& dyn, const StaticSeqContext& seq) {
    hash::Value input_shapes_hash{};
    std::vector<std::int64_t> dims;
    std::size_t shape_off{0};
    std::size_t rank_idx{0};
    for (const auto& entry : compute_state.input_scan_order) {
        const std::size_t rank{compute_state.cur_input_ranks[rank_idx++]};
        dims.assign(current_input_shapes.begin() + shape_off,
                    current_input_shapes.begin() + shape_off + rank);
        shape_off += rank;
        ApplyEffectiveShape(dims, entry.name, dyn, seq);
        hash::Hash(input_shapes_hash,
            gsl::span<const std::int64_t>{dims.data(), dims.size()});
    }
    return input_shapes_hash;
}

// True when this call's effective input shapes equal the previous call's given that only
// the dynamic-batch value moved (item 2).  Walks both flattened raw-shape arrays in
// lockstep using the shared per-input ranks: each input's axis-0 is mapped through its own
// requested->target batch substitution (mirroring ApplyEffectiveShape's batch rule) and
// compared, while every non-batch dim must match exactly.  The caller guarantees seq
// padding is inactive on both calls and the two buckets match, so a true result means the
// effective-shape hash is identical to the previous call's and can be reused unrecomputed.
bool EffectiveShapesEqualModuloBatch(
    const std::vector<std::int64_t>& current, const std::vector<std::int64_t>& last,
    const std::vector<std::uint32_t>& ranks,
    std::size_t req, std::size_t target, std::size_t last_req, std::size_t last_target) {
    std::size_t off{0};
    for (const std::uint32_t rank : ranks) {
        if (rank > 0) {
            const std::int64_t cf{current[off]};
            const std::int64_t lf{last[off]};
            const std::int64_t cf_eff{static_cast<std::size_t>(cf) == req
                ? static_cast<std::int64_t>(target) : cf};
            const std::int64_t lf_eff{static_cast<std::size_t>(lf) == last_req
                ? static_cast<std::int64_t>(last_target) : lf};
            if (cf_eff != lf_eff) {
                return false;
            }
            for (std::uint32_t k{1}; k < rank; ++k) {
                if (current[off + k] != last[off + k]) {
                    return false;
                }
            }
        }
        off += rank;
    }
    return true;
}

// Mark shape_key as most-recently-used in the co-resident LRU.
void TouchResident(ComputeState& cs, ShapeKey shape_key) {
    auto& lru{cs.resident_lru};
    if (const auto it{std::find(lru.begin(), lru.end(), shape_key)}; it != lru.end()) {
        lru.erase(it);
    }
    lru.push_back(shape_key);
}

// Retain `program` under `shape_key`, bounded by max_resident_programs (LRU).
// A program and everything captured against it are evicted together: a
// CapturedHipGraph holds device pointers into its program's own arguments
// (extra_outputs) and bakes them into the graph, so a graph entry outliving its
// program would replay into freed memory.  The staging buffers are NOT freed --
// they are shared by every resident program and are re-sized by AllocateStaging
// when a program needs more than the current allocation.
void RetainProgram(ComputeState& cs, ShapeKey shape_key, const migraphx::program& program,
    hipStream_t stream) {
    // The load-time paths (PreloadMxrPrograms / CompileMissingPrograms) insert into
    // cached_programs directly, so the LRU can start out not knowing about keys the map
    // already holds -- and then the bound is enforced against a short list while the map
    // grows past it.  Adopt any stranger as least-recently-used before bounding.
    if (cs.resident_lru.size() < cs.cached_programs.size()) {
        for (const auto& entry : cs.cached_programs) {
            if (std::find(cs.resident_lru.begin(), cs.resident_lru.end(), entry.first) ==
                cs.resident_lru.end()) {
                cs.resident_lru.insert(cs.resident_lru.begin(), entry.first);
            }
        }
    }
    cs.cached_programs.insert_or_assign(shape_key, program);
    TouchResident(cs, shape_key);
    if (cs.max_resident_programs == 0 || cs.resident_lru.size() <= cs.max_resident_programs) {
        return;
    }
    // hipGraphExecDestroy on a graph still executing is undefined, and Compute does not
    // drain the stream in the steady state, so drain once before dropping anything.
    HIP_CALL_THROW(hipStreamSynchronize(stream));
    while (cs.resident_lru.size() > cs.max_resident_programs) {
        const auto victim{cs.resident_lru.front()};
        cs.resident_lru.erase(cs.resident_lru.begin());
        DestroyHipGraphsFor(cs, victim);
        cs.direct_bind_cache.erase(victim);
        cs.staging_bind_cache.erase(victim);
        cs.cached_param_shapes.erase(victim);
        // Scratch is per compiled variant, not shared, so it goes with the program.  The
        // "never erased mid-session" invariant the cached scratch_slot pointers rely on
        // only covers live binds, and both bind caches for this key are dropped above.
        if (const auto sit{cs.scratch_bufs.find(victim)}; sit != cs.scratch_bufs.end()) {
            if (sit->second.data != nullptr) {
                (void)hipFree(sit->second.data);
            }
            cs.scratch_bufs.erase(sit);
        }
        // The coalesce arena is per bucket too, and the bind that pointed into it was
        // dropped above, so it goes with the program rather than accumulating.
        if (const auto ait{cs.coalesce_arenas.find(victim)}; ait != cs.coalesce_arenas.end()) {
            if (ait->second.dev != nullptr) {
                (void)hipFreeAsync(ait->second.dev, stream);
            }
            cs.coalesce_arenas.erase(ait);
        }
        cs.cached_programs.erase(victim);
        ++cs.coresident_evictions;
    }
}

// Resolve the program for shape_key: reuse the in-memory cached program if present,
// otherwise load the .mxr or (re)parse + calibrate + compile + save, then drop any
// per-shape caches bound to the previous program and record the active key.  Mirrors
// the built-in EP's handle_input_shape_mismatch + load_or_compile_model split.  Only
// called on a shape miss (the hot path skips it).  Throws on parse/compile failure.
void ResolveProgram(ComputeState& compute_state, const Ort::KernelContext& kernel_context,
    ShapeKey shape_key, const hash::Value& input_shapes_hash,
    const DynamicBatchContext& dyn, const StaticSeqContext& seq) {
    const auto& input_name_indices{compute_state.input_name_indices};
    auto& program{compute_state.program};
    auto& onnx_options{compute_state.onnx_options};

        bool loaded_from_cache{false};

    if (const auto cit{compute_state.cached_programs.find(shape_key)};
            cit != compute_state.cached_programs.end()) {
            program = cit->second;
            loaded_from_cache = true;
            if (compute_state.coresident_programs) {
                TouchResident(compute_state, shape_key);
                ++compute_state.coresident_hits;
            }
        } else if (compute_state.hip_graph_enable && !dyn.active &&
                   !compute_state.coresident_programs) {
            // Unbounded dynamic-shape (e.g. LLM) path: keep only the current shape's
            // graph/staging, so invalidate before the program changes.
            // Skipped under co-residency -- there the other shapes' graphs are exactly
            // what we are keeping, and staging is re-sized on demand (AllocateStaging)
            // rather than torn down on every shape switch.
            DestroyHipGraphs(compute_state);
        FreeStaging(compute_state,
            static_cast<hipStream_t>(kernel_context.GetGPUComputeStream()));
        // Direct-bind bindings reference the graphs just destroyed; drop them
        // so they are repopulated (and re-captured) against the new program.
        // Clear param shapes too so the map does not grow per token length.
        compute_state.direct_bind_cache.clear();
        compute_state.cached_param_shapes.clear();
        }

        if (!loaded_from_cache) {
        migraphx::program_parameters compile_params{};
        fs::path mxr_path;
        if (!compute_state.cache_dir.empty()) {
            mxr_path = compute_state.cache_dir /
                (compute_state.mxr_prefix + hash::ToHex(input_shapes_hash) + ".mxr");
        }
        if (compute_state.force_recompile || !load_compiled_program(program, mxr_path)) {
            const auto external_data_dir{compute_state.external_data_dir.empty() ?
                compute_state.model_path.parent_path() : compute_state.external_data_dir};
            onnx_options.set_external_data_path(external_data_dir.string());
            compute_state.in_memory_initializers.Register(onnx_options);
            // Set input parameter shapes for the parse (onnx_options' only consumer),
            // applying the same effective-shape transform used to hash so the compiled
            // program matches the key it is cached under.
            for (const auto& [pname, pindex] : input_name_indices) {
                auto pshape{kernel_context.GetInput(pindex).GetTensorTypeAndShapeInfo().GetShape()};
                ApplyEffectiveShape(pshape, pname, dyn, seq);
                onnx_options.set_input_parameter_shape(pname, {pshape.begin(), pshape.end()});
            }
            program = migraphx::parse_onnx_buffer(compute_state.onnx_string, onnx_options);
            // Pre-compile shapes, for calibration only.
            const auto calib_param_shapes{program.get_parameter_shapes()};
            if ((compute_state.enable_int8 ^ compute_state.enable_fp8) && compute_state.int8_calibration_cache_available) {
                for (const auto& name : calib_param_shapes.names()) {
                    if (input_name_indices.count(name) > 0) {
                        const auto index{input_name_indices.at(name)};
                        auto value{kernel_context.GetInput(index)};
                        auto tensor_info{value.GetTensorTypeAndShapeInfo()};
                        const auto tensor_shape{tensor_info.GetShape()};
                        const auto tensor_type{tensor_info.GetElementType()};

                        migraphx_shape_datatype_t datatype;
                        GetMIGraphXType(tensor_type, datatype);

                        if (const auto prog_shapes{calib_param_shapes[name]}; datatype != prog_shapes.type()) {
                            throw std::runtime_error{"NodeComputeInfo::Compute(): input parameter type mismatch"};
                        }

                        compile_params.add(name, migraphx::argument{calib_param_shapes[name],
                            GetGpuInputData(compute_state, kernel_context, name, index, calib_param_shapes[name], nullptr)});
                    }
                }
            }
            calibrate_and_quantize(program, compute_state.t, compile_params,
                compute_state.enable_fp16, compute_state.enable_bf16, compute_state.enable_int8,
                compute_state.enable_fp8, compute_state.int8_calibration_cache_available, compute_state.dynamic_ranges);

            compile_program(program, compute_state.t, compute_state.exhaustive_tune,
                compute_state.mlss_use_specific_ops, compute_state.compute_mode,
                compute_state.problem_cache_paths, compute_state.hiprtc_disable_processes);
            if (!compute_state.disable_compiled_model_caching) {
                save_compiled_program(program, mxr_path);
            }
        }
        // Keep the freshly compiled program so it (and its captured graph) survive
        // later shape/bucket switches.
            if (compute_state.coresident_programs) {
            // Co-residency: retain every compiled program under an LRU bound, so a
            // prefill<->decode switch is a map hit instead of a full recompile.
            RetainProgram(compute_state, shape_key, program,
                static_cast<hipStream_t>(kernel_context.GetGPUComputeStream()));
        } else if (dyn.active || !compute_state.defer_compilation) {
            compute_state.cached_programs.emplace(shape_key, program);
        }
        // Freshly built -> drop anything cached against the old program.
        compute_state.staging_bind_cache.erase(shape_key);
        compute_state.direct_bind_cache.erase(shape_key);
        compute_state.cached_param_shapes.erase(shape_key);
    }
    // Program now matches this call's shapes; record its key for the next compare.
    compute_state.active_program_shape_key = shape_key;
    compute_state.has_active_program_shape_key = true;
    compute_state.program_has_dynamic_outputs = program_has_dynamic_outputs(program);
}

// Cache-tier stage (orchestrator): resolve padding, gather input shapes once, hash +
// match against the active program (compiling on a miss), then bind param_shapes and
// record everything the mechanism paths need into `io`.  This collapses the built-in
// EP's ultra-fast / fast / standard tiers into a single deterministic pass so no
// mechanism path re-reads shapes.  Throws on failure (the Compute function-try-block
// converts it to a Status).
Ort::Status ResolveComputeIO(ComputeState& compute_state,
    const Ort::KernelContext& kernel_context, ComputeIOInfo& io) {
    // 1. Resolve the padding contexts for this call (both inert when disabled).
    const StaticSeqContext seq{ResolveSeqPadding(compute_state, kernel_context)};
    DynamicBatchContext dyn{};

    // 2. Single pass: gather input shapes + data ptrs and resolve the dynamic-batch
    //    bucket.  Fills the reusable scratch (item 3, no per-call alloc).  If the raw
    //    shapes are identical to the previous call we reuse the cached hash and skip the
    //    rehash/match work below.
    auto& current_input_shapes{compute_state.input_shapes_scratch};
    bool shapes_known_unchanged{false};
    GatherInputShapesAndBatch(compute_state, kernel_context, dyn, current_input_shapes,
        seq.active, io.hip_stream, shapes_known_unchanged);
    // When the scan proved the shapes unchanged (batch identical to the previous call) it
    // left current_input_shapes stale, so trust the flag and skip the full-buffer compare.
    const bool shapes_unchanged{shapes_known_unchanged ||
                                (compute_state.has_last_input_shapes &&
                                 current_input_shapes == compute_state.last_input_shapes)};

    // Item 2: effective-hash reuse across same-bucket dynamic-batch calls.  When the raw
    //    shapes differ only in the batch value (same target bucket, same non-batch dims,
    //    seq inactive on both calls) the effective shape -- and thus its hash -- is
    //    identical to the previous call, so the whole rehash is skipped.  Guarded so it
    //    can never reuse a hash across buckets or seq-padding changes.
    const bool effective_unchanged{!shapes_unchanged && compute_state.has_last_input_shapes &&
        !seq.active && !compute_state.last_seq_active &&
        dyn.active && compute_state.last_dyn_active &&
        dyn.target_batch == compute_state.last_dyn_target_batch &&
        current_input_shapes.size() == compute_state.last_input_shapes.size() &&
        compute_state.cur_input_ranks == compute_state.last_input_ranks &&
        EffectiveShapesEqualModuloBatch(current_input_shapes, compute_state.last_input_shapes,
            compute_state.cur_input_ranks, dyn.requested_batch, dyn.target_batch,
            compute_state.last_dyn_requested_batch, compute_state.last_dyn_target_batch)};

    // 3. Hash the effective input shapes (unless unchanged) and decide whether the
    //    active program still matches this call.  A single hashing path serves both
    //    the first-call seed and the shape-changed rehash.
    hash::Value input_shapes_hash{};
    bool input_shapes_match{compute_state.has_input_shapes};
    if (shapes_unchanged || effective_unchanged) {
        input_shapes_hash = compute_state.last_input_shapes_hash;
        input_shapes_match = true;
    } else {
        input_shapes_hash =
            HashEffectiveInputShapes(compute_state, current_input_shapes, dyn, seq);
        if (!compute_state.has_input_shapes) {
            // First call: seed the shapes hash and leave match false so we compile below.
            compute_state.has_input_shapes = true;
            input_shapes_match = false;
        }
    }

    // Integer key for the per-shape hot caches and the cached_programs lookup.
    const ShapeKey shape_key{hash::ShapeKeyOf(input_shapes_hash)};

    // Session creation compiled `program` for these static shapes but did not record its
    // key, so on the first call adopt it when its parameter shapes match this call's inputs
    // instead of recompiling it in ResolveProgram.
    if (!shapes_unchanged && input_shapes_match && !compute_state.has_active_program_shape_key) {
        const auto prog_shapes{compute_state.program.get_parameter_shapes()};
        bool same{prog_shapes.size() > 0};
        for (const auto& pname : prog_shapes.names()) {
            const std::string name{pname};
            const auto it{compute_state.input_name_indices.find(name)};
            if (it == compute_state.input_name_indices.end()) {
                continue;
            }
            auto shape{kernel_context.GetInput(it->second).GetTensorTypeAndShapeInfo().GetShape()};
            ApplyEffectiveShape(shape, name, dyn, seq);
            auto prog_lengths{prog_shapes[pname].lengths()};
            const auto prog_strides{prog_shapes[pname].strides()};
            if (prog_lengths.size() == 1 && prog_lengths.front() == 1 &&
                prog_strides.size() == 1 && prog_strides.front() == 0) {
                prog_lengths.clear();
            }
            if (std::vector<std::size_t>{shape.begin(), shape.end()} != prog_lengths) {
                same = false;
                break;
            }
        }
        if (same) {
            compute_state.active_program_shape_key = shape_key;
            compute_state.has_active_program_shape_key = true;
        }
    }

    // The active program matches iff its compiled key equals this call's.  (shapes_
    // unchanged already set true; the first call left it false so it compiles below.)
    if (!shapes_unchanged && input_shapes_match) {
        input_shapes_match = compute_state.has_active_program_shape_key &&
                             shape_key == compute_state.active_program_shape_key;
    }

    // 4. Shapes differ from the active program (e.g. LLMs / bucket switch): look up
    //    the program for this shape by its integer key, or (re)compile it.
    if (!input_shapes_match) {
        ResolveProgram(compute_state, kernel_context, shape_key, input_shapes_hash, dyn, seq);
    }

    // 5. Bind param_shapes for the program that will run this call (cached per hash;
    //    built once on a miss).
    auto& cached_param_shapes{compute_state.cached_param_shapes};
    auto param_shapes_it{cached_param_shapes.find(shape_key)};
    if (param_shapes_it == cached_param_shapes.end()) {
        param_shapes_it = cached_param_shapes.emplace(
            shape_key, compute_state.program.get_parameter_shapes()).first;
    }
    const auto& param_shapes{param_shapes_it->second};

    // 6. Item 4: remember these shapes so the next identical call takes the fast path.
    //    Set only after the (possible) recompile above, so the recorded hash always
    //    corresponds to a program that is compiled and ready for these shapes.  On a
    //    raw-shape change, swap the freshly filled scratch into last_input_shapes so the
    //    old buffer becomes next call's scratch (O(1), no alloc -- item 3).
    if (!shapes_unchanged) {
        std::swap(compute_state.last_input_shapes, current_input_shapes);
        compute_state.last_input_shapes_hash = input_shapes_hash;
        compute_state.has_last_input_shapes = true;
        compute_state.last_input_ranks = compute_state.cur_input_ranks;
    }
    // Record this call's batch/seq context every call (even on the fast paths) so the
    // item-2 reuse check always compares against the immediately previous call.
    compute_state.last_dyn_active = dyn.active;
    compute_state.last_dyn_requested_batch = dyn.requested_batch;
    compute_state.last_dyn_target_batch = dyn.target_batch;
    compute_state.last_seq_active = seq.active;

    // Whether this call needs the program run at a larger shape than the request
    // (batch bucketed up, or seq padded up).  Padding requires the staging path
    // (input pad / output slice); the direct-bind path cannot be used.
    const bool needs_batch_pad{dyn.active && dyn.target_batch > dyn.requested_batch};
    const bool needs_seq_pad{seq.active && seq.target_len > seq.real_len};

    io.dyn = dyn;
    io.seq = seq;
    io.shape_key = shape_key;
    io.needs_padding = needs_batch_pad || needs_seq_pad;
    io.shapes_known_unchanged = shapes_known_unchanged;
    io.param_shapes = &param_shapes;
    return STATUS_OK;
}

// Mechanism (built-in EP's use_direct_hip_graph): direct-bind (zero-copy)
// hipGraph.  Bind ORT input/output tensor pointers straight into the program and
// capture/replay with no staging copies.  Returns nullopt when this path does not
// apply (fall through to staging); otherwise the terminal Status.  Inputs are
// assumed device-resident (Triton's GPU-first io-binding hands the EP device
// pointers); gated on no batch/seq padding.  Any disqualifying case falls through;
// sustained ORT pointer drift disables the direct path at runtime (see
// RunProgramOrHipGraphDirect), which also lands on the staging path.
std::optional<Ort::Status> TryDirectBind(ComputeState& compute_state,
    const Ort::KernelContext& kernel_context, const ComputeIOInfo& io) {
    const auto& input_name_indices{compute_state.input_name_indices};
    auto& program{compute_state.program};
    const auto& param_shapes{*io.param_shapes};
    const auto& dyn{io.dyn};
    const auto shape_key{io.shape_key};
    const bool needs_padding{io.needs_padding};

    if (compute_state.use_direct_hip_graph && !needs_padding && param_shapes.size() > 0) {
        const auto hip_stream{io.hip_stream};

        // Populate the binding cache once per compiled shape (keyed by hash), so
        // subsequent calls for the same shape -- and alternating dynamic-batch
        // buckets -- reuse it, skipping the per-call name lookups and dtype checks.
        auto dbc_it{compute_state.direct_bind_cache.find(shape_key)};
        if (dbc_it == compute_state.direct_bind_cache.end()) {
            DirectBindCache dbc;
            PopulateDirectCaches(dbc, param_shapes, input_name_indices,
                compute_state.mgx_output_to_ort);
            // MIGraphX #output_N indices are constant per shape -- build once here.
            dbc.prog_output_indices.reserve(dbc.outputs.size());
            for (const auto& out : dbc.outputs) {
                dbc.prog_output_indices.push_back(out.output_index);
            }
            dbc_it = compute_state.direct_bind_cache.emplace(shape_key, std::move(dbc)).first;
        }
        auto& dbc{dbc_it->second};

        // Gather the current ORT device pointers into reused flat vectors (no
        // per-call maps, string hashing, or program_parameters.add(): those are
        // deferred to the capture/eager path).  Order matches dbc.inputs/outputs
        // so RunProgramOrHipGraphDirect can compare them positionally for drift.
        // Reuse the input ptrs captured during ResolveComputeIO's shape scan;
        // fall back to GetInput only for an index the scan did not record.
        dbc.cur_input_ptrs.resize(dbc.inputs.size());
        for (std::size_t i{0}; i < dbc.inputs.size(); ++i) {
            const auto ort_index{dbc.inputs[i].ort_index};
            const void* src{ort_index < compute_state.cur_input_data.size()
                ? compute_state.cur_input_data[ort_index] : nullptr};
            if (src == nullptr) {
                src = kernel_context.GetInput(ort_index).GetTensorRawData();
            }
            dbc.cur_input_ptrs[i] = const_cast<void*>(src);
        }
        dbc.cur_output_ptrs.resize(dbc.outputs.size());
        for (std::size_t i{0}; i < dbc.outputs.size(); ++i) {
            const auto& out{dbc.outputs[i]};
            auto output_tensor{kernel_context.GetOutput(out.ort_index,
                out.ort_shape.data(), out.ort_shape.size())};
            dbc.cur_output_ptrs[i] = output_tensor.GetTensorMutableRawData();
        }
        // EP-owned scratch (allocate-and-zero on first use, zero thereafter).
        // Presence + shape were resolved once in PopulateDirectCaches, and the
        // scratch_bufs slot is cached on the dbc, so this does no scan and (after
        // the first call) no map lookup.
        const auto scratch{GetOrAllocScratchCached(compute_state, dbc, shape_key, hip_stream)};

        RunProgramOrHipGraphDirect(compute_state, hip_stream, kernel_context, program,
            dbc, shape_key, scratch, dyn,
            compute_state.use_direct_hip_graph, compute_state.direct_recapture_count);
        return STATUS_OK;
    }
    return std::nullopt;
}

// Mechanism (built-in EP's staging hipGraph path): stage I/O into EP-owned
// buffers, bind scratch, then replay/capture a graph.  Required for hipGraph
// capture (pointer stability) and for dynamic batching (input padding / output
// slicing).  Returns nullopt when this path does not apply (fall through to
// eager); otherwise the terminal Status.
std::optional<Ort::Status> TryStaging(ComputeState& compute_state,
    const Ort::KernelContext& kernel_context, const ComputeIOInfo& io) {
    auto& program{compute_state.program};
    const auto& param_shapes{*io.param_shapes};
    const auto& dyn{io.dyn};
    const auto& seq{io.seq};
    const auto shape_key{io.shape_key};

    if ((compute_state.hip_graph_enable || dyn.active || seq.active) && param_shapes.size() > 0) {
        const auto hip_stream{io.hip_stream};
        AllocateStaging(compute_state, param_shapes, hip_stream, dyn, shape_key);
        // Item 3: reuse a cached binding for this shape hash.  Staging buffers and
        // scratch are pointer-stable until FreeStaging, so binding once and replaying
        // avoids re-doing N program_parameters.add() calls, string work, and a
        // scratch lookup on every inference.  The binding is resolved before the input
        // copy because it also carries the flat input-copy plan the copy consumes, so
        // the per-call copy touches no parameter names, std::strings, or map lookups.
        auto bind_it{compute_state.staging_bind_cache.find(shape_key)};
        if (bind_it == compute_state.staging_bind_cache.end()) {
            bind_it = compute_state.staging_bind_cache.emplace(
                shape_key,
                BindStagingParams(compute_state, param_shapes, shape_key, hip_stream)).first;
        }
        auto& bind{bind_it->second};
        CopyInputsToStaging(compute_state, bind, kernel_context, hip_stream, dyn, seq);

        // Equivalent to !io.needs_padding, resolved once in ResolveComputeIO: target_batch
        // is always >= requested_batch (bucket rounds up) and seq.active implies
        // target_len > real_len, so "==" there and ">" in needs_padding coincide.
        const bool no_padding{!io.needs_padding};
        if (compute_state.hybrid_output_enable && no_padding && bind.hybrid.eligible &&
            compute_state.staging_inputs_coalesced) {
            auto& hyb{bind.hybrid};
            hyb.cur_output_ptrs.resize(hyb.outputs.size());
            // Back each ORT output with its pointer-stable staging_outputs buffer (armed
            // just before GetOutput) so captured output pointers never drift and the
            // copy-back is skipped.  The guard disarms even if GetOutput throws.
            struct OutputHintGuard {
                ~OutputHintGuard() { hip::DisarmOutputAlloc(); }
            };
            for (std::size_t i{0}; i < hyb.outputs.size(); ++i) {
                const auto& out{hyb.outputs[i]};
                if (const auto stage_it{compute_state.staging_outputs.find(out.name)};
                    stage_it != compute_state.staging_outputs.end() &&
                    stage_it->second.data != nullptr) {
                    hip::ArmOutputAlloc(stage_it->second.data, stage_it->second.size_bytes);
                }
                OutputHintGuard hint_guard;
                auto output_tensor{kernel_context.GetOutput(out.ort_index,
                    out.ort_shape.data(), out.ort_shape.size())};
                hyb.cur_output_ptrs[i] = output_tensor.GetTensorMutableRawData();
            }
            // cur_input_ptrs are the arena sub-views resolved once in BindStagingParams.
            const auto scratch{GetOrAllocScratchCached(compute_state, hyb, shape_key, hip_stream)};
            RunProgramOrHipGraphDirect(compute_state, hip_stream, kernel_context, program,
                hyb, shape_key, scratch, dyn,
                compute_state.hybrid_output_enable, compute_state.hybrid_recapture_count);
        } else {
        RunProgramOrHipGraph(compute_state, hip_stream, kernel_context, program,
                bind, shape_key, dyn);
            CopyStagingOutputsToOrt(bind, kernel_context, hip_stream, dyn, seq);
        }
        return STATUS_OK;
    }
    return std::nullopt;
}

// Mechanism (built-in EP's standard run): eager fallback with no hipGraph.  Build
// program_parameters against the ORT tensors, run the program, and materialize any
// extra outputs.  Terminal: the last path in the chain always runs and returns a
// Status.
Ort::Status RunEager(ComputeState& compute_state,
    const Ort::KernelContext& kernel_context, const ComputeIOInfo& io) {
    const auto& input_name_indices{compute_state.input_name_indices};
    auto& program{compute_state.program};
    const auto& param_shapes{*io.param_shapes};

    migraphx::program_parameters compute_params;
    auto output_shapes{program.get_output_shapes()};
    std::vector<size_t> output_indices;
    const auto hip_stream{io.hip_stream};
    std::vector<std::pair<std::string, migraphx::shape>> dynamic_scratch;
    if (param_shapes.size() > 0) {
        for (std::string name : param_shapes.names()) {
            if (input_name_indices.count(name) > 0) {
                const auto index{input_name_indices.at(name)};
                auto input_tensor{kernel_context.GetInput(index)};
                auto tensor_info{input_tensor.GetTensorTypeAndShapeInfo()};
                auto tensor_type{tensor_info.GetElementType()};

                migraphx_shape_datatype_t datatype;
                GetMIGraphXType(tensor_type, datatype);

                auto prog_shape{param_shapes[name.c_str()]};
                if (datatype != prog_shape.type()) {
                    throw std::runtime_error{"NodeComputeInfo::Compute(): tensor parameter type mismatch"};
                }
                // Symbolic-batch program: its input shapes are dynamic, so bind the request's
                // actual (unpadded) shape; select_module picks the matching submodule.
                if (prog_shape.dynamic()) {
                    const auto dims{tensor_info.GetShape()};
                    prog_shape = migraphx::shape{datatype, std::vector<std::size_t>{dims.begin(), dims.end()}};
                }
                void* input_data{GetGpuInputData(compute_state, kernel_context, name, index, prog_shape, hip_stream)};
                compute_params.add(name.c_str(), migraphx::argument{prog_shape, input_data});
            } else if (const auto oi{ComputeOutputIndex(name)}; oi != -1) {
                // #output_N indexes the MIGraphX program; GetOutput uses the name remap.
                const auto mgx_index{static_cast<size_t>(oi)};
                    auto output_shape{output_shapes[mgx_index]};
                    // The ORT output size is unknown until the run: bind max-size scratch and let
                    // CopyUnboundOutputsToOrt copy the actual result out afterwards.
                    if (output_shape.dynamic()) {
                        // Bound to a persistent buffer under compute_state.mutex below.
                        dynamic_scratch.emplace_back(name, param_shapes[name.c_str()]);
                        continue;
                    }
                    output_indices.emplace_back(mgx_index);

                    const auto lengths{output_shape.lengths()};
                    std::vector<int64_t> tensor_shape{lengths.begin(), lengths.end()};
                    auto output_tensor{kernel_context.GetOutput(
                        OrtIndexForMgxOutput(compute_state.mgx_output_to_ort, mgx_index),
                        tensor_shape.data(), tensor_shape.size())};
                    void* output_data{output_tensor.GetTensorMutableRawData()};
                    auto argument_shape{param_shapes[name.c_str()]};
                    compute_params.add(name.c_str(), migraphx::argument{argument_shape, output_data});
                } else {
                    return Ort::Status{MakeString("NodeComputeInfo::Compute(): unbound program parameter '",
                        name, "'").c_str(), ORT_EP_FAIL};
            }
        }
    }
    {
        std::lock_guard lock{compute_state.mutex};

        // Persistent per-output scratch for dynamic outputs instead of a per-call
        // hipMallocAsync/hipFreeAsync: on gfx1151 a stream-ordered allocation queued right
        // behind an SDMA input copy (inputs > 16 KB) stalled that copy ~1.4 ms.  Every user
        // of these buffers runs inside this lock and its copy-out is synchronous, so the
        // buffers are idle here and may be reused or grown.
        for (const auto& [name, scratch_shape] : dynamic_scratch) {
            auto& sb{compute_state.dynamic_output_scratch[name]};
            if (sb.data == nullptr || sb.size_bytes < scratch_shape.bytes()) {
                if (sb.data != nullptr) {
                    HIP_CALL_THROW(hipStreamSynchronize(hip_stream));
                    HIP_CALL_THROW(hipFree(sb.data));
                    sb.data = nullptr;
                }
                HIP_CALL_THROW(hipMalloc(&sb.data, scratch_shape.bytes()));
                sb.size_bytes = scratch_shape.bytes();
            }
            compute_params.add(name.c_str(), migraphx::argument{scratch_shape, sb.data});
        }

        auto prog_outputs{program.run_async(compute_params, hip_stream)};
        CopyUnboundOutputsToOrt(kernel_context, hip_stream, prog_outputs, output_indices,
            compute_state.mgx_output_to_ort);
    }
    return STATUS_OK;
}

// Finalize a mechanism's result: propagate any error unchanged, otherwise finalize
// the compute stream once (async no-op by default; drains only on the legacy gate /
// null stream).  A free function so no closure is constructed per Compute call.
Ort::Status FinalizeCompute(Ort::Status status, hipStream_t hip_stream) {
    RETURN_IF_ERROR(std::move(status));
    return FinishComputeStream(hip_stream);
}

// ── Single-run hot-path trace (ORT VERBOSE only) ─────────────────────────────
// Lets one low-concurrency inference be traced end to end so the plugin's per-call
// CPU cost and the mechanism/state it resolved are visible without a profiler --
// the built-in vs plugin low-concurrency gap is a fixed per-call overhead story, so
// the split between input resolution and the run mechanism is the signal we want.
// Fully inert unless the EP logger's severity is VERBOSE (session log severity level
// 0): construction only reads the logger's cached level and every timing call is
// gated on `enabled`, so the steady-state path is unaffected.
enum class MechKind { kDirectBind, kStaging, kEager };

struct HotPathTrace {
    using clock = std::chrono::steady_clock;
    bool enabled;
    clock::time_point last{};
    double resolve_us{};
    double mechanism_us{};
    double finalize_us{};
    double gpu_tail_us{};

    explicit HotPathTrace(const Ort::Logger& logger) noexcept
        : enabled{logger.GetLoggingSeverityLevel() <= ORT_LOGGING_LEVEL_VERBOSE} {
        if (enabled) {
            last = clock::now();
        }
    }

    // Microseconds since the previous mark; advances the mark.  Only called when enabled.
    double lap() noexcept {
        const auto now{clock::now()};
        const double us{std::chrono::duration<double, std::micro>(now - last).count()};
        last = now;
        return us;
    }
};

// Emit one line describing what this Compute call resolved and where its CPU time
// went.  Only ever reached on the traced (VERBOSE) path.
void EmitHotPathTrace(const Ort::Logger& logger, const ComputeState& cs,
    const ComputeIOInfo& io, const HotPathTrace& tr, MechKind mech) noexcept {
    const char* mechanism{"eager"};
    if (mech == MechKind::kDirectBind) {
        mechanism = "direct_bind";
    } else if (mech == MechKind::kStaging) {
        // Mirror TryStaging's output-path decision so the trace names the branch
        // actually taken (the cache lookup only runs on the traced path).
        mechanism = "staging_copy";
        if (cs.hybrid_output_enable && !io.needs_padding && cs.staging_inputs_coalesced) {
            const auto it{cs.staging_bind_cache.find(io.shape_key)};
            if (it != cs.staging_bind_cache.end() && it->second.hybrid.eligible) {
                mechanism = "staging_hybrid";
            }
        }
    }

    const char* residency{"unknown"};
    switch (cs.coalesce_residency) {
        case ComputeState::CoalesceResidency::kAllHost:   residency = "host";    break;
        case ComputeState::CoalesceResidency::kHasDevice: residency = "device";  break;
        case ComputeState::CoalesceResidency::kUnknown:   residency = "unknown"; break;
    }

    // Session-wide traced-call counter so warm-up/cold calls can be told from the
    // steady state in the log; only advanced on the traced path.
    static std::atomic<std::uint64_t> call_counter{0};
    const auto call_index{call_counter.fetch_add(1, std::memory_order_relaxed)};

    const double cpu_total_us{tr.resolve_us + tr.mechanism_us + tr.finalize_us};
    ORT_CXX_LOGF_NOEXCEPT(logger, ORT_LOGGING_LEVEL_VERBOSE,
        "[mgx-hotpath] call=%llu mech=%s inputs=%zu batch=%zu->%zu fast_path=%d coalesced=%d "
        "residency=%s seq=%d pad=%d hipgraph{en=%d direct=%d hybrid=%d} recap{direct=%d hybrid=%d} "
        "coresident{n=%zu hits=%llu evict=%llu stage_rebuild=%llu} "
        "| resolve_io=%.1f mechanism=%.1f finalize=%.1f cpu_total=%.1f gpu_tail=%.1f (us)",
        static_cast<unsigned long long>(call_index),
        mechanism,
        cs.input_name_indices.size(),
        io.dyn.requested_batch, io.dyn.target_batch,
        io.shapes_known_unchanged ? 1 : 0,
        cs.inputs_coalesced_this_call ? 1 : 0,
        residency,
        io.seq.active ? 1 : 0,
        io.needs_padding ? 1 : 0,
        cs.hip_graph_enable ? 1 : 0,
        cs.use_direct_hip_graph ? 1 : 0,
        cs.hybrid_output_enable ? 1 : 0,
        cs.direct_recapture_count, cs.hybrid_recapture_count,
        cs.cached_programs.size(),
        static_cast<unsigned long long>(cs.coresident_hits),
        static_cast<unsigned long long>(cs.coresident_evictions),
        static_cast<unsigned long long>(cs.staging_rebuilds),
        tr.resolve_us, tr.mechanism_us, tr.finalize_us, cpu_total_us, tr.gpu_tail_us);
}

}  // namespace

// Orchestrator: resolve the shape / program once, then walk the mechanism chain.
// Each Try* returns nullopt to fall through to the next mechanism; the first to
// return a value (OK or error) is this call's terminal result.  The function-try
// -block converts any exception thrown by a stage into a Status.
Ort::Status NodeComputeInfo::Compute(ComputeState& compute_state,
    const Ort::KernelContext& kernel_context) noexcept
try {
    // Pin this (possibly pool-owned) thread to the EP's GPU for the whole call:
    // (re)compilation loads code objects and every run branch launches kernels,
    // all of which must target compute_state.device_id.  Set once here (only if
    // the thread isn't already on it) rather than before each branch.
    const HipDeviceGuard dev_guard{compute_state.device_id};

    // Single-run trace (ORT VERBOSE only): time the resolve / mechanism / finalize
    // phases of this call and log the resolved mechanism + state.  Inert otherwise.
    HotPathTrace trace{ep_.GetLogger()};

    ComputeIOInfo io;
    io.hip_stream = static_cast<hipStream_t>(kernel_context.GetGPUComputeStream());
    RETURN_IF_ERROR(ResolveComputeIO(compute_state, kernel_context, io));
    if (trace.enabled) {
        trace.resolve_us = trace.lap();
    }

    // Walk the mechanism chain (direct-bind -> staging -> eager); each issues
    // stream-ordered work and returns a Status.  Capture which path ran and its
    // status, then finalize the stream once via FinalizeCompute (async no-op by
    // default; drains only on the legacy gate or a null stream).  An error status
    // short-circuits the sync in FinalizeCompute, matching the per-path behavior.
    MechKind mech{MechKind::kEager};
    Ort::Status status{};
    // A symbolic-batch program at one of its buckets: with hipGraph or coalesce_io it runs on
    // the staging path at the bucket's batch (padded input, per-bucket graph, sliced output).
    // Direct-bind cannot be used, since its outputs need max-batch buffers.
    const bool symbolic_staging{compute_state.program_has_dynamic_outputs &&
        (compute_state.hip_graph_enable || compute_state.coalesce_io) &&
        SymbolicBatchFor(compute_state, io.shape_key) > 0};
    if (symbolic_staging) {
        if (auto s{TryStaging(compute_state, kernel_context, io)}) {
            mech = MechKind::kStaging;
            status = std::move(*s);
        } else {
            status = RunEager(compute_state, kernel_context, io);
        }
    } else if (compute_state.program_has_dynamic_outputs) {
        // hipGraph capture and staging bind fixed-size outputs, so dynamic ones run eagerly.
        // A symbolic-batch program (dynamic inputs) runs the request unpadded, so bucket
        // padding does not apply to it.
        bool dynamic_inputs{false};
        for (const auto& pname : io.param_shapes->names()) {
            if (compute_state.input_name_indices.count(pname) > 0 && (*io.param_shapes)[pname].dynamic()) {
                dynamic_inputs = true;
                break;
            }
        }
        RETURN_IF(io.needs_padding && !dynamic_inputs,
            "MIGraphX programs with dynamic outputs do not support batch or sequence padding");
        status = RunEager(compute_state, kernel_context, io);
    } else if (auto s{TryDirectBind(compute_state, kernel_context, io)}) {
        mech = MechKind::kDirectBind;
        status = std::move(*s);
    } else if (auto s{TryStaging(compute_state, kernel_context, io)}) {
        mech = MechKind::kStaging;
        status = std::move(*s);
    } else {
        status = RunEager(compute_state, kernel_context, io);
    }
    if (trace.enabled) {
        trace.mechanism_us = trace.lap();
    }

    status = FinalizeCompute(std::move(status), io.hip_stream);

    // A clamped staging copy truncates an input and produces wrong results with no
    // error anywhere, so surface it once per session at ERROR rather than leaving it
    // to a VERBOSE trace nobody enables.
    if (compute_state.clamp_truncations > 0 && !compute_state.clamp_truncation_logged) {
        compute_state.clamp_truncation_logged = true;
        ORT_CXX_LOGF_NOEXCEPT(ep_.GetLogger(), ORT_LOGGING_LEVEL_ERROR,
            "[mgx-staging] input copy TRUNCATED to staging capacity (%llu occurrence(s)) -- "
            "results are wrong. resident programs=%zu staging rebuilds=%llu",
            static_cast<unsigned long long>(compute_state.clamp_truncations),
            compute_state.cached_programs.size(),
            static_cast<unsigned long long>(compute_state.staging_rebuilds));
    }
    if (trace.enabled) {
        trace.finalize_us = trace.lap();
        // Trace-only: the production path finalizes the stream asynchronously, so drain
        // it here purely to size this call's outstanding GPU work.  Never runs off the
        // VERBOSE path, so it cannot perturb steady-state latency.
        if (status.IsOK() && io.hip_stream != nullptr &&
            hipStreamSynchronize(io.hip_stream) != hipSuccess) {
            (void)hipGetLastError();
        }
        trace.gpu_tail_us = trace.lap();
        EmitHotPathTrace(ep_.GetLogger(), compute_state, io, trace, mech);
    }
    return status;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

Ort::Status EpContextNodeComputeInfo::CreateState(OrtNodeComputeContext* compute_context, void*& compute_state) noexcept
try {
    const auto fused_node_name{ep_.ep_api.NodeComputeContext_NodeName(compute_context)};
    auto& cs{ep_.EpContext_GetComputeState(fused_node_name)};
    compute_state = &cs;
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

Ort::Status EpContextNodeComputeInfo::Compute(EpContextComputeState& compute_state, const Ort::KernelContext& kernel_context) noexcept
try {
    const auto& input_name_indices{compute_state.input_name_indices};
    auto& program{compute_state.program};

    // Pin this (possibly pool-owned) thread to the EP's GPU before the kernel
    // launch below (see HipDeviceGuard); set once instead of before run_async.
    const HipDeviceGuard dev_guard{compute_state.device_id};

    auto param_shapes{program.get_parameter_shapes()};
    auto output_shapes{program.get_output_shapes()};

    migraphx::program_parameters compute_params;
    std::vector<size_t> output_indices;
    auto hip_stream{static_cast<hipStream_t>(kernel_context.GetGPUComputeStream())};
    DynamicOutputScratch output_scratch{hip_stream};

    if (param_shapes.size() > 0) {
        for (std::string name : param_shapes.names()) {
            if (input_name_indices.count(name) > 0) {
                const auto index{input_name_indices.at(name)};
                auto input_tensor{kernel_context.GetInput(index)};
                auto tensor_info{input_tensor.GetTensorTypeAndShapeInfo()};
                auto tensor_type{tensor_info.GetElementType()};

                migraphx_shape_datatype_t datatype;
                GetMIGraphXType(tensor_type, datatype);

                if (auto prog_shape{param_shapes[name.c_str()]}; datatype != prog_shape.type()) {
                    throw std::runtime_error{"EpContextNodeComputeInfo::Compute(): tensor parameter type mismatch"};
                }
                compute_params.add(name.c_str(), migraphx::argument{param_shapes[name.c_str()],
                    const_cast<void*>(input_tensor.GetTensorRawData())});
            } else {
                constexpr std::string_view name_prefix{"#output_"};
                if (const auto pos{name.find(name_prefix)}; pos != std::string_view::npos) {
                    const auto sub{name.substr(pos + name_prefix.length())};
                    auto output_index{ToInteger<size_t>(Trim(sub, std::isdigit))};
                    auto output_shape{output_shapes[output_index]};
                    // Same as RunEager: max-size scratch now, actual result copied out after the run.
                    if (output_shape.dynamic()) {
                        const auto scratch_shape{param_shapes[name.c_str()]};
                        compute_params.add(name.c_str(), migraphx::argument{scratch_shape,
                            output_scratch.Allocate(scratch_shape.bytes())});
                        continue;
                    }
                    output_indices.emplace_back(output_index);

                    const auto lengths{output_shape.lengths()};
                    std::vector<int64_t> tensor_shape{lengths.begin(), lengths.end()};
                    auto output_tensor{kernel_context.GetOutput(
                        OrtIndexForMgxOutput(compute_state.mgx_output_to_ort, output_index),
                        tensor_shape.data(), tensor_shape.size())};
                    void* output_data{output_tensor.GetTensorMutableRawData()};
                    auto argument_shape{param_shapes[name.c_str()]};
                    compute_params.add(name.c_str(), migraphx::argument{argument_shape, output_data});
                } else {
                    return Ort::Status{MakeString("EpContextNodeComputeInfo::Compute(): unbound program parameter '",
                        name, "'").c_str(), ORT_EP_FAIL};
                }
            }
        }
    }
    {
        std::lock_guard lock{compute_state.mutex};

        auto prog_outputs{program.run_async(compute_params, hip_stream)};
        CopyUnboundOutputsToOrt(kernel_context, hip_stream, prog_outputs, output_indices,
            compute_state.mgx_output_to_ort);
        // Async by default: the stream-ordered D2H fetch plus the per-Run
        // OnSessionRunEnd sync order the read. Legacy full-drain is gated (see
        // FinishComputeStream / env_var::kLegacyComputeSync).
        RETURN_IF_ERROR(FinishComputeStream(hip_stream));
    }
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

}  // namespace mgx_ep

// Telemetry collector exported for the amdgpu wrapper. The wrapper resolves this
// by symbol (see telemetry::kGetBackendDataSymbol) and calls it with a live
// backend EP to pull MIGraphX-specific telemetry.
extern "C" bool GetBackendTelemetry(const OrtEp* ep, telemetry::BackendData* out) noexcept {
    if (ep == nullptr || out == nullptr) {
        return false;
    }
    static_cast<const mgx_ep::ExecutionProvider*>(ep)->CollectTelemetry(*out);
    return true;
}
