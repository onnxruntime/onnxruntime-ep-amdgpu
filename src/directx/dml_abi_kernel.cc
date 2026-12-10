// Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License

// dml_execution_provider.h must come before dml_abi_kernel.h so that
// IWinmlExecutionProvider is fully defined when dml_abi_kernel.h's
// AbiSafeKernelContext class (which has Microsoft::WRL::ComPtr<IWinmlExecutionProvider>)
// is parsed by the compiler.

#include <filesystem>
#include <algorithm>
#include <cstring>
#include "common/plugin_ep_utils.h"

#include "dml_execution_provider.h"
#include "dml_abi_kernel.h"
#include "fusion_utils.h"  // DML_EP_RELEASE_IGNORED_STATUS
#include "dml_plugin_MLOperatorAuthorImpl.h"
#include "dml_perf_timer.h"
#include "ort_node_adapter.h"  // plan-time attribute source for AbiSafeShapeInferenceContext

namespace dml_ep {

// Forward declarations for file-local helpers defined later in this file.
static TensorContent SnapshotConstantInput(IMLOperatorTensor* tensor);
static bool ConstantInputChanged(const TensorContent& last, IMLOperatorTensor* current_tensor);

// Read every input tensor's concrete runtime shape from the kernel context into
// an EdgeShapes. A negative (symbolic/dynamic) dim is clamped to 0 so callers can
// detect it; inputs that are null or lack shape info are left as empty shapes.
static EdgeShapes ReadInputShapesIntoEdgeShapes(const OrtApi* ort_api, OrtKernelContext* context) {
    size_t input_count = 0;
    ort_api->KernelContext_GetInputCount(context, &input_count);

    EdgeShapes shapes(input_count);
    for (size_t i = 0; i < input_count; ++i) {
        const OrtValue* input_value = nullptr;
        ort_api->KernelContext_GetInput(context, i, &input_value);
        if (!input_value) continue;
        OrtTensorTypeAndShapeInfo* shape_info = nullptr;
        ort_api->GetTensorTypeAndShape(input_value, &shape_info);
        if (!shape_info) continue;
        size_t dim_count = 0;
        ort_api->GetDimensionsCount(shape_info, &dim_count);
        std::vector<int64_t> dims(dim_count);
        ort_api->GetDimensions(shape_info, dims.data(), dim_count);
        ort_api->ReleaseTensorTypeAndShapeInfo(shape_info);
        auto& shape = shapes.GetMutableShape(i);
        shape.resize(dim_count);
        for (size_t d = 0; d < dim_count; ++d) {
            shape[d] = dims[d] >= 0 ? static_cast<uint32_t>(dims[d]) : 0u;
        }
    }
    return shapes;
}

// Hot-path variant of the above: refreshes `scratch` in place for the per-Compute shape-change
// guard, allocating nothing and reading only inputs that can actually change.
//   - `scratch` must already be seeded with the full per-input baseline (all slots, including
//     constant inputs). Constant slots (is_constant[i]==true) are left untouched — a graph
//     initializer's shape is frozen for the session, so its baseline is always current.
//   - Only non-constant slots are re-read from the kernel context, overwritten in place.
// After this returns, `scratch` holds the complete current shape set (fresh variable slots +
// frozen constant slots), so it is both a correct comparison target against the baseline and a
// complete shape source for the temp-kernel creation path on an actual change.
static void RefreshVariableInputShapes(const OrtApi* ort_api,
                                       OrtKernelContext* context,
                                       const std::vector<bool>& input_is_constant,
                                       EdgeShapes& scratch) {
    const size_t input_count = scratch.EdgeCount();
    for (size_t i = 0; i < input_count; ++i) {
        if (i < input_is_constant.size() && input_is_constant[i]) continue;  // frozen: skip read
        const OrtValue* input_value = nullptr;
        ort_api->KernelContext_GetInput(context, i, &input_value);
        auto& shape = scratch.GetMutableShape(i);
        if (!input_value) { shape.clear(); continue; }
        OrtTensorTypeAndShapeInfo* shape_info = nullptr;
        ort_api->GetTensorTypeAndShape(input_value, &shape_info);
        if (!shape_info) { shape.clear(); continue; }
        size_t dim_count = 0;
        ort_api->GetDimensionsCount(shape_info, &dim_count);
        // Read dims into a stack buffer (tensor ranks are tiny) to stay allocation-free, then
        // copy into the reused slot (resize is a no-op when the rank is unchanged, the common
        // case). A heap fallback covers the pathological high-rank case without UB.
        constexpr size_t kStackDims = 8;
        int64_t stack_dims[kStackDims];
        std::vector<int64_t> heap_dims;
        int64_t* dims = stack_dims;
        if (dim_count > kStackDims) { heap_dims.resize(dim_count); dims = heap_dims.data(); }
        ort_api->GetDimensions(shape_info, dims, dim_count);
        ort_api->ReleaseTensorTypeAndShapeInfo(shape_info);
        shape.resize(dim_count);
        for (size_t d = 0; d < dim_count; ++d) {
            shape[d] = dims[d] >= 0 ? static_cast<uint32_t>(dims[d]) : 0u;
        }
    }
}

// ============================================================================
// Profiling - compiled in only when /DDML_PERF_PROFILE is defined.
// ============================================================================

#ifdef DML_PERF_PROFILE

static inline uint64_t NowNs() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

static std::mutex& GetPerfMutex() noexcept {
    static std::mutex s_mutex;
    return s_mutex;
}

// Opens (or returns the already-open) log file at <exe_dir>/dml_perf.log.
// Called under the perf mutex; not thread-safe on its own.
static FILE* GetOrOpenPerfLogFile() noexcept {
    static FILE* s_file = nullptr;
    static bool s_tried = false;
    if (s_tried) return s_file;
    s_tried = true;

    std::wstring exe_path;
    DWORD capacity = MAX_PATH;
    while (true) {
        exe_path.resize(capacity);
        DWORD written = GetModuleFileNameW(nullptr, exe_path.data(), capacity);
        if (written == 0) return s_file;
        if (written < capacity) { exe_path.resize(written); break; }
        capacity *= 2;
    }
    std::filesystem::path log_path = std::filesystem::path(exe_path).parent_path() / L"dml_perf.log";

    s_file = _wfopen(log_path.c_str(), L"a");
    if (s_file != nullptr) {
        fmt::println(s_file, "=== DML_PERF session start ===");
        std::fflush(s_file);
    }
    return s_file;
}

void DmlPerfWriteLogImpl(std::string_view msg) noexcept {
    std::lock_guard<std::mutex> lock(GetPerfMutex());
    FILE* f = GetOrOpenPerfLogFile();
    if (f == nullptr) return;
    fmt::println(f, "{}", msg);
    std::fflush(f);
}


void PrintKernelPerfCounters(const DmlAbiKernel& kernel) noexcept {
    if (kernel.perf == nullptr)
    {
        return;
    }
    const auto& p = *kernel.perf;
    uint64_t calls = p.compute_calls.load(std::memory_order_relaxed);
    if (calls == 0) return;
    std::lock_guard<std::mutex> lock(GetPerfMutex());
    FILE* f = GetOrOpenPerfLogFile();
    if (f == nullptr) return;
    fmt::println(f,
        "[DML_PERF] op={:<30} calls={} "
        "ctx_ctor={:6} us  pre_trans={:6} us  kern={:6} us  post_trans={:6} us  "
        "shape_chk={:6} us  lazy_inits={}  shape_changes={}",
        kernel.operator_name,
        calls,
        p.ns_context_construction.load(std::memory_order_relaxed) / 1000 / std::max(calls, 1ull),
        p.ns_transition_pre.load(std::memory_order_relaxed)       / 1000 / std::max(calls, 1ull),
        p.ns_kernel_compute.load(std::memory_order_relaxed)       / 1000 / std::max(calls, 1ull),
        p.ns_transition_post.load(std::memory_order_relaxed)      / 1000 / std::max(calls, 1ull),
        p.ns_shape_change_check.load(std::memory_order_relaxed)   / 1000 / std::max(calls, 1ull),
        p.lazy_inits.load(std::memory_order_relaxed),
        p.shape_changes_detected.load(std::memory_order_relaxed));
    std::fflush(f);
}

// Local helper macros - used only inside DmlAbiKernel_Compute.
// DMLPERF_CTX  : declare the perf pointer for this call.
// DMLPERF_INC  : increment a counter by 1.
// DMLPERF_T0   : record start time into <name>_t0.
// DMLPERF_ADD  : accumulate elapsed ns since <name>_t0 into a counter.
#define DMLPERF_CTX(k)          DmlAbiKernelPerfCounters* _perf = (k)->perf.get()
#define DMLPERF_INC(f)          do { if (_perf != nullptr) _perf->f.fetch_add(1, std::memory_order_relaxed); } while(0)
#define DMLPERF_T0(name)        const uint64_t name##_t0 = (_perf != nullptr) ? NowNs() : 0
#define DMLPERF_ADD(field,name) do { if (_perf != nullptr) _perf->field.fetch_add(NowNs() - name##_t0, std::memory_order_relaxed); } while(0)

#else  // DML_PERF_PROFILE not defined - all macros are no-ops

#define DMLPERF_CTX(k)
#define DMLPERF_INC(f)
#define DMLPERF_T0(name)
#define DMLPERF_ADD(field,name)

#endif // DML_PERF_PROFILE

static MLOperatorTensorDataType ConvertToMLOperatorTensorDataType(ONNXTensorElementDataType onnx_type);

// Pre-fetches a single tensor attribute by name from kernel_info, copying its data into
// a PreFetchedTensorAttr with owned plain bytes. This is the ONE place where the unsafe
// Fetches a single named tensor attribute via the ORT C API (KernelInfoGetAttribute_tensor).
// Returns nullopt if the attribute doesn't exist or isn't a tensor.
// Fully ABI-safe: no protobuf access, no reinterpret_cast of OrtKernelInfo.
static std::optional<PreFetchedTensorAttr>
TryFetchTensorAttribute(const OrtKernelInfo* kernel_info, const OrtApi* ort_api, const char* name) {
    OrtAllocator* allocator = nullptr;
    ort_api->GetAllocatorWithDefaultOptions(&allocator);

    OrtValue* tensor_value = nullptr;
    OrtStatus* status = ort_api->KernelInfoGetAttribute_tensor(kernel_info, name, allocator, &tensor_value);
    if (status != nullptr) {
        ort_api->ReleaseStatus(status);
        return std::nullopt;  // attribute absent or not a tensor type
    }
    if (!tensor_value) return std::nullopt;

    PreFetchedTensorAttr result;
    OrtTensorTypeAndShapeInfo* type_shape_info = nullptr;
    ort_api->GetTensorTypeAndShape(tensor_value, &type_shape_info);

    ONNXTensorElementDataType elem_type{};
    ort_api->GetTensorElementType(type_shape_info, &elem_type);
    result.data_type = ConvertToMLOperatorTensorDataType(elem_type);

    size_t dim_count = 0;
    ort_api->GetDimensionsCount(type_shape_info, &dim_count);
    std::vector<int64_t> dims(dim_count);
    ort_api->GetDimensions(type_shape_info, dims.data(), dim_count);
    for (int64_t d : dims) result.shape.push_back(static_cast<uint32_t>(d));

    size_t elem_count = 0;
    DML_EP_RELEASE_IGNORED_STATUS(*ort_api, ort_api->GetTensorShapeElementCount(type_shape_info, &elem_count));
    ort_api->ReleaseTensorTypeAndShapeInfo(type_shape_info);

    const void* raw_data = nullptr;
    ort_api->GetTensorData(tensor_value, &raw_data);
    size_t elem_size = 0;
    switch (elem_type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:   elem_size = 4; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:  elem_size = 8; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:    elem_size = 1; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: elem_size = 2; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:  elem_size = 4; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:  elem_size = 8; break;
        default: elem_size = 4; break;
    }
    size_t total_bytes = elem_count * elem_size;
    if (raw_data && total_bytes > 0) {
        result.raw_bytes.assign(
            reinterpret_cast<const std::byte*>(raw_data),
            reinterpret_cast<const std::byte*>(raw_data) + total_bytes);
    }

    ort_api->ReleaseValue(tensor_value);
    return result;
}

// Pre-fetches tensor-typed attributes from kernel_info into an ABI-safe cache map.
// Only probes attributes listed in tensor_attribute_names — fully ABI-safe (ORT C API only).
// AttributeValue cannot hold tensor types (GetDefaultAttributes rejects them), so tensor
// attribute names cannot be derived from defaultAttributes and must be provided explicitly.
// In this codebase, only ConstantOfShape has a tensor-typed ONNX attribute ("value").
std::unordered_map<std::string, PreFetchedTensorAttr>
FetchAllTensorAttributes(
    const OrtKernelInfo* kernel_info,
    const OrtApi* ort_api,
    const std::vector<std::string>& tensor_attribute_names) {
    std::unordered_map<std::string, PreFetchedTensorAttr> cache;
    if (!kernel_info || !ort_api) return cache;

    for (const auto& attr_name : tensor_attribute_names) {
        auto fetched = TryFetchTensorAttribute(kernel_info, ort_api, attr_name.c_str());
        if (fetched) {
            cache.emplace(attr_name, std::move(*fetched));
        }
    }
    return cache;
}

// Helper function to convert ONNX tensor element type to ML operator tensor data type
static MLOperatorTensorDataType ConvertToMLOperatorTensorDataType(ONNXTensorElementDataType onnx_type) {
    switch (onnx_type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:       return MLOperatorTensorDataType::Float;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:       return MLOperatorTensorDataType::UInt8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:        return MLOperatorTensorDataType::Int8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:      return MLOperatorTensorDataType::UInt16;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:       return MLOperatorTensorDataType::Int16;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:       return MLOperatorTensorDataType::Int32;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:       return MLOperatorTensorDataType::Int64;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:      return MLOperatorTensorDataType::String;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:        return MLOperatorTensorDataType::Bool;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:     return MLOperatorTensorDataType::Float16;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:      return MLOperatorTensorDataType::Double;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:      return MLOperatorTensorDataType::UInt32;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:      return MLOperatorTensorDataType::UInt64;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64:   return MLOperatorTensorDataType::Complex64;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128:  return MLOperatorTensorDataType::Complex128;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:    return MLOperatorTensorDataType::TensorProto_DataType_BFLOAT16;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN: return MLOperatorTensorDataType::TensorProto_DataType_FLOAT8E4M3FN;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ: return MLOperatorTensorDataType::TensorProto_DataType_FLOAT8E4M3FNUZ;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2: return MLOperatorTensorDataType::TensorProto_DataType_FLOAT8E5M2;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ: return MLOperatorTensorDataType::TensorProto_DataType_FLOAT8E5M2FNUZ;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4:       return MLOperatorTensorDataType::UInt4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4:        return MLOperatorTensorDataType::Int4;
        default:                                        return MLOperatorTensorDataType::Undefined;
    }
}

// ============================================================================
// AbiSafeTensor - IMLOperatorTensor
// ============================================================================

AbiSafeTensor::AbiSafeTensor(
    const OrtValue* ort_value,
    const OrtApi* ort_api,
    const PluginDmlExecutionProviderImpl* execution_provider,
    bool is_internal_operator)
    : ort_value_(ort_value)
    , ort_api_(ort_api)
    , execution_provider_(execution_provider)
    , is_internal_operator_(is_internal_operator)
{
    if (!ort_value_ || !ort_api_) return;

    // Eagerly resolve shape + dtype (3 C API calls, done once instead of per-accessor).
    OrtTensorTypeAndShapeInfo* type_shape_info = nullptr;
    OrtStatus* status = ort_api_->GetTensorTypeAndShape(ort_value_, &type_shape_info);
    if (status) { ort_api_->ReleaseStatus(status); return; }

    ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    ort_api_->GetTensorElementType(type_shape_info, &elem_type);
    switch (elem_type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: cached_dtype_ = MLOperatorTensorDataType::Float; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: cached_dtype_ = MLOperatorTensorDataType::UInt8; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: cached_dtype_ = MLOperatorTensorDataType::Int8; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: cached_dtype_ = MLOperatorTensorDataType::UInt16; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: cached_dtype_ = MLOperatorTensorDataType::Int16; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: cached_dtype_ = MLOperatorTensorDataType::Int32; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: cached_dtype_ = MLOperatorTensorDataType::Int64; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: cached_dtype_ = MLOperatorTensorDataType::String; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: cached_dtype_ = MLOperatorTensorDataType::Bool; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: cached_dtype_ = MLOperatorTensorDataType::Float16; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: cached_dtype_ = MLOperatorTensorDataType::Double; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: cached_dtype_ = MLOperatorTensorDataType::UInt32; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: cached_dtype_ = MLOperatorTensorDataType::UInt64; break;
        default: break;
    }

    size_t dim_count = 0;
    ort_api_->GetDimensionsCount(type_shape_info, &dim_count);
    if (dim_count > 0) {
        std::vector<int64_t> dims(dim_count);
        ort_api_->GetDimensions(type_shape_info, dims.data(), dim_count);
        cached_shape_.resize(dim_count);
        for (size_t i = 0; i < dim_count; ++i) {
            cached_shape_[i] = dims[i] >= 0 ? static_cast<uint32_t>(dims[i]) : 0u;
        }
    }
    ort_api_->ReleaseTensorTypeAndShapeInfo(type_shape_info);

    // Eagerly resolve CPU vs GPU and cache data pointer / ABI data interface.
    const OrtMemoryInfo* mem_info = nullptr;
    status = ort_api_->GetTensorMemoryInfo(ort_value_, &mem_info);
    if (status) { ort_api_->ReleaseStatus(status); return; }

    const char* name = nullptr;
    ort_api_->MemoryInfoGetName(mem_info, &name);
    if (name && strcmp(name, "Cpu") == 0) { cached_is_cpu_ = true; }
    else {
        OrtMemType mem_type = OrtMemTypeDefault;
        ort_api_->MemoryInfoGetMemType(mem_info, &mem_type);
        cached_is_cpu_ = (mem_type == OrtMemTypeCPUInput || mem_type == OrtMemTypeCPUOutput);
        // A HOST_ACCESSIBLE (CUSTOM/L0 "pinned") tensor is GPU-resident from DML's perspective — it is
        // backed by a real ID3D12Resource and DML operators (e.g. Reshape) consume it as a GPU data
        // interface. Its OrtMemoryInfo name ("pinned") isn't "Cpu" and its OrtMemType isn't CPUInput/
        // Output, so it would fall through as cached_is_cpu_=false already — EXCEPT when ort_memtype
        // resolves oddly (seen: ort_memtype=-1); force GPU classification by the device-memory-type so
        // GetDataInterface() succeeds instead of throwing (MLOperatorAuthorHelper.h:537 -> E_INVALIDARG).
        if (ort_api_->MemoryInfoGetDeviceMemType(mem_info) == OrtDeviceMemoryType_HOST_ACCESSIBLE) {
            cached_is_cpu_ = false;
        }
    }

    // Cache data pointer (needed for both CPU GetData and GPU ABI interface resolution).
    status = ort_api_->GetTensorMutableData(const_cast<OrtValue*>(ort_value_), &cached_data_);
    if (status) { ort_api_->ReleaseStatus(status); cached_data_ = nullptr; return; }

    // CPU-backed HOST_ACCESSIBLE tensors have no DML allocation behind them; treat them as CPU data.
    if (!cached_is_cpu_ && execution_provider_ &&
        execution_provider_->IsCpuBackedHostAccessible(ort_api_->MemoryInfoGetDeviceMemType(mem_info), cached_data_)) {
        cached_is_cpu_ = true;
    }

    // For GPU tensors, eagerly resolve the ABI data interface (ID3D12Resource*).
    // Mirrors ORT's TensorWrapper constructor which calls TranslateAllocationDataToAbi once.
    if (!cached_is_cpu_ && cached_data_ && execution_provider_) {
        IUnknown* allocation = execution_provider_->GetAllocationFromDataPointer(cached_data_);
        if (allocation) {
            IUnknown* abi_interface = nullptr;
            execution_provider_->GetABIDataInterface(is_internal_operator_, allocation, &abi_interface);
            allocation->Release();
            if (abi_interface) {
                cached_abi_data_interface_.Attach(abi_interface);
            }
        }
    }
}

uint32_t AbiSafeTensor::GetDimensionCount() const noexcept {
    return static_cast<uint32_t>(cached_shape_.size());
}

HRESULT AbiSafeTensor::GetShape(uint32_t dimensionCount, uint32_t* dimensions) const noexcept {
    if (!dimensions && dimensionCount > 0) return E_POINTER;
    if (dimensionCount != static_cast<uint32_t>(cached_shape_.size())) return E_INVALIDARG;
    for (uint32_t i = 0; i < dimensionCount; ++i) {
        dimensions[i] = cached_shape_[i];
    }
    return S_OK;
}

MLOperatorTensorDataType AbiSafeTensor::GetTensorDataType() const noexcept {
    return cached_dtype_;
}

bool AbiSafeTensor::IsCpuData() const noexcept {
    return cached_is_cpu_;
}

bool AbiSafeTensor::IsDataInterface() const noexcept {
    return !cached_is_cpu_;
}

void* AbiSafeTensor::GetData() noexcept {
    if (cached_is_cpu_) return cached_data_;
    return nullptr;
}

void AbiSafeTensor::GetDataInterface(IUnknown** dataInterface) noexcept {
    if (!dataInterface) return;
    *dataInterface = nullptr;
    if (cached_is_cpu_) return;
    cached_abi_data_interface_.CopyTo(dataInterface);
}

// ============================================================================
// AbiSafeD3D12Tensor - GPU-resident constant wrapper (no OrtValue, no re-upload)
// ============================================================================

AbiSafeD3D12Tensor::AbiSafeD3D12Tensor(
    ID3D12Resource* resource,
    std::vector<uint32_t> shape,
    MLOperatorTensorDataType dtype)
    : resource_(resource)
    , shape_(std::move(shape))
    , dtype_(dtype)
{
}

uint32_t AbiSafeD3D12Tensor::GetDimensionCount() const noexcept {
    return static_cast<uint32_t>(shape_.size());
}

HRESULT AbiSafeD3D12Tensor::GetShape(uint32_t dimensionCount, uint32_t* dimensions) const noexcept {
    if (!dimensions && dimensionCount > 0) return E_POINTER;
    const uint32_t copy_count = std::min(dimensionCount, static_cast<uint32_t>(shape_.size()));
    for (uint32_t i = 0; i < copy_count; ++i) {
        dimensions[i] = shape_[i];
    }
    return S_OK;
}

MLOperatorTensorDataType AbiSafeD3D12Tensor::GetTensorDataType() const noexcept {
    return dtype_;
}

void AbiSafeD3D12Tensor::GetDataInterface(IUnknown** dataInterface) noexcept {
    if (!dataInterface) return;
    *dataInterface = resource_.Get();
    if (*dataInterface) (*dataInterface)->AddRef();
}

// ============================================================================
// AbiSafeKernelContext - IMLOperatorKernelContext
// ============================================================================

AbiSafeKernelContext::AbiSafeKernelContext(
    OrtKernelContext* kernel_context,
    const OrtApi* ort_api,
    const PluginDmlExecutionProviderImpl* execution_provider,
    bool is_internal_operator,
    std::string_view ep_name,
    const std::vector<std::optional<std::vector<uint32_t>>>* inferred_output_shapes,
    IMLOperatorShapeInferrer* shape_inferrer,
    const std::vector<uint32_t>* required_constant_cpu_inputs,
    const AttributeMap* default_attributes,
    const OrtKernelInfo* kernel_info,
    const std::vector<ConstantGpuResource>* constant_gpu_resources)
    : kernel_context_(kernel_context)
    , ort_api_(ort_api)
    , execution_provider_(execution_provider)
    , is_internal_operator_(is_internal_operator)
    , ep_name_(ep_name)
    , inferred_output_shapes_(inferred_output_shapes)
    , shape_inferrer_(shape_inferrer)
    , required_constant_cpu_inputs_(required_constant_cpu_inputs)
    , default_attributes_(default_attributes)
    , kernel_info_(kernel_info)
    , constant_gpu_resources_(constant_gpu_resources)
{
    // Pre-size indexed tensor caches (mirrors ORT's OpKernelContextWrapper constructor).
    if (kernel_context_ && ort_api_) {
        ort_api_->KernelContext_GetInputCount(kernel_context_, &input_count_);
        ort_api_->KernelContext_GetOutputCount(kernel_context_, &output_count_);
        input_tensor_cache_.resize(input_count_);
        output_tensor_cache_.resize(output_count_);
    }

    // Get the ABI execution interface for GetExecutionInterface.
    if (execution_provider_) {
        const_cast<PluginDmlExecutionProviderImpl*>(execution_provider_)->QueryInterface(
            IID_PPV_ARGS(&winml_provider_));

        if (winml_provider_) {
            winml_provider_->GetABIExecutionInterfaceAndInvalidateState(
                is_internal_operator_,
                &abi_execution_object_);
        }
    }
}

HRESULT AbiSafeKernelContext::GetInputTensor(uint32_t inputIndex, IMLOperatorTensor** tensor) const noexcept {
    if (!tensor) return E_POINTER;
    *tensor = nullptr;

    if (!kernel_context_ || !ort_api_) return E_FAIL;

    // Indexed cache: return cached tensor if already created for this input index.
    // Mirrors ORT's OpKernelContextWrapper::GetInputTensor which caches in m_inputTensors[inputIndex][0].
    if (inputIndex < input_tensor_cache_.size() && input_tensor_cache_[inputIndex]) {
        input_tensor_cache_[inputIndex].CopyTo(tensor);
        return S_OK;
    }

    const OrtValue* input_value = nullptr;
    OrtStatus* status = ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &input_value);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!input_value) {
        return S_OK;
    }

    auto abi_tensor = Microsoft::WRL::Make<AbiSafeTensor>(input_value, ort_api_, execution_provider_, is_internal_operator_);
    if (inputIndex < input_tensor_cache_.size()) {
        input_tensor_cache_[inputIndex] = abi_tensor;
    }
    abi_tensor.CopyTo(tensor);

    return S_OK;
}

HRESULT AbiSafeKernelContext::GetOutputTensor(uint32_t outputIndex, IMLOperatorTensor** tensor) noexcept {
    if (!tensor) return E_POINTER;
    *tensor = nullptr;

    if (!kernel_context_ || !ort_api_) return E_FAIL;

#ifdef DML_PERF_PROFILE
    // Helper: capture input[0] shape for element-count comparison in log output
    auto logInput0Shape = [&]() -> std::string {
        const OrtValue* in0 = nullptr;
        ort_api_->KernelContext_GetInput(kernel_context_, 0, &in0);
        if (!in0) return "n/a";
        OrtTensorTypeAndShapeInfo* si = nullptr;
        ort_api_->GetTensorTypeAndShape(in0, &si);
        if (!si) return "n/a";
        size_t dc = 0;
        ort_api_->GetDimensionsCount(si, &dc);
        std::vector<int64_t> ds(dc);
        if (dc > 0) ort_api_->GetDimensions(si, ds.data(), dc);
        ort_api_->ReleaseTensorTypeAndShapeInfo(si);
        std::string r;
        uint64_t elems = 1;
        for (size_t i = 0; i < dc; ++i) {
            if (i > 0) r += ",";
            r += std::to_string(ds[i]);
            elems *= static_cast<uint64_t>(ds[i]);
        }
        return "[" + r + "] elems=" + std::to_string(elems);
    };
    auto formatShape = [](const std::vector<uint32_t>& s) -> std::string {
        std::string r;
        uint64_t elems = 1;
        for (size_t i = 0; i < s.size(); ++i) {
            if (i > 0) r += ",";
            r += std::to_string(s[i]);
            elems *= s[i];
        }
        return "[" + r + "] elems=" + std::to_string(elems);
    };
#endif

    // Use pre-inferred output shapes from graph compilation (source of truth)
    // If there are dynamic dimensions, fill them from runtime input shapes
    // Use pre-inferred output shapes from graph compilation (source of truth).
    // has_value() distinguishes "explicitly set as scalar" (empty vector) from "never set" (nullopt).
    if (inferred_output_shapes_ && outputIndex < inferred_output_shapes_->size() &&
        (*inferred_output_shapes_)[outputIndex].has_value()) {
        const auto& shape = *(*inferred_output_shapes_)[outputIndex];

        // Check if shape contains dynamic dimensions (-1 cast to uint32_t becomes 0xFFFFFFFF)
        bool has_dynamic = false;
        for (uint32_t dim : shape) {
            if (dim == static_cast<uint32_t>(-1)) {
                has_dynamic = true;
                break;
            }
        }

        if (!has_dynamic) {
            // All dimensions are static (including scalar with 0 dims) - use shape as-is.
            // Pass nullptr when shape is empty (scalar) to avoid calling .data() on an empty vector.
            DML_PERF_LOG("[ABI_SAFE] GetOutputTensor[", outputIndex, "] path=inferred_static  output=",
                formatShape(shape), "  input[0]=", logInput0Shape(), "\n");
            const uint32_t* dims_ptr = shape.empty() ? nullptr : shape.data();
            return GetOutputTensor(outputIndex, static_cast<uint32_t>(shape.size()), dims_ptr, tensor);
        } else {
            // Graph shape has dynamic dimensions - fill them from runtime input
            // Assumption: dynamic dimensions match corresponding dimensions from input 0
            const OrtValue* input0 = nullptr;
            OrtStatus* input_status = ort_api_->KernelContext_GetInput(kernel_context_, 0, &input0);
            if (input_status == nullptr && input0 != nullptr) {
                OrtTensorTypeAndShapeInfo* input_info = nullptr;
                input_status = ort_api_->GetTensorTypeAndShape(input0, &input_info);
                if (input_status == nullptr) {
                    size_t input_dim_count = 0;
                    ort_api_->GetDimensionsCount(input_info, &input_dim_count);

                    if (input_dim_count == shape.size()) {
                        std::vector<int64_t> input_dims(input_dim_count);
                        ort_api_->GetDimensions(input_info, input_dims.data(), input_dim_count);

                        // Fill dynamic dimensions from input
                        std::vector<uint32_t> filled_shape(shape.size());
                        for (size_t i = 0; i < shape.size(); ++i) {
                            filled_shape[i] = (shape[i] == static_cast<uint32_t>(-1))
                                ? static_cast<uint32_t>(input_dims[i]) : shape[i];
                        }

                        ort_api_->ReleaseTensorTypeAndShapeInfo(input_info);
                        DML_PERF_LOG("[ABI_SAFE] GetOutputTensor[", outputIndex, "] path=inferred_dynamic_filled  output=",
                            formatShape(filled_shape), "  input[0]=", logInput0Shape(), "\n");
                        return GetOutputTensor(outputIndex, static_cast<uint32_t>(filled_shape.size()), filled_shape.data(), tensor);
                    }
                    ort_api_->ReleaseTensorTypeAndShapeInfo(input_info);
                }
                if (input_status) ort_api_->ReleaseStatus(input_status);
            } else if (input_status) {
                ort_api_->ReleaseStatus(input_status);
            }
            // Fallback: couldn't fill from input, let ONNX Runtime infer
            DML_PERF_LOG("[ABI_SAFE] GetOutputTensor[", outputIndex, "] path=inferred_dynamic_FALLTHROUGH  input[0]=", logInput0Shape(), "\n");
        }
    }

    // For internal operators (MemcpyToHost/FromHost), output shape = input 0 shape
    if (is_internal_operator_) {
        const OrtValue* input_value = nullptr;
        OrtStatus* input_status = ort_api_->KernelContext_GetInput(kernel_context_, 0, &input_value);
        if (input_status == nullptr && input_value != nullptr) {
            OrtTensorTypeAndShapeInfo* input_info = nullptr;
            input_status = ort_api_->GetTensorTypeAndShape(input_value, &input_info);
            if (input_status == nullptr) {
                size_t dim_count = 0;
                ort_api_->GetDimensionsCount(input_info, &dim_count);
                std::vector<int64_t> input_dims(dim_count);
                if (dim_count > 0) {
                    ort_api_->GetDimensions(input_info, input_dims.data(), dim_count);
                }
                ort_api_->ReleaseTensorTypeAndShapeInfo(input_info);

                // Convert to uint32_t
                std::vector<uint32_t> output_shape(dim_count);
                for (size_t i = 0; i < dim_count; ++i) {
                    output_shape[i] = static_cast<uint32_t>(input_dims[i]);
                }

                return GetOutputTensor(outputIndex, static_cast<uint32_t>(dim_count), output_shape.data(), tensor);
            } else {
                ort_api_->ReleaseStatus(input_status);
            }
        } else if (input_status) {
            ort_api_->ReleaseStatus(input_status);
        }
    }

    // For operators with shape inferrer (e.g., Reshape), call the inferrer to compute output shapes
    if (shape_inferrer_) {
        auto inference_context = Microsoft::WRL::Make<AbiSafeShapeInferenceContext>(
            kernel_context_,
            ort_api_,
            default_attributes_,
            execution_provider_,
            kernel_info_  // Pass kernel_info so attribute reads use actual node values, not just defaults
        );

        HRESULT hr = shape_inferrer_->InferOutputShapes(inference_context.Get());
        if (SUCCEEDED(hr)) {
            const auto& inferred_shapes = inference_context->GetInferredOutputShapes();
            if (outputIndex < inferred_shapes.size() && inferred_shapes[outputIndex].has_value()) {
                const auto& shape = *inferred_shapes[outputIndex];
                DML_PERF_LOG("[ABI_SAFE] GetOutputTensor[", outputIndex, "] path=runtime_shape_inferrer  output=",
                    formatShape(shape), "  input[0]=", logInput0Shape(), "\n");
                return GetOutputTensor(outputIndex, static_cast<uint32_t>(shape.size()), shape.data(), tensor);
            }
        }
        DML_PERF_LOG("[ABI_SAFE] GetOutputTensor[", outputIndex, "] shape_inferrer failed or no shape, falling through\n");
    }

    DML_PERF_LOG("[ABI_SAFE] GetOutputTensor[", outputIndex, "] path=ort_fallback  input[0]=", logInput0Shape(), "\n");

    // Get output without specifying shape - let ONNX Runtime infer at runtime
    // This handles: dynamic shapes, empty inferred shapes, or when shape inference is unavailable
    OrtValue* output_value = nullptr;
    OrtStatus* status = ort_api_->KernelContext_GetOutput(kernel_context_, outputIndex, nullptr, 0, &output_value);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!output_value) {
        // Optional output
        return S_OK;
    }

    // Log what shape ONNX Runtime actually created
    OrtTensorTypeAndShapeInfo* output_info = nullptr;
    status = ort_api_->GetTensorTypeAndShape(output_value, &output_info);
    if (!status) {
        size_t dim_count = 0;
        ort_api_->GetDimensionsCount(output_info, &dim_count);
        std::vector<int64_t> dims(dim_count);
        if (dim_count > 0) {
            ort_api_->GetDimensions(output_info, dims.data(), dim_count);
        }

        ort_api_->ReleaseTensorTypeAndShapeInfo(output_info);
    } else {
        ort_api_->ReleaseStatus(status);
    }

    // Create ABI-safe tensor wrapper and cache by index for lifetime management
    auto abi_tensor = Microsoft::WRL::Make<AbiSafeTensor>(output_value, ort_api_, execution_provider_, is_internal_operator_);

    if (outputIndex < output_tensor_cache_.size()) {
        output_tensor_cache_[outputIndex] = abi_tensor;
    }
    abi_tensor.CopyTo(tensor);

    return S_OK;
}

HRESULT AbiSafeKernelContext::GetOutputTensor(
    uint32_t outputIndex,
    uint32_t dimensionCount,
    const uint32_t* dimensionSizes,
    IMLOperatorTensor** tensor) noexcept {

    if (!tensor) return E_POINTER;
    if (!dimensionSizes && dimensionCount > 0) return E_POINTER;  // Allow null for scalar tensors
    *tensor = nullptr;

    if (!kernel_context_ || !ort_api_) return E_FAIL;

    // Convert uint32_t dimensions to int64_t
    std::vector<int64_t> shape(dimensionCount);
    for (uint32_t i = 0; i < dimensionCount; ++i) {
        shape[i] = static_cast<int64_t>(dimensionSizes[i]);
    }

    // Get output with specified shape
    OrtValue* output_value = nullptr;
    OrtStatus* status = ort_api_->KernelContext_GetOutput(
        kernel_context_,
        outputIndex,
        shape.data(),
        dimensionCount,
        &output_value);

    if (status) {
        const char* err_msg = ort_api_->GetErrorMessage(status);
        std::string req_shape;
        for (uint32_t i = 0; i < dimensionCount; ++i) {
            if (i > 0) req_shape += ",";
            req_shape += std::to_string(dimensionSizes[i]);
        }
        DML_PERF_LOG("[ABI_SAFE] GetOutputTensor(dims) FAILED: output[", outputIndex,
            "]  requested_shape=[", req_shape, "]  error=", (err_msg ? err_msg : "null"), "\n");
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!output_value) {
        DML_PERF_LOG("[ABI_SAFE] GetOutputTensor(dims): output[", outputIndex, "] returned null (optional output)\n");
        return S_OK;
    }

#ifdef DML_PERF_PROFILE
    {
        const OrtMemoryInfo* out_mem = nullptr;
        ort_api_->GetTensorMemoryInfo(output_value, &out_mem);
        const char* out_mem_name = "?";
        if (out_mem) ort_api_->MemoryInfoGetName(out_mem, &out_mem_name);

        void* out_data = nullptr;
        ort_api_->GetTensorMutableData(output_value, &out_data);

        std::string out_shape_str;
        OrtTensorTypeAndShapeInfo* out_si = nullptr;
        ort_api_->GetTensorTypeAndShape(output_value, &out_si);
        if (out_si) {
            size_t out_dc = 0;
            ort_api_->GetDimensionsCount(out_si, &out_dc);
            std::vector<int64_t> out_dims(out_dc);
            if (out_dc > 0) ort_api_->GetDimensions(out_si, out_dims.data(), out_dc);
            ort_api_->ReleaseTensorTypeAndShapeInfo(out_si);
            for (size_t d = 0; d < out_dc; ++d) {
                if (d > 0) out_shape_str += ",";
                out_shape_str += std::to_string(out_dims[d]);
            }
        }

        DML_PERF_LOG("[ABI_SAFE] GetOutputTensor(dims) allocated: output[", outputIndex,
            "]  shape=[", out_shape_str, "]  data_ptr=", (uintptr_t)out_data,
            "  mem=", out_mem_name, "\n");
    }
#endif

    // Create ABI-safe tensor wrapper and cache by index for lifetime management
    auto abi_tensor = Microsoft::WRL::Make<AbiSafeTensor>(output_value, ort_api_, execution_provider_, is_internal_operator_);

    if (outputIndex < output_tensor_cache_.size()) {
        output_tensor_cache_[outputIndex] = abi_tensor;
    }
    abi_tensor.CopyTo(tensor);

    return S_OK;
}

HRESULT AbiSafeKernelContext::AllocateTemporaryData(size_t size, IUnknown** data) const noexcept {
    if (!data) return E_POINTER;
    *data = nullptr;

    // Allow size == 0 to match ONNX Runtime behavior (allocator may handle it)

    // Look up the GPU allocator by the EP's registered name (e.g. "amdgpu" when brokered,
    // "directml" when standalone). The name must match what was used to register the
    // per-session DmlBucketizedBufferAllocator in CreatePreferredAllocators.
    OrtMemoryInfo* mem_info = nullptr;
    OrtStatus* status = ort_api_->CreateMemoryInfo(
        ep_name_.c_str(),
        OrtAllocatorType::OrtDeviceAllocator,
        0, // device id
        OrtMemType::OrtMemTypeDefault,
        &mem_info
    );

    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    // Get allocator from kernel context
    OrtAllocator* allocator = nullptr;
    status = ort_api_->KernelContext_GetAllocator(kernel_context_, mem_info, &allocator);
    ort_api_->ReleaseMemoryInfo(mem_info);

    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!allocator) {
        return E_FAIL;
    }

    // Allocate memory
    void* allocated_memory = nullptr;
    status = ort_api_->AllocatorAlloc(allocator, size, &allocated_memory);
    ort_api_->ReleaseAllocator(allocator);

    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!allocated_memory) {
        return E_OUTOFMEMORY;
    }

    // DirectML operators expect raw memory pointers cast to IUnknown*
    // This matches the existing behavior in the DML codebase
    *data = reinterpret_cast<IUnknown*>(allocated_memory);

    return S_OK;
}

void AbiSafeKernelContext::GetExecutionInterface(IUnknown** executionInterface) const noexcept {
    if (!executionInterface) return;

    if (abi_execution_object_) {
        abi_execution_object_.CopyTo(executionInterface);
    } else {
        *executionInterface = nullptr;
    }
}

// IMLOperatorKernelContextPrivate methods
bool AbiSafeKernelContext::IsSequenceInputTensor(uint32_t inputIndex) const noexcept {
    if (!kernel_context_ || !ort_api_) {
        return false;
    }

    // Get the input OrtValue
    const OrtValue* input_value = nullptr;
    OrtStatus* status = ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &input_value);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return false;
    }

    if (!input_value) {
        return false;  // Optional input not provided
    }

    // Check the type
    ONNXType value_type = ONNX_TYPE_UNKNOWN;
    status = ort_api_->GetValueType(input_value, &value_type);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return false;
    }

    bool is_sequence = (value_type == ONNX_TYPE_SEQUENCE);
    return is_sequence;
}

HRESULT AbiSafeKernelContext::GetSequenceInputInfo(uint32_t inputIndex, uint32_t* inputCount, MLOperatorTensorDataType* dataType) const noexcept {
    if (!inputCount || !dataType) {
        return E_POINTER;
    }
    if (!kernel_context_ || !ort_api_) {
        return E_FAIL;
    }

    // Get the input OrtValue
    const OrtValue* input_value = nullptr;
    OrtStatus* status = ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &input_value);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!input_value) {
        return E_FAIL;  // Optional input not provided
    }

    // Verify it's a sequence
    ONNXType value_type = ONNX_TYPE_UNKNOWN;
    status = ort_api_->GetValueType(input_value, &value_type);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (value_type != ONNX_TYPE_SEQUENCE) {
        return E_INVALIDARG;
    }

    // Get the count of elements in the sequence
    size_t count = 0;
    status = ort_api_->GetValueCount(input_value, &count);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }
    *inputCount = static_cast<uint32_t>(count);

    // Get the data type from the sequence's type info
    OrtTypeInfo* type_info = nullptr;
    status = ort_api_->GetTypeInfo(input_value, &type_info);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    const OrtSequenceTypeInfo* sequence_info = nullptr;
    status = ort_api_->CastTypeInfoToSequenceTypeInfo(type_info, &sequence_info);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    OrtTypeInfo* element_type_info = nullptr;
    status = ort_api_->GetSequenceElementType(sequence_info, &element_type_info);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    // Get the tensor element data type
    const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
    status = ort_api_->CastTypeInfoToTensorInfo(element_type_info, &tensor_info);
    if (status) {
        ort_api_->ReleaseTypeInfo(element_type_info);
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    ONNXTensorElementDataType element_data_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    status = ort_api_->GetTensorElementType(tensor_info, &element_data_type);
    ort_api_->ReleaseTypeInfo(element_type_info);
    ort_api_->ReleaseTypeInfo(type_info);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    // Convert ONNXTensorElementDataType to MLOperatorTensorDataType
    *dataType = static_cast<MLOperatorTensorDataType>(element_data_type);

    return S_OK;
}

HRESULT AbiSafeKernelContext::GetSequenceInputTensor(uint32_t inputIndex, uint32_t sequenceIndex, IMLOperatorTensor** tensor) const noexcept {
    if (!tensor) {
        return E_POINTER;
    }
    *tensor = nullptr;

    if (!kernel_context_ || !ort_api_) {
        return E_FAIL;
    }

    // Get the input sequence OrtValue
    const OrtValue* input_value = nullptr;
    OrtStatus* status = ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &input_value);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!input_value) {
        return E_FAIL;
    }

    // Get allocator for extracting sequence element
    OrtAllocator* allocator = nullptr;
    status = ort_api_->GetAllocatorWithDefaultOptions(&allocator);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    // Get the element at sequenceIndex
    OrtValue* element_value = nullptr;
    status = ort_api_->GetValue(input_value, sequenceIndex, allocator, &element_value);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!element_value) {
        return E_FAIL;
    }

    // Create AbiSafeTensor wrapper for the element
    auto abi_tensor = Microsoft::WRL::Make<AbiSafeTensor>(element_value, ort_api_, execution_provider_, is_internal_operator_);
    if (!abi_tensor) {
        ort_api_->ReleaseValue(element_value);
        return E_OUTOFMEMORY;
    }

    *tensor = abi_tensor.Detach();
    // Note: element_value is now owned by the AbiSafeTensor, it will be released when the tensor is released
    return S_OK;
}

HRESULT AbiSafeKernelContext::PrepareSequenceOutput(uint32_t outputIndex, MLOperatorTensorDataType dataType) const noexcept {
    // This method is called to prepare a sequence output
    // In ONNX Runtime, sequence outputs are typically created on-demand when GetSequenceOutputTensor is called
    // So we don't need to do anything here
    return S_OK;
}

HRESULT AbiSafeKernelContext::GetSequenceOutputTensor(uint32_t outputIndex, uint32_t sequenceIndex,
    MLOperatorTensorDataType dataType, uint32_t dimensions, const uint32_t* dimensionSizes,
    bool gpuOutput, IMLOperatorTensor** tensor) const noexcept {
    if (!tensor) {
        return E_POINTER;
    }
    *tensor = nullptr;

    if (!kernel_context_ || !ort_api_) {
        return E_FAIL;
    }

    // Get allocator based on GPU/CPU output
    OrtAllocator* allocator = nullptr;
    OrtStatus* status = nullptr;

    if (gpuOutput) {
        // Get GPU allocator from execution provider
        OrtMemoryInfo* mem_info = nullptr;
        status = ort_api_->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &mem_info);
        if (status) {
            ort_api_->ReleaseStatus(status);
            return E_FAIL;
        }

        status = ort_api_->KernelContext_GetAllocator(kernel_context_, mem_info, &allocator);
        ort_api_->ReleaseMemoryInfo(mem_info);
        if (status) {
            ort_api_->ReleaseStatus(status);
            return E_FAIL;
        }
    } else {
        // Get CPU allocator
        status = ort_api_->GetAllocatorWithDefaultOptions(&allocator);
        if (status) {
            ort_api_->ReleaseStatus(status);
            return E_FAIL;
        }
    }

    // Convert dimensions to int64_t
    std::vector<int64_t> shape(dimensions);
    for (uint32_t i = 0; i < dimensions; ++i) {
        shape[i] = static_cast<int64_t>(dimensionSizes[i]);
    }

    // Create tensor element
    OrtValue* element_value = nullptr;
    ONNXTensorElementDataType onnx_type = static_cast<ONNXTensorElementDataType>(dataType);
    status = ort_api_->CreateTensorAsOrtValue(allocator, shape.data(), shape.size(), onnx_type, &element_value);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (!element_value) {
        return E_FAIL;
    }

    // DEFICIENCY: The C API does not provide incremental sequence building (no "append to sequence" method).
    // The only way to create a sequence is via CreateValue() which requires all elements upfront, so
    // GetSequenceOutputTensor cannot be properly implemented in the ABI-safe path (an internal ORT kernel
    // would use OpKernelContext::Output<TensorSeq>() and call Add() to build the sequence incrementally).
    //
    // Workaround: We create the tensor element and return it wrapped in AbiSafeTensor. This works for
    // operators that only READ sequence elements (e.g. Memcpy reading input sequences) but will NOT work
    // for operators that WRITE/create sequence outputs. Those ops (SequenceConstruct/Empty/Insert/Erase,
    // etc.) are excluded from the ABI-safe kernel registry in ConvertKernelRegistryToOrtKernelRegistry
    // and run on the CPU EP instead.
    auto abi_tensor = Microsoft::WRL::Make<AbiSafeTensor>(element_value, ort_api_, execution_provider_, is_internal_operator_);
    if (!abi_tensor) {
        ort_api_->ReleaseValue(element_value);
        return E_OUTOFMEMORY;
    }

    *tensor = abi_tensor.Detach();
    // Note: element_value is now owned by the AbiSafeTensor
    return S_OK;
}

// ============================================================================
// AbiSafeShapeInferenceContext - IMLOperatorShapeInferenceContext
// ============================================================================

AbiSafeShapeInferenceContext::AbiSafeShapeInferenceContext(
    OrtKernelContext* kernel_context,
    const OrtApi* ort_api,
    const AttributeMap* default_attributes,
    const PluginDmlExecutionProviderImpl* execution_provider,
    const OrtKernelInfo* kernel_info)
    : kernel_context_(kernel_context)
    , ort_api_(ort_api)
    , default_attributes_(default_attributes)
    , execution_provider_(execution_provider)
    , kernel_info_(kernel_info)
{
}

// Plan-time attribute helpers: serve the shape inferrer's attribute reads from the
// injected OrtNodeAdapter (ABI-safe, C-API backed) when there is no OrtKernelInfo.
bool AbiSafeShapeInferenceContext::AdapterGetAttributeElementCount(
    const char* name,
    MLOperatorAttributeType type,
    uint32_t* elementCount) const noexcept {
    if (!injected_node_adapter_ || !name || !elementCount) return false;
    if (injected_node_adapter_->GetAttribute(name) == nullptr) return false;  // absent
    switch (type) {
        case MLOperatorAttributeType::Int:
        case MLOperatorAttributeType::Float:
        case MLOperatorAttributeType::String:
            *elementCount = 1;
            return true;
        case MLOperatorAttributeType::IntArray:
            *elementCount = static_cast<uint32_t>(injected_node_adapter_->GetAttributeInts(name).size());
            return true;
        case MLOperatorAttributeType::FloatArray:
            *elementCount = static_cast<uint32_t>(injected_node_adapter_->GetAttributeFloats(name).size());
            return true;
        default:
            return false;
    }
}

HRESULT AbiSafeShapeInferenceContext::AdapterGetAttribute(
    const char* name,
    MLOperatorAttributeType type,
    uint32_t elementCount,
    size_t elementByteSize,
    void* value) const noexcept {
    if (!injected_node_adapter_ || !name || !value) return E_INVALIDARG;
    if (injected_node_adapter_->GetAttribute(name) == nullptr) return E_INVALIDARG;  // absent
    switch (type) {
        case MLOperatorAttributeType::Int:
            if (elementCount != 1 || elementByteSize != sizeof(int64_t)) return E_INVALIDARG;
            *static_cast<int64_t*>(value) = injected_node_adapter_->GetAttributeInt(name);
            return S_OK;
        case MLOperatorAttributeType::Float:
            if (elementCount != 1 || elementByteSize != sizeof(float)) return E_INVALIDARG;
            *static_cast<float*>(value) = injected_node_adapter_->GetAttributeFloat(name);
            return S_OK;
        case MLOperatorAttributeType::IntArray: {
            auto v = injected_node_adapter_->GetAttributeInts(name);
            if (elementCount != v.size() || elementByteSize != sizeof(int64_t)) return E_INVALIDARG;
            std::copy(v.begin(), v.end(), static_cast<int64_t*>(value));
            return S_OK;
        }
        case MLOperatorAttributeType::FloatArray: {
            auto v = injected_node_adapter_->GetAttributeFloats(name);
            if (elementCount != v.size() || elementByteSize != sizeof(float)) return E_INVALIDARG;
            std::copy(v.begin(), v.end(), static_cast<float*>(value));
            return S_OK;
        }
        default:
            return E_INVALIDARG;  // String handled via GetStringAttributeElement* path
    }
}

HRESULT AbiSafeShapeInferenceContext::GetAttributeElementCount(
    const char* name,
    MLOperatorAttributeType type,
    uint32_t* elementCount) const noexcept {
    if (!name || !elementCount) {
        return E_POINTER;
    }

    // Plan-time path: serve attribute element counts from the injected OrtNodeAdapter
    // (there is no OrtKernelInfo at GetCapability time). ABI-safe, C-API backed.
    if (injected_node_adapter_ != nullptr) {
        if (AdapterGetAttributeElementCount(name, type, elementCount)) {
            return S_OK;
        }
        // Attribute absent on the node — valid, means not set.
        *elementCount = 0;
        return S_OK;
    }

    // If kernel_info_ is available, get actual attributes from the ONNX node
    // Otherwise fall back to default_attributes_
    if (kernel_info_ && ort_api_) {
        // Try to get attribute from kernel_info_ using ORT API
        OrtStatus* status = nullptr;

        if (type == MLOperatorAttributeType::Int) {
            // For single Int, try to get as scalar first
            int64_t dummy_value;
            status = ort_api_->KernelInfoGetAttribute_int64(kernel_info_, name, &dummy_value);
            if (!status) {
                // Attribute exists as a scalar int
                *elementCount = 1;
                return S_OK;
            }
            if (status) {
                ort_api_->ReleaseStatus(status);
                status = nullptr;
            }
        }
        else if (type == MLOperatorAttributeType::IntArray) {
            // For IntArray, get the array length
            size_t size = 0;
            status = ort_api_->KernelInfoGetAttributeArray_int64(kernel_info_, name, nullptr, &size);
            if (!status) {
                *elementCount = static_cast<uint32_t>(size);
                return S_OK;
            }
            if (status) {
                ort_api_->ReleaseStatus(status);
                status = nullptr;
            }
        }
        else if (type == MLOperatorAttributeType::Float) {
            // For single Float, try to get as scalar
            float dummy_value;
            status = ort_api_->KernelInfoGetAttribute_float(kernel_info_, name, &dummy_value);
            if (!status) {
                *elementCount = 1;
                return S_OK;
            }
            if (status) {
                ort_api_->ReleaseStatus(status);
                status = nullptr;
            }
        }
        else if (type == MLOperatorAttributeType::FloatArray) {
            // For FloatArray, get the array length
            size_t size = 0;
            status = ort_api_->KernelInfoGetAttributeArray_float(kernel_info_, name, nullptr, &size);
            if (!status) {
                *elementCount = static_cast<uint32_t>(size);
                return S_OK;
            }
            if (status) {
                ort_api_->ReleaseStatus(status);
                status = nullptr;
            }
        }
        else if (type == MLOperatorAttributeType::String) {
            // For String, check if it exists by trying to get its length
            size_t size = 0;
            status = ort_api_->KernelInfoGetAttribute_string(kernel_info_, name, nullptr, &size);
            if (!status) {
                *elementCount = 1;
                return S_OK;
            }
            if (status) {
                ort_api_->ReleaseStatus(status);
                status = nullptr;
            }
        }
        // Note: StringArray is not supported by ORT C API (no KernelInfoGetAttributeArray_string)
        // It will fall through to default_attributes_ if needed

        // Fall through to default_attributes_ if ORT API fails
    }

    // Attributes come from default_attributes_ set during operator registration
    // If attribute doesn't exist, return 0 (this is valid - means attribute not set)
    if (!default_attributes_) {
        *elementCount = 0;
        return S_OK;
    }

    auto it = default_attributes_->find(name);
    if (it == default_attributes_->end()) {
        // Attribute not found - this is valid, return 0
        *elementCount = 0;
        return S_OK;
    }

    // Attribute exists - return element count based on type
    const auto& attr_value = it->second;

    try {
        *elementCount = static_cast<uint32_t>(attr_value.ElementCount());
    } catch (...) {
        *elementCount = 0;
    }

    return S_OK;
}

HRESULT AbiSafeShapeInferenceContext::GetAttribute(
    const char* name,
    MLOperatorAttributeType type,
    uint32_t elementCount,
    size_t elementByteSize,
    void* value) const noexcept {
    if (!name || !value) {
        return E_POINTER;
    }

    // Plan-time path: serve attribute values from the injected OrtNodeAdapter.
    if (injected_node_adapter_ != nullptr) {
        return AdapterGetAttribute(name, type, elementCount, elementByteSize, value);
    }

    // If kernel_info_ is available, get actual attributes from the ONNX node
    if (kernel_info_ && ort_api_) {
        OrtStatus* status = nullptr;

        switch (type) {
            case MLOperatorAttributeType::Int:
                if (elementCount == 1 && elementByteSize == sizeof(int64_t)) {
                    status = ort_api_->KernelInfoGetAttribute_int64(kernel_info_, name, static_cast<int64_t*>(value));
                    if (!status) {
                        return S_OK;
                    }
                }
                break;

            case MLOperatorAttributeType::IntArray:
                {
                    size_t count = elementCount;
                    status = ort_api_->KernelInfoGetAttributeArray_int64(kernel_info_, name, static_cast<int64_t*>(value), &count);
                    if (!status) {
                        return S_OK;
                    }
                }
                break;

            case MLOperatorAttributeType::Float:
                if (elementCount == 1 && elementByteSize == sizeof(float)) {
                    status = ort_api_->KernelInfoGetAttribute_float(kernel_info_, name, static_cast<float*>(value));
                    if (!status) {
                        return S_OK;
                    }
                }
                break;

            case MLOperatorAttributeType::FloatArray:
                {
                    size_t count = elementCount;
                    status = ort_api_->KernelInfoGetAttributeArray_float(kernel_info_, name, static_cast<float*>(value), &count);
                    if (!status) {
                        return S_OK;
                    }
                }
                break;

            case MLOperatorAttributeType::String:
                // String attributes need special handling - they're stored in default_attributes
                // because ORT C API doesn't provide direct string attribute access via KernelInfo
                break;

            default:
                break;
        }

        if (status) {
            ort_api_->ReleaseStatus(status);
        }
        // Fall through to default_attributes_ if ORT API fails
    }

    // Fall back to default_attributes_
    if (!default_attributes_) {
        return E_INVALIDARG;
    }

    auto it = default_attributes_->find(name);
    if (it == default_attributes_->end()) {
        return E_INVALIDARG;
    }

    // Use the AttributeValue::GetAttribute method which handles all types
    const auto& attr_value = it->second;

    try {
        attr_value.GetAttribute(type, elementCount, elementByteSize, value);
        return S_OK;
    } catch (const wil::ResultException& ex) {
        return ex.GetErrorCode();
    } catch (...) {
        return E_FAIL;
    }
}

HRESULT AbiSafeShapeInferenceContext::GetStringAttributeElementLength(
    const char* name,
    uint32_t elementIndex,
    uint32_t* attributeElementByteLength) const noexcept {
    if (!name || !attributeElementByteLength) {
        return E_POINTER;
    }

    // Plan-time path: serve string attribute length from the injected OrtNodeAdapter.
    if (injected_node_adapter_ != nullptr && elementIndex == 0) {
        if (injected_node_adapter_->GetAttribute(name) != nullptr) {
            const char* s = injected_node_adapter_->GetAttributeString(name);
            *attributeElementByteLength = static_cast<uint32_t>((s ? std::strlen(s) : 0) + 1);
            return S_OK;
        }
        return E_INVALIDARG;
    }

    // Try to get from kernel_info_ first if available
    if (kernel_info_ && ort_api_ && ort_api_->KernelInfoGetAttribute_string && elementIndex == 0) {
        size_t size = 0;
        OrtStatus* status = ort_api_->KernelInfoGetAttribute_string(kernel_info_, name, nullptr, &size);
        if (!status) {
            *attributeElementByteLength = static_cast<uint32_t>(size);
            return S_OK;
        }
        if (status) {
            ort_api_->ReleaseStatus(status);
        }
    }

    // Fall back to default_attributes_
    if (!default_attributes_) {
        return E_INVALIDARG;
    }

    auto it = default_attributes_->find(name);
    if (it == default_attributes_->end()) {
        return E_INVALIDARG;
    }

    const auto& attr_value = it->second;

    try {
        // Use GetStringAttribute to get the string
        const std::string* str = attr_value.GetStringAttribute(name, elementIndex);
        if (!str) {
            return E_INVALIDARG;
        }

        // Return length including null terminator
        *attributeElementByteLength = static_cast<uint32_t>(str->size() + 1);
        return S_OK;
    } catch (...) {
        return E_FAIL;
    }
}

HRESULT AbiSafeShapeInferenceContext::GetStringAttributeElement(
    const char* name,
    uint32_t elementIndex,
    uint32_t attributeElementByteLength,
    char* attributeElement) const noexcept {
    if (!name || !attributeElement) {
        return E_POINTER;
    }

    // Plan-time path: serve string attribute value from the injected OrtNodeAdapter.
    if (injected_node_adapter_ != nullptr && elementIndex == 0) {
        if (injected_node_adapter_->GetAttribute(name) != nullptr) {
            const char* s = injected_node_adapter_->GetAttributeString(name);
            if (!s) s = "";
            strcpy_s(attributeElement, attributeElementByteLength, s);
            return S_OK;
        }
        return E_INVALIDARG;
    }

    // Try to get from kernel_info_ first if available
    if (kernel_info_ && ort_api_ && ort_api_->KernelInfoGetAttribute_string && elementIndex == 0) {
        size_t size = attributeElementByteLength;
        OrtStatus* status = ort_api_->KernelInfoGetAttribute_string(kernel_info_, name, attributeElement, &size);
        if (!status) {
            return S_OK;
        }
        if (status) {
            ort_api_->ReleaseStatus(status);
        }
    }

    // Fall back to default_attributes_
    if (!default_attributes_) {
        return E_INVALIDARG;
    }

    auto it = default_attributes_->find(name);
    if (it == default_attributes_->end()) {
        return E_INVALIDARG;
    }

    const auto& attr_value = it->second;

    try {
        // Use GetStringAttribute to get the string
        const std::string* str = attr_value.GetStringAttribute(name, elementIndex);
        if (!str) {
            return E_INVALIDARG;
        }

        // Check buffer size
        if (attributeElementByteLength < str->size() + 1) {
            return E_INVALIDARG;
        }

        // Copy string including null terminator
        strcpy_s(attributeElement, attributeElementByteLength, str->c_str());
        return S_OK;
    } catch (...) {
        return E_FAIL;
    }
}

uint32_t AbiSafeShapeInferenceContext::GetInputCount() const noexcept {
    if (ort_api_ == nullptr) return 0;

    // Plan-time injection: the caller sizes the vector to the node's input slot count.
    if (injected_input_shapes_ != nullptr) {
        return static_cast<uint32_t>(injected_input_shapes_->size());
    }

    size_t count = 0;

    // Try runtime context first (if available)
    if (kernel_context_ != nullptr) {
        if (Ort::Status status{ort_api_->KernelContext_GetInputCount(kernel_context_, &count)}; status.IsOK()) {
            return static_cast<uint32_t>(count);
        }
    }

    // Fall back to kernel_info at session init
    if (kernel_info_ != nullptr && ort_api_->KernelInfo_GetInputCount) {
        if (Ort::Status status{ort_api_->KernelInfo_GetInputCount(kernel_info_, &count)}; status.IsOK()) {
            return static_cast<uint32_t>(count);
        }
    }

    return 0;
}

uint32_t AbiSafeShapeInferenceContext::GetOutputCount() const noexcept {
    if (ort_api_ == nullptr) return 0;

    // Plan-time injection.
    if (injected_output_count_ >= 0) {
        return static_cast<uint32_t>(injected_output_count_);
    }

    size_t count = 0;

    // Try runtime context first (if available)
    if (kernel_context_ != nullptr) {
        if (Ort::Status status{ort_api_->KernelContext_GetOutputCount(kernel_context_, &count)}; status.IsOK()) {
            return static_cast<uint32_t>(count);
        }
    }

    // Fall back to kernel_info at session init
    if (kernel_info_ != nullptr && ort_api_->KernelInfo_GetOutputCount) {
        if (Ort::Status status{ort_api_->KernelInfo_GetOutputCount(kernel_info_, &count)}; status.IsOK()) {
            return static_cast<uint32_t>(count);
        }
    }

    return 0;
}

bool AbiSafeShapeInferenceContext::IsInputValid(uint32_t inputIndex) const noexcept {
    if (ort_api_ == nullptr) return false;

    // Plan-time injection: a slot is valid if it has an injected shape or constant. An
    // injected shape slot that is nullopt represents an absent optional input -> invalid.
    if (injected_input_shapes_ != nullptr) {
        if (inputIndex < injected_input_shapes_->size() &&
            (*injected_input_shapes_)[inputIndex].has_value()) {
            return true;
        }
        if (injected_constants_ != nullptr) {
            auto cit = injected_constants_->find(inputIndex);
            if (cit != injected_constants_->end() && cit->second != nullptr) return true;
        }
        return false;
    }

    // Mirror OpNodeInfoWrapper::IsInputValid: index in range AND type/value is non-null.
    if (kernel_context_ != nullptr) {
        const OrtValue* value = nullptr;
        if (Ort::Status status{ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &value)}; !status.IsOK()) {
            return false;
        }
        return value != nullptr;
    }

    if (kernel_info_ != nullptr && ort_api_->KernelInfo_GetInputTypeInfo) {
        OrtTypeInfo* type_info = nullptr;
        if (Ort::Status status{ort_api_->KernelInfo_GetInputTypeInfo(kernel_info_, inputIndex, &type_info)}; !status.IsOK()) {
            return false;
        }
        bool valid = (type_info != nullptr);
        if (type_info != nullptr) ort_api_->ReleaseTypeInfo(type_info);
        return valid;
    }

    return false;
}

bool AbiSafeShapeInferenceContext::IsOutputValid(uint32_t outputIndex) const noexcept {
    if (ort_api_ == nullptr) return false;

    // Plan-time injection: valid iff within the node's output slot count.
    if (injected_output_count_ >= 0) {
        return outputIndex < static_cast<uint32_t>(injected_output_count_);
    }

    if (kernel_info_ == nullptr) return false;
    OrtTypeInfo* type_info = nullptr;
    if (Ort::Status status{ort_api_->KernelInfo_GetOutputTypeInfo(kernel_info_, outputIndex, &type_info)}; !status.IsOK()) {
        return false;
    }
    bool valid = (type_info != nullptr);
    if (type_info != nullptr) ort_api_->ReleaseTypeInfo(type_info);
    return valid;
}

HRESULT AbiSafeShapeInferenceContext::GetInputEdgeDescription(
    uint32_t inputIndex,
    MLOperatorEdgeDescription* edgeDescription) const noexcept {

    if (edgeDescription == nullptr) return E_POINTER;
    if (ort_api_ == nullptr) return E_FAIL;
    // Note: kernel_context_ can be nullptr at session init - we'll fall back to kernel_info_ below

    OrtTypeInfo* type_info = nullptr;

    // Try runtime context first (if available)
    if (kernel_context_ != nullptr) {
        const OrtValue* input_value = nullptr;
        if (Ort::Status status{ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &input_value)}; status.IsOK() && input_value != nullptr) {
            Ort::Status type_status{ort_api_->GetTypeInfo(input_value, &type_info)};
            if (!type_status.IsOK()) {
                type_info = nullptr;
            }
        }
    }

    // Fall back to kernel_info if runtime didn't work or isn't available
    if (type_info == nullptr && kernel_info_ != nullptr && ort_api_->KernelInfo_GetInputTypeInfo) {
        if (Ort::Status status{ort_api_->KernelInfo_GetInputTypeInfo(kernel_info_, inputIndex, &type_info)}; !status.IsOK()) {
            return E_INVALIDARG;
        }
    }

    if (type_info == nullptr) {
        return E_INVALIDARG;
    }

    // We have type_info from either runtime or kernel_info
    ONNXType onnx_type;
    if (Ort::Status status{ort_api_->GetOnnxTypeFromTypeInfo(type_info, &onnx_type)}; !status.IsOK()) {
        ort_api_->ReleaseTypeInfo(type_info);
        return E_FAIL;
    }

    if (onnx_type == ONNX_TYPE_TENSOR) {
        edgeDescription->edgeType = MLOperatorEdgeType::Tensor;
        const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
        if (Ort::Status status{ort_api_->CastTypeInfoToTensorInfo(type_info, &tensor_info)}; status.IsOK() && tensor_info != nullptr) {
            ONNXTensorElementDataType elem_type;
            ort_api_->GetTensorElementType(tensor_info, &elem_type);
            edgeDescription->tensorDataType = static_cast<MLOperatorTensorDataType>(elem_type);
        }
    } else {
        edgeDescription->edgeType = MLOperatorEdgeType::Undefined;
    }

    ort_api_->ReleaseTypeInfo(type_info);
    return S_OK;
}

HRESULT AbiSafeShapeInferenceContext::GetInputTensorDimensionCount(
    uint32_t inputIndex,
    uint32_t* dimensionCount) const noexcept {

    if (dimensionCount == nullptr) {
        return E_POINTER;
    }
    if (ort_api_ == nullptr) {
        return E_FAIL;
    }

    // Plan-time injection: fixpoint-resolved shape wins over the stale declared VI.
    if (injected_input_shapes_ != nullptr && inputIndex < injected_input_shapes_->size()) {
        const auto& slot = (*injected_input_shapes_)[inputIndex];
        if (slot.has_value()) {
            *dimensionCount = static_cast<uint32_t>(slot->size());
            return S_OK;
        }
    }

    // Note: kernel_context_ can be nullptr at session init - we'll fall back to kernel_info_ below

    // Try to get runtime tensor first (only if kernel_context_ is available)
    const OrtValue* input_value = nullptr;
    if (kernel_context_ != nullptr) {
        Ort::Status status{ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &input_value)};
        if (!status.IsOK()) {
            input_value = nullptr;
        }
    }
    if (input_value != nullptr) {
        // Runtime tensor available
        OrtTensorTypeAndShapeInfo* shape_info = nullptr;
        if (Ort::Status status{ort_api_->GetTensorTypeAndShape(input_value, &shape_info)}; status.IsOK()) {
            size_t dim_count = 0;
            ort_api_->GetDimensionsCount(shape_info, &dim_count);
            *dimensionCount = static_cast<uint32_t>(dim_count);
            ort_api_->ReleaseTensorTypeAndShapeInfo(shape_info);
            return S_OK;
        }
    }

    // Fall back to graph shape from kernel_info (for initializers/constants)
    if (kernel_info_ != nullptr && ort_api_->KernelInfo_GetInputTypeInfo) {
        OrtTypeInfo* type_info = nullptr;
        OrtStatus* type_status = ort_api_->KernelInfo_GetInputTypeInfo(kernel_info_, inputIndex, &type_info);
        Ort::Status status{type_status};
        if (status.IsOK() && type_info != nullptr) {
            const OrtTensorTypeAndShapeInfo* shape_info = nullptr;
            Ort::Status cast_status{ort_api_->CastTypeInfoToTensorInfo(type_info, &shape_info)};
            if (cast_status.IsOK() && shape_info != nullptr) {
                size_t dim_count = 0;
                ort_api_->GetDimensionsCount(shape_info, &dim_count);
                *dimensionCount = static_cast<uint32_t>(dim_count);
                ort_api_->ReleaseTypeInfo(type_info);
                return S_OK;
            }
            ort_api_->ReleaseTypeInfo(type_info);
        } else {
            if (type_info) ort_api_->ReleaseTypeInfo(type_info);
        }
    }

    return E_INVALIDARG;
}

HRESULT AbiSafeShapeInferenceContext::GetInputTensorShape(
    uint32_t inputIndex,
    uint32_t dimensionCount,
    uint32_t* dimensions) const noexcept {

    if (dimensions == nullptr && dimensionCount > 0) {
        return E_POINTER;
    }
    if (ort_api_ == nullptr) {
        return E_FAIL;
    }

    // Plan-time injection: fixpoint-resolved shape wins over the stale declared VI.
    if (injected_input_shapes_ != nullptr && inputIndex < injected_input_shapes_->size()) {
        const auto& slot = (*injected_input_shapes_)[inputIndex];
        if (slot.has_value()) {
            if (dimensionCount != static_cast<uint32_t>(slot->size())) return E_INVALIDARG;
            for (size_t i = 0; i < slot->size(); ++i) {
                dimensions[i] = static_cast<uint32_t>((*slot)[i]);
            }
            return S_OK;
        }
    }

    // Prefer runtime shape when available (mirrors GetInputTensorDimensionCount behavior)
    const OrtValue* input_value = nullptr;
    if (kernel_context_ != nullptr) {
        Ort::Status status{ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &input_value)};
        if (!status.IsOK()) {
            input_value = nullptr;
        }
    }
    if (input_value != nullptr) {
        OrtTensorTypeAndShapeInfo* shape_info = nullptr;
        if (Ort::Status status{ort_api_->GetTensorTypeAndShape(input_value, &shape_info)}; status.IsOK()) {
            size_t dim_count = 0;
            ort_api_->GetDimensionsCount(shape_info, &dim_count);
            if (dimensionCount == static_cast<uint32_t>(dim_count)) {
                std::vector<int64_t> dims(dim_count);
                ort_api_->GetDimensions(shape_info, dims.data(), dim_count);
                ort_api_->ReleaseTensorTypeAndShapeInfo(shape_info);
                for (size_t i = 0; i < dim_count; ++i) {
                    dimensions[i] = static_cast<uint32_t>(dims[i]);
                }
                return S_OK;
            }
            ort_api_->ReleaseTensorTypeAndShapeInfo(shape_info);
        }
    }

    // Fall back to graph shape from kernel_info (for initializers/constants at session init)
    if (kernel_info_ != nullptr && ort_api_->KernelInfo_GetInputTypeInfo) {
        OrtTypeInfo* type_info = nullptr;
        if (Ort::Status status{ort_api_->KernelInfo_GetInputTypeInfo(kernel_info_, inputIndex, &type_info)}; status.IsOK() && type_info != nullptr) {
            const OrtTensorTypeAndShapeInfo* shape_info = nullptr;
            if (Ort::Status cast_status{ort_api_->CastTypeInfoToTensorInfo(type_info, &shape_info)}; cast_status.IsOK() && shape_info != nullptr) {
                size_t dim_count = 0;
                ort_api_->GetDimensionsCount(shape_info, &dim_count);
                if (dimensionCount == static_cast<uint32_t>(dim_count)) {
                    std::vector<int64_t> dims(dim_count);
                    ort_api_->GetDimensions(shape_info, dims.data(), dim_count);
                    ort_api_->ReleaseTypeInfo(type_info);
                    for (size_t i = 0; i < dim_count; ++i) {
                        dimensions[i] = static_cast<uint32_t>(dims[i]);
                    }
                    return S_OK;
                }
            }
            ort_api_->ReleaseTypeInfo(type_info);
        }
    }

    return E_INVALIDARG;
}

HRESULT AbiSafeShapeInferenceContext::SetOutputTensorShape(
    uint32_t outputIndex,
    uint32_t dimensionCount,
    const uint32_t* dimensions) noexcept {
    if (!dimensions && dimensionCount > 0) return E_POINTER;

    // Resize vector if needed
    if (outputIndex >= inferred_output_shapes_.size()) {
        inferred_output_shapes_.resize(outputIndex + 1);
    }

    // Store the inferred shape. Use make_optional so an empty vector (scalar/0-dim) is
    // distinguishable from nullopt (never set).
    inferred_output_shapes_[outputIndex] = std::make_optional(
        std::vector<uint32_t>(dimensions, dimensions + dimensionCount));

    return S_OK;
}

HRESULT AbiSafeShapeInferenceContext::GetConstantInputTensor(
    uint32_t inputIndex,
    IMLOperatorTensor** tensor) const noexcept {

    if (!tensor) return E_POINTER;
    *tensor = nullptr;

    if (!ort_api_) return E_FAIL;
    // Note: kernel_context_ can be nullptr at session init - we'll fall back to kernel_info_ below

    // Check if already cached
    auto it = constant_tensor_cache_.find(inputIndex);
    if (it != constant_tensor_cache_.end()) {
        *tensor = it->second.Get();
        (*tensor)->AddRef();

        return S_OK;
    }

    // Plan-time path: serve constant inputs from the injected initializer map (slot ->
    // OrtValue from m_graphInitializerMap). A slot not present means the input is not a
    // known constant here — return S_OK/nullptr (the inferrer falls back to attributes).
    if (injected_constants_ != nullptr) {
        auto cit = injected_constants_->find(inputIndex);
        if (cit == injected_constants_->end() || cit->second == nullptr) {
            *tensor = nullptr;
            return S_OK;
        }
        auto abi_tensor = Microsoft::WRL::Make<AbiSafeTensor>(cit->second, ort_api_, execution_provider_, false);
        constant_tensor_cache_[inputIndex] = abi_tensor;
        *tensor = abi_tensor.Get();
        (*tensor)->AddRef();
        return S_OK;
    }

    const OrtValue* input_value = nullptr;

    // Try runtime context first (if available)
    if (kernel_context_ != nullptr) {
        Ort::Status status{ort_api_->KernelContext_GetInput(kernel_context_, inputIndex, &input_value)};
        DML_PERF_LOG("[ABI_SAFE] ShapeCtx::GetConstantInput[", inputIndex, "]: ctx_status=",
            status.IsOK() ? "OK" : "ERR", "  value=", (void*)input_value, "\n");
        if (!status.IsOK() || input_value == nullptr) {
            input_value = nullptr;
        }
    }

    // Fall back to kernel_info for constant inputs at session init
    if (input_value == nullptr && kernel_info_ != nullptr && ort_api_->KernelInfoGetConstantInput_tensor) {
        // First check if the input index is valid
        uint32_t input_count = GetInputCount();
        if (inputIndex >= input_count) {
            // Input doesn't exist - return S_OK with nullptr (not an error, just not available)
            *tensor = nullptr;
            return S_OK;
        }

        int is_constant = 0;
        if (Ort::Status status{ort_api_->KernelInfoGetConstantInput_tensor(kernel_info_, inputIndex, &is_constant, &input_value)}; !status.IsOK()) {
            // Return S_OK with nullptr rather than error - shape inferencer will handle it
            *tensor = nullptr;
            return S_OK;
        }
        if (is_constant == 0 || input_value == nullptr) {
            // Not a constant input - return S_OK with nullptr to match the original internal OpKernel behavior
            // Shape inferencers will check for nullptr and fall back to attributes
            *tensor = nullptr;
            return S_OK;
        }
    }

    if (!input_value) {
        // Input doesn't exist or couldn't be retrieved - return S_OK with nullptr to match the original internal OpKernel
        *tensor = nullptr;
        return S_OK;
    }

    // Create ABI-safe tensor wrapper (constant CPU tensors, not GPU — is_internal_operator=false)
    auto abi_tensor = Microsoft::WRL::Make<AbiSafeTensor>(input_value, ort_api_, execution_provider_, false);
    constant_tensor_cache_[inputIndex] = abi_tensor;

    *tensor = abi_tensor.Get();
    (*tensor)->AddRef();

    return S_OK;
}

HRESULT AbiSafeShapeInferenceContext::TryGetConstantInputTensor(
    uint32_t inputIndex,
    IMLOperatorTensor** tensor) const noexcept {
    // Same as GetConstantInputTensor but returns S_FALSE instead of error if not available
    HRESULT hr = GetConstantInputTensor(inputIndex, tensor);
    if (FAILED(hr)) {
        return S_FALSE;
    }
    return hr;
}

HRESULT AbiSafeShapeInferenceContext::GetSequenceInputInfo(
    uint32_t inputIndex,
    uint32_t* inputCount,
    MLOperatorTensorDataType* dataType) const noexcept {
    // Sequence inputs not supported in shape inference context yet
    return E_NOTIMPL;
}

HRESULT AbiSafeShapeInferenceContext::GetSequenceInputTensorDimensionCount(
    uint32_t inputIndex,
    uint32_t sequenceIndex,
    uint32_t* dimensionCount) const noexcept {
    // Sequence inputs not supported in shape inference context yet
    return E_NOTIMPL;
}

HRESULT AbiSafeShapeInferenceContext::GetSequenceInputTensorShape(
    uint32_t inputIndex,
    uint32_t sequenceIndex,
    uint32_t dimensionCount,
    uint32_t* dimensions) const noexcept {
    // Sequence inputs not supported in shape inference context yet
    return E_NOTIMPL;
}

// ============================================================================
// PreFetchedTensorAttrWrapper
// ============================================================================

PreFetchedTensorAttrWrapper::PreFetchedTensorAttrWrapper(
    MLOperatorTensorDataType data_type,
    std::vector<uint32_t> shape,
    std::vector<std::byte> raw_bytes)
    : data_type_(data_type)
    , shape_(std::move(shape))
    , raw_bytes_(std::move(raw_bytes)) {}

uint32_t PreFetchedTensorAttrWrapper::GetDimensionCount() const noexcept {
    return static_cast<uint32_t>(shape_.size());
}

HRESULT PreFetchedTensorAttrWrapper::GetShape(uint32_t dim_count, uint32_t* dims) const noexcept {
    if (!dims || dim_count != static_cast<uint32_t>(shape_.size())) return E_INVALIDARG;
    memcpy(dims, shape_.data(), dim_count * sizeof(uint32_t));
    return S_OK;
}

MLOperatorTensorDataType PreFetchedTensorAttrWrapper::GetTensorDataType() const noexcept {
    return data_type_;
}

bool PreFetchedTensorAttrWrapper::IsCpuData() const noexcept { return true; }
bool PreFetchedTensorAttrWrapper::IsDataInterface() const noexcept { return false; }

void* PreFetchedTensorAttrWrapper::GetData() noexcept {
    return raw_bytes_.data();
}

void PreFetchedTensorAttrWrapper::GetDataInterface(IUnknown** dataInterface) noexcept {
    if (dataInterface) *dataInterface = nullptr;
}

// ============================================================================
// AbiSafeKernelCreationContext - IMLOperatorKernelCreationContext
// ============================================================================

AbiSafeKernelCreationContext::AbiSafeKernelCreationContext(
    const OrtKernelInfo* kernel_info,
    const OrtApi* ort_api,
    const AttributeMap* default_attributes,
    const std::vector<uint32_t>* required_constant_cpu_inputs,
    const PluginDmlExecutionProviderImpl* execution_provider,
    std::unordered_map<uint32_t, Microsoft::WRL::ComPtr<IMLOperatorTensor>>&& constant_tensors,
    OrtKernelContext* runtime_context,
    const char* operator_name,
    bool is_internal_operator,
    bool requires_input_shapes_at_creation,
    std::unordered_map<std::string, PreFetchedTensorAttr> tensor_attribute_cache,
    const EdgeShapes* input_shapes_override,
    bool requires_output_shapes_at_creation)
    : kernel_info_(kernel_info)
    , ort_api_(ort_api)
    , default_attributes_(default_attributes)
    , required_constant_cpu_inputs_(required_constant_cpu_inputs)
    , execution_provider_(execution_provider)
    , constant_tensors_(std::move(constant_tensors))
    , runtime_context_(runtime_context)
    , operator_name_(operator_name)
    , is_internal_operator_(is_internal_operator)
    , requires_input_shapes_at_creation_(requires_input_shapes_at_creation)
    , requires_output_shapes_at_creation_(requires_output_shapes_at_creation)
    , tensor_attribute_cache_(std::move(tensor_attribute_cache))
    , input_shapes_override_(input_shapes_override)
{
    // Call GetABIExecutionInterfaceAndInvalidateState exactly once here, matching the
    // PluginOpKernelInfoWrapper constructor pattern. GetExecutionInterface then returns
    // the cached object. Calling this function on every GetExecutionInterface() invocation
    // causes repeated GPU resource state invalidations, producing corrupted output.
    if (execution_provider_) {
        auto* provider = const_cast<PluginDmlExecutionProviderImpl*>(execution_provider_);
        Microsoft::WRL::ComPtr<IWinmlExecutionProvider> winml_provider;
        if (SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(&winml_provider)))) {
            winml_provider->GetABIExecutionInterfaceAndInvalidateState(
                is_internal_operator_, abi_execution_object_.ReleaseAndGetAddressOf());
        } else {
            // Fallback: QI for IUnknown to avoid ambiguous base conversion from multiply-inherited class.
            provider->QueryInterface(IID_PPV_ARGS(&abi_execution_object_));
        }
    }
}

uint32_t AbiSafeKernelCreationContext::GetInputCount() const noexcept {
    size_t count = 0;
    OrtStatus* status = ort_api_->KernelInfo_GetInputCount(kernel_info_, &count);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return 0;
    }
    return static_cast<uint32_t>(count);
}

uint32_t AbiSafeKernelCreationContext::GetOutputCount() const noexcept {
    size_t count = 0;
    OrtStatus* status = ort_api_->KernelInfo_GetOutputCount(kernel_info_, &count);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return 0;
    }
    return static_cast<uint32_t>(count);
}

bool AbiSafeKernelCreationContext::IsInputValid(uint32_t inputIndex) const noexcept {
    // Mirror OpNodeInfoWrapper::IsInputValid: index in range AND type info is non-null.
    // Optional inputs that are absent have no type info and must return false.
    size_t count = 0;
    OrtStatus* status = ort_api_->KernelInfo_GetInputCount(kernel_info_, &count);
    if (status) { ort_api_->ReleaseStatus(status); return false; }
    if (inputIndex >= count) return false;

    OrtTypeInfo* type_info = nullptr;
    status = ort_api_->KernelInfo_GetInputTypeInfo(kernel_info_, inputIndex, &type_info);
    if (status) { ort_api_->ReleaseStatus(status); return false; }
    bool valid = (type_info != nullptr);
    if (type_info) ort_api_->ReleaseTypeInfo(type_info);
    return valid;
}

bool AbiSafeKernelCreationContext::IsOutputValid(uint32_t outputIndex) const noexcept {
    // Mirror OpNodeInfoWrapper::IsOutputValid: index in range AND type info is non-null.
    size_t count = 0;
    OrtStatus* status = ort_api_->KernelInfo_GetOutputCount(kernel_info_, &count);
    if (status) { ort_api_->ReleaseStatus(status); return false; }
    if (outputIndex >= count) return false;

    OrtTypeInfo* type_info = nullptr;
    status = ort_api_->KernelInfo_GetOutputTypeInfo(kernel_info_, outputIndex, &type_info);
    if (status) { ort_api_->ReleaseStatus(status); return false; }
    bool valid = (type_info != nullptr);
    if (type_info) ort_api_->ReleaseTypeInfo(type_info);
    return valid;
}

HRESULT AbiSafeKernelCreationContext::GetInputEdgeDescription(uint32_t inputIndex, MLOperatorEdgeDescription* edgeDesc) const noexcept {
    if (!edgeDesc) {
        return E_POINTER;
    }

    OrtTypeInfo* type_info = nullptr;
    OrtStatus* status = ort_api_->KernelInfo_GetInputTypeInfo(kernel_info_, inputIndex, &type_info);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    // Determine the edge type (tensor, sequence, etc.)
    ONNXType onnx_type = ONNX_TYPE_UNKNOWN;
    status = ort_api_->GetOnnxTypeFromTypeInfo(type_info, &onnx_type);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (onnx_type == ONNX_TYPE_TENSOR) {
        edgeDesc->edgeType = MLOperatorEdgeType::Tensor;

        // Get tensor data type
        const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
        status = ort_api_->CastTypeInfoToTensorInfo(type_info, &tensor_info);
        if (status) {
            ort_api_->ReleaseTypeInfo(type_info);
            ort_api_->ReleaseStatus(status);
            return E_FAIL;
        }

        ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        status = ort_api_->GetTensorElementType(tensor_info, &elem_type);
        if (status) {
            ort_api_->ReleaseTypeInfo(type_info);
            ort_api_->ReleaseStatus(status);
            return E_FAIL;
        }

        // Convert ONNXTensorElementDataType to MLOperatorTensorDataType
        edgeDesc->tensorDataType = ConvertToMLOperatorTensorDataType(elem_type);
    }
    else if (onnx_type == ONNX_TYPE_SEQUENCE) {
        edgeDesc->edgeType = MLOperatorEdgeType::SequenceTensor;
        // TODO: Get sequence element type if needed
        edgeDesc->tensorDataType = MLOperatorTensorDataType::Undefined;
    }
    else {
        edgeDesc->edgeType = MLOperatorEdgeType::Undefined;
        edgeDesc->tensorDataType = MLOperatorTensorDataType::Undefined;
    }

    ort_api_->ReleaseTypeInfo(type_info);
    return S_OK;
}

HRESULT AbiSafeKernelCreationContext::GetOutputEdgeDescription(uint32_t outputIndex, MLOperatorEdgeDescription* edgeDesc) const noexcept {
    if (!edgeDesc) return E_POINTER;

    OrtTypeInfo* type_info = nullptr;
    OrtStatus* status = ort_api_->KernelInfo_GetOutputTypeInfo(kernel_info_, outputIndex, &type_info);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    // Determine the edge type (tensor, sequence, etc.)
    ONNXType onnx_type = ONNX_TYPE_UNKNOWN;
    status = ort_api_->GetOnnxTypeFromTypeInfo(type_info, &onnx_type);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (onnx_type == ONNX_TYPE_TENSOR) {
        edgeDesc->edgeType = MLOperatorEdgeType::Tensor;

        // Get tensor data type
        const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
        status = ort_api_->CastTypeInfoToTensorInfo(type_info, &tensor_info);
        if (status) {
            ort_api_->ReleaseTypeInfo(type_info);
            ort_api_->ReleaseStatus(status);
            return E_FAIL;
        }

        ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        status = ort_api_->GetTensorElementType(tensor_info, &elem_type);
        if (status) {
            ort_api_->ReleaseTypeInfo(type_info);
            ort_api_->ReleaseStatus(status);
            return E_FAIL;
        }

        // Convert ONNXTensorElementDataType to MLOperatorTensorDataType
        edgeDesc->tensorDataType = ConvertToMLOperatorTensorDataType(elem_type);
    }
    else if (onnx_type == ONNX_TYPE_SEQUENCE) {
        edgeDesc->edgeType = MLOperatorEdgeType::SequenceTensor;
        // TODO: Get sequence element type if needed
        edgeDesc->tensorDataType = MLOperatorTensorDataType::Undefined;
    }
    else {
        edgeDesc->edgeType = MLOperatorEdgeType::Undefined;
        edgeDesc->tensorDataType = MLOperatorTensorDataType::Undefined;
    }

    ort_api_->ReleaseTypeInfo(type_info);
    return S_OK;
}

bool AbiSafeKernelCreationContext::HasTensorShapeDescription() const noexcept {
    // Mirror old OpKernelInfoWrapper::HasTensorShapeDescription() = m_allowInputShapeQuery
    // which is a static flag from kernel registration, NOT a dynamic shape check.
    // At lazy-init (Compute time) with runtime_context_, shapes are always available.
    if (runtime_context_) {
        return true;
    }
    return requires_input_shapes_at_creation_;
}

HRESULT AbiSafeKernelCreationContext::GetTensorShapeDescription(IMLOperatorTensorShapeDescription** shapeInfo) const noexcept {
    if (!shapeInfo) {
        return E_POINTER;
    }

    *shapeInfo = nullptr;

    if (!HasTensorShapeDescription()) {
        // No static shape description available at creation time. Report failure so the operator
        // defers shape-dependent work to Compute, where runtime shapes are known.
        return E_FAIL;
    }

    // If shapes are available, return this object as the shape description interface
    Microsoft::WRL::ComPtr<IMLOperatorTensorShapeDescription> ret = const_cast<AbiSafeKernelCreationContext*>(this);
    *shapeInfo = ret.Detach();
    return S_OK;
}

HRESULT AbiSafeKernelCreationContext::GetInputTensorDimensionCount(uint32_t inputIndex, uint32_t* dimensionCount) const noexcept {
    if (!dimensionCount) {
        return E_POINTER;
    }

    // Use captured runtime shapes (mirrors old plugin's m_inputShapesOverride → OpNodeInfoWrapper behavior)
    if (input_shapes_override_) {
        if (inputIndex >= static_cast<uint32_t>(input_shapes_override_->EdgeCount())) {
            return E_INVALIDARG;
        }
        *dimensionCount = static_cast<uint32_t>(input_shapes_override_->GetShape(inputIndex).size());
        return S_OK;
    }

    // Fall back to graph shape information
    OrtTypeInfo* type_info = nullptr;
    OrtStatus* status = ort_api_->KernelInfo_GetInputTypeInfo(kernel_info_, inputIndex, &type_info);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
    status = ort_api_->CastTypeInfoToTensorInfo(type_info, &tensor_info);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    size_t dim_count = 0;
    status = ort_api_->GetDimensionsCount(tensor_info, &dim_count);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    *dimensionCount = static_cast<uint32_t>(dim_count);
    ort_api_->ReleaseTypeInfo(type_info);
    return S_OK;
}

HRESULT AbiSafeKernelCreationContext::GetInputTensorShape(uint32_t inputIndex, uint32_t dimensionCount, uint32_t* dimensions) const noexcept {
    if (!dimensions && dimensionCount > 0) {
        return E_POINTER;
    }

    // Use captured runtime input shapes (mirrors old plugin's m_inputShapesOverride → OpNodeInfoWrapper behavior)
    if (input_shapes_override_) {
        if (inputIndex >= static_cast<uint32_t>(input_shapes_override_->EdgeCount())) {
            return E_INVALIDARG;
        }
        const auto& shape = input_shapes_override_->GetShape(inputIndex);
        if (dimensionCount != static_cast<uint32_t>(shape.size())) {
            return E_INVALIDARG;
        }
        for (uint32_t i = 0; i < dimensionCount; ++i) {
            dimensions[i] = shape[i];
        }
        return S_OK;
    }

    // Otherwise get from KernelInfo (may have dynamic dimensions)
    OrtTypeInfo* type_info = nullptr;
    OrtStatus* status = ort_api_->KernelInfo_GetInputTypeInfo(kernel_info_, inputIndex, &type_info);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
    status = ort_api_->CastTypeInfoToTensorInfo(type_info, &tensor_info);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    size_t dim_count = 0;
    status = ort_api_->GetDimensionsCount(tensor_info, &dim_count);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (dimensionCount != static_cast<uint32_t>(dim_count)) {
        ort_api_->ReleaseTypeInfo(type_info);
        return E_INVALIDARG;
    }

    std::vector<int64_t> dims(dim_count);
    status = ort_api_->GetDimensions(tensor_info, dims.data(), dim_count);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    // Convert int64_t to uint32_t
    // If we encounter dynamic dimensions here, it's a logic error - HasTensorShapeDescription should have returned false
    for (size_t i = 0; i < dim_count; ++i) {
        if (dims[i] < 0) {
            // This should never happen - HasTensorShapeDescription should prevent this
            ort_api_->ReleaseTypeInfo(type_info);
            return E_UNEXPECTED;
        }
        dimensions[i] = static_cast<uint32_t>(dims[i]);
    }

    ort_api_->ReleaseTypeInfo(type_info);
    return S_OK;
}

bool AbiSafeKernelCreationContext::HasOutputShapeDescription() const noexcept {
    // Mirrors OpKernelInfoWrapper::HasOutputShapeDescription() = m_allowOutputShapeQuery.
    // True whenever a shape inferrer was registered (requiresOutputShapesAtCreation), even if it
    // produced no shapes — scalar outputs cause EdgeShapes::IsUnused() to suppress SetOutputTensorShape,
    // leaving precomputed_output_shapes_ empty. Without this flag, CreateTensorDescFromOutput would
    // return an invalid TensorDesc for scalar operators.
    return requires_output_shapes_at_creation_ || !precomputed_output_shapes_.empty();
}

HRESULT AbiSafeKernelCreationContext::GetOutputTensorDimensionCount(uint32_t outputIndex, uint32_t* dimensionCount) const noexcept {
    if (!dimensionCount) {
        return E_POINTER;
    }

    // PRIORITY 1: Check precomputed shapes from shape inferrer
    // These take precedence over graph shapes when available.
    // has_value() distinguishes "explicitly set as scalar" (empty vector) from "never set" (nullopt).
    if (outputIndex < precomputed_output_shapes_.size() && precomputed_output_shapes_[outputIndex].has_value()) {
        *dimensionCount = static_cast<uint32_t>(precomputed_output_shapes_[outputIndex]->size());
        return S_OK;
    }

    // PRIORITY 2: Fall back to graph shape information
    OrtTypeInfo* type_info = nullptr;
    OrtStatus* status = ort_api_->KernelInfo_GetOutputTypeInfo(kernel_info_, outputIndex, &type_info);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
    status = ort_api_->CastTypeInfoToTensorInfo(type_info, &tensor_info);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    size_t dim_count = 0;
    status = ort_api_->GetDimensionsCount(tensor_info, &dim_count);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    *dimensionCount = static_cast<uint32_t>(dim_count);
    ort_api_->ReleaseTypeInfo(type_info);
    return S_OK;
}

HRESULT AbiSafeKernelCreationContext::GetOutputTensorShape(uint32_t outputIndex, uint32_t dimensionCount, uint32_t* dimensions) const noexcept {
    if (!dimensions && dimensionCount > 0) {
        return E_POINTER;
    }

    // Use pre-computed output shapes from shape inferrer if available.
    // This mirrors PluginOpKernelInfoWrapper::GetOutputTensorShape which returns m_inferredOutputShapes directly.
    // has_value() distinguishes "explicitly set as scalar" (empty vector) from "never set" (nullopt).
    if (outputIndex < precomputed_output_shapes_.size() && precomputed_output_shapes_[outputIndex].has_value()) {
        const auto& precomputed_shape = *precomputed_output_shapes_[outputIndex];
        if (precomputed_shape.size() == dimensionCount) {
            for (uint32_t i = 0; i < dimensionCount; ++i) {
                dimensions[i] = precomputed_shape[i];
            }
            return S_OK;
        }
    }

    // Fall back to kernel info (for static shapes or when runtime context not available)
    OrtTypeInfo* type_info = nullptr;
    OrtStatus* status = ort_api_->KernelInfo_GetOutputTypeInfo(kernel_info_, outputIndex, &type_info);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
    status = ort_api_->CastTypeInfoToTensorInfo(type_info, &tensor_info);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    size_t dim_count = 0;
    status = ort_api_->GetDimensionsCount(tensor_info, &dim_count);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    if (dimensionCount != static_cast<uint32_t>(dim_count)) {
        ort_api_->ReleaseTypeInfo(type_info);
        return E_INVALIDARG;
    }

    std::vector<int64_t> dims(dim_count);
    status = ort_api_->GetDimensions(tensor_info, dims.data(), dim_count);
    if (status) {
        ort_api_->ReleaseTypeInfo(type_info);
        ort_api_->ReleaseStatus(status);
        return E_FAIL;
    }

    // Convert int64_t to uint32_t
    // If we encounter dynamic dimensions here, it's a logic error
    // - If runtime_context is available, the PRIMARY APPROACH above should have handled it
    // - If runtime_context is not available, HasTensorShapeDescription should have returned false
    for (size_t i = 0; i < dim_count; ++i) {
        if (dims[i] < 0) {
            // This should never happen
            ort_api_->ReleaseTypeInfo(type_info);
            return E_UNEXPECTED;
        }
        dimensions[i] = static_cast<uint32_t>(dims[i]);
    }

    ort_api_->ReleaseTypeInfo(type_info);
    return S_OK;
}

void AbiSafeKernelCreationContext::GetExecutionInterface(IUnknown** executionInterface) const noexcept {
    if (!executionInterface) return;
    abi_execution_object_.CopyTo(executionInterface);
}

HRESULT AbiSafeKernelCreationContext::GetAttribute(
    const char* name,
    MLOperatorAttributeType type,
    uint32_t elementCount,
    size_t elementByteSize,
    void* value) const noexcept {
    if (!name || !value) return E_POINTER;

    OrtStatus* status = nullptr;

    switch (type) {
        case MLOperatorAttributeType::Float:
            if (elementCount == 1 && elementByteSize == sizeof(float)) {
                status = ort_api_->KernelInfoGetAttribute_float(kernel_info_, name, static_cast<float*>(value));
            }
            break;

        case MLOperatorAttributeType::FloatArray:
            {
                // Array of floats - C API uses size_t*
                size_t count = elementCount;
                status = ort_api_->KernelInfoGetAttributeArray_float(kernel_info_, name, static_cast<float*>(value), &count);
            }
            break;

        case MLOperatorAttributeType::Int:
            if (elementCount == 1 && elementByteSize == sizeof(int64_t)) {
                status = ort_api_->KernelInfoGetAttribute_int64(kernel_info_, name, static_cast<int64_t*>(value));
            }
            break;

        case MLOperatorAttributeType::IntArray:
            {
                // Array of int64s - C API uses size_t*
                size_t count = elementCount;
                status = ort_api_->KernelInfoGetAttributeArray_int64(kernel_info_, name, static_cast<int64_t*>(value), &count);
            }
            break;

        case MLOperatorAttributeType::String:
            if (elementCount == 1) {
                // Single string - C API uses size_t*
                size_t size = elementByteSize;
                status = ort_api_->KernelInfoGetAttribute_string(kernel_info_, name, static_cast<char*>(value), &size);
            }
            break;

        case MLOperatorAttributeType::StringArray:
            // String arrays not directly supported in C API
            return E_NOTIMPL;

        default:
            // Tensor and other unsupported types
            return E_NOTIMPL;
    }

    if (status) {
        ort_api_->ReleaseStatus(status);
        // Attribute absent from node — mirror OpNodeInfoWrapper behavior and check registered defaults.
        if (default_attributes_) {
            auto it = default_attributes_->find(name);
            if (it != default_attributes_->end()) {
                it->second.GetAttribute(type, elementCount, elementByteSize, value);
                return S_OK;
            }
        }
        return E_FAIL;
    }

    return S_OK;
}

// String-array node attributes can't be read via the ORT C API KernelInfo. They are captured at
// GetCapability keyed by node name (see dml_ep.cc) and served from the EP here. Returns nullptr if
// absent (then the caller falls back to the normal paths).
static const std::vector<std::string>* LookupNodeStringArrayAttr(
    const PluginDmlExecutionProviderImpl* ep,
    const OrtKernelInfo* kernel_info,
    const OrtApi* ort_api,
    const char* attr_name) {
    if (!ep || !kernel_info || !ort_api || !attr_name) return nullptr;
    size_t size = 0;
    if (OrtStatus* st = ort_api->KernelInfo_GetNodeName(kernel_info, nullptr, &size)) {
        ort_api->ReleaseStatus(st);
        return nullptr;
    }
    if (size == 0) return nullptr;
    std::string node(size, '\0');
    if (OrtStatus* st = ort_api->KernelInfo_GetNodeName(kernel_info, node.data(), &size)) {
        ort_api->ReleaseStatus(st);
        return nullptr;
    }
    node.resize(std::strlen(node.c_str()));  // drop padding/null terminator
    return ep->GetNodeStringArrayAttr(node, attr_name);
}

HRESULT AbiSafeKernelCreationContext::GetAttributeElementCount(
    const char* name,
    MLOperatorAttributeType type,
    uint32_t* elementCount) const noexcept {

    if (!name || !elementCount) return E_POINTER;

    // Initialize to 0 (attribute not found)
    *elementCount = 0;

    OrtStatus* status = nullptr;

    switch (type) {
        case MLOperatorAttributeType::Float: {
            float dummy;
            status = ort_api_->KernelInfoGetAttribute_float(kernel_info_, name, &dummy);
            if (status == nullptr) {
                *elementCount = 1;
            } else {
                ort_api_->ReleaseStatus(status);
            }
            break;
        }

        case MLOperatorAttributeType::FloatArray: {
            // Query with null to get count
            size_t count = 0;
            status = ort_api_->KernelInfoGetAttributeArray_float(kernel_info_, name, nullptr, &count);
            if (status == nullptr) {
                *elementCount = static_cast<uint32_t>(count);
            } else {
                ort_api_->ReleaseStatus(status);
            }
            break;
        }

        case MLOperatorAttributeType::Int: {
            int64_t dummy;
            status = ort_api_->KernelInfoGetAttribute_int64(kernel_info_, name, &dummy);
            if (status == nullptr) {
                *elementCount = 1;
            } else {
                ort_api_->ReleaseStatus(status);
            }
            break;
        }

        case MLOperatorAttributeType::IntArray: {
            // Query with null to get count
            size_t count = 0;
            status = ort_api_->KernelInfoGetAttributeArray_int64(kernel_info_, name, nullptr, &count);
            if (status == nullptr) {
                *elementCount = static_cast<uint32_t>(count);
            } else {
                ort_api_->ReleaseStatus(status);
            }
            break;
        }

        case MLOperatorAttributeType::String: {
            size_t size = 0;
            status = ort_api_->KernelInfoGetAttribute_string(kernel_info_, name, nullptr, &size);
            if (status == nullptr) {
                *elementCount = 1; // Single string
            } else {
                ort_api_->ReleaseStatus(status);
            }
            break;
        }

        case MLOperatorAttributeType::StringArray:
            // String arrays can't be read via the ORT C API — serve from the EP's captured map,
            // else fall through to default_attributes_.
            if (auto* v = LookupNodeStringArrayAttr(execution_provider_, kernel_info_, ort_api_, name)) {
                *elementCount = static_cast<uint32_t>(v->size());
                return S_OK;
            }
            break;

        default:
            if (type == MLOperatorAttributeTypeTensor) {
                // ORT C API has no tensor attribute accessor; serve from pre-fetched cache
                if (tensor_attribute_cache_.count(name)) {
                    *elementCount = 1;
                    return S_OK;
                }
                // Not in cache — attribute absent or not a tensor type
                break;
            }
            return E_INVALIDARG;
    }

    // Look for a value in the kernel's registered defaults if one was not found
    // This also handles string arrays and tensor attributes which can't be queried through ORT C API
    if (*elementCount == 0 && default_attributes_) {
        auto defaultAttr = default_attributes_->find(name);
        if (defaultAttr != default_attributes_->end()) {
            *elementCount = static_cast<uint32_t>(defaultAttr->second.ElementCount());
        }
    }

    return S_OK;
}

HRESULT AbiSafeKernelCreationContext::GetStringAttributeElementLength(
    const char* name,
    uint32_t elementIndex,
    uint32_t* attributeElementByteSize) const noexcept {

    if (!name || !attributeElementByteSize) return E_POINTER;

    // String-array attributes (e.g. RNN "activations") are served from the EP's captured map.
    if (auto* v = LookupNodeStringArrayAttr(execution_provider_, kernel_info_, ort_api_, name)) {
        if (elementIndex < v->size()) {
            *attributeElementByteSize = static_cast<uint32_t>((*v)[elementIndex].size() + 1);
            return S_OK;
        }
    }

    // ORT C API only supports single strings (elementIndex == 0)
    if (elementIndex == 0) {
        size_t size = 0;
        OrtStatus* status = ort_api_->KernelInfoGetAttribute_string(kernel_info_, name, nullptr, &size);
        if (!status) {
            *attributeElementByteSize = static_cast<uint32_t>(size);
            return S_OK;
        }
        ort_api_->ReleaseStatus(status);
    }

    // Fall back to default_attributes_ for string arrays and ORT API failures
    if (!default_attributes_) return E_INVALIDARG;

    auto it = default_attributes_->find(name);
    if (it == default_attributes_->end()) return E_INVALIDARG;

    try {
        const std::string* str = it->second.GetStringAttribute(name, elementIndex);
        if (!str) return E_INVALIDARG;
        *attributeElementByteSize = static_cast<uint32_t>(str->size() + 1);
        return S_OK;
    } catch (...) {
        return E_FAIL;
    }
}

HRESULT AbiSafeKernelCreationContext::GetStringAttributeElement(
    const char* name,
    uint32_t elementIndex,
    uint32_t attributeElementByteSize,
    char* attributeElement) const noexcept {

    if (!name || !attributeElement) return E_POINTER;

    // String-array attributes (e.g. RNN "activations") are served from the EP's captured map.
    if (auto* v = LookupNodeStringArrayAttr(execution_provider_, kernel_info_, ort_api_, name)) {
        if (elementIndex < v->size()) {
            const std::string& s = (*v)[elementIndex];
            if (attributeElementByteSize < s.size() + 1) return E_INVALIDARG;
            strcpy_s(attributeElement, attributeElementByteSize, s.c_str());
            return S_OK;
        }
    }

    // ORT C API only supports single strings (elementIndex == 0)
    if (elementIndex == 0) {
        size_t size = attributeElementByteSize;
        OrtStatus* status = ort_api_->KernelInfoGetAttribute_string(kernel_info_, name, attributeElement, &size);
        if (!status) {
            return S_OK;
        }
        ort_api_->ReleaseStatus(status);
    }

    // Fall back to default_attributes_ for string arrays and ORT API failures
    if (!default_attributes_) return E_INVALIDARG;

    auto it = default_attributes_->find(name);
    if (it == default_attributes_->end()) return E_INVALIDARG;

    try {
        const std::string* str = it->second.GetStringAttribute(name, elementIndex);
        if (!str) return E_INVALIDARG;
        if (attributeElementByteSize < str->size() + 1) return E_INVALIDARG;
        strcpy_s(attributeElement, attributeElementByteSize, str->c_str());
        return S_OK;
    } catch (...) {
        return E_FAIL;
    }
}

HRESULT AbiSafeKernelCreationContext::GetTensorAttribute(
    const char* name,
    IMLOperatorTensor** tensor) const noexcept {
    if (!name || !tensor) return E_POINTER;
    *tensor = nullptr;

    try {
        auto it = tensor_attribute_cache_.find(name);
        if (it == tensor_attribute_cache_.end()) return E_INVALIDARG;
        const auto& cached = it->second;
        auto wrapper = Microsoft::WRL::Make<PreFetchedTensorAttrWrapper>(
            cached.data_type, cached.shape, cached.raw_bytes);
        *tensor = wrapper.Detach();
        return S_OK;
    } catch (...) {
        return E_FAIL;
    }
}

HRESULT AbiSafeKernelCreationContext::GetConstantInputTensor(
    uint32_t inputIndex,
    IMLOperatorTensor** tensor) const noexcept {
    if (!tensor) {
        return E_POINTER;
    }
    *tensor = nullptr;

    // Check if we have a pre-fetched constant tensor (hybrid approach - ABI-safe)
    auto it = constant_tensors_.find(inputIndex);
    if (it != constant_tensors_.end() && it->second) {
        *tensor = it->second.Get();
        (*tensor)->AddRef();  // Caller will release
        return S_OK;
    }

    // Try to fetch from ORT API (for lazy initialization at Compute time)
    if (kernel_info_ && ort_api_ && ort_api_->KernelInfoGetConstantInput_tensor) {

        int is_constant = 0;
        const OrtValue* ort_value = nullptr;
        OrtStatus* status = ort_api_->KernelInfoGetConstantInput_tensor(kernel_info_, inputIndex, &is_constant, &ort_value);

        if (status) {
            ort_api_->ReleaseStatus(status);
        } else {

            if (is_constant && ort_value) {
                auto safe_tensor = Microsoft::WRL::Make<AbiSafeTensor>(ort_value, ort_api_, execution_provider_, false);
                *tensor = safe_tensor.Detach();
                return S_OK;
            }
        }
    }

    // Check if this input is required to be constant - if so, failure to get it is an error
    bool inputRequiredAsConstant = false;
    if (required_constant_cpu_inputs_) {
        inputRequiredAsConstant = std::find(
            required_constant_cpu_inputs_->begin(),
            required_constant_cpu_inputs_->end(),
            inputIndex) != required_constant_cpu_inputs_->end();
    }


    if (inputRequiredAsConstant) {
        return E_FAIL;  // Required constant not available
    }

    return E_INVALIDARG; // Input not a constant
}

HRESULT AbiSafeKernelCreationContext::TryGetConstantInputTensor(
    uint32_t inputIndex,
    IMLOperatorTensor** tensor) const noexcept {

    if (!tensor) {
        return E_POINTER;
    }
    *tensor = nullptr;

    // Use C API to check if input is constant and get the value
    int is_constant = 0;
    const OrtValue* ort_value = nullptr;
    OrtStatus* status = ort_api_->KernelInfoGetConstantInput_tensor(kernel_info_, inputIndex, &is_constant, &ort_value);

    if (status) {
        ort_api_->ReleaseStatus(status);
        // Return S_OK with null tensor to indicate not available (not an error)
        return S_OK;
    }

    if (!is_constant || !ort_value) {
        // Check if this input is required to be constant
        bool inputRequiredAsConstant = false;
        if (required_constant_cpu_inputs_) {
            inputRequiredAsConstant = std::find(
                required_constant_cpu_inputs_->begin(),
                required_constant_cpu_inputs_->end(),
                inputIndex) != required_constant_cpu_inputs_->end();
        }

        // This shouldn't happen since kernel creation is deferred when required constants are missing
        if (inputRequiredAsConstant) {
            return E_UNEXPECTED;
        }

        // Not a constant input - return S_OK with null tensor (OK for optional inputs)
        return S_OK;
    }

    // Wrap the OrtValue in an AbiSafeTensor (constant CPU initializer — is_internal_operator=false)
    auto safe_tensor = Microsoft::WRL::Make<AbiSafeTensor>(ort_value, ort_api_, execution_provider_, false);
    *tensor = safe_tensor.Detach();

    return S_OK;
}

// IMLOperatorKernelCreationContextNodeWrapperPrivate - Node name methods using C API
uint32_t AbiSafeKernelCreationContext::GetUtf8NameBufferSizeInBytes() const noexcept {
    if (!kernel_info_ || !ort_api_) return 1;

    // Query the size needed for the node name (including null terminator)
    size_t size = 0;
    OrtStatus* status = ort_api_->KernelInfo_GetNodeName(kernel_info_, nullptr, &size);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return 1;
    }

    return static_cast<uint32_t>(size);
}

HRESULT AbiSafeKernelCreationContext::GetUtf8Name(uint32_t bufferSizeInBytes, char* outputName) const noexcept {
    if (bufferSizeInBytes == 0) {
        return E_INVALIDARG;
    }

    if (!outputName || !kernel_info_ || !ort_api_) {
        if (outputName && bufferSizeInBytes > 0) {
            outputName[0] = '\0';
        }
        return outputName ? S_OK : E_POINTER;
    }

    size_t size = bufferSizeInBytes;
    OrtStatus* status = ort_api_->KernelInfo_GetNodeName(kernel_info_, outputName, &size);
    if (status) {
        ort_api_->ReleaseStatus(status);
        // On error, write empty string
        outputName[0] = '\0';
        return S_OK; // Match original behavior - don't fail, just return empty
    }

    return S_OK;
}

uint32_t AbiSafeKernelCreationContext::GetWideNameBufferSizeInBytes() const noexcept {
    if (!kernel_info_ || !ort_api_) {
        return sizeof(wchar_t); // Just null terminator
    }

    // Get UTF-8 name size first
    uint32_t utf8Size = GetUtf8NameBufferSizeInBytes();
    if (utf8Size <= 1) {
        return sizeof(wchar_t); // Empty name, just null terminator
    }

    // Get the actual UTF-8 name
    std::vector<char> utf8Name(utf8Size);
    size_t size = utf8Size;
    OrtStatus* status = ort_api_->KernelInfo_GetNodeName(kernel_info_, utf8Name.data(), &size);
    if (status) {
        ort_api_->ReleaseStatus(status);
        return sizeof(wchar_t);
    }

    // Calculate required wide char buffer size
    int requiredSizeInChars = MultiByteToWideChar(CP_UTF8, 0, utf8Name.data(), static_cast<int>(utf8Size - 1), nullptr, 0);
    if (requiredSizeInChars <= 0) {
        return sizeof(wchar_t);
    }

    // Include null terminator
    return static_cast<uint32_t>((requiredSizeInChars + 1) * sizeof(wchar_t));
}

HRESULT AbiSafeKernelCreationContext::GetWideName(uint32_t bufferSizeInBytes, wchar_t* outputName) const noexcept {
    // Buffer needs to be large enough to at least hold a null terminator
    if (bufferSizeInBytes < sizeof(wchar_t)) {
        return E_INVALIDARG;
    }

    if (!outputName || !kernel_info_ || !ort_api_) {
        if (outputName) {
            outputName[0] = L'\0';
        }
        return outputName ? S_OK : E_POINTER;
    }

    // Get UTF-8 name
    uint32_t utf8Size = GetUtf8NameBufferSizeInBytes();
    std::vector<char> utf8Name(utf8Size);
    size_t size = utf8Size;
    OrtStatus* status = ort_api_->KernelInfo_GetNodeName(kernel_info_, utf8Name.data(), &size);
    if (status || utf8Size <= 1) {
        if (status) ort_api_->ReleaseStatus(status);
        outputName[0] = L'\0';
        return S_OK;
    }

    // Convert to wide char
    uint32_t bufferSizeInChars = bufferSizeInBytes / sizeof(wchar_t);
    int charsCopiedIfSucceeded = MultiByteToWideChar(
        CP_UTF8, 0,
        utf8Name.data(), static_cast<int>(utf8Size - 1), // Don't include null terminator in source
        outputName, bufferSizeInChars
    );

    if (charsCopiedIfSucceeded > 0) {
        // Write null terminator at the end of copied chars
        outputName[charsCopiedIfSucceeded] = L'\0';
        return S_OK;
    }

    // Error occurred
    DWORD lastError = GetLastError();
    if (lastError == ERROR_INSUFFICIENT_BUFFER) {
        // Buffer too small - truncate and add null terminator
        outputName[bufferSizeInChars - 1] = L'\0';
        return S_OK;
    }

    // Other error
    outputName[0] = L'\0';
    return E_FAIL;
}

HRESULT AbiSafeKernelCreationContext::GetExecutionProvider(IUnknown** executionProvider) const noexcept {
    if (!executionProvider) return E_POINTER;
    *executionProvider = nullptr;

    if (!execution_provider_) {
        return S_OK; // No execution provider, return nullptr
    }

    // PluginDmlExecutionProviderImpl implements IWinmlExecutionProvider
    // Query for it and return
    return const_cast<PluginDmlExecutionProviderImpl*>(execution_provider_)->QueryInterface(
        __uuidof(IWinmlExecutionProvider),
        reinterpret_cast<void**>(executionProvider)
    );
}

// ============================================================================
// Kernel Creation and Execution - Pure C API, NO UNSAFE CASTS!
// ============================================================================

// Returns true if all dimensions of an OrtValue's shape are concrete (>= 0).
static bool TensorValueHasConcreteDims(const OrtApi* api, const OrtValue* value) {
    OrtTensorTypeAndShapeInfo* tsi = nullptr;
    OrtStatus* s = api->GetTensorTypeAndShape(const_cast<OrtValue*>(value), &tsi);
    if (s || !tsi) { if (s) api->ReleaseStatus(s); return false; }

    size_t dim_count = 0;
    s = api->GetDimensionsCount(tsi, &dim_count);
    if (s) { api->ReleaseTensorTypeAndShapeInfo(tsi); api->ReleaseStatus(s); return false; }

    std::vector<int64_t> dims(dim_count);
    if (dim_count > 0) {
        s = api->GetDimensions(tsi, dims.data(), dim_count);
        if (s) { api->ReleaseTensorTypeAndShapeInfo(tsi); api->ReleaseStatus(s); return false; }
        for (int64_t d : dims) {
            if (d < 0) { api->ReleaseTensorTypeAndShapeInfo(tsi); return false; }
        }
    }

    api->ReleaseTensorTypeAndShapeInfo(tsi);
    return true;
}

// Returns true when all input tensor shapes are statically known at session-init time.
// Checks proto-level shape via KernelInfo_GetInputTypeInfo; falls back to the materialised
// OrtValue for constant/initializer inputs whose proto shape may be symbolic (e.g. batch=?).
// Returns false only for genuinely non-constant inputs with unresolved shapes, which must
// defer kernel creation to compute time. Mirrors InputTensorShapesDefinedOnNode() from the
// built-in DML EP, which reads the same information directly from the ONNX proto.
static bool AllInputShapesConcreteInProto(const OrtApi* api, const OrtKernelInfo* kernel_info) {
    size_t input_count = 0;
    OrtStatus* s = api->KernelInfo_GetInputCount(kernel_info, &input_count);
    if (s) { api->ReleaseStatus(s); return false; }

    for (size_t i = 0; i < input_count; ++i) {
        OrtTypeInfo* type_info = nullptr;
        s = api->KernelInfo_GetInputTypeInfo(kernel_info, i, &type_info);
        if (s) { api->ReleaseStatus(s); return false; }

        bool proto_shape_concrete = true;

        if (type_info) {
            const OrtTensorTypeAndShapeInfo* tsi = nullptr;
            s = api->CastTypeInfoToTensorInfo(type_info, &tsi);
            if (s) { api->ReleaseTypeInfo(type_info); api->ReleaseStatus(s); return false; }

            if (tsi) {
                size_t dim_count = 0;
                s = api->GetDimensionsCount(tsi, &dim_count);
                if (s) { api->ReleaseTypeInfo(type_info); api->ReleaseStatus(s); return false; }

                // dim_count == 0 is ambiguous: either a confirmed scalar (rank-0, has_shape()==true
                // with 0 dims) or no shape at all (has_shape()==false). The C API cannot distinguish
                // these, so treat it as not concrete and fall through to the constant-input check.
                // Genuine scalar constants pass via TensorValueHasConcreteDims; inputs with no proto
                // shape correctly return false and defer to lazy init. This matches
                // InputTensorShapesDefinedOnNode which checks has_shape() directly on the proto.
                if (dim_count == 0) {
                    proto_shape_concrete = false;
                } else {
                    std::vector<int64_t> dims(dim_count);
                    s = api->GetDimensions(tsi, dims.data(), dim_count);
                    if (s) { api->ReleaseTypeInfo(type_info); api->ReleaseStatus(s); return false; }
                    for (int64_t d : dims) {
                        if (d < 0) { proto_shape_concrete = false; break; }
                    }

                    if (proto_shape_concrete) {
                        // Also reject named symbolic dims (e.g. "batch_size")
                        std::vector<const char*> sym_dims(dim_count, nullptr);
                        s = api->GetSymbolicDimensions(tsi, sym_dims.data(), dim_count);
                        if (!s) {
                            for (size_t d = 0; d < dim_count; ++d) {
                                if (sym_dims[d] && sym_dims[d][0] != '\0') {
                                    proto_shape_concrete = false;
                                    break;
                                }
                            }
                        } else {
                            api->ReleaseStatus(s);
                        }
                    }
                }
            }

            api->ReleaseTypeInfo(type_info);
        }

        if (proto_shape_concrete) continue;

        // Proto shape is dynamic/symbolic — check if input is a constant initializer.
        // If so, read the concrete shape from the materialized OrtValue instead.
        int is_constant = 0;
        const OrtValue* constant_value = nullptr;
        s = api->KernelInfoGetConstantInput_tensor(kernel_info, i, &is_constant, &constant_value);
        if (s) { api->ReleaseStatus(s); return false; }

        bool concrete_via_constant = is_constant && constant_value && TensorValueHasConcreteDims(api, constant_value);

        if (concrete_via_constant) {
            continue;  // Shape is concrete via the materialized constant tensor
        }

        return false;  // Genuinely dynamic — must defer to compute time
    }
    return true;
}

OrtStatus* ORT_API_CALL DmlAbiKernel_Create(
    void* kernel_create_state,
    const OrtKernelInfo* kernel_info,
    OrtKernelImpl** kernel_out,
    std::unordered_map<uint32_t, Microsoft::WRL::ComPtr<IMLOperatorTensor>>&& constant_tensors_in
) noexcept {
    if (!kernel_create_state || !kernel_info || !kernel_out) {
        return nullptr;
    }

    try {
        *kernel_out = nullptr;
        auto* state = static_cast<DmlKernelCreationState*>(kernel_create_state);

        // Use pre-fetched constant tensors from caller.
        auto constant_tensors = std::move(constant_tensors_in);

        // Check BEFORE moving whether all required constants were supplied.
        // Matches the original internal OpKernel constructor's immediateCreate condition:
        //   immediateCreate = requiredConstantCpuInputsAvailable
        //                  && (!requiresInputShapesAtCreation || InputTensorShapesDefined())
        // Both must be satisfied for immediate (eager) kernel creation. If any required constant
        // is missing (caller passed empty map because KernelInfoGetConstantInput_tensor returned
        // !isConstant for a computed-constant input), defer to lazy init.
        // Example: TopK v10+ needs K at input 1; if K comes from a preceding op rather than an
        // ONNX initializer, the map is empty and we must defer to Compute time.
        bool required_constants_available = true;
        for (uint32_t idx : state->required_constant_cpu_inputs) {
            if (constant_tensors.find(idx) == constant_tensors.end()) {
                required_constants_available = false;
                break;
            }
        }
        size_t constant_tensors_count = constant_tensors.size();  // capture before move for logging

        auto tensor_attr_cache = FetchAllTensorAttributes(kernel_info, state->ort_api, state->tensor_attribute_names);

        // Create ABI-safe kernel creation context with pre-fetched constants and tensor attrs.
        // NOTE: constant_tensors is moved here — all checks on it must happen BEFORE this line.
        auto creation_context = Microsoft::WRL::Make<AbiSafeKernelCreationContext>(
            kernel_info,
            state->ort_api,
            state->default_attributes,
            &state->required_constant_cpu_inputs,
            state->dml_execution_provider,
            std::move(constant_tensors),
            nullptr,  // No runtime context yet
            state->operator_name,
            state->is_internal_operator,
            state->requires_input_shapes_at_creation,
            std::move(tensor_attr_cache),
            nullptr,  // input_shapes_override
            state->requires_output_shapes_at_creation
        );

        // Use the conservative proto-based shape check to decide whether to create the kernel
        // immediately or defer to Compute time (matching old-version InputTensorShapesDefinedOnNode).
        bool shapes_available = AllInputShapesConcreteInProto(state->ort_api, kernel_info);
        // Defer to lazy init when EITHER condition is unmet (mirrors immediateCreate logic):
        //   (a) shapes required at creation but not yet concrete (dynamic input shapes), OR
        //   (b) required constants not all supplied — will be fetched at first Compute via
        //       KernelContext_GetInput (runtime execution frame, covers computed-constant inputs).
        bool needs_lazy_init = !required_constants_available
                             || (state->requires_input_shapes_at_creation && !shapes_available);

        DML_PERF_LOG("[ABI_SAFE] DmlAbiKernel_Create: op=", state->operator_name ? state->operator_name : "?",
            "  requires_input_shapes=", state->requires_input_shapes_at_creation,
            "  shapes_available=", shapes_available,
            "  required_constants_available=", required_constants_available,
            "  needs_lazy_init=", needs_lazy_init,
            "  constant_tensors_passed=", constant_tensors_count, "\n");

        // Create the DML operator kernel using the factory (unless lazy init needed)
        Microsoft::WRL::ComPtr<IMLOperatorKernel> ml_kernel;

        if (!needs_lazy_init) {
            // Run shape inferrer only when the operator requires output shapes at creation.
            // Matches the original internal OpKernel: InferAndVerifyOutputSizes is called only when requiresOutputShapesAtCreation.
            // shapes_available must also be true (implied when needs_lazy_init=false and shapes were required,
            // but check explicitly in case requiresInputShapesAtCreation=false).
            if (state->shape_inferrer && state->requires_output_shapes_at_creation && shapes_available) {
                // Since needs_lazy_init=false, required_constants_available=true by construction (Gap 1 fix).
                // Re-check here for safety and to mirror the original internal OpKernel's pre-inference constant check.
                bool required_constants_available = true;

                for (uint32_t inputIndex : state->required_constant_cpu_inputs) {
                    int is_constant = 0;
                    const OrtValue* const_value = nullptr;
                    OrtStatus* status = state->ort_api->KernelInfoGetConstantInput_tensor(
                        kernel_info, inputIndex, &is_constant, &const_value);

                    if (status || !is_constant) {
                        // Required constant input is not available
                        required_constants_available = false;

                        if (status) state->ort_api->ReleaseStatus(status);
                        break;
                    }
                    if (status) state->ort_api->ReleaseStatus(status);
                }

                if (required_constants_available) {

                    auto shape_inference_context = Microsoft::WRL::Make<AbiSafeShapeInferenceContext>(
                        nullptr,  // No runtime kernel_context at session init
                        state->ort_api,
                        state->default_attributes,
                        state->dml_execution_provider,
                        kernel_info
                    );


                Microsoft::WRL::ComPtr<IMLOperatorShapeInferenceContext> shape_context_interface;
                HRESULT shape_hr = shape_inference_context.As(&shape_context_interface);

                if (SUCCEEDED(shape_hr)) {
                    shape_hr = state->shape_inferrer->InferOutputShapes(shape_context_interface.Get());

                    if (SUCCEEDED(shape_hr)) {
                        creation_context->SetPrecomputedOutputShapes(shape_inference_context->GetInferredOutputShapes());
                    } else {
                        // Matches the original internal OpKernel: InferAndVerifyOutputSizes throws on failure when
                        // requiresOutputShapesAtCreation=true. Fail here rather than proceeding with
                        // no output shapes, which would produce incorrect tensor allocations.
                        return state->ort_api->CreateStatus(ORT_FAIL,
                            fmt::format("Eager shape inference failed with HR=0x{:08X} for {}",
                                (unsigned)shape_hr, state->operator_name ? state->operator_name : "unknown").c_str());
                    }
                } else {
                }
                } // if required_constants_available
            }

            Microsoft::WRL::ComPtr<IMLOperatorKernelCreationContext> context_interface;
            HRESULT hr = creation_context.As(&context_interface);
            if (FAILED(hr)) {
                return state->ort_api->CreateStatus(ORT_FAIL, "Failed to query IMLOperatorKernelCreationContext interface");
            }

            hr = state->kernel_factory->CreateKernel(context_interface.Get(), &ml_kernel);

        DML_PERF_LOG("[ABI_SAFE] eager CreateKernel: op=", state->operator_name ? state->operator_name : "?",
            "  HR=", Hex(hr), "  kernel=", (void*)ml_kernel.Get(), "\n");

            if (FAILED(hr) || !ml_kernel) {
                return state->ort_api->CreateStatus(ORT_FAIL,
                    fmt::format("ABI-safe kernel creation failed with HR=0x{:08X} for {}",
                        (unsigned)hr, state->operator_name ? state->operator_name : "unknown").c_str());
            }
        }

        // Allocate memory for OrtKernelImpl + DmlAbiKernel
        size_t total_size = sizeof(OrtKernelImpl) + sizeof(DmlAbiKernel);
        void* memory = ::operator new(total_size, std::nothrow);
        if (!memory) {
            return state->ort_api->CreateStatus(ORT_FAIL, "Failed to allocate kernel memory");
        }

        // Construct OrtKernelImpl
        OrtKernelImpl* impl = new (memory) OrtKernelImpl();
        impl->ort_version_supported = NegotiatedOrtApiVersion();
        impl->flags = 0;
        impl->Compute = DmlAbiKernel_Compute;
        impl->Release = DmlAbiKernel_Release;
        impl->PrePackWeight = nullptr;
        impl->SetSharedPrePackedWeight = nullptr;

        // Construct DmlAbiKernel immediately after OrtKernelImpl
        DmlAbiKernel* abi_kernel = new (reinterpret_cast<char*>(memory) + sizeof(OrtKernelImpl)) DmlAbiKernel();
        abi_kernel->ml_operator_kernel = std::move(ml_kernel);
        abi_kernel->ort_api = state->ort_api;
        abi_kernel->dml_execution_provider = state->dml_execution_provider;
        abi_kernel->is_internal_operator = state->is_internal_operator;
        abi_kernel->ep_name = state->ep_name;
        abi_kernel->requires_input_shapes_at_creation = state->requires_input_shapes_at_creation;
        abi_kernel->requires_output_shapes_at_creation = state->requires_output_shapes_at_creation;
        abi_kernel->operator_name = state->operator_name ? state->operator_name : "Unknown";
#ifdef DML_PERF_PROFILE
        abi_kernel->perf = std::make_unique<DmlAbiKernelPerfCounters>();
#endif

        // Store shape inferrer and related data for runtime shape inference
        abi_kernel->shape_inferrer = state->shape_inferrer;
        abi_kernel->required_constant_cpu_inputs = state->required_constant_cpu_inputs;
        abi_kernel->default_attributes = state->default_attributes;
        abi_kernel->tensor_attribute_names = state->tensor_attribute_names;

        // Build the per-input "is a graph constant/initializer" mask so the per-Compute
        // shape-change guard can skip re-reading inputs whose shape is frozen for the session.
        // KernelInfoGetConstantInput_tensor reports is_constant=1 for graph initializers (any
        // model). Query it per input once here; on any API error, default that slot to
        // non-constant (we re-read it — correct, just not optimized).
        {
            const OrtApi* kc_ort_api = state->ort_api;
            size_t ki_input_count = 0;
            if (kc_ort_api->KernelInfo_GetInputCount &&
                kc_ort_api->KernelInfo_GetInputCount(kernel_info, &ki_input_count) == nullptr) {
                abi_kernel->input_is_constant.assign(ki_input_count, false);
                if (kc_ort_api->KernelInfoGetConstantInput_tensor) {
                    for (size_t i = 0; i < ki_input_count; ++i) {
                        int is_constant = 0;
                        const OrtValue* cval = nullptr;
                        OrtStatus* st = kc_ort_api->KernelInfoGetConstantInput_tensor(
                            kernel_info, i, &is_constant, &cval);
                        if (st) { kc_ort_api->ReleaseStatus(st); continue; }
                        abi_kernel->input_is_constant[i] = (is_constant != 0);
                    }
                }
            }
        }

        // Store lazy initialization state
        abi_kernel->needs_lazy_init = needs_lazy_init;
        if (needs_lazy_init) {
            abi_kernel->kernel_factory = state->kernel_factory;
            abi_kernel->kernel_info = kernel_info;  // Store for lazy init (ORT manages lifetime)
        }

        // Store winml_provider for resource transitions and QueueReference after each Compute call.
        if (state->dml_execution_provider) {
            auto* provider = const_cast<PluginDmlExecutionProviderImpl*>(state->dml_execution_provider);
            provider->QueryInterface(IID_PPV_ARGS(&abi_kernel->winml_provider));
        }

        // QueueReference after eager kernel creation, matching the original internal OpKernel constructor:
        //   if (m_winmlProvider) { m_winmlProvider->QueueReference(m_kernel.Get()); }
        // This ensures any GPU work recorded during CreateKernel (e.g. DML operator compilation or
        // initialization dispatches) is kept alive until the GPU has finished with it.
        // Only for eagerly-created kernels — lazy-init kernels call QueueReference in DmlAbiKernel_Compute.
        if (!needs_lazy_init && abi_kernel->winml_provider && abi_kernel->ml_operator_kernel) {
            abi_kernel->winml_provider->QueueReference(abi_kernel->ml_operator_kernel.Get());
        }

        // Store inferred output shapes for use during Compute.
        // Mirror old version: m_inferredOutputShapes is only populated when requiresOutputShapesAtCreation
        // (i.e., a shape inferrer exists). HasOutputShapeDescription() returns true only in that case.
        // Using HasTensorShapeDescription() here was wrong: it populates inferred_output_shapes with
        // static graph shapes for ops without a shape inferrer, causing GetOutputTensor to allocate
        // output tensors with wrong sizes at Compute time (old version passes nullptr for outputShapes
        // in that case, forcing the kernel to call GetOutputTensor with explicit runtime dims).
        uint32_t output_count = creation_context->GetOutputCount();
        abi_kernel->inferred_output_shapes.resize(output_count);  // all nullopt by default
        for (uint32_t i = 0; i < output_count; ++i) {
            if (creation_context->HasOutputShapeDescription()) {
                uint32_t dim_count = 0;
                HRESULT hr = creation_context->GetOutputTensorDimensionCount(i, &dim_count);
                if (SUCCEEDED(hr)) {
                    std::vector<uint32_t> shape(dim_count);
                    if (dim_count == 0 || SUCCEEDED(creation_context->GetOutputTensorShape(i, dim_count, shape.data()))) {
                        abi_kernel->inferred_output_shapes[i] = std::make_optional(std::move(shape));
                    }
                }
            }
        }

        // Snapshot constants passed into eager kernel creation for shape-change detection at
        // compute time. Matches the original internal OpKernel::FillConstantInputs called during the
        // immediate-create path in the constructor. Without this, shape-change recreation in
        // DmlAbiKernel_Compute would have no baseline to compare against and no constants to
        // pass to the recreated kernel for operators like Pad whose pads are not visible via
        // KernelInfoGetConstantInput_tensor or KernelContext_GetInput at compute time.
        if (!needs_lazy_init && !constant_tensors.empty()) {
            size_t input_count = 0;
            state->ort_api->KernelInfo_GetInputCount(kernel_info, &input_count);
            abi_kernel->constant_input_tensor_contents.resize(input_count, TensorContent{});
            for (const auto& kv : constant_tensors) {
                if (kv.first < input_count && kv.second) {
                    abi_kernel->constant_input_tensor_contents[kv.first] =
                        SnapshotConstantInput(kv.second.Get());
                }
            }
        }

        // Note: required-constant-cpu-inputs are consumed as CPU VALUES at kernel construction
        // (via GetConstantInputTensor, mirroring ORT's OnnxTensorWrapper) and are excluded from
        // DML binding by each operator's kernelInputIndices. They are never bound as GPU tensors
        // at dispatch — verified: ORT's per-op path never uploads them (no CreateCommittedResource
        // in its Operators/ path) and the plugin shares ORT's operator registry and kernelInputIndices.
        // So no GPU upload is needed here; doing it created committed resources that were never bound.

        *kernel_out = impl;
        return nullptr;

    } catch (const std::exception& e) {
        auto* state = static_cast<DmlKernelCreationState*>(kernel_create_state);
        return state->ort_api->CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
    } catch (...) {
        auto* state = static_cast<DmlKernelCreationState*>(kernel_create_state);
        return state->ort_api->CreateStatus(ORT_RUNTIME_EXCEPTION, "Unknown exception during kernel creation");
    }
}

// Snapshots an IMLOperatorTensor's content (shape, type, raw bytes) into a TensorContent struct.
// The tensor must be a CPU tensor (IsCpuData() == true). Matches the original internal OpKernel::FillConstantInputs.
static TensorContent SnapshotConstantInput(IMLOperatorTensor* tensor) {
    TensorContent content;
    if (!tensor || tensor->IsDataInterface()) {
        // nullptr or GPU tensor — required constant CPU inputs are always CPU tensors,
        // so GPU here means something unexpected; treat as invalid (no snapshot).
        content.isValid = false;
        return content;
    }

    MLOperatorTensor wrapper(tensor);
    content.isValid = true;
    content.shape = wrapper.GetShape();
    content.type = wrapper.GetTensorDataType();
    size_t byte_size = wrapper.GetUnalignedTensorByteSize();
    const auto* src = reinterpret_cast<const std::byte*>(wrapper.GetByteData());
    if (src && byte_size > 0) {
        content.data.assign(src, src + byte_size);
    }
    return content;
}

// Returns true if the current tensor's content differs from the stored snapshot.
// Matches the original internal OpKernel::RequiredCpuInputChanged (tensor overload).
// NOTE: when validity differs (one null, one non-null), returns false (not changed) — intentional.
// This preserves the upstream behavior at MLOperatorAuthorImpl.h:1168 even though it looks unintuitive.
static bool ConstantInputChanged(const TensorContent& last, IMLOperatorTensor* current_tensor) {
    // A GPU tensor cannot be a required constant CPU input; treat it as invalid (not changed).
    bool current_valid = (current_tensor != nullptr && !current_tensor->IsDataInterface());

    if (last.isValid != current_valid) {
        return false;  // mirrors upstream: validity mismatch → treat as unchanged
    }

    if (last.isValid) {
        MLOperatorTensor wrapper(current_tensor);
        if (last.shape != wrapper.GetShape() ||
            last.type != wrapper.GetTensorDataType() ||
            wrapper.GetUnalignedTensorByteSize() != last.data.size() ||
            (memcmp(last.data.data(), wrapper.GetByteData(), last.data.size()) != 0)) {
            return true;
        }
    }

    return false;
}

// Lazy initialization: on the first Compute call, create the real ML operator kernel
// from the concrete runtime input shapes, run the shape inferrer if required, and store
// the created kernel + inferred output shapes + constant snapshot on `kernel`. Returns a
// non-null OrtStatus* on error (to propagate); nullptr on success, after which the caller
// continues to the shape-change / execute path with needs_lazy_init cleared.
static OrtStatus* LazyInitializeKernel(DmlAbiKernel* kernel, OrtKernelContext* context) {
    DMLPERF_CTX(kernel);
    DMLPERF_INC(lazy_inits);

    if (!kernel->kernel_info) {
        return kernel->ort_api->CreateStatus(ORT_FAIL,
            "Lazy initialization failed: kernel_info not stored during creation");
    }

    auto tensor_attr_cache_lazy = FetchAllTensorAttributes(kernel->kernel_info, kernel->ort_api, kernel->tensor_attribute_names);

    // Build runtime input shapes from the actual input tensors.
    // Matches the original internal OpKernel::Compute which calls GetInputShapes(context) and passes
    // &inputShapes as input_shapes_override_ to AbiSafeKernelCreationContext.
    size_t lazy_input_count = 0;
    kernel->ort_api->KernelContext_GetInputCount(context, &lazy_input_count);

    DML_PERF_LOG("[ABI_SAFE] lazy-init triggered: op=", kernel->operator_name,
        "  ctx_input_count=", lazy_input_count, "\n");

    EdgeShapes runtime_input_shapes = ReadInputShapesIntoEdgeShapes(kernel->ort_api, context);

    // Fetch required constant CPU inputs via C API (matches the original internal OpKernel lazy-init flow).
    // Without this, operators like Reshape that need constant inputs at creation time will fail.
    std::unordered_map<uint32_t, Microsoft::WRL::ComPtr<IMLOperatorTensor>> lazy_constant_tensors;
    for (uint32_t input_index : kernel->required_constant_cpu_inputs) {
        int is_constant = 0;
        const OrtValue* constant_value = nullptr;
        OrtStatus* get_status = kernel->ort_api->KernelInfoGetConstantInput_tensor(
            kernel->kernel_info, input_index, &is_constant, &constant_value);
        if (get_status == nullptr && is_constant && constant_value != nullptr) {
            lazy_constant_tensors[input_index] = Microsoft::WRL::Make<AbiSafeTensor>(
                constant_value, kernel->ort_api, kernel->dml_execution_provider);
        } else {
            if (get_status) {
                kernel->ort_api->ReleaseStatus(get_status);
            }
            const OrtValue* runtime_value = nullptr;
            OrtStatus* ctx_status = kernel->ort_api->KernelContext_GetInput(
                context, input_index, &runtime_value);
            if (ctx_status == nullptr && runtime_value != nullptr) {
                lazy_constant_tensors[input_index] = Microsoft::WRL::Make<AbiSafeTensor>(
                    runtime_value, kernel->ort_api, kernel->dml_execution_provider);
            } else if (ctx_status) {
                kernel->ort_api->ReleaseStatus(ctx_status);
            }
        }
    }

    DML_PERF_LOG("[ABI_SAFE] lazy-init constants: op=", kernel->operator_name,
        "  resolved=", lazy_constant_tensors.size(),
        " / ", kernel->required_constant_cpu_inputs.size(), " required\n");

    #ifdef DML_PERF_PROFILE
    // Dump the actual constant tensor data values (e.g. Reshape's target shape in input[1])
    for (auto& [cidx, ctensor] : lazy_constant_tensors) {
        if (!ctensor) {
            continue;
        }
        uint32_t cdim_count = ctensor->GetDimensionCount();
        std::vector<uint32_t> cshape(cdim_count);
        if (cdim_count > 0) {
            ctensor->GetShape(cdim_count, cshape.data());
        }
        auto ctype = ctensor->GetTensorDataType();
        bool is_cpu = ctensor->IsCpuData();
        uint64_t celems = 1;
        for (uint32_t d : cshape) {
            celems *= d;
        }

        std::string vals_str;
        if (is_cpu && ctensor->GetData()) {
            if (ctype == MLOperatorTensorDataType::Int64) {
                auto* p = static_cast<const int64_t*>(ctensor->GetData());
                for (uint64_t vi = 0; vi < std::min(celems, uint64_t(16)); ++vi) {
                    if (vi > 0) {
                        vals_str += ",";
                    }
                    vals_str += std::to_string(p[vi]);
                }
            } else if (ctype == MLOperatorTensorDataType::Int32) {
                auto* p = static_cast<const int32_t*>(ctensor->GetData());
                for (uint64_t vi = 0; vi < std::min(celems, uint64_t(16)); ++vi) {
                    if (vi > 0) {
                        vals_str += ",";
                    }
                    vals_str += std::to_string(p[vi]);
                }
            } else if (ctype == MLOperatorTensorDataType::Float) {
                auto* p = static_cast<const float*>(ctensor->GetData());
                for (uint64_t vi = 0; vi < std::min(celems, uint64_t(16)); ++vi) {
                    if (vi > 0) {
                        vals_str += ",";
                    }
                    vals_str += std::to_string(p[vi]);
                }
            } else {
                vals_str = "<type=" + std::to_string(static_cast<int>(ctype)) + ">";
            }
        } else {
            vals_str = is_cpu ? "<null_data>" : "<gpu_data>";
        }
        DML_PERF_LOG("[ABI_SAFE] lazy-init constant[", cidx, "] data: op=", kernel->operator_name,
            "  values=[", vals_str, "]  elems=", celems, "  cpu=", is_cpu, "\n");
    }
    #endif

    // Snapshot constant tensor contents BEFORE moving lazy_constant_tensors into creation_context.
    // Matches the original internal OpKernel lazy init: FillConstantInputs is called before CreateKernel.
    // The AbiSafeTensor OrtValue* pointers are valid for the duration of this Compute call.
    // After std::move(lazy_constant_tensors), the map is empty and cannot be iterated.
    std::vector<TensorContent> lazy_constant_snapshot(lazy_input_count, TensorContent{});
    for (uint32_t input_index : kernel->required_constant_cpu_inputs) {
        if (input_index >= lazy_input_count) {
            continue;
        }
        auto it = lazy_constant_tensors.find(input_index);
        if (it != lazy_constant_tensors.end() && it->second) {
            lazy_constant_snapshot[input_index] = SnapshotConstantInput(it->second.Get());
        }
    }

    // Required-constant-cpu-inputs are consumed as CPU VALUES at kernel construction and
    // excluded from DML binding via each operator's kernelInputIndices — they are never
    // bound as GPU tensors at dispatch. ORT's per-op path never uploads them and the plugin
    // shares ORT's operator registry, so no GPU upload is needed here. (See the matching
    // note on the eager path.)

    // Create context with runtime shapes from actual input tensors.
    // NOTE: lazy_constant_tensors is moved here — snapshot must happen before this line.
    auto creation_context = Microsoft::WRL::Make<AbiSafeKernelCreationContext>(
        kernel->kernel_info,
        kernel->ort_api,
        kernel->default_attributes,
        &kernel->required_constant_cpu_inputs,
        kernel->dml_execution_provider,
        std::move(lazy_constant_tensors),
        context,
        kernel->operator_name.c_str(),
        kernel->is_internal_operator,
        kernel->requires_input_shapes_at_creation,
        std::move(tensor_attr_cache_lazy),
        &runtime_input_shapes,
        kernel->requires_output_shapes_at_creation
    );

    if (!creation_context->HasTensorShapeDescription()) {
        return kernel->ort_api->CreateStatus(ORT_FAIL,
            "Lazy initialization failed: shapes still unavailable at Compute time");
    }

    // Invoke shape inferrer only when output shapes are required at creation time.
    // Matches the original internal OpKernel: if (m_requiresOutputShapesAtCreation) { InferAndVerifyOutputSizes(...); }
    // When requiresOutputShapesAtCreation=false (e.g. Pad, Resize), the shape inferrer is
    // registered for verification only — do NOT call it here, as required constant inputs may
    // be unavailable to the AbiSafeShapeInferenceContext and will cause null-dereference crashes.
    std::vector<std::optional<std::vector<uint32_t>>> shape_inferrer_outputs;
    if (kernel->shape_inferrer && kernel->requires_output_shapes_at_creation) {

        auto inference_context = Microsoft::WRL::Make<AbiSafeShapeInferenceContext>(
            context,
            kernel->ort_api,
            kernel->default_attributes,
            kernel->dml_execution_provider,
            kernel->kernel_info  // Pass kernel_info for actual node attributes
        );

        HRESULT shape_hr = kernel->shape_inferrer->InferOutputShapes(inference_context.Get());
        if (SUCCEEDED(shape_hr)) {
            shape_inferrer_outputs = inference_context->GetInferredOutputShapes();

            // The shape inferrer may return fewer outputs than the node has
            // (e.g. GetOutputShapeAsInputShapeHelper returns 1 shape for
            // DynamicQuantizeLinear which has 3 outputs).  Pad with shapes
            // from the creation context so all outputs are covered.
            uint32_t total_outputs = creation_context->GetOutputCount();
            if (shape_inferrer_outputs.size() < total_outputs) {
                shape_inferrer_outputs.resize(total_outputs);
                for (uint32_t i = 0; i < total_outputs; ++i) {
                    if (!shape_inferrer_outputs[i].has_value() &&
                        creation_context->HasOutputShapeDescription()) {
                        uint32_t dim_count = 0;
                        if (SUCCEEDED(creation_context->GetOutputTensorDimensionCount(i, &dim_count))) {
                            std::vector<uint32_t> shape(dim_count);
                            if (dim_count == 0 || SUCCEEDED(creation_context->GetOutputTensorShape(i, dim_count, shape.data()))) {
                                shape_inferrer_outputs[i] = std::make_optional(std::move(shape));
                            }
                        }
                    }
                }
            }

            kernel->inferred_output_shapes = shape_inferrer_outputs;
            creation_context->SetPrecomputedOutputShapes(shape_inferrer_outputs);
        }
    }

    Microsoft::WRL::ComPtr<IMLOperatorKernelCreationContext> context_interface;
    HRESULT hr = creation_context.As(&context_interface);
    if (FAILED(hr)) {
        return kernel->ort_api->CreateStatus(ORT_FAIL,
            "Lazy init: Failed to query creation context interface");
    }


    // Create the actual kernel with runtime shapes
    #ifdef DML_PERF_PROFILE
    for (size_t ii = 0; ii < runtime_input_shapes.EdgeCount(); ++ii) {
        const auto& is = runtime_input_shapes.GetShape(ii);
        std::string idims_str;
        for (size_t d = 0; d < is.size(); ++d) {
            if (d > 0) {
                idims_str += ",";
            }
            idims_str += std::to_string(is[d]);
        }
        DML_PERF_LOG("[ABI_SAFE] lazy-init pre-create input[", ii, "]: op=", kernel->operator_name,
            "  shape=[", idims_str, "]\n");
    }
    #endif
    Microsoft::WRL::ComPtr<IMLOperatorKernel> ml_kernel;
    hr = kernel->kernel_factory->CreateKernel(context_interface.Get(), &ml_kernel);

    DML_PERF_LOG("[ABI_SAFE] lazy-init CreateKernel: op=", kernel->operator_name,
        "  HR=", Hex(hr), "  kernel=", (void*)ml_kernel.Get(), "\n");

    if (FAILED(hr) || !ml_kernel) {
        return kernel->ort_api->CreateStatus(ORT_FAIL,
            fmt::format("Lazy kernel creation failed with HR=0x{:08X} for {}",
                (unsigned)hr, kernel->operator_name).c_str());
    }

    // Store the created kernel
    kernel->ml_operator_kernel = std::move(ml_kernel);
    kernel->needs_lazy_init = false;  // Mark as initialized

    DML_PERF_LOG("[ABI_SAFE] lazy-init SUCCESS: op=", kernel->operator_name, "  kernel ready\n");

    kernel->input_shapes_of_kernel_inference = runtime_input_shapes;  // For shape-change detection
    // Seed the reused scratch with the full baseline so constant slots are pre-filled; the
    // hot-path guard then only overwrites non-constant slots in place.
    kernel->shape_check_scratch = runtime_input_shapes;

    // Store the pre-computed constant snapshot for value-change detection on subsequent calls.
    // The snapshot was taken before lazy_constant_tensors was moved into creation_context
    // (AbiSafeTensor OrtValue* pointers are only valid for this Compute call's duration).
    kernel->constant_input_tensor_contents = std::move(lazy_constant_snapshot);

    // Store concrete output shapes (from runtime context) for use during Compute calls
    // This matches the original internal OpKernel behavior: shapes are baked in from first execution
    // Note: DML operators are compiled for specific shapes. If batch size changes, behavior is undefined.
    // This limitation is inherent to the operator, independent of the ABI-safe wrapper.

    // If shape inferrer was invoked, inferred_output_shapes already contains the correct shapes
    // Otherwise, retrieve shapes from the creation context only if a shape inferrer exists.
    // Mirror old version: m_inferredOutputShapes is only populated when requiresOutputShapesAtCreation.
    if (shape_inferrer_outputs.empty()) {
        uint32_t creation_context_output_count = creation_context->GetOutputCount();
        kernel->inferred_output_shapes.resize(creation_context_output_count);  // all nullopt by default
        for (uint32_t i = 0; i < creation_context_output_count; ++i) {
            if (creation_context->HasOutputShapeDescription()) {
                uint32_t dim_count = 0;
                hr = creation_context->GetOutputTensorDimensionCount(i, &dim_count);
                if (SUCCEEDED(hr)) {
                    std::vector<uint32_t> shape(dim_count);
                    if (dim_count == 0 || SUCCEEDED(creation_context->GetOutputTensorShape(i, dim_count, shape.data()))) {
                        kernel->inferred_output_shapes[i] = std::make_optional(std::move(shape));
                    }
                }
            }
        }
    }

    #ifdef DML_PERF_PROFILE
    for (uint32_t si = 0; si < kernel->inferred_output_shapes.size(); ++si) {
        if (kernel->inferred_output_shapes[si].has_value()) {
            const auto& s = *kernel->inferred_output_shapes[si];
            std::string dims_str;
            for (size_t d = 0; d < s.size(); ++d) {
                if (d > 0) {
                    dims_str += ",";
                }
                dims_str += std::to_string(s[d]);
            }
            DML_PERF_LOG("[ABI_SAFE] lazy-init stored output shape: op=", kernel->operator_name,
                "  output[", si, "]=[", dims_str, "]\n");
        } else {
            DML_PERF_LOG("[ABI_SAFE] lazy-init stored output shape: op=", kernel->operator_name,
                "  output[", si, "]=nullopt\n");
        }
    }

    // Also log the runtime input shapes used for this kernel creation
    for (size_t ii = 0; ii < runtime_input_shapes.EdgeCount(); ++ii) {
        const auto& is = runtime_input_shapes.GetShape(ii);
        std::string idims_str;
        for (size_t d = 0; d < is.size(); ++d) {
            if (d > 0) {
                idims_str += ",";
            }
            idims_str += std::to_string(is[d]);
        }
        DML_PERF_LOG("[ABI_SAFE] lazy-init input shape: op=", kernel->operator_name,
            "  input[", ii, "]=[", idims_str, "]\n");
    }
    #endif
    return nullptr;
}

// Shape/constant-change handling: if the kernel was compiled for specific input shapes and
// the current shapes (or required constant-input values) differ, build and run a temporary
// kernel for this one call, then discard it. Sets did_handle=true when it fully serviced the
// Compute via the temporary kernel (caller must return immediately). Returns a non-null
// OrtStatus* on error (to propagate); nullptr otherwise.
static OrtStatus* HandleShapeOrConstantChange(DmlAbiKernel* kernel, OrtKernelContext* context, bool& did_handle) {
    DMLPERF_CTX(kernel);
    DMLPERF_INC(shape_change_checks);
    DMLPERF_T0(shp);
    did_handle = false;
    if (kernel->requires_input_shapes_at_creation &&
        kernel->input_shapes_of_kernel_inference.EdgeCount() > 0 &&
        !kernel->needs_lazy_init) {

        // Refresh only the non-constant input slots in the reused scratch (zero-alloc; skips
        // graph-constant inputs whose shape is frozen for the session). Constant slots keep
        // their seeded baseline value, so `current_shapes` holds the complete current shape
        // set — a correct comparison target AND a complete source for the temp-kernel path.
        RefreshVariableInputShapes(kernel->ort_api, context,
                                   kernel->input_is_constant, kernel->shape_check_scratch);
        EdgeShapes& current_shapes = kernel->shape_check_scratch;

        // Check shapes first (cheap comparison). Only collect constant tensors if shapes
        // changed or constant-change detection is needed. This avoids ~15 C API calls +
        // COM allocations per op when shapes are unchanged (the common case).
        bool shapes_changed = (current_shapes != kernel->input_shapes_of_kernel_inference);

        // Only check constant inputs if shapes are unchanged but constants might have changed,
        // OR if shapes changed (we need constants for the temporary kernel anyway).
        bool required_cpu_inputs_changed = false;
        std::unordered_map<uint32_t, Microsoft::WRL::ComPtr<IMLOperatorTensor>> tmp_constant_tensors;

        // True when the input is a genuine graph initializer (value frozen for the session).
        // KernelInfoGetConstantInput_tensor returns is_constant=0 for computed-constants (shape
        // params produced by an upstream op), so those are NOT treated as frozen and are still
        // re-checked every call.
        auto isFrozenConstant = [&](uint32_t input_index) -> bool {
            return input_index < kernel->input_is_constant.size() &&
                   kernel->input_is_constant[input_index];
        };

        // When skip_frozen is true (the value-change-detection path), frozen-initializer inputs
        // are skipped — their value cannot change, so collecting + comparing them is pure waste.
        // When false (the shapes-changed path building the temp kernel), ALL required constants
        // must be collected.
        auto collectConstantTensors = [&](bool skip_frozen) {
            for (uint32_t input_index : kernel->required_constant_cpu_inputs) {
                if (skip_frozen && isFrozenConstant(input_index)) {
                    continue;
                }
                int is_constant = 0;
                const OrtValue* constant_value = nullptr;
                OrtStatus* get_status = kernel->ort_api->KernelInfoGetConstantInput_tensor(
                    kernel->kernel_info, input_index, &is_constant, &constant_value);
                if (get_status == nullptr && is_constant && constant_value != nullptr) {
                    tmp_constant_tensors[input_index] = Microsoft::WRL::Make<AbiSafeTensor>(
                        constant_value, kernel->ort_api, kernel->dml_execution_provider);
                } else {
                    if (get_status) {
                        kernel->ort_api->ReleaseStatus(get_status);
                    }
                    const OrtValue* runtime_value = nullptr;
                    OrtStatus* ctx_status = kernel->ort_api->KernelContext_GetInput(
                        context, input_index, &runtime_value);
                    if (ctx_status == nullptr && runtime_value != nullptr) {
                        tmp_constant_tensors[input_index] = Microsoft::WRL::Make<AbiSafeTensor>(
                            runtime_value, kernel->ort_api, kernel->dml_execution_provider);
                    } else {
                        if (ctx_status) {
                            kernel->ort_api->ReleaseStatus(ctx_status);
                        }
                        if (input_index < kernel->constant_input_tensor_contents.size() &&
                            kernel->constant_input_tensor_contents[input_index].isValid) {
                            tmp_constant_tensors[input_index] = Microsoft::WRL::Make<SnapshotTensor>(
                                kernel->constant_input_tensor_contents[input_index]);
                        }
                    }
                }
            }
        };

        if (!shapes_changed && !kernel->constant_input_tensor_contents.empty()) {
            // Shapes unchanged — only check whether a NON-frozen constant value changed.
            // Frozen initializers (is_constant=1) can't change, so skip collecting/comparing them.
            collectConstantTensors(/*skip_frozen=*/true);
            for (uint32_t input_index : kernel->required_constant_cpu_inputs) {
                if (isFrozenConstant(input_index)) {
                    continue;
                }
                if (input_index >= kernel->constant_input_tensor_contents.size()) {
                    continue;
                }
                auto it = tmp_constant_tensors.find(input_index);
                IMLOperatorTensor* current_tensor = (it != tmp_constant_tensors.end()) ? it->second.Get() : nullptr;
                if (ConstantInputChanged(kernel->constant_input_tensor_contents[input_index], current_tensor)) {
                    required_cpu_inputs_changed = true;
                    break;
                }
            }
        }

        if (shapes_changed || required_cpu_inputs_changed) {
            // The temp kernel needs ALL required constants (including frozen initializers).
            // The value-change path above may have collected only the non-frozen subset
            // (skip_frozen=true), so (re)collect everything here. collectConstantTensors fills
            // the map by input index, so this backfills frozen entries without duplicating work.
            if (!kernel->required_constant_cpu_inputs.empty()) {
                collectConstantTensors(/*skip_frozen=*/false);
            }
            auto tensor_attr_cache_tmp = FetchAllTensorAttributes(
                kernel->kernel_info, kernel->ort_api, kernel->tensor_attribute_names);

            auto tmp_creation_context = Microsoft::WRL::Make<AbiSafeKernelCreationContext>(
                kernel->kernel_info,
                kernel->ort_api,
                kernel->default_attributes,
                &kernel->required_constant_cpu_inputs,
                kernel->dml_execution_provider,
                std::move(tmp_constant_tensors),
                context,
                kernel->operator_name.c_str(),
                kernel->is_internal_operator,
                kernel->requires_input_shapes_at_creation,
                std::move(tensor_attr_cache_tmp),
                &current_shapes,
                kernel->requires_output_shapes_at_creation
            );

            // Run shape inferrer before CreateKernel only when requiresOutputShapesAtCreation=true.
            // Matches the original internal OpKernel's inferShapesAndCreateKernel: if (m_requiresOutputShapesAtCreation).
            // When false (e.g. Pad), the shape inferrer is for verification only — skip it here.
            std::vector<std::optional<std::vector<uint32_t>>> tmp_output_shapes;
            if (kernel->shape_inferrer && kernel->requires_output_shapes_at_creation) {
                auto tmp_inference_context = Microsoft::WRL::Make<AbiSafeShapeInferenceContext>(
                    context,
                    kernel->ort_api,
                    kernel->default_attributes,
                    kernel->dml_execution_provider,
                    kernel->kernel_info
                );
                HRESULT shape_hr = kernel->shape_inferrer->InferOutputShapes(tmp_inference_context.Get());
                if (SUCCEEDED(shape_hr)) {
                    tmp_output_shapes = tmp_inference_context->GetInferredOutputShapes();
                    tmp_creation_context->SetPrecomputedOutputShapes(tmp_output_shapes);
                }
            }

            Microsoft::WRL::ComPtr<IMLOperatorKernelCreationContext> tmp_context_interface;
            if (FAILED(tmp_creation_context.As(&tmp_context_interface))) {
                return kernel->ort_api->CreateStatus(ORT_FAIL,
                    "Shape-change: failed to query creation context interface");
            }

            Microsoft::WRL::ComPtr<IMLOperatorKernel> tmp_kernel;
            HRESULT tmp_hr = kernel->kernel_factory->CreateKernel(tmp_context_interface.Get(), &tmp_kernel);
            if (FAILED(tmp_hr) || !tmp_kernel) {
                return kernel->ort_api->CreateStatus(ORT_FAIL,
                    "Shape-change: temporary kernel creation failed");
            }

            // Retrieve output shapes from the temporary creation context if not already inferred above.
            if (tmp_output_shapes.empty()) {
                uint32_t tmp_output_count = tmp_creation_context->GetOutputCount();
                tmp_output_shapes.resize(tmp_output_count);  // all nullopt by default
                for (uint32_t i = 0; i < tmp_output_count; ++i) {
                    if (tmp_creation_context->HasOutputShapeDescription()) {
                        uint32_t dim_count = 0;
                        if (SUCCEEDED(tmp_creation_context->GetOutputTensorDimensionCount(i, &dim_count))) {
                            std::vector<uint32_t> shape(dim_count);
                            if (dim_count == 0 || SUCCEEDED(tmp_creation_context->GetOutputTensorShape(i, dim_count, shape.data()))) {
                                tmp_output_shapes[i] = std::make_optional(std::move(shape));
                            }
                        }
                    }
                }
            }

            auto tmp_kernel_context = Microsoft::WRL::Make<AbiSafeKernelContext>(
                context,
                kernel->ort_api,
                kernel->dml_execution_provider,
                kernel->is_internal_operator,
                kernel->ep_name,
                &tmp_output_shapes,
                kernel->shape_inferrer.Get(),
                &kernel->required_constant_cpu_inputs,
                kernel->default_attributes,
                kernel->kernel_info,
                kernel->constant_gpu_resources.empty() ? nullptr : &kernel->constant_gpu_resources
            );

            HRESULT tmp_compute_hr = E_FAIL;
            try {
                tmp_compute_hr = tmp_kernel->Compute(tmp_kernel_context.Get());
            } catch (...) {
                return kernel->ort_api->CreateStatus(ORT_FAIL, "Shape-change: compute exception");
            }

            if (FAILED(tmp_compute_hr)) {
                return kernel->ort_api->CreateStatus(ORT_FAIL, "Shape-change: temporary kernel compute failed");
            }

            if (kernel->winml_provider) {
                kernel->winml_provider->QueueReference(tmp_kernel.Get());
            }
            DMLPERF_INC(shape_changes_detected);
            DMLPERF_ADD(ns_shape_change_check, shp);
            did_handle = true;
            return nullptr;
        }

        DMLPERF_ADD(ns_shape_change_check, shp);
    }
    return nullptr;
}

OrtStatus* ORT_API_CALL DmlAbiKernel_Compute(
    OrtKernelImpl* this_ptr,
    OrtKernelContext* context
) noexcept {
    if (!this_ptr || !context) {
        return nullptr;
    }

    try {
        // Get the DmlAbiKernel from memory layout
        DmlAbiKernel* kernel = GetDmlAbiKernelFromImpl(this_ptr);

        DMLPERF_CTX(kernel);
        DMLPERF_INC(compute_calls);

        // If lazy initialization is needed, create the kernel now with runtime shapes (ABI-safe).
        if (kernel->needs_lazy_init && !kernel->ml_operator_kernel) {
            if (OrtStatus* st = LazyInitializeKernel(kernel, context)) return st;
        }

        // Detect input shape / constant changes between calls. When the current shapes or
        // required constant values differ from what the kernel was compiled for, this runs a
        // temporary kernel for the call and signals did_handle so we return immediately.
        {
            bool did_handle = false;
            if (OrtStatus* st = HandleShapeOrConstantChange(kernel, context, did_handle)) return st;
            if (did_handle) return nullptr;
        }

        // Create ABI-safe kernel context
        // Pass inferred output shapes so output tensors match DirectML's compiled expectations
        // Also pass shape inferrer and related data for runtime shape inference (e.g., Reshape)
        // Pass kernel_info so GetOutputTensor's shape inferrer path reads actual node attributes
        DMLPERF_T0(ctx);
        auto kernel_context = Microsoft::WRL::Make<AbiSafeKernelContext>(
            context,
            kernel->ort_api,
            kernel->dml_execution_provider,
            kernel->is_internal_operator,
            kernel->ep_name,
            &kernel->inferred_output_shapes,
            kernel->shape_inferrer.Get(),
            &kernel->required_constant_cpu_inputs,
            kernel->default_attributes,
            kernel->kernel_info,
            kernel->constant_gpu_resources.empty() ? nullptr : &kernel->constant_gpu_resources
        );
        DMLPERF_ADD(ns_context_construction, ctx);

#ifdef DML_PERF_PROFILE
        // Log all input tensors before Compute — helps detect upstream corruption
        {
            size_t diag_input_count = 0;
            kernel->ort_api->KernelContext_GetInputCount(context, &diag_input_count);
            for (size_t di = 0; di < diag_input_count; ++di) {
                const OrtValue* diag_val = nullptr;
                kernel->ort_api->KernelContext_GetInput(context, di, &diag_val);
                if (!diag_val) {
                    DML_PERF_LOG("[ABI_SAFE] pre-compute input[", di, "]: op=", kernel->operator_name, "  <null>\n");
                    continue;
                }
                OrtTensorTypeAndShapeInfo* diag_si = nullptr;
                kernel->ort_api->GetTensorTypeAndShape(diag_val, &diag_si);
                if (!diag_si) {
                    DML_PERF_LOG("[ABI_SAFE] pre-compute input[", di, "]: op=", kernel->operator_name, "  <no_shape_info>\n");
                    continue;
                }
                size_t diag_dc = 0;
                kernel->ort_api->GetDimensionsCount(diag_si, &diag_dc);
                std::vector<int64_t> diag_dims(diag_dc);
                if (diag_dc > 0) kernel->ort_api->GetDimensions(diag_si, diag_dims.data(), diag_dc);
                ONNXTensorElementDataType diag_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
                kernel->ort_api->GetTensorElementType(diag_si, &diag_dtype);
                kernel->ort_api->ReleaseTensorTypeAndShapeInfo(diag_si);

                std::string diag_shape_str;
                uint64_t diag_elems = 1;
                for (size_t d = 0; d < diag_dc; ++d) {
                    if (d > 0) diag_shape_str += ",";
                    diag_shape_str += std::to_string(diag_dims[d]);
                    diag_elems *= static_cast<uint64_t>(diag_dims[d]);
                }

                void* diag_data = nullptr;
                kernel->ort_api->GetTensorMutableData(const_cast<OrtValue*>(diag_val), &diag_data);

                const OrtMemoryInfo* diag_mem = nullptr;
                kernel->ort_api->GetTensorMemoryInfo(diag_val, &diag_mem);
                const char* diag_mem_name = "?";
                if (diag_mem) kernel->ort_api->MemoryInfoGetName(diag_mem, &diag_mem_name);

                DML_PERF_LOG("[ABI_SAFE] pre-compute input[", di, "]: op=", kernel->operator_name,
                    "  shape=[", diag_shape_str, "]  elems=", diag_elems,
                    "  dtype=", static_cast<int>(diag_dtype),
                    "  data_ptr=", (uintptr_t)diag_data,
                    "  mem=", diag_mem_name, "\n");
            }
        }
#endif

        // Execute the DML operator kernel
        HRESULT hr = E_FAIL;

#ifdef DML_PERF_PROFILE
        bool _is_memcpy_op = (kernel->operator_name == "MemcpyToHost" || kernel->operator_name == "MemcpyFromHost");
        uint64_t _memcpy_t0 = _is_memcpy_op ? PerfNowUs() : 0;
        if (_is_memcpy_op) {
            DML_PERF_LOG("[PERF] ", kernel->operator_name, " ENTER: ", _memcpy_t0, " us\n");
        }
#endif

        DMLPERF_T0(kc);
        try {
            hr = kernel->ml_operator_kernel->Compute(kernel_context.Get());
        } catch (const std::exception& e) {
            DMLPERF_ADD(ns_kernel_compute, kc);
            DML_PERF_LOG("[ABI_SAFE] Compute EXCEPTION: op=", kernel->operator_name, "  what=", e.what(), "\n");
            return kernel->ort_api->CreateStatus(ORT_FAIL,
                fmt::format("DML Compute exception: op={} what={}", kernel->operator_name, e.what()).c_str());
        } catch (...) {
            DMLPERF_ADD(ns_kernel_compute, kc);
            DML_PERF_LOG("[ABI_SAFE] Compute UNKNOWN EXCEPTION: op=", kernel->operator_name, "\n");
            return kernel->ort_api->CreateStatus(ORT_FAIL, "Unknown exception during compute");
        }
        DMLPERF_ADD(ns_kernel_compute, kc);

#ifdef DML_PERF_PROFILE
        if (_is_memcpy_op) {
            uint64_t _memcpy_t1 = PerfNowUs();
            uint64_t _memcpy_delta = _memcpy_t1 - _memcpy_t0;
            DML_PERF_LOG("[PERF] ", kernel->operator_name, " EXIT: ", _memcpy_t1, " us (+", _memcpy_delta, " total)",
                (_memcpy_delta > 1000 ? " *** STALL ***" : ""), "\n");
        }
#endif

        DML_PERF_LOG("[ABI_SAFE] Compute: op=", kernel->operator_name, "  HR=", Hex(static_cast<uint32_t>(hr)), "\n");

        if (FAILED(hr)) {
            return kernel->ort_api->CreateStatus(ORT_FAIL,
                fmt::format("DML operator Compute failed: op={} HR=0x{:08X}",
                    kernel->operator_name, static_cast<unsigned>(hr)).c_str());
        }

        // Keep the kernel alive until scheduled GPU work completes.
        // Matches the original internal OpKernel::Compute which calls m_winmlProvider->QueueReference(m_kernel.Get()).
        if (kernel->winml_provider) {
            kernel->winml_provider->QueueReference(kernel->ml_operator_kernel.Get());
        }

        return nullptr;

    } catch (const std::exception& e) {
        DmlAbiKernel* kernel = GetDmlAbiKernelFromImpl(this_ptr);
        if (kernel && kernel->ort_api) {
            return kernel->ort_api->CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
        }
        return nullptr;
    } catch (...) {
        DmlAbiKernel* kernel = GetDmlAbiKernelFromImpl(this_ptr);
        if (kernel && kernel->ort_api) {
            return kernel->ort_api->CreateStatus(ORT_RUNTIME_EXCEPTION, "Unknown exception during compute");
        }
        return nullptr;
    }
}

void ORT_API_CALL DmlAbiKernel_Release(OrtKernelImpl* this_ptr) noexcept {
    if (!this_ptr) return;

    try {
        // Get the DmlAbiKernel and explicitly destroy it
        DmlAbiKernel* kernel = GetDmlAbiKernelFromImpl(this_ptr);
#ifdef DML_PERF_PROFILE
        PrintKernelPerfCounters(*kernel);
#endif
        kernel->~DmlAbiKernel();

        // Destroy the OrtKernelImpl
        this_ptr->~OrtKernelImpl();

        // Free the memory
        ::operator delete(this_ptr);

    } catch (...) {
        // Cannot throw from Release
    }
}

}  // namespace dml_ep
