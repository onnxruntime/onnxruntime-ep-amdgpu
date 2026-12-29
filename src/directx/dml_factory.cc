// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <DirectML.h>

#include "dml_ep.h"
#include "dml_factory.h"
#include "common/parse_string.h"  // ToInteger (parse ORT "LUID" metadata)
#include "DmlExecutionProvider/ErrorHandling.h"  // ThrowIfDeviceRemovedOrFailed + DIRECTX_DEVICE_REMOVED_MARKER
#include "onnxruntime_env_config_keys.h"  // kOrtEnvAllowVirtualDevices (Track-2 AOT virtual device)

namespace dml_ep {

namespace {

enum class DeviceFilter : uint32_t {
    Any [[maybe_unused]] = 0xffffffff,
    Gpu = 1 << 0,
    Npu = 1 << 1,
};

DeviceFilter operator & (DeviceFilter a, DeviceFilter b) {
    return static_cast<DeviceFilter>(static_cast<unsigned int>(a) & static_cast<unsigned int>(b));
}

enum class PerformancePreference {
    Default [[maybe_unused]] = 0,
    HighPerformance [[maybe_unused]] = 1,
    MinimumPower = 2
};


bool IsHardwareAdapter(IDXCoreAdapter* adapter)
{
    bool is_hardware = false;
    THROW_IF_FAILED(adapter->GetProperty(DXCoreAdapterProperty::IsHardware, &is_hardware));
    return is_hardware;
}

bool IsGPU(IDXCoreAdapter* compute_adapter)
{
    // Only considering hardware adapters
    if (!IsHardwareAdapter(compute_adapter))
    {
        return false;
    }
    return compute_adapter->IsAttributeSupported(DXCORE_ADAPTER_ATTRIBUTE_D3D12_GRAPHICS);
}

bool IsNPU(IDXCoreAdapter* compute_adapter)
{
    // Only considering hardware adapters
    if (!IsHardwareAdapter(compute_adapter))
    {
        return false;
    }
    return !(compute_adapter->IsAttributeSupported(DXCORE_ADAPTER_ATTRIBUTE_D3D12_GRAPHICS));
}

enum class DeviceType { GPU, NPU, BadDevice };

DeviceType FilterAdapterTypeQuery(IDXCoreAdapter* adapter, DeviceFilter filter)
{
    auto allow_gpus = (filter & DeviceFilter::Gpu) == DeviceFilter::Gpu;
    if (IsGPU(adapter) && allow_gpus) {
        return DeviceType::GPU;
    }

    auto allow_npus = (filter & DeviceFilter::Npu) == DeviceFilter::Npu;
    if (IsNPU(adapter) && allow_npus) {
        return DeviceType::NPU;
    }

    return DeviceType::BadDevice;
}

// Struct for holding each adapter
struct AdapterInfo
{
    Microsoft::WRL::ComPtr<IDXCoreAdapter> Adapter;
    DeviceType Type; // GPU or NPU
};

Microsoft::WRL::ComPtr<IDXCoreAdapterList> EnumerateDXCoreAdapters(IDXCoreAdapterFactory* adapter_factory) {
    Microsoft::WRL::ComPtr<IDXCoreAdapterList> adapter_list;

    // TODO: use_dxcore_workload_enumeration should be determined by QI
    // When DXCore APIs are available QI for relevant enumeration interfaces
    constexpr bool use_dxcore_workload_enumeration = false;
    if (!use_dxcore_workload_enumeration)
    {
        THROW_IF_FAILED(adapter_factory->CreateAdapterList(1, &DXCORE_ADAPTER_ATTRIBUTE_D3D12_GENERIC_ML, adapter_list.GetAddressOf()));

        if (adapter_list->GetAdapterCount() == 0)
        {
            THROW_IF_FAILED(adapter_factory->CreateAdapterList(1, &DXCORE_ADAPTER_ATTRIBUTE_D3D12_CORE_COMPUTE, adapter_list.GetAddressOf()));
        }
    }

    return adapter_list;
}

void SortDXCoreAdaptersByPreference(IDXCoreAdapterList* adapter_list, PerformancePreference preference)
{
    if (adapter_list->GetAdapterCount() <= 1)
    {
        return;
    }

    // DML prefers the HighPerformance adapter by default
    std::array<DXCoreAdapterPreference, 1> adapter_list_preferences = {DXCoreAdapterPreference::HighPerformance};

    // If callers specify minimum power change the DXCore sort policy
    // NOTE DXCoreAdapterPrefernce does not apply to mixed adapter lists - only to GPU lists
    if (preference == PerformancePreference::MinimumPower)
    {
        adapter_list_preferences[0] = DXCoreAdapterPreference::MinimumPower;
    }

    THROW_IF_FAILED(adapter_list->Sort(static_cast<uint32_t>(adapter_list_preferences.size()), adapter_list_preferences.data()));
}

std::vector<AdapterInfo> FilterDXCoreAdapters(IDXCoreAdapterList* adapter_list, DeviceFilter filter)
{
    auto adapter_infos = std::vector<AdapterInfo>();
    const uint32_t count = adapter_list->GetAdapterCount();
    for (uint32_t i = 0; i < count; ++i) {
        Microsoft::WRL::ComPtr<IDXCoreAdapter> candidate_adapter;
        THROW_IF_FAILED(adapter_list->GetAdapter(i, candidate_adapter.GetAddressOf()));

        // Add the adapters that are valid based on the device filter (GPU, NPU, or Both)
        auto adapter_type = FilterAdapterTypeQuery(candidate_adapter.Get(), filter);
        if (adapter_type != DeviceType::BadDevice) {
            adapter_infos.push_back(AdapterInfo{candidate_adapter, adapter_type});
        }
    }

    return adapter_infos;
}

void SortHeterogenousDXCoreAdapterList(std::vector<AdapterInfo>& adapter_infos, DeviceFilter filter,
                                              PerformancePreference preference)
{
    if (adapter_infos.size() <= 1)
    {
        return;
    }

    // When considering both GPUs and NPUs sort them by performance preference
    // of Default (Gpus first), HighPerformance (GPUs first), or LowPower (NPUs first)
    auto keep_npus = (filter & DeviceFilter::Npu) == DeviceFilter::Npu;
    auto only_npus = filter == DeviceFilter::Npu;
    if (!keep_npus || only_npus) {
        return;
    }

    struct SortingPolicy {
        // default is false because GPUs are considered higher priority in
        // a mixed adapter environment
        bool npus_first_ = false;

        SortingPolicy(bool npus_first = false) : npus_first_(npus_first) {}

        bool operator()(const AdapterInfo& a, const AdapterInfo& b) {
            return npus_first_ ? a.Type < b.Type : a.Type > b.Type;
        }
    };

    auto npus_first = (preference == PerformancePreference::MinimumPower);
    auto policy = SortingPolicy(npus_first);
    std::sort(adapter_infos.begin(), adapter_infos.end(), policy);
}

D3D12_COMMAND_LIST_TYPE CalculateCommandListType(ID3D12Device* d3d12_device)
{
    // Always use the COMPUTE queue. Define DML_USE_DIRECT_QUEUE at build time to
    // instead mimic ORT's DmlExecutionProvider queue selection (dml_provider_factory.cc
    // CalculateCommandListType).
#ifdef DML_USE_DIRECT_QUEUE
    D3D12_FEATURE_DATA_FEATURE_LEVELS feature_levels = {};

    D3D_FEATURE_LEVEL feature_levels_list[] = {
        D3D_FEATURE_LEVEL_1_0_GENERIC,
        D3D_FEATURE_LEVEL_1_0_CORE,
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_12_0,
        D3D_FEATURE_LEVEL_12_1};

    feature_levels.NumFeatureLevels = ARRAYSIZE(feature_levels_list);
    feature_levels.pFeatureLevelsRequested = feature_levels_list;
    THROW_IF_FAILED(d3d12_device->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &feature_levels, sizeof(feature_levels)));

    // Use the COMPUTE queue only for core/NPU-class devices; every real DX12 GPU
    // uses the DIRECT (3D/graphics) queue.
    auto use_compute_command_list = (feature_levels.MaxSupportedFeatureLevel <= D3D_FEATURE_LEVEL_1_0_CORE);

    if (use_compute_command_list) {
        return D3D12_COMMAND_LIST_TYPE_COMPUTE;
    }

    return D3D12_COMMAND_LIST_TYPE_DIRECT;
#else
    (void)d3d12_device;
    return D3D12_COMMAND_LIST_TYPE_COMPUTE;
#endif
}

// ---- Adapter selection --------------------------------------------------------------------------
// Two inputs decide which adapter the DML device is created on:
//   1. A device explicitly selected by ORT for this EP. ORT passes the chosen OrtHardwareDevice to
//      CreateEp and publishes its adapter LUID (a decimal string under the "LUID" metadata key — the
//      same key and encoding the MIGraphX factory matches). When present it is authoritative and is
//      matched against each DXCore adapter's InstanceLuid.
//   2. Otherwise, a "best GPU" heuristic over the enumerated adapters. DXCore's HighPerformance
//      ordering is only a hint and does not reliably rank the most capable adapter first, so the
//      adapters are ranked by concrete properties instead: discrete over integrated, then dedicated
//      video memory.

bool TryGetAdapterInstanceLuid(IDXCoreAdapter* adapter, LUID& out_luid) {
    return adapter != nullptr &&
        SUCCEEDED(adapter->GetProperty(DXCoreAdapterProperty::InstanceLuid, sizeof(out_luid), &out_luid));
}

bool LuidsEqual(const LUID& a, const LUID& b) {
    return a.LowPart == b.LowPart && a.HighPart == b.HighPart;
}

std::optional<LUID> LuidFromMetadataString(std::string_view luid_str) {
    try {
        const uint64_t value = ToInteger<uint64_t>(luid_str);
        static_assert(sizeof(LUID) == sizeof(uint64_t), "LUID must be 8 bytes to round-trip the metadata value");
        LUID luid{};
        std::memcpy(&luid, &value, sizeof(luid));
        return luid;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

// The adapter LUID ORT selected for this EP, read from the OrtHardwareDevice metadata, if present.
// Any failure (no device, missing/unparseable LUID, metadata accessor error) returns nullopt so the
// caller treats it as "no selection" and uses the heuristic, rather than failing device creation.
std::optional<LUID> GetRequestedAdapterLuid(const OrtHardwareDevice* device) {
    if (device == nullptr) {
        return std::nullopt;
    }
    try {
        Ort::ConstHardwareDevice hw{device};
        const auto metadata = hw.Metadata().GetKeyValuePairs();
        const auto it = metadata.find("LUID");
        if (it == metadata.end()) {
            return std::nullopt;
        }
        return LuidFromMetadataString(it->second);
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

// Ranking key for the "best GPU" heuristic: discrete before integrated, then more dedicated VRAM.
struct AdapterScore {
    int discrete = 0;              // 1 = discrete (not integrated), 0 = integrated
    uint64_t dedicated_vram = 0;   // DedicatedAdapterMemory, bytes
    bool operator<(const AdapterScore& other) const {
        if (discrete != other.discrete) return discrete < other.discrete;
        return dedicated_vram < other.dedicated_vram;
    }
};

AdapterScore ScoreAdapter(IDXCoreAdapter* adapter) {
    AdapterScore score;
    if (adapter == nullptr) {
        return score;
    }
    bool integrated = false;
    if (adapter->IsPropertySupported(DXCoreAdapterProperty::IsIntegrated)) {
        adapter->GetProperty(DXCoreAdapterProperty::IsIntegrated, &integrated);
    }
    score.discrete = integrated ? 0 : 1;
    if (adapter->IsPropertySupported(DXCoreAdapterProperty::DedicatedAdapterMemory)) {
        adapter->GetProperty(DXCoreAdapterProperty::DedicatedAdapterMemory, &score.dedicated_vram);
    }
    return score;
}

// Index of the most preferred adapter in a ranked list (0 for an empty/degenerate list). Ties keep
// the earlier (DXCore-preferred) adapter.
size_t SelectPreferredAdapterIndex(const std::vector<Microsoft::WRL::ComPtr<IDXCoreAdapter>>& adapters) {
    size_t best = 0;
    for (size_t i = 1; i < adapters.size(); ++i) {
        if (ScoreAdapter(adapters[best].Get()) < ScoreAdapter(adapters[i].Get())) {
            best = i;
        }
    }
    return best;
}

}  // namespace

ProviderFactory::ProviderFactory(const ApiPtrs& api_ptrs, std::string_view ep_name, const Ort::Logger& default_logger)
    : OrtEpFactory{NegotiatedOrtApiVersion()},
      ApiPtrs{api_ptrs},
      default_logger_{default_logger},
      ep_name_{ep_name},
      bucketized_buffer_memory_info_{"directML_ep_gpu", OrtMemoryInfoDeviceType_GPU, amd::VendorId,
          0, OrtDeviceMemoryType_DEFAULT, 0, OrtDeviceAllocator},
      cpu_input_allocator_{"directML_ep_cpu", OrtMemoryInfoDeviceType_CPU, amd::VendorId, 0,
          OrtDeviceMemoryType_DEFAULT, 0, OrtDeviceAllocator},
      dml_data_transfer_implementation{std::make_unique<DMLDataTransfer>(api_ptrs)}
{
    GetName = GetNameImpl;
    GetVendor = GetVendorImpl;
    GetVendorId = GetVendorIdImpl;
    GetVersion = GetVersionImpl;

    OrtEpFactory::GetSupportedDevices = [](OrtEpFactory* this_,
            const OrtHardwareDevice* const* devices, size_t num_devices, OrtEpDevice** ep_devices,
            size_t max_ep_devices, size_t* num_ep_devices) noexcept {
        API_CALL_S(ProviderFactory, this_, GetSupportedDevices, {devices, devices + num_devices},
            {ep_devices, ep_devices + max_ep_devices}, *num_ep_devices);
    };

    CreateEp = CreateEpImpl;
    CreateAllocator = CreateAllocatorImpl;
    ReleaseEp = ReleaseEpImpl;

    ReleaseAllocator = ReleaseAllocatorImpl;

    CreateDataTransfer = CreateDataTransferImpl;

    IsStreamAware = IsStreamAwareImpl;
    CreateSyncStreamForDevice = CreateSyncStreamForDeviceImpl;
    GetHardwareDeviceIncompatibilityDetails = GetHardwareDeviceIncompatibilityDetailsImpl;

    CreateExternalResourceImporterForDevice = CreateExternalResourceImporterForDeviceImpl;

    GetNumCustomOpDomains = GetNumCustomOpDomainsImpl;
    GetCustomOpDomains = GetCustomOpDomainsImpl;
}

const char* ORT_API_CALL ProviderFactory::GetNameImpl(const OrtEpFactory* this_ptr) noexcept {
    const auto* factory = static_cast<const ProviderFactory*>(this_ptr);
    return factory->ep_name_.c_str();
}

const char* ORT_API_CALL ProviderFactory::GetVendorImpl(const OrtEpFactory* /* this_ptr */) noexcept {
    return amd::Vendor;
}

uint32_t ORT_API_CALL ProviderFactory::GetVendorIdImpl(const OrtEpFactory* /* this_ptr */) noexcept {
    return amd::VendorId;
}

const char* ORT_API_CALL ProviderFactory::GetVersionImpl(const OrtEpFactory* this_ptr) noexcept {
    const auto* factory = static_cast<const ProviderFactory*>(this_ptr);
    return factory->ep_version_.c_str();
}

Ort::Status ProviderFactory::GetSupportedDevices(const std::vector<Ort::ConstHardwareDevice>& devices,
        const gsl::span<OrtEpDevice*>& ep_devices, size_t& num_ep_devices) noexcept
{
    num_ep_devices = 0;
    for (const auto& device : devices) {
        if (num_ep_devices >= ep_devices.size()) {
            break;
        }
        if (device.VendorId() == amd::VendorId && device.Type() == OrtHardwareDeviceType_GPU) {
            OrtEpDevice* ep_device{};
            RETURN_IF_ERROR(ep_api.CreateEpDevice(this, device, nullptr, nullptr, &ep_device));

            // Forced to register allocator info here because ep device creation is separate from
            // EP creation, but ORT needs the memory info before CreateEp is called.
            ep_api.EpDevice_AddAllocatorInfo(ep_device, cpu_input_allocator_);
            ep_api.EpDevice_AddAllocatorInfo(ep_device, bucketized_buffer_memory_info_);

            ep_devices[num_ep_devices++] = ep_device;
        }
    }
    return STATUS_OK;
}

OrtStatus* ORT_API_CALL ProviderFactory::CreateEpImpl(OrtEpFactory* this_ptr,
                                                      const OrtHardwareDevice* const* devices,
                                                      const OrtKeyValuePairs* const* ep_metadata,
                                                      size_t num_devices,
                                                      const OrtSessionOptions* session_options,
                                                      const OrtLogger* logger,
                                                      OrtEp** ep) noexcept {
    try {
        auto* factory = static_cast<ProviderFactory*>(this_ptr);

        factory->ort_api.DisableMemPattern(const_cast<OrtSessionOptions*>(session_options));
        factory->ort_api.SetSessionExecutionMode(const_cast<OrtSessionOptions*>(session_options), ExecutionMode::ORT_SEQUENTIAL);

        // Host-accessible (CUSTOM/L0) decode inputs are OPT-IN, requested by the caller (e.g. OGA) via the
        // "ep.directml.enable_host_accessible" session config entry. The umbrella forwards ep.directml.*
        // entries verbatim, so it arrives here in session_options. Default off: unless explicitly enabled,
        // the DML backend does not build the CUSTOM/L0 allocator (see dml_execution_provider.cc for why —
        // it can OOM at session init on some board/ReBAR configs). Value "1"/"true" enables it.
        // Read via GetSessionOptionsConfigEntries (bulk), mirroring the umbrella/migraphx backends.
        bool enable_host_accessible = false;
        // Graph capture (ep.directml.enable_graph_capture): the flag that selects the runtime
        // (deferred, dynamic-shape) fusion path over static fusion — mirrors ORT's
        // if(IsGraphCaptureEnabled()) transformer selection (inference_session.cc:2388). The AMDGPU
        // umbrella (onnxruntime-genai ep/amdgpu/session_options.cpp) emits it under the ep.directml.*
        // namespace, the SAME namespace this backend already receives ep.directml.enable_host_accessible
        // through — NOT the ep.dml.* namespace ORT's in-tree DML EP uses (that EP is not in this stack's
        // path; the plugin is). Default off -> static fusion. The [GraphCapture] log below reports the
        // value received.
        bool enable_graph_capture = false;
        // ep.context_enable (set by ORT's EPContext/compile-and-dump pass, forwarded verbatim by the
        // umbrella) tells the DX backend to emit EPContext nodes in CompileImpl so a reloaded model skips
        // recompilation (the WebNN no-recompile path).
        bool enable_ep_context = false;
        // ep.directml.compile_only (Track-2 AOT): device-less serialize-only generate for the
        // Win32k-locked WebNN Compiler process (a session config entry, reliable across the
        // Python/native CRT boundary). TODO: subsume into the ORT virtual-device path.
        bool compile_only_opt = false;
        // ep.directml.memory_device_id: device id the wrapper registered the selected GPU's memory
        // infos with. ORT finds the session allocator by it.
        int memory_device_id = 0;
        {
            OrtKeyValuePairs* config_entries = nullptr;
            if (factory->ort_api.GetSessionOptionsConfigEntries(session_options, &config_entries) == nullptr
                    && config_entries != nullptr) {
                const Ort::KeyValuePairs kv{config_entries};
                for (const auto& [key, value] : kv.GetKeyValuePairs()) {
                    if (key == "ep.directml.enable_host_accessible")
                        enable_host_accessible = (value == "1" || value == "true");
                    else if (key == "ep.directml.enable_graph_capture")
                        enable_graph_capture = (value == "1" || value == "true");
                    else if (key == "ep.context_enable")
                        enable_ep_context = (value == "1" || value == "true");
                    else if (key == "ep.directml.compile_only")
                        compile_only_opt = (value == "1" || value == "true");
                    else if (key == "ep.directml.memory_device_id")
                        memory_device_id = ToInteger<int>(value);
                }
            }
        }
        DML_PERF_LOG("[GraphCapture] ep.directml.enable_graph_capture=", enable_graph_capture ? 1 : 0, "\n");

        // Host-accessible (CUSTOM/L0) decode inputs are force-disabled regardless of the session flag;
        // decode inputs go through the CPU path instead (genai routes to the CPU interface when the EP
        // advertises no host-accessible allocator). The CUSTOM/L0 allocator is OrtEnv-shared and OGA caches
        // a raw pointer to it for the model's lifetime — device-bound state the backend cannot free at
        // model boundaries, which complicates device-removal recovery. The plugin owns this policy.
        enable_host_accessible = false;

        // Virtual-device / compiler-process signal: the umbrella registers a virtual device when the
        // host set env config allow_virtual_devices=1 (a ".virtual" registration name). In that process
        // there is no GPU device, so go device-less. Read it from the env config (OR with the explicit
        // ep.directml.compile_only option). The dispatch (GPU) process does NOT set this → normal device.
        {
            OrtKeyValuePairs* env_cfg = nullptr;
            if (factory->ep_api.GetEnvConfigEntries(&env_cfg) == nullptr && env_cfg != nullptr) {
                const Ort::KeyValuePairs kv{env_cfg};
                for (const auto& [key, value] : kv.GetKeyValuePairs()) {
                    if (std::string_view(key) == kOrtEnvAllowVirtualDevices && std::string_view(value) == "1")
                        compile_only_opt = true;
                }
            }
        }

        *ep = nullptr;
        if (num_devices > 1) {
            return factory->ort_api.CreateStatus(ORT_INVALID_ARGUMENT,
                "DirectML EP supports selection for a single or none devices");
        }

        // Create DML device and execution context for the selected adapter. Share ONE ID3D12Device across
        // a model's EP instances (factory->d3d12_device), created once and reused. D3D12 resources are
        // device-local, so the factory-scoped host-accessible allocator (built on this device) is only
        // valid for buffers bound in an EP that uses the SAME device -> the device MUST be shared across a
        // model's EPs, not freshly created per EP. Command queue / DML device / ExecutionContext stay
        // per-EP (they are cheap and the context lifetime is per-session).
        //
        // NOTE: a removed device (GPU hang / TDR) is permanently dead and is NOT rebuilt here. In-process
        // recovery is not viable — the device stays poisoned and host-level caches (e.g. genai) still hold
        // stale device-bound handles, so the only correct recovery is a host process restart. The EP's job
        // on TDR is to surface a clean error (the noexcept-boundary guards) and let the host restart; it
        // must not silently rebuild the device and limp on.
        //
        // If the cached device was already removed by a PRIOR session's TDR, every later session reuses it
        // and would otherwise fail with an incidental create HRESULT (e.g. CreateCommandQueue). Detect the
        // dead device up front and throw the marked device-removed error so every post-TDR session reports
        // DIRECTX_DEVICE_REMOVED_MARKER consistently (same classification as the original TDR), rather than
        // a confusing generic failure. The function-try-block guarding this callback converts it to ORT_FAIL.
        // compile-only / virtual device (Track-2 AOT): when ep.directml.compile_only=1 and EPContext
        // generation is on, create the EP with NO D3D12/DML device. The Win32k-locked WebNN Compiler
        // process cannot create a device; the EP only serializes the DML graph IR (device-bound
        // CompileGraph is deferred to the dispatch/GPU process).
        const bool compile_only = enable_ep_context && compile_only_opt;

        // Honor the device ORT selected for this EP, if any. ORT's EP-selection ABI passes the chosen
        // OrtHardwareDevice(s) in `devices`, whose "LUID" metadata identifies the adapter; the device
        // is then created on that adapter rather than the heuristic pick. num_devices==0 (no device
        // selected) leaves this empty and the best-GPU heuristic in CreateD3d12Device decides.
        std::optional<LUID> requested_luid;
        if (num_devices == 1 && devices != nullptr) {
            requested_luid = GetRequestedAdapterLuid(devices[0]);
        }

        Microsoft::WRL::ComPtr<ID3D12Device> d3d12_device;
        Microsoft::WRL::ComPtr<IDMLDevice> dml_device;
        Microsoft::WRL::ComPtr<ExecutionContext> context;
        if (!compile_only) {
            if (factory->d3d12_device) {
                ThrowIfDeviceRemovedOrFailed(factory->d3d12_device->GetDeviceRemovedReason());
                // The factory caches ONE ID3D12Device for the whole process (the host-accessible
                // allocator and data transfer are built on it and OGA caches pointers into it), so a
                // later session that selects a different GPU cannot be honored without rebuilding that
                // shared state. Fail instead of running it on the wrong GPU.
                if (requested_luid && !LuidsEqual(factory->d3d12_device->GetAdapterLuid(), *requested_luid)) {
                    throw std::runtime_error("DirectML already runs on another GPU in this process");
                }
            } else {
                factory->d3d12_device = factory->CreateD3d12Device(requested_luid ? &*requested_luid : nullptr);
            }
            d3d12_device = factory->d3d12_device;
            Microsoft::WRL::ComPtr<ID3D12CommandQueue> cmd_queue = factory->CreateCommandQueue(d3d12_device);
            dml_device = factory->CreateDMLDevice(d3d12_device);
            context = wil::MakeOrThrow<ExecutionContext>(
                d3d12_device.Get(),
                dml_device.Get(),
                cmd_queue.Get(),
                false,
                false);
        }

        factory->m_ep = std::make_unique<ExecutionProviderPlugin>(
            static_cast<const ApiPtrs&>(*factory), // use the ApiPtrs base already initialized
            factory->ep_name_,
            d3d12_device.Get(),
            dml_device.Get(),
            context,
            &factory->host_accessible_allocator_,  // shared across EP instances (fixes 2-session MISS)
            enable_host_accessible,                // opt-in from ep.directml.enable_host_accessible
            enable_graph_capture,                  // opt-in from ep.directml.enable_graph_capture (runtime fusion)
            enable_ep_context,                     // opt-in from ep.context_enable (EPContext generate)
            compile_only,                          // opt-in from ep.directml.compile_only (device-less AOT)
            memory_device_id);                     // from ep.directml.memory_device_id

        // keep a non-owning raw pointer to the EP for use in the data transfer implementation
        factory->m_ep_raw = factory->m_ep.get();

        // Attach the new EP to the factory-owned data transfer so copies can be serviced.
        if (factory->dml_data_transfer_implementation) {
            factory->dml_data_transfer_implementation->AttachExecutionProvider(
                factory->m_ep_raw->GetInternalExecutionProvider());
            factory->dml_data_transfer_implementation->AttachFactoryEpRef(&factory->m_ep_raw);
            // Register this EP so the shared data transfer can route each copy to the EP that owns the
            // tensor (its own ExecutionContext/queue/fence). Multiple sessions share this one transfer.
            factory->dml_data_transfer_implementation->RegisterProvider(
                factory->m_ep_raw->GetInternalExecutionProvider());
        }

        *ep = factory->m_ep.release();
        return nullptr;
    } catch (const wil::ResultException& e) {
        // CreateEpImpl is a noexcept ORT ABI callback: a C++ exception escaping here would hit the
        // noexcept boundary and std::terminate the process. Convert to an OrtStatus so ORT/OGA can
        // surface the failure and the caller can continue to the next model.
        auto* factory = static_cast<ProviderFactory*>(this_ptr);
        if (ep != nullptr) *ep = nullptr;
        return factory->ort_api.CreateStatus(ORT_EP_FAIL,
            MakeString("DirectML EP creation failed (hr=", e.GetErrorCode(), "): ", e.what()).c_str());
    } catch (const std::exception& e) {
        auto* factory = static_cast<ProviderFactory*>(this_ptr);
        if (ep != nullptr) *ep = nullptr;
        return factory->ort_api.CreateStatus(ORT_EP_FAIL,
            MakeString("DirectML EP creation failed: ", e.what()).c_str());
    }
}

void ORT_API_CALL ProviderFactory::ReleaseEpImpl(OrtEpFactory* this_ptr, OrtEp* ep) noexcept
{
    auto& factory = *static_cast<ProviderFactory*>(this_ptr);
    if (ep) {
        factory.m_ep_raw = nullptr; // invalidate observer before deletion
        ExecutionProviderPlugin* provider = static_cast<ExecutionProviderPlugin*>(ep);
        // Clear the factory-owned data transfer's EP reference so the EP's ref count
        // can reach zero and GPU resources are freed when the session ends. Also drop this EP from
        // the per-copy routing registry so a released session's provider is never selected.
        if (factory.dml_data_transfer_implementation) {
            factory.dml_data_transfer_implementation->AttachExecutionProvider(nullptr);
            if (auto internal = provider->GetInternalExecutionProvider()) {
                factory.dml_data_transfer_implementation->UnregisterProvider(internal.get());
            }
        }
        delete provider;
        // NOTE: the factory-shared d3d12_device and host_accessible_allocator_ are deliberately NOT
        // reset here. Once served through CreateAllocatorImpl they are registered as OrtEnv-shared
        // allocators and OGA caches raw pointers to them in a process-global singleton. Freeing them
        // at a model boundary is a use-after-free (segfaults the next model); genai releases them at
        // the model boundary via CloseAMDGPUInterface.
    }
}

OrtStatus* ORT_API_CALL ProviderFactory::CreateAllocatorImpl(OrtEpFactory* this_ptr, const OrtMemoryInfo* memory_info,
                                                              const OrtKeyValuePairs* allocator_options,
                                                              OrtAllocator** allocator) noexcept {
    try {
        auto& factory = *static_cast<ProviderFactory*>(this_ptr);

        // HOST_ACCESSIBLE (decode inputs): host-accessible on DML is OPT-IN via ep.directml.enable_host_accessible
        // (see dml_execution_provider.cc). Two outcomes:
        //   * Flag ON  -> the real CUSTOM/L0 allocator was built; one of the lookups below is non-null and we
        //                 return it (OGA binds decode inputs to a genuine D3D12-backed resource).
        //   * Flag OFF -> m_hostAccessibleSupported stayed false, no allocator was built, both lookups return
        //                 null, and we serve a plain CPU allocator + RETURN. This must NOT fall through to the
        //                 IsGpuAllocator branch below: the pinned memory_info is GPU-typed, so falling through
        //                 would hand back a VRAM allocator for what the caller believes is CPU memory (its own
        //                 latent crash). The CPU allocator is harmless here because on the flag-off path
        //                 nothing binds these buffers as a D3D12 resource (raw-ORT eagerly CREATES the
        //                 allocator at init but never allocates through it or binds it; OGA, which WOULD bind,
        //                 only reaches this path when it hasn't set the flag, in which case its own
        //                 null-allocator fallback keeps decode inputs off host-accessible entirely).
        // The EP is created before ORT drives allocation (CreateEp precedes CreateAllocator).
        if (factory.ort_api.MemoryInfoGetDeviceMemType(memory_info) == OrtDeviceMemoryType_HOST_ACCESSIBLE) {
            if (factory.host_accessible_allocator_) {
                *allocator = factory.host_accessible_allocator_.get();
                return nullptr;
            }
            if (factory.m_ep_raw != nullptr) {
                if (auto internal = factory.m_ep_raw->GetInternalExecutionProvider()) {
                    if (auto host_alloc = internal->GetHostAccessibleAllocator()) {
                        *allocator = host_alloc.get();
                        return nullptr;
                    }
                }
            }
            // Flag off / no host-accessible allocator built -> serve a plain CPU allocator.
            *allocator = factory.GetFallbackCpuAllocator(memory_info);
            return nullptr;
        }

        // DEFAULT (GPU/VRAM) memtype: route to the REAL per-session GPU allocator
        // (DmlBucketizedBufferAllocator via CreatePreferredAllocators()[0]) instead of the CpuAllocator
        // stub below. The stub returns plain malloc with no D3D12 resource, so when a GPU-resident tensor
        // pointer (e.g. a GroupQueryAttention output) reaches DecodeResource->DecodeDataHandle it is
        // blind-cast to a PluginDmlAllocationInfo* and AddRef'd through a garbage vtable -> 0xC0000005.
        // The real GPU allocator's Alloc returns a genuine PluginDmlAllocationInfo* that DecodeDataHandle
        // can decode. m_ep_raw is valid here (CreateEp precedes CreateAllocator, same as HOST_ACCESSIBLE
        // above). Single shared ID3D12Device (factory rejects num_devices>1), so a factory-served GPU
        // buffer is valid for the session's queue.
        if (factory.IsGpuAllocator(memory_info) && factory.m_ep_raw != nullptr) {
            if (auto internal = factory.m_ep_raw->GetInternalExecutionProvider()) {
                auto allocators = internal->CreatePreferredAllocators();
                if (!allocators.empty() && allocators[0] != nullptr) {
                    *allocator = allocators[0];  // GPU allocator (DmlBucketizedBufferAllocator)
                    return nullptr;
                }
            }
        }

        // Return a passthrough allocator that wraps the memory_info. The real per-session
        // GPU allocator (DmlBucketizedBufferAllocator) is created by the EP-level
        // OrtEp::CreateAllocator in ExecutionProviderPlugin::CreateAllocatorImpl.
        *allocator = factory.GetFallbackCpuAllocator(memory_info);
        return nullptr;
    } catch (const std::exception& e) {
        // noexcept ABI boundary (session-init): allocator construction / CreatePreferredAllocators can
        // throw bad_alloc or a D3D12 resource-creation failure. Convert to OrtStatus.
        auto& factory = *static_cast<ProviderFactory*>(this_ptr);
        if (allocator != nullptr) *allocator = nullptr;
        return factory.ort_api.CreateStatus(ORT_FAIL, MakeString("CreateAllocator failed: ", e.what()).c_str());
    } catch (...) {
        auto& factory = *static_cast<ProviderFactory*>(this_ptr);
        if (allocator != nullptr) *allocator = nullptr;
        return factory.ort_api.CreateStatus(ORT_FAIL, "CreateAllocator failed: unknown exception");
    }
}

void ORT_API_CALL ProviderFactory::ReleaseAllocatorImpl(OrtEpFactory* /*this*/, OrtAllocator* allocator) noexcept {
    // no-op. The allocators are shared across sessions.
}

OrtStatus* ORT_API_CALL ProviderFactory::CreateDataTransferImpl(OrtEpFactory* this_ptr, OrtDataTransferImpl** data_transfer) noexcept
{
    auto* factory = static_cast<ProviderFactory*>(this_ptr);
    // Return the factory-owned data transfer. The factory manages its lifetime via unique_ptr;
    // ORT's Release() call is intentionally ignored (no-op in ReleaseImpl).
    // The EP reference is attached in CreateEpImpl and cleared in ReleaseEpImpl.
    *data_transfer = factory->dml_data_transfer_implementation.get();
    return nullptr;
}

bool ORT_API_CALL ProviderFactory::IsStreamAwareImpl(const OrtEpFactory* this_ptr) noexcept {
    return false;
}

OrtStatus* ORT_API_CALL ProviderFactory::CreateSyncStreamForDeviceImpl(
    OrtEpFactory* this_ptr,
    const OrtMemoryDevice* memory_device,
    const OrtKeyValuePairs* stream_options,
    OrtSyncStreamImpl** stream) noexcept
{
    auto& factory = *static_cast<ProviderFactory*>(this_ptr);
    *stream = nullptr;

    return nullptr;
}

OrtStatus* ORT_API_CALL ProviderFactory::CreateExternalResourceImporterForDeviceImpl(
    OrtEpFactory* this_ptr,
    const OrtEpDevice* ep_device,
    OrtExternalResourceImporterImpl** out_importer) noexcept
{
    return nullptr;
}

OrtStatus* ORT_API_CALL ProviderFactory::GetHardwareDeviceIncompatibilityDetailsImpl(
    OrtEpFactory* this_ptr,
    const OrtHardwareDevice* hw,
    OrtDeviceEpIncompatibilityDetails* details) noexcept
{
    return nullptr;
}

OrtStatus* ORT_API_CALL ProviderFactory::GetNumCustomOpDomainsImpl(OrtEpFactory* this_ptr,
                                                                 _Out_ size_t* num_domains) noexcept {
    *num_domains = 0;
    return nullptr;
}

OrtStatus* ORT_API_CALL ProviderFactory::GetCustomOpDomainsImpl(
    OrtEpFactory* this_ptr,
    _Outptr_result_maybenull_ OrtCustomOpDomain** domains,
    _Out_ size_t num_domains) noexcept
{
    return nullptr;
}

typedef HRESULT(WINAPI* PFN_DXCoreCreateAdapterFactory)(REFIID riid, void** ppvFactory);

std::vector<Microsoft::WRL::ComPtr<IDXCoreAdapter>> ProviderFactory::GetAdapters()
{
    // For now assume preference is always prefer max performance and filter for gpu only
    PerformancePreference preference = PerformancePreference::HighPerformance;
    DeviceFilter filter = DeviceFilter::Gpu;

    // Load dxcore.dll. We do this manually so there's not a hard dependency on dxcore which is newer.
    wil::unique_hmodule dxcore_lib{LoadLibraryExW(L"dxcore.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)};
    if (!dxcore_lib) {
        THROW("Failed to load dxcore.dll. Expected on older Windows version that do not support dxcore.");
    }

    auto pfnDXCoreCreateAdapterFactory = reinterpret_cast<PFN_DXCoreCreateAdapterFactory>(
        GetProcAddress(dxcore_lib.get(), "DXCoreCreateAdapterFactory"));

    if (!pfnDXCoreCreateAdapterFactory) {
        // this isn't expected to fail so ERROR not WARNING
        THROW("Failed to get DXCoreCreateAdapterFactory function address.");
    }

    // Create DXCore Adapter Factory
    Microsoft::WRL::ComPtr<IDXCoreAdapterFactory> adapter_factory;
    if (FAILED(pfnDXCoreCreateAdapterFactory(IID_PPV_ARGS(&adapter_factory)))) {
        THROW("DXCore is not available on this platform. This is expected on older versions of Windows.");
    }

    // Get all DML compatible DXCore adapters
    Microsoft::WRL::ComPtr<IDXCoreAdapterList> adapter_list;
    adapter_list = EnumerateDXCoreAdapters(adapter_factory.Get());

    if (adapter_list->GetAdapterCount() == 0) {
        THROW("No GPUs or NPUs detected.");
    }

    // Sort the adapter list to honor DXCore hardware ordering
    SortDXCoreAdaptersByPreference(adapter_list.Get(), preference);

    // TODO: use_dxcore_workload_enumeration should be determined by QI
    // When DXCore APIs are available QI for relevant enumeration interfaces
    constexpr bool use_dxcore_workload_enumeration = false;

    std::vector<AdapterInfo> adapter_infos;
    if (!use_dxcore_workload_enumeration) {
        // Filter all DXCore adapters to hardware type specified by the device filter
        adapter_infos = FilterDXCoreAdapters(adapter_list.Get(), filter);
        if (adapter_infos.size() == 0) {
            THROW("No devices detected that match the filter criteria.");
        }
    }

    // DXCore Sort ignores NPUs. When both GPUs and NPUs are present, manually sort them.
    SortHeterogenousDXCoreAdapterList(adapter_infos, filter, preference);

    // Extract just the adapters
    auto adapters = std::vector<Microsoft::WRL::ComPtr<IDXCoreAdapter>>(adapter_infos.size());
    std::transform(adapter_infos.begin(), adapter_infos.end(), adapters.begin(), [](auto& a) { return a.Adapter; });

    return adapters;
}

void ProviderFactory::CreateD3DDeviceFromAdapter(IDXCoreAdapter* adapter, Microsoft::WRL::ComPtr<ID3D12Device>& device)
{
    // Opt-in D3D12 debug layer (env DML_D3D12_DEBUG=1). Must be enabled BEFORE
    // device creation; it is the prerequisite for the DML debug layer, which
    // routes precise operator-validation messages to the ID3D12InfoQueue that
    // DrainDmlDebugMessages reads. Gated to the DML_PERF_PROFILE build tier so it
    // lives alongside the code that drains those messages (DrainDmlDebugMessages /
    // DrainDredAfterRemoval); a normal build neither arms nor drains.
#ifdef DML_PERF_PROFILE
    {
        char buf[8] = {};
        size_t len = 0;
        if (getenv_s(&len, buf, sizeof(buf), "DML_D3D12_DEBUG") == 0 && len > 0 && buf[0] == '1') {
            Microsoft::WRL::ComPtr<ID3D12Debug> d3d12_debug;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(d3d12_debug.ReleaseAndGetAddressOf()))))
                d3d12_debug->EnableDebugLayer();

            // DRED (Device Removed Extended Data): on a GPU hang / device-removed
            // (DXGI_ERROR_DEVICE_HUNG 0x887A0005), DRED captures auto-breadcrumbs (the
            // last GPU operations that executed before the hang → names the culprit
            // node) and page-fault info (the VA a shader accessed OOB → which buffer
            // binding is wrong). Must be enabled BEFORE device creation. Read back via
            // ID3D12DeviceRemovedExtendedData after removal (see DrainDredAfterRemoval).
            Microsoft::WRL::ComPtr<ID3D12DeviceRemovedExtendedDataSettings> dred_settings;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(dred_settings.ReleaseAndGetAddressOf())))) {
                dred_settings->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred_settings->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
    }
#endif

    auto feature_level = D3D_FEATURE_LEVEL_11_0;
    if (IsNPU(adapter)) {
        feature_level = D3D_FEATURE_LEVEL_1_0_GENERIC;
    }

    // Create D3D12 Device from DXCore Adapter
    if (feature_level == D3D_FEATURE_LEVEL_1_0_GENERIC) {
        // Attempt to create a D3D_FEATURE_LEVEL_1_0_CORE device first, in case the device supports this
        // feature level and the D3D runtime does not support D3D_FEATURE_LEVEL_1_0_GENERIC
        HRESULT hrUnused = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_1_0_CORE, IID_PPV_ARGS(device.ReleaseAndGetAddressOf()));
    }

    if (!device) {
        THROW_IF_FAILED(D3D12CreateDevice(adapter, feature_level, IID_PPV_ARGS(device.ReleaseAndGetAddressOf())));
    }
}

Microsoft::WRL::ComPtr<ID3D12Device> ProviderFactory::CreateD3d12Device(const LUID* requested_luid)
{
    std::vector<Microsoft::WRL::ComPtr<IDXCoreAdapter>> rankedAdapters = GetAdapters();

    // Default to the most capable adapter (discrete > integrated, then most dedicated VRAM). If ORT
    // selected a device for this EP (requested_luid), the adapter whose InstanceLuid matches wins.
    size_t chosen_index = SelectPreferredAdapterIndex(rankedAdapters);
    if (requested_luid != nullptr) {
        const auto it = std::find_if(rankedAdapters.begin(), rankedAdapters.end(), [&](const auto& candidate) {
            LUID adapter_luid{};
            return TryGetAdapterInstanceLuid(candidate.Get(), adapter_luid) && LuidsEqual(adapter_luid, *requested_luid);
        });
        if (it == rankedAdapters.end()) {
            throw std::runtime_error("the selected GPU is not available to DirectML");
        }
        chosen_index = static_cast<size_t>(std::distance(rankedAdapters.begin(), it));
    }

    auto adapter = rankedAdapters[chosen_index];
    Microsoft::WRL::ComPtr<ID3D12Device> d3d12_device;
    CreateD3DDeviceFromAdapter(adapter.Get(), d3d12_device);
    return d3d12_device;
}

Microsoft::WRL::ComPtr<ID3D12CommandQueue> ProviderFactory::CreateCommandQueue(const Microsoft::WRL::ComPtr<ID3D12Device>& device)
{
    D3D12_COMMAND_QUEUE_DESC cmd_queue_desc = {};
    cmd_queue_desc.Type = CalculateCommandListType(device.Get());
    cmd_queue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;

    Microsoft::WRL::ComPtr<ID3D12CommandQueue> cmd_queue;
    THROW_IF_FAILED(device->CreateCommandQueue(&cmd_queue_desc, IID_PPV_ARGS(cmd_queue.ReleaseAndGetAddressOf())));

    return cmd_queue;
}

Microsoft::WRL::ComPtr<IDMLDevice> ProviderFactory::CreateDMLDevice(const Microsoft::WRL::ComPtr<ID3D12Device>& d3d12_device) {
    DML_CREATE_DEVICE_FLAGS flags = DML_CREATE_DEVICE_FLAG_NONE;
    Microsoft::WRL::ComPtr<IDMLDevice> dml_device;
#if _DEBUG
    Microsoft::WRL::ComPtr<ID3D12DebugDevice> debug_device;
    (void)d3d12_device->QueryInterface(IID_PPV_ARGS(&debug_device)); // ignore failure
    const bool is_d3d12_debug_layer_enabled = (debug_device != nullptr);

    if (is_d3d12_debug_layer_enabled) {
        flags |= DML_CREATE_DEVICE_FLAG_DEBUG;
    }
#endif
    HRESULT dml_hr = DMLCreateDevice1(d3d12_device.Get(), flags, DML_FEATURE_LEVEL_6_4,
                                      IID_PPV_ARGS(dml_device.ReleaseAndGetAddressOf()));
    if (FAILED(dml_hr) && (flags & DML_CREATE_DEVICE_FLAG_DEBUG)) {
        // DirectML.Debug.dll may be absent -> retry without the debug flag rather than hard-fail.
        flags &= ~DML_CREATE_DEVICE_FLAG_DEBUG;
        dml_hr = DMLCreateDevice1(d3d12_device.Get(), flags, DML_FEATURE_LEVEL_6_4,
                                  IID_PPV_ARGS(dml_device.ReleaseAndGetAddressOf()));
    }
    THROW_IF_FAILED(dml_hr);

    return dml_device;
}

bool ProviderFactory::IsCpuAllocator(const OrtMemoryInfo* memory_info) {
    if (memory_info == nullptr) return false;
    OrtMemoryInfoDeviceType device_type;
    ort_api.MemoryInfoGetDeviceType(memory_info, &device_type);
    return device_type == OrtMemoryInfoDeviceType_CPU;
}

bool ProviderFactory::IsGpuAllocator(const OrtMemoryInfo* memory_info) {
    if (memory_info == nullptr) return false;
    OrtMemoryInfoDeviceType device_type;
    ort_api.MemoryInfoGetDeviceType(memory_info, &device_type);
    return device_type == OrtMemoryInfoDeviceType_GPU;
}

}  // namespace dml_ep

extern "C" {

OrtStatus* CreateEpFactories(const char* registration_name, const OrtApiBase* ort_api_base,
    const OrtLogger* default_logger, OrtEpFactory** factories, size_t max_factories, size_t* num_factories)
{
    try {
        const OrtApi* ort_api{NegotiateOrtApi(*ort_api_base, kMinOrtApiVersion)};
        if (ort_api == nullptr) {
            RETURN_STATUS(ORT_EP_FAIL, "onnxruntime runtime too old: directx-ep requires ORT API >= ",
                kMinOrtApiVersion);
        }
        const OrtEpApi* ep_api{ort_api->GetEpApi()};
        const OrtModelEditorApi* model_editor_api{ort_api->GetModelEditorApi()};

        Ort::InitApi(ort_api);

        *num_factories = 1;
        *factories = std::make_unique<dml_ep::ProviderFactory>(ApiPtrs{*ort_api, *ep_api, *model_editor_api},
            registration_name, Ort::Logger{default_logger}).release();

        return nullptr;
    }
    catch (const std::exception& e) {
        RETURN_STATUS(ORT_EP_FAIL, e.what());
    }
}

OrtStatus* ReleaseEpFactory(OrtEpFactory* factory) {
    delete reinterpret_cast<dml_ep::ProviderFactory*>(factory);
    return nullptr;
}

}  // extern "C"
