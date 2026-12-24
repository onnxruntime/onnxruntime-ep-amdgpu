// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <algorithm>
#include <iostream>
#include <mutex>
#include <string_view>
#include <vector>

#include "common/enumerate.h"
#include "common/dynamic_library.h"

#include "gpu_options.h"
#include "gpu_ep.h"
#include "gpu_factory.h"

#include "onnxruntime_ep_device_ep_metadata_keys.h"
#include "onnxruntime_env_config_keys.h"  // kOrtEnvAllowVirtualDevices (Track-2 AOT virtual device)

#define BACKEND_CALL_T(backend, fn, defval, ...)                       \
    do {                                                               \
        return (backend != nullptr &&                                  \
                backend->fn != nullptr) ?                              \
                    backend->fn(backend, ##__VA_ARGS__) : defval;        \
    } while (0)

#define BACKEND_CALL_S(backend, fn, ...)                               \
    do {                                                               \
        if (backend != nullptr) {                                      \
            if (backend->fn == nullptr) {                              \
                return MAKE_STATUS(ORT_NOT_IMPLEMENTED, #fn ": method not implemented"); \
            }                                                          \
            RETURN_IF_ERROR(backend->fn(backend, ##__VA_ARGS__));        \
            return STATUS_OK;                                          \
        }                                                              \
        return MAKE_STATUS(ORT_EP_FAIL, #fn ": invalid backend factory"); \
    } while (0)

#define BACKEND_CALL_V(backend, fn, ...)                               \
    do {                                                               \
        if (backend != nullptr && backend->fn != nullptr) {            \
            backend->fn(backend, ##__VA_ARGS__);                         \
        }                                                              \
    } while (0)


namespace gpu_ep {

namespace {
#ifdef USE_DML
constexpr auto directmlBackend{LIBRARY_PREFIX ORT_TSTR("directx-backend") LIBRARY_SUFFIX};
#endif
constexpr auto migraphxBackend{LIBRARY_PREFIX ORT_TSTR("migraphx-backend") LIBRARY_SUFFIX};
constexpr auto hipBackend{LIBRARY_PREFIX ORT_TSTR("hip-backend") LIBRARY_SUFFIX};

// One amdgpu-ep.dll can be registered under several EP names (the WinML package advertises
// both MIGraphXExecutionProvider and AMDGPUExecutionProvider), which creates one factory per
// name, each with its own backends. Under an automatic EP selection policy ORT collects
// custom op domains from every registered factory, so if each one reported its backends'
// domains (com.amd from hip) ORT would register the same domain twice and fail session
// creation with "Domain already set in registry". Only one live factory reports them.
//
// With explicit EP selection ORT asks only the selected factory, so the others lose the
// domains. The owner is therefore the oldest factory registered under the preferred name,
// falling back to the oldest factory; ownership passes on when the owner is released.
constexpr std::string_view kCustomOpDomainOwnerName{"AMDGPUExecutionProvider"};

struct LiveFactory {
    const ProviderFactory* factory;
    bool preferred;
};

// Every live ProviderFactory, preferred-name factories first, each group oldest first;
// the front entry owns the custom op domains.
std::mutex g_factories_mutex;
std::vector<LiveFactory> g_factories;

void AddLiveFactory(const ProviderFactory* factory, std::string_view ep_name) {
    const bool preferred{ep_name == kCustomOpDomainOwnerName};
    std::lock_guard lock{g_factories_mutex};
    const auto end_of_preferred{std::find_if(g_factories.begin(), g_factories.end(),
        [](const LiveFactory& f) { return !f.preferred; })};
    g_factories.insert(preferred ? end_of_preferred : g_factories.end(), LiveFactory{factory, preferred});
}

void RemoveLiveFactory(const ProviderFactory* factory) {
    std::lock_guard lock{g_factories_mutex};
    g_factories.erase(std::remove_if(g_factories.begin(), g_factories.end(),
        [factory](const LiveFactory& f) { return f.factory == factory; }), g_factories.end());
}

bool OwnsCustomOpDomains(const ProviderFactory* factory) {
    std::lock_guard lock{g_factories_mutex};
    return !g_factories.empty() && g_factories.front().factory == factory;
}

// On failure the slot may hold a partially loaded library; the caller resets it.
Ort::Status OpenBackend(BackendLibrary& backend, const PathString& file, const char* registration_name,
    const OrtApiBase* ort_api_base, const OrtLogger* default_logger)
{
    RETURN_IF_ERROR(LoadDynamicLibrary(file, &backend.library));
    RETURN_IF_ERROR(GetSymbolFromLibrary(backend.library,
        "ReleaseEpFactory", reinterpret_cast<void**>(&backend.release)));

    CreateEpFactories_t create_ep_factories{};
    RETURN_IF_ERROR(GetSymbolFromLibrary(backend.library,
        "CreateEpFactories", reinterpret_cast<void**>(&create_ep_factories)));

    // Optional: a backend may export a telemetry collector. Absence is fine.
    if (!GetSymbolFromLibrary(backend.library, telemetry::kGetBackendDataSymbol,
            reinterpret_cast<void**>(&backend.telemetry)).IsOK()) {
        backend.telemetry = nullptr;
    }

    OrtEpFactory* factory{};
    size_t factories_created{};
    RETURN_IF_ERROR(create_ep_factories(registration_name, ort_api_base, default_logger,
        &factory, 1, &factories_created));
    if (factories_created == 0 || factory == nullptr) {
        return MAKE_STATUS(ORT_FAIL, "CreateEpFactories() returned no factory");
    }
    backend.factory = factory;
    return STATUS_OK;
}
}

void BackendLibrary::Reset() noexcept {
    if (factory != nullptr && release != nullptr) {
        if (OrtStatus* status = release(factory)) {
            Ort::GetApi().ReleaseStatus(status);
        }
    }
    factory = nullptr;
    if (library != nullptr) {
        static_cast<void>(UnloadDynamicLibrary(library));
    }
    library = nullptr;
    release = nullptr;
    telemetry = nullptr;
}

ProviderFactory::ProviderFactory(const ApiPtrs& api_ptrs, const OrtApiBase* ort_api_base, const char* ep_name, const OrtLogger* default_logger)
    : OrtEpFactory{NegotiatedOrtApiVersion()}, ApiPtrs{api_ptrs}, default_logger_{default_logger}, ep_name_{ep_name}
{
    OrtEpFactory::GetName = [](const OrtEpFactory* this_) noexcept {
        API_CALL_T(const ProviderFactory, this_, GetName, "invalid object pointer");
    };
    OrtEpFactory::GetVendor = [](const OrtEpFactory* this_) noexcept {
        API_CALL_T(const ProviderFactory, this_, GetVendor, "invalid object pointer");
    };
    OrtEpFactory::GetSupportedDevices = [](OrtEpFactory* this_,
            const OrtHardwareDevice* const* devices, size_t num_devices, OrtEpDevice** ep_devices,
            size_t max_ep_devices, size_t* num_ep_devices) noexcept {
        API_CALL_S(ProviderFactory, this_, GetSupportedDevices, {devices, devices + num_devices},
            {ep_devices, ep_devices + max_ep_devices}, *num_ep_devices);
    };
    OrtEpFactory::CreateEp = [](OrtEpFactory* this_, const OrtHardwareDevice* const* devices,
            const OrtKeyValuePairs* const* ep_metadata_pairs, size_t num_devices,
            const OrtSessionOptions* session_options, const OrtLogger* logger, OrtEp** ep) noexcept
    {
        API_CALL_S(ProviderFactory, this_, CreateEp, {devices, devices + num_devices},
            {ep_metadata_pairs, ep_metadata_pairs + num_devices},
            Ort::ConstSessionOptions{session_options}, logger, *ep);
    };
    OrtEpFactory::ReleaseEp = [](OrtEpFactory* this_, OrtEp* ep) noexcept {
        API_CALL_V(ProviderFactory, this_, ReleaseEp, ep);
    };
    OrtEpFactory::GetVendorId = [](const OrtEpFactory* this_) noexcept {
        API_CALL_T(const ProviderFactory, this_, GetVendorId, static_cast<uint32_t>(-1));
    };
    OrtEpFactory::GetVersion = [](const OrtEpFactory* this_) noexcept {
        API_CALL_T(const ProviderFactory, this_, GetVersion, "invalid object pointer");
    };
    // TODO: OrtEpFactory::ValidateCompiledModelCompatibilityInfo = []
    OrtEpFactory::CreateAllocator = [](OrtEpFactory* this_, const OrtMemoryInfo* memory_info,
            const OrtKeyValuePairs* allocator_options, OrtAllocator** allocator) noexcept {
        API_CALL_S(ProviderFactory, this_, CreateAllocator, memory_info,
            allocator_options, allocator);
    };
    OrtEpFactory::ReleaseAllocator = [](OrtEpFactory* this_, OrtAllocator* allocator) noexcept {
        API_CALL_V(ProviderFactory, this_, ReleaseAllocator, allocator);
    };
    OrtEpFactory::CreateDataTransfer = [](OrtEpFactory* this_, OrtDataTransferImpl** data_transfer) noexcept {
        API_CALL_S(ProviderFactory, this_, CreateDataTransfer, data_transfer);
    };
    OrtEpFactory::IsStreamAware = [](const OrtEpFactory* this_) noexcept {
        API_CALL_T(const ProviderFactory, this_, IsStreamAware, false);
    };
    OrtEpFactory::CreateSyncStreamForDevice = [](OrtEpFactory* this_, const OrtMemoryDevice* memory_device,
            const OrtKeyValuePairs* stream_options, OrtSyncStreamImpl** stream) noexcept {
        API_CALL_S(ProviderFactory, this_, CreateSyncStreamForDevice, memory_device,
            stream_options, stream);
    };
    OrtEpFactory::GetHardwareDeviceIncompatibilityDetails = [](OrtEpFactory* this_, const OrtHardwareDevice* hw,
            OrtDeviceEpIncompatibilityDetails* details) noexcept {
        API_CALL_S(ProviderFactory, this_, GetHardwareDeviceIncompatibilityDetails, hw, details);
    };
    OrtEpFactory::CreateExternalResourceImporterForDevice = [](OrtEpFactory* this_, const OrtEpDevice* ep_device,
            OrtExternalResourceImporterImpl** out_importer) noexcept {
        API_CALL_S(ProviderFactory, this_, CreateExternalResourceImporterForDevice,
            ep_device, out_importer);
    };
    OrtEpFactory::GetNumCustomOpDomains = [](OrtEpFactory* this_, size_t* num_domains) noexcept {
        API_CALL_S(ProviderFactory, this_, GetNumCustomOpDomains, num_domains);
    };
    OrtEpFactory::GetCustomOpDomains = [](OrtEpFactory* this_, OrtCustomOpDomain** domains,
            const size_t num_domains) noexcept {
        API_CALL_S(ProviderFactory, this_, GetCustomOpDomains, domains, num_domains);
    };

    // When the host registers this EP with a ".virtual" name, ORT sets env config
    // allow_virtual_devices=1 and we are the WebNN Compiler process: Win32k-locked, GPU-less,
    // DirectX/DML-only. Load ONLY the DirectML backend. The MIGraphX/HIP backends pull the HIP
    // runtime (amdhip64 statically imports the win32k-locked user32/gdi32); their eager LoadLibrary
    // would fail under the Win32k-disable mitigation and abort factory creation (which is exactly
    // how the compiler-process registration failed before this guard). ORT sets the env config
    // BEFORE calling CreateEpFactories (Environment::RegisterExecutionProviderLibrary), so it is
    // readable here, in the factory constructor.
    bool allow_virtual = false;
    {
        OrtKeyValuePairs* env_cfg = nullptr;
        if (ep_api.GetEnvConfigEntries(&env_cfg) == nullptr && env_cfg != nullptr) {
            Ort::ConstKeyValuePairs kv{env_cfg};
            std::vector<const char*> keys, values;
            kv.GetKeyValuePairs(keys, values);
            for (size_t idx = 0; idx < keys.size(); ++idx) {
                if (strcmp(keys[idx], kOrtEnvAllowVirtualDevices) == 0 && strcmp(values[idx], "1") == 0) {
                    allow_virtual = true;
                    break;
                }
            }
        }
    }

    // Every backend is optional: one that fails to load is logged as a warning here, and only
    // fails a session that actually routes to it (see ExecutionProvider), so a missing
    // DirectML or hip runtime does not prevent using the others.
#ifdef USE_DML
    // Pass ep_name_ (e.g. "amdgpu") so the directml backend registers its kernels,
    // allocators, and node assignments under the same name ORT sees for this EP.
    // Using kDirectMLBackend ("directml") would cause a provider name mismatch:
    // ORT would look up kernels under "amdgpu" but find them stamped as "directml".
    LoadBackend(dml_backend_, Backend::DirectML, directmlBackend, ep_name_.c_str(),
        ort_api_base, default_logger);
#else
    dml_backend_.load_error = "the AMDGPU EP was not built with DirectML support";
#endif

#ifdef _WIN32  
    // MIGraphX keeps its INT4 M=1 GEMV fusion off by default; turn it on for this EP.
    //
    // This must be set HERE, before the backend is loaded, and not from inside
    // migraphx-backend.dll. MIGraphX reads the variable with std::getenv from src/env.cpp, which
    // builds into migraphx.dll -- and migraphx.dll is reached through a chain of static imports
    // from migraphx-backend.dll, so its CRT has already seeded its own copy of the environment
    // before any code in that dll runs. With a static CRT nothing written afterwards can reach
    // it. amdgpu-ep.dll loads the backend dynamically, so code above this line runs before
    // migraphx.dll exists in the process at all.
    //
    // Note this is process-global and unconditional: enabled() treats any present value as on,
    // so MIGRAPHX_ENABLE_INT4_GEMV=0 in the environment will NOT switch it back off.
    ::SetEnvironmentVariableA("MIGRAPHX_ENABLE_INT4_GEMV", "1");

  // Share one VRAM copy of identical weight literals across programs.  Measured
    // ~45% less device memory (2499 -> 1292 MB on DeepSeek-1L, 2642 -> 1450 MB on
    // Llama-3.2-1B, gfx1201) with prefill and decode latency unchanged and generated
    // token IDs identical to baseline.
    //
    // This line MUST stay above the MIGraphX LoadBackend below, and it cannot be moved
    // into the migraphx backend.  MIGraphX reads the variable with std::getenv from
    // src/env.cpp, which lives in migraphx.dll -- a static import of migraphx_c.dll,
    // itself a static import of migraphx-backend.dll.  Every static import is resolved
    // before any code in migraphx-backend.dll runs, so by the time that dll's own
    // CreateEpFactories executes, migraphx.dll's CRT has already seeded its environment
    // copy and no later write can reach it.  All three dlls build with a static CRT
    // (/MT), so each holds a private copy and _putenv_s cannot cross between them
    // either.  Setting it here, before the backend is loaded at all, is the only point
    // at which the value is in the process environment block in time.
    //
    // Requires a MIGraphX that implements the flag; older ones ignore it.
    ::SetEnvironmentVariableA("MIGRAPHX_SHARE_LITERALS", "1");
#endif

    // Skip the MIGraphX and hip backends on the virtual/compiler-process path: both pull the
    // HIP runtime (amdhip64 statically imports the win32k-locked user32/gdi32), whose load fails
    // under the Win32k-disable mitigation of the WebNN Compiler process. DirectML-only there,
    // and deliberately so, hence no load attempt and no warning.
    constexpr auto kSkippedVirtual{"not loaded in a virtual-device (WebNN compiler) process"};
    if (allow_virtual) {
        mgx_backend_.load_error = kSkippedVirtual;
    } else {
        LoadBackend(mgx_backend_, Backend::MIGraphX, migraphxBackend, kMIGraphXBackend,
            ort_api_base, default_logger);
    }

    // hip (morphizen) backend: only present when built with USE_HIP.
#ifdef USE_HIP
    if (allow_virtual) {
        hip_backend_.load_error = kSkippedVirtual;
    } else {
        LoadBackend(hip_backend_, Backend::Hip, hipBackend, ep_name_.c_str(),
            ort_api_base, default_logger);
    }
#else
    hip_backend_.load_error = "the AMDGPU EP was not built with hip support";
#endif

    if (!dml_backend_.IsLoaded() && !mgx_backend_.IsLoaded() && !hip_backend_.IsLoaded()) {
        THROW("no AMDGPU EP backend could be loaded. DirectML: ", dml_backend_.load_error,
            "; MIGraphX: ", mgx_backend_.load_error, "; hip: ", hip_backend_.load_error);
    }

    for (const BackendLibrary* backend : {&dml_backend_, &hip_backend_}) {
        if (backend->IsLoaded()) {
            custom_op_backends_.push_back(backend->factory);
        }
    }

    AddLiveFactory(this, ep_name_);
}

ProviderFactory::~ProviderFactory() {
    RemoveLiveFactory(this);

    telemetry_writer_.Stop();

    // Destroy members that hold backend function pointers before unloading the DLLs.
    // ~Allocator calls backend_ep_factory_->ReleaseAllocator and ~DataTransfer calls
    // backend factory methods — both would crash if the DLL is already unloaded.
    // Session-owned resources (DmlBucketizedBufferAllocator etc.) are already released
    // by the time the factory is destroyed since sessions are destroyed first.
    allocators_.clear();

    for (OrtMemoryInfo* memory_info : memory_infos_) {
        ort_api.ReleaseMemoryInfo(memory_info);
    }
    // The backend slots release their factories and unload their libraries as members.
}

void ProviderFactory::LoadBackend(BackendLibrary& backend, Backend kind, const PathString& file,
    const char* registration_name, const OrtApiBase* ort_api_base, const OrtLogger* default_logger)
{
    if (Ort::Status status{OpenBackend(backend, file, registration_name, ort_api_base, default_logger)};
            !status.IsOK()) {
        backend.Reset();
        backend.load_error = status.GetErrorMessage();
        ORT_CXX_LOG_NOEXCEPT(default_logger_, ORT_LOGGING_LEVEL_WARNING,
            MakeString(ToString(kind), " backend failed to load; sessions routed to it will fail: ",
                backend.load_error).c_str());
    }
}

const BackendLibrary& ProviderFactory::FindBackend(Backend backend) const noexcept {
    switch (backend) {
        case Backend::DirectML:
            return dml_backend_;
        case Backend::Hip:
            return hip_backend_;
        case Backend::MIGraphX:
            break;
    }
    return mgx_backend_;
}

Ort::Status ProviderFactory::CreateBackend(Backend backend, gsl::span<const OrtHardwareDevice* const> devices,
    const OrtSessionOptions* session_options, const OrtLogger* logger, OrtEp*& ep, OrtEpFactory*& ep_factory,
    telemetry::GetBackendDataFn& get_telemetry)
{
    const BackendLibrary& library{FindBackend(backend)};
    if (!library.IsLoaded()) {
        return MAKE_STATUS(ORT_FAIL, ToString(backend), " backend requested, but it is unavailable: ",
            library.load_error);
    }
    // The hip backend picks the GPU it runs on among the selected devices; the other backends
    // choose their device themselves.
    if (backend != Backend::Hip) {
        devices = {};
    }
    const std::vector<const OrtKeyValuePairs*> ep_metadata(devices.size(), nullptr);
    RETURN_IF_ERROR(library.factory->CreateEp(library.factory, devices.data(), ep_metadata.data(), devices.size(),
        session_options, logger, &ep));
    ep_factory = library.factory;
    get_telemetry = library.telemetry;
    backend_ep_factory_ = library.factory;
    return STATUS_OK;
}

const char* ProviderFactory::GetName() const {
    return ep_name_.c_str();
}

const char* ProviderFactory::GetVendor() const {
    return amd::Vendor;
}

Ort::Status ProviderFactory::GetSupportedDevices(const std::vector<Ort::ConstHardwareDevice>& devices,
    const gsl::span<OrtEpDevice*>& ep_devices, size_t& num_ep_devices) noexcept
{
    num_ep_devices = 0;
    for(const auto& [i, device] : enumerate(devices)) {
        if (num_ep_devices >= ep_devices.size()) {
            break;
        }
        if (device.VendorId() == amd::VendorId && device.Type() == OrtHardwareDeviceType_GPU) {
            Ort::EpDevice ep_device{*this, const_cast<Ort::ConstHardwareDevice&>(device)};

            Ort::ConstKeyValuePairs metadata = ep_device.Device().Metadata();

            // Use DxgiAdapterNumber from device metadata as the device_id when available,
            // so the memory info device matches what DX12 uses to identify the adapter.
            int device_index = i;
            std::vector<const char*> keys, values;
            metadata.GetKeyValuePairs(keys, values);
            for (size_t idx = 0; idx < keys.size(); ++idx) {
                if (strcmp(keys[idx], "DxgiAdapterNumber") == 0) {
                    device_index = std::atoi(values[idx]);
                }
            }

            // amdgpu-ep owns these memory info objects for the factory lifetime.
            // The Allocator wrapper's Info() returns the memory info it was created for,
            // ensuring that ORT's plan locations and allocator map keys resolve to the same
            // OrtDevice.
            OrtMemoryInfo* gpu_memory_info{};
            RETURN_IF_ERROR(ort_api.CreateMemoryInfo_V2("default", OrtMemoryInfoDeviceType_GPU,
                amd::VendorId, device_index, OrtDeviceMemoryType_DEFAULT, 0, OrtDeviceAllocator, &gpu_memory_info));
            memory_infos_.push_back(gpu_memory_info);
            RETURN_IF_ERROR(ep_api.EpDevice_AddAllocatorInfo(ep_device, gpu_memory_info));
            OrtMemoryInfo* pinned_memory_info{};
            RETURN_IF_ERROR(ort_api.CreateMemoryInfo_V2("pinned", OrtMemoryInfoDeviceType_GPU,
                amd::VendorId, device_index, OrtDeviceMemoryType_HOST_ACCESSIBLE, 0, OrtDeviceAllocator, &pinned_memory_info));
            memory_infos_.push_back(pinned_memory_info);
            RETURN_IF_ERROR(ep_api.EpDevice_AddAllocatorInfo(ep_device, pinned_memory_info));
            ep_devices[num_ep_devices++] = ep_device.release();
        }
    }

    // Virtual device (Track-2 AOT / Win32k-locked WebNN Compiler process). When the host
    // opts into virtual devices (env config allow_virtual_devices=1, auto-set by a ".virtual"
    // registration name), describe a driver-less virtual GPU from the host-supplied
    // target_architecture (env key ep_factory.<ep_name>.target_architecture). The DX backend
    // then compiles device-less (no D3D12/DML device). Mirrors NVIDIA's TRT-RTX EP. We register
    // it IN ADDITION to any physical device so it is also selectable on a device-ful dev box.
    if (num_ep_devices < ep_devices.size()) {
        OrtKeyValuePairs* env_cfg = nullptr;
        if (ep_api.GetEnvConfigEntries(&env_cfg) == nullptr && env_cfg != nullptr) {
            bool allow_virtual = false;
            std::string target_arch;
            std::string target_device_id_str;
            const std::string arch_key  = "ep_factory." + ep_name_ + ".target_architecture";
            const std::string devid_key = "ep_factory." + ep_name_ + ".hardware_device_id";
            {
                Ort::ConstKeyValuePairs kv{env_cfg};
                std::vector<const char*> keys, values;
                kv.GetKeyValuePairs(keys, values);
                for (size_t idx = 0; idx < keys.size(); ++idx) {
                    if (strcmp(keys[idx], kOrtEnvAllowVirtualDevices) == 0 && strcmp(values[idx], "1") == 0)
                        allow_virtual = true;
                    else if (arch_key == keys[idx])
                        target_arch = values[idx];
                    else if (devid_key == keys[idx])
                        target_device_id_str = values[idx];
                }
            }
            if (allow_virtual) {
                OrtKeyValuePairs* md = nullptr;
                ort_api.CreateKeyValuePairs(&md);
                ort_api.AddKeyValuePair(md, kOrtHardwareDevice_MetadataKey_IsVirtual, "1");
                if (!target_arch.empty()) ort_api.AddKeyValuePair(md, "target_architecture", target_arch.c_str());
                if (virtual_device_) { ep_api.ReleaseHardwareDevice(virtual_device_); virtual_device_ = nullptr; }
                // Device id for the virtual (compiler-process) device. The host
                // (Chromium Environment::CreateForCompilerProcess) forwards the selected target device's id as
                // env config ep_factory.<ep_name>.hardware_device_id, formatted "%04x" (hex, no 0x prefix) -- the
                // same compiler-device handshake NVIDIA's TRT-RTX EP uses (nv_hardware_device_id). We register the
                // virtual device with THAT id so a single host device selection matches BOTH the physical
                // GPU/dispatch process and the driver-less virtual compiler process.
                //
                // The compiler process is driver-less, so this handshake is the ONLY source of the real device id --
                // there is no local GPU to query. If the host supplies no valid id we cannot know which AMD GPU the
                // user is running and must NOT guess (a hardcoded id would be wrong on every other ASIC): register
                // no virtual device and fall out gracefully, so the host fails compiler-device selection cleanly
                // instead of compiling for the wrong device.
                uint32_t target_device_id = 0;
                bool have_device_id = false;
                if (!target_device_id_str.empty()) {
                    try {
                        target_device_id = static_cast<uint32_t>(std::stoul(target_device_id_str, nullptr, 16));
                        have_device_id = true;
                    } catch (const std::exception&) { /* malformed value -> treat as missing */ }
                }
                if (!have_device_id) {
                    std::cerr << "[amdgpu] virtual-device registration skipped: host supplied no valid ep_factory."
                              << ep_name_ << ".hardware_device_id; cannot determine the target AMD GPU without the "
                                 "handshake." << std::endl;
                } else if (ep_api.CreateHardwareDevice(OrtHardwareDeviceType_GPU, amd::VendorId, target_device_id, "AMD", md, &virtual_device_) == nullptr
                        && virtual_device_ != nullptr) {
                    OrtKeyValuePairs* ep_opts = nullptr;
                    ort_api.CreateKeyValuePairs(&ep_opts);
                    if (!target_arch.empty()) ort_api.AddKeyValuePair(ep_opts, "target_architecture", target_arch.c_str());
                    OrtMemoryInfo* gpu_memory_info{};
                    RETURN_IF_ERROR(ort_api.CreateMemoryInfo_V2("default", OrtMemoryInfoDeviceType_GPU,
                        amd::VendorId, 0, OrtDeviceMemoryType_DEFAULT, 0, OrtDeviceAllocator, &gpu_memory_info));
                    memory_infos_.push_back(gpu_memory_info);
                    OrtEpDevice* vep = nullptr;
                    if (ep_api.CreateEpDevice(this, virtual_device_, nullptr, ep_opts, &vep) == nullptr && vep != nullptr) {
                        ep_api.EpDevice_AddAllocatorInfo(vep, gpu_memory_info);
                        ep_devices[num_ep_devices++] = vep;
                    }
                    ort_api.ReleaseKeyValuePairs(ep_opts);
                }
                ort_api.ReleaseKeyValuePairs(md);
            }
            ort_api.ReleaseKeyValuePairs(env_cfg);
        }
    }
    return STATUS_OK;
}

Ort::Status ProviderFactory::CreateEp(gsl::span<const OrtHardwareDevice* const> devices,
    gsl::span<const OrtKeyValuePairs* const> /* ep_metadata */,
    const Ort::ConstSessionOptions& session_options, const OrtLogger* logger, OrtEp* &ep)
try {
    ep = std::make_unique<ExecutionProvider>(*this, ep_name_, devices, session_options, logger).release();
    return STATUS_OK;
} catch (const Ort::Exception& e) {
    return Ort::Status{e};
} catch (const std::exception& e) {
    return Ort::Status{e.what(), ORT_EP_FAIL};
}

void ProviderFactory::ReleaseEp(OrtEp* ep) const {
    delete reinterpret_cast<ExecutionProvider*>(ep);
}

uint32_t ProviderFactory::GetVendorId() const {
    return amd::VendorId;
}

const char* ProviderFactory::GetVersion() const {
    return version_.data();
}

Ort::Status ProviderFactory::CreateAllocator(const OrtMemoryInfo* memory_info,
    const OrtKeyValuePairs* allocator_options, OrtAllocator** allocator)
{
    // The Allocator wrapper owns the amdgpu-ep memory info and lazily delegates
    // actual allocation to whichever backend is currently selected. Its Info()
    // returns the amdgpu-owned memory_info_ pointer, so ORT's allocator map key
    // resolves to the same OrtDevice as the plan location.
    //
    // One wrapper per (device memory type, device id): ORT registers a separate
    // shared allocator for every memory info of every OrtEpDevice, rejects an
    // allocator it has already registered, and unregisters them by the device each
    // allocator's Info() reports. All wrappers still delegate to the selected
    // backend, so backend virtualization / dynamic switching is unaffected.
    const Ort::ConstMemoryInfo info{memory_info};
    const auto mem_type = info.GetDeviceMemoryType();
    if (mem_type != OrtDeviceMemoryType_DEFAULT && mem_type != OrtDeviceMemoryType_HOST_ACCESSIBLE) {
        return MAKE_STATUS(ORT_INVALID_ARGUMENT, "unsupported device memory type");
    }

    auto& slot = allocators_[{mem_type, info.GetDeviceId()}];
    if (slot == nullptr) {
        slot = std::make_unique<Allocator>(*this, memory_info, allocator_options);
    }
    *allocator = slot.get();
    return STATUS_OK;
}

Ort::Status ProviderFactory::CheckHipBudget(const OrtHardwareDevice* device, int ordinal) {
    std::lock_guard lock(budget_mutex_);
    auto* hip = hip_backend_.factory;
    if (!hip || !hip->GetSupportedDevices || !device)
        return MAKE_STATUS(ORT_EP_FAIL, "HIP model budgeting requires a HIP device");
    if (auto it = hip_budget_support_.find(ordinal); it != hip_budget_support_.end()) {
        if (it->second)
            return STATUS_OK;
        return MAKE_STATUS(ORT_EP_FAIL, "The installed HIP EP does not support model budgeting");
    }
    OrtEpDevice* raw{};
    size_t count{};
    RETURN_IF_ERROR(hip->GetSupportedDevices(hip, &device, 1, &raw, 1, &count));
    Ort::EpDevice selected{raw};
    bool supports_budget = false;
    if (count == 1 && raw && ort_api.EpDevice_Device(raw) == device) {
        const auto* metadata = ort_api.EpDevice_EpMetadata(raw);
        const auto* supported = metadata ? ort_api.GetKeyValue(metadata, "genai.model_budget") : nullptr;
        supports_budget = supported && std::string_view(supported) == "true";
    }
    hip_budget_support_.emplace(ordinal, supports_budget);
    if (supports_budget)
        return STATUS_OK;
    return MAKE_STATUS(ORT_EP_FAIL, "The installed HIP EP does not support model budgeting");
}

Ort::Status ProviderFactory::CreateBudgetAllocator(OrtEp& ep, OrtEpFactory& owner,
    const OrtMemoryInfo* info, OrtAllocator** out) noexcept {
    if (!ep.CreateAllocator || !owner.ReleaseAllocator)
        return MAKE_STATUS(ORT_EP_FAIL, "HIP model budget requires a session allocator");
    RETURN_IF_ERROR(ep.CreateAllocator(&ep, info, out));
    if (!*out)
        return MAKE_STATUS(ORT_EP_FAIL, "Missing HIP model allocator");
    try {
        std::lock_guard lock(budget_mutex_);
        budget_allocators_.emplace(*out, &owner);
    } catch (...) {
        owner.ReleaseAllocator(&owner, *out);
        *out = nullptr;
        return MAKE_STATUS(ORT_FAIL, "Could not track HIP model allocator");
    }
    return STATUS_OK;
}

void ProviderFactory::ReleaseAllocator(OrtAllocator* allocator) const {
    OrtEpFactory* owner{};
    {
        std::lock_guard lock(budget_mutex_);
        auto it = budget_allocators_.find(allocator);
        if (it == budget_allocators_.end())
            return; // shared allocator owned by the factory
        owner = it->second;
        budget_allocators_.erase(it);
    }
    owner->ReleaseAllocator(owner, allocator);
}

Ort::Status ProviderFactory::CreateDataTransfer(OrtDataTransferImpl** data_transfer) {
    // Called once per session (after that session's CreateEp) and once per factory at
    // library-registration time, before any backend exists. DataTransfer's constructor
    // tells the two apart and freezes or stays lazy accordingly — see its header.
    // ORT owns each instance and calls Release (which deletes it) at teardown.
    *data_transfer = std::make_unique<DataTransfer>(*this).release();
    return STATUS_OK;
}

bool ProviderFactory::IsStreamAware() const {
    BACKEND_CALL_T(backend_ep_factory_, IsStreamAware, false);
}

Ort::Status ProviderFactory::CreateSyncStreamForDevice(const OrtMemoryDevice* memory_device,
    const OrtKeyValuePairs* stream_options, OrtSyncStreamImpl** stream) const
{
    BACKEND_CALL_S(backend_ep_factory_, CreateSyncStreamForDevice,
        memory_device, stream_options, stream);
}

Ort::Status ProviderFactory::CreateExternalResourceImporterForDevice(const OrtEpDevice* ep_device,
    OrtExternalResourceImporterImpl** out_importer) const
{
    BACKEND_CALL_S(backend_ep_factory_, CreateExternalResourceImporterForDevice,
        ep_device, out_importer);
}

Ort::Status ProviderFactory::GetHardwareDeviceIncompatibilityDetails(const OrtHardwareDevice* device,
    OrtDeviceEpIncompatibilityDetails* details) const
{
    BACKEND_CALL_S(backend_ep_factory_, GetHardwareDeviceIncompatibilityDetails,
        device, details);
}

Ort::Status ProviderFactory::GetNumCustomOpDomains(size_t* num_domains) const {
    // Forward to every backend factory that is loaded so ORT registers all custom
    // op schemas any backend may claim during GetCapability. Which backend a given
    // model actually uses is only decided later in CreateEp (profile option), but
    // schema registration happens during Model::Load, before any session/EP exists
    // -- so the union of every built backend's domains must be reported here
    // regardless of the eventual profile selection.
    *num_domains = 0;
    if (!OwnsCustomOpDomains(this)) {
        return STATUS_OK;
    }
    for (OrtEpFactory* factory : custom_op_backends_) {
        if (factory == nullptr || factory->GetNumCustomOpDomains == nullptr) {
            continue;
        }
        size_t count{};
        RETURN_IF_ERROR(factory->GetNumCustomOpDomains(factory, &count));
        *num_domains += count;
    }
    return STATUS_OK;
}

Ort::Status ProviderFactory::GetCustomOpDomains(OrtCustomOpDomain** domains, size_t num_domains) const {
    // Each backend fills its own slice of the caller's buffer, whose size ORT took
    // from GetNumCustomOpDomains. Clamp to the space left so a backend reporting
    // more domains here than it did there cannot overrun the buffer.
    if (!OwnsCustomOpDomains(this)) {
        // Ownership can only move between the two calls if another factory is registered or
        // released concurrently; leave ORT no stale slots in that case.
        std::fill_n(domains, num_domains, nullptr);
        return STATUS_OK;
    }
    size_t offset = 0;
    for (OrtEpFactory* factory : custom_op_backends_) {
        if (factory == nullptr || factory->GetCustomOpDomains == nullptr ||
                factory->GetNumCustomOpDomains == nullptr) {
            continue;
        }
        size_t count{};
        RETURN_IF_ERROR(factory->GetNumCustomOpDomains(factory, &count));
        count = std::min(count, num_domains - offset);
        if (count == 0) {
            continue;
        }
        RETURN_IF_ERROR(factory->GetCustomOpDomains(factory, domains + offset, count));
        offset += count;
    }
    return STATUS_OK;
}

}  // namespace gpu_ep

extern "C" {

OrtStatus* CreateEpFactories(const char* registration_name, const OrtApiBase* ort_api_base,
    const OrtLogger* default_logger, OrtEpFactory** factories, size_t max_factories, size_t* num_factories)
{
    if (registration_name == nullptr || *registration_name == 0) {
        RETURN_STATUS(ORT_INVALID_ARGUMENT, "invalid or empty registration name");
    }
    if (ort_api_base == nullptr) {
        RETURN_STATUS(ORT_INVALID_ARGUMENT, "invalid base API pointer");
    }
    if (factories == nullptr || num_factories == nullptr || max_factories == 0) {
        RETURN_STATUS(ORT_INVALID_ARGUMENT, "invalid factories return buffer or capacity too small");
    }
    try {
#ifdef _WIN32
        HMODULE module = nullptr;
        if (GetModuleHandleEx(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                  GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                              static_cast<LPCSTR>(static_cast<void*>(CreateEpFactories)),
                              &module) != 0) {
            std::vector<wchar_t> buffer;
            for (;;) {
                buffer.resize(buffer.size() + MAX_PATH);
                if (const auto writen{GetModuleFileNameW(module, buffer.data(),
                        static_cast<DWORD>(buffer.size()))}; writen < buffer.size()) {
                    break;
                }
            }
            fs::path path(buffer.begin(), buffer.end());
            SetDllDirectoryW(path.parent_path().native().c_str());
        }
#endif
        const OrtApi* ort_api{NegotiateOrtApi(*ort_api_base, kMinOrtApiVersion)};
        if (ort_api == nullptr) {
            RETURN_STATUS(ORT_EP_FAIL, "onnxruntime runtime too old: amdgpu-ep requires ORT API >= ",
                kMinOrtApiVersion);
        }
        const OrtEpApi* ep_api{ort_api->GetEpApi()};
        const OrtModelEditorApi* model_editor_api{ort_api->GetModelEditorApi()};

        Ort::InitApi(ort_api);

        *num_factories = 1;
        *factories = std::make_unique<gpu_ep::ProviderFactory>(ApiPtrs{*ort_api, *ep_api, *model_editor_api},
            ort_api_base, registration_name, default_logger).release();

        return nullptr;
    }
    catch (const std::exception& e) {
        RETURN_STATUS(ORT_EP_FAIL, e.what());
    }
}

OrtStatus* ReleaseEpFactory(OrtEpFactory* factory) {
    delete reinterpret_cast<gpu_ep::ProviderFactory*>(factory);
    return nullptr;
}

}  // extern "C"
